//! Semantic world commands, camera state, and rendering.

mod bvh;
mod model;

use std::{
    sync::{
        Arc,
        mpsc::{self, Receiver, Sender},
    },
    time::Duration,
};

use glam::Mat4;
use serde::{Deserialize, Serialize};
use winit::{event_loop::EventLoopProxy, window::Window};

use crate::{
    camera::Camera,
    gui::GuiLayer,
    profile::profile_scope,
    renderer::{Renderer, UserEvent},
};

use crate::renderer::path_tracer::{PathTracingSettings, TraceTriangle};
#[cfg(test)]
use model::EnvelopeModel;
pub(crate) use model::{MeshModel, Model, Transform};

use bvh::Aabb;
pub(crate) use bvh::{NodeKind, Sbvh};

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
pub(crate) struct DirectionalLight {
    pub direction: [f32; 3],
    pub radiance: [f32; 3],
}

impl Default for DirectionalLight {
    fn default() -> Self {
        Self {
            direction: [0.6, 1.0, 0.4],
            radiance: [2.0; 3],
        }
    }
}

impl DirectionalLight {
    #[cfg(test)]
    fn radiance_from(self, sample_direction: glam::Vec3) -> glam::Vec3 {
        let direction = glam::Vec3::from_array(self.direction).normalize();
        let cutoff_cos = std::f32::consts::FRAC_1_SQRT_2;
        let falloff =
            ((sample_direction.dot(direction) - cutoff_cos) / (1.0 - cutoff_cos)).clamp(0.0, 1.0);
        let falloff = falloff * falloff * (3.0 - 2.0 * falloff);
        glam::Vec3::from_array(self.radiance) * falloff
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, PartialEq, Serialize)]
pub(crate) struct EntityId(u32);

impl EntityId {
    #[cfg(test)]
    pub(crate) fn from_index(index: u32) -> Self {
        Self(index)
    }

    pub(crate) fn index(self) -> usize {
        self.0 as usize
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub(crate) struct Entity {
    pub model: Model,
    pub transform: Transform,
    first_child: Option<EntityId>,
    next_sibling: Option<EntityId>,
}

#[derive(Default, Deserialize, Serialize)]
struct World {
    entities: Vec<Entity>,
    first_root: Option<EntityId>,
    light: DirectionalLight,
    revision: u64,
    #[serde(skip)]
    cached_geometry: WorldGeometry,
}

/// 世界空间三角形及其包围盒层次，按世界修订号缓存。
struct WorldGeometry {
    revision: Option<u64>,
    triangles: Arc<[TraceTriangle]>,
    bvh: Arc<Sbvh>,
}

impl Default for WorldGeometry {
    fn default() -> Self {
        Self {
            revision: None,
            triangles: Arc::from(Vec::new()),
            bvh: Arc::default(),
        }
    }
}

impl World {
    fn add_entity(
        &mut self,
        parent: Option<EntityId>,
        model: Model,
        transform: Transform,
    ) -> Result<EntityId, EntityId> {
        if let Some(parent) = parent
            && parent.index() >= self.entities.len()
        {
            return Err(parent);
        }

        let id = EntityId(
            u32::try_from(self.entities.len()).expect("world contains more than u32::MAX entities"),
        );
        self.entities.push(Entity {
            model,
            transform,
            first_child: None,
            next_sibling: None,
        });
        self.revision = self.revision.wrapping_add(1);

        let first = if let Some(parent) = parent {
            self.entities[parent.index()].first_child
        } else {
            self.first_root
        };
        match first {
            Some(mut sibling) => loop {
                let next_sibling = self.entities[sibling.index()].next_sibling;
                match next_sibling {
                    Some(next) => sibling = next,
                    None => {
                        self.entities[sibling.index()].next_sibling = Some(id);
                        break;
                    }
                }
            },
            None => {
                if let Some(parent) = parent {
                    self.entities[parent.index()].first_child = Some(id);
                } else {
                    self.first_root = Some(id);
                }
            }
        }
        Ok(id)
    }

    fn mesh_instances(&self) -> Vec<(EntityId, Mat4)> {
        let mut pending = Vec::new();
        let mut root = self.first_root;
        while let Some(id) = root {
            pending.push((id, Mat4::IDENTITY));
            root = self.entities[id.index()].next_sibling;
        }

        let mut instances = Vec::new();
        while let Some((id, parent_transform)) = pending.pop() {
            let entity = &self.entities[id.index()];
            let world_transform = parent_transform * entity.transform.matrix();
            if matches!(&entity.model, Model::Mesh(_)) {
                instances.push((id, world_transform));
            }

            let mut child = entity.first_child;
            let mut children = Vec::new();
            while let Some(child_id) = child {
                children.push(child_id);
                child = self.entities[child_id.index()].next_sibling;
            }
            pending.extend(
                children
                    .into_iter()
                    .rev()
                    .map(|child_id| (child_id, world_transform)),
            );
        }
        instances
    }

    fn trace_triangles(&self) -> Vec<TraceTriangle> {
        let instances = profile_scope!("world.mesh_instances", { self.mesh_instances() });
        instances
            .into_iter()
            .flat_map(|(id, transform)| {
                let entity = &self.entities[id.index()];
                let Model::Mesh(mesh) = &entity.model else {
                    return Vec::new();
                };
                mesh.indices
                    .chunks_exact(3)
                    .map(|indices| {
                        let position = |index: u32| {
                            transform.transform_point3(glam::Vec3::from_array(
                                mesh.vertices[index as usize].position,
                            ))
                        };
                        TraceTriangle::new(
                            position(indices[0]),
                            position(indices[1]),
                            position(indices[2]),
                            glam::Vec3::from_array(mesh.albedo),
                        )
                    })
                    .collect()
            })
            .collect()
    }

    /// 返回与世界修订号匹配的三角形集合和 S-BVH；修订号未变时复用上次结果。
    fn geometry(&mut self) -> &WorldGeometry {
        if self.cached_geometry.revision != Some(self.revision) {
            let triangles = profile_scope!("world.trace_triangles", { self.trace_triangles() });
            let bvh = profile_scope!("world.build_bvh", {
                Sbvh::build(triangles.iter().map(triangle_bounds))
            });
            self.cached_geometry = WorldGeometry {
                revision: Some(self.revision),
                triangles: Arc::from(triangles),
                bvh: Arc::new(bvh),
            };
        }
        &self.cached_geometry
    }
}

fn triangle_bounds(triangle: &TraceTriangle) -> Aabb {
    Aabb::from_points(triangle.vertices())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MovementDirection {
    Forward,
    Backward,
    Left,
    Right,
    Up,
    Down,
}

#[derive(Clone, Debug)]
pub(crate) enum WorldCommand {
    CreateEntity {
        parent: Option<EntityId>,
        model: Model,
        transform: Transform,
    },
    RotateCamera {
        delta: [f32; 2],
    },
    PanCamera {
        delta: [f32; 2],
        viewport_height: f32,
    },
    MoveCameraForward {
        steps: f32,
    },
    AdjustVerticalFov {
        steps: f32,
    },
    AdjustBuildMoveDistance {
        steps: f32,
    },
    SetMovement {
        direction: MovementDirection,
        active: bool,
    },
    SetPlayMode(bool),
    ClearMovement,
}

#[derive(Default)]
pub(crate) struct WorldEffects {
    pub camera_lens_changed: bool,
    pub camera_build_changed: bool,
}

pub(crate) struct WorldLayer {
    camera: Camera,
    world: World,
    renderer: Option<Renderer>,
    command_receiver: Receiver<WorldCommand>,
    play_movement: PlayMovement,
    play_mode: bool,
}

impl WorldLayer {
    /// Creates the world layer and the sender used by the window application.
    pub fn new() -> (Self, Sender<WorldCommand>) {
        let (command_sender, command_receiver) = mpsc::channel();
        (
            Self {
                camera: Camera::default(),
                world: World::default(),
                renderer: None,
                command_receiver,
                play_movement: PlayMovement::default(),
                play_mode: false,
            },
            command_sender,
        )
    }

    pub fn camera(&self) -> &Camera {
        &self.camera
    }

    pub fn camera_mut(&mut self) -> &mut Camera {
        &mut self.camera
    }

    pub fn initialize_renderer(
        &mut self,
        window: std::sync::Arc<Window>,
        event_loop_proxy: EventLoopProxy<UserEvent>,
    ) {
        self.renderer = Some(Renderer::new(window, event_loop_proxy));
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        self.camera.resize(width, height);
        if let Some(renderer) = &mut self.renderer {
            renderer.resize(width, height);
        }
    }

    pub fn render(&mut self, gui: Option<&GuiLayer>, settings: PathTracingSettings) {
        if let Some(renderer) = &mut self.renderer {
            let revision = self.world.revision;
            let light = self.world.light;
            let geometry = profile_scope!("world.geometry", { self.world.geometry() });
            profile_scope!("renderer.update_trace", {
                renderer.update_trace(
                    &self.camera,
                    revision,
                    geometry.triangles.clone(),
                    geometry.bvh.clone(),
                    light,
                    settings,
                );
            });
            profile_scope!("renderer.render", {
                renderer.render(gui);
            });
        }
    }

    pub fn render_fps(&self) -> Option<f32> {
        self.renderer.as_ref().and_then(Renderer::render_fps)
    }

    pub fn is_animating(&self) -> bool {
        self.camera.is_animating()
    }

    pub fn has_movement_input(&self) -> bool {
        self.play_movement.has_input()
    }

    /// Applies all commands currently waiting in the world command channel.
    pub fn process_commands(&mut self) -> WorldEffects {
        let mut effects = WorldEffects::default();
        while let Ok(command) = self.command_receiver.try_recv() {
            match command {
                WorldCommand::CreateEntity {
                    parent,
                    model,
                    transform,
                } => {
                    if let Err(parent) = self.world.add_entity(parent, model, transform) {
                        log::error!("无法创建实体：父实体索引 {} 不存在", parent.0);
                    }
                }
                WorldCommand::RotateCamera { delta: [dx, dy] } => {
                    self.camera.rotate(dx, dy);
                }
                WorldCommand::PanCamera {
                    delta: [dx, dy],
                    viewport_height,
                } => self.camera.pan(dx, dy, viewport_height),
                WorldCommand::MoveCameraForward { steps } => self.camera.move_forward(steps),
                WorldCommand::AdjustVerticalFov { steps } => {
                    self.camera.adjust_fov(steps);
                    effects.camera_lens_changed |= steps != 0.0;
                }
                WorldCommand::AdjustBuildMoveDistance { steps } => {
                    self.camera.adjust_build_move_distance(steps);
                    effects.camera_build_changed |= steps != 0.0;
                }
                WorldCommand::SetMovement { direction, active } => {
                    self.play_movement.set_direction(direction, active);
                }
                WorldCommand::SetPlayMode(play_mode) => {
                    self.play_mode = play_mode;
                    if play_mode {
                        self.play_movement.clear();
                    }
                }
                WorldCommand::ClearMovement => {
                    self.play_movement.clear();
                    self.camera.stop_play_movement();
                }
            }
        }
        effects
    }

    pub fn update(&mut self, elapsed: Duration) {
        let dt = elapsed.as_secs_f32();
        profile_scope!("world.camera_update", {
            self.camera.update(dt);
        });
        if self.play_mode {
            profile_scope!("world.play_movement", {
                let direction = self.play_movement.direction(self.camera.direction());
                self.camera.update_play_movement(dt, direction);
            });
        }
    }
}

#[derive(Default)]
struct PlayMovement {
    forward: bool,
    backward: bool,
    left: bool,
    right: bool,
    up: bool,
    down: bool,
}

impl PlayMovement {
    fn set_direction(&mut self, direction: MovementDirection, active: bool) {
        let state = match direction {
            MovementDirection::Forward => &mut self.forward,
            MovementDirection::Backward => &mut self.backward,
            MovementDirection::Left => &mut self.left,
            MovementDirection::Right => &mut self.right,
            MovementDirection::Up => &mut self.up,
            MovementDirection::Down => &mut self.down,
        };
        *state = active;
    }

    fn direction(&self, camera_direction: glam::Vec3) -> glam::Vec3 {
        let forward =
            glam::Vec3::new(camera_direction.x, 0.0, camera_direction.z).normalize_or_zero();
        let right = forward.cross(glam::Vec3::Y).normalize_or_zero();
        let direction = forward * (self.forward as i8 - self.backward as i8) as f32
            + right * (self.right as i8 - self.left as i8) as f32
            + glam::Vec3::Y * (self.up as i8 - self.down as i8) as f32;
        direction.normalize_or_zero()
    }

    fn has_input(&self) -> bool {
        self.forward || self.backward || self.left || self.right || self.up || self.down
    }

    fn clear(&mut self) {
        *self = Self::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn camera_motion_commands_apply_semantic_operations() {
        let (mut world, sender) = WorldLayer::new();
        let initial_view = world.camera().view();

        sender
            .send(WorldCommand::RotateCamera { delta: [3.0, 2.0] })
            .unwrap();
        sender
            .send(WorldCommand::PanCamera {
                delta: [4.0, 2.0],
                viewport_height: 800.0,
            })
            .unwrap();
        sender
            .send(WorldCommand::MoveCameraForward { steps: 1.0 })
            .unwrap();
        world.process_commands();
        world.update(Duration::from_millis(100));

        assert_ne!(world.camera().view(), initial_view);
    }

    #[test]
    fn lens_and_build_commands_report_persistable_changes() {
        let (mut world, sender) = WorldLayer::new();
        let initial_distance = world.camera().build_move_distance();
        let initial_fovb = world.camera().fovb();
        sender
            .send(WorldCommand::AdjustBuildMoveDistance { steps: 1.0 })
            .unwrap();
        sender
            .send(WorldCommand::AdjustVerticalFov { steps: 1.0 })
            .unwrap();

        let effects = world.process_commands();

        assert!(effects.camera_build_changed);
        assert!(effects.camera_lens_changed);
        assert!((world.camera().build_move_distance() - initial_distance - 0.01).abs() < 1e-6);
        assert_eq!(world.camera().fovb(), initial_fovb);
        world.update(Duration::from_secs(1));
        assert!(world.camera().fovb() > initial_fovb);
    }

    #[test]
    fn play_movement_is_camera_relative_and_diagonals_are_normalized() {
        let (mut world, sender) = WorldLayer::new();
        sender.send(WorldCommand::SetPlayMode(true)).unwrap();
        sender
            .send(WorldCommand::SetMovement {
                direction: MovementDirection::Forward,
                active: true,
            })
            .unwrap();
        sender
            .send(WorldCommand::SetMovement {
                direction: MovementDirection::Right,
                active: true,
            })
            .unwrap();
        world.process_commands();

        let direction = world.play_movement.direction(glam::Vec3::NEG_Z);
        assert!((direction.length() - 1.0).abs() < 1e-6);
        assert!(direction.x > 0.0);
        assert!(direction.z < 0.0);

        sender.send(WorldCommand::ClearMovement).unwrap();
        world.process_commands();
        assert!(!world.has_movement_input());
    }

    #[test]
    fn entity_ids_index_the_forest_and_children_inherit_parent_transform() {
        let mut world = World::default();
        let root = world
            .add_entity(
                None,
                Model::Mesh(MeshModel::unit_cube()),
                Transform {
                    translation: [2.0, 0.0, 0.0],
                    ..Transform::default()
                },
            )
            .unwrap();
        let child = world
            .add_entity(
                Some(root),
                Model::Mesh(MeshModel::unit_cube()),
                Transform {
                    translation: [0.0, 3.0, 0.0],
                    ..Transform::default()
                },
            )
            .unwrap();
        let other_root = world
            .add_entity(
                None,
                Model::Envelope(EnvelopeModel { points: vec![] }),
                Transform::default(),
            )
            .unwrap();

        assert_eq!(root.index(), 0);
        assert_eq!(child.index(), 1);
        assert_eq!(other_root.index(), 2);
        assert_eq!(world.entities[root.index()].first_child, Some(child));
        assert_eq!(world.entities[root.index()].next_sibling, Some(other_root));

        let instances = world.mesh_instances();
        assert_eq!(instances.len(), 2);
        assert_eq!(
            instances[1].1.transform_point3(glam::Vec3::ZERO),
            glam::Vec3::new(2.0, 3.0, 0.0)
        );
    }

    #[test]
    fn create_entity_commands_add_entities_to_the_world() {
        let (mut world, sender) = WorldLayer::new();
        sender
            .send(WorldCommand::CreateEntity {
                parent: None,
                model: Model::Mesh(MeshModel::unit_cube()),
                transform: Transform::default(),
            })
            .unwrap();

        world.process_commands();

        assert_eq!(world.world.entities.len(), 1);
        assert_eq!(world.world.mesh_instances().len(), 1);
    }

    #[test]
    fn serialized_world_preserves_entity_indices_and_hierarchy() {
        let mut world = World::default();
        let root = world
            .add_entity(
                None,
                Model::Mesh(MeshModel::unit_cube()),
                Transform::default(),
            )
            .unwrap();
        world
            .add_entity(
                Some(root),
                Model::Mesh(MeshModel::unit_cube()),
                Transform {
                    translation: [0.0, 1.0, 0.0],
                    ..Transform::default()
                },
            )
            .unwrap();

        let serialized = serde_json::to_string(&world).unwrap();
        let restored: World = serde_json::from_str(&serialized).unwrap();
        let instances = restored.mesh_instances();

        assert_eq!(restored.entities.len(), 2);
        assert_eq!(instances[1].0.index(), 1);
        assert_eq!(
            instances[1].1.transform_point3(glam::Vec3::ZERO),
            glam::Vec3::Y
        );
    }

    #[test]
    fn creating_an_entity_with_an_unknown_parent_does_not_mutate_world() {
        let mut world = World::default();
        let invalid_parent = EntityId::from_index(7);

        assert_eq!(
            world.add_entity(
                Some(invalid_parent),
                Model::Mesh(MeshModel::unit_cube()),
                Transform::default()
            ),
            Err(invalid_parent)
        );
        assert!(world.entities.is_empty());
    }

    #[test]
    fn directional_light_fades_to_zero_at_45_degrees() {
        let light = DirectionalLight::default();
        let direction = glam::Vec3::from_array(light.direction).normalize();
        let tangent = direction.cross(glam::Vec3::Y).normalize();
        let direction_at_cutoff = (direction + tangent).normalize();
        let direction_inside_cone = direction * (std::f32::consts::FRAC_PI_8).cos()
            + tangent * (std::f32::consts::FRAC_PI_8).sin();

        assert_eq!(
            light.radiance_from(direction),
            glam::Vec3::from_array(light.radiance)
        );
        assert!(light.radiance_from(direction_inside_cone).max_element() > 0.0);
        assert!(light.radiance_from(direction_at_cutoff).max_element() < 1e-6);
        assert_eq!(light.radiance_from(-direction), glam::Vec3::ZERO);
    }

    #[test]
    fn trace_triangles_include_world_transforms_and_surface_color() {
        let mut world = World::default();
        world
            .add_entity(
                None,
                Model::Mesh(MeshModel::unit_cube()),
                Transform {
                    translation: [2.0, 3.0, 4.0],
                    ..Transform::default()
                },
            )
            .unwrap();

        let triangles = world.trace_triangles();

        assert_eq!(triangles.len(), 12);
        assert_eq!(triangles[0].albedo, [0.85, 0.55, 0.35, 1.0]);
        assert_eq!(triangles[0].a[0], 2.5);
        assert_eq!(triangles[0].a[1], 2.5);
        assert_eq!(triangles[0].a[2], 3.5);
    }

    #[test]
    fn geometry_indexes_every_triangle_with_a_ray_queryable_bvh() {
        let mut world = World::default();
        world
            .add_entity(
                None,
                Model::Mesh(MeshModel::unit_cube()),
                Transform::default(),
            )
            .unwrap();

        let geometry = world.geometry();
        let candidates = geometry
            .bvh
            .ray_candidates(glam::Vec3::new(0.0, 0.0, -3.0), glam::Vec3::Z);

        assert!(!candidates.is_empty());
        assert!(
            candidates
                .iter()
                .all(|index| (*index as usize) < geometry.triangles.len())
        );
    }
}
