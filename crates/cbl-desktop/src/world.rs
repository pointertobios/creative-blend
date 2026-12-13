//! Semantic world commands, camera state, and rendering.

mod model;

use std::{
    sync::{Arc, Mutex, RwLock},
    time::{Duration, Instant},
};

use cbl_path_tracer::{
    Aabb, GuideSegment, LatestFrame, NO_TEXTURE, NORMAL_MODE_FLAT, NORMAL_MODE_MAP,
    NORMAL_MODE_VERTEX_FLAT, NORMAL_MODE_VERTEX_SMOOTH, PathTracer, PathTracingSettings,
    REFLECTION_MODE_DIFFUSE, REFLECTION_MODE_GAUSSIAN, REFLECTION_MODE_MAP,
    REFLECTION_MODE_SPECULAR, Sbvh, SceneTextures, SunLight, TraceFrame, TraceMaterial, TraceStep,
    TraceTriangle, gaussian_normalization,
};
use glam::{Mat4, Quat, Vec3};
use serde::{Deserialize, Serialize};
use tokio::{runtime::Handle, sync::mpsc::UnboundedReceiver, task::JoinHandle};

use crate::{
    camera::Camera,
    gui_state::GpuBalanceState,
    profile::{profile_scope, profile_span, register_task_row},
    renderer::{ComputeGpu, PresentedGpu},
};
#[cfg(test)]
use model::EnvelopeModel;
pub(crate) use model::{
    MeshModel, Model, NormalInterpolation, NormalSource, Reflection, ReflectionSource, Surface,
    Transform,
};

#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize)]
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

/// 一个实体的世界空间顶点位置与三角索引，业务层用它做拾取与按连通性生成引导线。
pub(crate) struct EntityMesh {
    pub id: EntityId,
    pub positions: Arc<[Vec3]>,
    pub indices: Arc<[u32]>,
}

/// 场景里的一个实体节点，按树的先序排列；`depth` 是相对根实体的缩进层级。
pub(crate) struct SceneNode {
    pub id: EntityId,
    pub name: String,
    pub depth: u32,
    /// 实体本地变换累积到世界空间的矩阵。
    pub world_transform: Mat4,
}

/// 世界发布给业务层的场景快照：修订号、逐实体的世界空间网格，以及带累积世界变换的实体树。
#[derive(Default)]
pub(crate) struct SceneSnapshot {
    pub revision: u64,
    pub entities: Arc<[EntityMesh]>,
    pub nodes: Arc<[SceneNode]>,
}

impl SceneSnapshot {
    /// 实体在本快照中的网格；分组实体没有网格。
    pub fn entity(&self, id: EntityId) -> Option<&EntityMesh> {
        self.entities.iter().find(|entity| entity.id == id)
    }

    /// 实体是否存在于快照的实体树中。
    pub fn contains(&self, id: EntityId) -> bool {
        self.nodes.iter().any(|node| node.id == id)
    }

    /// 快照中的实体树节点。
    pub fn node(&self, id: EntityId) -> Option<&SceneNode> {
        self.nodes.iter().find(|node| node.id == id)
    }
}

/// 世界任务与业务层共享的最新场景快照。
pub(crate) type SharedScene = Arc<RwLock<Arc<SceneSnapshot>>>;

#[derive(Clone, Debug, Deserialize, Serialize)]
pub(crate) struct Entity {
    pub name: String,
    pub model: Model,
    pub transform: Transform,
    first_child: Option<EntityId>,
    next_sibling: Option<EntityId>,
}

#[derive(Default, Deserialize, Serialize)]
struct World {
    entities: Vec<Entity>,
    first_root: Option<EntityId>,
    light: SunLight,
    revision: u64,
    /// 覆盖层线段：世界空间数据，不参与几何构建，也不影响世界修订号。
    #[serde(skip)]
    guides: Arc<[GuideSegment]>,
    #[serde(skip)]
    cached_geometry: WorldGeometry,
}

/// 世界空间三角形及其包围盒层次，按世界修订号缓存。
struct WorldGeometry {
    revision: Option<u64>,
    triangles: Arc<[TraceTriangle]>,
    materials: Arc<[TraceMaterial]>,
    textures: Arc<SceneTextures>,
    bvh: Arc<Sbvh>,
    /// 逐实体的世界空间网格，发布给业务层。
    entities: Arc<[EntityMesh]>,
    /// 实体树节点，发布给业务层。
    nodes: Arc<[SceneNode]>,
}

impl Default for WorldGeometry {
    fn default() -> Self {
        Self {
            revision: None,
            triangles: Arc::from(Vec::new()),
            materials: Arc::from(Vec::new()),
            textures: Arc::default(),
            bvh: Arc::default(),
            entities: Arc::from(Vec::new()),
            nodes: Arc::from(Vec::new()),
        }
    }
}

impl World {
    #[cfg(test)]
    fn add_entity(
        &mut self,
        parent: Option<EntityId>,
        model: Model,
        transform: Transform,
    ) -> Result<EntityId, EntityId> {
        self.add_named_entity(parent, "Entity", model, transform)
    }

    /// 在 `parent`（`None` 为根）的最后追加一个实体；父实体不存在时返回该 id 且不修改世界。
    fn add_named_entity(
        &mut self,
        parent: Option<EntityId>,
        name: impl Into<String>,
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
            name: name.into(),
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

    /// 实体父级累积到世界空间的变换；根实体的父变换为单位矩阵。
    ///
    /// 实体不存在时返回 `None`。
    fn parent_world_transform(&self, target: EntityId) -> Option<Mat4> {
        let mut pending = Vec::new();
        let mut root = self.first_root;
        while let Some(id) = root {
            pending.push((id, Mat4::IDENTITY));
            root = self.entities[id.index()].next_sibling;
        }
        while let Some((id, parent_transform)) = pending.pop() {
            if id == target {
                return Some(parent_transform);
            }
            let world_transform = parent_transform * self.entities[id.index()].transform.matrix();
            let mut child = self.entities[id.index()].first_child;
            while let Some(child_id) = child {
                pending.push((child_id, world_transform));
                child = self.entities[child_id.index()].next_sibling;
            }
        }
        None
    }

    /// 沿世界空间方向平移实体；位移会换算到父实体的本地空间。
    fn translate_entity(&mut self, id: EntityId, delta: Vec3) -> bool {
        if !delta.is_finite() {
            return false;
        }
        let Some(parent) = self.parent_world_transform(id) else {
            return false;
        };
        let local_delta = parent.inverse().transform_vector3(delta);
        if !local_delta.is_finite() {
            return false;
        }
        let Some(entity) = self.entities.get_mut(id.index()) else {
            return false;
        };
        entity.transform.translation =
            (Vec3::from_array(entity.transform.translation) + local_delta).to_array();
        self.revision = self.revision.wrapping_add(1);
        true
    }

    /// 绕经过实体原点的世界空间轴旋转实体，保留本地缩放与平移。
    fn rotate_entity(&mut self, id: EntityId, axis: Vec3, angle: f32) -> bool {
        let axis = axis.normalize_or_zero();
        if axis == Vec3::ZERO || !angle.is_finite() {
            return false;
        }
        let Some(parent) = self.parent_world_transform(id) else {
            return false;
        };
        let (_, parent_rotation, _) = parent.to_scale_rotation_translation();
        let local_axis = parent_rotation.inverse() * axis;
        let Some(entity) = self.entities.get_mut(id.index()) else {
            return false;
        };
        let delta = Quat::from_axis_angle(local_axis.normalize_or_zero(), angle);
        entity.transform.rotation = (delta * Quat::from_array(entity.transform.rotation))
            .normalize()
            .to_array();
        self.revision = self.revision.wrapping_add(1);
        true
    }

    /// 沿实体本地轴按 `factor` 缩放；缩放比例的绝对值被限制在固定范围内。
    fn scale_entity(&mut self, id: EntityId, axis: usize, factor: f32) -> bool {
        if axis >= 3 || !factor.is_finite() || factor <= 0.0 {
            return false;
        }
        let Some(entity) = self.entities.get_mut(id.index()) else {
            return false;
        };
        let scale = &mut entity.transform.scale[axis];
        let magnitude = (scale.abs() * factor).clamp(MIN_ENTITY_SCALE, MAX_ENTITY_SCALE);
        *scale = magnitude.copysign(*scale);
        self.revision = self.revision.wrapping_add(1);
        true
    }

    /// 按先序把实体树展开成节点列表，子实体排在父实体之后。
    fn scene_nodes(&self) -> Vec<SceneNode> {
        let mut nodes = Vec::with_capacity(self.entities.len());
        let mut pending: Vec<(EntityId, u32, Mat4)> = Vec::new();
        let mut roots = Vec::new();
        let mut root = self.first_root;
        while let Some(id) = root {
            roots.push(id);
            root = self.entities[id.index()].next_sibling;
        }
        pending.extend(roots.into_iter().rev().map(|id| (id, 0, Mat4::IDENTITY)));
        while let Some((id, depth, parent_transform)) = pending.pop() {
            let entity = &self.entities[id.index()];
            let world_transform = parent_transform * entity.transform.matrix();
            nodes.push(SceneNode {
                id,
                name: entity.name.clone(),
                depth,
                world_transform,
            });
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
                    .map(|child_id| (child_id, depth + 1, world_transform)),
            );
        }
        nodes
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

    /// 把网格实体展开成世界空间三角形、逐三角形材质与全局贴图缓冲。
    fn build_geometry(&self) -> WorldGeometryData {
        let instances = profile_scope!("world.mesh_instances", { self.mesh_instances() });
        let mut data = WorldGeometryData::default();
        for (id, transform) in instances {
            let entity = &self.entities[id.index()];
            let Model::Mesh(mesh) = &entity.model else {
                continue;
            };
            let normal_matrix = glam::Mat3::from_mat4(transform.inverse().transpose());
            let (normal_mode, normal_texture) = match &mesh.surface.normals {
                NormalSource::Flat => (NORMAL_MODE_FLAT, NO_TEXTURE),
                NormalSource::Vertex { interpolation } => (
                    match interpolation {
                        NormalInterpolation::Smooth => NORMAL_MODE_VERTEX_SMOOTH,
                        NormalInterpolation::Flat => NORMAL_MODE_VERTEX_FLAT,
                    },
                    NO_TEXTURE,
                ),
                NormalSource::Map(texture) => (
                    NORMAL_MODE_MAP,
                    data.textures
                        .push_normal_map(texture.width, texture.height, &texture.pixels),
                ),
            };
            let reflection_map = match &mesh.surface.reflections {
                ReflectionSource::Map { channels } => Some(channels.each_ref().map(|channel| {
                    data.textures.push_reflection_map(
                        channel.texture.width,
                        channel.texture.height,
                        &channel.texture.pixels,
                    )
                })),
                _ => None,
            };
            let world_positions: Arc<[Vec3]> = mesh
                .vertices
                .iter()
                .map(|vertex| transform.transform_point3(Vec3::from_array(vertex.position)))
                .collect();
            for (triangle_index, indices) in mesh.indices.as_chunks::<3>().0.iter().enumerate() {
                let normal = |index: u32| {
                    (normal_matrix * glam::Vec3::from_array(mesh.vertices[index as usize].normal))
                        .normalize_or_zero()
                };
                let uv = |index: u32| glam::Vec2::from_array(mesh.vertices[index as usize].uv);
                let material = material_for(
                    &mesh.surface.reflections,
                    triangle_index,
                    reflection_map,
                    normal_mode,
                    normal_texture,
                );
                let material_index =
                    u32::try_from(data.materials.len()).expect("材质数量超过 u32::MAX");
                data.materials.push(material);
                data.triangles.push(TraceTriangle::new(
                    [0, 1, 2].map(|corner| world_positions[indices[corner] as usize]),
                    [normal(indices[0]), normal(indices[1]), normal(indices[2])],
                    [uv(indices[0]), uv(indices[1]), uv(indices[2])],
                    material_index,
                ));
            }
            data.entities.push(EntityMesh {
                id,
                positions: world_positions,
                indices: Arc::from(mesh.indices.clone()),
            });
        }
        data
    }

    /// 返回与世界修订号匹配的几何；修订号未变时复用上次结果。
    fn geometry(&mut self) -> &WorldGeometry {
        if self.cached_geometry.revision != Some(self.revision) {
            let data = profile_scope!("world.build_geometry", { self.build_geometry() });
            let bvh = profile_scope!("world.build_bvh", {
                Sbvh::build(data.triangles.iter().map(triangle_bounds))
            });
            self.cached_geometry = WorldGeometry {
                revision: Some(self.revision),
                triangles: Arc::from(data.triangles),
                materials: Arc::from(data.materials),
                textures: Arc::new(data.textures),
                bvh: Arc::new(bvh),
                entities: Arc::from(data.entities),
                nodes: Arc::from(self.scene_nodes()),
            };
        }
        &self.cached_geometry
    }
}

#[derive(Default)]
struct WorldGeometryData {
    triangles: Vec<TraceTriangle>,
    materials: Vec<TraceMaterial>,
    textures: SceneTextures,
    entities: Vec<EntityMesh>,
}

/// 按实体反射来源为某个三角形生成材质；`reflection_map` 是实体级参数图索引。
fn material_for(
    reflections: &ReflectionSource,
    triangle_index: usize,
    reflection_map: Option<[u32; 3]>,
    normal_mode: u32,
    normal_texture: u32,
) -> TraceMaterial {
    let reflection = match reflections {
        ReflectionSource::Uniform(reflection) => reflection,
        ReflectionSource::Groups {
            functions,
            triangle_ids,
        } => triangle_ids
            .get(triangle_index)
            .and_then(|id| functions.get(*id as usize))
            .unwrap_or(&Reflection::Diffuse {
                reflectance: [0.0; 3],
            }),
        ReflectionSource::Map { channels } => {
            let texture = reflection_map.expect("参数图在实体展开时已上传");
            let reflectance = channels
                .each_ref()
                .map(|channel| channel.reflectance.clamp(0.0, 1.0));
            return TraceMaterial {
                normals: [normal_mode, normal_texture, 0, 0],
                reflection: [REFLECTION_MODE_MAP, texture[0], texture[1], texture[2]],
                reflectance: [reflectance[0], reflectance[1], reflectance[2], 0.0],
                gaussian: [0.0; 4],
                weight_scale: [0.0; 4],
            };
        }
    };
    trace_material(reflection, normal_mode, normal_texture)
}

fn trace_material(reflection: &Reflection, normal_mode: u32, normal_texture: u32) -> TraceMaterial {
    let normals = [normal_mode, normal_texture, 0, 0];
    let reflectance = |values: &[f32; 3]| {
        [
            values[0].clamp(0.0, 1.0),
            values[1].clamp(0.0, 1.0),
            values[2].clamp(0.0, 1.0),
            0.0,
        ]
    };
    match reflection {
        Reflection::Diffuse {
            reflectance: values,
        } => TraceMaterial {
            normals,
            reflection: [REFLECTION_MODE_DIFFUSE, NO_TEXTURE, 0, 0],
            reflectance: reflectance(values),
            gaussian: [0.0; 4],
            weight_scale: [0.0; 4],
        },
        Reflection::Specular {
            reflectance: values,
        } => TraceMaterial {
            normals,
            reflection: [REFLECTION_MODE_SPECULAR, NO_TEXTURE, 0, 0],
            reflectance: reflectance(values),
            gaussian: [0.0; 4],
            weight_scale: [0.0; 4],
        },
        Reflection::Gaussian {
            sigma,
            reflectance: values,
        } => {
            let sigma_theta = sigma[0].max(1.0e-3);
            let sigma_phi = sigma[1].max(1.0e-3);
            let (factor, norm) = gaussian_normalization(sigma_theta, sigma_phi);
            TraceMaterial {
                normals,
                reflection: [REFLECTION_MODE_GAUSSIAN, NO_TEXTURE, 0, 0],
                reflectance: reflectance(values),
                gaussian: [sigma_theta, sigma_phi, 0.0, 0.0],
                weight_scale: [factor, norm, 0.0, 0.0],
            }
        }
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
        name: String,
        model: Model,
        transform: Transform,
    },
    RotateCamera {
        delta: [f32; 2],
    },
    /// 沿世界空间方向平移实体；`delta` 是世界空间的位移。
    TranslateEntity {
        id: EntityId,
        delta: Vec3,
    },
    /// 绕经过实体原点的世界空间轴旋转实体；`angle` 单位为弧度，方向按右手定则。
    RotateEntity {
        id: EntityId,
        axis: Vec3,
        angle: f32,
    },
    /// 沿实体本地轴缩放；`factor` 与当前该轴缩放比例相乘。
    ScaleEntity {
        id: EntityId,
        axis: usize,
        factor: f32,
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
    /// 整体替换覆盖层线段；线段为世界空间、线宽为物理像素，不参与路径追踪。
    SetGuides {
        segments: Vec<GuideSegment>,
    },
    Stop,
}

/// 主线程读取、世界任务写入的视角快照：相机与视口尺寸。
pub(crate) struct ViewState {
    pub camera: Camera,
    pub width: u32,
    pub height: u32,
}

impl Default for ViewState {
    fn default() -> Self {
        Self {
            camera: Camera::default(),
            width: 0,
            height: 0,
        }
    }
}

pub(crate) type SharedView = Arc<RwLock<ViewState>>;

/// 实体缩放比例的绝对值上下限，避免把手或几何退化到不可拾取。
const MIN_ENTITY_SCALE: f32 = 1.0e-3;
const MAX_ENTITY_SCALE: f32 = 1.0e6;

/// 单个世界 tick 的最大时长，避免长时间停顿后相机一次走完剩余路程。
const MAX_WORLD_TICK: Duration = Duration::from_millis(50);
/// 尚无有效视口尺寸时世界循环的休眠间隔，避免空转。
const IDLE_SLEEP: Duration = Duration::from_millis(16);
/// 追踪器还在等块完成回调时的休眠间隔；回调在下一轮的非阻塞检查中被读取。
///
/// 把块喂给 GPU 只能在这个循环里做，所以这个间隔同时是"一块最多白等多久"的上限：
/// 块被抽干时 GPU 的空转时间约等于它。
const BUSY_SLEEP: Duration = Duration::from_millis(1);

/// 启动后台世界任务所需的共享资源与初始命令。
pub(crate) struct WorldTaskSetup {
    /// 呈现层建好的 GPU 资源；其余参与采样的 GPU 由世界任务自行枚举并创建设备。
    pub gpu: PresentedGpu,
    pub view: SharedView,
    /// 发布给业务层的场景快照。
    pub scene: SharedScene,
    pub settings: Arc<RwLock<PathTracingSettings>>,
    /// 显示刷新周期；分块排队上限按它算，界面才不会排在路径追踪整帧之后。
    pub present_interval: Arc<RwLock<Duration>>,
    pub latest_frame: Arc<RwLock<Option<LatestFrame>>>,
    pub initial_commands: Vec<WorldCommand>,
    /// 上次启动标定出的多卡行分工；设备组合一致时作为本次标定的起点。
    pub remembered_balance: Option<GpuBalanceState>,
    /// 本次标定完成后写回分工，由业务层持久化。
    pub balance_result: Arc<Mutex<Option<GpuBalanceState>>>,
    /// 色调映射的目标峰值，相对 SDR 白；每帧交给路径追踪逐样本映射。
    pub tone_map_peak: f32,
}

/// 在 tokio runtime 上启动世界主循环，返回其任务句柄。
pub(crate) fn spawn_world_task(
    handle: &Handle,
    setup: WorldTaskSetup,
    commands: UnboundedReceiver<WorldCommand>,
) -> JoinHandle<()> {
    handle.spawn(world_loop(setup, commands))
}

/// 只有设备组合完全一致时，上次标定的份额才有参考价值。
fn remembered_share_for(balance: Option<&GpuBalanceState>, devices: &[String]) -> Option<f32> {
    balance
        .filter(|balance| balance.devices.as_slice() == devices)
        .map(|balance| balance.share)
}

/// 世界主循环：每个 tick 把路径追踪交给 `spawn_blocking`，等待期间处理命令并推进相机。
/// 追踪器还有块没提交完（等 GPU 完成回调）时返回 `Busy`，循环短暂休眠后重试；提交完成由
/// 设备回调通知，不阻塞等待 GPU。呈现节奏由界面自己决定，这里只管发布完成的帧。
async fn world_loop(setup: WorldTaskSetup, mut commands: UnboundedReceiver<WorldCommand>) {
    let _task_row = register_task_row("world");
    let WorldTaskSetup {
        gpu,
        view,
        scene,
        settings,
        present_interval,
        latest_frame,
        initial_commands,
        remembered_balance,
        balance_result,
        tone_map_peak,
    } = setup;
    let mut world = World::default();
    let mut play = PlayMovement::default();
    let mut play_mode = false;
    for command in initial_commands {
        if apply_command(&mut world, &view, &mut play, &mut play_mode, command) {
            return;
        }
    }
    let (tracer, device_names) = tokio::task::spawn_blocking(move || {
        profile_scope!("world.gpu_workers_init");
        let PresentedGpu {
            backend,
            info,
            device,
            queue,
            compute,
            ..
        } = gpu;
        let mut gpu_workers = vec![(info.name.clone(), device, queue, true)];
        for ComputeGpu {
            name,
            device,
            queue,
        } in compute.recv().unwrap_or_default()
        {
            gpu_workers.push((name, Arc::new(device), Arc::new(queue), false));
        }
        for (name, _, _, presenting) in &gpu_workers {
            crate::profile::message(format!("adapter {name} (presenting: {presenting})"));
        }
        let device_names: Vec<String> = gpu_workers.iter().map(|(name, ..)| name.clone()).collect();
        let remembered_share = remembered_share_for(remembered_balance.as_ref(), &device_names);
        if let Some(share) = remembered_share {
            crate::profile::message(format!("gpu balance: reuse {share:.2}"));
        }
        let tracer = PathTracer::new(backend, gpu_workers, remembered_share);
        (tracer, device_names)
    })
    .await
    .expect("路径追踪器初始化任务失败");
    let tracer = Arc::new(Mutex::new(tracer));
    let mut last_tick = Instant::now();

    loop {
        let trace_settings = profile_scope!("world.settings_read", { *settings.read().unwrap() });
        let present_interval = *present_interval.read().unwrap();
        let frame = profile_scope!("world.build_frame", {
            build_trace_frame(&mut world, &view, &scene, trace_settings, tone_map_peak)
        });
        let join = frame.map(|frame| {
            let tracer = tracer.clone();
            let latest_frame = latest_frame.clone();
            tokio::task::spawn_blocking(move || {
                profile_scope!("world.render_frame");
                let mut tracer = profile_scope!("world.tracer_lock", { tracer.lock().unwrap() });
                tracer.set_present_interval(present_interval);
                tracer.render_frame(frame, &latest_frame)
            })
        });

        // 路径追踪在阻塞线程上运行；这里处理与本次追踪无关的世界任务。
        let now = Instant::now();
        let dt = now
            .duration_since(last_tick)
            .min(MAX_WORLD_TICK)
            .as_secs_f32();
        last_tick = now;
        let mut stop = false;
        profile_scope!("world.commands", {
            while let Ok(command) = commands.try_recv() {
                if apply_command(&mut world, &view, &mut play, &mut play_mode, command) {
                    stop = true;
                    break;
                }
            }
        });
        advance_camera(&view, dt, play_mode, &play);

        let keep_going = match join {
            Some(join) => {
                let step = join.await.unwrap_or(TraceStep::Failed);
                if let Some(share) = tracer.lock().unwrap().take_balance_result() {
                    *balance_result.lock().unwrap() = Some(GpuBalanceState {
                        devices: device_names.clone(),
                        share,
                    });
                }
                match step {
                    TraceStep::Submitted => true,
                    TraceStep::Busy => {
                        tokio::time::sleep(BUSY_SLEEP).await;
                        true
                    }
                    TraceStep::Failed => false,
                }
            }
            None => {
                tokio::time::sleep(IDLE_SLEEP).await;
                true
            }
        };
        if !keep_going {
            stop = true;
        }
        if stop {
            break;
        }
    }
}

/// 应用一条世界命令；返回 `true` 表示收到停止请求。
#[allow(
    clippy::let_unit_value,
    reason = "profile_span! 在未启用 profile 时展开为 ()"
)]
fn apply_command(
    world: &mut World,
    view: &SharedView,
    play: &mut PlayMovement,
    play_mode: &mut bool,
    command: WorldCommand,
) -> bool {
    let _command_scope = match &command {
        WorldCommand::CreateEntity { .. } => profile_span!("cmd.CreateEntity"),
        WorldCommand::RotateCamera { .. } => profile_span!("cmd.RotateCamera"),
        WorldCommand::TranslateEntity { .. } => profile_span!("cmd.TranslateEntity"),
        WorldCommand::RotateEntity { .. } => profile_span!("cmd.RotateEntity"),
        WorldCommand::ScaleEntity { .. } => profile_span!("cmd.ScaleEntity"),
        WorldCommand::PanCamera { .. } => profile_span!("cmd.PanCamera"),
        WorldCommand::MoveCameraForward { .. } => profile_span!("cmd.MoveCameraForward"),
        WorldCommand::AdjustVerticalFov { .. } => profile_span!("cmd.AdjustVerticalFov"),
        WorldCommand::AdjustBuildMoveDistance { .. } => {
            profile_span!("cmd.AdjustBuildMoveDistance")
        }
        WorldCommand::SetMovement { .. } => profile_span!("cmd.SetMovement"),
        WorldCommand::SetPlayMode(_) => profile_span!("cmd.SetPlayMode"),
        WorldCommand::ClearMovement => profile_span!("cmd.ClearMovement"),
        WorldCommand::SetGuides { .. } => profile_span!("cmd.SetGuides"),
        WorldCommand::Stop => profile_span!("cmd.Stop"),
    };
    match command {
        WorldCommand::Stop => return true,
        WorldCommand::CreateEntity {
            parent,
            name,
            model,
            transform,
        } => {
            if let Err(parent) = world.add_named_entity(parent, name, model, transform) {
                log::error!("无法创建实体：父实体索引 {} 不存在", parent.0);
            }
        }
        WorldCommand::RotateCamera { delta: [dx, dy] } => {
            view.write().unwrap().camera.rotate(dx, dy);
        }
        WorldCommand::TranslateEntity { id, delta } => {
            world.translate_entity(id, delta);
        }
        WorldCommand::RotateEntity { id, axis, angle } => {
            world.rotate_entity(id, axis, angle);
        }
        WorldCommand::ScaleEntity { id, axis, factor } => {
            world.scale_entity(id, axis, factor);
        }
        WorldCommand::PanCamera {
            delta: [dx, dy],
            viewport_height,
        } => {
            view.write().unwrap().camera.pan(dx, dy, viewport_height);
        }
        WorldCommand::MoveCameraForward { steps } => {
            view.write().unwrap().camera.move_forward(steps);
        }
        WorldCommand::AdjustVerticalFov { steps } => {
            view.write().unwrap().camera.adjust_fov(steps);
        }
        WorldCommand::AdjustBuildMoveDistance { steps } => {
            view.write()
                .unwrap()
                .camera
                .adjust_build_move_distance(steps);
        }
        WorldCommand::SetMovement { direction, active } => play.set_direction(direction, active),
        WorldCommand::SetPlayMode(mode) => {
            *play_mode = mode;
            if mode {
                play.clear();
            }
        }
        WorldCommand::ClearMovement => {
            play.clear();
            view.write().unwrap().camera.stop_play_movement();
        }
        WorldCommand::SetGuides { segments } => world.guides = Arc::from(segments),
    }
    false
}

fn advance_camera(view: &SharedView, dt: f32, play_mode: bool, play: &PlayMovement) {
    profile_scope!("world.camera_update", {
        let mut view = view.write().unwrap();
        view.camera.update(dt);
        if play_mode {
            let direction = play.direction(view.camera.direction());
            view.camera.update_play_movement(dt, direction);
        }
    });
}

fn build_trace_frame(
    world: &mut World,
    view: &SharedView,
    scene: &SharedScene,
    settings: PathTracingSettings,
    tone_map_peak: f32,
) -> Option<TraceFrame> {
    let (
        width,
        height,
        view_projection,
        camera_view,
        camera_position,
        camera_forward,
        pixels_per_world,
    ) = {
        let view = profile_scope!("world.view_read", { view.read().unwrap() });
        if view.width == 0 || view.height == 0 {
            return None;
        }
        (
            view.width,
            view.height,
            view.camera
                .view_projection(view.width as f32 / view.height as f32),
            view.camera.view(),
            view.camera.position(),
            view.camera.direction(),
            view.camera.pixels_per_world(),
        )
    };
    let revision = world.revision;
    let light = world.light;
    let guides = world.guides.clone();
    let geometry = profile_scope!("world.geometry", { world.geometry() });
    profile_scope!("world.publish_scene", {
        publish_scene(scene, revision, &geometry.entities, &geometry.nodes);
    });
    Some(TraceFrame {
        width,
        height,
        world_revision: revision,
        view_projection,
        camera_position,
        camera_forward,
        camera_view,
        pixels_per_world,
        triangles: geometry.triangles.clone(),
        materials: geometry.materials.clone(),
        textures: geometry.textures.clone(),
        bvh: geometry.bvh.clone(),
        light,
        settings,
        tone_map_peak,
        guides,
    })
}

/// 几何变化后把新的场景快照发布给业务层；修订号与实体几何都未变时不做任何事。
fn publish_scene(
    scene: &SharedScene,
    revision: u64,
    entities: &Arc<[EntityMesh]>,
    nodes: &Arc<[SceneNode]>,
) {
    let mut snapshot = scene.write().unwrap();
    if snapshot.revision != revision
        || !Arc::ptr_eq(&snapshot.entities, entities)
        || !Arc::ptr_eq(&snapshot.nodes, nodes)
    {
        *snapshot = Arc::new(SceneSnapshot {
            revision,
            entities: entities.clone(),
            nodes: nodes.clone(),
        });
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

    fn clear(&mut self) {
        *self = Self::default();
    }
}

#[cfg(test)]
mod tests {
    use super::{
        model::{GaussianChannel, Texture},
        *,
    };

    fn shared_view() -> SharedView {
        Arc::new(RwLock::new(ViewState::default()))
    }

    /// 打开视口并返回世界帧构建所需的固定参数。
    fn trace_frame_settings() -> (SharedView, PathTracingSettings, SharedScene) {
        let view = shared_view();
        {
            let mut view = view.write().unwrap();
            view.width = 800;
            view.height = 600;
        }
        (
            view,
            PathTracingSettings {
                reflections: 1,
                samples: 1,
                history_cap: 0,
                converge_blend_start: 0,
                converge_blend_span: 1,
            },
            SharedScene::default(),
        )
    }

    #[test]
    fn remembered_balance_only_applies_to_the_same_devices() {
        let balance = GpuBalanceState {
            devices: vec!["present".to_owned(), "compute".to_owned()],
            share: 0.62,
        };
        let same = ["present".to_owned(), "compute".to_owned()];
        assert_eq!(remembered_share_for(Some(&balance), &same), Some(0.62));
        let reordered = ["compute".to_owned(), "present".to_owned()];
        assert_eq!(remembered_share_for(Some(&balance), &reordered), None);
        assert_eq!(remembered_share_for(None, &same), None);
    }

    #[test]
    fn camera_motion_commands_apply_semantic_operations() {
        let mut world = World::default();
        let view = shared_view();
        let mut play = PlayMovement::default();
        let mut play_mode = false;
        let initial_view = view.read().unwrap().camera.view();

        apply_command(
            &mut world,
            &view,
            &mut play,
            &mut play_mode,
            WorldCommand::RotateCamera { delta: [3.0, 2.0] },
        );
        apply_command(
            &mut world,
            &view,
            &mut play,
            &mut play_mode,
            WorldCommand::PanCamera {
                delta: [4.0, 2.0],
                viewport_height: 800.0,
            },
        );
        apply_command(
            &mut world,
            &view,
            &mut play,
            &mut play_mode,
            WorldCommand::MoveCameraForward { steps: 1.0 },
        );
        advance_camera(&view, 0.1, play_mode, &play);

        assert_ne!(view.read().unwrap().camera.view(), initial_view);
    }

    #[test]
    fn lens_and_build_commands_change_camera_settings() {
        let mut world = World::default();
        let view = shared_view();
        let mut play = PlayMovement::default();
        let mut play_mode = false;
        let (initial_distance, initial_fovb) = {
            let view = view.read().unwrap();
            (view.camera.build_move_distance(), view.camera.fovb())
        };
        apply_command(
            &mut world,
            &view,
            &mut play,
            &mut play_mode,
            WorldCommand::AdjustBuildMoveDistance { steps: 1.0 },
        );
        apply_command(
            &mut world,
            &view,
            &mut play,
            &mut play_mode,
            WorldCommand::AdjustVerticalFov { steps: 1.0 },
        );

        {
            let view = view.read().unwrap();
            assert!((view.camera.build_move_distance() - initial_distance - 0.01).abs() < 1e-6);
            assert_eq!(view.camera.fovb(), initial_fovb);
        }
        advance_camera(&view, 1.0, false, &play);
        assert!(view.read().unwrap().camera.fovb() > initial_fovb);
    }

    #[test]
    fn play_movement_is_camera_relative_and_diagonals_are_normalized() {
        let mut world = World::default();
        let view = shared_view();
        let mut play = PlayMovement::default();
        let mut play_mode = false;
        apply_command(
            &mut world,
            &view,
            &mut play,
            &mut play_mode,
            WorldCommand::SetPlayMode(true),
        );
        for direction in [MovementDirection::Forward, MovementDirection::Right] {
            apply_command(
                &mut world,
                &view,
                &mut play,
                &mut play_mode,
                WorldCommand::SetMovement {
                    direction,
                    active: true,
                },
            );
        }

        let direction = play.direction(glam::Vec3::NEG_Z);
        assert!((direction.length() - 1.0).abs() < 1e-6);
        assert!(direction.x > 0.0);
        assert!(direction.z < 0.0);

        apply_command(
            &mut world,
            &view,
            &mut play,
            &mut play_mode,
            WorldCommand::ClearMovement,
        );
        assert_eq!(play.direction(glam::Vec3::NEG_Z), glam::Vec3::ZERO);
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

        let nodes = world.scene_nodes();
        assert_eq!(
            nodes[1].world_transform.transform_point3(glam::Vec3::ZERO),
            glam::Vec3::new(2.0, 3.0, 0.0),
            "场景节点携带累积后的世界变换，供编辑器把手定位"
        );
    }

    #[test]
    fn create_entity_commands_add_entities_to_the_world() {
        let mut world = World::default();
        let view = shared_view();
        let mut play = PlayMovement::default();
        let mut play_mode = false;
        apply_command(
            &mut world,
            &view,
            &mut play,
            &mut play_mode,
            WorldCommand::CreateEntity {
                parent: None,
                name: "Cube".to_owned(),
                model: Model::Mesh(MeshModel::unit_cube()),
                transform: Transform::default(),
            },
        );

        assert_eq!(world.entities.len(), 1);
        assert_eq!(world.entities[0].name, "Cube");
        assert_eq!(world.mesh_instances().len(), 1);
    }

    #[test]
    fn create_entity_commands_attach_children_to_the_given_parent() {
        let mut world = World::default();
        let view = shared_view();
        let mut play = PlayMovement::default();
        let mut play_mode = false;
        for (parent, name) in [(None, "Cube"), (Some(EntityId::from_index(0)), "Sphere")] {
            apply_command(
                &mut world,
                &view,
                &mut play,
                &mut play_mode,
                WorldCommand::CreateEntity {
                    parent,
                    name: name.to_owned(),
                    model: Model::Mesh(MeshModel::unit_cube()),
                    transform: Transform::default(),
                },
            );
        }

        let nodes = world.scene_nodes();
        assert_eq!(nodes.len(), 2);
        assert_eq!(nodes[0].name, "Cube");
        assert_eq!(nodes[0].depth, 0);
        assert_eq!(nodes[1].name, "Sphere");
        assert_eq!(nodes[1].depth, 1);
        assert_eq!(
            world.entities[EntityId::from_index(0).index()].first_child,
            Some(EntityId::from_index(1))
        );
    }

    #[test]
    fn translate_entity_applies_world_space_deltas_through_the_parent_rotation() {
        let mut world = World::default();
        let view = shared_view();
        let mut play = PlayMovement::default();
        let mut play_mode = false;
        let parent = world
            .add_entity(
                None,
                Model::Mesh(MeshModel::unit_cube()),
                Transform {
                    rotation: glam::Quat::from_rotation_z(std::f32::consts::FRAC_PI_2).to_array(),
                    ..Transform::default()
                },
            )
            .unwrap();
        let child = world
            .add_entity(
                Some(parent),
                Model::Mesh(MeshModel::unit_cube()),
                Transform {
                    translation: [1.0, 0.0, 0.0],
                    ..Transform::default()
                },
            )
            .unwrap();
        let before = world.scene_nodes()[1]
            .world_transform
            .transform_point3(glam::Vec3::ZERO);
        assert!((before - glam::Vec3::new(0.0, 1.0, 0.0)).length() < 1e-5);
        let revision = world.revision;

        apply_command(
            &mut world,
            &view,
            &mut play,
            &mut play_mode,
            WorldCommand::TranslateEntity {
                id: child,
                delta: glam::Vec3::X,
            },
        );

        let after = world.scene_nodes()[1]
            .world_transform
            .transform_point3(glam::Vec3::ZERO);
        assert!((after - (before + glam::Vec3::X)).length() < 1e-5);
        assert_eq!(world.revision, revision + 1);
    }

    #[test]
    fn rotate_entity_rotates_around_a_world_axis() {
        let mut world = World::default();
        let view = shared_view();
        let mut play = PlayMovement::default();
        let mut play_mode = false;
        let parent_rotation = glam::Quat::from_rotation_z(std::f32::consts::FRAC_PI_2);
        let parent = world
            .add_entity(
                None,
                Model::Mesh(MeshModel::unit_cube()),
                Transform {
                    rotation: parent_rotation.to_array(),
                    ..Transform::default()
                },
            )
            .unwrap();
        let child = world
            .add_entity(
                Some(parent),
                Model::Mesh(MeshModel::unit_cube()),
                Transform::default(),
            )
            .unwrap();

        apply_command(
            &mut world,
            &view,
            &mut play,
            &mut play_mode,
            WorldCommand::RotateEntity {
                id: child,
                axis: glam::Vec3::X,
                angle: std::f32::consts::FRAC_PI_2,
            },
        );

        let (_, world_rotation, translation) = world.scene_nodes()[1]
            .world_transform
            .to_scale_rotation_translation();
        let expected = glam::Quat::from_rotation_x(std::f32::consts::FRAC_PI_2) * parent_rotation;
        assert!((world_rotation * glam::Vec3::Y - expected * glam::Vec3::Y).length() < 1e-5);
        assert!(translation.length() < 1e-5);
    }

    #[test]
    fn scale_entity_multiplies_local_axis_scale_and_ignores_invalid_factors() {
        let mut world = World::default();
        let view = shared_view();
        let mut play = PlayMovement::default();
        let mut play_mode = false;
        let id = world
            .add_entity(
                None,
                Model::Mesh(MeshModel::unit_cube()),
                Transform::default(),
            )
            .unwrap();

        apply_command(
            &mut world,
            &view,
            &mut play,
            &mut play_mode,
            WorldCommand::ScaleEntity {
                id,
                axis: 0,
                factor: 2.0,
            },
        );
        assert_eq!(world.entities[id.index()].transform.scale, [2.0, 1.0, 1.0]);

        let revision = world.revision;
        apply_command(
            &mut world,
            &view,
            &mut play,
            &mut play_mode,
            WorldCommand::ScaleEntity {
                id,
                axis: 0,
                factor: 0.0,
            },
        );
        assert_eq!(world.entities[id.index()].transform.scale, [2.0, 1.0, 1.0]);
        assert_eq!(world.revision, revision, "无效倍率不改变世界");

        apply_command(
            &mut world,
            &view,
            &mut play,
            &mut play_mode,
            WorldCommand::ScaleEntity {
                id,
                axis: 0,
                factor: 1.0e-9,
            },
        );
        assert_eq!(
            world.entities[id.index()].transform.scale[0],
            MIN_ENTITY_SCALE
        );
    }

    /// 引导线命令只替换覆盖层数据：世界修订号与几何不受影响，每个帧快照带上同一份线段。
    #[test]
    fn set_guides_command_replaces_the_overlay_segments_of_every_frame() {
        let mut world = World::default();
        let (view, settings, scene) = trace_frame_settings();
        let mut play = PlayMovement::default();
        let mut play_mode = false;
        let segment = GuideSegment {
            start: glam::Vec3::new(-1.0, 0.0, 0.0),
            end: glam::Vec3::new(1.0, 0.0, 0.0),
            color: [1.0, 0.5, 0.25],
            width: 2.0,
            always_on_top: false,
        };
        let revision = world.revision;

        apply_command(
            &mut world,
            &view,
            &mut play,
            &mut play_mode,
            WorldCommand::SetGuides {
                segments: vec![segment],
            },
        );
        let frame = build_trace_frame(&mut world, &view, &scene, settings, 1.0).unwrap();
        assert_eq!(frame.guides.as_ref(), [segment]);
        assert_eq!(frame.world_revision, revision);
        assert_eq!(
            frame.pixels_per_world,
            view.read().unwrap().camera.pixels_per_world()
        );

        apply_command(
            &mut world,
            &view,
            &mut play,
            &mut play_mode,
            WorldCommand::SetGuides {
                segments: Vec::new(),
            },
        );
        let frame = build_trace_frame(&mut world, &view, &scene, settings, 1.0).unwrap();
        assert!(frame.guides.is_empty());
    }

    /// 场景快照按实体发布世界空间顶点与三角索引，供业务层拾取与生成引导线。
    #[test]
    fn scene_snapshot_publishes_world_space_meshes_per_entity() {
        let mut world = World::default();
        let (view, settings, scene) = trace_frame_settings();
        let id = world
            .add_entity(
                None,
                Model::Mesh(MeshModel::unit_cube()),
                Transform {
                    translation: [2.0, 3.0, 4.0],
                    ..Transform::default()
                },
            )
            .unwrap();

        build_trace_frame(&mut world, &view, &scene, settings, 1.0).unwrap();

        let snapshot = scene.read().unwrap().clone();
        assert_eq!(snapshot.revision, world.revision);
        let entity = snapshot.entity(id).expect("快照按实体发布网格");
        assert_eq!(entity.positions.len(), 24);
        assert_eq!(entity.positions[0], glam::Vec3::new(2.5, 2.5, 3.5));
        assert_eq!(entity.indices.len(), 36);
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
    fn build_geometry_includes_world_transforms_and_materials() {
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

        let geometry = world.build_geometry();

        assert_eq!(geometry.triangles.len(), 12);
        assert_eq!(geometry.materials.len(), 12);
        assert_eq!(geometry.materials[0].reflection[0], REFLECTION_MODE_DIFFUSE);
        assert_eq!(geometry.materials[0].reflectance, [0.85, 0.55, 0.35, 0.0]);
        assert_eq!(geometry.triangles[0].a[0], 2.5);
        assert_eq!(geometry.triangles[0].a[1], 2.5);
        assert_eq!(geometry.triangles[0].a[2], 3.5);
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

    fn solid_texture(width: u32, height: u32, rgba: [u8; 4]) -> Texture {
        let pixels = rgba
            .iter()
            .copied()
            .cycle()
            .take(width as usize * height as usize * 4)
            .collect();
        Texture {
            width,
            height,
            pixels,
        }
    }

    #[test]
    fn surface_maps_upload_once_per_entity_and_reach_every_material() {
        let mut cube = MeshModel::unit_cube();
        cube.surface = Surface {
            normals: NormalSource::Map(solid_texture(2, 2, [128, 128, 255, 0])),
            reflections: ReflectionSource::Map {
                channels: Box::new([
                    GaussianChannel {
                        texture: solid_texture(2, 2, [64, 0, 128, 255]),
                        reflectance: 0.2,
                    },
                    GaussianChannel {
                        texture: solid_texture(2, 2, [96, 32, 160, 0]),
                        reflectance: 0.4,
                    },
                    GaussianChannel {
                        texture: solid_texture(2, 2, [32, 64, 192, 0]),
                        reflectance: 0.6,
                    },
                ]),
            },
        };
        let mut world = World::default();
        world
            .add_entity(None, Model::Mesh(cube), Transform::default())
            .unwrap();

        let geometry = world.build_geometry();

        assert_eq!(geometry.textures.infos.len(), 4);
        assert_eq!(geometry.textures.pixels.len(), 4 * 4);
        assert_eq!(geometry.textures.weights.len(), 4 * 4 * 2);
        assert_eq!(geometry.materials.len(), 12);
        for material in &geometry.materials {
            assert_eq!(material.normals, [NORMAL_MODE_MAP, 0, 0, 0]);
            assert_eq!(material.reflection, [REFLECTION_MODE_MAP, 1, 2, 3]);
            assert_eq!(material.reflectance, [0.2, 0.4, 0.6, 0.0]);
        }
    }
}
