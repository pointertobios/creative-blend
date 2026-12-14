use std::sync::{Arc, RwLock};

use cbl_path_tracer::{GuideSegment, PathTracingSettings};
use glam::Vec3;

use super::*;
use crate::{
    gui_state::GpuBalanceState,
    world::{
        EntityId, MIN_ENTITY_SCALE, MeshModel, Model, MovementDirection, SharedScene, SharedView,
        Transform, ViewState, World, WorldCommand,
    },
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
    let weights = vec![0.62, 0.38];
    let balance = GpuBalanceState {
        devices: vec!["present".to_owned(), "compute".to_owned()],
        weights: weights.clone(),
    };
    let same = ["present".to_owned(), "compute".to_owned()];
    assert_eq!(remembered_weights_for(Some(&balance), &same), Some(weights));
    let reordered = ["compute".to_owned(), "present".to_owned()];
    assert_eq!(remembered_weights_for(Some(&balance), &reordered), None);
    assert_eq!(remembered_weights_for(None, &same), None);

    let mismatched = GpuBalanceState {
        devices: same.to_vec(),
        weights: vec![1.0],
    };
    assert_eq!(remembered_weights_for(Some(&mismatched), &same), None);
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
fn view_commands_apply_without_a_world_object() {
    let view = shared_view();
    let mut play = PlayMovement::default();
    let mut play_mode = false;
    let initial_view = view.read().unwrap().camera.view();

    apply_view_command(
        &view,
        &mut play,
        &mut play_mode,
        WorldCommand::RotateCamera { delta: [3.0, 2.0] },
    );

    assert_ne!(view.read().unwrap().camera.view(), initial_view);
}

#[test]
fn only_world_mutations_require_the_world_object() {
    let id = EntityId::from_index(0);
    let view_commands = [
        WorldCommand::RotateCamera { delta: [0.1, 0.2] },
        WorldCommand::PanCamera {
            delta: [0.1, 0.2],
            viewport_height: 600.0,
        },
        WorldCommand::MoveCameraForward { steps: 1.0 },
        WorldCommand::AdjustVerticalFov { steps: 1.0 },
        WorldCommand::AdjustBuildMoveDistance { steps: 1.0 },
        WorldCommand::SetMovement {
            direction: MovementDirection::Forward,
            active: true,
        },
        WorldCommand::SetPlayMode(true),
        WorldCommand::ClearMovement,
        WorldCommand::Stop,
    ];
    for command in view_commands {
        assert!(
            !needs_world(&command),
            "相机与移动命令应在阻塞任务运行期间立即应用"
        );
    }

    let world_commands = [
        WorldCommand::CreateEntity {
            parent: None,
            name: "cube".to_owned(),
            model: Model::Mesh(MeshModel::unit_cube()),
            transform: Transform::default(),
        },
        WorldCommand::TranslateEntity { id, delta: Vec3::X },
        WorldCommand::RotateEntity {
            id,
            axis: Vec3::Y,
            angle: 0.5,
        },
        WorldCommand::ScaleEntity {
            id,
            axis: 0,
            factor: 2.0,
        },
        WorldCommand::SetGuides {
            segments: Vec::new(),
        },
    ];
    for command in world_commands {
        assert!(
            needs_world(&command),
            "世界命令必须等取回世界对象之后再应用"
        );
    }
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

    assert_eq!(world.tree.entities.len(), 1);
    assert_eq!(world.tree.entities[0].name, "Cube");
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
        world.tree.entities[EntityId::from_index(0).index()].first_child,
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
    assert_eq!(
        world.tree.entities[id.index()].transform.scale,
        [2.0, 1.0, 1.0]
    );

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
    assert_eq!(
        world.tree.entities[id.index()].transform.scale,
        [2.0, 1.0, 1.0]
    );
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
        world.tree.entities[id.index()].transform.scale[0],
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
    assert_eq!(frame.scene.world_revision, revision);
    assert_eq!(
        frame.view.camera.pixels_per_world,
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
