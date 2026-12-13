use super::*;
use crate::{
    app::test_app,
    gui::{GuiInputEvent, GuiLayer, GuiRect},
    world::{EntityMesh, SceneNode},
};

#[test]
fn play_mode_sends_no_guide_segments() {
    let (world_commands, mut receiver) = tokio::sync::mpsc::unbounded_channel();
    let mut app = test_app(None);
    app.world.task.commands = Some(world_commands);
    let id = EntityId::from_index(0);
    let positions = [
        glam::Vec3::new(-1.0, 0.0, -2.0),
        glam::Vec3::new(1.0, 0.0, -2.0),
        glam::Vec3::new(0.0, 1.0, -2.0),
    ];
    *app.world.scene.write().unwrap() = Arc::new(SceneSnapshot {
        revision: 1,
        entities: Arc::from([EntityMesh {
            id,
            positions: Arc::from(positions),
            indices: Arc::from([0, 1, 2]),
        }]),
        nodes: Arc::from([SceneNode {
            id,
            name: "Entity".to_owned(),
            depth: 0,
            world_transform: glam::Mat4::IDENTITY,
        }]),
    });
    app.world.editor.selection.click(Some(id));

    app.world.camera.play_mode = true;
    app.refresh_guides();
    assert!(matches!(
        receiver.try_recv(),
        Ok(WorldCommand::SetGuides { segments }) if segments.is_empty()
    ));

    app.world.camera.play_mode = false;
    app.refresh_guides();
    assert!(matches!(
        receiver.try_recv(),
        Ok(WorldCommand::SetGuides { segments }) if segments.len() == 3
    ));
}

#[test]
fn edit_mode_selects_outline_or_grid_segments() {
    let (world_commands, mut receiver) = tokio::sync::mpsc::unbounded_channel();
    let mut app = test_app(None);
    app.world.task.commands = Some(world_commands);
    let id = EntityId::from_index(0);
    *app.world.scene.write().unwrap() = Arc::new(SceneSnapshot {
        revision: 1,
        entities: Arc::from([EntityMesh {
            id,
            positions: Arc::from([
                glam::Vec3::new(-1.0, -1.0, 0.0),
                glam::Vec3::new(1.0, -1.0, 0.0),
                glam::Vec3::new(1.0, 1.0, 0.0),
                glam::Vec3::new(-1.0, 1.0, 0.0),
            ]),
            indices: Arc::from([0, 1, 2, 0, 2, 3]),
        }]),
        nodes: Arc::from([SceneNode {
            id,
            name: "Quad".to_owned(),
            depth: 0,
            world_transform: glam::Mat4::IDENTITY,
        }]),
    });
    app.world.editor.selection.click(Some(id));

    app.world.editor.mode = EditMode::Normal;
    app.refresh_guides();
    assert!(matches!(
        receiver.try_recv(),
        Ok(WorldCommand::SetGuides { segments }) if segments.len() == 4
    ));

    app.world.editor.mode = EditMode::Vertex;
    app.refresh_guides();
    assert!(matches!(
        receiver.try_recv(),
        Ok(WorldCommand::SetGuides { segments }) if segments.len() == 5
    ));

    app.world.editor.mode = EditMode::Position;
    app.refresh_guides();
    assert!(matches!(
        receiver.try_recv(),
        Ok(WorldCommand::SetGuides { segments }) if segments.len() == 4
    ));
}

#[test]
fn raster_camera_comes_from_the_published_world_frame() {
    let camera = FrameCamera {
        view_projection: glam::Mat4::from_scale(glam::Vec3::splat(2.0)),
        view: glam::Mat4::from_translation(glam::Vec3::new(1.0, 2.0, 3.0)),
        position: glam::Vec3::new(4.0, 5.0, 6.0),
        direction: glam::Vec3::NEG_Z,
        pixels_per_world: 42.0,
    };
    let (view, view_matrix) =
        camera_guide_view(&camera, [800, 600], [0, 0, 800, 600]).expect("尺寸一致");
    assert_eq!(view.view_projection, camera.view_projection);
    assert_eq!(view.viewport, [800.0, 600.0]);
    assert_eq!(view.position, camera.position);
    assert_eq!(view.direction, camera.direction);
    assert_eq!(view.pixels_per_world, camera.pixels_per_world);
    assert_eq!(view_matrix, camera.view);
    assert!(camera_guide_view(&camera, [800, 600], [0, 0, 1024, 600]).is_none());
}

#[test]
fn play_mode_disables_the_gui_and_exit_reenables_it() {
    let mut app = test_app(Some(GuiLayer::new(1280, 800)));
    app.enter_play_mode();
    assert!(app.world.camera.play_mode);
    assert!(!app.interface.layer.as_ref().unwrap().is_enabled());

    app.exit_play_mode();
    assert!(!app.world.camera.play_mode);
    assert!(app.interface.layer.as_ref().unwrap().is_enabled());
}

#[test]
fn gui_focus_is_cleared_only_when_world_commands_are_forwarded() {
    let mut gui = GuiLayer::new(200, 100);
    let region = gui.declare_region(GuiRect::new(0.0, 0.0, 40.0, 40.0), true);
    assert!(gui.route_event(
        [10.0, 10.0],
        GuiInputEvent::PointerButton {
            button: MouseButton::Left,
            state: ElementState::Pressed,
        },
    ));
    let mut app = test_app(Some(gui));
    assert_eq!(
        app.interface.layer.as_ref().unwrap().focused_path().last(),
        Some(&region)
    );

    app.forward_world_commands(Vec::new());

    assert_eq!(
        app.interface.layer.as_ref().unwrap().focused_path().last(),
        Some(&region)
    );

    app.forward_world_commands(vec![WorldCommand::MoveCameraForward { steps: 1.0 }]);

    assert!(
        app.interface
            .layer
            .as_ref()
            .unwrap()
            .focused_path()
            .is_empty()
    );
}

fn scene_with_nodes(nodes: &[(&str, u32)]) -> Arc<SceneSnapshot> {
    Arc::new(SceneSnapshot {
        revision: 1,
        entities: Arc::from([]),
        nodes: nodes
            .iter()
            .enumerate()
            .map(|(index, (name, depth))| SceneNode {
                id: EntityId::from_index(index as u32),
                name: (*name).to_owned(),
                depth: *depth,
                world_transform: glam::Mat4::IDENTITY,
            })
            .collect(),
    })
}

#[test]
fn dragging_a_hovered_handle_sends_entity_transform_commands() {
    let mut app = test_app(Some(GuiLayer::new(1280, 800)));
    let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();
    app.world.task.commands = Some(sender);
    let id = EntityId::from_index(0);
    *app.world.scene.write().unwrap() = scene_with_nodes(&[("Cube", 0)]);
    app.world.editor.selection.click(Some(id));
    app.world.editor.mode = EditMode::Position;

    let viewport = app.interface.layer.as_ref().unwrap().viewport_physical();
    let view = app.guide_view(viewport);
    let handle = gizmo::gizmo(app.world.editor.mode, glam::Mat4::IDENTITY, &view).unwrap();
    let local = view
        .project(handle.origin + handle.axes[0] * (handle.size * 0.6))
        .unwrap();
    let start = [local[0] + viewport[0] as f32, local[1] + viewport[1] as f32];
    app.window.cursor = Some(winit::dpi::PhysicalPosition::new(
        start[0] as f64,
        start[1] as f64,
    ));
    app.world.editor.hover = RasterHover {
        gizmo: Some(0),
        axis: None,
    };

    assert!(app.press_gizmo_handle());
    assert!(matches!(
        app.world.editor.gizmo,
        Some(GizmoInteraction::Pressed { .. })
    ));
    assert_eq!(
        app.pointer_icon(),
        winit::window::CursorIcon::Default,
        "按下本身不进入拖动样式"
    );
    assert!(receiver.try_recv().is_err(), "按下本身不发送世界命令");

    assert!(
        !app.advance_gizmo_interaction(start),
        "没有位移时保持按下状态"
    );
    assert!(matches!(
        app.world.editor.gizmo,
        Some(GizmoInteraction::Pressed { .. })
    ));

    assert!(app.advance_gizmo_interaction([start[0] + 24.0, start[1]]));
    assert_eq!(app.pointer_icon(), winit::window::CursorIcon::Grabbing);
    match receiver.try_recv() {
        Ok(WorldCommand::TranslateEntity { id: got, delta }) => {
            assert_eq!(got, id);
            assert!(delta.x > 0.0);
            assert!(delta.y.abs() < 1e-6 && delta.z.abs() < 1e-6);
        }
        other => panic!("expected a translation command, got {other:?}"),
    }
}

#[test]
fn pressing_without_a_hovered_handle_does_not_start_a_gizmo_drag() {
    let mut app = test_app(Some(GuiLayer::new(1280, 800)));
    *app.world.scene.write().unwrap() = scene_with_nodes(&[("Cube", 0)]);
    app.world
        .editor
        .selection
        .click(Some(EntityId::from_index(0)));
    app.world.editor.mode = EditMode::Position;
    app.window.cursor = Some(winit::dpi::PhysicalPosition::new(400.0, 400.0));

    assert!(!app.press_gizmo_handle());
    assert!(app.world.editor.gizmo.is_none());
}

#[test]
fn tree_rows_select_the_entity_at_the_same_index() {
    let mut app = test_app(Some(GuiLayer::new(1280, 800)));
    let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();
    app.world.task.commands = Some(sender);
    *app.world.scene.write().unwrap() = scene_with_nodes(&[("Cube", 0), ("Sphere", 1)]);
    let cube = EntityId::from_index(0);
    let sphere = EntityId::from_index(1);

    assert!(app.select_tree_row(1));
    assert!(app.world.editor.selection.is_selected(sphere));
    assert!(!app.world.editor.selection.is_selected(cube));
    assert!(matches!(
        receiver.try_recv(),
        Ok(WorldCommand::SetGuides { segments }) if segments.is_empty()
    ));

    assert!(!app.select_tree_row(7), "没有对应实体的行不改变选中");
    assert!(app.world.editor.selection.is_selected(sphere));
}

#[test]
fn folding_a_parent_hides_its_descendants_from_the_tree() {
    let mut app = test_app(Some(GuiLayer::new(1280, 800)));
    *app.world.scene.write().unwrap() =
        scene_with_nodes(&[("Cube", 0), ("Sphere", 1), ("Ground", 0)]);
    let scene = app.world.scene.read().unwrap().clone();
    let names = |app: &App| -> Vec<String> {
        let scene = app.world.scene.read().unwrap().clone();
        app.entity_tree_rows(&scene)
            .iter()
            .map(|row| row.name.to_owned())
            .collect()
    };
    assert_eq!(names(&app), ["Cube", "Sphere", "Ground"]);
    assert!(app.entity_tree_rows(&scene)[0].has_children);

    assert!(app.toggle_tree_row(0));
    assert_eq!(names(&app), ["Cube", "Ground"]);
    assert!(app.entity_tree_rows(&scene)[0].collapsed);

    assert!(
        app.select_tree_row(1),
        "折叠后第 2 行对应 Ground 而不是被藏起的 Sphere"
    );
    assert!(
        app.world
            .editor
            .selection
            .is_selected(EntityId::from_index(2))
    );

    assert!(!app.toggle_tree_row(1), "叶子行没有子树可折叠");
    assert!(app.toggle_tree_row(0));
    assert_eq!(names(&app), ["Cube", "Sphere", "Ground"]);
}

#[test]
fn revealing_an_entity_expands_only_its_parent_chain() {
    let mut app = test_app(Some(GuiLayer::new(1280, 800)));
    *app.world.scene.write().unwrap() =
        scene_with_nodes(&[("A", 0), ("B", 1), ("C", 2), ("D", 0), ("E", 1)]);
    let a = EntityId::from_index(0);
    let d = EntityId::from_index(3);
    app.world.editor.collapsed.extend([a, d]);

    let scene = app.world.scene.read().unwrap().clone();
    app.reveal_entity(&scene, EntityId::from_index(2));

    assert!(
        !app.world.editor.collapsed.contains(&a),
        "选中实体的祖先被展开"
    );
    assert!(
        app.world.editor.collapsed.contains(&d),
        "无关实体的折叠状态不变"
    );
    let names: Vec<&str> = app
        .entity_tree_rows(&scene)
        .iter()
        .map(|row| row.name)
        .collect();
    assert_eq!(names, ["A", "B", "C", "D"]);
}

#[test]
fn pending_children_wait_for_their_parent_and_are_created_once() {
    let mut app = test_app(Some(GuiLayer::new(1280, 800)));
    let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();
    app.world.task.commands = Some(sender);
    app.world.editor.pending = pending_entities();

    app.spawn_pending_entities(&SceneSnapshot::default());
    assert!(receiver.try_recv().is_err(), "父实体还不存在");

    let cube = scene_with_nodes(&[("Cube", 0)]);
    app.spawn_pending_entities(&cube);
    match receiver.try_recv() {
        Ok(WorldCommand::CreateEntity { parent, name, .. }) => {
            assert_eq!(parent, Some(EntityId::from_index(0)));
            assert_eq!(name, "Sphere");
        }
        other => panic!("expected a sphere creation command, got {other:?}"),
    }
    app.spawn_pending_entities(&cube);
    assert!(receiver.try_recv().is_err(), "同一次创建只发送一次");
    assert_eq!(app.world.editor.pending.len(), 1);

    app.spawn_pending_entities(&scene_with_nodes(&[("Cube", 0), ("Sphere", 1)]));
    assert!(app.world.editor.pending.is_empty(), "子实体出现后不再等待");
}
