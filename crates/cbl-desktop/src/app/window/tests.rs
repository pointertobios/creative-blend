use super::*;
use crate::{
    app::{move_cursor_to, test_app},
    gui::{GuiLayer, SidebarSide},
};

#[test]
fn winit_events_map_to_semantic_world_commands() {
    let drag_context = WinitInputContext {
        drag_button: Some(MouseButton::Right),
        pointer_delta: Some([2.0, -3.0]),
        viewport_height: 800.0,
        ..WinitInputContext::default()
    };
    let cursor_event = WindowEvent::CursorMoved {
        device_id: winit::event::DeviceId::dummy(),
        position: PhysicalPosition::new(1.0, 1.0),
    };
    assert!(matches!(
        world_commands_from_window_event(&cursor_event, drag_context).as_slice(),
        [WorldCommand::RotateCamera { delta: [2.0, -3.0] }]
    ));

    let wheel_event = WindowEvent::MouseWheel {
        device_id: winit::event::DeviceId::dummy(),
        delta: MouseScrollDelta::LineDelta(0.0, 2.0),
        phase: winit::event::TouchPhase::Moved,
    };
    assert!(matches!(
        world_commands_from_window_event(&wheel_event, drag_context).as_slice(),
        [WorldCommand::MoveCameraForward { steps: 2.0 }]
    ));
    assert!(
        world_commands_from_window_event(&cursor_event, WinitInputContext::default()).is_empty()
    );
    let click_event = WindowEvent::MouseInput {
        device_id: winit::event::DeviceId::dummy(),
        state: ElementState::Pressed,
        button: MouseButton::Left,
    };
    assert!(world_commands_from_window_event(&click_event, drag_context).is_empty());
    assert_eq!(
        movement_direction(KeyCode::KeyW),
        Some(MovementDirection::Forward)
    );
    let motion_event = DeviceEvent::MouseMotion { delta: (1.5, -2.0) };
    assert!(matches!(
        world_commands_from_device_event(
            &motion_event,
            WinitInputContext {
                play_mode: true,
                mouse_captured: true,
                ..WinitInputContext::default()
            }
        )
        .as_slice(),
        [WorldCommand::RotateCamera { delta: [1.5, -2.0] }]
    ));
}

#[test]
fn window_resize_direction_covers_edges_corners_and_the_interior() {
    use ResizeDirection::{East, North, NorthEast, NorthWest, South, SouthEast, SouthWest, West};

    let size = [1000.0, 800.0];
    assert_eq!(resize_direction_at(size, 1.0, [3.0, 400.0]), Some(West));
    assert_eq!(resize_direction_at(size, 1.0, [997.0, 400.0]), Some(East));
    assert_eq!(resize_direction_at(size, 1.0, [500.0, 3.0]), Some(North));
    assert_eq!(resize_direction_at(size, 1.0, [500.0, 797.0]), Some(South));
    assert_eq!(resize_direction_at(size, 1.0, [2.0, 2.0]), Some(NorthWest));
    assert_eq!(
        resize_direction_at(size, 1.0, [998.0, 2.0]),
        Some(NorthEast)
    );
    assert_eq!(
        resize_direction_at(size, 1.0, [2.0, 798.0]),
        Some(SouthWest)
    );
    assert_eq!(
        resize_direction_at(size, 1.0, [998.0, 798.0]),
        Some(SouthEast)
    );
    assert_eq!(resize_direction_at(size, 1.0, [500.0, 400.0]), None);
    assert_eq!(resize_direction_at(size, 1.0, [-3.0, 400.0]), None);
    assert_eq!(resize_direction_at(size, 1.0, [1000.0, 400.0]), None);

    assert_eq!(resize_direction_at(size, 2.0, [10.0, 400.0]), Some(West));
    assert_eq!(resize_direction_at(size, 2.0, [17.0, 400.0]), None);
}

#[test]
fn window_move_waits_for_movement_before_starting() {
    let mut app = test_app(Some(GuiLayer::new(1280, 800)));
    app.window.wait_for_drag(WindowDragPress::Move {
        start: [10.0, 10.0],
    });

    assert!(app.update_window_drag([10.5, 10.5]));
    assert!(app.window.waiting_for_drag());
    assert!(!app.window.dragging());

    assert!(app.update_window_drag([20.0, 10.0]));
    assert!(!app.window.waiting_for_drag());
    assert!(!app.window.dragging());
}

#[test]
fn window_geometry_is_stored_only_when_the_window_has_a_position_and_size() {
    assert_eq!(
        stored_window_geometry(Some([-40, 60]), [1440, 900]),
        Some(WindowGeometry {
            x: -40,
            y: 60,
            width: 1440,
            height: 900,
        })
    );
    assert_eq!(
        stored_window_geometry(None, [1440, 900]),
        None,
        "平台不提供位置时不保存"
    );
    assert_eq!(
        stored_window_geometry(Some([0, 0]), [0, 900]),
        None,
        "最小化时尺寸为 0，不保存"
    );
}

#[test]
fn window_attributes_restore_the_saved_geometry() {
    let saved = WindowGeometry {
        x: 120,
        y: 80,
        width: 1600,
        height: 1000,
    };
    let restored = attributes(Some(saved));
    assert_eq!(
        restored.inner_size,
        Some(PhysicalSize::new(1600, 1000).into())
    );
    assert_eq!(
        restored.position,
        Some(PhysicalPosition::new(120, 80).into())
    );

    let initial = attributes(None);
    assert_eq!(initial.inner_size, Some(INITIAL_SIZE.into()));
    assert_eq!(initial.position, None);
}

#[test]
fn hovering_a_sidebar_handle_shows_the_resize_cursor() {
    let mut app = test_app(Some(GuiLayer::new(1280, 800)));
    let handle = app
        .interface
        .layer
        .as_ref()
        .unwrap()
        .shell()
        .handle(SidebarSide::Right);
    move_cursor_to(
        &mut app,
        [(handle.x + 1.0) as f64, (handle.y + 40.0) as f64],
    );
    assert_eq!(app.pointer_icon(), CursorIcon::ColResize);

    let sidebar = app.interface.layer.as_ref().unwrap().shell().right_sidebar;
    move_cursor_to(
        &mut app,
        [
            (sidebar.x + sidebar.width * 0.5) as f64,
            (sidebar.y + 40.0) as f64,
        ],
    );
    assert_eq!(app.pointer_icon(), CursorIcon::Default);

    let viewport = app.interface.layer.as_ref().unwrap().shell().viewport;
    move_cursor_to(
        &mut app,
        [(viewport.x + 20.0) as f64, (viewport.y + 20.0) as f64],
    );
    assert_eq!(app.pointer_icon(), CursorIcon::Default);
}

#[test]
fn dragging_a_sidebar_keeps_the_resize_cursor_away_from_the_handle() {
    let mut app = test_app(Some(GuiLayer::new(1280, 800)));
    move_cursor_to(&mut app, [400.0, 400.0]);
    app.interface.sidebar.active = Some(SidebarSide::Left);

    assert_eq!(app.pointer_icon(), CursorIcon::ColResize);
}
