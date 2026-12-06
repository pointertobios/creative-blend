use super::*;
use winit::event::{ElementState, MouseButton};

#[test]
fn non_blocking_regions_pass_events_to_world_without_receiving_them() {
    let mut layer = GuiLayer::new(400, 300);
    let region = layer.declare_region(
        GuiRect {
            x: 20.0,
            y: 20.0,
            width: 100.0,
            height: 100.0,
        },
        false,
    );
    let event = GuiInputEvent::MouseInput {
        button: MouseButton::Right,
        state: ElementState::Pressed,
    };

    assert!(!layer.route_event([40.0, 40.0], event));
    assert!(layer.take_events(region).is_empty());
}

#[test]
fn blocking_regions_receive_events_and_stop_world_routing() {
    let mut layer = GuiLayer::new(400, 300);
    let region = layer.declare_region(
        GuiRect {
            x: 20.0,
            y: 20.0,
            width: 100.0,
            height: 100.0,
        },
        true,
    );
    let event = GuiInputEvent::MouseInput {
        button: MouseButton::Right,
        state: ElementState::Pressed,
    };

    assert!(layer.route_event([40.0, 40.0], event.clone()));
    assert_eq!(layer.take_events(region), [event]);
}

#[test]
fn an_unhandled_pointer_event_does_not_clear_focus() {
    let mut layer = GuiLayer::new(400, 300);
    let parent = layer.declare_region(
        GuiRect {
            x: 100.0,
            y: 100.0,
            width: 120.0,
            height: 100.0,
        },
        true,
    );
    let child = layer.declare_child_region(
        parent,
        GuiRect {
            x: 110.0,
            y: 110.0,
            width: 80.0,
            height: 40.0,
        },
        true,
    );
    let click = GuiInputEvent::MouseInput {
        button: MouseButton::Left,
        state: ElementState::Pressed,
    };

    assert!(layer.route_event([120.0, 120.0], click));
    assert_eq!(layer.focused_path(), [layer.ui.root(), parent, child]);
    assert!(!layer.route_event(
        [350.0, 250.0],
        GuiInputEvent::CursorMoved {
            position: [350.0, 250.0],
        },
    ));
    assert_eq!(layer.focused_path(), [layer.ui.root(), parent, child]);
    layer.clear_focus();
    assert!(layer.focused_path().is_empty());
}

#[test]
fn camera_menu_rows_focus_their_ancestor_path_and_hide_when_closed() {
    let mut layer = GuiLayer::new(400, 300);
    layer.set_camera_menu_open(true);
    let row = layer.control_rect(layer.build_move_distance_region);
    let position = [(row.x + 1.0) as f64, (row.y + 1.0) as f64];

    assert!(layer.route_event(position, GuiInputEvent::MouseWheel { delta: [0.0, 1.0] },));
    assert_eq!(
        layer.focused_path(),
        [
            layer.ui.root(),
            layer.camera_menu_scope_region,
            layer.camera_menu_panel_region,
            layer.build_move_distance_region,
        ]
    );
    assert_eq!(
        layer.take_camera_menu_events(),
        [(
            CameraMenuControl::BuildMoveDistance,
            GuiInputEvent::MouseWheel { delta: [0.0, 1.0] },
        )]
    );

    layer.set_camera_menu_open(false);
    assert_eq!(
        layer.focused_path(),
        [
            layer.ui.root(),
            layer.camera_menu_scope_region,
            layer.camera_menu_button_region
        ]
    );
    assert!(!layer.route_event(position, GuiInputEvent::MouseWheel { delta: [0.0, 1.0] },));
}

#[test]
fn camera_menu_closes_on_focus_change_not_pointer_hover() {
    let mut layer = GuiLayer::new(400, 300);
    layer.set_camera_menu_open(true);
    layer.focus_region(layer.build_move_distance_region);

    assert!(layer.route_event(
        [20.0, 20.0],
        GuiInputEvent::CursorMoved {
            position: [20.0, 20.0],
        },
    ));
    assert!(layer.camera_menu_open());
    assert_eq!(
        layer.focused_path(),
        [
            layer.ui.root(),
            layer.camera_menu_scope_region,
            layer.camera_menu_panel_region,
            layer.build_move_distance_region
        ]
    );

    layer.set_camera_menu_open(true);
    layer.focus_region(layer.build_move_distance_region);
    assert!(layer.route_event(
        [20.0, 20.0],
        GuiInputEvent::MouseInput {
            button: MouseButton::Left,
            state: ElementState::Pressed,
        },
    ));
    assert!(!layer.camera_menu_open());
    assert_eq!(
        layer.focused_path(),
        [layer.ui.root(), layer.play_button_region]
    );

    layer.set_camera_menu_open(true);
    layer.focus_region(layer.build_move_distance_region);
    assert!(!layer.route_event(
        [200.0, 150.0],
        GuiInputEvent::CursorMoved {
            position: [200.0, 150.0],
        },
    ));
    assert!(layer.camera_menu_open());
    assert_eq!(
        layer.focused_path(),
        [
            layer.ui.root(),
            layer.camera_menu_scope_region,
            layer.camera_menu_panel_region,
            layer.build_move_distance_region
        ]
    );
    layer.clear_focus();
    assert!(!layer.camera_menu_open());
}
