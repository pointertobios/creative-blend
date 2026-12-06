use super::*;
use winit::event::{ElementState, MouseButton};

fn camera_panel(layer: &GuiLayer) -> GuiRegionId {
    layer.menus[GuiMenu::Camera.index()].panel
}

fn camera_scope(layer: &GuiLayer) -> GuiRegionId {
    layer.menus[GuiMenu::Camera.index()].scope
}

fn camera_button(layer: &GuiLayer) -> GuiRegionId {
    layer.menus[GuiMenu::Camera.index()].button
}

fn camera_first_row(layer: &GuiLayer) -> GuiRegionId {
    layer.menus[GuiMenu::Camera.index()].rows[0]
}

#[test]
fn world_render_fps_overlay_is_drawn_at_the_bottom_left() {
    let mut layer = GuiLayer::new(400, 300);
    layer.begin_frame();
    layer.draw_world_render_fps(Some(12.5));

    let rect = layer.control_rect(layer.world_fps_region);
    assert_eq!(
        rect,
        GuiRect {
            x: 8.0,
            y: 264.0,
            width: 170.0,
            height: 28.0
        }
    );
    assert!(!layer.vertices().is_empty());
    assert!(layer.vertices().iter().all(|vertex| vertex.color[0] > 0.9));
}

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
fn menu_rows_focus_their_ancestor_path_and_hide_when_closed() {
    let mut layer = GuiLayer::new(400, 300);
    layer.set_menu_open(GuiMenu::Camera, true);
    let row = layer.control_rect(camera_first_row(&layer));
    let position = [(row.x + 1.0) as f64, (row.y + 1.0) as f64];

    assert!(layer.route_event(position, GuiInputEvent::MouseWheel { delta: [0.0, 1.0] },));
    assert_eq!(
        layer.focused_path(),
        [
            layer.ui.root(),
            camera_scope(&layer),
            camera_panel(&layer),
            camera_first_row(&layer),
        ]
    );
    assert_eq!(
        layer.take_menu_events(),
        [(
            MenuEvent::Row {
                menu: GuiMenu::Camera,
                row: 0,
            },
            GuiInputEvent::MouseWheel { delta: [0.0, 1.0] },
        )]
    );

    layer.set_menu_open(GuiMenu::Camera, false);
    assert_eq!(
        layer.focused_path(),
        [layer.ui.root(), camera_scope(&layer), camera_button(&layer)]
    );
    assert!(!layer.route_event(position, GuiInputEvent::MouseWheel { delta: [0.0, 1.0] },));
}

#[test]
fn path_tracing_menu_first_row_emits_wheel_event() {
    let mut layer = GuiLayer::new(400, 300);
    layer.set_menu_open(GuiMenu::PathTracing, true);
    let row_region = layer.menus[GuiMenu::PathTracing.index()].rows[0];
    let row = layer.control_rect(row_region);
    let position = [(row.x + 1.0) as f64, (row.y + 1.0) as f64];

    assert!(layer.route_event(position, GuiInputEvent::MouseWheel { delta: [0.0, -1.0] },));
    assert_eq!(
        layer.take_menu_events(),
        [(
            MenuEvent::Row {
                menu: GuiMenu::PathTracing,
                row: 0,
            },
            GuiInputEvent::MouseWheel { delta: [0.0, -1.0] },
        )]
    );
    assert_eq!(
        layer.focused_path(),
        [
            layer.ui.root(),
            layer.menus[GuiMenu::PathTracing.index()].scope,
            layer.menus[GuiMenu::PathTracing.index()].panel,
            row_region,
        ]
    );
}

#[test]
fn menu_closes_on_focus_change_not_pointer_hover() {
    let mut layer = GuiLayer::new(400, 300);
    layer.set_menu_open(GuiMenu::Camera, true);
    layer.focus_region(camera_first_row(&layer));

    assert!(layer.route_event(
        [20.0, 20.0],
        GuiInputEvent::CursorMoved {
            position: [20.0, 20.0],
        },
    ));
    assert!(layer.menu_open(GuiMenu::Camera));
    assert_eq!(
        layer.focused_path(),
        [
            layer.ui.root(),
            camera_scope(&layer),
            camera_panel(&layer),
            camera_first_row(&layer),
        ]
    );

    layer.set_menu_open(GuiMenu::Camera, true);
    layer.focus_region(camera_first_row(&layer));
    assert!(layer.route_event(
        [20.0, 20.0],
        GuiInputEvent::MouseInput {
            button: MouseButton::Left,
            state: ElementState::Pressed,
        },
    ));
    assert!(!layer.menu_open(GuiMenu::Camera));
    assert_eq!(
        layer.focused_path(),
        [layer.ui.root(), layer.play_button_region]
    );

    layer.set_menu_open(GuiMenu::Camera, true);
    layer.focus_region(camera_first_row(&layer));
    assert!(!layer.route_event(
        [200.0, 150.0],
        GuiInputEvent::CursorMoved {
            position: [200.0, 150.0],
        },
    ));
    assert!(layer.menu_open(GuiMenu::Camera));
    assert_eq!(
        layer.focused_path(),
        [
            layer.ui.root(),
            camera_scope(&layer),
            camera_panel(&layer),
            camera_first_row(&layer),
        ]
    );
    layer.clear_focus();
    assert!(!layer.menu_open(GuiMenu::Camera));
}
