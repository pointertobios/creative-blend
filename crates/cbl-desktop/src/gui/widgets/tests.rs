use super::*;
use crate::gui::{GuiInputEvent, GuiLayer, GuiMenu};
use winit::event::{ElementState, MouseButton};

fn camera_button(layer: &GuiLayer) -> GuiRegionId {
    layer.menus[GuiMenu::Camera.index()].button
}

#[test]
fn play_button_uses_flat_geometry_and_blocks_clicks() {
    let mut layer = GuiLayer::new(400, 300);
    layer.begin_frame();
    layer.draw_play_button();

    let play_button = layer.control_rect(layer.play_button_region);
    let camera_button = layer.control_rect(camera_button(&layer));
    assert_eq!(play_button.width, play_button.height);
    assert!(play_button.height > camera_button.height);
    assert_eq!(play_button.y, camera_button.y);
    assert_eq!(
        layer
            .vertices
            .iter()
            .filter(|vertex| vertex.color == COLOR_ACCENT)
            .count(),
        3
    );
    assert!(layer.play_button_contains([20.0, 20.0]));
    assert!(!layer.play_button_contains([200.0, 20.0]));
    let min_x = layer
        .vertices
        .iter()
        .map(|vertex| vertex.position[0])
        .fold(f32::INFINITY, f32::min);
    assert!((min_x + 0.94).abs() < 1e-6);
    assert!(layer.route_event(
        [20.0, 20.0],
        GuiInputEvent::MouseInput {
            button: MouseButton::Left,
            state: ElementState::Pressed,
        },
    ));
}

#[test]
fn gui_layout_and_hit_testing_follow_the_window_scale_factor() {
    let mut layer = GuiLayer::with_scale_factor(800, 600, 2.0);
    let play_button = layer.control_rect(layer.play_button_region);
    let click = GuiInputEvent::MouseInput {
        button: MouseButton::Left,
        state: ElementState::Pressed,
    };

    assert_eq!(layer.control_rect(layer.axis_region).x, 300.0);
    assert!(layer.play_button_contains([60.0, 60.0]));
    assert!(layer.route_event([60.0, 60.0], click));

    layer.begin_frame();
    layer.draw_play_button();
    let left = layer
        .vertices
        .iter()
        .map(|vertex| vertex.position[0])
        .fold(f32::INFINITY, f32::min);
    assert!(play_button.width > 0.0);
    assert!((left + 0.94).abs() < 1e-6);
}

#[test]
fn camera_menu_uses_a_compact_two_row_panel() {
    let mut layer = GuiLayer::new(400, 300);
    layer.set_menu_open(GuiMenu::Camera, true);
    layer.begin_frame();
    layer.draw_menu_button(GuiMenu::Camera);
    let move_speed = "0.25".to_owned();
    let fovb = "70.00".to_owned();
    layer.draw_parameter_menu(
        GuiMenu::Camera,
        "Camera / Parameters",
        &[("Move speed", &move_speed), ("Fovb", &fovb)],
    );

    let button = layer.control_rect(camera_button(&layer));
    let regions = &layer.menus[GuiMenu::Camera.index()];
    let panel = layer.control_rect(regions.panel);
    let move_row = layer.control_rect(regions.rows[0]);
    let fov_row = layer.control_rect(regions.rows[1]);

    assert_eq!(button.width, 84.0);
    assert_eq!(panel.width, MENU_PANEL_WIDTH);
    assert_eq!(
        panel.height,
        2.0 * MENU_PANEL_PADDING + 2.0 * MENU_ROW_HEIGHT + MENU_ROW_GAP + MENU_HEADER_HEIGHT
    );
    assert!(move_row.y >= panel.y + MENU_HEADER_HEIGHT);
    assert!(fov_row.y + fov_row.height <= panel.y + panel.height);
    assert!(layer.vertices.len() > 30);
}

#[test]
fn path_tracing_menu_is_placed_after_the_camera_menu() {
    let layer = GuiLayer::new(400, 300);
    let camera = layer.control_rect(camera_button(&layer));
    let path = layer.control_rect(layer.menus[GuiMenu::PathTracing.index()].button);

    assert!(path.x > camera.x);
    assert_eq!(path.y, camera.y);
    assert_eq!(layer.menus[GuiMenu::PathTracing.index()].rows.len(), 6);
}

#[test]
fn allocation_panel_layout_keeps_controls_inside_panel() {
    let layout = allocation_layout(800.0, 600.0, 3);
    assert_eq!(layout.rows.len(), 3);
    assert_eq!(layout.tracks.len(), 3);
    for rect in [layout.close, layout.apply, layout.cancel] {
        assert!(rect.x >= layout.panel.x - 0.01);
        assert!(rect.x + rect.width <= layout.panel.x + layout.panel.width + 0.01);
        assert!(rect.y >= layout.panel.y - 0.01);
        assert!(rect.y + rect.height <= layout.panel.y + layout.panel.height + 0.01);
    }
    assert!(layout.rows[0].y < layout.rows[1].y);
    assert!(layout.rows[1].y < layout.rows[2].y);
}
