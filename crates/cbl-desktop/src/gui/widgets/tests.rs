use super::*;
use crate::gui::{GuiInputEvent, GuiLayer};
use winit::event::{ElementState, MouseButton};

#[test]
fn play_button_uses_flat_geometry_and_blocks_clicks() {
    let mut layer = GuiLayer::new(400, 300);
    layer.begin_frame();
    layer.draw_play_button();

    let play_button = layer.control_rect(layer.play_button_region);
    let camera_button = layer.control_rect(layer.camera_menu_button_region);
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
    layer.set_camera_menu_open(true);
    layer.begin_frame();
    layer.draw_camera_menu_button();
    layer.draw_camera_menu(0.25, 70.0);

    let button = layer.control_rect(layer.camera_menu_button_region);
    let panel = layer.control_rect(layer.camera_menu_panel_region);
    let move_row = layer.control_rect(layer.build_move_distance_region);
    let fov_row = layer.control_rect(layer.fovb_region);

    assert_eq!(button.width, CAMERA_MENU_BUTTON_WIDTH);
    assert_eq!(panel.width, CAMERA_MENU_WIDTH);
    assert_eq!(panel.height, CAMERA_MENU_HEIGHT);
    assert!(move_row.y >= panel.y + CAMERA_MENU_HEADER_HEIGHT);
    assert!(fov_row.y + fov_row.height <= panel.y + panel.height);
    assert!(layer.vertices.len() > 30);
}
