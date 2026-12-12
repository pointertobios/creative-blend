use super::*;
use crate::gui::GuiLayer;

#[test]
fn orientation_axis_draws_within_its_viewport_corner() {
    let mut layer = GuiLayer::new(400, 300);
    let axis_region = layer.ui.bounds(layer.axis_region).unwrap();
    assert_eq!(axis_region.x, 180.0);
    assert_eq!(axis_region.y, 90.0);
    assert!(!layer.ui.tree().blocks_events(layer.axis_region).unwrap());
    layer.draw_orientation_axis(&Camera::default());

    let min_x = 2.0 * axis_region.x / 400.0 - 1.0;
    let max_x = 2.0 * (axis_region.x + axis_region.width) / 400.0 - 1.0;
    let max_y = 1.0 - 2.0 * axis_region.y / 300.0;
    let min_y = 1.0 - 2.0 * (axis_region.y + axis_region.height) / 300.0;
    assert!(!layer.vertices().is_empty());
    assert!(layer.vertices().iter().all(|vertex| {
        vertex.position[0] >= min_x - 1e-6
            && vertex.position[0] <= max_x + 1e-6
            && vertex.position[1] >= min_y - 1e-6
            && vertex.position[1] <= max_y + 1e-6
    }));
}

#[test]
fn orientation_axis_center_sphere_occludes_rear_axes() {
    let mut camera = Camera::default();
    let direction = camera.direction();
    let current_yaw = direction.x.atan2(-direction.z);
    let current_pitch = direction.y.asin();
    camera.rotate(
        (std::f32::consts::FRAC_PI_2 - current_yaw) / 0.002,
        current_pitch / 0.002,
    );

    let mut layer = GuiLayer::new(400, 300);
    layer.draw_orientation_axis(&camera);

    let rear_x_color = [
        COLOR_AXIS_X[0] * AXIS_BACK_COLOR_FACTOR,
        COLOR_AXIS_X[1] * AXIS_BACK_COLOR_FACTOR,
        COLOR_AXIS_X[2] * AXIS_BACK_COLOR_FACTOR,
        COLOR_AXIS_X[3],
    ];
    let rear_x_index = layer
        .vertices()
        .iter()
        .position(|vertex| vertex.color == rear_x_color)
        .unwrap();
    let sphere_index = layer
        .vertices()
        .iter()
        .position(|vertex| vertex.color == COLOR_AXIS_SPHERE_BODY)
        .unwrap();
    let front_y_index = layer
        .vertices()
        .iter()
        .position(|vertex| vertex.color == COLOR_AXIS_Y)
        .unwrap();

    assert!(rear_x_index < sphere_index);
    assert!(sphere_index < front_y_index);
    assert!(
        layer
            .vertices()
            .iter()
            .any(|vertex| vertex.color == COLOR_AXIS_SPHERE_HIGHLIGHT)
    );
}

#[test]
fn orientation_axis_stays_inside_small_window() {
    let mut layer = GuiLayer::new(40, 40);
    layer.draw_orientation_axis(&Camera::default());

    assert!(
        layer.vertices().iter().all(|vertex| {
            (-1.0..=1.0).contains(&vertex.position[0]) && (-1.0..=1.0).contains(&vertex.position[1])
        }),
        "{:?}",
        layer
            .vertices()
            .iter()
            .filter(|vertex| {
                !(-1.0..=1.0).contains(&vertex.position[0])
                    || !(-1.0..=1.0).contains(&vertex.position[1])
            })
            .map(|vertex| vertex.position)
            .collect::<Vec<_>>()
    );
}

#[test]
fn axis_labels_remain_visible_when_axes_collapse_to_dots() {
    let cases = [
        (Some(std::f32::consts::FRAC_PI_2 + 0.08), 0.0, COLOR_AXIS_X),
        (None, 89.0_f32.to_radians(), COLOR_AXIS_Y),
        (Some(std::f32::consts::PI + 0.08), 0.0, COLOR_AXIS_Z),
    ];

    for (yaw, pitch, color) in cases {
        let mut camera = Camera::default();
        let direction = camera.direction();
        let current_yaw = direction.x.atan2(-direction.z);
        let current_pitch = direction.y.asin();
        let target_yaw = yaw.unwrap_or(current_yaw);
        camera.rotate(
            (target_yaw - current_yaw) / 0.002,
            (current_pitch - pitch) / 0.002,
        );
        let mut layer = GuiLayer::new(400, 300);
        layer.draw_orientation_axis(&camera);

        let label_color = color.map(|component| (component * 255.0) as u8 as f32 / 255.0);
        assert!(
            layer
                .vertices()
                .iter()
                .any(|vertex| { vertex.color[..3] == label_color[..3] && vertex.color[3] > 0.0 }),
            "missing axis label with color {label_color:?}"
        );
    }
}
