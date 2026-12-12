use std::f32::consts::FRAC_PI_2;

use glam::{Mat4, Quat, Vec3};

use super::*;

fn view(depth: f32) -> GuideView {
    GuideView {
        position: Vec3::ZERO,
        direction: Vec3::Z,
        pixels_per_world: 100.0,
        view_projection: Mat4::IDENTITY,
        viewport: [100.0, 100.0],
    }
    .with_depth(depth)
}

impl GuideView {
    fn with_depth(mut self, depth: f32) -> Self {
        self.position = Vec3::new(0.0, 0.0, -depth);
        self
    }
}

#[test]
fn each_editing_mode_appends_its_handle_segments() {
    let transform = Mat4::IDENTITY;
    let mut segments = Vec::new();

    append_gizmo(EditMode::Normal, transform, &view(1.0), &mut segments);
    append_gizmo(EditMode::Vertex, transform, &view(1.0), &mut segments);
    assert!(segments.is_empty());

    append_gizmo(EditMode::Position, transform, &view(1.0), &mut segments);
    assert_eq!(segments.len(), 15, "三根轴各有一条轴线和四条箭头边");
    assert!(segments.iter().all(|segment| segment.always_on_top));

    segments.clear();
    append_gizmo(EditMode::Rotation, transform, &view(1.0), &mut segments);
    assert_eq!(segments.len(), 3 * RING_SEGMENTS);

    segments.clear();
    append_gizmo(EditMode::Scale, transform, &view(1.0), &mut segments);
    assert_eq!(
        segments.len(),
        3 * 13 + 12,
        "三根轴与末端方块，再加中心方块"
    );
}

#[test]
fn handle_size_stays_constant_in_pixels() {
    let near = view(1.0);
    let far = view(2.0);
    let transform = Mat4::IDENTITY;
    let mut near_segments = Vec::new();
    let mut far_segments = Vec::new();
    append_gizmo(EditMode::Position, transform, &near, &mut near_segments);
    append_gizmo(EditMode::Position, transform, &far, &mut far_segments);

    let near_length = near_segments[0].start.distance(near_segments[0].end);
    let far_length = far_segments[0].start.distance(far_segments[0].end);
    assert!((far_length - near_length * 2.0).abs() < 1e-4);
}

#[test]
fn handles_follow_the_entity_rotation() {
    let transform =
        Mat4::from_rotation_translation(Quat::from_rotation_z(FRAC_PI_2), Vec3::new(3.0, 4.0, 5.0));
    let mut segments = Vec::new();
    append_gizmo(EditMode::Position, transform, &view(1.0), &mut segments);
    let axis = (segments[0].end - segments[0].start).normalize();
    assert!((axis - Vec3::Y).length() < 1e-5);
    assert!((segments[0].start - Vec3::new(3.0, 4.0, 5.0)).length() < 1e-5);
}

#[test]
fn handle_size_is_finite_before_the_view_is_configured() {
    let mut segments = Vec::new();
    append_gizmo(
        EditMode::Position,
        Mat4::IDENTITY,
        &GuideView {
            position: Vec3::ZERO,
            direction: Vec3::Z,
            pixels_per_world: 0.0,
            view_projection: Mat4::IDENTITY,
            viewport: [100.0, 100.0],
        },
        &mut segments,
    );
    assert!(segments.iter().all(|segment| {
        segment.start.is_finite() && segment.end.is_finite() && segment.start != segment.end
    }));
}
