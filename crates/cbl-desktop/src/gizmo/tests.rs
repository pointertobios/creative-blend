use std::f32::consts::FRAC_PI_2;

use glam::{Mat4, Quat, Vec3};

use super::*;
use crate::renderer::raster::MeshKind;

fn view(depth: f32) -> GuideView {
    let eye = Vec3::new(0.0, 0.0, depth);
    let view_projection =
        glam::camera::rh::proj::directx::perspective(45.0_f32.to_radians(), 1.0, 0.05, 1000.0)
            * Mat4::from_translation(-eye);
    GuideView {
        position: eye,
        direction: Vec3::NEG_Z,
        pixels_per_world: 966.0,
        view_projection,
        viewport: [800.0, 800.0],
    }
}

fn shape_kinds(mode: EditMode) -> Vec<MeshKind> {
    let transform = Mat4::IDENTITY;
    let view = view(5.0);
    let gizmo = gizmo(mode, transform, &view).expect("把手模式应有把手");
    let mut shapes = Vec::new();
    append_shapes(&gizmo, None, &mut shapes);
    shapes.iter().map(|shape| shape.mesh).collect()
}

#[test]
fn position_uses_a_sphere_center_with_cylinders_and_cones() {
    assert_eq!(
        shape_kinds(EditMode::Position),
        [
            MeshKind::Sphere,
            MeshKind::Cylinder,
            MeshKind::Cone,
            MeshKind::Cylinder,
            MeshKind::Cone,
            MeshKind::Cylinder,
            MeshKind::Cone,
        ]
    );
}

#[test]
fn scale_uses_a_sphere_center_with_cylinders_and_cubes() {
    assert_eq!(
        shape_kinds(EditMode::Scale),
        [
            MeshKind::Sphere,
            MeshKind::Cylinder,
            MeshKind::Cube,
            MeshKind::Cylinder,
            MeshKind::Cube,
            MeshKind::Cylinder,
            MeshKind::Cube,
        ]
    );
}

#[test]
fn rotation_uses_rings_and_three_center_patches() {
    assert_eq!(
        shape_kinds(EditMode::Rotation),
        [
            MeshKind::Ring,
            MeshKind::Ring,
            MeshKind::Ring,
            MeshKind::Quad,
            MeshKind::QuadFrame,
            MeshKind::Quad,
            MeshKind::QuadFrame,
            MeshKind::Quad,
            MeshKind::QuadFrame,
        ]
    );
}

#[test]
fn rotation_center_patches_lie_in_the_three_ring_planes() {
    let view = view(5.0);
    let gizmo = gizmo(EditMode::Rotation, Mat4::IDENTITY, &view).unwrap();
    let mut shapes = Vec::new();
    append_shapes(&gizmo, None, &mut shapes);
    let patches = &shapes[3..];
    assert_eq!(patches.len(), 6);

    for axis in 0..3 {
        let face = &patches[axis * 2];
        let frame = &patches[axis * 2 + 1];
        assert_eq!(face.mesh, MeshKind::Quad);
        assert_eq!(frame.mesh, MeshKind::QuadFrame);
        let face_normal = face.model.transform_vector3(Vec3::Z).normalize();
        let frame_normal = frame.model.transform_vector3(Vec3::Z).normalize();
        assert!((face_normal - gizmo.axes[axis]).length() < 1e-5);
        assert!((frame_normal - gizmo.axes[axis]).length() < 1e-5);
        assert!((face.model.x_axis.length() - gizmo.size * PATCH_FACE_EXTENT).abs() < 1e-5);
        assert!((frame.model.x_axis.length() - gizmo.size * PATCH_OUTLINE_EXTENT).abs() < 1e-5);
        assert!(frame.model.x_axis.length() > face.model.x_axis.length());
    }
    assert!(gizmo.axes[0].dot(gizmo.axes[1]).abs() < 1e-5);
    assert!(gizmo.axes[1].dot(gizmo.axes[2]).abs() < 1e-5);
}

#[test]
fn non_gizmo_modes_produce_no_shapes() {
    for mode in [EditMode::Normal, EditMode::Vertex] {
        assert!(gizmo(mode, Mat4::IDENTITY, &view(5.0)).is_none());
    }
}

#[test]
fn handle_size_stays_constant_in_pixels() {
    let near = gizmo(EditMode::Position, Mat4::IDENTITY, &view(5.0)).unwrap();
    let far = gizmo(EditMode::Position, Mat4::IDENTITY, &view(10.0)).unwrap();
    assert!((far.size - near.size * 2.0).abs() < 1e-4);
}

#[test]
fn handles_follow_the_entity_rotation() {
    let transform =
        Mat4::from_rotation_translation(Quat::from_rotation_z(FRAC_PI_2), Vec3::new(3.0, 4.0, 5.0));
    let gizmo = gizmo(EditMode::Position, transform, &view(5.0)).unwrap();
    assert!((gizmo.axes[0] - Vec3::Y).length() < 1e-5);
    assert!((gizmo.origin - Vec3::new(3.0, 4.0, 5.0)).length() < 1e-5);
}

#[test]
fn scale_axis_lengths_follow_the_entity_scale() {
    let transform = Mat4::from_scale(Vec3::new(2.0, 0.5, 1.0));
    let gizmo = gizmo(EditMode::Scale, transform, &view(5.0)).unwrap();
    let size = gizmo.size;
    assert!((gizmo.lengths[0] - size * 2.0).abs() < 1e-5);
    assert!((gizmo.lengths[1] - size * 0.5).abs() < 1e-5);
    assert!((gizmo.lengths[2] - size).abs() < 1e-5);
}

#[test]
fn scale_mode_only_hits_the_cube_heads() {
    let view = view(5.0);
    let transform = Mat4::from_scale(Vec3::new(1.5, 1.0, 1.0));
    let gizmo = gizmo(EditMode::Scale, transform, &view).unwrap();
    let half = gizmo.size * 0.055;
    let center = gizmo.origin + gizmo.axes[0] * (gizmo.lengths[0] - half);
    let center_px = view.project(center).unwrap();
    assert_eq!(hovered(&gizmo, center_px, &view, 8.0), Some(0));

    let midpoint = gizmo.origin + gizmo.axes[0] * (gizmo.lengths[0] * 0.5);
    let midpoint_px = view.project(midpoint).unwrap();
    assert_eq!(hovered(&gizmo, midpoint_px, &view, 8.0), None);
}

#[test]
fn hover_brightens_the_axis_without_changing_its_hue() {
    for index in 0..3 {
        let base = axis_color(index, false);
        let hover = axis_color(index, true);
        let ratios: Vec<f32> = (0..3)
            .filter(|channel| base[*channel] > 0.0)
            .map(|channel| hover[channel] / base[channel])
            .collect();
        assert!(
            ratios
                .windows(2)
                .all(|pair| (pair[0] - pair[1]).abs() < 1e-6)
        );
        assert!(hover.iter().all(|channel| *channel <= 1.0));
    }
}

#[test]
fn hovering_an_axis_reports_that_axis_and_brightens_its_shapes() {
    let view = view(5.0);
    let gizmo = gizmo(EditMode::Position, Mat4::IDENTITY, &view).unwrap();
    let tip = view
        .project(gizmo.origin + gizmo.axes[1] * gizmo.size)
        .unwrap();
    assert_eq!(hovered(&gizmo, tip, &view, 8.0), Some(1));

    let mut shapes = Vec::new();
    append_shapes(&gizmo, Some(1), &mut shapes);
    assert_eq!(
        shapes.iter().filter(|shape| shape.highlight > 0.0).count(),
        2
    );
}

#[test]
fn hovering_a_rotation_ring_reports_the_matching_axis() {
    let view = view(5.0);
    let gizmo = gizmo(EditMode::Rotation, Mat4::IDENTITY, &view).unwrap();
    let radius = gizmo.size * 0.85 * (1.0 + RING_INNER_RATIO) * 0.5;
    let point = view.project(gizmo.origin + gizmo.axes[1] * radius).unwrap();
    assert_eq!(hovered(&gizmo, point, &view, 8.0), Some(0));
}

#[test]
fn hovering_far_from_every_handle_returns_none() {
    let view = view(5.0);
    let gizmo = gizmo(EditMode::Position, Mat4::IDENTITY, &view).unwrap();
    assert_eq!(hovered(&gizmo, [0.0, 0.0], &view, 8.0), None);
}

#[test]
fn shapes_are_finite_before_the_view_is_configured() {
    let view = GuideView {
        position: Vec3::ZERO,
        direction: Vec3::Z,
        pixels_per_world: 0.0,
        view_projection: Mat4::IDENTITY,
        viewport: [100.0, 100.0],
    };
    let gizmo = gizmo(EditMode::Position, Mat4::IDENTITY, &view).unwrap();
    let mut shapes = Vec::new();
    append_shapes(&gizmo, None, &mut shapes);
    assert!(shapes.iter().all(|shape| {
        shape
            .model
            .to_cols_array()
            .iter()
            .all(|value| value.is_finite())
    }));
}

#[test]
fn dragging_a_position_handle_translates_along_its_axis() {
    let view = view(5.0);
    let gizmo = gizmo(EditMode::Position, Mat4::IDENTITY, &view).unwrap();
    let start = view
        .project(gizmo.origin + gizmo.axes[0] * (gizmo.size * 0.6))
        .unwrap();
    let mut drag = GizmoDrag::start(&gizmo, 0, &view, start).expect("指针落在轴线上");

    let moved = [start[0] + 20.0, start[1]];
    let Some(GizmoDelta::Translate { delta }) = drag.update(&view, moved) else {
        panic!("沿轴拖动应产生平移");
    };
    assert!(delta.x > 0.0);
    assert!(delta.y.abs() < 1e-6 && delta.z.abs() < 1e-6);
}

#[test]
fn rotating_a_ring_reports_the_swept_angle() {
    let view = view(5.0);
    let gizmo = gizmo(EditMode::Rotation, Mat4::IDENTITY, &view).unwrap();
    let radius = gizmo.size * 0.85 * (1.0 + RING_INNER_RATIO) * 0.5;
    let point = |angle: f32| {
        gizmo.origin + (gizmo.axes[0] * angle.cos() + gizmo.axes[1] * angle.sin()) * radius
    };
    let start = view.project(point(0.0)).unwrap();
    let mut drag = GizmoDrag::start(&gizmo, 2, &view, start).expect("指针落在圆环上");

    let moved = view.project(point(std::f32::consts::FRAC_PI_4)).unwrap();
    let Some(GizmoDelta::Rotate { axis, angle }) = drag.update(&view, moved) else {
        panic!("绕环拖动应产生旋转");
    };
    assert!((axis - gizmo.axes[2]).length() < 1e-5);
    assert!((angle - std::f32::consts::FRAC_PI_4).abs() < 1e-4);
}

#[test]
fn dragging_a_scale_handle_scales_by_the_axis_parameter_ratio() {
    let view = view(5.0);
    let gizmo = gizmo(EditMode::Scale, Mat4::IDENTITY, &view).unwrap();
    let half = gizmo.size * 0.055;
    let start = view
        .project(gizmo.origin + gizmo.axes[0] * (gizmo.lengths[0] - half))
        .unwrap();
    let mut drag = GizmoDrag::start(&gizmo, 0, &view, start).expect("指针落在缩放头上");

    let moved = [start[0] + 20.0, start[1]];
    let Some(GizmoDelta::Scale { axis, factor }) = drag.update(&view, moved) else {
        panic!("沿轴拖动应产生缩放");
    };
    assert_eq!(axis, 0);
    assert!(factor > 1.0);
}

#[test]
fn drag_start_rejects_modes_without_handles() {
    for mode in [EditMode::Normal, EditMode::Vertex] {
        let view = view(5.0);
        let transform = Mat4::IDENTITY;
        assert!(gizmo(mode, transform, &view).is_none());
    }
}

#[test]
fn rays_require_a_valid_viewport_and_projection() {
    let valid = view(5.0);
    let (origin, direction) = valid.ray([400.0, 400.0]).expect("视口中心有射线");
    assert!((origin - valid.position).length() < 1e-6);
    assert!((direction - Vec3::NEG_Z).length() < 1e-5);

    let mut invalid = valid;
    invalid.viewport = [0.0, 0.0];
    assert!(invalid.ray([0.0, 0.0]).is_none());
}
