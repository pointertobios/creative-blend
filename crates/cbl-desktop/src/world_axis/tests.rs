use super::*;
use crate::renderer::raster::MeshKind;
use glam::Mat4;

fn camera() -> GuideView {
    let eye = Vec3::new(0.0, 0.0, 5.0);
    let fov_y = 45.0_f32.to_radians();
    let view_projection = glam::camera::rh::proj::directx::perspective(fov_y, 1.0, 0.05, 1000.0)
        * Mat4::from_translation(-eye);
    GuideView {
        position: eye,
        direction: Vec3::NEG_Z,
        pixels_per_world: 800.0 / (2.0 * (fov_y * 0.5).tan()),
        view_projection,
        viewport: [800.0, 800.0],
    }
}

fn layout() -> (GuideView, Vec3, [u32; 4], [u32; 4]) {
    let view = camera();
    let viewport = [0, 0, 800, 800];
    let rect = [700, 20, 80, 80];
    let origin = origin(&view, viewport, rect);
    (view, origin, viewport, rect)
}

#[test]
fn axis_rect_sits_in_the_top_right_corner() {
    let viewport = Rect {
        x: 200.0,
        y: 40.0,
        width: 600.0,
        height: 500.0,
    };
    let axis = rect(viewport);
    assert_eq!(axis.width, AXIS_REGION_SIZE);
    assert_eq!(axis.height, AXIS_REGION_SIZE);
    assert_eq!(
        axis.x,
        viewport.x + viewport.width - AXIS_REGION_SIZE - AXIS_MARGIN
    );
    assert_eq!(axis.y, viewport.y + AXIS_MARGIN);
}

#[test]
fn axis_rect_stays_inside_a_small_viewport() {
    let viewport = Rect {
        x: 0.0,
        y: 0.0,
        width: 40.0,
        height: 40.0,
    };
    let axis = rect(viewport);
    assert_eq!((axis.width, axis.height), (40.0, 40.0));
    assert_eq!((axis.x, axis.y), (0.0, 0.0));
}

#[test]
fn axis_origin_projects_to_the_middle_of_its_rect() {
    let (view, origin, _viewport, rect) = layout();
    let projected = view.project(origin).unwrap();
    let center = [
        rect[0] as f32 + rect[2] as f32 * 0.5,
        rect[1] as f32 + rect[3] as f32 * 0.5,
    ];
    assert!((projected[0] - center[0]).abs() < 1e-3, "{projected:?}");
    assert!((projected[1] - center[1]).abs() < 1e-3, "{projected:?}");
}

#[test]
fn axis_depth_follows_the_world_camera_and_rect_size() {
    let (view, origin, _viewport, rect) = layout();
    let depth = (origin - view.position).dot(view.direction);
    let pixel_extent = rect[2].min(rect[3]) as f32 * 0.5 * AXIS_FIT;
    assert!((depth - view.pixels_per_world / pixel_extent).abs() < 1e-3);
}

#[test]
fn world_axis_uses_arrow_shapes() {
    let (_, origin, _viewport, _rect) = layout();
    let mut shapes = Vec::new();
    append_shapes(origin, None, &mut shapes);
    assert_eq!(shapes.len(), 7);
    assert_eq!(shapes[0].mesh, MeshKind::Sphere);
    assert_eq!(
        shapes[1..]
            .iter()
            .map(|shape| shape.mesh)
            .collect::<Vec<_>>(),
        [
            MeshKind::Cylinder,
            MeshKind::Cone,
            MeshKind::Cylinder,
            MeshKind::Cone,
            MeshKind::Cylinder,
            MeshKind::Cone,
        ]
    );
    assert!(shapes.iter().all(|shape| {
        shape
            .model
            .to_cols_array()
            .iter()
            .all(|value| value.is_finite())
    }));
}

#[test]
fn world_axis_is_drawn_with_the_world_camera_perspective() {
    let (view, origin, _viewport, _rect) = layout();
    let center = view.project(origin).unwrap();
    let near = view
        .project(origin + Vec3::new(0.5, 0.0, 0.0) - view.direction * 0.5)
        .unwrap();
    let far = view
        .project(origin + Vec3::new(0.5, 0.0, 0.0) + view.direction * 0.5)
        .unwrap();
    let near_offset = (near[0] - center[0]).abs();
    let far_offset = (far[0] - center[0]).abs();
    assert!(
        near_offset > far_offset + 1.0,
        "世界相机的透视投影应让近处同样偏移的点投得更远：{near_offset} vs {far_offset}"
    );
}

#[test]
fn hovering_an_axis_tip_reports_that_axis() {
    let (view, origin, _viewport, _rect) = layout();
    let tip = view.project(origin + Vec3::X).unwrap();
    assert_eq!(hovered(&view, origin, tip, 8.0), Some(0));
    assert_eq!(hovered(&view, origin, [4.0, 4.0], 8.0), None);
}

#[test]
fn hovered_axis_brightens_its_shapes() {
    let (_, origin, _viewport, _rect) = layout();
    let mut shapes = Vec::new();
    append_shapes(origin, Some(2), &mut shapes);
    assert_eq!(
        shapes.iter().filter(|shape| shape.highlight > 0.0).count(),
        2
    );
    assert!(shapes[1..].iter().any(|shape| shape.highlight > 0.0));
}
