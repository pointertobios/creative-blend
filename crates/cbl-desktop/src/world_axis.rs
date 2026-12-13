//! 悬浮在世界视口右上角的三维世界三向轴。
//!
//! 轴体是球心加三根圆柱与圆锥头，直接放在世界相机前方，用路径追踪同一个透视投影绘制，
//! 因此透视与路径追踪世界画面完全一致。它只做视觉提示，不阻隔指针事件；
//! 指针进入某根轴时该轴整体提亮。

use cbl_uifw::Rect;
use glam::Vec3;

use crate::{
    gizmo::{self, ArrowDimensions, GuideView},
    renderer::raster::RasterPrimitive,
};

const AXIS_REGION_SIZE: f32 = 88.0;
const AXIS_MARGIN: f32 = 12.0;
/// 轴尖到小视口边缘保留的余量比例。
const AXIS_FIT: f32 = 0.82;
const AXIS_LENGTH: f32 = 1.0;
const AXIS_SPHERE_RADIUS: f32 = 0.09;
const AXIS_SHAFT_RADIUS: f32 = 0.035;
const AXIS_HEAD_RADIUS: f32 = 0.09;
const AXIS_HEAD_LENGTH: f32 = 0.22;

/// 三向轴在世界视口中的逻辑矩形。
pub(crate) fn rect(viewport: Rect) -> Rect {
    let size = AXIS_REGION_SIZE.min(viewport.width).min(viewport.height);
    Rect {
        x: (viewport.x + viewport.width - size - AXIS_MARGIN).max(viewport.x),
        y: viewport.y + AXIS_MARGIN.min((viewport.height - size).max(0.0)),
        width: size,
        height: size,
    }
}

/// 三向轴在世界中的中心位置。
///
/// 轴单位长度的屏幕尺寸由矩形决定，反过来把轴放到世界相机前方对应深度；投影仍使用
/// 世界相机的透视矩阵，因此视场角变化时透视强度随之变化，不受额外常量控制。
pub(crate) fn origin(view: &GuideView, viewport: [u32; 4], rect: [u32; 4]) -> Vec3 {
    let pixel_extent = (rect[2].min(rect[3]) as f32 * 0.5 * AXIS_FIT).max(1.0);
    let depth = view.pixels_per_world.max(1.0) / pixel_extent;
    let rect_center = [
        rect[0] as f32 + rect[2] as f32 * 0.5,
        rect[1] as f32 + rect[3] as f32 * 0.5,
    ];
    let viewport_center = [
        viewport[0] as f32 + viewport[2] as f32 * 0.5,
        viewport[1] as f32 + viewport[3] as f32 * 0.5,
    ];
    let world_per_pixel = depth / view.pixels_per_world.max(1.0);
    let offset_x = (rect_center[0] - viewport_center[0]) * world_per_pixel;
    let offset_y = (viewport_center[1] - rect_center[1]) * world_per_pixel;
    view.position + view.direction * depth + view.right() * offset_x + view.up() * offset_y
}

/// 指针（视口内物理像素）命中的轴序号；`hit_radius` 是物理像素容差。
pub(crate) fn hovered(
    view: &GuideView,
    origin: Vec3,
    cursor: [f32; 2],
    hit_radius: f32,
) -> Option<usize> {
    let start = view.project(origin)?;
    let mut best: Option<(f32, usize)> = None;
    for (index, axis) in [Vec3::X, Vec3::Y, Vec3::Z].into_iter().enumerate() {
        let Some(tip) = view.project(origin + axis * AXIS_LENGTH) else {
            continue;
        };
        let distance = distance_to_segment(cursor, start, tip);
        if distance <= hit_radius && best.is_none_or(|(previous, _)| distance < previous) {
            best = Some((distance, index));
        }
    }
    best.map(|(_, index)| index)
}

/// 三向轴的全部光栅实体。
pub(crate) fn append_shapes(origin: Vec3, hovered: Option<usize>, out: &mut Vec<RasterPrimitive>) {
    gizmo::append_arrows(
        origin,
        &[Vec3::X, Vec3::Y, Vec3::Z],
        ArrowDimensions {
            length: AXIS_LENGTH,
            sphere_radius: AXIS_SPHERE_RADIUS,
            shaft_radius: AXIS_SHAFT_RADIUS,
            head_radius: AXIS_HEAD_RADIUS,
            head_length: AXIS_HEAD_LENGTH,
        },
        hovered,
        out,
    );
}

fn distance_to_segment(point: [f32; 2], start: [f32; 2], end: [f32; 2]) -> f32 {
    let span = [end[0] - start[0], end[1] - start[1]];
    let length_squared = span[0] * span[0] + span[1] * span[1];
    if length_squared <= 0.0 {
        return (point[0] - start[0]).hypot(point[1] - start[1]);
    }
    let offset = [point[0] - start[0], point[1] - start[1]];
    let t = ((offset[0] * span[0] + offset[1] * span[1]) / length_squared).clamp(0.0, 1.0);
    (point[0] - (start[0] + span[0] * t)).hypot(point[1] - (start[1] + span[1] * t))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::renderer::raster::MeshKind;
    use glam::Mat4;

    fn camera() -> GuideView {
        let eye = Vec3::new(0.0, 0.0, 5.0);
        let fov_y = 45.0_f32.to_radians();
        let view_projection =
            glam::camera::rh::proj::directx::perspective(fov_y, 1.0, 0.05, 1000.0)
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
}
