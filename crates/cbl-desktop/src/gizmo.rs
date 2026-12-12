//! 编辑器三轴把手：把本地坐标轴上的位移、旋转与缩放把手转换为世界空间线段。
//!
//! 把手尺寸按屏幕像素换算，离开摄像机越远世界尺寸越大，从而在画面上保持近似恒定大小。
//! 所有把手线段都标记为始终可见，不受几何遮挡。

use std::f32::consts::TAU;

use cbl_path_tracer::GuideSegment;
use glam::{Mat4, Vec3, Vec4};

use crate::edit_mode::EditMode;

/// 把手轴长对应的物理像素数。
const GIZMO_PIXELS: f32 = 90.0;
/// 把手线段在物理像素下的线宽。
const GIZMO_WIDTH: f32 = 2.0;
const RING_SEGMENTS: usize = 64;
const AXIS_X: [f32; 3] = [0.95, 0.30, 0.26];
const AXIS_Y: [f32; 3] = [0.38, 0.86, 0.30];
const AXIS_Z: [f32; 3] = [0.30, 0.55, 0.98];
const AXIS_NEUTRAL: [f32; 3] = [0.82, 0.86, 0.90];

/// 生成把手与轮廓线段所需的当前视图参数。
#[derive(Clone, Copy, Debug)]
pub(crate) struct GuideView {
    pub position: Vec3,
    pub direction: Vec3,
    /// 摄像机前方单位深度处每世界单位的物理像素数。
    pub pixels_per_world: f32,
    pub view_projection: Mat4,
    /// 视口的物理像素宽高。
    pub viewport: [f32; 2],
}

impl GuideView {
    pub(crate) fn depth(&self, point: Vec3) -> f32 {
        (point - self.position).dot(self.direction)
    }

    fn world_size(&self, pixels: f32, depth: f32) -> f32 {
        (pixels * depth.max(0.1) / self.pixels_per_world.max(1.0)).clamp(0.01, 1000.0)
    }

    pub(crate) fn right(&self) -> Vec3 {
        self.direction.cross(Vec3::Y).normalize_or_zero()
    }

    pub(crate) fn up(&self) -> Vec3 {
        self.right().cross(self.direction).normalize_or_zero()
    }

    /// 世界空间点投影到视口物理像素坐标（左上为原点）。
    pub(crate) fn project(&self, point: Vec3) -> Option<[f32; 2]> {
        let clip = self.view_projection * Vec4::new(point.x, point.y, point.z, 1.0);
        if clip.w <= 0.0 || !clip.is_finite() {
            return None;
        }
        let ndc = clip.truncate() / clip.w;
        Some([
            (ndc.x * 0.5 + 0.5) * self.viewport[0],
            (0.5 - ndc.y * 0.5) * self.viewport[1],
        ])
    }

    /// 给定深度处一个物理像素对应的世界长度。
    pub(crate) fn world_per_pixel(&self, depth: f32) -> f32 {
        depth.max(0.1) / self.pixels_per_world.max(1.0)
    }
}

/// 在 `out` 末尾追加当前模式的本地三轴把手。
pub(crate) fn append_gizmo(
    mode: EditMode,
    transform: Mat4,
    view: &GuideView,
    out: &mut Vec<GuideSegment>,
) {
    if !mode.has_gizmo() {
        return;
    }
    let (_, rotation, translation) = transform.to_scale_rotation_translation();
    let axes = [rotation * Vec3::X, rotation * Vec3::Y, rotation * Vec3::Z];
    let size = view.world_size(GIZMO_PIXELS, view.depth(translation));
    match mode {
        EditMode::Position => append_arrows(translation, &axes, size, out),
        EditMode::Rotation => append_rings(translation, &axes, size, out),
        EditMode::Scale => append_scale(translation, &axes, size, out),
        EditMode::Normal | EditMode::Vertex => {}
    }
}

fn append_arrows(origin: Vec3, axes: &[Vec3; 3], size: f32, out: &mut Vec<GuideSegment>) {
    for (axis, color) in axes.iter().zip([AXIS_X, AXIS_Y, AXIS_Z]) {
        let tip = origin + *axis * size;
        push(out, origin, tip, color);
        let base = tip - *axis * size * 0.18;
        let (u, v) = perpendicular(*axis);
        let radius = size * 0.07;
        for offset in [u * radius, -u * radius, v * radius, -v * radius] {
            push(out, tip, base + offset, color);
        }
    }
}

fn append_rings(origin: Vec3, axes: &[Vec3; 3], size: f32, out: &mut Vec<GuideSegment>) {
    let radius = size * 0.85;
    for (index, color) in [AXIS_X, AXIS_Y, AXIS_Z].into_iter().enumerate() {
        let (u, v) = match index {
            0 => (axes[1], axes[2]),
            1 => (axes[2], axes[0]),
            _ => (axes[0], axes[1]),
        };
        let mut previous = origin + u * radius;
        for step in 1..=RING_SEGMENTS {
            let angle = TAU * step as f32 / RING_SEGMENTS as f32;
            let point = origin + (u * angle.cos() + v * angle.sin()) * radius;
            push(out, previous, point, color);
            previous = point;
        }
    }
}

fn append_scale(origin: Vec3, axes: &[Vec3; 3], size: f32, out: &mut Vec<GuideSegment>) {
    let half = size * 0.055;
    for (axis, color) in axes.iter().zip([AXIS_X, AXIS_Y, AXIS_Z]) {
        let center = origin + *axis * size;
        push(out, origin, center - *axis * half, color);
        let (u, v) = perpendicular(*axis);
        push_box(out, center, half, [u, v, *axis], color);
    }
    let (u, v) = perpendicular(axes[0]);
    push_box(out, origin, half * 0.8, [u, v, axes[0]], AXIS_NEUTRAL);
}

fn push_box(
    out: &mut Vec<GuideSegment>,
    center: Vec3,
    half: f32,
    [u, v, w]: [Vec3; 3],
    color: [f32; 3],
) {
    let mut corners = [Vec3::ZERO; 8];
    for (index, corner) in corners.iter_mut().enumerate() {
        let sx = if index & 1 == 0 { -1.0 } else { 1.0 };
        let sy = if index & 2 == 0 { -1.0 } else { 1.0 };
        let sz = if index & 4 == 0 { -1.0 } else { 1.0 };
        *corner = center + (u * sx + v * sy + w * sz) * half;
    }
    const EDGES: [(usize, usize); 12] = [
        (0, 1),
        (1, 3),
        (3, 2),
        (2, 0),
        (4, 5),
        (5, 7),
        (7, 6),
        (6, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ];
    for (start, end) in EDGES {
        push(out, corners[start], corners[end], color);
    }
}

fn perpendicular(axis: Vec3) -> (Vec3, Vec3) {
    let reference = if axis.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
    let u = axis.cross(reference).normalize_or_zero();
    let v = axis.cross(u).normalize_or_zero();
    (u, v)
}

fn push(out: &mut Vec<GuideSegment>, start: Vec3, end: Vec3, color: [f32; 3]) {
    out.push(GuideSegment {
        start,
        end,
        color,
        width: GIZMO_WIDTH,
        always_on_top: true,
    });
}

#[cfg(test)]
mod tests;
