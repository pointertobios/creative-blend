//! 编辑器三维把手：把选中实体的本地坐标轴换算成光栅层需要的实体，提供屏幕空间命中判定，
//! 并把指针拖动换算成世界空间的平移、旋转与缩放增量。
//!
//! 把手尺寸按屏幕像素换算，离开摄像机越远世界尺寸越大，从而在画面上保持近似恒定大小。
//! 位移是球心加三根圆柱与圆锥头，缩放是球心加三根圆柱与立方体头，旋转是三个圆环带。
//! 把手不进入路径追踪，也不参与隐藏线消除，始终完整画在画面最上层。

use glam::{Mat4, Quat, Vec2, Vec3, Vec4};

use crate::{
    edit_mode::EditMode,
    renderer::raster::{MeshKind, RING_INNER_RATIO, RasterPrimitive},
};

/// 把手轴长对应的物理像素数。
const GIZMO_PIXELS: f32 = 90.0;
const RING_SEGMENTS: usize = 64;
/// 轴色以 sRGB 目标给出，常量本身已经换算到线性空间，直接写进线性 HDR 场景缓冲。
/// 目标 sRGB：(0.95, 0.30, 0.26)。
const AXIS_X: [f32; 3] = [0.8900, 0.0732, 0.0550];
/// 目标 sRGB：(0.38, 0.86, 0.30)。
const AXIS_Y: [f32; 3] = [0.1193, 0.7106, 0.0732];
/// 目标 sRGB：(0.30, 0.55, 0.98)。
const AXIS_Z: [f32; 3] = [0.0732, 0.2633, 0.9551];
/// 目标 sRGB：(0.82, 0.86, 0.90)。
const AXIS_NEUTRAL: [f32; 3] = [0.6383, 0.7106, 0.7874];
/// 目标 sRGB：(0.88, 0.91, 0.94)。
const PATCH_FACE_COLOR: [f32; 3] = [0.7484, 0.8073, 0.8689];
/// 目标 sRGB：(0.05, 0.06, 0.08)。
const PATCH_OUTLINE_COLOR: [f32; 3] = [0.0039, 0.0049, 0.0072];
/// 旋转中心面片的外框半边长与内面半边长（相对 1.0 缩放轴长）。
/// 内面比例与 `QuadFrame` 的内缘一致，避免共面重叠或缝隙。
const PATCH_OUTLINE_EXTENT: f32 = 0.15;
const PATCH_FACE_EXTENT: f32 = 0.108;

/// 悬停时提高亮度的比例；按色相缩放，避免混入白色降低饱和度。
const HOVER_LIGHTEN: f32 = 0.45;

/// 生成把手、轮廓线段与世界三向轴所需的当前视图参数。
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

    pub(crate) fn world_size(&self, pixels: f32, depth: f32) -> f32 {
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
        let clip = self.view_projection * point.extend(1.0);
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

    /// 视口物理像素坐标发出的世界射线，返回起点与单位方向。
    ///
    /// 视口尺寸无效或投影矩阵不可逆时返回 `None`。
    pub(crate) fn ray(&self, pixel: [f32; 2]) -> Option<(Vec3, Vec3)> {
        if self.viewport[0] <= 0.0 || self.viewport[1] <= 0.0 {
            return None;
        }
        let ndc = Vec2::new(
            pixel[0] / self.viewport[0] * 2.0 - 1.0,
            1.0 - pixel[1] / self.viewport[1] * 2.0,
        );
        let far = self.view_projection.inverse() * Vec4::new(ndc.x, ndc.y, 1.0, 1.0);
        if far.w <= 0.0 || !far.is_finite() {
            return None;
        }
        let direction = (far.truncate() / far.w - self.position).normalize_or_zero();
        (direction != Vec3::ZERO).then_some((self.position, direction))
    }
}

/// 一个模式的把手在世界中的位置、朝向与轴长。
#[derive(Clone, Copy, Debug)]
pub(crate) struct Gizmo {
    pub mode: EditMode,
    pub origin: Vec3,
    pub axes: [Vec3; 3],
    /// 每根轴从原点到末端的长度；缩放模式下随实体缩放变化。
    pub lengths: [f32; 3],
    /// 缩放比例为 1.0 时的轴长。
    pub size: f32,
}

/// 按当前视图生成选中实体的把手；非把手模式时返回 `None`。
pub(crate) fn gizmo(mode: EditMode, transform: Mat4, view: &GuideView) -> Option<Gizmo> {
    if !mode.has_gizmo() {
        return None;
    }
    let (scale, rotation, translation) = transform.to_scale_rotation_translation();
    let size = view.world_size(GIZMO_PIXELS, view.depth(translation));
    let lengths = if mode == EditMode::Scale {
        [
            size * scale.x.abs(),
            size * scale.y.abs(),
            size * scale.z.abs(),
        ]
    } else {
        [size; 3]
    };
    Some(Gizmo {
        mode,
        origin: translation,
        axes: [rotation * Vec3::X, rotation * Vec3::Y, rotation * Vec3::Z],
        lengths,
        size,
    })
}

/// 拖动一次把手产生的世界操作。
#[derive(Clone, Copy, Debug)]
pub(crate) enum GizmoDelta {
    Translate { delta: Vec3 },
    Rotate { axis: Vec3, angle: f32 },
    Scale { axis: usize, factor: f32 },
}

/// 一次把手拖动的起点状态；每次更新返回相对上次指针位置的增量。
///
/// 平移与缩放沿按下时的世界轴解算参数，旋转在与该轴垂直的平面内解算角度，
/// 因此拖拽途中把手自身移动或转动不会改变已经开始的解算基准。
#[derive(Clone, Copy, Debug)]
pub(crate) struct GizmoDrag {
    mode: EditMode,
    axis: usize,
    origin: Vec3,
    axis_dir: Vec3,
    basis: [Vec3; 2],
    /// 平移/缩放为上一次的轴向参数，旋转为上一次的绕轴角度。
    last: f32,
}

/// 缩放拖动时单次事件允许的倍率范围，避免指针掠过原点时产生巨大跳变。
const SCALE_FACTOR_MIN: f32 = 0.01;
const SCALE_FACTOR_MAX: f32 = 100.0;

impl GizmoDrag {
    /// 在 `axis` 把手上开始拖动；指针无法在该把手的解算区域定位时返回 `None`。
    pub(crate) fn start(
        gizmo: &Gizmo,
        axis: usize,
        view: &GuideView,
        cursor: [f32; 2],
    ) -> Option<Self> {
        let axis_dir = *gizmo.axes.get(axis)?;
        let basis = ring_basis(gizmo, axis);
        let last = match gizmo.mode {
            EditMode::Position => axis_parameter(view, cursor, gizmo.origin, axis_dir)?,
            EditMode::Scale => {
                let parameter = axis_parameter(view, cursor, gizmo.origin, axis_dir)?;
                if parameter <= 0.0 {
                    return None;
                }
                parameter
            }
            EditMode::Rotation => ring_angle(view, cursor, gizmo.origin, axis_dir, basis)?,
            EditMode::Normal | EditMode::Vertex => return None,
        };
        Some(Self {
            mode: gizmo.mode,
            axis,
            origin: gizmo.origin,
            axis_dir,
            basis,
            last,
        })
    }

    pub(crate) fn axis(&self) -> usize {
        self.axis
    }

    /// 把指针的新位置换算成相对上次的增量；解算失败时保持原状态。
    pub(crate) fn update(&mut self, view: &GuideView, cursor: [f32; 2]) -> Option<GizmoDelta> {
        match self.mode {
            EditMode::Position => {
                let parameter = axis_parameter(view, cursor, self.origin, self.axis_dir)?;
                let delta = self.axis_dir * (parameter - self.last);
                self.last = parameter;
                Some(GizmoDelta::Translate { delta })
            }
            EditMode::Scale => {
                let parameter = axis_parameter(view, cursor, self.origin, self.axis_dir)?;
                if parameter <= 0.0 {
                    return None;
                }
                let factor = (parameter / self.last).clamp(SCALE_FACTOR_MIN, SCALE_FACTOR_MAX);
                self.last = parameter;
                Some(GizmoDelta::Scale {
                    axis: self.axis,
                    factor,
                })
            }
            EditMode::Rotation => {
                let angle = ring_angle(view, cursor, self.origin, self.axis_dir, self.basis)?;
                let delta = wrap_angle(angle - self.last);
                self.last = angle;
                Some(GizmoDelta::Rotate {
                    axis: self.axis_dir,
                    angle: delta,
                })
            }
            EditMode::Normal | EditMode::Vertex => None,
        }
    }
}

/// 指针在轴 `origin + axis * t` 上的最近点参数。
fn axis_parameter(view: &GuideView, cursor: [f32; 2], origin: Vec3, axis: Vec3) -> Option<f32> {
    let (ray_origin, ray_direction) = view.ray(cursor)?;
    let offset = ray_origin - origin;
    let alignment = ray_direction.dot(axis);
    let denominator = 1.0 - alignment * alignment;
    if denominator <= 1.0e-4 {
        return None;
    }
    let parameter = (axis.dot(offset) - alignment * ray_direction.dot(offset)) / denominator;
    parameter.is_finite().then_some(parameter)
}

/// 指针射线与圆环平面交点到原点的偏移在圆环基内的极角。
fn ring_angle(
    view: &GuideView,
    cursor: [f32; 2],
    origin: Vec3,
    axis: Vec3,
    basis: [Vec3; 2],
) -> Option<f32> {
    let hit = ray_plane(view, cursor, origin, axis)?;
    let offset = hit - origin;
    let [u, v] = basis;
    Some(offset.dot(v).atan2(offset.dot(u)))
}

fn ray_plane(view: &GuideView, cursor: [f32; 2], origin: Vec3, normal: Vec3) -> Option<Vec3> {
    let (ray_origin, ray_direction) = view.ray(cursor)?;
    let denominator = ray_direction.dot(normal);
    if denominator.abs() <= 1.0e-4 {
        return None;
    }
    let distance = (origin - ray_origin).dot(normal) / denominator;
    if !distance.is_finite() || distance <= 0.0 {
        return None;
    }
    Some(ray_origin + ray_direction * distance)
}

fn wrap_angle(angle: f32) -> f32 {
    (angle + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI
}

/// 圆环所在平面内的右手方向基，使极角增加对应绕 `axis` 的正向旋转。
fn ring_basis(gizmo: &Gizmo, index: usize) -> [Vec3; 2] {
    match index {
        0 => [gizmo.axes[1], gizmo.axes[2]],
        1 => [gizmo.axes[2], gizmo.axes[0]],
        _ => [gizmo.axes[0], gizmo.axes[1]],
    }
}

/// 指针（视口物理像素坐标）命中的把手轴序号；`hit_radius` 是物理像素容差。
pub(crate) fn hovered(
    gizmo: &Gizmo,
    cursor: [f32; 2],
    view: &GuideView,
    hit_radius: f32,
) -> Option<usize> {
    let mut best: Option<(f32, usize)> = None;
    for (index, axis) in gizmo.axes.iter().enumerate() {
        let (distance, threshold) = match gizmo.mode {
            EditMode::Position => {
                let Some(start) = view.project(gizmo.origin) else {
                    continue;
                };
                let Some(end) = view.project(gizmo.origin + *axis * gizmo.size) else {
                    continue;
                };
                (distance_to_segment(cursor, start, end), hit_radius)
            }
            EditMode::Scale => {
                let center = scale_center(gizmo, index);
                let Some(pixel) = view.project(center) else {
                    continue;
                };
                let distance = (cursor[0] - pixel[0]).hypot(cursor[1] - pixel[1]);
                (
                    distance,
                    hit_radius.max(cube_screen_radius(gizmo, center, view)),
                )
            }
            EditMode::Rotation => (ring_distance(gizmo, index, cursor, view), hit_radius),
            EditMode::Normal | EditMode::Vertex => continue,
        };
        if distance <= threshold && best.is_none_or(|(previous, _)| distance < previous) {
            best = Some((distance, index));
        }
    }
    best.map(|(_, index)| index)
}

/// 把把手展开成光栅实体；`hovered` 指定的轴整体提亮。
pub(crate) fn append_shapes(gizmo: &Gizmo, hovered: Option<usize>, out: &mut Vec<RasterPrimitive>) {
    match gizmo.mode {
        EditMode::Position => append_arrows(
            gizmo.origin,
            &gizmo.axes,
            ArrowDimensions {
                length: gizmo.size,
                sphere_radius: gizmo.size * 0.055,
                shaft_radius: gizmo.size * 0.016,
                head_radius: gizmo.size * 0.055,
                head_length: gizmo.size * 0.18,
            },
            hovered,
            out,
        ),
        EditMode::Scale => append_scale(gizmo, hovered, out),
        EditMode::Rotation => {
            append_rings(gizmo, gizmo.size * 0.85, hovered, out);
            append_ring_center_patches(gizmo, out);
        }
        EditMode::Normal | EditMode::Vertex => {}
    }
}

/// 轴向箭头（球心 + 圆柱 + 圆锥头）的尺寸。
pub(crate) struct ArrowDimensions {
    /// 从原点到箭尖的长度。
    pub length: f32,
    pub sphere_radius: f32,
    pub shaft_radius: f32,
    pub head_radius: f32,
    pub head_length: f32,
}

/// 在 `out` 末尾追加球心与三根轴向箭头；世界三向轴复用同一组尺寸语义。
pub(crate) fn append_arrows(
    origin: Vec3,
    axes: &[Vec3; 3],
    dimensions: ArrowDimensions,
    hovered: Option<usize>,
    out: &mut Vec<RasterPrimitive>,
) {
    out.push(sphere(origin, dimensions.sphere_radius, AXIS_NEUTRAL, 0.0));
    for (index, axis) in axes.iter().enumerate() {
        let color = axis_color(index, hovered == Some(index));
        let highlight = if hovered == Some(index) { 1.0 } else { 0.0 };
        let start = origin + *axis * dimensions.sphere_radius * 0.75;
        let tip = origin + *axis * dimensions.length;
        let base = tip - *axis * dimensions.head_length;
        out.push(cylinder(
            start,
            base,
            dimensions.shaft_radius,
            color,
            highlight,
        ));
        out.push(cone(base, tip, dimensions.head_radius, color, highlight));
    }
}

fn append_scale(gizmo: &Gizmo, hovered: Option<usize>, out: &mut Vec<RasterPrimitive>) {
    let sphere_radius = gizmo.size * 0.055;
    let shaft_radius = gizmo.size * 0.016;
    let half = gizmo.size * 0.055;
    out.push(sphere(gizmo.origin, sphere_radius, AXIS_NEUTRAL, 0.0));
    for (index, axis) in gizmo.axes.iter().enumerate() {
        let color = axis_color(index, hovered == Some(index));
        let highlight = if hovered == Some(index) { 1.0 } else { 0.0 };
        let start = gizmo.origin + *axis * sphere_radius * 0.75;
        let center = scale_center(gizmo, index);
        let shaft_end = center - *axis * half;
        if (shaft_end - start).dot(*axis) > 0.0 {
            out.push(cylinder(start, shaft_end, shaft_radius, color, highlight));
        }
        out.push(cube(center, half, rotation_y_to(*axis), color, highlight));
    }
}

/// 缩放模式中立方体头的中心；轴长随实体缩放比例变化。
fn scale_center(gizmo: &Gizmo, index: usize) -> Vec3 {
    let half = gizmo.size * 0.055;
    gizmo.origin + gizmo.axes[index] * (gizmo.lengths[index] - half)
}

/// 立方体头在屏幕上的外接圆半径，保证旋转到对角线朝前时也能完整命中。
fn cube_screen_radius(gizmo: &Gizmo, center: Vec3, view: &GuideView) -> f32 {
    let half = gizmo.size * 0.055;
    let depth = view.depth(center).max(0.1);
    half * 3.0_f32.sqrt() * view.pixels_per_world.max(1.0) / depth
}

fn append_rings(
    gizmo: &Gizmo,
    radius: f32,
    hovered: Option<usize>,
    out: &mut Vec<RasterPrimitive>,
) {
    for (index, axis) in gizmo.axes.iter().enumerate() {
        out.push(RasterPrimitive {
            mesh: MeshKind::Ring,
            model: Mat4::from_translation(gizmo.origin)
                * rotation_z_to(*axis)
                * Mat4::from_scale(Vec3::splat(radius)),
            color: axis_color(index, hovered == Some(index)),
            highlight: if hovered == Some(index) { 1.0 } else { 0.0 },
        });
    }
}

/// 三个圆环各自平面内的中心面片：外侧深色方框与内侧浅色方片。
///
/// 这些面片互相垂直且共心，参与正常深度遮挡，因此按前后关系互相遮挡。
fn append_ring_center_patches(gizmo: &Gizmo, out: &mut Vec<RasterPrimitive>) {
    let outline = gizmo.size * PATCH_OUTLINE_EXTENT;
    let face = gizmo.size * PATCH_FACE_EXTENT;
    for axis in gizmo.axes {
        let rotation = rotation_z_to(axis);
        let model = Mat4::from_translation(gizmo.origin) * rotation;
        out.push(RasterPrimitive {
            mesh: MeshKind::Quad,
            model: model * Mat4::from_scale(Vec3::splat(face)),
            color: PATCH_FACE_COLOR,
            highlight: 0.0,
        });
        out.push(RasterPrimitive {
            mesh: MeshKind::QuadFrame,
            model: model * Mat4::from_scale(Vec3::splat(outline)),
            color: PATCH_OUTLINE_COLOR,
            highlight: 0.0,
        });
    }
}

fn axis_color(index: usize, hovered: bool) -> [f32; 3] {
    let base = match index {
        0 => AXIS_X,
        1 => AXIS_Y,
        _ => AXIS_Z,
    };
    if hovered {
        let max = base[0].max(base[1]).max(base[2]).max(f32::EPSILON);
        let scale = (1.0 + HOVER_LIGHTEN).min(1.0 / max);
        base.map(|channel| channel * scale)
    } else {
        base
    }
}

fn sphere(center: Vec3, radius: f32, color: [f32; 3], highlight: f32) -> RasterPrimitive {
    RasterPrimitive {
        mesh: MeshKind::Sphere,
        model: Mat4::from_translation(center) * Mat4::from_scale(Vec3::splat(radius)),
        color,
        highlight,
    }
}

fn cylinder(
    start: Vec3,
    end: Vec3,
    radius: f32,
    color: [f32; 3],
    highlight: f32,
) -> RasterPrimitive {
    let direction = end - start;
    let half_length = direction.length() * 0.5;
    RasterPrimitive {
        mesh: MeshKind::Cylinder,
        model: Mat4::from_translation((start + end) * 0.5)
            * rotation_y_to(direction)
            * Mat4::from_scale(Vec3::new(radius, half_length, radius)),
        color,
        highlight,
    }
}

fn cone(base: Vec3, tip: Vec3, radius: f32, color: [f32; 3], highlight: f32) -> RasterPrimitive {
    let direction = tip - base;
    let half_length = direction.length() * 0.5;
    RasterPrimitive {
        mesh: MeshKind::Cone,
        model: Mat4::from_translation((base + tip) * 0.5)
            * rotation_y_to(direction)
            * Mat4::from_scale(Vec3::new(radius, half_length, radius)),
        color,
        highlight,
    }
}

fn cube(
    center: Vec3,
    half: f32,
    rotation: Mat4,
    color: [f32; 3],
    highlight: f32,
) -> RasterPrimitive {
    RasterPrimitive {
        mesh: MeshKind::Cube,
        model: Mat4::from_translation(center) * rotation * Mat4::from_scale(Vec3::splat(half)),
        color,
        highlight,
    }
}

fn rotation_y_to(direction: Vec3) -> Mat4 {
    if direction.length_squared() <= f32::EPSILON {
        return Mat4::IDENTITY;
    }
    Mat4::from_quat(Quat::from_rotation_arc(Vec3::Y, direction.normalize()))
}

fn rotation_z_to(direction: Vec3) -> Mat4 {
    if direction.length_squared() <= f32::EPSILON {
        return Mat4::IDENTITY;
    }
    Mat4::from_quat(Quat::from_rotation_arc(Vec3::Z, direction.normalize()))
}

fn ring_distance(gizmo: &Gizmo, index: usize, cursor: [f32; 2], view: &GuideView) -> f32 {
    let radius = gizmo.size * 0.85 * (1.0 + RING_INNER_RATIO) * 0.5;
    let [u, v] = ring_basis(gizmo, index);
    let point = |angle: f32| gizmo.origin + (u * angle.cos() + v * angle.sin()) * radius;
    let mut best = f32::INFINITY;
    let mut previous = view.project(point(0.0));
    for step in 1..=RING_SEGMENTS {
        let angle = std::f32::consts::TAU * step as f32 / RING_SEGMENTS as f32;
        let current = view.project(point(angle));
        if let (Some(start), Some(end)) = (previous, current) {
            best = best.min(distance_to_segment(cursor, start, end));
        }
        previous = current;
    }
    best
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
mod tests;
