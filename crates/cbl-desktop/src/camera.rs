//! 自由摄像机：位置与朝向独立。
//!
//! 旋转只改变视线方向，平移立即改变位置，滚轮前后移动只改变目标位置，
//! 由 [`Camera::update`] 逐帧逼近——速度随剩余距离自适应加快，因此不会跳变。
//! 视口高度改变时调整垂直视角，保持相同场景距离下的像素尺寸不变。
//! Ctrl+滚轮改变目标 FOV 基准倍率，并以恒定速度线性过渡。

use std::f32::consts::PI;

use glam::{
    Mat4, Vec2, Vec3, Vec4,
    camera::rh::{proj::directx, view},
};

use crate::gui_state::CameraGuiState;

const MAX_PITCH: f32 = 89.0 * PI / 180.0;
/// 每像素拖拽旋转的角度。
const ROTATE_RADIANS_PER_PIXEL: f32 = 0.002;
/// 滚轮每行前进的距离（相对 [`Camera::focus_depth`]）。
const MOVE_PER_LINE: f32 = 0.1;
const MIN_MOVE_PER_LINE: f32 = 0.01;
const MAX_MOVE_PER_LINE: f32 = 10.0;
const MOVE_PER_LINE_STEP: f32 = 0.01;
/// 小位移时的基准速度，单位为每秒多少倍 [`Camera::focus_depth`]。
const MIN_MOVE_SPEED: f32 = 1.3;
/// 剩余距离每增加一倍 [`Camera::focus_depth`]，每秒速度增加的倍数。
const MOVE_SPEED_GAIN: f32 = 3.0;
/// 速度上限，单位为每秒多少倍 [`Camera::focus_depth`]，避免大跨度滚动时一帧冲过。
const MAX_MOVE_SPEED: f32 = 8.0;
const PLAY_MOVE_MAX_SPEED: f32 = 3.0;
const PLAY_MOVE_ACCELERATION: f32 = 6.0;
const PLAY_MOVE_DECELERATION: f32 = 8.0;
/// 平移与前进的换算深度下限，避免摄像机贴近原点时速度归零。
const MIN_FOCUS_DEPTH: f32 = 0.1;
const NEAR: f32 = 0.05;
const FAR: f32 = 1000.0;
const BASE_FOV_Y: f32 = 45.0 * PI / 180.0;
const MIN_FOV_Y: f32 = 10.0 * PI / 180.0;
const MAX_FOV_Y: f32 = 120.0 * PI / 180.0;
const FOV_PER_LINE: f32 = 3.0 * PI / 180.0;
const FOVB_SPEED: f32 = 6.0;
const DEFAULT_REFERENCE_HEIGHT: f32 = 800.0;
const DEFAULT_POSITION: Vec3 = Vec3::new(2.0, 1.6, 3.0);

pub struct Camera {
    position: Vec3,
    target_position: Vec3,
    yaw: f32,
    pitch: f32,
    fovb: f32,
    target_fovb: f32,
    viewport_height: Option<u32>,
    play_velocity: Vec3,
    move_per_line: f32,
}

impl Default for Camera {
    /// 位于 [`DEFAULT_POSITION`]，朝向原点。
    fn default() -> Self {
        let direction = -DEFAULT_POSITION.normalize();
        Self {
            position: DEFAULT_POSITION,
            target_position: DEFAULT_POSITION,
            yaw: direction.x.atan2(-direction.z),
            pitch: direction.y.asin(),
            fovb: fovb_from_fov(BASE_FOV_Y, DEFAULT_REFERENCE_HEIGHT),
            target_fovb: fovb_from_fov(BASE_FOV_Y, DEFAULT_REFERENCE_HEIGHT),
            viewport_height: None,
            play_velocity: Vec3::ZERO,
            move_per_line: MOVE_PER_LINE,
        }
    }
}

impl Camera {
    pub fn position(&self) -> Vec3 {
        self.position
    }

    /// 根据物理像素高度推算垂直视角，保持单位世界长度投影到屏幕的像素数不变。
    ///
    /// 第一次收到非零高度时，按基准 45° 视场角初始化 FOV 基准倍率；
    /// 后续只改变投影视角，不移动摄像机。
    /// 宽度为 0 或高度为 0 时忽略，最小化窗口恢复后可正常更新。
    pub fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        if self.viewport_height.is_none() {
            let scale = height as f32 / DEFAULT_REFERENCE_HEIGHT;
            self.fovb *= scale;
            self.target_fovb *= scale;
        }
        self.viewport_height = Some(height);
    }

    /// 当前 FOV 基准倍率。
    ///
    /// 在摄像机前方单位深度的屏幕平面上，世界坐标系中长度为 1 的线段
    /// 投影为 [`Camera::fovb`] × 200 个物理像素。
    pub fn fovb(&self) -> f32 {
        self.fovb
    }

    /// 摄像机前方单位深度处，长度为一个世界单位的线段投影出的物理像素数。
    pub fn pixels_per_world(&self) -> f32 {
        self.fovb * 200.0
    }

    /// Build 模式下每格滚轮对应的目标移动距离系数。
    pub fn build_move_distance(&self) -> f32 {
        self.move_per_line
    }

    /// 按滚轮行数调整 Build 模式每格滚轮的移动距离系数，范围为 0.01 到 10.00。
    pub fn adjust_build_move_distance(&mut self, lines: f32) {
        self.move_per_line = (self.move_per_line + lines * MOVE_PER_LINE_STEP)
            .clamp(MIN_MOVE_PER_LINE, MAX_MOVE_PER_LINE);
    }

    pub(crate) fn gui_settings(&self) -> CameraGuiState {
        let height = self
            .viewport_height
            .map_or(DEFAULT_REFERENCE_HEIGHT, |height| height as f32);
        CameraGuiState {
            lens: crate::gui_state::CameraLensState {
                vertical_fov_radians: fov_y_from_fovb(self.target_fovb, height),
            },
            build: crate::gui_state::BuildCameraState {
                wheel_distance: self.move_per_line,
            },
        }
    }

    pub(crate) fn restore_gui_settings(
        &mut self,
        settings: &CameraGuiState,
    ) -> Result<(), &'static str> {
        let fov_y = settings.lens.vertical_fov_radians;
        let move_per_line = settings.build.wheel_distance;
        if !fov_y.is_finite() || !move_per_line.is_finite() {
            return Err("摄像机设置包含非有限数值");
        }

        let height = self
            .viewport_height
            .map_or(DEFAULT_REFERENCE_HEIGHT, |height| height as f32);
        let fov_y = fov_y.clamp(MIN_FOV_Y, MAX_FOV_Y);
        self.fovb = fovb_from_fov(fov_y, height);
        self.target_fovb = self.fovb;
        self.move_per_line = move_per_line.clamp(MIN_MOVE_PER_LINE, MAX_MOVE_PER_LINE);
        Ok(())
    }

    pub fn direction(&self) -> Vec3 {
        let (sin_yaw, cos_yaw) = self.yaw.sin_cos();
        let (sin_pitch, cos_pitch) = self.pitch.sin_cos();
        Vec3::new(sin_yaw * cos_pitch, sin_pitch, -cos_yaw * cos_pitch)
    }

    pub fn view(&self) -> Mat4 {
        view::look_to_mat4(self.position, self.direction(), Vec3::Y)
    }

    pub fn view_projection(&self, aspect: f32) -> Mat4 {
        let height = self
            .viewport_height
            .map_or(DEFAULT_REFERENCE_HEIGHT, |height| height as f32);
        let fov_y = fov_y_from_fovb(self.fovb(), height);
        directx::perspective(fov_y, aspect, NEAR, FAR) * self.view()
    }

    /// 经过视口归一化坐标 `uv`（左上 `(0, 0)`、右下 `(1, 1)`）的射线，返回起点与单位方向。
    pub fn ray(&self, uv: Vec2, aspect: f32) -> (Vec3, Vec3) {
        let ndc = Vec2::new(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
        let far = self.view_projection(aspect).inverse() * Vec4::new(ndc.x, ndc.y, 1.0, 1.0);
        (
            self.position,
            (far.truncate() / far.w - self.position).normalize(),
        )
    }

    /// 按屏幕像素位移旋转视线：水平拖动让视线向右转，竖直拖动向上/下看。
    ///
    /// 俯仰角被限制在 ±89°，避免视线与世界上轴重合。位置不变。
    pub fn rotate(&mut self, dx: f32, dy: f32) {
        self.yaw += dx * ROTATE_RADIANS_PER_PIXEL;
        self.pitch = (self.pitch - dy * ROTATE_RADIANS_PER_PIXEL).clamp(-MAX_PITCH, MAX_PITCH);
    }

    /// 在视线平面内平移摄像机，使画面内容跟随光标移动。
    ///
    /// 立即改变当前位置与目标位置，不会留下未完成的移动。
    /// 每像素对应的世界长度按 [`Camera::focus_depth`] 与视口高度换算，
    /// `viewport_height` <= 0 时不做任何事。
    pub fn pan(&mut self, dx: f32, dy: f32, viewport_height: f32) {
        if viewport_height <= 0.0 {
            return;
        }
        let forward = self.direction();
        let right = forward.cross(Vec3::Y).normalize();
        let up = right.cross(forward);

        let fov_y = fov_y_from_fovb(self.fovb, viewport_height);
        let world_per_pixel = 2.0 * self.focus_depth() * (fov_y * 0.5).tan() / viewport_height;
        let offset = (up * dy - right * dx) * world_per_pixel;
        self.position += offset;
        self.target_position += offset;
    }

    /// 沿视线前后移动：`lines` 为滚轮行数，正值前进。
    ///
    /// 只移动目标位置，实际位移由 [`Camera::update`] 逐帧完成。
    pub fn move_forward(&mut self, lines: f32) {
        self.target_position +=
            self.direction() * (lines * self.move_per_line * self.focus_depth());
    }

    /// 根据滚轮行数调整 FOV 基准倍率目标：正值增大倍率、缩小视场角，
    /// 负值减小倍率、扩大视场角。
    ///
    /// 垂直视场角被限制在 10° 到 120°；实际倍率通过 [`Camera::update`] 逐帧线性过渡。
    pub fn adjust_fov(&mut self, lines: f32) {
        let height = self
            .viewport_height
            .map_or(DEFAULT_REFERENCE_HEIGHT, |height| height as f32);
        let target_fov_y = fov_y_from_fovb(self.target_fovb, height);
        let target_fov_y = (target_fov_y - lines * FOV_PER_LINE).clamp(MIN_FOV_Y, MAX_FOV_Y);
        self.target_fovb = fovb_from_fov(target_fov_y, height);
    }

    /// 按帧间隔 `dt`（秒）沿直线把位置推向目标位置，到达后精确停在目标上且不越过。
    ///
    /// 速度随剩余距离增长（从 [`MIN_MOVE_SPEED`] 起按 [`MOVE_SPEED_GAIN`] 加速，
    /// 上限 [`MAX_MOVE_SPEED`]）：小位移平滑过渡，大跨度滚动不会拖沓。FOV 基准倍率以恒定速度线性过渡。
    pub fn update(&mut self, dt: f32) {
        let offset = self.target_position - self.position;
        let remaining = offset.length();
        if remaining > 0.0 {
            let depth = self.focus_depth();
            let relative_remaining = remaining / depth;
            let speed =
                (MIN_MOVE_SPEED + MOVE_SPEED_GAIN * relative_remaining).min(MAX_MOVE_SPEED) * depth;
            let step = speed * dt;
            self.position = if step >= remaining {
                self.target_position
            } else {
                self.position + offset * (step / remaining)
            };
        }
        self.fovb = approach(self.fovb, self.target_fovb, FOVB_SPEED * dt);
    }

    /// 根据归一化移动方向更新 Play 模式速度，并把位移同步到当前位置和滚轮目标位置。
    ///
    /// 有输入时按恒定加速度增加速度向量长度并跟随输入方向，达到最大速度后匀速；
    /// 无输入时保留当前方向并按恒定减速度将速度向量长度降至零。
    pub fn update_play_movement(&mut self, dt: f32, direction: Vec3) {
        if dt <= 0.0 {
            return;
        }
        let input_direction = direction.normalize_or_zero();
        let current_speed = self.play_velocity.length();
        let (velocity_direction, next_speed) = if input_direction == Vec3::ZERO {
            (
                self.play_velocity.normalize_or_zero(),
                (current_speed - PLAY_MOVE_DECELERATION * dt).max(0.0),
            )
        } else {
            (
                input_direction,
                (current_speed + PLAY_MOVE_ACCELERATION * dt).min(PLAY_MOVE_MAX_SPEED),
            )
        };
        self.play_velocity = velocity_direction * next_speed;
        let displacement = self.play_velocity * dt;
        self.position += displacement;
        self.target_position += displacement;
    }

    /// 离开 Play 模式时清除残余移动速度。
    pub fn stop_play_movement(&mut self) {
        self.play_velocity = Vec3::ZERO;
    }

    /// 是否还有未完成的前后移动。
    pub fn is_animating(&self) -> bool {
        self.position != self.target_position
            || self.fovb != self.target_fovb
            || self.play_velocity != Vec3::ZERO
    }

    /// 用于换算平移与前进速度的参考距离：目标位置到原点的距离。
    fn focus_depth(&self) -> f32 {
        self.target_position.length().max(MIN_FOCUS_DEPTH)
    }
}

fn fovb_from_fov(fov_y: f32, viewport_height: f32) -> f32 {
    viewport_height / (400.0 * (fov_y * 0.5).tan())
}

fn fov_y_from_fovb(fovb: f32, viewport_height: f32) -> f32 {
    2.0 * (viewport_height / (400.0 * fovb)).atan()
}

fn approach(current: f32, target: f32, max_step: f32) -> f32 {
    let difference = target - current;
    if difference.abs() <= max_step {
        target
    } else {
        current + difference.signum() * max_step
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gui_state::{BuildCameraState, CameraLensState};
    use glam::Vec4;

    fn projected_line_pixels(camera: &Camera, width: u32, height: u32, axis: Vec3) -> f32 {
        let view_projection = camera.view_projection(width as f32 / height as f32);
        let center = camera.position + camera.direction();
        let start = center - axis * 0.5;
        let end = center + axis * 0.5;
        let start_clip = view_projection * Vec4::new(start.x, start.y, start.z, 1.0);
        let end_clip = view_projection * Vec4::new(end.x, end.y, end.z, 1.0);
        let start_ndc = start_clip.truncate() / start_clip.w;
        let end_ndc = end_clip.truncate() / end_clip.w;
        let delta = end_ndc - start_ndc;
        ((delta.x * width as f32 * 0.5).powi(2) + (delta.y * height as f32 * 0.5).powi(2)).sqrt()
    }

    #[test]
    fn rotate_clamps_pitch_and_keeps_position() {
        let mut camera = Camera::default();
        let position = camera.position;

        camera.rotate(0.0, f32::MAX);
        assert_eq!(camera.pitch, -MAX_PITCH);
        camera.rotate(0.0, f32::MIN);
        assert_eq!(camera.pitch, MAX_PITCH);
        assert_eq!(camera.position, position);
    }

    #[test]
    fn move_forward_glides_to_target_along_view_direction() {
        let mut camera = Camera::default();
        let before = camera.position;
        camera.move_forward(1.0);
        assert_eq!(camera.position, before);
        assert!(camera.is_animating());

        camera.update(0.01);
        assert!(camera.position.distance(before) > 0.0);
        assert!(camera.position.distance(before) < 0.1 * 4.0);

        camera.update(10.0);
        assert!(!camera.is_animating());
        let displacement = camera.position - before;
        assert!(displacement.normalize().dot(camera.direction()) > 0.999);
    }

    #[test]
    fn longer_travel_moves_faster() {
        let mut near = Camera::default();
        let mut far = Camera::default();
        near.move_forward(1.0);
        far.move_forward(20.0);

        let near_start = near.position;
        let far_start = far.position;
        near.update(0.01);
        far.update(0.01);

        let near_speed = near.position.distance(near_start);
        let far_speed = far.position.distance(far_start);
        assert!(far_speed > near_speed * 2.0);
    }

    #[test]
    fn update_is_frame_rate_independent() {
        let mut camera = Camera::default();
        camera.move_forward(2.0);
        let target = camera.target_position;

        let mut stepped = Camera::default();
        stepped.move_forward(2.0);
        for _ in 0..60 {
            stepped.update(0.01);
        }
        camera.update(0.6);
        assert!(camera.position.distance(target) < 1e-4);
        assert!(stepped.position.distance(target) < 1e-4);
    }

    #[test]
    fn play_movement_accelerates_and_decelerates_by_velocity_magnitude() {
        let mut camera = Camera::default();
        let diagonal = Vec3::new(1.0, 0.0, 1.0);

        camera.update_play_movement(0.25, diagonal);
        assert!((camera.play_velocity.length() - 1.5).abs() < 1e-6);
        camera.update_play_movement(0.5, diagonal);
        assert!((camera.play_velocity.length() - PLAY_MOVE_MAX_SPEED).abs() < 1e-6);

        camera.update_play_movement(0.1, Vec3::X);
        assert!((camera.play_velocity.length() - PLAY_MOVE_MAX_SPEED).abs() < 1e-6);
        assert!(camera.play_velocity.normalize().abs_diff_eq(Vec3::X, 1e-6));

        camera.update_play_movement(0.25, Vec3::ZERO);
        assert!((camera.play_velocity.length() - 1.0).abs() < 1e-6);
        assert!(camera.play_velocity.normalize().abs_diff_eq(Vec3::X, 1e-6));
        camera.update_play_movement(1.0, Vec3::ZERO);
        assert_eq!(camera.play_velocity, Vec3::ZERO);
        assert!(!camera.is_animating());
    }

    #[test]
    fn fovb_changes_linearly_toward_wheel_target() {
        let mut camera = Camera::default();
        let initial_fovb = camera.fovb;
        camera.adjust_fov(2.0);
        let target_fovb = camera.target_fovb;

        assert_eq!(camera.fovb, initial_fovb);
        assert!(camera.is_animating());
        camera.update(0.01);
        assert!((camera.fovb - (initial_fovb + FOVB_SPEED * 0.01)).abs() < 1e-6);
        camera.update(1.0);
        assert_eq!(camera.fovb, target_fovb);
        assert!(!camera.is_animating());
    }

    #[test]
    fn fov_is_clamped_to_supported_range() {
        let mut camera = Camera::default();
        camera.adjust_fov(f32::MAX);
        assert!(
            (fov_y_from_fovb(camera.target_fovb, DEFAULT_REFERENCE_HEIGHT) - MIN_FOV_Y).abs()
                < 1e-6
        );
        camera.adjust_fov(f32::MIN);
        assert!(
            (fov_y_from_fovb(camera.target_fovb, DEFAULT_REFERENCE_HEIGHT) - MAX_FOV_Y).abs()
                < 1e-6
        );
    }

    #[test]
    fn build_move_distance_adjusts_wheel_target_and_stays_in_range() {
        let mut camera = Camera::default();
        let initial_distance = camera.build_move_distance();
        camera.adjust_build_move_distance(2.0);
        assert!((camera.build_move_distance() - initial_distance - 0.02).abs() < 1e-6);

        let initial_position = camera.target_position;
        camera.move_forward(1.0);
        assert!(
            (camera.target_position.distance(initial_position)
                - camera.build_move_distance() * initial_position.length())
            .abs()
                < 1e-5
        );

        camera.adjust_build_move_distance(f32::MAX);
        assert_eq!(camera.build_move_distance(), MAX_MOVE_PER_LINE);
        camera.adjust_build_move_distance(f32::MIN);
        assert_eq!(camera.build_move_distance(), MIN_MOVE_PER_LINE);
    }

    #[test]
    fn restoring_gui_settings_does_not_restore_camera_pose() {
        let mut camera = Camera::default();
        camera.resize(1280, 800);
        let position = camera.position;
        let target_position = camera.target_position;
        let yaw = camera.yaw;
        let pitch = camera.pitch;
        let settings = CameraGuiState {
            lens: CameraLensState {
                vertical_fov_radians: 0.8,
            },
            build: BuildCameraState {
                wheel_distance: 0.45,
            },
        };

        camera.restore_gui_settings(&settings).unwrap();

        assert_eq!(camera.position, position);
        assert_eq!(camera.target_position, target_position);
        assert_eq!(camera.yaw, yaw);
        assert_eq!(camera.pitch, pitch);
        assert!((camera.build_move_distance() - 0.45).abs() < 1e-6);
        assert!(
            (fov_y_from_fovb(camera.fovb(), 800.0) - settings.lens.vertical_fov_radians).abs()
                < 1e-6
        );
    }

    #[test]
    fn pan_moves_perpendicular_to_view_and_ignores_zero_height() {
        let mut camera = Camera::default();
        let before = camera.position;
        camera.pan(10.0, 10.0, 0.0);
        assert_eq!(camera.position, before);

        camera.pan(10.0, 0.0, 100.0);
        let displacement = camera.position - before;
        let right = camera.direction().cross(Vec3::Y).normalize();
        assert!(displacement.dot(camera.direction()).abs() < 1e-5);
        assert!(displacement.dot(right) < 0.0);
        assert!(!camera.is_animating());
    }

    #[test]
    fn resize_preserves_world_to_pixel_scale() {
        let mut camera = Camera::default();
        camera.resize(1280, 800);
        let right = camera.direction().cross(Vec3::Y).normalize();
        let up = right.cross(camera.direction());
        let baseline = [
            projected_line_pixels(&camera, 1280, 800, right),
            projected_line_pixels(&camera, 1280, 800, up),
        ];
        camera.resize(1920, 1200);
        let larger = [
            projected_line_pixels(&camera, 1920, 1200, right),
            projected_line_pixels(&camera, 1920, 1200, up),
        ];
        camera.resize(800, 800);
        let wider = [
            projected_line_pixels(&camera, 800, 800, right),
            projected_line_pixels(&camera, 800, 800, up),
        ];

        for i in 0..2 {
            assert!((baseline[i] - larger[i]).abs() < 1e-3);
            assert!((baseline[i] - wider[i]).abs() < 1e-3);
            assert!((baseline[i] - camera.fovb() * 200.0).abs() < 1e-3);
        }
    }

    /// 覆盖层的深度判定与路径追踪写进 alpha 的深度同量纲：投影的 `clip.w`
    /// 等于沿视线方向的距离 `distance · dot(ray, forward)`。
    /// 视口归一化坐标对应的射线必须与投影一致：中心射线即视线方向，
    /// 左上/右下象限分别偏向屏幕的上/右与下/左。
    #[test]
    fn ray_through_viewport_coordinates_follows_the_projection() {
        let mut camera = Camera::default();
        camera.resize(1280, 800);
        let aspect = 1280.0 / 800.0;
        let forward = camera.direction();
        let right = forward.cross(Vec3::Y).normalize();
        let up = right.cross(forward);

        let (origin, center) = camera.ray(Vec2::splat(0.5), aspect);
        assert_eq!(origin, camera.position());
        assert!(center.abs_diff_eq(forward, 1e-4), "center={center:?}");

        let (_, corner) = camera.ray(Vec2::new(0.75, 0.25), aspect);
        assert!(corner.dot(right) > 0.0);
        assert!(corner.dot(up) > 0.0);
    }

    #[test]
    fn clip_w_is_the_distance_along_the_view_direction() {
        let mut camera = Camera::default();
        camera.resize(1280, 800);
        let view_projection = camera.view_projection(1280.0 / 800.0);
        let forward = camera.direction();

        for point in [
            Vec3::ZERO,
            Vec3::new(-1.0, 0.5, 2.0),
            Vec3::new(3.0, -2.0, 1.0),
        ] {
            let offset = point - camera.position();
            let clip = view_projection * point.extend(1.0);
            assert!(clip.w > 0.0);
            assert!((clip.w - offset.dot(forward)).abs() < 1e-5);
        }
    }

    #[test]
    fn fovb_matches_unit_line_pixel_length_on_reference_plane() {
        let mut camera = Camera::default();
        camera.resize(1280, 800);
        let right = camera.direction().cross(Vec3::Y).normalize();
        let unit_line_pixels = projected_line_pixels(&camera, 1280, 800, right);

        assert!(
            (unit_line_pixels - camera.fovb() * 200.0).abs() < 1e-3,
            "projected={unit_line_pixels}, fovb pixels={}",
            camera.fovb() * 200.0
        );
    }

    #[test]
    fn resize_preserves_pixel_scale_after_fov_adjustment() {
        let mut camera = Camera::default();
        camera.resize(1280, 800);
        camera.adjust_fov(3.0);
        camera.update(1.0);
        let right = camera.direction().cross(Vec3::Y).normalize();
        let up = right.cross(camera.direction());
        let baseline = [
            projected_line_pixels(&camera, 1280, 800, right),
            projected_line_pixels(&camera, 1280, 800, up),
        ];

        camera.resize(1920, 1200);
        let resized = [
            projected_line_pixels(&camera, 1920, 1200, right),
            projected_line_pixels(&camera, 1920, 1200, up),
        ];

        for i in 0..2 {
            assert!((baseline[i] - resized[i]).abs() < 1e-3);
        }
    }

    #[test]
    fn resize_ignores_zero_dimensions() {
        let mut camera = Camera::default();
        camera.resize(1280, 800);
        let fovb = camera.fovb;

        camera.resize(0, 600);
        camera.resize(800, 0);

        assert_eq!(camera.fovb, fovb);
    }
}
