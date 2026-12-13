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

    camera.update(0.01);
    assert!(camera.position.distance(before) > 0.0);
    assert!(camera.position.distance(before) < 0.1 * 4.0);

    camera.update(10.0);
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
}

#[test]
fn fovb_changes_linearly_toward_wheel_target() {
    let mut camera = Camera::default();
    let initial_fovb = camera.fovb;
    camera.adjust_fov(2.0);
    let target_fovb = camera.target_fovb;

    assert_eq!(camera.fovb, initial_fovb);
    camera.update(0.01);
    assert!((camera.fovb - (initial_fovb + FOVB_SPEED * 0.01)).abs() < 1e-6);
    camera.update(1.0);
    assert_eq!(camera.fovb, target_fovb);
}

#[test]
fn fov_is_clamped_to_supported_range() {
    let mut camera = Camera::default();
    camera.adjust_fov(f32::MAX);
    assert!(
        (fov_y_from_fovb(camera.target_fovb, DEFAULT_REFERENCE_HEIGHT) - MIN_FOV_Y).abs() < 1e-6
    );
    camera.adjust_fov(f32::MIN);
    assert!(
        (fov_y_from_fovb(camera.target_fovb, DEFAULT_REFERENCE_HEIGHT) - MAX_FOV_Y).abs() < 1e-6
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
        (fov_y_from_fovb(camera.fovb(), 800.0) - settings.lens.vertical_fov_radians).abs() < 1e-6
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
