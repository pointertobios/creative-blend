use std::{
    sync::{Arc, atomic::AtomicBool},
    time::{Duration, Instant},
};

use glam::{Mat4, Vec3};

use super::{
    completed_frame,
    pacing::{MAX_CHUNKS, MAX_QUEUE_HORIZON, MIN_QUEUE_HORIZON, Pacing, chunks_for, split_rows},
    publication::GuideFrames,
    worker::{InflightSubmissions, WorkerFrame},
};
use crate::{
    guides::{FrameCamera, GuideFrame, GuideSegment},
    scene::gaussian_normalization,
};

fn validate_wgsl(source: &str) {
    let module = naga::front::wgsl::parse_str(source).expect("WGSL source should parse");
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .expect("WGSL module should validate");
}

/// 只要还有设备没算完同一帧就不能发布，进度不齐时取最慢的那个。
#[test]
fn publishing_waits_for_every_device_to_finish_the_same_frame() {
    assert_eq!(
        completed_frame(&[true, true], &[Some(7), Some(7)]),
        Some(7),
        "全部完成同一帧时发布该帧"
    );
    assert_eq!(
        completed_frame(&[true, true], &[Some(8), Some(7)]),
        Some(7),
        "进度不一致时退到最慢的设备"
    );
    assert_eq!(
        completed_frame(&[true, true], &[Some(7), None]),
        None,
        "有设备还没完成任何帧时不发布"
    );
    assert_eq!(
        completed_frame(&[true, false], &[Some(7), None]),
        Some(7),
        "不参与本帧的设备不阻塞发布"
    );
    assert_eq!(
        completed_frame(&[false, false], &[None, None]),
        None,
        "没有任何设备参与时不发布"
    );
}

#[test]
fn inflight_submissions_retire_in_submission_order() {
    let frame = |frame_index| WorkerFrame {
        frame_index,
        rows: 0..1,
        done: Arc::new(AtomicBool::new(true)),
        submitted_at: Instant::now(),
        chunks: 1,
    };
    let mut inflight = InflightSubmissions::default();
    assert_eq!(inflight.front().map(|frame| frame.frame_index), None);
    inflight.push(frame(0));
    inflight.push(frame(1));
    assert_eq!(inflight.len(), 2);
    assert_eq!(inflight.front().map(|frame| frame.frame_index), Some(0));
    assert_eq!(inflight.pop_front().map(|frame| frame.frame_index), Some(0));
    assert_eq!(inflight.pop_front().map(|frame| frame.frame_index), Some(1));
    assert_eq!(inflight.front().map(|frame| frame.frame_index), None);
}

const CHUNK_TARGET: Duration = Duration::from_millis(5);

/// 分块数让单块耗时落在目标上，并且每帧最多改变一倍。
#[test]
fn chunk_count_follows_measured_chunk_time() {
    assert_eq!(
        chunks_for(None, None, CHUNK_TARGET),
        1,
        "首次提交先整帧跑一遍"
    );
    assert_eq!(
        chunks_for(Some(13), None, CHUNK_TARGET),
        13,
        "还没有块级样本时沿用上一帧的块数"
    );
    assert_eq!(
        chunks_for(Some(13), Some(CHUNK_TARGET), CHUNK_TARGET),
        13,
        "正好命中目标时保持不变"
    );
    assert_eq!(
        chunks_for(Some(4), Some(CHUNK_TARGET * 13), CHUNK_TARGET),
        8,
        "单块远超目标时这一帧最多翻倍"
    );
    assert_eq!(
        chunks_for(Some(8), Some(CHUNK_TARGET / 4), CHUNK_TARGET),
        4,
        "单块远低于目标时这一帧最多减半"
    );
    assert_eq!(
        chunks_for(Some(64), Some(Duration::from_micros(50)), CHUNK_TARGET),
        32,
        "压缩到一块之前逐帧减半，不会一次跳到底"
    );
    assert_eq!(
        chunks_for(Some(1), Some(Duration::from_secs(60)), CHUNK_TARGET),
        2,
        "极慢的帧也只会翻倍，不会一次跳到上限"
    );
    assert_eq!(
        chunks_for(Some(u32::MAX / 2), Some(CHUNK_TARGET), CHUNK_TARGET),
        MAX_CHUNKS,
        "块数不会越过上限"
    );
    assert_eq!(
        chunks_for(Some(8), Some(CHUNK_TARGET), Duration::ZERO),
        8,
        "目标为零时保持不变，不做除零"
    );
}

/// 采样稳定时块数逐帧收敛到"总开销 ÷ 目标"，并停在目标附近。
#[test]
fn chunk_count_settles_on_the_target() {
    // 每帧的真实开销 = 块数 × 单块耗时，单块耗时里含固定的每块开销。
    let overhead = Duration::from_millis(1);
    let work = Duration::from_millis(20);
    let mut chunks = 64_u32;
    for _ in 0..12 {
        let per_chunk = work / chunks + overhead;
        chunks = chunks_for(Some(chunks), Some(per_chunk), CHUNK_TARGET);
    }
    let per_chunk = work / chunks + overhead;
    assert!(
        per_chunk >= CHUNK_TARGET / 2 && per_chunk <= CHUNK_TARGET * 3 / 2,
        "收敛后单块耗时 {per_chunk:?} 应贴近目标 {CHUNK_TARGET:?}（块数 {chunks}）"
    );
}

/// 提交节奏跟着显示器刷新率走：排队上限与目标块时长都随周期缩放并夹在范围内。
#[test]
fn pacing_follows_the_display_refresh_period() {
    let at_60hz = Pacing::for_present_interval(Duration::from_micros(16_667));
    assert!(
        (at_60hz.horizon.as_secs_f64() - 0.013_333).abs() < 1e-4,
        "60 Hz 的排队上限是周期的 80%：{:?}",
        at_60hz.horizon
    );

    let at_144hz = Pacing::for_present_interval(Duration::from_micros(6_944));
    assert_eq!(at_144hz.horizon, MIN_QUEUE_HORIZON, "高刷走排队下限");

    let at_30hz = Pacing::for_present_interval(Duration::from_micros(33_333));
    assert_eq!(at_30hz.horizon, MAX_QUEUE_HORIZON, "低刷走排队上限");

    for interval in [
        Duration::from_micros(6_944),
        Duration::from_micros(16_667),
        Duration::from_micros(33_333),
    ] {
        let pacing = Pacing::for_present_interval(interval);
        assert!(
            pacing.chunk <= pacing.horizon,
            "单块不能超过整个排队上限：{:?}",
            pacing.chunk
        );
    }
}

/// 在飞块数按排队上限与实测单块耗时算：块短多排、块长少排，且始终夹在上下限之间。
#[test]
fn in_flight_chunks_follow_the_queue_horizon() {
    let pacing = Pacing::for_present_interval(Duration::from_micros(16_667));
    assert_eq!(
        pacing.depth(Duration::from_micros(4750)),
        3,
        "4.75 ms 的块在 13.3 ms 的排队上限里排三块"
    );
    assert_eq!(
        pacing.depth(Duration::from_millis(8)),
        2,
        "块很长时只排两块"
    );
    assert_eq!(
        pacing.depth(Duration::from_millis(1)),
        8,
        "块很短时多排几块，但不超过上限"
    );
    assert_eq!(
        pacing.depth(Duration::from_secs(1)),
        2,
        "测到荒唐的长块时也不能少于两块"
    );
}

/// 分块必须首尾相接、恰好覆盖整段，空范围也要产生一块（呈现设备没分到行时仍要提交）。
#[test]
fn split_rows_covers_the_range_without_gaps() {
    let chunks = split_rows(&(100..340), 7);
    assert_eq!(chunks.len(), 7);
    assert_eq!(chunks[0].start, 100);
    assert_eq!(chunks[6].end, 340);
    for pair in chunks.windows(2) {
        assert_eq!(pair[0].end, pair[1].start, "相邻块必须相接");
    }
    assert!(chunks.iter().all(|chunk| !chunk.is_empty()));

    let single = split_rows(&(100..340), 1);
    assert_eq!(single, vec![100..340]);

    let empty = split_rows(&(0..0), 9);
    assert_eq!(empty, vec![0..0], "空范围只产生一块空块");
}

/// 块数不能超过行数，否则会切出空块。
#[test]
fn split_rows_never_exceeds_one_chunk_per_row() {
    let chunks = split_rows(&(10..13), MAX_CHUNKS);
    assert_eq!(chunks.len(), 3);
    assert_eq!(chunks, vec![10..11, 11..12, 12..13]);
}

fn guide_frame(marker: f32) -> Arc<GuideFrame> {
    Arc::new(GuideFrame {
        segments: Arc::from([GuideSegment {
            start: Vec3::new(marker, 0.0, 0.0),
            end: Vec3::new(marker, 1.0, 0.0),
            color: [1.0; 3],
            width: 2.0,
            always_on_top: false,
        }]),
        camera: FrameCamera {
            view_projection: Mat4::IDENTITY,
            view: Mat4::IDENTITY,
            position: Vec3::new(marker, 0.0, 0.0),
            direction: Vec3::NEG_Z,
            pixels_per_world: 100.0,
        },
    })
}

/// 覆盖层跟着已发布的那一帧走：帧 `N` 的快照按 `N % 2` 存放，
/// 只会在 `N + 2` 提交时被覆盖。
#[test]
fn guide_snapshots_follow_the_published_frame_parity() {
    let mut frames = GuideFrames::default();
    assert!(frames.published(0).is_none());

    frames.submit(0, guide_frame(0.0));
    frames.submit(1, guide_frame(1.0));
    assert_eq!(frames.published(0).unwrap().segments[0].start.x, 0.0);
    assert_eq!(frames.published(1).unwrap().segments[0].start.x, 1.0);
    assert_eq!(frames.published(0).unwrap().camera.position.x, 0.0);
    assert_eq!(frames.published(1).unwrap().camera.position.x, 1.0);

    frames.submit(2, guide_frame(2.0));
    assert_eq!(frames.published(2).unwrap().segments[0].start.x, 2.0);
    assert_eq!(frames.published(2).unwrap().camera.position.x, 2.0);

    frames.clear();
    assert!(frames.published(0).is_none());
}

#[test]
fn path_tracing_compute_shader_is_valid() {
    validate_wgsl(include_str!("../path_trace.wgsl"));
}

/// 用细网格独立积分 `∫ weight · q dω`，验证中心在法线方向的高斯反射能量收敛到 1。
fn gaussian_energy(sigma_theta: f32, sigma_phi: f32) -> f32 {
    let gaussian = |value: f32, sigma: f32| (-value * value / (2.0 * sigma * sigma)).exp();
    let wrap = |angle: f32| {
        (angle + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI
    };
    const STEPS: usize = 1024;
    let dtheta = std::f32::consts::FRAC_PI_2 / STEPS as f32;
    let dphi = std::f32::consts::TAU / STEPS as f32;
    let mut n_phi = 0.0_f32;
    for j in 0..STEPS {
        let phi = (j as f32 + 0.5) * dphi;
        n_phi += gaussian(wrap(phi), sigma_phi) * dphi;
    }
    let (mut n_theta, mut z) = (0.0_f32, 0.0_f32);
    for i in 0..STEPS {
        let theta = (i as f32 + 0.5) * dtheta;
        let gt = gaussian(theta, sigma_theta);
        n_theta += gt * dtheta;
        for j in 0..STEPS {
            let phi = (j as f32 + 0.5) * dphi;
            let gp = gaussian(wrap(phi), sigma_phi);
            z += gt * gp * theta.cos() * theta.sin() * dtheta * dphi;
        }
    }
    gaussian_normalization(sigma_theta, sigma_phi).0 * z / (n_theta * n_phi)
}

#[test]
fn gaussian_reflection_is_energy_conserving() {
    for (sigma_theta, sigma_phi) in [(0.3, 0.4), (0.6, 0.5), (0.2, 0.3), (1.2, 2.0)] {
        let energy = gaussian_energy(sigma_theta, sigma_phi);
        assert!((energy - 1.0).abs() < 1e-2, "高斯反射能量 {energy} 偏离 1");
    }
}

/// 参数图单个通道的能量：`∫ factor/norm · g · cosθ sinθ dω = 1`（再乘反射强度）。
fn mapped_channel_energy(sigma_theta: f32, sigma_phi: f32, reflectance: f32) -> f32 {
    let (factor, norm) = gaussian_normalization(sigma_theta, sigma_phi);
    let gaussian = |value: f32, sigma: f32| (-value * value / (2.0 * sigma * sigma)).exp();
    let wrap = |angle: f32| {
        (angle + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI
    };
    const STEPS: usize = 1024;
    let dtheta = std::f32::consts::FRAC_PI_2 / STEPS as f32;
    let dphi = std::f32::consts::TAU / STEPS as f32;
    let mut integral = 0.0_f32;
    for i in 0..STEPS {
        let theta = (i as f32 + 0.5) * dtheta;
        let gt = gaussian(theta, sigma_theta);
        for j in 0..STEPS {
            let phi = (j as f32 + 0.5) * dphi;
            let gp = gaussian(wrap(phi), sigma_phi);
            integral += gt * gp * theta.cos() * theta.sin() * dtheta * dphi;
        }
    }
    reflectance * factor * integral / norm
}

#[test]
fn mapped_reflection_channels_are_energy_conserving() {
    for (sigma_theta, sigma_phi, reflectance) in [
        (0.3, 0.4, 0.2),
        (0.6, 0.5, 0.4),
        (0.25, 0.8, 0.6),
        (1.2, 2.0, 1.0),
    ] {
        let energy = mapped_channel_energy(sigma_theta, sigma_phi, reflectance);
        assert!(
            (energy - reflectance).abs() < 1e-2,
            "参数图通道能量 {energy} 偏离 {reflectance}"
        );
    }
}

/// 围绕 `center` 正交的一组坐标轴：`(切线、副切线)`。
fn disk_basis(center: Vec3) -> (Vec3, Vec3) {
    let helper = if center.y.abs() < 0.999 {
        Vec3::X
    } else {
        Vec3::Y
    };
    let tangent = center.cross(helper).normalize();
    (tangent, center.cross(tangent))
}

/// 与 `path_trace.wgsl` 的 `sun_direction` 一致：在角半径 `alpha`、中心 `center` 的盘内
/// 按立体角均匀取一个方向，`sample` 的两个分量都在 `[0, 1)`。
fn sun_disk_direction(center: Vec3, one_minus_cosine: f32, sample: [f32; 2]) -> Vec3 {
    let offset = sample[0] * one_minus_cosine;
    let cosine = 1.0 - offset;
    let sine = (offset * (2.0 - offset)).sqrt();
    let (tangent, bitangent) = disk_basis(center);
    let angle = std::f32::consts::TAU * sample[1];
    (center * cosine + tangent * (sine * angle.cos()) + bitangent * (sine * angle.sin()))
        .normalize()
}

/// 与 `path_trace.wgsl` 的 `reflection_density` 一致的高斯反射分布值：镜像方向为 `+Z`，
/// 极角从 `+Z` 量起、方位角在 `XY` 平面内量起。
fn gaussian_reflection_density(sigma: [f32; 2], normalization: (f32, f32), incident: Vec3) -> f32 {
    let (factor, norm) = normalization;
    let gaussian = |value: f32, sigma: f32| (-value * value / (2.0 * sigma * sigma)).exp();
    let theta = incident.z.clamp(-1.0, 1.0).acos();
    let phi = incident.y.atan2(incident.x).abs();
    let wrapped = phi.min(std::f32::consts::TAU - phi);
    gaussian(theta, sigma[0]) * gaussian(wrapped, sigma[1]) * factor / norm
}

/// 直接在角半径 `alpha` 的盘上积分 `∫ f · cosθ dω`，作为单样本估计的对照。
fn sun_disk_integral(sigma: [f32; 2], normalization: (f32, f32), center: Vec3, alpha: f32) -> f32 {
    const RADIAL_STEPS: usize = 256;
    const ANGULAR_STEPS: usize = 512;
    let (tangent, bitangent) = disk_basis(center);
    let radial_step = alpha / RADIAL_STEPS as f32;
    let angular_step = std::f32::consts::TAU / ANGULAR_STEPS as f32;
    let mut total = 0.0;
    for radial in 0..RADIAL_STEPS {
        let distance = (radial as f32 + 0.5) * radial_step;
        let (sin_distance, cos_distance) = distance.sin_cos();
        for angular in 0..ANGULAR_STEPS {
            let angle = (angular as f32 + 0.5) * angular_step;
            let incident = (center * cos_distance
                + tangent * (sin_distance * angle.cos())
                + bitangent * (sin_distance * angle.sin()))
            .normalize();
            total += gaussian_reflection_density(sigma, normalization, incident)
                * incident.z.max(0.0)
                * sin_distance;
        }
    }
    total * radial_step * angular_step
}

/// 与 `path_trace.wgsl` 的 `sun_contribution` 一致的单样本估计在盘上的均值。
fn sun_disk_estimate(
    sigma: [f32; 2],
    normalization: (f32, f32),
    center: Vec3,
    one_minus_cosine: f32,
) -> f32 {
    const RADIAL_STEPS: usize = 192;
    const ANGULAR_STEPS: usize = 384;
    let solid_angle = std::f32::consts::TAU * one_minus_cosine;
    let mut total = 0.0;
    for radial in 0..RADIAL_STEPS {
        for angular in 0..ANGULAR_STEPS {
            let sample = [
                (radial as f32 + 0.5) / RADIAL_STEPS as f32,
                (angular as f32 + 0.5) / ANGULAR_STEPS as f32,
            ];
            let incident = sun_disk_direction(center, one_minus_cosine, sample);
            total +=
                gaussian_reflection_density(sigma, normalization, incident) * incident.z.max(0.0);
        }
    }
    total * solid_angle / (RADIAL_STEPS * ANGULAR_STEPS) as f32
}

#[test]
fn sun_disk_samples_integrate_the_reflection_distribution() {
    for sigma in [[0.05, 0.05], [0.1, 0.25], [0.4, 0.3]] {
        let normalization = gaussian_normalization(sigma[0], sigma[1]);
        for alpha in [0.005_f32, 0.05] {
            let one_minus_cosine = (1.0 - f64::from(alpha).cos()) as f32;
            // 盘心分别落在波瓣中心、波瓣边缘与波瓣之外，都按较宽的那一方取值。
            let scale = alpha.max(sigma[0]);
            for offset in [0.0_f32, 0.5, 1.5] {
                let center = Vec3::new((offset * scale).sin(), 0.0, (offset * scale).cos());
                let expected = sun_disk_integral(sigma, normalization, center, alpha);
                let estimated = sun_disk_estimate(sigma, normalization, center, one_minus_cosine);
                assert!(expected > 0.0);
                assert!(
                    (estimated - expected).abs() < 0.02 * expected,
                    "σ {sigma:?}、角半径 {alpha}、偏移 {offset} 的太阳盘积分 \
                         {estimated} 偏离 {expected}"
                );
            }
        }
    }
}
