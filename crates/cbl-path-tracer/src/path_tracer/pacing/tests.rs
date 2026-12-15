use super::*;

use std::time::Duration;

const OVERHEAD_MS: f64 = 0.8;

/// 一个成本随屏幕行变化的假场景：顶部是天空，底部几何更复杂。
fn row_cost_ms(row: u32) -> f64 {
    match row {
        0..200 => 0.02,
        200..500 => 0.12,
        500..800 => 0.22,
        _ => 0.30,
    }
}

fn actual_duration(rows: Range<u32>) -> Duration {
    let work_ms: f64 = rows.map(row_cost_ms).sum();
    Duration::from_secs_f64((OVERHEAD_MS + work_ms) / 1000.0)
}

/// 模拟逐帧提交：返回每帧各块实际耗时。
fn run_frame(
    predictor: &mut ChunkPredictor,
    target: Duration,
    range: Range<u32>,
) -> Vec<(u32, Duration)> {
    let mut chunks = Vec::new();
    let mut cursor = range.start;
    while cursor < range.end {
        let plan = predictor.plan(target, cursor..range.end);
        let rows = plan.rows.max(1);
        let chunk = cursor..(cursor + rows).min(range.end);
        let duration = actual_duration(chunk.clone());
        predictor.observe(ChunkSample {
            rows: chunk.clone(),
            duration,
            predicted: plan.predicted,
        });
        chunks.push((chunk.len() as u32, duration));
        cursor = chunk.end;
    }
    chunks
}

#[test]
fn predictor_learns_a_row_profile_and_fills_the_target() {
    let target = Duration::from_millis(14);
    let mut predictor = ChunkPredictor::new();
    predictor.set_viewport(1000, 800);

    let mut last_frame = Vec::new();
    for _ in 0..20 {
        last_frame = run_frame(&mut predictor, target, 0..800);
    }

    let full_chunks = &last_frame[..last_frame.len().saturating_sub(1)];
    let slowest: Vec<_> = full_chunks
        .iter()
        .filter(|(_, duration)| *duration <= target * 8 / 10 || *duration >= target * 13 / 10)
        .collect();
    assert!(
        slowest.is_empty(),
        "收敛后每块应贴近目标 {target:?}：{last_frame:?}"
    );
    let total: u32 = last_frame.iter().map(|(rows, _)| rows).sum();
    assert_eq!(total, 800, "分块必须覆盖全部剩余行");
    assert!(
        full_chunks
            .iter()
            .all(|(rows, _)| *rows >= predictor.min_rows()),
        "非尾块不应低于占用率下限：{last_frame:?}"
    );
    assert!(
        last_frame.len() <= 12,
        "每块接近目标时整帧只应切成少量分块：{}",
        last_frame.len()
    );
}

#[test]
fn balanced_planning_avoids_a_tiny_final_chunk() {
    let mut predictor = ChunkPredictor::new();
    predictor.set_viewport(1000, 800);
    predictor.observe(ChunkSample {
        rows: 0..800,
        duration: Duration::from_millis(100),
        predicted: Duration::ZERO,
    });

    let target = Duration::from_millis(14);
    let mut cursor = 0;
    let mut sizes = Vec::new();
    while cursor < 800 {
        let plan = predictor.plan(target, cursor..800);
        sizes.push(plan.rows);
        cursor += plan.rows;
    }

    assert_eq!(sizes.len(), 8, "100ms 总耗时按 14ms 目标应均衡切成 8 块");
    assert_eq!(sizes.iter().sum::<u32>(), 800, "分块必须覆盖全部行");
    let smallest = *sizes.iter().min().unwrap();
    assert!(
        smallest >= 80,
        "均衡分块不应留下远小于其它块的尾块：{sizes:?}"
    );
}

#[test]
fn predictor_starts_at_an_occupancy_floor_and_limits_unknown_growth() {
    let target = Duration::from_millis(14);
    let mut predictor = ChunkPredictor::new();
    predictor.set_viewport(1000, 800);
    let min_rows = predictor.min_rows();
    let first = predictor.plan(target, 0..800);
    assert_eq!(
        first.rows, min_rows,
        "没有样本时先提交足够填满 GPU 的探测块"
    );

    let duration = actual_duration(0..first.rows);
    predictor.observe(ChunkSample {
        rows: 0..first.rows,
        duration,
        predicted: first.predicted,
    });
    let second = predictor.plan(target, first.rows..800);
    let cap = (min_rows as f64 * UNKNOWN_GROWTH_LIMIT).round() as u32;
    assert!(
        second.rows <= cap.max(min_rows),
        "未知行区域不能一次放大太多：{} > {cap}",
        second.rows
    );
}

#[test]
fn predictor_never_plans_past_the_remaining_rows() {
    let mut predictor = ChunkPredictor::new();
    predictor.set_viewport(1000, 800);
    predictor.observe(ChunkSample {
        rows: 0..40,
        duration: Duration::from_millis(10),
        predicted: Duration::ZERO,
    });
    let plan = predictor.plan(Duration::from_millis(1000), 10..15);
    assert_eq!(plan.rows, 5);
}

#[test]
fn short_samples_do_not_poison_the_profile() {
    let mut predictor = ChunkPredictor::new();
    predictor.set_viewport(1000, 800);
    predictor.observe(ChunkSample {
        rows: 0..50,
        duration: Duration::from_millis(10),
        predicted: Duration::ZERO,
    });
    let before = predictor.plan(Duration::from_millis(14), 50..800);
    predictor.observe(ChunkSample {
        rows: 50..52,
        duration: Duration::from_millis(9),
        predicted: Duration::ZERO,
    });
    let after = predictor.plan(Duration::from_millis(14), 50..800);
    assert_eq!(before.rows, after.rows, "过小的块不能让后续分块缩水");
    assert!(
        (predictor.seconds_per_row().unwrap() - 10.0 / 50.0 / 1000.0).abs() < 1e-9,
        "过小块的每行耗时不应进入估计"
    );
}

#[test]
fn compute_gpu_uses_a_shorter_occupancy_floor() {
    let mut predictor = ChunkPredictor::new();
    predictor.set_viewport(960, 865);
    let present_min = predictor.min_rows();
    predictor.set_target_workgroups(COMPUTE_TARGET_WORKGROUPS);
    let compute_min = predictor.min_rows();
    assert!(
        (13..=16).contains(&present_min),
        "呈现 GPU 的占用率下限应保持足够 workgroup：{present_min}"
    );
    assert_eq!(
        compute_min, 1,
        "共享合成器的计算 GPU 需要单行 dispatch 才能避免阻塞合成"
    );
}

#[test]
fn tiny_budget_never_drops_below_the_occupancy_floor() {
    let mut predictor = ChunkPredictor::new();
    predictor.set_viewport(1000, 800);
    predictor.observe(ChunkSample {
        rows: 0..40,
        duration: Duration::from_millis(10),
        predicted: Duration::ZERO,
    });
    let plan = predictor.plan(Duration::from_millis(1), 0..800);
    assert_eq!(plan.rows, predictor.min_rows());
}

#[test]
fn switching_width_scales_the_learned_profile() {
    let mut predictor = ChunkPredictor::new();
    predictor.set_viewport(1000, 400);
    predictor.observe(ChunkSample {
        rows: 0..40,
        duration: Duration::from_millis(10),
        predicted: Duration::ZERO,
    });
    let wide_cost = predictor.seconds_per_row().unwrap();
    predictor.set_viewport(2000, 400);
    let scaled_cost = predictor.seconds_per_row().unwrap();
    assert!(
        (scaled_cost / wide_cost - 2.0).abs() < 1e-6,
        "宽度翻倍后每行成本翻倍：{wide_cost} -> {scaled_cost}"
    );
}

#[test]
fn switching_height_clears_the_profile() {
    let mut predictor = ChunkPredictor::new();
    predictor.set_viewport(1000, 400);
    predictor.observe(ChunkSample {
        rows: 0..40,
        duration: Duration::from_millis(10),
        predicted: Duration::ZERO,
    });
    predictor.set_viewport(1000, 800);
    assert_eq!(predictor.seconds_per_row(), None);
    assert_eq!(
        predictor.plan(Duration::from_millis(14), 0..800).rows,
        predictor.min_rows()
    );
}
