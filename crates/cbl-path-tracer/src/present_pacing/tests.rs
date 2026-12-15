use super::*;

use std::time::Duration;

#[test]
fn frame_presented_updates_the_ema_frame_interval() {
    let pacing = PresentPacing::new(Duration::from_millis(16));
    let start = Instant::now();
    pacing.presented_at(start);
    pacing.presented_at(start + Duration::from_millis(20));
    let after_one = pacing.frame_interval();
    let expected = Duration::from_secs_f64(0.016 * 0.8 + 0.020 * 0.2);
    assert!(
        (after_one.as_secs_f64() - expected.as_secs_f64()).abs() < 1e-6,
        "第一次间隔按 EMA 混入：{after_one:?}"
    );

    pacing.presented_at(start + Duration::from_millis(40));
    let after_two = pacing.frame_interval();
    assert!(
        after_two > after_one,
        "连续的 20 ms 帧间隔应继续推高 EMA：{after_one:?} -> {after_two:?}"
    );
}

#[test]
fn abnormal_present_intervals_do_not_enter_the_ema() {
    let pacing = PresentPacing::new(Duration::from_millis(16));
    let start = Instant::now();
    pacing.presented_at(start);
    pacing.presented_at(start + Duration::from_secs(2));
    assert_eq!(
        pacing.frame_interval(),
        Duration::from_millis(16),
        "长时间隐藏后的首个间隔不该污染 EMA"
    );
    pacing.presented_at(start + Duration::from_secs(2) + Duration::from_millis(17));
    assert!(
        pacing.frame_interval() > Duration::from_millis(16),
        "恢复后的正常间隔应继续参与 EMA"
    );
}

#[test]
fn missed_vsync_intervals_do_not_raise_the_chunk_budget() {
    let pacing = PresentPacing::new(Duration::from_millis(16));
    let start = Instant::now();
    pacing.presented_at(start);
    pacing.presented_at(start + Duration::from_millis(33));
    assert_eq!(
        pacing.frame_interval(),
        Duration::from_millis(16),
        "掉到下一个垂直同步的长间隔不能推高 EMA 目标"
    );
    let target = pacing.chunk_target(true);
    assert!(
        target < Duration::from_millis(16),
        "一次掉帧后目标块时长仍应在单帧预算内：{target:?}"
    );
}

#[tokio::test]
async fn each_present_releases_one_chunk_permit() {
    let pacing = PresentPacing::new(Duration::from_millis(16));
    pacing.frame_presented();
    tokio::time::timeout(Duration::from_millis(100), pacing.wait_for_frame())
        .await
        .expect("呈现后应当能立刻取得许可");

    let pending = tokio::time::timeout(Duration::from_millis(20), pacing.wait_for_frame()).await;
    assert!(pending.is_err(), "没有新的呈现时不应有第二个许可");
}

#[test]
fn chunk_target_reserves_time_for_present_work() {
    let pacing = PresentPacing::new(Duration::from_millis(16));
    let without_present = pacing.chunk_target(true);
    let compute_target = pacing.chunk_target(false);
    assert!(
        compute_target < Duration::from_millis(16),
        "非呈现 GPU 的分块要短于帧间隔，给共享合成器留下执行时间"
    );
    assert!(
        compute_target >= Duration::from_millis(4),
        "短分块也不能退化到只覆盖极小工作量：{compute_target:?}"
    );
    assert!(
        compute_target <= Duration::from_millis(10),
        "共享 GPU 的单次 dispatch 必须留出足够合成时间：{compute_target:?}"
    );

    pacing.record_present_gpu_time(Duration::from_millis(4));
    let target = pacing.chunk_target(true);
    assert!(target < without_present, "呈现 GPU 工作要占用块预算");
    assert!(
        target >= Duration::from_millis(1),
        "预算不能小到无法提交有效分块：{target:?}"
    );
    assert_eq!(
        pacing.chunk_target(false),
        compute_target,
        "非呈现设备不受呈现 GPU 工作影响"
    );
}

#[test]
fn present_gpu_time_is_smoothed_and_capped_in_the_budget() {
    let pacing = PresentPacing::new(Duration::from_millis(16));
    pacing.record_present_gpu_time(Duration::from_millis(4));
    assert!(
        pacing.present_gpu_time() < Duration::from_millis(4),
        "首次样本从 0 向 EMA 目标推进，而非直接跳到样本值"
    );
    for _ in 0..100 {
        pacing.record_present_gpu_time(Duration::from_secs(10));
    }
    assert!(
        pacing.chunk_target(true) >= MIN_CHUNK_TARGET,
        "异常巨大的呈现耗时也不能把块预算压到下限以下"
    );
}
