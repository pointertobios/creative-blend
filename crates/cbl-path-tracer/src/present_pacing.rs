//! 呈现帧节奏：桌面端每呈现一帧更新 EMA 帧间隔并释放一个分块许可，路径追踪器按许可
//! 提交与预期帧间隔等长的分块。

use std::{
    sync::{
        Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

use tokio::sync::Semaphore;

use crate::profile::profile_scope;

/// 帧间隔 EMA 的平滑系数：对单帧抖动不敏感，又能跟上合成器实际节奏的变化。
const FRAME_INTERVAL_EMA_GAIN: f64 = 0.2;
/// 呈现 GPU 自身工作耗时的 EMA 平滑系数。
const PRESENT_GPU_EMA_GAIN: f64 = 0.2;
/// 参与 EMA 的帧间隔下限：太短多半是同帧重复呈现。
const MIN_FRAME_INTERVAL: Duration = Duration::from_millis(1);
/// 超过显示器标称刷新周期这个倍数的呈现间隔视为停顿或掉帧，不进入 EMA，
/// 避免单次卡顿推高目标块时长后反过来继续阻塞呈现。
const MAX_FRAME_INTERVAL_SCALE: f32 = 1.25;
/// 呈现 GPU 最多把帧间隔的这几成用于桌面呈现，剩余预算才交给路径追踪。
const MAX_PRESENT_GPU_SHARE: f32 = 0.75;
/// 目标块时长占可用时间（帧间隔扣除呈现 GPU 工作）的比例。
const TARGET_FILL_SHARE: f32 = 0.995;
/// 非呈现 GPU 的单块时长占帧间隔的比例。该设备可能与桌面合成器共享：块必须明显短于
/// 一个帧间隔，合成器才能在 dispatch 之间及时获得 GPU；块太短则由更多提交覆盖整帧。
const COMPUTE_CHUNK_INTERVAL_MULTIPLE: f32 = 0.5;
/// 目标块时长的下限，避免极端输入让分块退化成零行。
const MIN_CHUNK_TARGET: Duration = Duration::from_millis(1);

/// 路径追踪器与呈现层共享的呈现节奏。
///
/// 桌面端在每次 `present` 之后调用 [`Self::frame_presented`]：用相邻两次呈现的时间更新
/// EMA 帧间隔，并向信号量释放一个许可。路径追踪器每取得一个许可就提交一个分块；分块大小
/// 由当前 EMA 帧间隔决定，使它在呈现 GPU 上刚好填满一个呈现帧间隔内的可用 GPU 时间。
pub struct PresentPacing {
    permits: Semaphore,
    frame_interval_ns: AtomicU64,
    nominal_interval_ns: AtomicU64,
    present_gpu_ns: AtomicU64,
    last_present: Mutex<Option<Instant>>,
}

impl PresentPacing {
    /// 创建节奏状态；`initial_interval` 是第一次呈现前使用的帧间隔估计（通常取显示器刷新率）。
    pub fn new(initial_interval: Duration) -> Self {
        let nanos = duration_nanos(initial_interval);
        Self {
            permits: Semaphore::new(0),
            frame_interval_ns: AtomicU64::new(nanos),
            nominal_interval_ns: AtomicU64::new(nanos),
            present_gpu_ns: AtomicU64::new(0),
            last_present: Mutex::new(None),
        }
    }

    /// 在第一次呈现之前更新初始帧间隔估计。
    pub fn set_initial_interval(&self, interval: Duration) {
        profile_scope!("pacing.set_initial_interval");
        let nanos = duration_nanos(interval);
        self.frame_interval_ns.store(nanos, Ordering::Relaxed);
        self.nominal_interval_ns.store(nanos, Ordering::Relaxed);
    }

    /// 桌面端每完成一次呈现后调用：更新 EMA 帧间隔并释放一个分块许可。
    pub fn frame_presented(&self) {
        self.presented_at(Instant::now());
    }

    fn presented_at(&self, now: Instant) {
        profile_scope!("pacing.presented");
        {
            let mut last = self.last_present.lock().unwrap();
            if let Some(previous) = *last {
                let interval = now.saturating_duration_since(previous);
                let nominal = Duration::from_nanos(
                    self.nominal_interval_ns.load(Ordering::Relaxed),
                );
                let max_interval = nominal.mul_f32(MAX_FRAME_INTERVAL_SCALE);
                if interval >= MIN_FRAME_INTERVAL && interval <= max_interval {
                    let current = self.frame_interval();
                    let smoothed = if current.is_zero() {
                        interval
                    } else {
                        let seconds = current.as_secs_f64()
                            * (1.0 - FRAME_INTERVAL_EMA_GAIN)
                            + interval.as_secs_f64() * FRAME_INTERVAL_EMA_GAIN;
                        Duration::from_secs_f64(seconds)
                    };
                    self.frame_interval_ns
                        .store(duration_nanos(smoothed), Ordering::Relaxed);
                }
            }
            *last = Some(now);
        }
        self.permits.add_permits(1);
    }

    /// 记录呈现 GPU 上一帧桌面呈现工作的 GPU 耗时，用于从块预算中扣除它占用的时间。
    pub fn record_present_gpu_time(&self, elapsed: Duration) {
        profile_scope!("pacing.record_present_gpu_time");
        let elapsed = elapsed.as_nanos().min(u64::MAX as u128) as f64;
        let current = self.present_gpu_ns.load(Ordering::Relaxed) as f64;
        let updated =
            current * (1.0 - PRESENT_GPU_EMA_GAIN) + elapsed * PRESENT_GPU_EMA_GAIN;
        self.present_gpu_ns
            .store(updated.max(0.0) as u64, Ordering::Relaxed);
    }

    /// 当前 EMA 呈现帧间隔。
    pub fn frame_interval(&self) -> Duration {
        Duration::from_nanos(self.frame_interval_ns.load(Ordering::Relaxed))
    }

    /// 当前 EMA 呈现 GPU 工作耗时。
    pub fn present_gpu_time(&self) -> Duration {
        Duration::from_nanos(self.present_gpu_ns.load(Ordering::Relaxed))
    }

    /// 下一块在 `presenting` 设备上的目标 GPU 耗时。
    ///
    /// 呈现设备要先执行桌面自己的渲染 pass，因此先从帧间隔里扣掉它，再把剩余可用时间的
    /// `TARGET_FILL_SHARE` 交给路径追踪；其余设备按帧间隔的
    /// [`COMPUTE_CHUNK_INTERVAL_MULTIPLE`] 计算短分块，避免长 dispatch 阻塞共享 GPU 的
    /// 桌面合成。
    pub fn chunk_target(&self, presenting: bool) -> Duration {
        profile_scope!("pacing.chunk_target");
        let interval = self.frame_interval();
        let budget = if presenting {
            let present = self
                .present_gpu_time()
                .min(interval.mul_f32(MAX_PRESENT_GPU_SHARE));
            interval.saturating_sub(present).mul_f32(TARGET_FILL_SHARE)
        } else {
            interval.mul_f32(COMPUTE_CHUNK_INTERVAL_MULTIPLE)
        };
        budget.max(MIN_CHUNK_TARGET)
    }

    /// 等待下一个呈现帧许可。
    pub async fn wait_for_frame(&self) {
        let permit = self
            .permits
            .acquire()
            .await
            .expect("呈现节奏信号量不会关闭");
        permit.forget();
    }

    /// 丢掉尚未消费的呈现帧许可；窗口还没有视口时调用，避免恢复后一次性补交多块。
    pub fn discard_pending_frames(&self) {
        profile_scope!("pacing.discard_pending_frames");
        while let Ok(permit) = self.permits.try_acquire() {
            permit.forget();
        }
    }
}

fn duration_nanos(duration: Duration) -> u64 {
    duration.as_nanos().min(u64::MAX as u128) as u64
}

#[cfg(test)]
mod tests;
