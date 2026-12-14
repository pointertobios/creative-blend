//! 多卡行分工：按各卡实测的帧内耗时在运行中持续调整行份额。
//!
//! 一帧要等所有设备都完成，所以帧时间由最慢的那块决定。不同画面下各块设备的耗时不同，
//! 同一块设备对不同屏幕行的开销也不均匀，固定配比很快就不协调。这里按帧收集每块设备实际
//! 负责的行数与 GPU 耗时，用"行数 ÷ 耗时"估计吞吐，把份额向吞吐占比推进一步。每次调整
//! 只挪动有限的一小部分行，并且只在各设备耗时差得足够多时才动手，因此份额平滑地追踪画面
//! 变化，均衡后也不会来回抖动。
//!
//! 调整份额会让跨帧历史累积失效，所以均衡后份额保持不动，静止画面的累积可以持续收敛。
//! 上次运行记住的权重作为本次起点。

use std::{ops::Range, time::Duration};

/// 启动后先跳过多少帧：管线编译、缓冲创建与缓存预热都在这段时间里发生。
const WARMUP_FRAMES: u32 = 12;
/// 改过份额后先跳过多少帧：重新累积与队列换手后的头几帧不代表新分工的稳态。
const SETTLE_FRAMES: u32 = 4;
/// 每个采样窗口至少收集多少帧。
const SAMPLE_FRAMES: u32 = 8;
/// 单个采样窗口最多累计多少 GPU 耗时：慢帧不会让窗口拖上好几秒。
const MAX_WINDOW_TIME: Duration = Duration::from_millis(600);
/// 每次调整向目标份额靠近的比例。
const GAIN: f32 = 0.5;
/// 单次调整最多重新分配的行份额总量。
const MAX_TRANSFER: f32 = 0.04;
/// 单次调整不到这个量就保持不动，避免为微小差别重置历史累积。
const MIN_CHANGE: f32 = 0.01;
/// 各设备耗时相差不超过最慢者的这个比例时视为已经均衡。
const TIME_TOLERANCE: f32 = 0.05;
/// 任何一台设备至少保留的行份额。
const MIN_SHARE: f32 = 0.05;

/// 一帧里一块设备实际承担的行数与 GPU 耗时。
#[derive(Clone, Copy, Debug)]
pub(crate) struct DeviceLoad {
    pub(crate) rows: u32,
    pub(crate) elapsed: Duration,
}

/// 行分工的平衡器：每帧收下各设备的实测负荷，平滑调整份额。
pub(crate) struct Balancer {
    /// 当前生效的份额，总和为 1。
    weights: Vec<f32>,
    warmup: u32,
    settle: u32,
    window: Window,
}

/// 当前份额下收集的帧样本。
#[derive(Default)]
struct Window {
    rows: Vec<u32>,
    durations: Vec<Vec<Duration>>,
    elapsed: Duration,
}

impl Window {
    fn reset(&mut self, rows: &[u32]) {
        self.rows = rows.to_vec();
        self.durations = vec![Vec::new(); rows.len()];
        self.elapsed = Duration::ZERO;
    }

    fn clear(&mut self) {
        self.rows.clear();
        self.durations.clear();
        self.elapsed = Duration::ZERO;
    }

    fn frames(&self) -> usize {
        self.durations.first().map_or(0, Vec::len)
    }
}

impl Balancer {
    /// 以均分或记住的权重起步；记住的权重长度不对或含非法值时退回均分。
    pub(crate) fn new(devices: usize, remembered: Option<&[f32]>) -> Self {
        let weights = remembered
            .filter(|weights| weights.len() == devices)
            .map(normalize_weights)
            .unwrap_or_else(|| even_weights(devices));
        Self {
            weights,
            warmup: WARMUP_FRAMES,
            settle: 0,
            window: Window::default(),
        }
    }

    /// 当前生效的各设备行份额。
    pub(crate) fn weights(&self) -> &[f32] {
        &self.weights
    }

    /// 收下一帧各设备的实测负荷；产生调整时更新内部份额并返回新的完整份额。
    ///
    /// `loads` 与设备一一对应，不参与本帧的设备传 `None`。样本不完整或行数为 0 时跳过该帧；
    /// 采集满一个窗口后按吞吐计算目标份额，向它推进有限的一步。
    pub(crate) fn observe(&mut self, loads: &[Option<DeviceLoad>]) -> Option<Vec<f32>> {
        if self.weights.len() <= 1 {
            return None;
        }
        if self.warmup > 0 {
            self.warmup -= 1;
            return None;
        }
        if self.settle > 0 {
            self.settle -= 1;
            return None;
        }
        if loads.len() != self.weights.len() {
            self.window.clear();
            return None;
        }
        let mut rows = Vec::with_capacity(loads.len());
        let mut durations = Vec::with_capacity(loads.len());
        for load in loads {
            let Some(load) = load else {
                self.window.clear();
                return None;
            };
            if load.rows == 0 || load.elapsed.is_zero() {
                self.window.clear();
                return None;
            }
            rows.push(load.rows);
            durations.push(load.elapsed);
        }
        if self.window.rows != rows {
            self.window.reset(&rows);
        }
        if let Some(max) = durations.iter().max() {
            self.window.elapsed += *max;
        }
        for (index, duration) in durations.into_iter().enumerate() {
            self.window.durations[index].push(duration);
        }
        if self.window.frames() < SAMPLE_FRAMES as usize && self.window.elapsed < MAX_WINDOW_TIME {
            return None;
        }
        if self.window.frames() < 2 {
            return None;
        }
        let medians: Vec<Duration> = self
            .window
            .durations
            .iter()
            .map(|window| median(window))
            .collect();
        let rows = self.window.rows.clone();
        self.window.clear();
        let updated = self.next_weights(&rows, &medians)?;
        self.weights = updated.clone();
        self.settle = SETTLE_FRAMES;
        Some(updated)
    }

    fn next_weights(&self, rows: &[u32], durations: &[Duration]) -> Option<Vec<f32>> {
        let slowest = durations.iter().max()?;
        let fastest = durations.iter().min()?;
        let slowest_seconds = slowest.as_secs_f64();
        if slowest_seconds <= 0.0 {
            return None;
        }
        let spread = (slowest_seconds - fastest.as_secs_f64()) / slowest_seconds;
        if spread <= f64::from(TIME_TOLERANCE) {
            return None;
        }
        let throughputs: Vec<f64> = rows
            .iter()
            .zip(durations)
            .map(|(&rows, &elapsed)| f64::from(rows) / elapsed.as_secs_f64())
            .collect();
        let total: f64 = throughputs.iter().sum();
        if total <= 0.0 {
            return None;
        }
        let target: Vec<f32> = throughputs
            .iter()
            .map(|throughput| (throughput / total) as f32)
            .collect();
        let target = normalize_weights(&target);
        let deltas: Vec<f32> = target
            .iter()
            .zip(&self.weights)
            .map(|(target, current)| target - current)
            .collect();
        let transfer: f32 = deltas.iter().filter(|delta| **delta > 0.0).sum();
        if transfer <= 0.0 {
            return None;
        }
        let scale = GAIN.min(MAX_TRANSFER / transfer);
        if transfer * scale < MIN_CHANGE {
            return None;
        }
        let candidate: Vec<f32> = self
            .weights
            .iter()
            .zip(&deltas)
            .map(|(current, delta)| current + delta * scale)
            .collect();
        Some(normalize_weights(&candidate))
    }
}

/// 均分份额。
pub(crate) fn even_weights(count: usize) -> Vec<f32> {
    vec![1.0 / count.max(1) as f32; count]
}

/// 归一化份额：总和为 1，每台设备至少得到下限。
pub(crate) fn normalize_weights(weights: &[f32]) -> Vec<f32> {
    let count = weights.len();
    if count == 0 {
        return Vec::new();
    }
    let floor = MIN_SHARE.min(1.0 / count as f32);
    let cleaned: Vec<f32> = weights
        .iter()
        .map(|&weight| {
            if weight.is_finite() {
                weight.max(0.0)
            } else {
                0.0
            }
        })
        .collect();
    let free_total: f32 = cleaned
        .iter()
        .map(|&weight| (weight - floor).max(0.0))
        .sum();
    if free_total <= 0.0 {
        let share = 1.0 / count as f32;
        return vec![share; count];
    }
    let free_budget = 1.0 - floor * count as f32;
    cleaned
        .iter()
        .map(|&weight| floor + free_budget * (weight - floor).max(0.0) / free_total)
        .collect()
}

/// 把像素行按份额切成连续的区间，返回与 `weights` 等长的列表。
///
/// 份额为正的设备按占比先向下取整分行，余下的行再按小数部分从大到小逐行补齐，因此区间依次
/// 覆盖 `0..height` 且互不重叠；份额为 0 的设备分到空区间，行数少于设备数时靠后的设备也可能
/// 分到空区间（此时它不参与该帧）。
pub(crate) fn row_ranges(weights: &[f32], height: u32) -> Vec<Range<u32>> {
    let active: Vec<usize> = (0..weights.len())
        .filter(|&index| weights[index] > 0.0)
        .collect();
    let mut ranges = vec![0..0; weights.len()];
    if active.is_empty() || height == 0 {
        return ranges;
    }
    let total: f32 = active.iter().map(|&index| weights[index]).sum();
    let mut counts: Vec<u32> = active
        .iter()
        .map(|&index| (weights[index] / total * height as f32).floor().max(0.0) as u32)
        .collect();
    let assigned: u32 = counts.iter().sum();
    let mut order: Vec<usize> = (0..active.len()).collect();
    order.sort_by(|&a, &b| {
        let fa = weights[active[a]] / total * height as f32 - counts[a] as f32;
        let fb = weights[active[b]] / total * height as f32 - counts[b] as f32;
        fb.partial_cmp(&fa).unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut remainder = height.saturating_sub(assigned);
    let mut cursor = 0;
    while remainder > 0 {
        counts[order[cursor % order.len()]] += 1;
        remainder -= 1;
        cursor += 1;
    }
    let mut start = 0;
    for (slot, &index) in active.iter().enumerate() {
        let end = start + counts[slot];
        ranges[index] = start..end;
        start = end;
    }
    ranges
}

/// 采样窗口的中位数。
fn median(window: &[Duration]) -> Duration {
    let mut sorted = window.to_vec();
    sorted.sort_unstable();
    sorted[sorted.len() / 2]
}

#[cfg(test)]
mod tests;
