//! 分块大小预测：按 GPU 实测块耗时学习逐行成本剖面，把下一块的大小控制在目标时长上。

use std::{ops::Range, time::Duration};

use super::{WORKGROUP_SIZE_X, WORKGROUP_SIZE_Y};
use crate::profile::profile_scope;

/// 每隔多少帧向 Tracy 报告一次当前预测节奏，方便事后核对。
pub(super) const PACING_REPORT_PERIOD: u32 = 8;
/// 未知行的成本按当前平均每行成本的这个倍数估计，避免把还没测量过的高成本屏幕区域
/// 当成廉价区一次切出超长分块。
const UNKNOWN_COST_SAFETY: f64 = 4.0;
/// 遇到未知行时单次预测最多比上一块放大这么多倍，减小首次跨入高成本区域时的超时幅度。
const UNKNOWN_GROWTH_LIMIT: f64 = 1.5;
/// 每行成本上升/下降时的 EMA 增益：上升反应更快，避免下一块超时挤占呈现。
const COST_RISE_GAIN: f64 = 0.5;
const COST_FALL_GAIN: f64 = 0.25;
/// 采样范围内已知行按实测误差修正时的平滑比例。
const PROFILE_SMOOTHING: f64 = 0.6;
/// 呈现 GPU 单个分块至少覆盖多少个 workgroup，避免行数太少时占用率骤降、每行耗时虚高。
pub(super) const PRESENT_TARGET_WORKGROUPS: u32 = 240;
/// 非呈现 GPU 的占用率下限目标。该显卡可能与桌面合成器共享，单次 dispatch 必须足够短，
/// 让合成器在相邻分块之间获得 GPU 时间；64×1 布局下 960 宽时约一行。
pub(super) const COMPUTE_TARGET_WORKGROUPS: u32 = 15;
const MIN_ROW_COST: f64 = 1e-9;
const MAX_ROW_COST: f64 = 1.0;

/// 下一块的分块计划。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ChunkPlan {
    pub(super) rows: u32,
    /// 规划时按当前成本剖面预测的 GPU 耗时。
    pub(super) predicted: Duration,
    /// 当前均分策略给这一块的目标耗时；尾块剩余成本低于它时仍是该值。
    pub(super) budget: Duration,
}

/// 一次已完成分块的实测结果。
#[derive(Clone, Debug)]
pub(super) struct ChunkSample {
    pub(super) rows: Range<u32>,
    pub(super) duration: Duration,
    pub(super) predicted: Duration,
}

/// 一段剩余行的成本剖面统计，供小模型构造输入特征。
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct ProfileStats {
    pub(super) predicted: Duration,
    pub(super) known_fraction: f32,
    pub(super) avg_row_secs: f32,
    pub(super) std_row_secs: f32,
}

/// 单块设备的分块大小预测器：按屏幕行学习每行 GPU 耗时并据此规划下一块。
///
/// 屏幕上不同行的追踪成本可能相差数倍（天空、几何边缘与复杂表面），因此不能只用
/// 一个全局每行均值，否则从廉价区进入昂贵区时会切出超时分块。这里维护逐行成本剖面：
/// 实测块覆盖的行按块平均成本修正原有相对形状，未知行填入实测均值；预测时从当前
/// 剩余行起点累加成本，直到刚好填满目标时长。
pub(super) struct ChunkPredictor {
    /// 全局像素行的每行 GPU 耗时（秒）；0 表示尚无估计。
    profile: Vec<f64>,
    /// 最近实测的平均每行耗时，用于未知行的保守先验。
    fallback: Option<f64>,
    last_rows: Option<u32>,
    width: Option<u32>,
    height: usize,
    target_workgroups: u32,
}

impl ChunkPredictor {
    pub(super) fn new() -> Self {
        Self {
            profile: Vec::new(),
            fallback: None,
            last_rows: None,
            width: None,
            height: 0,
            target_workgroups: PRESENT_TARGET_WORKGROUPS,
        }
    }

    /// 调整单个分块至少需要驻留的 workgroup 数；非呈现 GPU 用较小的下限缩短单次 dispatch。
    pub(super) fn set_target_workgroups(&mut self, target_workgroups: u32) {
        self.target_workgroups = target_workgroups.max(1);
    }

    /// 视口尺寸变化时同步成本剖面：宽度变化按像素数等比缩放，高度变化清空旧剖面。
    pub(super) fn set_viewport(&mut self, width: u32, height: u32) {
        profile_scope!("pacing.predictor.set_viewport");
        if let Some(previous) = self.width
            && previous != 0
            && previous != width
        {
            let scale = f64::from(width) / f64::from(previous);
            for cost in &mut self.profile {
                if *cost > 0.0 {
                    *cost *= scale;
                }
            }
            if let Some(fallback) = self.fallback.as_mut() {
                *fallback *= scale;
            }
            self.last_rows = None;
        }
        let height = height as usize;
        if self.height != height {
            self.profile = vec![0.0; height];
            if self.height != 0 {
                self.fallback = None;
                self.last_rows = None;
            }
            self.height = height;
        } else if self.profile.len() != height {
            self.profile.resize(height, 0.0);
        }
        self.width = Some(width);
    }

    /// 当前平均每行 GPU 耗时的平滑估计，用于诊断消息。
    pub(super) fn seconds_per_row(&self) -> Option<f64> {
        self.fallback
    }

    /// 单次 dispatch 至少覆盖的行数，使 workgroup 数量足以填满 GPU。
    pub(super) fn min_rows(&self) -> u32 {
        let groups_x = self
            .width
            .unwrap_or(WORKGROUP_SIZE_X)
            .div_ceil(WORKGROUP_SIZE_X)
            .max(1);
        self.target_workgroups
            .div_ceil(groups_x)
            .max(1)
            .saturating_mul(WORKGROUP_SIZE_Y)
    }

    fn unknown_cost(&self) -> f64 {
        self.fallback.unwrap_or(0.0) * UNKNOWN_COST_SAFETY
    }

    fn row_cost(&self, row: u32, unknown_cost: f64) -> (f64, bool) {
        let known = self.profile.get(row as usize).copied().unwrap_or(0.0);
        if known > 0.0 {
            (known, false)
        } else {
            (unknown_cost, true)
        }
    }

    fn predicted_cost(&self, range: Range<u32>, unknown_cost: f64) -> f64 {
        range
            .map(|row| self.row_cost(row, unknown_cost).0)
            .sum()
    }

    /// 某段行按当前剖面预计的 GPU 耗时。
    pub(super) fn predicted_duration(&self, range: Range<u32>) -> Duration {
        Duration::from_secs_f64(self.predicted_cost(range, self.unknown_cost()))
    }

    /// 一段剩余行的平均、离散程度与已知比例。
    pub(super) fn stats(&self, range: Range<u32>) -> ProfileStats {
        profile_scope!("pacing.predictor.stats");
        let count = range.len();
        if count == 0 {
            return ProfileStats::default();
        }
        let unknown = self.unknown_cost();
        let mut total = 0.0;
        let mut square = 0.0;
        let mut known = 0_usize;
        for row in range.clone() {
            let (cost, _) = self.row_cost(row, unknown);
            total += cost;
            square += cost * cost;
            if self.profile.get(row as usize).copied().unwrap_or(0.0) > 0.0 {
                known += 1;
            }
        }
        let mean = total / count as f64;
        let variance = (square / count as f64 - mean * mean).max(0.0);
        ProfileStats {
            predicted: Duration::from_secs_f64(total),
            known_fraction: known as f32 / count as f32,
            avg_row_secs: mean as f32,
            std_row_secs: variance.sqrt() as f32,
        }
    }

    /// 按目标时长和剩余行范围给出下一块的行数。
    ///
    /// 先把剩余行的预计总耗时按目标时长分成尽量均匀的若干块，再按这个均分预算选行，
    /// 避免最后留下一块远小于目标时长的尾块。
    pub(super) fn plan(&self, target: Duration, remaining: Range<u32>) -> ChunkPlan {
        profile_scope!("pacing.predictor.plan");
        let total = u32::try_from(remaining.len()).unwrap_or(0);
        if total == 0 {
            return ChunkPlan {
                rows: 0,
                predicted: Duration::ZERO,
                budget: Duration::ZERO,
            };
        }
        let min_rows = self.min_rows();
        if self.fallback.is_none() {
            return ChunkPlan {
                rows: total.min(min_rows),
                predicted: Duration::ZERO,
                budget: target,
            };
        }
        let unknown = self.unknown_cost();
        if target.is_zero() {
            let rows = self.last_rows.unwrap_or(min_rows).min(total).max(1);
            let predicted = self.predicted_cost(
                remaining.start..remaining.start + rows,
                unknown,
            );
            return ChunkPlan {
                rows,
                predicted: Duration::from_secs_f64(predicted),
                budget: Duration::ZERO,
            };
        }
        let target_secs = target.as_secs_f64();
        let remaining_cost = self.predicted_cost(remaining.clone(), unknown);
        let budget_secs = if remaining_cost > target_secs {
            let chunks = (remaining_cost / target_secs).ceil().max(1.0);
            remaining_cost / chunks
        } else {
            target_secs
        };
        let mut acc = 0.0;
        let mut rows = 0_u32;
        let mut saw_unknown = false;
        for row in remaining.clone() {
            let (cost, unknown_row) = self.row_cost(row, unknown);
            if rows > 0 && acc + cost > budget_secs {
                break;
            }
            acc += cost;
            rows += 1;
            saw_unknown |= unknown_row;
            if acc >= budget_secs {
                break;
            }
        }
        let mut rows = rows.max(1);
        if saw_unknown {
            let previous = self.last_rows.unwrap_or(min_rows).max(1) as f64;
            let cap = (previous * UNKNOWN_GROWTH_LIMIT).round().max(1.0) as u32;
            rows = rows.min(cap);
        }
        rows = rows.max(min_rows.min(total)).min(total).max(1);
        let predicted =
            self.predicted_cost(remaining.start..remaining.start + rows, unknown);
        ChunkPlan {
            rows,
            predicted: Duration::from_secs_f64(predicted),
            budget: Duration::from_secs_f64(budget_secs),
        }
    }

    /// 收下一次实测块耗时，更新逐行成本剖面。
    ///
    /// 行数不足以填满 GPU 的块不参与学习：这类块的每行耗时会因占用率不足而虚高。
    pub(super) fn observe(&mut self, sample: ChunkSample) {
        profile_scope!("pacing.predictor.observe");
        let count = u32::try_from(sample.rows.len()).unwrap_or(0);
        if count == 0 || sample.duration.is_zero() || count < self.min_rows() {
            return;
        }
        let observed = sample.duration.as_secs_f64();
        let sample_cost = observed / f64::from(count);
        let start = sample.rows.start as usize;
        let end = start + count as usize;
        if self.profile.len() < end {
            self.profile.resize(end, 0.0);
        }
        let unknown = self.fallback.map_or(sample_cost, |fallback| {
            fallback * UNKNOWN_COST_SAFETY
        });
        let mut known_count = 0_usize;
        for &cost in &self.profile[start..end] {
            if cost > 0.0 {
                known_count += 1;
            }
        }
        let predicted = if sample.predicted.is_zero() {
            self.predicted_cost(sample.rows.clone(), unknown)
        } else {
            sample.predicted.as_secs_f64()
        };
        let ratio = if predicted > MIN_ROW_COST {
            (observed / predicted).clamp(0.25, 4.0)
        } else {
            1.0
        };
        let local_ratio = if known_count > 0 {
            1.0 + (ratio - 1.0) * PROFILE_SMOOTHING
        } else {
            1.0
        };
        for cost in &mut self.profile[start..end] {
            if *cost > 0.0 {
                *cost = (*cost * local_ratio).clamp(MIN_ROW_COST, MAX_ROW_COST);
            } else {
                *cost = sample_cost.clamp(MIN_ROW_COST, MAX_ROW_COST);
            }
        }
        let previous = self.fallback.unwrap_or(sample_cost);
        let gain = if sample_cost > previous {
            COST_RISE_GAIN
        } else {
            COST_FALL_GAIN
        };
        self.fallback = Some(
            (previous + (sample_cost - previous) * gain).clamp(MIN_ROW_COST, MAX_ROW_COST),
        );
        self.last_rows = Some(count);
    }
}

#[cfg(test)]
mod tests;
