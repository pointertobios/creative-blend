//! 提交节奏：分块数、块内行范围与每块设备的在飞额度。

use std::{ops::Range, time::Duration};

/// 单帧最多分块数，避免极慢的帧产生过多提交。
pub(super) const MAX_CHUNKS: u32 = 64;
/// 目标块时长按排队上限的几分之一取：排队里要能放下这么多个块。
///
/// 实测（同一静止视角、同一窗口）每块都带约 1.5 ms 与像素数无关的 GPU 开销：同一画面切成
/// 4 块要 41 ms，切成 60 块要 122 ms。所以块数越少越好，目标块时长直接取整个排队上限——
/// 排队时间仍等于"块数 × 单块耗时"，切得少不代表界面等得更久。
const CHUNKS_PER_HORIZON: u32 = 1;
/// 目标块时长的允许范围：太小的块提交开销占比高，太大的块让排队粒度变粗。
const MIN_CHUNK: Duration = Duration::from_millis(2);
const MAX_CHUNK: Duration = Duration::from_millis(16);
/// 排队上限占显示刷新周期的比例：其余时间留给界面自己的一次渲染与提交。
const QUEUE_HORIZON_SHARE: f32 = 0.8;
/// 排队上限的下限：排队太浅喂不饱 GPU，提交完成只能在 tick 边界观察到。
pub(super) const MIN_QUEUE_HORIZON: Duration = Duration::from_millis(8);
/// 排队上限的上限：极慢的显示器也不能让界面排在路径追踪后面太久。
pub(super) const MAX_QUEUE_HORIZON: Duration = Duration::from_millis(20);
/// 每块设备同时在飞的块数上下限；下限要够盖住一次提交观察延迟。
const MIN_CHUNKS_IN_FLIGHT: usize = 2;
const MAX_CHUNKS_IN_FLIGHT: usize = 8;
/// 每隔多少帧把当前提交节奏重报一次，方便事后在 Tracy 里核对。
pub(super) const PACING_REPORT_PERIOD: u32 = 64;
/// 单块耗时估计保留多少帧的样本：取其中最小值，样本太多会让估计对场景变化反应迟钝。
pub(super) const FRAME_TIME_SAMPLES: usize = 8;

/// 由显示刷新周期推出的提交节奏。
pub(super) struct Pacing {
    /// 界面自己的渲染 pass 最多排在这么多路径追踪工作之后。
    pub(super) horizon: Duration,
    /// 单块的目标 GPU 耗时。
    pub(super) chunk: Duration,
}

impl Pacing {
    pub(super) fn for_present_interval(present_interval: Duration) -> Self {
        let horizon = present_interval
            .mul_f32(QUEUE_HORIZON_SHARE)
            .clamp(MIN_QUEUE_HORIZON, MAX_QUEUE_HORIZON);
        Self {
            horizon,
            chunk: (horizon / CHUNKS_PER_HORIZON).clamp(MIN_CHUNK, MAX_CHUNK),
        }
    }

    /// 同时在飞的块数。
    ///
    /// 排队按 GPU 时间而不是块数衡量：块很短时多排几块才不会让 GPU 空转，块很长时少排几块
    /// 才不会把界面挡在整块之后。四舍五入而不是向上取整，避免排队时间明显超出上限。
    pub(super) fn depth(&self, per_chunk: Duration) -> usize {
        let per_chunk = per_chunk.as_secs_f64().max(0.000_1);
        let depth = (self.horizon.as_secs_f64() / per_chunk).round() as usize;
        depth.clamp(MIN_CHUNKS_IN_FLIGHT, MAX_CHUNKS_IN_FLIGHT)
    }
}

/// 一帧要切成的块数：让单块耗时落在目标上。
///
/// 上一帧的"块数 × 单块耗时"就是这一帧的总开销估计（单块耗时里已经含了每块的固定开销），
/// 除以目标即得块数。单块耗时是上界估计，因此偏保守（块偏少、偏长），不会越切越碎。
///
/// 每帧最多把块数改变一倍：一次异常样本（场景换了一下、窗口改大小）不该让节奏来回摆。
/// 还没有样本时沿用上一帧的块数；连块数都没有（首帧）时整帧提交一遍，下一帧再按实测值细分。
pub(super) fn chunks_for(
    previous: Option<u32>,
    per_chunk: Option<Duration>,
    target: Duration,
) -> u32 {
    let Some(chunks) = previous else {
        return 1;
    };
    let chunks = chunks.max(1);
    let Some(per_chunk) = per_chunk else {
        return chunks;
    };
    if target.is_zero() {
        return chunks;
    }
    let scaled = f64::from(chunks) * per_chunk.as_secs_f64() / target.as_secs_f64();
    let limit = f64::from(chunks);
    (scaled.clamp(limit / 2.0, limit * 2.0).round() as u32).clamp(1, MAX_CHUNKS)
}

/// 把 `rows` 切成 `chunks` 段连续行；空范围只产生一段空范围。
pub(super) fn split_rows(rows: &Range<u32>, chunks: u32) -> Vec<Range<u32>> {
    let count = u64::from(rows.len() as u32);
    let chunks = u64::from(chunks.max(1).min(rows.len() as u32).max(1));
    (0..chunks)
        .map(|index| {
            let start = u64::from(rows.start) + count * index / chunks;
            let end = u64::from(rows.start) + count * (index + 1) / chunks;
            start as u32..end as u32
        })
        .collect()
}
