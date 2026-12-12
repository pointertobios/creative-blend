//! 多卡行分工：按整帧时间自动标定各块设备承担的行份额。
//!
//! 一帧要等所有设备都完成，所以帧时间由最慢的那块决定。单卡的"耗时"没法直接测：跨卡回传、
//! 提交与完成回调都有几毫秒到十几毫秒的流水线延迟，混进去会把快卡误判成慢卡（实测把 6ms
//! 的工作记成了 27ms）。这里改成只看结果：把份额当控制量、整帧时间当中位数采样，先试三个
//! 档位找到大致方向，再向"更快的邻点"二分；落定后隔一段时间在用户实际视角下再复核一次。
//!
//! 帧时间关于份额是单峰的（两支分别随各自承担的行数线性增长，取最大值），所以二分能收敛。
//! 每次换份额都会让历史累积失效，因此试探都集中在启动阶段与一次复核里，之后固定不动。
//!
//! 标定得出的份额会被记住，下次启动直接沿着它做小范围试探。两块设备的算力比例很少在两次
//! 启动之间大变，全范围从头扫一遍不但要换好几次分工，极差的试探点还会把帧时间拉到原来的
//! 好几倍，连带拖慢整个系统；记忆值缺失或设备组合变化时才退回全范围试探。
//!
//! 只有两块计算设备时才有这一个自由度；更多设备目前按均分处理。

use std::{ops::Range, time::Duration};

/// 没有记忆值时起手试探的份额（第一台设备的占比），与启动时的均分一致。
///
/// 起手点不取 0.3/0.7 这类极端值：两块设备差距大时，极差点会把帧时间拉到原来的十几倍，
/// 白白卡住好几秒。真正的极值靠二分时的外推在有必要时才去探。
const PROBES: [f32; 3] = [0.5, 0.35, 0.65];
/// 有记忆值时在它两侧试探的偏移量。
const SEEDED_OFFSET: f32 = 0.1;
/// 没有记忆值时，起手试探之后还能二分几次。
const REFINEMENTS: u32 = 3;
/// 有记忆值时试探范围已经很小，只需一次细分。
const SEEDED_REFINEMENTS: u32 = 1;
/// 新的试探点离已测点这么近时收手：再细分也分辨不出差别。
const TOLERANCE: f32 = 0.03;
/// 启动后先跑多少帧再开始采样：时钟爬升、缓冲创建与缓存预热都在这段时间里发生。
const WARMUP_FRAMES: u32 = 12;
/// 落定后隔多少帧做复核：启动时的视角未必是用户实际在看的那个。
const VERIFY_DELAY: u32 = 200;
/// 没有记忆值时，复核在当前最优点两侧试探的偏移量。
const VERIFY_OFFSET: f32 = 0.15;
/// 有记忆值时，复核偏移量与启动试探的局部步长一致。
const SEEDED_VERIFY_OFFSET: f32 = 0.05;
/// 改过份额后先丢掉多少帧：历史累积重置后的头几帧不代表新分工的稳态。
const SETTLE_FRAMES: u32 = 4;
/// 每个试探点采样多少帧的帧间隔。
const SAMPLE_FRAMES: u32 = 8;
/// 单个试探窗口最多占用多少墙钟时间：试探点可能极慢，不能让一次采样卡住好几秒。
const MAX_WINDOW_TIME: Duration = Duration::from_millis(600);
/// 同一个试探点因画面变化而作废后最多重测几次。
const RETRY_LIMIT: u32 = 3;
/// 任何一台设备至少保留的行份额。
const MIN_SHARE: f32 = 0.05;

/// 标定过程中的一步。
#[derive(Debug, PartialEq)]
pub(crate) enum Step {
    /// 继续观察，不改分工。
    Observe,
    /// 改用这个份额（第一台设备的占比），其余设备按当前比例缩放。
    Probe(f32),
    /// 当前最好份额是这个值。
    Done(f32),
}

/// 一个试探点及其整帧时间中位数。
#[derive(Clone, Copy, Debug)]
struct Sample {
    share: f32,
    period: Duration,
}

/// 标定所处的阶段。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stage {
    /// 起手试探与二分。
    Ladder,
    /// 落定后等一段时间再复核。
    Waiting(u32),
    /// 复核中。
    Verifying,
    /// 已经定下来，不再变化。
    Done,
}

/// 行分工标定的状态机：喂入每帧的间隔与"相机是否移动"，输出下一步动作。
pub(crate) struct Calibration {
    /// 参与标定的计算设备数量。
    devices: usize,
    /// 当前生效的份额。
    share: f32,
    /// 启动阶段的试探点，按顺序试。
    probes: [f32; 3],
    /// 起手试探之后允许的二分次数。
    refinement_limit: u32,
    /// 复核时在当前最优点两侧试探的偏移量。
    verify_offset: f32,
    stage: Stage,
    warmup: u32,
    /// 当前试探点已经观察过的帧数。
    frames: u32,
    /// 当前试探点收集到的帧间隔。
    window: Vec<Duration>,
    /// 当前窗口里画面是否变过（视角或视口尺寸）。
    changed: bool,
    /// 当前窗口已采样的墙钟总时长。
    elapsed: Duration,
    /// 当前试探点被作废的次数。
    retries: u32,
    /// 已经用掉的二分层数。
    refinements: u32,
    /// 复核阶段待试的份额。
    pending: Vec<f32>,
    /// 当前阶段用于决策的样本；进入复核时会清空，改由复核重新测。
    samples: Vec<Sample>,
    /// 起手标定定下的份额，复核测不出结果时用它兜底。
    fallback: Option<f32>,
    /// 所有测过的点（含被复核取代的），用于事后核对。
    history: Vec<Sample>,
}

impl Calibration {
    /// 只有两块计算设备才需要标定；其余情况直接给出均分。
    ///
    /// `devices` 为计算设备数量，份额只描述"第一台设备占多少行"。`remembered` 是上次标定
    /// 得到的份额；给出时直接沿用它，并只在它两侧的小范围里试探。其它设备数量下该值被忽略。
    pub(crate) fn new(devices: usize, remembered: Option<f32>) -> Self {
        let seed = remembered
            .filter(|_| devices == 2)
            .map(|share| share.clamp(MIN_SHARE, 1.0 - MIN_SHARE));
        let seeded = seed.is_some();
        Self {
            devices,
            share: seed.unwrap_or(0.5),
            probes: match seed {
                Some(seed) => [seed, seed - SEEDED_OFFSET, seed + SEEDED_OFFSET],
                None => PROBES,
            },
            refinement_limit: if seeded {
                SEEDED_REFINEMENTS
            } else {
                REFINEMENTS
            },
            verify_offset: if seeded {
                SEEDED_VERIFY_OFFSET
            } else {
                VERIFY_OFFSET
            },
            stage: if devices == 2 {
                Stage::Ladder
            } else {
                Stage::Done
            },
            warmup: 0,
            frames: 0,
            window: Vec::new(),
            changed: false,
            elapsed: Duration::ZERO,
            retries: 0,
            refinements: 0,
            pending: Vec::new(),
            samples: Vec::new(),
            fallback: None,
            history: Vec::new(),
        }
    }

    /// 当前可用的最好份额；复核进行中不给出中间值。
    ///
    /// 起手试探一结束就有第一个可用结果，复核完成后换成复核的结果。其他设备数量没有需要
    /// 记住的分工。
    pub(crate) fn settled_share(&self) -> Option<f32> {
        if self.devices != 2 {
            return None;
        }
        match self.stage {
            Stage::Waiting(_) => self.fallback,
            Stage::Done => Some(self.final_share()),
            Stage::Ladder | Stage::Verifying => None,
        }
    }

    /// 标定是否已经彻底结束。
    pub(crate) fn finished(&self) -> bool {
        self.stage == Stage::Done
    }

    /// 所有试探点的实测帧时间，用于事后核对标定结果。
    pub(crate) fn report(&self) -> String {
        let mut parts: Vec<String> = self
            .history
            .iter()
            .map(|sample| {
                format!(
                    "{:.2}={:.1}ms",
                    sample.share,
                    sample.period.as_secs_f64() * 1000.0
                )
            })
            .collect();
        parts.sort();
        parts.join(" ")
    }

    /// 每发布一帧喂一次。
    ///
    /// `interval` 是距上一帧发布的时间，缺少上一帧时传 `None`；`scene_changed` 表示这一帧的
    /// 视角或视口尺寸与上一帧发布时不同。画面在变的窗口里开销也在变，帧时间不可比，整窗作废
    /// 重测。每个窗口还受 [`MAX_WINDOW_TIME`] 限制，试探点极慢时不会卡住好几秒。
    pub(crate) fn observe(&mut self, interval: Option<Duration>, scene_changed: bool) -> Step {
        if self.stage == Stage::Done {
            return Step::Observe;
        }
        if self.warmup < WARMUP_FRAMES {
            self.warmup += 1;
            return Step::Observe;
        }
        if let Stage::Waiting(frames) = self.stage {
            if frames > 0 {
                self.stage = Stage::Waiting(frames - 1);
                return Step::Observe;
            }
            self.stage = Stage::Verifying;
            // 复核重新测一遍当前最优点与两侧：起手那些样本是在启动视角下测的，不能直接拿来比。
            self.samples.clear();
            self.pending = verify_probes(self.fallback.unwrap_or(0.5), self.verify_offset);
            if let Some(share) = self.next_pending() {
                return Step::Probe(share);
            }
            self.stage = Stage::Done;
            return Step::Done(self.final_share());
        }
        self.frames += 1;
        self.changed |= scene_changed;
        if self.frames > SETTLE_FRAMES
            && let Some(interval) = interval
        {
            self.elapsed += interval;
            self.window.push(interval);
        }
        let enough = self.frames >= SETTLE_FRAMES + SAMPLE_FRAMES;
        let capped = self.elapsed >= MAX_WINDOW_TIME && self.window.len() >= 2;
        if !enough && !capped {
            return Step::Observe;
        }
        if self.changed && self.retries < RETRY_LIMIT {
            self.retries += 1;
            self.restart_window();
            return Step::Observe;
        }
        if self.window.len() >= 2
            && let Some(period) = median(&self.window)
        {
            let sample = Sample {
                share: self.share,
                period,
            };
            self.history.push(sample);
            self.samples.push(sample);
        }
        let next = match self.stage {
            Stage::Verifying => self.next_pending(),
            _ => self.next_ladder_share(),
        };
        match next {
            Some(share) => Step::Probe(share),
            None if self.stage == Stage::Verifying => {
                self.stage = Stage::Done;
                Step::Done(self.final_share())
            }
            None => {
                // 起手试探结束：先落定，隔一段时间再复核。
                self.fallback = Some(best_share(&self.samples));
                self.stage = Stage::Waiting(VERIFY_DELAY);
                Step::Done(best_share(&self.samples))
            }
        }
    }

    /// 最终份额：复核测到了就用复核的结果，否则退回起手标定的结论。
    fn final_share(&self) -> f32 {
        if self.samples.is_empty() {
            self.fallback.unwrap_or(0.5)
        } else {
            best_share(&self.samples)
        }
    }

    /// 起手试探与二分：决定下一个要试的份额。
    fn next_ladder_share(&mut self) -> Option<f32> {
        if self.samples.len() < self.probes.len() {
            return self.start_probe(self.probes[self.samples.len()]);
        }
        if self.refinements == self.refinement_limit {
            return None;
        }
        let share = refine_share(&self.samples)?;
        self.refinements += 1;
        self.start_probe(share)
    }

    /// 复核阶段：试完待试清单。
    fn next_pending(&mut self) -> Option<f32> {
        while !self.pending.is_empty() {
            let share = self.pending.remove(0);
            if let Some(share) = self.start_probe(share) {
                return Some(share);
            }
        }
        None
    }

    /// 换到新的试探点并重开采样窗口；离已测点太近时放弃。
    fn start_probe(&mut self, share: f32) -> Option<f32> {
        let share = share.clamp(MIN_SHARE, 1.0 - MIN_SHARE);
        if self
            .samples
            .iter()
            .any(|sample| (sample.share - share).abs() < TOLERANCE)
        {
            return None;
        }
        self.restart_window();
        self.share = share;
        Some(share)
    }

    fn restart_window(&mut self) {
        self.frames = 0;
        self.window.clear();
        self.changed = false;
        self.elapsed = Duration::ZERO;
    }
}

/// 均分份额。
pub(crate) fn even_weights(count: usize) -> Vec<f32> {
    vec![1.0 / count.max(1) as f32; count]
}

/// 由第一台设备的份额推出全部份额。
pub(crate) fn weights_for(share: f32, count: usize) -> Vec<f32> {
    if count != 2 {
        return even_weights(count);
    }
    let share = share.clamp(MIN_SHARE, 1.0 - MIN_SHARE);
    vec![share, 1.0 - share]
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

/// 复核要试的份额：当前最优点本身加上两侧各偏一点。
///
/// 复核会清空起手样本，所以这里必须把"最优点"重测一遍，否则新的两次测量没有可比的基准。
fn verify_probes(best: f32, offset: f32) -> Vec<f32> {
    [best - offset, best, best + offset]
        .into_iter()
        .map(|share| share.clamp(MIN_SHARE, 1.0 - MIN_SHARE))
        .collect()
}

/// 下一个细化点：向"更快的邻点"方向二分；最优点落在已测范围两端时按同样的步长外推。
///
/// 帧时间关于份额单峰，所以每次把区间收缩一半；外推用于最优点在测量范围之外的情况
/// （两块设备算力差距大时，起手的三个档位可能全落在同一支上）。
fn refine_share(samples: &[Sample]) -> Option<f32> {
    let mut sorted = samples.to_vec();
    sorted.sort_by(|left, right| {
        left.share
            .partial_cmp(&right.share)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let (best_index, best) = sorted
        .iter()
        .enumerate()
        .min_by(|(_, left), (_, right)| left.period.cmp(&right.period))
        .map(|(index, sample)| (index, *sample))?;
    let left = best_index.checked_sub(1).map(|index| sorted[index]);
    let right = sorted.get(best_index + 1).copied();
    let neighbour = match (left, right) {
        (Some(left), Some(right)) => {
            if left.period <= right.period {
                left
            } else {
                right
            }
        }
        (Some(left), None) => left,
        (None, Some(right)) => right,
        (None, None) => return None,
    };
    let next = if left.is_none() && neighbour.share > best.share {
        // 最优点在最左端且右侧更慢：向左外推一个步长。
        best.share - (neighbour.share - best.share)
    } else if right.is_none() && neighbour.share < best.share {
        best.share + (best.share - neighbour.share)
    } else {
        (best.share + neighbour.share) * 0.5
    };
    Some(next.clamp(MIN_SHARE, 1.0 - MIN_SHARE))
}

/// 实测帧时间最短的那个份额。
fn best_share(samples: &[Sample]) -> f32 {
    samples
        .iter()
        .min_by(|left, right| left.period.cmp(&right.period))
        .map_or(0.5, |sample| sample.share)
}

/// 采样窗口的中位数。
fn median(window: &[Duration]) -> Option<Duration> {
    if window.is_empty() {
        return None;
    }
    let mut sorted = window.to_vec();
    sorted.sort_unstable();
    Some(sorted[sorted.len() / 2])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 帧时间模型：两块设备各按自己的行数线性增长，整帧取较慢的那支。
    fn period(share: f32, first: f64, second: f64) -> Duration {
        let first = f64::from(share) * first;
        let second = f64::from(1.0 - share) * second;
        Duration::from_secs_f64(first.max(second) + 0.002)
    }

    /// 跑完整标定，返回（最终份额，用掉的帧数，最后的报告）。
    fn run(calibration: &mut Calibration, costs: &mut dyn FnMut() -> (f64, f64)) -> (f32, u32) {
        let mut frames = 0;
        loop {
            frames += 1;
            assert!(frames < 4000, "标定必须收敛");
            let (first, second) = costs();
            let interval = period(calibration.share, first, second);
            match calibration.observe(Some(interval), false) {
                Step::Observe => {}
                Step::Probe(share) => calibration.share = share,
                Step::Done(share) => {
                    calibration.share = share;
                    if calibration.finished() {
                        return (share, frames);
                    }
                }
            }
        }
    }

    #[test]
    fn converges_to_the_balanced_share_of_similar_devices() {
        let mut calibration = Calibration::new(2, None);
        let (share, _) = run(&mut calibration, &mut || (1.0, 1.0));
        assert!((share - 0.5).abs() < 0.1, "份额 {share}");
    }

    #[test]
    fn converges_toward_the_faster_device() {
        // 第二块设备每行便宜一半，应当拿到约 2/3 的行。
        let mut calibration = Calibration::new(2, None);
        let (share, _) = run(&mut calibration, &mut || (1.0, 0.5));
        assert!((share - 1.0 / 3.0).abs() < 0.1, "份额 {share}");
    }

    #[test]
    fn converges_when_the_ratio_is_extreme() {
        // 第二块设备便宜五倍：最优份额 0.2/1.2，起手档位全在同一支上，靠外推走到。
        let mut calibration = Calibration::new(2, None);
        let (share, _) = run(&mut calibration, &mut || (1.0, 0.2));
        assert!((share - 0.2 / 1.2).abs() < 0.12, "份额 {share}");
    }

    #[test]
    fn verification_catches_a_ratio_that_changed_after_startup() {
        // 起手标定时两块一样快，落定之后第二块变成两倍快：复核要能把份额挪过去。
        let mut calibration = Calibration::new(2, None);
        let mut frames = 0;
        let (share, _) = run(&mut calibration, &mut || {
            frames += 1;
            if frames > 150 { (1.0, 0.5) } else { (1.0, 1.0) }
        });
        assert!(share < 0.45, "复核后应当多给变快的那块：{share}");
    }

    #[test]
    fn single_device_needs_no_calibration() {
        let mut calibration = Calibration::new(1, None);
        assert!(calibration.finished());
        assert_eq!(calibration.observe(None, false), Step::Observe);
        assert_eq!(calibration.settled_share(), None);
    }

    #[test]
    fn remembered_share_starts_from_the_previous_result_and_probes_nearby() {
        let mut calibration = Calibration::new(2, Some(0.35));
        assert_eq!(calibration.share, 0.35);
        let (share, _) = run(&mut calibration, &mut || (1.0, 0.5));
        assert!((share - 1.0 / 3.0).abs() < 0.06, "份额 {share}");
        let report = calibration.report();
        assert!(report.contains("0.35="), "{report}");
        assert!(!report.contains("0.65="), "不应再扫全范围：{report}");
        assert_eq!(calibration.settled_share(), Some(share));
    }

    #[test]
    fn three_devices_never_report_a_settled_share() {
        let calibration = Calibration::new(3, Some(0.7));
        assert!(calibration.finished());
        assert_eq!(calibration.settled_share(), None);
    }

    #[test]
    fn scene_change_discards_the_window_but_still_terminates() {
        let mut calibration = Calibration::new(2, None);
        let mut frames = 0;
        loop {
            frames += 1;
            assert!(frames < 8000, "画面一直在变也必须收敛");
            let interval = period(calibration.share, 1.0, 1.0);
            match calibration.observe(Some(interval), true) {
                Step::Observe => {}
                Step::Probe(share) => calibration.share = share,
                Step::Done(_) => {
                    if calibration.finished() {
                        break;
                    }
                }
            }
        }
    }

    #[test]
    fn slow_probes_end_early_so_a_bad_point_costs_little() {
        // 极慢的试探点（250ms/帧）不该占满整个采样窗，否则一次试探就要卡好几秒。
        let mut calibration = Calibration::new(2, None);
        let mut frames = 0;
        loop {
            frames += 1;
            assert!(frames < 200, "试探窗没有墙钟上限");
            match calibration.observe(Some(Duration::from_millis(250)), false) {
                Step::Observe => {}
                Step::Probe(_) => break,
                Step::Done(_) => panic!("预热阶段不该落定"),
            }
        }
        let budget = WARMUP_FRAMES as usize + SETTLE_FRAMES as usize + 4;
        assert!(frames <= budget, "用了 {frames} 帧，预算 {budget}");
    }

    #[test]
    fn report_lists_every_probed_share() {
        let mut calibration = Calibration::new(2, None);
        let (_, _) = run(&mut calibration, &mut || (1.0, 1.0));
        let report = calibration.report();
        assert!(report.contains("0.50="), "{report}");
        assert!(report.contains("0.35="), "{report}");
        assert!(report.contains("0.65="), "{report}");
    }

    #[test]
    fn keeps_the_fastest_measured_point() {
        let samples = vec![
            Sample {
                share: 0.5,
                period: Duration::from_millis(30),
            },
            Sample {
                share: 0.35,
                period: Duration::from_millis(20),
            },
            Sample {
                share: 0.65,
                period: Duration::from_millis(40),
            },
        ];
        assert_eq!(best_share(&samples), 0.35);
    }

    #[test]
    fn refinement_moves_toward_the_faster_neighbour() {
        let samples = vec![
            Sample {
                share: 0.3,
                period: Duration::from_millis(28),
            },
            Sample {
                share: 0.5,
                period: Duration::from_millis(20),
            },
            Sample {
                share: 0.7,
                period: Duration::from_millis(34),
            },
        ];
        let next = refine_share(&samples).expect("还有细分空间");
        assert!(next > 0.3 && next < 0.5, "下一个试探点 {next}");
    }

    #[test]
    fn refinement_extrapolates_when_the_best_point_is_at_the_edge() {
        let samples = vec![
            Sample {
                share: 0.3,
                period: Duration::from_millis(40),
            },
            Sample {
                share: 0.5,
                period: Duration::from_millis(34),
            },
            Sample {
                share: 0.7,
                period: Duration::from_millis(28),
            },
        ];
        let next = refine_share(&samples).expect("还有细分空间");
        assert!(next > 0.7, "下一个试探点 {next}");
    }

    #[test]
    fn weights_stay_normalized_and_keep_a_floor() {
        let weights = weights_for(0.0, 2);
        assert!((weights.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert!((weights[0] - MIN_SHARE).abs() < 1e-6);
        assert_eq!(weights_for(0.4, 3), even_weights(3));
    }

    #[test]
    fn row_ranges_cover_every_row_without_gaps() {
        let ranges = row_ranges(&[0.75, 0.25], 100);
        assert_eq!(ranges[0], 0..75);
        assert_eq!(ranges[1], 75..100);
    }

    #[test]
    fn row_ranges_round_so_that_counts_add_up() {
        let ranges = row_ranges(&even_weights(3), 100);
        assert_eq!(ranges.iter().map(|range| range.len()).sum::<usize>(), 100);
        assert!(ranges.iter().all(|range| (33..=34).contains(&range.len())));
    }
}
