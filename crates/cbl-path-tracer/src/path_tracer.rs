//! 多 GPU 路径追踪调度：帧序、提交节奏、发布与标定。

mod buffer;
mod frame;
mod pacing;
mod publication;
mod worker;

#[cfg(test)]
mod tests;

use std::{
    ops::Range,
    sync::{Arc, RwLock},
    time::{Duration, Instant},
};

use glam::Mat4;
use wgpu::{Backend, Device, Queue};

use crate::{
    balance::{self, Step},
    guides::GuideFrame,
    profile::{message, profile_scope},
};

use frame::{FrameParams, Frames, InputView, TraceInput, TraceKey};
use pacing::{PACING_REPORT_PERIOD, Pacing, chunks_for, split_rows};
use publication::Publication;
use worker::{Chunk, GpuWorker, OpenFrame, OpenWorker, PresentTarget, WorkerFrame};

pub use frame::{TraceFrame, TraceScene, TraceView};
pub use publication::LatestFrame;

/// 拿不到显示器刷新率时按 60 Hz 排队。
const DEFAULT_PRESENT_INTERVAL: Duration = Duration::from_micros(16_667);

/// 每条采样路径允许的最小反射次数；1 次即主射线命中后直接按反射分布积分太阳光。
pub const MIN_REFLECTIONS: u32 = 1;
/// 每条采样路径允许的最大反射次数。
pub const MAX_REFLECTIONS: u32 = 32;

/// 每像素每帧的最小采样次数。
pub const MIN_SAMPLES: u32 = 1;
/// 每像素每帧的最大采样次数。
pub const MAX_SAMPLES: u32 = 256;
/// 每像素每帧的默认采样次数。
pub const DEFAULT_SAMPLES: u32 = 32;

/// 每像素历史样本数上限的下限：0 表示完全丢弃历史，只用当前帧采样。
pub const MIN_HISTORY_CAP: u32 = 0;
/// 每像素历史样本数上限的最大值。
pub const MAX_HISTORY_CAP: u32 = 8192;
/// 每像素历史样本数上限的默认值。
pub const DEFAULT_HISTORY_CAP: u32 = 256;

fn clamp_history_cap(value: u32) -> u32 {
    value.clamp(MIN_HISTORY_CAP, MAX_HISTORY_CAP)
}

/// EMA 与精确累积交叉淡入的起止样本数取值范围下限/上限。
pub const MIN_CONVERGE_BLEND: u32 = 0;
pub const MIN_CONVERGE_BLEND_SPAN: u32 = 1;
pub const MAX_CONVERGE_BLEND: u32 = 8192;
/// 交叉淡入起点（精确累积样本数）的默认值：与默认 `history cap + 2×samples` 一致。
pub const DEFAULT_CONVERGE_BLEND_START: u32 = 320;
/// 交叉淡入跨度（样本数）的默认值。
pub const DEFAULT_CONVERGE_BLEND_SPAN: u32 = 320;

fn clamp_converge_blend_start(value: u32) -> u32 {
    value.clamp(MIN_CONVERGE_BLEND, MAX_CONVERGE_BLEND)
}

fn clamp_converge_blend_span(value: u32) -> u32 {
    value.clamp(MIN_CONVERGE_BLEND_SPAN, MAX_CONVERGE_BLEND)
}

/// 路径追踪菜单可调参数：反射次数、每像素采样次数、每像素历史样本上限，
/// 以及 EMA 与精确累积交叉淡入的起止样本数。
#[derive(Clone, Copy)]
pub struct PathTracingSettings {
    pub reflections: u32,
    pub samples: u32,
    pub history_cap: u32,
    pub converge_blend_start: u32,
    pub converge_blend_span: u32,
}

/// [`PathTracer::render_frame`] 的一次结果。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TraceStep {
    /// 本帧的所有块都已提交，可以继续下一 tick。
    Submitted,
    /// 还有块在等完成回调，或有帧尚未退休；稍后重试即可。
    Busy,
    /// 呈现设备无法提交，调用方应停止。
    Failed,
}

/// 多 GPU 采样调度：每块显卡各自维护历史缓冲与在飞提交，按自动平衡出的行份额分工；其中
/// 一块设备负责呈现，其余设备的结果经宿主机回传到它的呈现缓冲。呈现设备的行按块提交，
/// 这样界面自己的渲染 pass 不必排在整帧之后。
pub struct PathTracer {
    workers: Vec<GpuWorker>,
    presenting: usize,
    frames: Frames,
    submission: Submission,
    publication: Publication,
    balance: Balance,
}

/// 提交状态：显示刷新周期、正在按块提交的帧与上一次报告给 Tracy 的节奏。
struct Submission {
    /// 显示刷新周期，用来决定分块排队上限。
    present_interval: Duration,
    /// 正在按块提交的帧；为 `None` 表示上一帧已经提交完毕。
    open: Option<OpenFrame>,
    /// 已经报告给 Tracy 的（块数，在飞块数）；节奏变化时才再报一次。
    pacing_reported: Option<(usize, usize)>,
}

impl Submission {
    fn new() -> Self {
        Self {
            present_interval: DEFAULT_PRESENT_INTERVAL,
            open: None,
            pacing_reported: None,
        }
    }
}

/// 行分工与标定状态。
struct Balance {
    /// 各设备承担的行份额；启动时沿用上次标定的份额，没有记忆值时均分。
    weights: Vec<f32>,
    /// 行分工标定的状态机；标定完成后不再改变份额。
    calibration: balance::Calibration,
    /// 标定结果是否已经交给调用方保存。
    reported_share: Option<f32>,
    /// 标定结果里待生效的份额，在发布之后统一应用，避免打断正在进行的发布时间。
    pending_share: Option<f32>,
}

impl PathTracer {
    /// 创建路径追踪器。
    ///
    /// `remembered_share` 是上次启动标定出的第一台设备行份额；给出时直接从该分工起步，标定
    /// 只在它附近微调。设备数量不是两块时该值没有意义，会被忽略。
    pub fn new(
        backend: Backend,
        gpus: Vec<(String, Arc<Device>, Arc<Queue>, bool)>,
        remembered_share: Option<f32>,
    ) -> Self {
        let presenting = gpus
            .iter()
            .position(|(_, _, _, presenting)| *presenting)
            .expect("至少需要一个负责呈现的 GPU");
        let workers: Vec<GpuWorker> = gpus
            .into_iter()
            .map(|(name, device, queue, presenting)| {
                GpuWorker::new(name, device, queue, presenting, backend)
            })
            .collect();
        let weights = balance::weights_for(remembered_share.unwrap_or(0.5), workers.len());
        let calibration = balance::Calibration::new(workers.len(), remembered_share);
        Self {
            workers,
            presenting,
            frames: Frames::new(),
            submission: Submission::new(),
            publication: Publication::new(),
            balance: Balance {
                weights,
                calibration,
                reported_share: None,
                pending_share: None,
            },
        }
    }

    /// 告知显示的刷新周期，用来决定每个 tick 允许排队的路径追踪工作量。
    ///
    /// 排队上限是刷新周期的一部分，并夹在 `MIN_QUEUE_HORIZON` 与 `MAX_QUEUE_HORIZON`
    /// 之间；目标块时长与在飞块数由它推出，因此界面自己的渲染 pass 只排在这么多工作之后，
    /// 世界帧再重也不会让界面错过垂直同步。
    pub fn set_present_interval(&mut self, present_interval: Duration) {
        self.submission.present_interval = present_interval;
    }

    /// 提交一个 tick 的帧。
    ///
    /// 呈现设备负责的行按块提交，块大小与在飞块数都按显示刷新周期算出（见
    /// [`Self::set_present_interval`]），界面自己的渲染 pass 因此不必排在整帧之后。
    /// 其余设备不分块：它们的队列与界面无关。
    ///
    /// 所有块都提交完毕时返回 [`TraceStep::Submitted`]，还有块在等完成回调时返回
    /// [`TraceStep::Busy`]，调用方稍后重试即可；这里不会阻塞等待 GPU。已完成的帧会先被
    /// 退休并发布。
    pub fn render_frame(
        &mut self,
        frame: TraceFrame,
        latest_frame: &RwLock<Option<LatestFrame>>,
    ) -> TraceStep {
        profile_scope!("trace.render_frame");
        let reflections = frame
            .settings
            .reflections
            .clamp(MIN_REFLECTIONS, MAX_REFLECTIONS);
        let samples = frame.settings.samples.clamp(MIN_SAMPLES, MAX_SAMPLES);
        let history_cap = clamp_history_cap(frame.settings.history_cap);
        let converge_blend_start = clamp_converge_blend_start(frame.settings.converge_blend_start);
        let converge_blend_span = clamp_converge_blend_span(frame.settings.converge_blend_span);
        let view_projection = frame.view.camera.view_projection;
        let key = TraceKey {
            width: frame.view.width,
            height: frame.view.height,
            world_revision: frame.scene.world_revision,
            view_projection,
            light: frame.scene.light,
            reflections,
            samples,
            history_cap,
            converge_blend_start,
            converge_blend_span,
            tone_map_peak: frame.tone_map_peak,
        };
        self.publication
            .observe_scene(view_projection, key.width, key.height);
        if self.frames.last_key != Some(key) {
            self.frames.last_key = Some(key);
            log::info!(
                "Path tracing scene updated: {}x{}, {} triangles, {reflections} reflections, {samples} samples, {history_cap} history cap, blend {converge_blend_start}+{converge_blend_span} samples",
                frame.view.width,
                frame.view.height,
                frame.scene.triangles.len(),
            );
            let input = TraceInput {
                view: InputView {
                    width: frame.view.width,
                    height: frame.view.height,
                    view_projection: view_projection.to_cols_array_2d(),
                    inverse_view_projection: view_projection.inverse().to_cols_array_2d(),
                    camera_position: frame.view.camera.position.extend(1.0).to_array(),
                    camera_forward: frame.view.camera.direction.extend(0.0).to_array(),
                },
                scene: frame.scene,
                settings: PathTracingSettings {
                    reflections,
                    samples,
                    history_cap,
                    converge_blend_start,
                    converge_blend_span,
                },
                tone_map_peak: frame.tone_map_peak,
            };
            // 场景结构变化会让正在分块的帧失效：它的绑定组指向即将被替换的缓冲。
            let scene_changed = self
                .frames
                .input
                .as_ref()
                .is_some_and(|previous| previous.scene_key() != input.scene_key());
            self.frames.input = Some(input);
            if scene_changed {
                self.restart_accumulation();
            }
        }

        // 分工变化会重置累积，必须在本帧计算行划分与缓冲之前生效：否则重置帧仍按旧划分
        // 提交，下一帧的静态历史就会缺少换手行的数据。
        if let Some(share) = self.balance.pending_share.take() {
            self.apply_share(share);
        }

        let (width, height) = {
            let input = self
                .frames
                .input
                .as_ref()
                .expect("场景快照在 key 变化时写入");
            (input.view.width, input.view.height)
        };
        self.ensure_publish_buffers(width, height);

        let assignments: Vec<Option<Range<u32>>> =
            balance::row_ranges(&self.balance.weights, height)
                .into_iter()
                .map(Some)
                .collect();

        // 分到行或负责呈现的设备才算参与本帧；其余设备既不提交也不阻塞发布。
        let active: Vec<bool> = (0..self.workers.len())
            .map(|index| {
                self.workers[index].presenting
                    || assignments[index]
                        .as_ref()
                        .is_some_and(|rows| !rows.is_empty())
            })
            .collect();

        // 每块参与本帧的设备都要有匹配当前场景的缓冲；重建意味着历史失效。
        let rebuilt = {
            let input = self
                .frames
                .input
                .as_ref()
                .expect("场景快照在 key 变化时写入");
            let mut rebuilt = false;
            for (index, worker) in self.workers.iter_mut().enumerate() {
                if active[index] {
                    rebuilt |= worker.ensure_buffers(input);
                }
            }
            rebuilt
        };
        if rebuilt {
            log::info!("Path tracing scene buffers rebuilt");
            self.restart_accumulation();
        }

        let present_target = {
            let worker = &self.workers[self.presenting];
            let buffers = worker.buffers.as_ref().expect("呈现设备缓冲已创建");
            PresentTarget {
                queue: worker.queue.clone(),
                display: buffers.pixels.display.clone(),
            }
        };

        // 先补满在飞额度再退休上一帧：退休其它显卡的结果要阻塞世界线程回读，
        // 提前提交的块能让呈现设备在这段时间里继续算。
        for worker in &mut self.workers {
            worker.poll_progress();
        }
        let submitted = match self.advance_open() {
            Ok(submitted) => submitted,
            Err(()) => return TraceStep::Failed,
        };
        if submitted {
            self.close_open();
        }
        // 等所有设备都把同一帧算完再发布，否则各设备进度不同，屏幕上会同时出现不同帧的行。
        if let Some(completed) = self.retire_completed_frame(&present_target, &active) {
            self.publish(completed, &present_target, latest_frame);
        }
        if !submitted {
            return TraceStep::Busy;
        }

        let saturated = self.workers.iter().enumerate().any(|(index, worker)| {
            active.get(index).copied().unwrap_or(false) && worker.inflight.len() >= 2
        });
        if saturated {
            return TraceStep::Busy;
        }

        self.open_frame(
            GuideFrame {
                segments: frame.guides.clone(),
                camera: frame.view.camera,
            },
            &assignments,
            &active,
        );
        match self.advance_open() {
            Ok(true) => {
                self.close_open();
                TraceStep::Submitted
            }
            Ok(false) => TraceStep::Busy,
            Err(()) => TraceStep::Failed,
        }
    }

    /// 用当前快照开始一帧：冻结输入、参数与引导线快照，并按上一帧实测耗时为呈现设备分块。
    fn open_frame(
        &mut self,
        guides: GuideFrame,
        assignments: &[Option<Range<u32>>],
        active: &[bool],
    ) {
        let input = self
            .frames
            .input
            .as_ref()
            .expect("场景快照在 key 变化时写入")
            .clone();
        let frame_index = self.frames.index;
        let camera_moved = input.view.view_projection != self.frames.previous_view_projection;
        let params = FrameParams {
            frame_index,
            frame_seed: self.frames.seed,
            camera_moved,
            previous_view_projection: self.frames.previous_view_projection,
            read_index: self.frames.read_index,
        };
        let geometry_needed = frame_index == 0 || camera_moved;
        let pacing = Pacing::for_present_interval(self.submission.present_interval);
        let workers: Vec<OpenWorker> = self
            .workers
            .iter()
            .enumerate()
            .map(|(index, worker)| {
                let rows = assignments[index].clone().unwrap_or(0..0);
                let count = if worker.presenting {
                    chunks_for(
                        worker.chunks_last_frame,
                        worker.chunk_duration(),
                        pacing.chunk,
                    )
                } else {
                    1
                };
                let ranges = split_rows(&rows, count);
                let chunks: Vec<Chunk> = ranges
                    .into_iter()
                    .enumerate()
                    .map(|(index, rows)| Chunk {
                        rows,
                        geometry: index == 0 && geometry_needed,
                    })
                    .collect();
                // 不参与本帧的设备直接视为提交完毕，否则永远等不到它的块。
                let next = if active[index] { 0 } else { chunks.len() };
                let per_chunk = worker.chunk_duration().unwrap_or(pacing.chunk);
                OpenWorker {
                    active: active[index],
                    depth: pacing.depth(per_chunk),
                    rows,
                    chunks,
                    next,
                    last_done: None,
                    submitted_at: None,
                }
            })
            .collect();
        let presenting = &workers[self.presenting];
        let summary = (presenting.chunks.len(), presenting.depth);
        // 节奏变化时立刻报一次，另外定期重报：连上 Tracy 之前发的会丢，只报变化就再也看不到了。
        if self.submission.pacing_reported != Some(summary)
            || self.frames.index.is_multiple_of(PACING_REPORT_PERIOD)
        {
            self.submission.pacing_reported = Some(summary);
            let per_chunk = self.workers[self.presenting]
                .chunk_duration()
                .unwrap_or(pacing.chunk);
            message(format!(
                "trace pacing: {} chunks x {:.1} ms, {} in flight (horizon {:.1} ms); {}; {}",
                summary.0,
                per_chunk.as_secs_f64() * 1000.0,
                summary.1,
                pacing.horizon.as_secs_f64() * 1000.0,
                self.share_report(),
                self.load_report()
            ));
        }
        self.submission.open = Some(OpenFrame {
            input,
            params,
            guides: std::sync::Arc::new(guides),
            workers,
        });
    }

    /// 收下一帧的发布间隔，交给标定决定是否换分工。
    ///
    /// 换份额会让历史累积失效，所以只在启动后的标定阶段发生，标定完成后不再改动。
    /// `scene_changed` 表示画面特征（视角或视口尺寸）与上一帧发布时不同。
    fn calibrate(&mut self, interval: Option<Duration>, scene_changed: bool) {
        if self.balance.calibration.finished() {
            return;
        }
        match self.balance.calibration.observe(interval, scene_changed) {
            Step::Observe => {}
            Step::Probe(share) => self.balance.pending_share = Some(share),
            Step::Done(share) => {
                self.balance.pending_share = Some(share);
                message(format!(
                    "trace balance: samples {}",
                    self.balance.calibration.report()
                ));
            }
        }
    }

    /// 按第一台设备的份额改写全部分工，并重置历史累积。
    fn apply_share(&mut self, share: f32) {
        let weights = balance::weights_for(share, self.workers.len());
        if weights == self.balance.weights {
            return;
        }
        self.balance.weights = weights;
        self.restart_accumulation();
        message(format!(
            "trace balance: {share:.2}; {}",
            self.share_report()
        ));
    }

    /// 各卡的行份额，按设备顺序。
    fn share_report(&self) -> String {
        self.workers
            .iter()
            .zip(&self.balance.weights)
            .map(|(worker, weight)| format!("{} {:.0}%", worker.name, weight * 100.0))
            .collect::<Vec<_>>()
            .join(", ")
    }

    /// 各卡上一帧的行数与墙钟耗时，用来在 Tracy 里看出多卡分工是否失衡。
    fn load_report(&self) -> String {
        self.workers
            .iter()
            .map(|worker| {
                let role = if worker.presenting {
                    "present"
                } else {
                    "compute"
                };
                match worker.last_load {
                    Some((rows, elapsed)) => format!(
                        "{} {role} {rows} rows {:.1} ms",
                        worker.name,
                        elapsed.as_secs_f64() * 1000.0
                    ),
                    None => format!("{} {role} -", worker.name),
                }
            })
            .collect::<Vec<_>>()
            .join(", ")
    }

    /// 给正在提交的帧补满每块设备的在飞额度；返回是否所有块都已提交。
    fn advance_open(&mut self) -> Result<bool, ()> {
        let advanced = match self.submission.open.as_mut() {
            Some(open) => open.advance(&mut self.workers),
            None => return Ok(true),
        };
        if advanced.is_err() {
            log::error!("呈现设备无法提交路径追踪分块，停止渲染");
            self.submission.open = None;
        }
        advanced
    }

    /// 收尾一帧：记录在飞帧与引导线快照，并推进帧计数。
    fn close_open(&mut self) {
        let Some(open) = self.submission.open.take() else {
            return;
        };
        let OpenFrame {
            input,
            params,
            guides,
            workers,
            ..
        } = open;
        let frame_index = params.frame_index;
        self.publication.guide_frames.submit(frame_index, guides);
        for (index, state) in workers.into_iter().enumerate() {
            if !state.active {
                continue;
            }
            let Some(done) = state.last_done else {
                continue;
            };
            self.workers[index].inflight.push(WorkerFrame {
                frame_index,
                rows: state.rows,
                done,
                submitted_at: state.submitted_at.unwrap_or_else(Instant::now),
                chunks: u32::try_from(state.chunks.len()).unwrap_or(1),
            });
        }
        self.frames.read_index = 1 - params.read_index;
        self.frames.previous_view_projection = input.view.view_projection;
        self.frames.index = frame_index.saturating_add(1);
        self.frames.seed = params.frame_seed.wrapping_add(0x9e37_79b9);
    }

    /// 让每块设备退休自己已完成的提交，结果随之上传到呈现缓冲。
    ///
    /// 只有所有参与本帧的设备都完成了同一帧才返回该帧序号（进度不齐时取最慢的那个），
    /// 并且不会重复返回已经发布过的帧。
    fn retire_completed_frame(&mut self, present: &PresentTarget, active: &[bool]) -> Option<u32> {
        profile_scope!("trace.retire_completed_frame");
        let completed: Vec<Option<u32>> = self
            .workers
            .iter_mut()
            .map(|worker| {
                worker.retire_completed(present);
                worker.completed_frame
            })
            .collect();
        let frame = completed_frame(active, &completed)?;
        if self
            .publication
            .published_frame
            .is_some_and(|published| published >= frame)
        {
            return None;
        }
        Some(frame)
    }

    /// 把已完成的一整帧拷进呈现缓冲并发布；帧率按整帧完成的间隔计算。
    fn publish(
        &mut self,
        frame_index: u32,
        present: &PresentTarget,
        latest_frame: &RwLock<Option<LatestFrame>>,
    ) {
        profile_scope!("trace.publish");
        let Some(publish) = self.publication.buffers.as_ref() else {
            return;
        };
        self.publication.published_frame = Some(frame_index);
        let (width, height) = (publish.width, publish.height);
        let published_display = publish.display.clone();
        let guides = self.publication.guide_frames.published(frame_index);
        let camera = guides
            .as_ref()
            .map(|frame| std::sync::Arc::new(frame.camera));

        let device = self.workers[self.presenting].device.clone();
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("path tracing publish"),
        });
        // 该帧的呈现缓冲不会被下一帧（另一组）触碰，拷贝得到的是一整帧一致的结果。
        encoder.copy_buffer_to_buffer(
            present.display(frame_index),
            0,
            &published_display,
            0,
            u64::from(width) * u64::from(height) * 16,
        );
        present.queue.submit([encoder.finish()]);

        let now = Instant::now();
        let interval = self
            .publication
            .last_publish_at
            .map(|previous| now - previous);
        if let Some(interval) = interval {
            let elapsed = interval.as_secs_f32();
            if elapsed > 0.0 {
                let current = elapsed.recip();
                self.publication.smoothed_fps = if self.publication.smoothed_fps == 0.0 {
                    current
                } else {
                    self.publication.smoothed_fps * 0.8 + current * 0.2
                };
            }
        }
        self.publication.last_publish_at = Some(now);
        let scene_changed =
            self.publication.published_scene != Some(self.publication.current_scene);
        self.publication.published_scene = Some(self.publication.current_scene);
        self.calibrate(interval, scene_changed);

        *latest_frame.write().unwrap() = Some(LatestFrame {
            pixels: published_display,
            camera,
            guides,
            width,
            height,
            fps: self.publication.smoothed_fps,
        });
    }

    /// 呈现缓冲按视口尺寸按需扩容；容量够用时直接复用。
    fn ensure_publish_buffers(&mut self, width: u32, height: u32) {
        profile_scope!("trace.ensure_publish_buffers");
        let required = buffer::pixel_bytes(width, height);
        if let Some(buffers) = &mut self.publication.buffers
            && buffers.capacity >= required
        {
            buffers.width = width;
            buffers.height = height;
            return;
        }
        let device = self.workers[self.presenting].device.clone();
        self.publication.buffers = Some(buffer::PublishBuffers::new(&device, width, height));
    }

    /// 丢弃正在分块的帧、所有设备的在飞提交与历史结果，从第 0 帧重新累积。
    ///
    /// 只在历史缓冲失效时调用：场景缓冲重建或自动平衡改了行分工。仅相机或参数变化不重置，
    /// 否则时序积累与分块提交都会被打断。
    fn restart_accumulation(&mut self) {
        self.submission.open = None;
        self.frames.index = 0;
        self.frames.read_index = 0;
        self.frames.previous_view_projection = Mat4::IDENTITY.to_cols_array_2d();
        self.publication.last_publish_at = None;
        for worker in &mut self.workers {
            worker.clear_inflight();
        }
        self.publication.published_frame = None;
        self.publication.guide_frames.clear();
    }

    /// 标定得出的份额有变化时交给调用方记住。
    ///
    /// 起手试探结束与复核结束各给出一次；只有两块计算设备才有需要记住的分工，其余情况始终
    /// 返回 `None`。
    pub fn take_balance_result(&mut self) -> Option<f32> {
        let share = self.balance.calibration.settled_share()?;
        if self
            .balance
            .reported_share
            .is_some_and(|reported| (reported - share).abs() < f32::EPSILON)
        {
            return None;
        }
        self.balance.reported_share = Some(share);
        Some(share)
    }
}

/// 参与本帧的设备都完成同一帧时才可发布：各设备进度不一致时取最慢的那个。
fn completed_frame(active: &[bool], completed: &[Option<u32>]) -> Option<u32> {
    let mut slowest: Option<u32> = None;
    for (index, finished) in completed.iter().enumerate() {
        if !active.get(index).copied().unwrap_or(false) {
            continue;
        }
        let finished = (*finished)?;
        slowest = Some(slowest.map_or(finished, |slowest| slowest.min(finished)));
    }
    slowest
}
