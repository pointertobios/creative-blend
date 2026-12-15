//! 多 GPU 路径追踪调度：帧序、提交节奏、发布与行分工平衡。

mod buffer;
mod chunk_model;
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
    balance::{self, DeviceLoad},
    guides::GuideFrame,
    present_pacing::PresentPacing,
    profile::{message, profile_scope},
};

use chunk_model::ChunkModel;
use frame::{FrameParams, Frames, InputView, TraceInput, TraceKey};
use pacing::PACING_REPORT_PERIOD;
use publication::Publication;
use worker::{AdvanceOutcome, GpuWorker, OpenFrame, OpenWorker, PresentTarget, WorkerFrame};

pub use chunk_model::ChunkModelState;
pub use frame::{TraceFrame, TraceScene, TraceView};
pub use publication::LatestFrame;

/// 在线学习模型向桌面端提交参数快照的最小间隔。
const CHUNK_MODEL_REPORT_INTERVAL: Duration = Duration::from_secs(4);

/// 路径追踪计算着色器的 workgroup 形状；沿宽度铺满一个波前，使小分块也能按像素数
/// 比例缩短执行时间，不被 8×8 布局中未使用的行拖长。
pub(super) const WORKGROUP_SIZE_X: u32 = 64;
pub(super) const WORKGROUP_SIZE_Y: u32 = 1;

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
/// 一块设备负责呈现，其余设备的结果经宿主机回传到它的呈现缓冲。给出呈现节奏时每次许可
/// 只提交一个按目标帧间隔预测的分块，分块行数由持续在线学习的 CPU 小模型给出；不给呈现
/// 节奏时整帧一次提交且不调用模型。
pub struct PathTracer {
    workers: Vec<GpuWorker>,
    presenting: usize,
    frames: Frames,
    submission: Submission,
    publication: Publication,
    balance: Balance,
    present_pacing: Option<Arc<PresentPacing>>,
    model: ChunkModel,
    model_reported_chunks: u64,
    model_last_report: Instant,
}

/// 提交状态：正在按块提交的帧。
struct Submission {
    /// 正在按块提交的帧；为 `None` 表示上一帧已经提交完毕。
    open: Option<OpenFrame>,
}

impl Submission {
    fn new() -> Self {
        Self { open: None }
    }
}

/// 行分工与平衡状态。
struct Balance {
    /// 按各设备实测负荷在运行中平滑调整份额的平衡器。
    balancer: balance::Balancer,
    /// 已经交给调用方保存的份额。
    reported_weights: Vec<f32>,
    /// 平衡器刚给出新份额，等下一帧生效时重置历史累积。
    pending_balance: bool,
}

impl PathTracer {
    /// 创建路径追踪器。
    ///
    /// `remembered_weights` 是上次运行得到的各设备行份额；给出时从该分工起步，长度与设备数
    /// 不符时退回均分。之后每帧按各设备实测负荷平滑调整。
    ///
    /// `present_pacing` 是桌面端共享的呈现节奏；给出时每次调用 `render_frame` 只给每块
    /// 设备提交一个按目标帧间隔预测的分块，`None` 时完全不按分块提交，整帧一次提交。
    ///
    /// `remembered_model` 是上次运行保存的 CPU 小模型参数；给出且结构匹配时继续在线学习。
    pub fn new(
        backend: Backend,
        gpus: Vec<(String, Arc<Device>, Arc<Queue>, bool)>,
        remembered_weights: Option<&[f32]>,
        present_pacing: Option<Arc<PresentPacing>>,
        remembered_model: Option<&ChunkModelState>,
    ) -> Self {
        profile_scope!("trace.init");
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
        let balancer = balance::Balancer::new(workers.len(), remembered_weights);
        let reported_weights = balancer.weights().to_vec();
        Self {
            workers,
            presenting,
            frames: Frames::new(),
            submission: Submission::new(),
            publication: Publication::new(),
            balance: Balance {
                balancer,
                reported_weights,
                pending_balance: false,
            },
            present_pacing,
            model: ChunkModel::new(remembered_model),
            model_reported_chunks: 0,
            model_last_report: Instant::now(),
        }
    }

    fn pacing(&self) -> Option<&PresentPacing> {
        self.present_pacing.as_deref()
    }

    /// 提交当前帧的一个分块阶段。
    ///
    /// 有呈现节奏时，每块活跃设备每次调用只提交一个按当前 EMA 帧间隔预测的分块；调用方
    /// 每取得一个呈现许可调用一次即可。没有呈现节奏时每块设备一次提交整帧剩余行，不做
    /// 任何分块。已完成的帧会先被退休并发布；这里不会阻塞等待 GPU。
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
        if self.frames.last_key != Some(key) {
            profile_scope!("trace.apply_input");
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
        self.apply_pending_balance();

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
            balance::row_ranges(self.balance.balancer.weights(), height)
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
        let rebuilt = profile_scope!("trace.ensure_worker_buffers", {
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
        });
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

        let paced = self.present_pacing.is_some();
        let guides = GuideFrame {
            segments: frame.guides.clone(),
            camera: frame.view.camera,
        };

        for index in 0..self.workers.len() {
            let worker = &mut self.workers[index];
            let model = &mut self.model;
            worker.poll_progress(model);
        }

        let mut submitted_any = false;
        let mut closed_this_call = false;
        if self.submission.open.is_some() {
            match self.advance_open() {
                Ok(result) => {
                    submitted_any = result.submitted_any;
                    if result.all_submitted {
                        self.close_open();
                        closed_this_call = true;
                    }
                }
                Err(()) => return TraceStep::Failed,
            }
        }
        // 等所有设备都把同一帧算完再发布，否则各设备进度不同，屏幕上会同时出现不同帧的行。
        if let Some(completed) = self.retire_completed_frame(&present_target, &active) {
            self.publish(completed, &present_target, latest_frame);
        }

        // 分块节奏下每次呈现许可只推进一块；刚提交完上一帧时把开下一帧留给下一个许可。
        if self.submission.open.is_none() && (!paced || !closed_this_call) {
            if self.balance.pending_balance {
                return TraceStep::Busy;
            }
            let saturated = self.workers.iter().enumerate().any(|(index, worker)| {
                active.get(index).copied().unwrap_or(false) && worker.inflight.len() >= 2
            });
            if saturated {
                return TraceStep::Busy;
            }
            self.open_frame(guides, &assignments, &active);
            match self.advance_open() {
                Ok(result) => {
                    submitted_any |= result.submitted_any;
                    if result.all_submitted {
                        self.close_open();
                    }
                }
                Err(()) => return TraceStep::Failed,
            }
        }

        if submitted_any {
            TraceStep::Submitted
        } else {
            TraceStep::Busy
        }
    }

    /// 用当前快照开始一帧：冻结输入、参数与引导线快照，按行份额初始化各设备的待提交行区间。
    fn open_frame(
        &mut self,
        guides: GuideFrame,
        assignments: &[Option<Range<u32>>],
        active: &[bool],
    ) {
        profile_scope!("trace.open_frame");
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
        let workers: Vec<OpenWorker> = self
            .workers
            .iter()
            .enumerate()
            .map(|(index, _worker)| {
                let rows = assignments[index].clone().unwrap_or(0..0);
                OpenWorker {
                    active: active[index],
                    rows: rows.clone(),
                    remaining: rows,
                    // 不参与本帧的设备直接视为提交完毕，否则永远等不到它的块。
                    finished_submitting: !active[index],
                    submitted_chunks: 0,
                    last_done: None,
                    submitted_at: None,
                }
            })
            .collect();
        if frame_index.is_multiple_of(PACING_REPORT_PERIOD) {
            let target = self.pacing().map_or_else(
                || "unchunked".to_owned(),
                |pacing| {
                    format!(
                        "chunk target {:.1} ms (interval {:.1} ms, present gpu {:.1} ms)",
                        pacing.chunk_target(true).as_secs_f64() * 1000.0,
                        pacing.frame_interval().as_secs_f64() * 1000.0,
                        pacing.present_gpu_time().as_secs_f64() * 1000.0,
                    )
                },
            );
            let cost = self.workers[self.presenting].pacing_report();
            let model = self.model.report();
            message(format!(
                "trace pacing: {target}; present {cost}; {model}; {}; {}",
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

    /// 收下一帧各设备的实测负荷，交给平衡器决定是否调整分工。
    fn adapt_balance(&mut self, frame_index: u32) {
        profile_scope!("trace.adapt_balance");
        let loads: Vec<Option<DeviceLoad>> = self
            .workers
            .iter()
            .map(|worker| {
                worker
                    .load_for(frame_index)
                    .map(|(rows, chunks, elapsed)| DeviceLoad {
                        rows,
                        chunks,
                        elapsed,
                    })
            })
            .collect();
        if self.balance.balancer.observe(&loads).is_some() {
            self.balance.pending_balance = true;
        }
    }

    /// 应用平衡器给出的新分工：旧分工的在飞帧与历史累积都作废。
    fn apply_pending_balance(&mut self) {
        if !self.balance.pending_balance {
            return;
        }
        profile_scope!("trace.apply_pending_balance");
        self.balance.pending_balance = false;
        self.restart_accumulation();
        message(format!(
            "trace balance: {}; {}",
            self.share_report(),
            self.load_report()
        ));
    }

    /// 各卡的行份额，按设备顺序。
    fn share_report(&self) -> String {
        self.workers
            .iter()
            .zip(self.balance.balancer.weights())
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
                match worker.last_load() {
                    Some((rows, chunks, elapsed)) => format!(
                        "{} {role} {rows} rows {chunks} chunks {:.1} ms",
                        worker.name,
                        elapsed.as_secs_f64() * 1000.0
                    ),
                    None => format!("{} {role} -", worker.name),
                }
            })
            .collect::<Vec<_>>()
            .join(", ")
    }

    /// 给正在提交的帧推进一个分块阶段；返回是否有分块提交以及整帧是否已提交完。
    fn advance_open(&mut self) -> Result<AdvanceOutcome, ()> {
        profile_scope!("trace.advance_open");
        let advanced = {
            let Self {
                workers,
                submission,
                present_pacing,
                model,
                ..
            } = self;
            match submission.open.as_mut() {
                Some(open) => open.advance(workers, present_pacing.as_deref(), model),
                None => Ok(AdvanceOutcome {
                    all_submitted: true,
                    submitted_any: false,
                }),
            }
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
        profile_scope!("trace.close_open");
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
                chunks: state.submitted_chunks,
                done,
                submitted_at: state.submitted_at.unwrap_or_else(Instant::now),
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
        self.adapt_balance(frame_index);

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
        profile_scope!("trace.restart_accumulation");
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

    /// 平衡出新的份额时交给调用方记住。
    ///
    /// 份额有变化时返回完整权重，否则返回 `None`。
    pub fn take_balance_result(&mut self) -> Option<Vec<f32>> {
        let weights = self.balance.balancer.weights();
        if self.balance.reported_weights.as_slice() == weights {
            return None;
        }
        let result = weights.to_vec();
        self.balance.reported_weights = result.clone();
        Some(result)
    }

    /// 生成在线模型的参数快照供桌面端持久化。
    ///
    /// 平时按 [`CHUNK_MODEL_REPORT_INTERVAL`] 节流；退出时 `force` 返回尚未保存的最新权重。
    pub fn take_chunk_model_state(&mut self, force: bool) -> Option<ChunkModelState> {
        profile_scope!("trace.take_chunk_model_state");
        let chunks = self.model.trained_chunks();
        if chunks == self.model_reported_chunks {
            return None;
        }
        if !force && self.model_last_report.elapsed() < CHUNK_MODEL_REPORT_INTERVAL {
            return None;
        }
        self.model_reported_chunks = chunks;
        self.model_last_report = Instant::now();
        Some(self.model.state())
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
