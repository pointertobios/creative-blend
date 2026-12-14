//! 参与采样的单块显卡：管线、缓冲、分块提交与结果回传。

use std::{
    collections::VecDeque,
    ops::Range,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use wgpu::{
    BindGroup, BindGroupLayout, BindGroupLayoutEntry, BindingType, Buffer, BufferBindingType,
    BufferUsages, ComputePipeline, ComputePipelineDescriptor, Device, PipelineCompilationOptions,
    PipelineLayoutDescriptor, Queue, ShaderModuleDescriptor, ShaderSource, ShaderStages,
    util::DeviceExt,
};

use crate::{
    bvh::{NodeKind, Sbvh},
    gpu_timer::GpuProfiler,
    guides::GuideFrame,
    profile::{profile_scope, profile_span},
    scene::{SceneTextures, TraceMaterial, TraceTextureInfo, TraceTriangle},
};

use super::{
    buffer::{GpuPixels, pixel_bytes},
    frame::{FrameParams, SceneKey, TraceInput},
    pacing::FRAME_TIME_SAMPLES,
};

const WORKGROUP_SIZE: u32 = 8;

/// 单个 GPU 设备上的路径追踪计算管线与绑定布局。
struct GpuPipelines {
    geometry: ComputePipeline,
    trace: ComputePipeline,
    layout: BindGroupLayout,
}

impl GpuPipelines {
    fn new(device: &Device) -> Self {
        let shader = profile_scope!("path_tracer.init.shader", {
            device.create_shader_module(ShaderModuleDescriptor {
                label: Some("path tracing compute shader"),
                source: ShaderSource::Wgsl(include_str!("../path_trace.wgsl").into()),
            })
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("path tracing"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, false),
                storage_entry(3, true),
                uniform_entry(4),
                storage_entry(5, true),
                storage_entry(6, false),
                storage_entry(7, true),
                storage_entry(8, true),
                storage_entry(9, true),
                storage_entry(10, true),
                storage_entry(11, true),
                storage_entry(12, true),
                storage_entry(13, true),
                storage_entry(14, false),
                storage_entry(15, false),
                storage_entry(16, false),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("path tracing"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let create_pipeline = |label: &str, entry_point: &str| {
            device.create_compute_pipeline(&ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some(entry_point),
                compilation_options: PipelineCompilationOptions::default(),
                cache: None,
            })
        };
        Self {
            geometry: create_pipeline("path tracing geometry", "geometry"),
            trace: create_pipeline("path tracing", "trace"),
            layout,
        }
    }
}

/// 一次已提交的帧：帧序号、它负责的像素行、最后一块的完成标记与首块提交时刻。
pub(super) struct WorkerFrame {
    pub(super) frame_index: u32,
    pub(super) rows: Range<u32>,
    /// 本帧最后一块的完成标记；置位时整帧结果可读。
    pub(super) done: Arc<AtomicBool>,
    /// 首块提交的时刻与块数，用于测量单块耗时来决定下一帧的分块数。
    pub(super) submitted_at: Instant,
    pub(super) chunks: u32,
}

/// 一帧的实测负荷：帧序号、承担的行数与从提交到观察到 GPU 完成的耗时。
struct FrameLoad {
    frame_index: u32,
    rows: u32,
    elapsed: Duration,
}

/// 其它显卡把本帧结果回传到呈现缓冲的过程：一次拷贝加一次异步映射。
struct Upload {
    frame_index: u32,
    rows: Range<u32>,
    staging: Buffer,
    size: u64,
    mapped: Arc<AtomicBool>,
}

/// 正在按块提交的一帧：快照、参数与每块设备的提交进度。
///
/// 分块让长帧不再一次性占住队列：界面自己的渲染 pass 只排在按显示刷新周期算出的那一小段
/// 路径追踪工作之后，而不是排在整帧之后。
pub(super) struct OpenFrame {
    pub(super) input: TraceInput,
    pub(super) params: FrameParams,
    /// 与本帧画面同一相机的引导线快照，随帧一起发布。
    pub(super) guides: Arc<GuideFrame>,
    pub(super) workers: Vec<OpenWorker>,
}

/// 一块设备在正在提交的帧里的分块进度。
pub(super) struct OpenWorker {
    pub(super) active: bool,
    /// 本帧允许同时在飞的块数，按显示刷新周期与实测单块耗时算出。
    pub(super) depth: usize,
    /// 本设备负责的整段像素行；几何阶段与结果回读都按整段处理。
    pub(super) rows: Range<u32>,
    pub(super) chunks: Vec<Chunk>,
    pub(super) next: usize,
    /// 最后一块的完成标记，帧提交完毕时交给 [`WorkerFrame`]。
    pub(super) last_done: Option<Arc<AtomicBool>>,
    pub(super) submitted_at: Option<Instant>,
}

/// 一帧中的一块：本次 `trace` 的行范围，以及是否附带整段几何阶段。
pub(super) struct Chunk {
    pub(super) rows: Range<u32>,
    /// 帧首块在相机移动或第 0 帧时跑整段几何阶段，后续块可以直接复用其中心命中。
    pub(super) geometry: bool,
}

impl OpenFrame {
    /// 尽量把每块设备的在飞块数补满；返回是否所有块都已提交。
    ///
    /// 呈现设备提交失败时返回 `Err`，调用方应停止。
    pub(super) fn advance(&mut self, workers: &mut [GpuWorker]) -> Result<bool, ()> {
        for (index, open) in self.workers.iter_mut().enumerate() {
            if !open.active {
                continue;
            }
            let worker = &mut workers[index];
            worker.reap_chunks();
            while open.next < open.chunks.len() && worker.chunks_in_flight.len() < open.depth {
                let first = open.next == 0;
                let done = Arc::new(AtomicBool::new(false));
                let submitted = worker.submit_chunk(
                    &self.input,
                    &self.params,
                    &open.chunks[open.next],
                    &open.rows,
                    done.clone(),
                );
                if !submitted {
                    if worker.presenting {
                        return Err(());
                    }
                    log::error!("显卡 {} 无法提交路径追踪分块，跳过该块", worker.name);
                    done.store(true, Ordering::Release);
                }
                if first {
                    open.submitted_at = Some(Instant::now());
                }
                worker.chunks_in_flight.push_back(done.clone());
                open.last_done = Some(done);
                open.next += 1;
            }
        }
        Ok(self
            .workers
            .iter()
            .all(|open| open.next == open.chunks.len()))
    }
}

/// 呈现设备的合成目标；其它显卡按帧序号奇偶把结果写进对应的那组缓冲。
pub(super) struct PresentTarget {
    pub(super) queue: Arc<Queue>,
    pub(super) display: [Arc<Buffer>; 2],
}

impl PresentTarget {
    pub(super) fn display(&self, frame_index: u32) -> &Arc<Buffer> {
        &self.display[frame_index as usize % 2]
    }
}

/// 每块设备的在飞提交，按提交顺序排队，最多两个。
///
/// 完成状态由 [`Queue::on_submitted_work_done`] 的回调推进；这里只保留尚未退休的帧，
/// 因此本帧的编码与提交能和上一帧的执行重叠，又不会无限排队。
#[derive(Default)]
pub(super) struct InflightSubmissions {
    frames: VecDeque<WorkerFrame>,
}

impl InflightSubmissions {
    pub(super) fn len(&self) -> usize {
        self.frames.len()
    }

    pub(super) fn front(&self) -> Option<&WorkerFrame> {
        self.frames.front()
    }

    pub(super) fn push(&mut self, frame: WorkerFrame) {
        self.frames.push_back(frame);
    }

    pub(super) fn pop_front(&mut self) -> Option<WorkerFrame> {
        self.frames.pop_front()
    }

    pub(super) fn clear(&mut self) {
        self.frames.clear();
    }
}

/// 一块参与采样的显卡。设备之间完全对等，各自持有管线、历史缓冲与在飞提交；
/// 区别仅在于负责呈现的设备把结果直接写进呈现缓冲（它的提交还会分块），
/// 其余设备在提交完成后回读结果并上传。
pub(super) struct GpuWorker {
    /// 适配器名称，同时用作 Tracy 中 GPU 上下文的名称。
    pub(super) name: String,
    pub(super) device: Arc<Device>,
    pub(super) queue: Arc<Queue>,
    pipelines: GpuPipelines,
    profiler: GpuProfiler,
    pub(super) presenting: bool,
    pub(super) buffers: Option<TraceBuffers>,
    pub(super) inflight: InflightSubmissions,
    /// 已提交但还没观察完成的块，按提交顺序排队，用来限制在飞块数。
    chunks_in_flight: VecDeque<Arc<AtomicBool>>,
    /// 正在回传的帧结果；同一时刻最多一个。
    upload: Option<Upload>,
    /// 回传用的回读缓冲，按需扩到需要的大小后复用。
    staging: Option<(Buffer, u64)>,
    /// 上一帧的块数，用来推算下一帧该切多少块。
    pub(super) chunks_last_frame: Option<u32>,
    /// 最近若干帧的"整帧耗时 ÷ 块数"。这就是单块耗时的上界（帧耗时里含空转），
    /// 取其中最小的一份作为估计值，空转严重的帧自然被排除掉。
    frame_chunk_times: VecDeque<Duration>,
    /// 该设备最近一次退休完成、结果已经上传的帧。
    pub(super) completed_frame: Option<u32>,
    /// 最近几帧的分工与耗时（行数，从提交到观察到 GPU 完成的耗时），按帧序号对齐给行分工
    /// 平衡器读取。
    ///
    /// 计时在观察到 `done` 时结束，不包含之后跨卡回传与映射的往返，那段延迟与显卡快慢无关，
    /// 混进来会让慢卡显得更慢、把行分工推向失衡。
    recent_loads: VecDeque<FrameLoad>,
    /// 非呈现设备观察到 GPU 完成时的耗时，等回传结束后随 `record_frame` 一并记录。
    pending_load: Option<Duration>,
}

impl GpuWorker {
    pub(super) fn new(
        name: String,
        device: Arc<Device>,
        queue: Arc<Queue>,
        presenting: bool,
        backend: wgpu::Backend,
    ) -> Self {
        let pipelines = GpuPipelines::new(&device);
        // 每块显卡各有一个 GPU 上下文，Tracy 里各占一行。
        let profiler = profile_scope!("path_tracer.init.gpu_profiler", {
            GpuProfiler::new(
                &device,
                &queue,
                &["gpu.trace.geometry", "gpu.trace.paths"],
                backend,
                &name,
            )
        });
        Self {
            name,
            device,
            queue,
            pipelines,
            profiler,
            presenting,
            buffers: None,
            inflight: InflightSubmissions::default(),
            chunks_in_flight: VecDeque::new(),
            upload: None,
            staging: None,
            chunks_last_frame: None,
            frame_chunk_times: VecDeque::new(),
            completed_frame: None,
            recent_loads: VecDeque::new(),
            pending_load: None,
        }
    }

    /// 确保缓冲与当前场景匹配；返回 `true` 表示缓冲被重建、旧的在飞结果已失效。
    pub(super) fn ensure_buffers(&mut self, input: &TraceInput) -> bool {
        profile_scope!("trace.worker.ensure_buffers");
        let Some(buffers) = self.buffers.as_mut() else {
            self.buffers = Some(TraceBuffers::new(
                &self.device,
                &self.pipelines.layout,
                input,
            ));
            return true;
        };
        buffers.update(&self.device, &self.queue, &self.pipelines.layout, input)
    }

    /// 编码并提交一块：`chunk` 是本次 `trace` 的行范围，`worker_rows` 是本设备负责的整段
    /// 范围。几何阶段按整段调度：中心命中要供后续块复用，按块裁剪会多算。成功时把 `done`
    /// 挂到提交完成回调上；返回 `false` 表示本设备无法提交。
    #[allow(
        clippy::let_unit_value,
        reason = "profile_span! 在未启用 profile 时展开为 ()"
    )]
    fn submit_chunk(
        &mut self,
        input: &TraceInput,
        params: &FrameParams,
        chunk: &Chunk,
        worker_rows: &Range<u32>,
        done: Arc<AtomicBool>,
    ) -> bool {
        // 按角色分开命名：Tracy 里才能把每块提交和同一张卡上的 GPU 区间对上，量出
        // "提交 → GPU 真正开始"的延迟。
        let _submit_span = if self.presenting {
            profile_span!("trace.worker.submit.present")
        } else {
            profile_span!("trace.worker.submit.compute")
        };
        let count = u32::try_from(chunk.rows.len()).unwrap_or(0);
        let worker_count = u32::try_from(worker_rows.len()).unwrap_or(0);
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("path tracing chunk"),
            });
        self.profiler.begin_frame();
        let Some(buffers) = self.buffers.as_ref() else {
            return false;
        };
        let width = buffers.width;
        let geometry_needed = params.frame_index == 0 || params.camera_moved;
        let camera_uniform = CameraUniform {
            inverse_view_projection: input.view.inverse_view_projection,
            previous_view_projection: params.previous_view_projection,
            camera_position: input.view.camera_position,
            forward: input.view.camera_forward,
            viewport_frame: [
                input.view.width,
                input.view.height,
                params.frame_index,
                params.frame_seed,
            ],
            path_settings: [
                input.settings.reflections,
                input.settings.samples,
                u32::from(params.camera_moved),
                u32::from(geometry_needed),
            ],
            path_parameters: [
                input.settings.history_cap as f32,
                input.settings.converge_blend_start as f32,
                input.settings.converge_blend_span as f32,
                input.tone_map_peak,
            ],
            row_bounds: [chunk.rows.start, count, worker_rows.start, worker_count],
        };
        self.queue.write_buffer(
            &buffers.scene.camera,
            0,
            bytemuck::bytes_of(&camera_uniform),
        );
        let bind_group =
            buffers.bind_groups[params.frame_index as usize % 2][params.read_index].clone();
        let groups_x = width.div_ceil(WORKGROUP_SIZE);
        if chunk.geometry && worker_count > 0 {
            self.profiler.begin_region(&mut encoder, 0);
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("path tracing geometry"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.pipelines.geometry);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.dispatch_workgroups(groups_x, worker_count.div_ceil(WORKGROUP_SIZE), 1);
            }
            self.profiler.end_region(&mut encoder, 0);
        }
        self.profiler.begin_region(&mut encoder, 1);
        if count > 0 {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("path tracing"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipelines.trace);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(groups_x, count.div_ceil(WORKGROUP_SIZE), 1);
        }
        self.profiler.end_region(&mut encoder, 1);
        self.profiler.finish(&mut encoder);
        let submission = self.queue.submit([encoder.finish()]);
        self.profiler.submitted();
        self.profiler.report();
        match submission {
            Some(_) => self
                .queue
                .on_submitted_work_done(move || done.store(true, Ordering::Release)),
            None => done.store(true, Ordering::Release),
        }
        true
    }

    /// 收下已经完成的块，把在飞额度让给下一块。
    fn reap_chunks(&mut self) {
        while self
            .chunks_in_flight
            .front()
            .is_some_and(|done| done.load(Ordering::Acquire))
        {
            self.chunks_in_flight.pop_front();
        }
    }

    /// 单块 GPU 耗时的估计值：最近若干帧里最小的"整帧耗时 ÷ 块数"。
    ///
    /// 帧耗时里含空转，所以每个样本都是真实值的上界；取最小值等于挑最不空的那一帧，
    /// 因此估算不会被空转一路喂大——这正是"块越切越碎、空转越多"的老路。
    pub(super) fn chunk_duration(&self) -> Option<Duration> {
        self.frame_chunk_times.iter().copied().min()
    }

    /// 非阻塞地推进设备状态，让提交完成回调得到执行。
    pub(super) fn poll_progress(&self) {
        profile_scope!("trace.worker.poll");
        let _ = self.device.poll(wgpu::PollType::Poll);
    }

    /// 退休已经完成的最旧提交；非呈现设备要把结果回传到呈现缓冲之后才算退休。
    ///
    /// 回传分成两步、跨 tick 推进：先提交拷贝并请求映射，映射完成后再写进呈现缓冲。任何一步
    /// 没就绪都直接返回，因此这里从不等待 GPU。
    #[allow(
        clippy::let_unit_value,
        reason = "profile_span! 在未启用 profile 时展开为 ()"
    )]
    pub(super) fn retire_completed(&mut self, present: &PresentTarget) {
        profile_scope!("trace.worker.retire");
        if self.upload.is_some() {
            self.finish_upload(present);
            return;
        }
        let Some(oldest) = self.inflight.front() else {
            return;
        };
        if !oldest.done.load(Ordering::Acquire) {
            return;
        }
        // 观察到 GPU 完成的时刻：它与上一个 GPU 区间之间的空隙就是完成回调的延迟。
        let _done_span = if self.presenting {
            profile_span!("trace.worker.done.present")
        } else {
            profile_span!("trace.worker.done.compute")
        };
        let elapsed = Instant::now().saturating_duration_since(oldest.submitted_at);
        if self.presenting || oldest.rows.is_empty() {
            let Some(oldest) = self.inflight.pop_front() else {
                return;
            };
            self.completed_frame = Some(oldest.frame_index);
            self.record_frame(&oldest, elapsed);
            return;
        }
        self.pending_load = Some(elapsed);
        let frame_index = oldest.frame_index;
        let rows = oldest.rows.clone();
        if !self.begin_upload(frame_index, &rows) {
            log::error!("显卡 {} 的第 {frame_index} 帧无法开始回传", self.name);
            let Some(oldest) = self.inflight.pop_front() else {
                return;
            };
            self.completed_frame = Some(oldest.frame_index);
            self.record_frame(&oldest, elapsed);
        }
    }

    /// 记录一帧的块数、"整帧耗时 ÷ 块数"与本帧实测负荷，供下一帧推算分块数与行份额。
    ///
    /// 块数一变就丢掉旧样本：那些样本测的是另一种切法，留着会让估计值滞后于当前切法，
    /// 块数在几次修改之间来回摆（实测会形成 4↔9 的锯齿）。
    fn record_frame(&mut self, frame: &WorkerFrame, elapsed: Duration) {
        self.recent_loads.push_back(FrameLoad {
            frame_index: frame.frame_index,
            rows: u32::try_from(frame.rows.len()).unwrap_or(0),
            elapsed,
        });
        while self.recent_loads.len() > 4 {
            self.recent_loads.pop_front();
        }
        if self.chunks_last_frame != Some(frame.chunks) {
            self.frame_chunk_times.clear();
        }
        self.chunks_last_frame = Some(frame.chunks);
        self.frame_chunk_times
            .push_back(elapsed / frame.chunks.max(1));
        while self.frame_chunk_times.len() > FRAME_TIME_SAMPLES {
            self.frame_chunk_times.pop_front();
        }
    }

    /// 把本帧负责的行拷进回读缓冲并请求映射；返回 `false` 表示无法提交。
    fn begin_upload(&mut self, frame_index: u32, rows: &Range<u32>) -> bool {
        profile_scope!("trace.upload.begin");
        let Some(buffers) = self.buffers.as_ref() else {
            return false;
        };
        let count = u32::try_from(rows.len()).unwrap_or(0);
        let width = u64::from(buffers.width);
        let size = u64::from(count) * width * 16;
        if size == 0 {
            return false;
        }
        let staging = match self.staging.take() {
            Some((buffer, capacity)) if capacity >= size => buffer,
            _ => self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("path tracing result staging"),
                size,
                usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }),
        };
        let parity = frame_index as usize % 2;
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("path tracing result copy"),
            });
        encoder.copy_buffer_to_buffer(
            &buffers.pixels.display[parity],
            u64::from(rows.start) * width * 16,
            &staging,
            0,
            size,
        );
        let submission = self.queue.submit([encoder.finish()]);
        if submission.is_none() {
            return false;
        }
        let mapped = Arc::new(AtomicBool::new(false));
        let flag = mapped.clone();
        staging
            .slice(..size)
            .map_async(wgpu::MapMode::Read, move |result| {
                if result.is_ok() {
                    flag.store(true, Ordering::Release);
                }
            });
        self.upload = Some(Upload {
            frame_index,
            rows: rows.clone(),
            staging,
            size,
            mapped,
        });
        true
    }

    /// 映射完成后把回读缓冲写进呈现缓冲；还没映射好时什么都不做，等下一个 tick。
    fn finish_upload(&mut self, present: &PresentTarget) {
        let Some(upload) = self.upload.as_ref() else {
            return;
        };
        if !upload.mapped.load(Ordering::Acquire) {
            return;
        }
        profile_scope!("trace.upload.apply");
        let Some(upload) = self.upload.take() else {
            return;
        };
        let Upload {
            frame_index,
            rows,
            staging,
            size,
            ..
        } = upload;
        if let Some(buffers) = self.buffers.as_ref() {
            let width = u64::from(buffers.width);
            let display_offset = u64::from(rows.start) * width * 16;
            match staging.slice(..size).get_mapped_range() {
                Ok(mapped) => {
                    present.queue.write_buffer(
                        present.display(frame_index),
                        display_offset,
                        &mapped,
                    );
                    drop(mapped);
                }
                Err(error) => log::error!("显卡 {} 的回传缓冲无法读取：{error:?}", self.name),
            }
        }
        staging.unmap();
        self.staging = Some((staging, size));
        self.completed_frame = Some(frame_index);
        if self
            .inflight
            .front()
            .is_some_and(|frame| frame.frame_index == frame_index)
            && let Some(frame) = self.inflight.pop_front()
        {
            let elapsed = self
                .pending_load
                .take()
                .unwrap_or_else(|| Instant::now().saturating_duration_since(frame.submitted_at));
            self.record_frame(&frame, elapsed);
        }
    }

    /// 某一帧的实测负荷。
    pub(super) fn load_for(&self, frame_index: u32) -> Option<(u32, Duration)> {
        self.recent_loads
            .iter()
            .rev()
            .find(|load| load.frame_index == frame_index)
            .map(|load| (load.rows, load.elapsed))
    }

    /// 最近记录的一帧实测负荷。
    pub(super) fn last_load(&self) -> Option<(u32, Duration)> {
        self.recent_loads
            .back()
            .map(|load| (load.rows, load.elapsed))
    }

    /// 丢弃在飞提交记录；设备换场景或行分工变化时调用。
    ///
    /// 每帧带着自己的完成标记，旧提交稍后到达的回调只会置位已经丢弃的标记。
    pub(super) fn clear_inflight(&mut self) {
        self.inflight.clear();
        self.chunks_in_flight.clear();
        self.upload = None;
        self.staging = None;
        self.completed_frame = None;
        self.recent_loads.clear();
        self.pending_load = None;
    }
}

/// 与视口尺寸无关的场景资源：三角形、材质、贴图、S-BVH 与相机/太阳参数缓冲。
///
/// `materials_source`、`textures_source` 记录当前上传内容的来源；指针相同说明只有变换
/// 或太阳变化，材质与贴图的 GPU 缓冲可以直接复用，不必重新上传。
struct GpuScene {
    camera: Buffer,
    light: Buffer,
    triangles: Buffer,
    materials: Buffer,
    texture_info: Buffer,
    texture_pixels: Buffer,
    texture_weights: Buffer,
    bvh_nodes: Buffer,
    bvh_references: Buffer,
    materials_source: Arc<[TraceMaterial]>,
    textures_source: Arc<SceneTextures>,
}

impl GpuScene {
    fn new(device: &Device, input: &TraceInput) -> Self {
        let (materials, texture_info, texture_pixels, texture_weights) =
            surface_buffers(device, input);
        let (bvh_nodes, bvh_references) = bvh_buffers(device, input);
        Self {
            camera: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("path tracing camera"),
                contents: bytemuck::bytes_of(&camera_uniform(input)),
                usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            }),
            light: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("global sun"),
                contents: bytemuck::bytes_of(&light_uniform(input)),
                usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            }),
            triangles: triangle_buffer(device, input),
            materials,
            texture_info,
            texture_pixels,
            texture_weights,
            bvh_nodes,
            bvh_references,
            materials_source: input.scene.materials.clone(),
            textures_source: input.scene.textures.clone(),
        }
    }

    /// 几何变化时重建三角形与 BVH；材质、贴图来源未变时保留它们的 GPU 缓冲。
    fn update_geometry(&mut self, device: &Device, input: &TraceInput) {
        self.triangles = triangle_buffer(device, input);
        let (bvh_nodes, bvh_references) = bvh_buffers(device, input);
        self.bvh_nodes = bvh_nodes;
        self.bvh_references = bvh_references;
        if !Arc::ptr_eq(&self.materials_source, &input.scene.materials)
            || !Arc::ptr_eq(&self.textures_source, &input.scene.textures)
        {
            let (materials, texture_info, texture_pixels, texture_weights) =
                surface_buffers(device, input);
            self.materials = materials;
            self.texture_info = texture_info;
            self.texture_pixels = texture_pixels;
            self.texture_weights = texture_weights;
            self.materials_source = input.scene.materials.clone();
            self.textures_source = input.scene.textures.clone();
        }
    }
}

pub(super) struct TraceBuffers {
    scene: GpuScene,
    pub(super) pixels: GpuPixels,
    bind_groups: [[BindGroup; 2]; 2],
    scene_key: SceneKey,
    width: u32,
    height: u32,
}

impl TraceBuffers {
    fn new(device: &Device, layout: &BindGroupLayout, input: &TraceInput) -> Self {
        let scene = GpuScene::new(device, input);
        let pixels = GpuPixels::new(device, input.view.width, input.view.height);
        let bind_groups = create_bind_groups(device, layout, &scene, &pixels);
        Self {
            scene,
            pixels,
            bind_groups,
            scene_key: input.scene_key(),
            width: input.view.width,
            height: input.view.height,
        }
    }

    /// 复用仍匹配的资源，必要时重建；返回缓冲是否变化（历史随之失效）。
    fn update(
        &mut self,
        device: &Device,
        queue: &Queue,
        layout: &BindGroupLayout,
        input: &TraceInput,
    ) -> bool {
        let key = input.scene_key();
        let mut rebind = false;
        let mut invalidated = false;
        let geometry_changed = key.world_revision != self.scene_key.world_revision
            || !Arc::ptr_eq(&self.scene.materials_source, &input.scene.materials)
            || !Arc::ptr_eq(&self.scene.textures_source, &input.scene.textures);
        if geometry_changed {
            self.scene.update_geometry(device, input);
            rebind = true;
            invalidated = true;
        }
        // 太阳缓冲同时存着三角形与 BVH 节点数量，几何重建后必须一并刷新。
        if geometry_changed || key.light != self.scene_key.light {
            queue.write_buffer(
                &self.scene.light,
                0,
                bytemuck::bytes_of(&light_uniform(input)),
            );
            invalidated = true;
        }
        if pixel_bytes(input.view.width, input.view.height) > self.pixels.capacity() {
            self.pixels = GpuPixels::new(device, input.view.width, input.view.height);
            rebind = true;
            invalidated = true;
        }
        self.width = input.view.width;
        self.height = input.view.height;
        self.scene_key = key;
        if rebind {
            self.bind_groups = create_bind_groups(device, layout, &self.scene, &self.pixels);
        }
        invalidated
    }
}

fn uniform_entry(binding: u32) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility: ShaderStages::COMPUTE,
        ty: BindingType::Buffer {
            ty: BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn storage_entry(binding: u32, read_only: bool) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility: ShaderStages::COMPUTE,
        ty: BindingType::Buffer {
            ty: BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct CameraUniform {
    inverse_view_projection: [[f32; 4]; 4],
    previous_view_projection: [[f32; 4]; 4],
    camera_position: [f32; 4],
    /// 摄像机朝向；`xyz` 有效。
    forward: [f32; 4],
    viewport_frame: [u32; 4],
    path_settings: [u32; 4],
    /// `x` 历史累积的样本上限、`y` 与 `z` 是交叉淡入的起点与跨度，`w` 是色调映射的峰值。
    path_parameters: [f32; 4],
    /// `x`/`y` 本次调度的起始行与行数，`z`/`w` 本设备负责的起始行与行数。
    row_bounds: [u32; 4],
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct LightUniform {
    /// 太阳圆盘的中心方向（单位向量）。
    direction: [f32; 4],
    /// 太阳圆盘内的辐射亮度。
    radiance: [f32; 4],
    /// `x` 为 `1 - cos(α)`，`y` 为圆盘边缘的弦长 `2 sin(α/2)`，
    /// `z` 为圆盘立体角 `2π(1 - cos α)`。都在 64 位精度下算好，避免 `1 - cos` 的抵消误差。
    sun: [f32; 4],
    /// `x` 为 S-BVH 节点数量，`y` 为三角形数量，其余未使用。
    counts: [u32; 4],
}

/// 与 WGSL 中的 `Node` 对齐的扁平化 S-BVH 节点。
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct TraceNode {
    minimum: [f32; 4],
    maximum: [f32; 4],
    /// 内部节点：`[left, right, 0, 0]`；叶节点：`[u32::MAX, 0, first, count]`。
    indices: [u32; 4],
}

fn trace_nodes(bvh: &Sbvh) -> Vec<TraceNode> {
    bvh.nodes()
        .iter()
        .map(|node| {
            let indices = match node.kind {
                NodeKind::Inner { left, right } => [left, right, 0, 0],
                NodeKind::Leaf {
                    first_reference,
                    reference_count,
                } => [u32::MAX, 0, first_reference, reference_count],
            };
            TraceNode {
                minimum: node.bounds.min.extend(0.0).to_array(),
                maximum: node.bounds.max.extend(0.0).to_array(),
                indices,
            }
        })
        .collect()
}

fn triangle_buffer(device: &Device, input: &TraceInput) -> Buffer {
    let fallback;
    let triangles: &[TraceTriangle] = if input.scene.triangles.is_empty() {
        fallback = TraceTriangle::zeroed();
        std::slice::from_ref(&fallback)
    } else {
        input.scene.triangles.as_ref()
    };
    profile_scope!("trace.upload_triangles", {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("path tracing triangles"),
            contents: bytemuck::cast_slice(triangles),
            usage: BufferUsages::STORAGE,
        })
    })
}

/// 材质与贴图缓冲；调用方保证 `input` 的材质/贴图内容已变化。
fn surface_buffers(device: &Device, input: &TraceInput) -> (Buffer, Buffer, Buffer, Buffer) {
    let fallback_material;
    let materials: &[TraceMaterial] = if input.scene.materials.is_empty() {
        fallback_material = TraceMaterial::zeroed();
        std::slice::from_ref(&fallback_material)
    } else {
        input.scene.materials.as_ref()
    };
    let material_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("path tracing materials"),
        contents: bytemuck::cast_slice(materials),
        usage: BufferUsages::STORAGE,
    });
    let fallback_texture_info = TraceTextureInfo::zeroed();
    let texture_infos: &[TraceTextureInfo] = if input.scene.textures.infos.is_empty() {
        std::slice::from_ref(&fallback_texture_info)
    } else {
        &input.scene.textures.infos
    };
    let texture_info_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("path tracing texture metadata"),
        contents: bytemuck::cast_slice(texture_infos),
        usage: BufferUsages::STORAGE,
    });
    let fallback_pixels = [0_u32];
    let texture_pixels: &[u32] = if input.scene.textures.pixels.is_empty() {
        &fallback_pixels
    } else {
        &input.scene.textures.pixels
    };
    let texture_pixel_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("path tracing texture pixels"),
        contents: bytemuck::cast_slice(texture_pixels),
        usage: BufferUsages::STORAGE,
    });
    let fallback_weights = [0.0_f32; 2];
    let texture_weights: &[f32] = if input.scene.textures.weights.is_empty() {
        &fallback_weights
    } else {
        &input.scene.textures.weights
    };
    let texture_weight_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("path tracing texture weights"),
        contents: bytemuck::cast_slice(texture_weights),
        usage: BufferUsages::STORAGE,
    });
    (
        material_buffer,
        texture_info_buffer,
        texture_pixel_buffer,
        texture_weight_buffer,
    )
}

fn bvh_buffers(device: &Device, input: &TraceInput) -> (Buffer, Buffer) {
    let mut node_data = profile_scope!("trace.flatten_bvh", { trace_nodes(&input.scene.bvh) });
    if node_data.is_empty() {
        node_data.push(TraceNode {
            minimum: [0.0; 4],
            maximum: [0.0; 4],
            indices: [u32::MAX, 0, 0, 0],
        });
    }
    let node_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("path tracing bvh nodes"),
        contents: bytemuck::cast_slice(&node_data),
        usage: BufferUsages::STORAGE,
    });
    let fallback_reference = [0_u32];
    let reference_data: &[u32] = if input.scene.bvh.references().is_empty() {
        &fallback_reference
    } else {
        input.scene.bvh.references()
    };
    let reference_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("path tracing bvh references"),
        contents: bytemuck::cast_slice(reference_data),
        usage: BufferUsages::STORAGE,
    });
    (node_buffer, reference_buffer)
}

fn camera_uniform(input: &TraceInput) -> CameraUniform {
    CameraUniform {
        inverse_view_projection: input.view.inverse_view_projection,
        previous_view_projection: input.view.view_projection,
        camera_position: input.view.camera_position,
        forward: input.view.camera_forward,
        viewport_frame: [input.view.width, input.view.height, 0, 0],
        path_settings: [input.settings.reflections, input.settings.samples, 0, 0],
        path_parameters: [
            input.settings.history_cap as f32,
            input.settings.converge_blend_start as f32,
            input.settings.converge_blend_span as f32,
            input.tone_map_peak,
        ],
        row_bounds: [0, input.view.height, 0, input.view.height],
    }
}

fn light_uniform(input: &TraceInput) -> LightUniform {
    let light = input.scene.light;
    let angular_radius = f64::from(light.angular_radius());
    let one_minus_cosine = 1.0 - angular_radius.cos();
    LightUniform {
        direction: light.center().extend(0.0).to_array(),
        radiance: Vec3::from_array(light.radiance).extend(0.0).to_array(),
        sun: [
            one_minus_cosine as f32,
            (2.0 * (angular_radius * 0.5).sin()) as f32,
            (std::f64::consts::TAU * one_minus_cosine) as f32,
            0.0,
        ],
        counts: [
            node_count(input),
            u32::try_from(input.scene.triangles.len()).expect("三角形数量超过 u32::MAX"),
            0,
            0,
        ],
    }
}

fn node_count(input: &TraceInput) -> u32 {
    u32::try_from(input.scene.bvh.nodes().len().max(1)).expect("BVH 节点数量超过 u32::MAX")
}

fn create_bind_groups(
    device: &Device,
    layout: &BindGroupLayout,
    scene: &GpuScene,
    pixels: &GpuPixels,
) -> [[BindGroup; 2]; 2] {
    std::array::from_fn(|parity| {
        std::array::from_fn(|read_index: usize| {
            let write_index = 1 - read_index;
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("path tracing history"),
                layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: scene.camera.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: pixels.pixels[read_index].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: pixels.pixels[write_index].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: scene.triangles.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: scene.light.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: pixels.positions[read_index].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: pixels.positions[write_index].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: scene.bvh_nodes.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: scene.bvh_references.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: scene.materials.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 10,
                        resource: scene.texture_info.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 11,
                        resource: scene.texture_pixels.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 12,
                        resource: scene.texture_weights.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 13,
                        resource: pixels.guides[read_index].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 14,
                        resource: pixels.guides[write_index].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 15,
                        resource: pixels.exact.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 16,
                        resource: pixels.display[parity].as_entire_binding(),
                    },
                ],
            })
        })
    })
}
