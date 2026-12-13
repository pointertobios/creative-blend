use std::{
    collections::VecDeque,
    ops::Range,
    sync::{
        Arc, RwLock,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use wgpu::{
    Backend, BindGroup, BindGroupLayout, BindGroupLayoutEntry, BindingType, Buffer,
    BufferBindingType, BufferUsages, ComputePipeline, ComputePipelineDescriptor, Device,
    PipelineCompilationOptions, PipelineLayoutDescriptor, Queue, ShaderModuleDescriptor,
    ShaderSource, ShaderStages, util::DeviceExt,
};

use crate::{
    balance::{self, Step},
    bvh::{NodeKind, Sbvh},
    gpu_timer::GpuProfiler,
    guides::{FrameCamera, GuideFrame, GuideSegment},
    profile::{message, profile_scope, profile_span},
    scene::{SceneTextures, SunLight, TraceMaterial, TraceTextureInfo, TraceTriangle},
};

const WORKGROUP_SIZE: u32 = 8;

/// 单帧最多分块数，避免极慢的帧产生过多提交。
const MAX_CHUNKS: u32 = 64;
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
const MIN_QUEUE_HORIZON: Duration = Duration::from_millis(8);
/// 排队上限的上限：极慢的显示器也不能让界面排在路径追踪后面太久。
const MAX_QUEUE_HORIZON: Duration = Duration::from_millis(20);
/// 每块设备同时在飞的块数上下限；下限要够盖住一次提交观察延迟。
const MIN_CHUNKS_IN_FLIGHT: usize = 2;
const MAX_CHUNKS_IN_FLIGHT: usize = 8;
/// 拿不到显示器刷新率时按 60 Hz 排队。
const DEFAULT_PRESENT_INTERVAL: Duration = Duration::from_micros(16_667);
/// 每隔多少帧把当前提交节奏重报一次，方便事后在 Tracy 里核对。
const PACING_REPORT_PERIOD: u32 = 64;
/// 单块耗时估计保留多少帧的样本：取其中最小值，样本太多会让估计对场景变化反应迟钝。
const FRAME_TIME_SAMPLES: usize = 8;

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

#[derive(Clone)]
struct TraceInput {
    width: u32,
    height: u32,
    world_revision: u64,
    view_projection: [[f32; 4]; 4],
    inverse_view_projection: [[f32; 4]; 4],
    camera_position: [f32; 4],
    camera_forward: [f32; 4],
    triangles: Arc<[TraceTriangle]>,
    materials: Arc<[TraceMaterial]>,
    textures: Arc<SceneTextures>,
    bvh: Arc<Sbvh>,
    light: SunLight,
    reflections: u32,
    samples: u32,
    history_cap: u32,
    converge_blend_start: u32,
    converge_blend_span: u32,
    tone_map_peak: f32,
}

impl TraceInput {
    /// 决定历史累积能否复用的场景标识：只有分辨率、几何、太阳或反射次数变化时才重建。
    fn scene_key(&self) -> SceneKey {
        SceneKey {
            width: self.width,
            height: self.height,
            world_revision: self.world_revision,
            light: self.light,
            reflections: self.reflections,
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
struct SceneKey {
    width: u32,
    height: u32,
    world_revision: u64,
    light: SunLight,
    reflections: u32,
}

/// 一个 tick 交给路径追踪的不可变场景快照：分辨率、相机、几何、S-BVH、太阳与参数。
pub struct TraceFrame {
    pub width: u32,
    pub height: u32,
    pub world_revision: u64,
    pub view_projection: Mat4,
    pub camera_position: Vec3,
    pub camera_forward: Vec3,
    /// 与 `view_projection` 同一时刻的摄像机视图矩阵。
    pub camera_view: Mat4,
    /// 摄像机前方单位深度处每世界单位的物理像素数。
    pub pixels_per_world: f32,
    pub triangles: Arc<[TraceTriangle]>,
    pub materials: Arc<[TraceMaterial]>,
    pub textures: Arc<SceneTextures>,
    pub bvh: Arc<Sbvh>,
    pub light: SunLight,
    pub settings: PathTracingSettings,
    /// 色调映射的目标峰值，相对 SDR 白；每个样本先映射再累加。
    pub tone_map_peak: f32,
    /// 本帧要叠加的空间引导线；空切片表示不画覆盖层。不参与光学模拟与历史累积。
    pub guides: Arc<[GuideSegment]>,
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

#[derive(Clone, Copy, PartialEq)]
struct TraceKey {
    width: u32,
    height: u32,
    world_revision: u64,
    view_projection: Mat4,
    light: SunLight,
    reflections: u32,
    samples: u32,
    history_cap: u32,
    converge_blend_start: u32,
    converge_blend_span: u32,
    tone_map_peak: f32,
}

/// 已发布的一帧：呈现缓冲与同帧的相机、引导线快照。
#[derive(Clone)]
pub struct LatestFrame {
    pub pixels: Arc<Buffer>,
    /// 与该帧画面同一相机的快照；光栅层用它放置三维把手与世界三向轴。
    pub camera: Option<Arc<FrameCamera>>,
    /// 与该帧画面同一相机的引导线快照；`None` 表示本帧不画覆盖层。
    pub guides: Option<Arc<GuideFrame>>,
    pub width: u32,
    pub height: u32,
    pub fps: f32,
}

/// 按帧序号奇偶保存已提交帧的引导线快照，与 `display` 的双缓冲一一对应。
///
/// 发布帧 `N` 时取同一奇偶槽位；`N + 2` 在同一帧发布之后才提交，因此两个槽位足够。
#[derive(Default)]
struct GuideFrames {
    slots: [Option<Arc<GuideFrame>>; 2],
}

impl GuideFrames {
    fn submit(&mut self, frame_index: u32, frame: Arc<GuideFrame>) {
        self.slots[frame_index as usize % 2] = Some(frame);
    }

    fn published(&self, frame_index: u32) -> Option<Arc<GuideFrame>> {
        self.slots[frame_index as usize % 2].clone()
    }

    fn clear(&mut self) {
        self.slots = [None, None];
    }
}

/// 每块设备的在飞提交，按提交顺序排队，最多两个。
///
/// 完成状态由 [`Queue::on_submitted_work_done`] 的回调推进；这里只保留尚未退休的帧，
/// 因此本帧的编码与提交能和上一帧的执行重叠，又不会无限排队。
#[derive(Default)]
struct InflightSubmissions {
    frames: VecDeque<WorkerFrame>,
}

impl InflightSubmissions {
    fn len(&self) -> usize {
        self.frames.len()
    }

    fn front(&self) -> Option<&WorkerFrame> {
        self.frames.front()
    }

    fn push(&mut self, frame: WorkerFrame) {
        self.frames.push_back(frame);
    }

    fn pop_front(&mut self) -> Option<WorkerFrame> {
        self.frames.pop_front()
    }

    fn clear(&mut self) {
        self.frames.clear();
    }
}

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
                source: ShaderSource::Wgsl(include_str!("path_trace.wgsl").into()),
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

/// 多 GPU 采样调度：每块显卡各自维护历史缓冲与在飞提交，按自动平衡出的行份额分工；其中
/// 一块设备负责呈现，其余设备的结果经宿主机回传到它的呈现缓冲。呈现设备的行按块提交，
/// 这样界面自己的渲染 pass 不必排在整帧之后。
pub struct PathTracer {
    workers: Vec<GpuWorker>,
    presenting: usize,
    /// 显示刷新周期，用来决定分块排队上限。
    present_interval: Duration,
    input: Option<TraceInput>,
    read_index: usize,
    frame_index: u32,
    frame_seed: u32,
    previous_view_projection: [[f32; 4]; 4],
    /// 上一次整帧发布完成的时刻，用于计算整帧吞吐。
    last_publish_at: Option<Instant>,
    smoothed_fps: f32,
    publish_buffers: Option<PublishBuffers>,
    /// 最近一次发布出去的帧序号，避免同一帧重复发布。
    published_frame: Option<u32>,
    /// 已提交帧的引导线快照，按帧序号奇偶保存。
    guide_frames: GuideFrames,
    last_key: Option<TraceKey>,
    /// 各设备承担的行份额；启动时沿用上次标定的份额，没有记忆值时均分。
    weights: Vec<f32>,
    /// 行分工标定的状态机；标定完成后不再改变份额。
    calibration: balance::Calibration,
    /// 标定结果是否已经交给调用方保存。
    reported_share: Option<f32>,
    /// 标定结果里待生效的份额，在发布之后统一应用，避免打断正在进行的发布时间。
    pending_share: Option<f32>,
    /// 当前帧的画面特征（视投影与视口尺寸），用来判断两次发布之间画面有没有变。
    current_scene: SceneSignature,
    /// 上一次发布时的画面特征。
    published_scene: Option<SceneSignature>,
    /// 正在按块提交的帧；为 `None` 表示上一帧已经提交完毕。
    open: Option<OpenFrame>,
    /// 已经报告给 Tracy 的（块数，在飞块数）；节奏变化时才再报一次。
    pacing_reported: Option<(usize, usize)>,
}

/// 决定"画面开销是否可比"的最小特征：视投影与视口尺寸。标定用它判断两次发布之间有没有变化。
#[derive(Clone, Copy, PartialEq)]
struct SceneSignature {
    view_projection: [[f32; 4]; 4],
    width: u32,
    height: u32,
}

/// 一帧内所有 GPU 共享的相机与随机序列参数。
#[derive(Clone, Copy)]
struct FrameParams {
    frame_index: u32,
    frame_seed: u32,
    camera_moved: bool,
    previous_view_projection: [[f32; 4]; 4],
    read_index: usize,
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
            present_interval: DEFAULT_PRESENT_INTERVAL,
            input: None,
            read_index: 0,
            frame_index: 0,
            frame_seed: random_frame_seed(),
            previous_view_projection: Mat4::IDENTITY.to_cols_array_2d(),
            last_publish_at: None,
            smoothed_fps: 0.0,
            publish_buffers: None,
            published_frame: None,
            guide_frames: GuideFrames::default(),
            last_key: None,
            weights,
            calibration,
            reported_share: None,
            pending_share: None,
            current_scene: SceneSignature {
                view_projection: Mat4::IDENTITY.to_cols_array_2d(),
                width: 0,
                height: 0,
            },
            published_scene: None,
            open: None,
            pacing_reported: None,
        }
    }

    /// 标定得出的份额有变化时交给调用方记住。
    ///
    /// 起手试探结束与复核结束各给出一次；只有两块计算设备才有需要记住的分工，其余情况始终
    /// 返回 `None`。
    pub fn take_balance_result(&mut self) -> Option<f32> {
        let share = self.calibration.settled_share()?;
        if self
            .reported_share
            .is_some_and(|reported| (reported - share).abs() < f32::EPSILON)
        {
            return None;
        }
        self.reported_share = Some(share);
        Some(share)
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

struct TraceBuffers {
    camera: Buffer,
    /// 按帧序号奇偶分开的合成目标：相邻两帧同时写同一块缓冲会撕裂，也无法整帧拷贝。
    display: [Arc<Buffer>; 2],
    bind_groups: [[BindGroup; 2]; 2],
    scene_key: SceneKey,
    width: u32,
}

/// 一整帧全部算完后拷贝到这里的呈现缓冲；呈现线程只读它，新一帧的写入不会与呈现交错。
struct PublishBuffers {
    display: Arc<Buffer>,
    width: u32,
    height: u32,
}

fn create_publish_buffers(device: &Device, width: u32, height: u32) -> PublishBuffers {
    let pixel_count = u64::from(width) * u64::from(height);
    let display = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("path tracing published pixels"),
        size: pixel_count * 16,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    PublishBuffers {
        display: Arc::new(display),
        width,
        height,
    }
}

fn random_frame_seed() -> u32 {
    use std::hash::{BuildHasher, Hasher};

    std::collections::hash_map::RandomState::new()
        .build_hasher()
        .finish() as u32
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

impl PathTracer {
    /// 告知显示的刷新周期，用来决定每个 tick 允许排队的路径追踪工作量。
    ///
    /// 排队上限是刷新周期的一部分，并夹在 [`MIN_QUEUE_HORIZON`] 与 [`MAX_QUEUE_HORIZON`]
    /// 之间；目标块时长与在飞块数由它推出，因此界面自己的渲染 pass 只排在这么多工作之后，
    /// 世界帧再重也不会让界面错过垂直同步。
    pub fn set_present_interval(&mut self, present_interval: Duration) {
        self.present_interval = present_interval;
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
        let key = TraceKey {
            width: frame.width,
            height: frame.height,
            world_revision: frame.world_revision,
            view_projection: frame.view_projection,
            light: frame.light,
            reflections,
            samples,
            history_cap,
            converge_blend_start,
            converge_blend_span,
            tone_map_peak: frame.tone_map_peak,
        };
        self.current_scene = SceneSignature {
            view_projection: key.view_projection.to_cols_array_2d(),
            width: key.width,
            height: key.height,
        };
        if self.last_key != Some(key) {
            self.last_key = Some(key);
            log::info!(
                "Path tracing scene updated: {}x{}, {} triangles, {reflections} reflections, {samples} samples, {history_cap} history cap, blend {converge_blend_start}+{converge_blend_span} samples",
                frame.width,
                frame.height,
                frame.triangles.len(),
            );
            let input = TraceInput {
                width: frame.width,
                height: frame.height,
                world_revision: frame.world_revision,
                view_projection: frame.view_projection.to_cols_array_2d(),
                inverse_view_projection: frame.view_projection.inverse().to_cols_array_2d(),
                camera_position: frame.camera_position.extend(1.0).to_array(),
                camera_forward: frame.camera_forward.extend(0.0).to_array(),
                triangles: frame.triangles,
                materials: frame.materials,
                textures: frame.textures,
                bvh: frame.bvh,
                light: frame.light,
                reflections,
                samples,
                history_cap,
                converge_blend_start,
                converge_blend_span,
                tone_map_peak: frame.tone_map_peak,
            };
            // 场景结构变化会让正在分块的帧失效：它的绑定组指向即将被替换的缓冲。
            let scene_changed = self
                .input
                .as_ref()
                .is_some_and(|previous| previous.scene_key() != input.scene_key());
            self.input = Some(input);
            if scene_changed {
                self.restart_accumulation();
            }
        }

        let (width, height) = {
            let input = self.input.as_ref().expect("场景快照在 key 变化时写入");
            (input.width, input.height)
        };
        self.ensure_publish_buffers(width, height);

        let assignments: Vec<Option<Range<u32>>> = balance::row_ranges(&self.weights, height)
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
            let input = self.input.as_ref().expect("场景快照在 key 变化时写入");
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
                display: buffers.display.clone(),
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
        if let Some(share) = self.pending_share.take() {
            self.apply_share(share);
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
                camera: FrameCamera {
                    view_projection: frame.view_projection,
                    view: frame.camera_view,
                    position: frame.camera_position,
                    direction: frame.camera_forward,
                    pixels_per_world: frame.pixels_per_world,
                },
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
            .input
            .as_ref()
            .expect("场景快照在 key 变化时写入")
            .clone();
        let frame_index = self.frame_index;
        let camera_moved = input.view_projection != self.previous_view_projection;
        let params = FrameParams {
            frame_index,
            frame_seed: self.frame_seed,
            camera_moved,
            previous_view_projection: self.previous_view_projection,
            read_index: self.read_index,
        };
        let geometry_needed = frame_index == 0 || camera_moved;
        let pacing = Pacing::for_present_interval(self.present_interval);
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
        if self.pacing_reported != Some(summary)
            || self.frame_index.is_multiple_of(PACING_REPORT_PERIOD)
        {
            self.pacing_reported = Some(summary);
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
        self.open = Some(OpenFrame {
            input,
            params,
            guides: Arc::new(guides),
            workers,
        });
    }

    /// 收下一帧的发布间隔，交给标定决定是否换分工。
    ///
    /// 换份额会让历史累积失效，所以只在启动后的标定阶段发生，标定完成后不再改动。
    /// `scene_changed` 表示画面特征（视角或视口尺寸）与上一帧发布时不同。
    fn calibrate(&mut self, interval: Option<Duration>, scene_changed: bool) {
        if self.calibration.finished() {
            return;
        }
        match self.calibration.observe(interval, scene_changed) {
            Step::Observe => {}
            Step::Probe(share) => self.pending_share = Some(share),
            Step::Done(share) => {
                self.pending_share = Some(share);
                message(format!(
                    "trace balance: samples {}",
                    self.calibration.report()
                ));
            }
        }
    }

    /// 按第一台设备的份额改写全部分工，并重置历史累积。
    fn apply_share(&mut self, share: f32) {
        let weights = balance::weights_for(share, self.workers.len());
        if weights == self.weights {
            return;
        }
        self.weights = weights;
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
            .zip(&self.weights)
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
        let advanced = match self.open.as_mut() {
            Some(open) => open.advance(&mut self.workers),
            None => return Ok(true),
        };
        if advanced.is_err() {
            log::error!("呈现设备无法提交路径追踪分块，停止渲染");
            self.open = None;
        }
        advanced
    }

    /// 收尾一帧：记录在飞帧与引导线快照，并推进帧计数。
    fn close_open(&mut self) {
        let Some(open) = self.open.take() else {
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
        self.guide_frames.submit(frame_index, guides);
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
        self.read_index = 1 - params.read_index;
        self.previous_view_projection = input.view_projection;
        self.frame_index = frame_index.saturating_add(1);
        self.frame_seed = params.frame_seed.wrapping_add(0x9e37_79b9);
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
        let Some(publish) = self.publish_buffers.as_ref() else {
            return;
        };
        self.published_frame = Some(frame_index);
        let (width, height) = (publish.width, publish.height);
        let published_display = publish.display.clone();
        let guides = self.guide_frames.published(frame_index);
        let camera = guides.as_ref().map(|frame| Arc::new(frame.camera));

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
        let interval = self.last_publish_at.map(|previous| now - previous);
        if let Some(interval) = interval {
            let elapsed = interval.as_secs_f32();
            if elapsed > 0.0 {
                let current = elapsed.recip();
                self.smoothed_fps = if self.smoothed_fps == 0.0 {
                    current
                } else {
                    self.smoothed_fps * 0.8 + current * 0.2
                };
            }
        }
        self.last_publish_at = Some(now);
        let scene_changed = self.published_scene != Some(self.current_scene);
        self.published_scene = Some(self.current_scene);
        self.calibrate(interval, scene_changed);

        *latest_frame.write().unwrap() = Some(LatestFrame {
            pixels: published_display,
            camera,
            guides,
            width,
            height,
            fps: self.smoothed_fps,
        });
    }

    /// 呈现缓冲按视口尺寸创建，分辨率变化时重建。
    fn ensure_publish_buffers(&mut self, width: u32, height: u32) {
        profile_scope!("trace.ensure_publish_buffers");
        let matches = self
            .publish_buffers
            .as_ref()
            .is_some_and(|buffers| buffers.width == width && buffers.height == height);
        if matches {
            return;
        }
        let device = self.workers[self.presenting].device.clone();
        self.publish_buffers = Some(create_publish_buffers(&device, width, height));
    }

    /// 丢弃正在分块的帧、所有设备的在飞提交与历史结果，从第 0 帧重新累积。
    ///
    /// 只在历史缓冲失效时调用：场景缓冲重建或自动平衡改了行分工。仅相机或参数变化不重置，
    /// 否则时序积累与分块提交都会被打断。
    fn restart_accumulation(&mut self) {
        self.open = None;
        self.frame_index = 0;
        self.read_index = 0;
        self.previous_view_projection = Mat4::IDENTITY.to_cols_array_2d();
        self.last_publish_at = None;
        for worker in &mut self.workers {
            worker.clear_inflight();
        }
        self.published_frame = None;
        self.guide_frames.clear();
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

/// 一次已提交的帧：帧序号、它负责的像素行、最后一块的完成标记与首块提交时刻。
struct WorkerFrame {
    frame_index: u32,
    rows: Range<u32>,
    /// 本帧最后一块的完成标记；置位时整帧结果可读。
    done: Arc<AtomicBool>,
    /// 首块提交的时刻与块数，用于测量单块耗时来决定下一帧的分块数。
    submitted_at: Instant,
    chunks: u32,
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
struct OpenFrame {
    input: TraceInput,
    params: FrameParams,
    /// 与本帧画面同一相机的引导线快照，随帧一起发布。
    guides: Arc<GuideFrame>,
    workers: Vec<OpenWorker>,
}

/// 一块设备在正在提交的帧里的分块进度。
struct OpenWorker {
    active: bool,
    /// 本帧允许同时在飞的块数，按显示刷新周期与实测单块耗时算出。
    depth: usize,
    /// 本设备负责的整段像素行；几何阶段与结果回读都按整段处理。
    rows: Range<u32>,
    chunks: Vec<Chunk>,
    next: usize,
    /// 最后一块的完成标记，帧提交完毕时交给 [`WorkerFrame`]。
    last_done: Option<Arc<AtomicBool>>,
    submitted_at: Option<Instant>,
}

/// 一帧中的一块：本次 `trace` 的行范围，以及是否附带整段几何阶段。
struct Chunk {
    rows: Range<u32>,
    /// 帧首块在相机移动或第 0 帧时跑整段几何阶段，后续块可以直接复用其中心命中。
    geometry: bool,
}

impl OpenFrame {
    /// 尽量把每块设备的在飞块数补满；返回是否所有块都已提交。
    ///
    /// 呈现设备提交失败时返回 `Err`，调用方应停止。
    fn advance(&mut self, workers: &mut [GpuWorker]) -> Result<bool, ()> {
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

/// 一帧要切成的块数：让单块耗时落在目标上。
///
/// 上一帧的"块数 × 单块耗时"就是这一帧的总开销估计（单块耗时里已经含了每块的固定开销），
/// 除以目标即得块数。单块耗时是上界估计，因此偏保守（块偏少、偏长），不会越切越碎。
///
/// 每帧最多把块数改变一倍：一次异常样本（场景换了一下、窗口改大小）不该让节奏来回摆。
/// 还没有样本时沿用上一帧的块数；连块数都没有（首帧）时整帧提交一遍，下一帧再按实测值细分。
fn chunks_for(previous: Option<u32>, per_chunk: Option<Duration>, target: Duration) -> u32 {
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

/// 由显示刷新周期推出的提交节奏。
struct Pacing {
    /// 界面自己的渲染 pass 最多排在这么多路径追踪工作之后。
    horizon: Duration,
    /// 单块的目标 GPU 耗时。
    chunk: Duration,
}

impl Pacing {
    fn for_present_interval(present_interval: Duration) -> Self {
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
    fn depth(&self, per_chunk: Duration) -> usize {
        let per_chunk = per_chunk.as_secs_f64().max(0.000_1);
        let depth = (self.horizon.as_secs_f64() / per_chunk).round() as usize;
        depth.clamp(MIN_CHUNKS_IN_FLIGHT, MAX_CHUNKS_IN_FLIGHT)
    }
}

/// 把 `rows` 切成 `chunks` 段连续行；空范围只产生一段空范围。
fn split_rows(rows: &Range<u32>, chunks: u32) -> Vec<Range<u32>> {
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

/// 呈现设备的合成目标；其它显卡按帧序号奇偶把结果写进对应的那组缓冲。
struct PresentTarget {
    queue: Arc<Queue>,
    display: [Arc<Buffer>; 2],
}

impl PresentTarget {
    fn display(&self, frame_index: u32) -> &Arc<Buffer> {
        &self.display[frame_index as usize % 2]
    }
}

/// 一块参与采样的显卡。设备之间完全对等，各自持有管线、历史缓冲与在飞提交；
/// 区别仅在于负责呈现的设备把结果直接写进呈现缓冲（它的提交还会分块），
/// 其余设备在提交完成后回读结果并上传。
struct GpuWorker {
    /// 适配器名称，同时用作 Tracy 中 GPU 上下文的名称。
    name: String,
    device: Arc<Device>,
    queue: Arc<Queue>,
    pipelines: GpuPipelines,
    profiler: GpuProfiler,
    presenting: bool,
    buffers: Option<TraceBuffers>,
    inflight: InflightSubmissions,
    /// 已提交但还没观察完成的块，按提交顺序排队，用来限制在飞块数。
    chunks_in_flight: VecDeque<Arc<AtomicBool>>,
    /// 正在回传的帧结果；同一时刻最多一个。
    upload: Option<Upload>,
    /// 回传用的回读缓冲，按需扩到需要的大小后复用。
    staging: Option<(Buffer, u64)>,
    /// 上一帧的块数，用来推算下一帧该切多少块。
    chunks_last_frame: Option<u32>,
    /// 最近若干帧的"整帧耗时 ÷ 块数"。这就是单块耗时的上界（帧耗时里含空转），
    /// 取其中最小的一份作为估计值，空转严重的帧自然被排除掉。
    frame_chunk_times: VecDeque<Duration>,
    /// 该设备最近一次退休完成、结果已经上传的帧。
    completed_frame: Option<u32>,
    /// 上一帧的分工与耗时（行数，从提交到观察到 GPU 完成的耗时），用来观测各卡的实测吞吐。
    ///
    /// 计时在观察到 `done` 时结束，不包含之后跨卡回传与映射的往返，那段延迟与显卡快慢无关，
    /// 混进来会让慢卡显得更慢、把行分工推向失衡。
    last_load: Option<(u32, Duration)>,
    /// 非呈现设备观察到 GPU 完成时的耗时，等回传结束后随 `record_frame` 一并记录。
    pending_load: Option<Duration>,
}

impl GpuWorker {
    fn new(
        name: String,
        device: Arc<Device>,
        queue: Arc<Queue>,
        presenting: bool,
        backend: Backend,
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
            last_load: None,
            pending_load: None,
        }
    }

    /// 确保历史缓冲与当前场景匹配；返回 `true` 表示缓冲被重建、旧的在飞结果已失效。
    fn ensure_buffers(&mut self, input: &TraceInput) -> bool {
        profile_scope!("trace.worker.ensure_buffers");
        let scene_key = input.scene_key();
        if self
            .buffers
            .as_ref()
            .is_none_or(|buffers| buffers.scene_key != scene_key)
        {
            self.buffers = Some(create_trace_buffers(
                &self.device,
                &self.pipelines.layout,
                input,
            ));
            return true;
        }
        false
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
            inverse_view_projection: input.inverse_view_projection,
            previous_view_projection: params.previous_view_projection,
            camera_position: input.camera_position,
            forward: input.camera_forward,
            viewport_frame: [
                input.width,
                input.height,
                params.frame_index,
                params.frame_seed,
            ],
            path_settings: [
                input.reflections,
                input.samples,
                u32::from(params.camera_moved),
                u32::from(geometry_needed),
            ],
            path_parameters: [
                input.history_cap as f32,
                input.converge_blend_start as f32,
                input.converge_blend_span as f32,
                input.tone_map_peak,
            ],
            row_bounds: [chunk.rows.start, count, worker_rows.start, worker_count],
        };
        self.queue
            .write_buffer(&buffers.camera, 0, bytemuck::bytes_of(&camera_uniform));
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
    fn chunk_duration(&self) -> Option<Duration> {
        self.frame_chunk_times.iter().copied().min()
    }

    /// 非阻塞地推进设备状态，让提交完成回调得到执行。
    fn poll_progress(&self) {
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
    fn retire_completed(&mut self, present: &PresentTarget) {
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
        self.last_load = Some((u32::try_from(frame.rows.len()).unwrap_or(0), elapsed));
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
            &buffers.display[parity],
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

    /// 丢弃在飞提交记录；设备换场景或行分工变化时调用。
    ///
    /// 每帧带着自己的完成标记，旧提交稍后到达的回调只会置位已经丢弃的标记。
    fn clear_inflight(&mut self) {
        self.inflight.clear();
        self.chunks_in_flight.clear();
        self.upload = None;
        self.staging = None;
        self.completed_frame = None;
        self.pending_load = None;
    }
}

fn create_trace_buffers(
    device: &Device,
    layout: &BindGroupLayout,
    input: &TraceInput,
) -> TraceBuffers {
    let pixel_count = (input.width as usize)
        .checked_mul(input.height as usize)
        .expect("路径追踪像素数量溢出");
    let pixel_buffer_size = u64::try_from(
        pixel_count
            .checked_mul(std::mem::size_of::<[f32; 4]>())
            .expect("路径追踪像素缓冲区大小溢出"),
    )
    .expect("路径追踪像素缓冲区大小溢出");
    // 历史缓冲在 frame 0 会被逐像素完全重写，且在此之前从不读取，
    // 因此无需在 CPU 上填充零再上传，直接创建未初始化缓冲。
    let pixels: [Arc<Buffer>; 2] = std::array::from_fn(|index| {
        Arc::new(device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(if index == 0 {
                "path tracing history A"
            } else {
                "path tracing history B"
            }),
            size: pixel_buffer_size,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }))
    });
    let positions: [Arc<Buffer>; 2] = std::array::from_fn(|index| {
        Arc::new(device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(if index == 0 {
                "path tracing positions A"
            } else {
                "path tracing positions B"
            }),
            size: pixel_buffer_size,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }))
    });
    let guides: [Arc<Buffer>; 2] = std::array::from_fn(|index| {
        Arc::new(device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(if index == 0 {
                "path tracing guides A"
            } else {
                "path tracing guides B"
            }),
            size: pixel_buffer_size,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }))
    });
    let exact = Arc::new(device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("path tracing exact accumulation"),
        size: pixel_buffer_size,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    }));
    let display: [Arc<Buffer>; 2] = std::array::from_fn(|index| {
        Arc::new(device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(if index == 0 {
                "path tracing display A"
            } else {
                "path tracing display B"
            }),
            size: pixel_buffer_size,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        }))
    });
    let fallback_triangle;
    let triangles: &[TraceTriangle] = if input.triangles.is_empty() {
        fallback_triangle = TraceTriangle::zeroed();
        std::slice::from_ref(&fallback_triangle)
    } else {
        input.triangles.as_ref()
    };
    let triangle_buffer = profile_scope!("trace.upload_triangles", {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("path tracing triangles"),
            contents: bytemuck::cast_slice(triangles),
            usage: BufferUsages::STORAGE,
        })
    });
    let fallback_material;
    let materials: &[TraceMaterial] = if input.materials.is_empty() {
        fallback_material = TraceMaterial::zeroed();
        std::slice::from_ref(&fallback_material)
    } else {
        input.materials.as_ref()
    };
    let material_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("path tracing materials"),
        contents: bytemuck::cast_slice(materials),
        usage: BufferUsages::STORAGE,
    });
    let fallback_texture_info = TraceTextureInfo::zeroed();
    let texture_infos: &[TraceTextureInfo] = if input.textures.infos.is_empty() {
        std::slice::from_ref(&fallback_texture_info)
    } else {
        &input.textures.infos
    };
    let texture_info_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("path tracing texture metadata"),
        contents: bytemuck::cast_slice(texture_infos),
        usage: BufferUsages::STORAGE,
    });
    let fallback_pixels = [0_u32];
    let texture_pixels: &[u32] = if input.textures.pixels.is_empty() {
        &fallback_pixels
    } else {
        &input.textures.pixels
    };
    let texture_pixel_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("path tracing texture pixels"),
        contents: bytemuck::cast_slice(texture_pixels),
        usage: BufferUsages::STORAGE,
    });
    let fallback_weights = [0.0_f32; 2];
    let texture_weights: &[f32] = if input.textures.weights.is_empty() {
        &fallback_weights
    } else {
        &input.textures.weights
    };
    let texture_weight_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("path tracing texture weights"),
        contents: bytemuck::cast_slice(texture_weights),
        usage: BufferUsages::STORAGE,
    });
    let mut node_data = profile_scope!("trace.flatten_bvh", { trace_nodes(&input.bvh) });
    if node_data.is_empty() {
        node_data.push(TraceNode {
            minimum: [0.0; 4],
            maximum: [0.0; 4],
            indices: [u32::MAX, 0, 0, 0],
        });
    }
    let node_count = u32::try_from(node_data.len()).expect("BVH 节点数量超过 u32::MAX");
    let node_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("path tracing bvh nodes"),
        contents: bytemuck::cast_slice(&node_data),
        usage: BufferUsages::STORAGE,
    });
    let fallback_reference = [0_u32];
    let reference_data: &[u32] = if input.bvh.references().is_empty() {
        &fallback_reference
    } else {
        input.bvh.references()
    };
    let reference_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("path tracing bvh references"),
        contents: bytemuck::cast_slice(reference_data),
        usage: BufferUsages::STORAGE,
    });
    let camera = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("path tracing camera"),
        contents: bytemuck::bytes_of(&CameraUniform {
            inverse_view_projection: input.inverse_view_projection,
            previous_view_projection: input.view_projection,
            camera_position: input.camera_position,
            forward: input.camera_forward,
            viewport_frame: [input.width, input.height, 0, 0],
            path_settings: [input.reflections, input.samples, 0, 0],
            path_parameters: [
                input.history_cap as f32,
                input.converge_blend_start as f32,
                input.converge_blend_span as f32,
                input.tone_map_peak,
            ],
            row_bounds: [0, input.height, 0, input.height],
        }),
        usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
    });
    let angular_radius = f64::from(input.light.angular_radius());
    let one_minus_cosine = 1.0 - angular_radius.cos();
    let light = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("global sun"),
        contents: bytemuck::bytes_of(&LightUniform {
            direction: input.light.center().extend(0.0).to_array(),
            radiance: Vec3::from_array(input.light.radiance)
                .extend(0.0)
                .to_array(),
            sun: [
                one_minus_cosine as f32,
                (2.0 * (angular_radius * 0.5).sin()) as f32,
                (std::f64::consts::TAU * one_minus_cosine) as f32,
                0.0,
            ],
            counts: [
                node_count,
                u32::try_from(input.triangles.len()).expect("三角形数量超过 u32::MAX"),
                0,
                0,
            ],
        }),
        usage: BufferUsages::UNIFORM,
    });
    let bind_groups = std::array::from_fn(|parity| {
        std::array::from_fn(|read_index: usize| {
            let write_index = 1 - read_index;
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("path tracing history"),
                layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: camera.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: pixels[read_index].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: pixels[write_index].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: triangle_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: light.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: positions[read_index].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: positions[write_index].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: node_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: reference_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: material_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 10,
                        resource: texture_info_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 11,
                        resource: texture_pixel_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 12,
                        resource: texture_weight_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 13,
                        resource: guides[read_index].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 14,
                        resource: guides[write_index].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 15,
                        resource: exact.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 16,
                        resource: display[parity].as_entire_binding(),
                    },
                ],
            })
        })
    });
    TraceBuffers {
        camera,
        display,
        bind_groups,
        scene_key: input.scene_key(),
        width: input.width,
    }
}

#[cfg(test)]
mod tests {
    use std::{
        sync::{Arc, atomic::AtomicBool},
        time::{Duration, Instant},
    };

    use glam::{Mat4, Vec3};

    use super::{
        GuideFrames, InflightSubmissions, MAX_CHUNKS, MAX_QUEUE_HORIZON, MIN_QUEUE_HORIZON, Pacing,
        WorkerFrame, chunks_for, completed_frame, split_rows,
    };
    use crate::{
        guides::{FrameCamera, GuideFrame, GuideSegment},
        scene::gaussian_normalization,
    };

    fn validate_wgsl(source: &str) {
        let module = naga::front::wgsl::parse_str(source).expect("WGSL source should parse");
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("WGSL module should validate");
    }

    /// 只要还有设备没算完同一帧就不能发布，进度不齐时取最慢的那个。
    #[test]
    fn publishing_waits_for_every_device_to_finish_the_same_frame() {
        assert_eq!(
            completed_frame(&[true, true], &[Some(7), Some(7)]),
            Some(7),
            "全部完成同一帧时发布该帧"
        );
        assert_eq!(
            completed_frame(&[true, true], &[Some(8), Some(7)]),
            Some(7),
            "进度不一致时退到最慢的设备"
        );
        assert_eq!(
            completed_frame(&[true, true], &[Some(7), None]),
            None,
            "有设备还没完成任何帧时不发布"
        );
        assert_eq!(
            completed_frame(&[true, false], &[Some(7), None]),
            Some(7),
            "不参与本帧的设备不阻塞发布"
        );
        assert_eq!(
            completed_frame(&[false, false], &[None, None]),
            None,
            "没有任何设备参与时不发布"
        );
    }

    #[test]
    fn inflight_submissions_retire_in_submission_order() {
        let frame = |frame_index| WorkerFrame {
            frame_index,
            rows: 0..1,
            done: Arc::new(AtomicBool::new(true)),
            submitted_at: Instant::now(),
            chunks: 1,
        };
        let mut inflight = InflightSubmissions::default();
        assert_eq!(inflight.front().map(|frame| frame.frame_index), None);
        inflight.push(frame(0));
        inflight.push(frame(1));
        assert_eq!(inflight.len(), 2);
        assert_eq!(inflight.front().map(|frame| frame.frame_index), Some(0));
        assert_eq!(inflight.pop_front().map(|frame| frame.frame_index), Some(0));
        assert_eq!(inflight.pop_front().map(|frame| frame.frame_index), Some(1));
        assert_eq!(inflight.front().map(|frame| frame.frame_index), None);
    }

    const CHUNK_TARGET: Duration = Duration::from_millis(5);

    /// 分块数让单块耗时落在目标上，并且每帧最多改变一倍。
    #[test]
    fn chunk_count_follows_measured_chunk_time() {
        assert_eq!(
            chunks_for(None, None, CHUNK_TARGET),
            1,
            "首次提交先整帧跑一遍"
        );
        assert_eq!(
            chunks_for(Some(13), None, CHUNK_TARGET),
            13,
            "还没有块级样本时沿用上一帧的块数"
        );
        assert_eq!(
            chunks_for(Some(13), Some(CHUNK_TARGET), CHUNK_TARGET),
            13,
            "正好命中目标时保持不变"
        );
        assert_eq!(
            chunks_for(Some(4), Some(CHUNK_TARGET * 13), CHUNK_TARGET),
            8,
            "单块远超目标时这一帧最多翻倍"
        );
        assert_eq!(
            chunks_for(Some(8), Some(CHUNK_TARGET / 4), CHUNK_TARGET),
            4,
            "单块远低于目标时这一帧最多减半"
        );
        assert_eq!(
            chunks_for(Some(64), Some(Duration::from_micros(50)), CHUNK_TARGET),
            32,
            "压缩到一块之前逐帧减半，不会一次跳到底"
        );
        assert_eq!(
            chunks_for(Some(1), Some(Duration::from_secs(60)), CHUNK_TARGET),
            2,
            "极慢的帧也只会翻倍，不会一次跳到上限"
        );
        assert_eq!(
            chunks_for(Some(u32::MAX / 2), Some(CHUNK_TARGET), CHUNK_TARGET),
            MAX_CHUNKS,
            "块数不会越过上限"
        );
        assert_eq!(
            chunks_for(Some(8), Some(CHUNK_TARGET), Duration::ZERO),
            8,
            "目标为零时保持不变，不做除零"
        );
    }

    /// 采样稳定时块数逐帧收敛到"总开销 ÷ 目标"，并停在目标附近。
    #[test]
    fn chunk_count_settles_on_the_target() {
        // 每帧的真实开销 = 块数 × 单块耗时，单块耗时里含固定的每块开销。
        let overhead = Duration::from_millis(1);
        let work = Duration::from_millis(20);
        let mut chunks = 64_u32;
        for _ in 0..12 {
            let per_chunk = work / chunks + overhead;
            chunks = chunks_for(Some(chunks), Some(per_chunk), CHUNK_TARGET);
        }
        let per_chunk = work / chunks + overhead;
        assert!(
            per_chunk >= CHUNK_TARGET / 2 && per_chunk <= CHUNK_TARGET * 3 / 2,
            "收敛后单块耗时 {per_chunk:?} 应贴近目标 {CHUNK_TARGET:?}（块数 {chunks}）"
        );
    }

    /// 提交节奏跟着显示器刷新率走：排队上限与目标块时长都随周期缩放并夹在范围内。
    #[test]
    fn pacing_follows_the_display_refresh_period() {
        let at_60hz = Pacing::for_present_interval(Duration::from_micros(16_667));
        assert!(
            (at_60hz.horizon.as_secs_f64() - 0.013_333).abs() < 1e-4,
            "60 Hz 的排队上限是周期的 80%：{:?}",
            at_60hz.horizon
        );

        let at_144hz = Pacing::for_present_interval(Duration::from_micros(6_944));
        assert_eq!(at_144hz.horizon, MIN_QUEUE_HORIZON, "高刷走排队下限");

        let at_30hz = Pacing::for_present_interval(Duration::from_micros(33_333));
        assert_eq!(at_30hz.horizon, MAX_QUEUE_HORIZON, "低刷走排队上限");

        for interval in [
            Duration::from_micros(6_944),
            Duration::from_micros(16_667),
            Duration::from_micros(33_333),
        ] {
            let pacing = Pacing::for_present_interval(interval);
            assert!(
                pacing.chunk <= pacing.horizon,
                "单块不能超过整个排队上限：{:?}",
                pacing.chunk
            );
        }
    }

    /// 在飞块数按排队上限与实测单块耗时算：块短多排、块长少排，且始终夹在上下限之间。
    #[test]
    fn in_flight_chunks_follow_the_queue_horizon() {
        let pacing = Pacing::for_present_interval(Duration::from_micros(16_667));
        assert_eq!(
            pacing.depth(Duration::from_micros(4750)),
            3,
            "4.75 ms 的块在 13.3 ms 的排队上限里排三块"
        );
        assert_eq!(
            pacing.depth(Duration::from_millis(8)),
            2,
            "块很长时只排两块"
        );
        assert_eq!(
            pacing.depth(Duration::from_millis(1)),
            8,
            "块很短时多排几块，但不超过上限"
        );
        assert_eq!(
            pacing.depth(Duration::from_secs(1)),
            2,
            "测到荒唐的长块时也不能少于两块"
        );
    }

    /// 分块必须首尾相接、恰好覆盖整段，空范围也要产生一块（呈现设备没分到行时仍要提交）。
    #[test]
    fn split_rows_covers_the_range_without_gaps() {
        let chunks = split_rows(&(100..340), 7);
        assert_eq!(chunks.len(), 7);
        assert_eq!(chunks[0].start, 100);
        assert_eq!(chunks[6].end, 340);
        for pair in chunks.windows(2) {
            assert_eq!(pair[0].end, pair[1].start, "相邻块必须相接");
        }
        assert!(chunks.iter().all(|chunk| !chunk.is_empty()));

        let single = split_rows(&(100..340), 1);
        assert_eq!(single, vec![100..340]);

        let empty = split_rows(&(0..0), 9);
        assert_eq!(empty, vec![0..0], "空范围只产生一块空块");
    }

    /// 块数不能超过行数，否则会切出空块。
    #[test]
    fn split_rows_never_exceeds_one_chunk_per_row() {
        let chunks = split_rows(&(10..13), MAX_CHUNKS);
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks, vec![10..11, 11..12, 12..13]);
    }

    fn guide_frame(marker: f32) -> Arc<GuideFrame> {
        Arc::new(GuideFrame {
            segments: Arc::from([GuideSegment {
                start: Vec3::new(marker, 0.0, 0.0),
                end: Vec3::new(marker, 1.0, 0.0),
                color: [1.0; 3],
                width: 2.0,
                always_on_top: false,
            }]),
            camera: FrameCamera {
                view_projection: Mat4::IDENTITY,
                view: Mat4::IDENTITY,
                position: Vec3::new(marker, 0.0, 0.0),
                direction: Vec3::NEG_Z,
                pixels_per_world: 100.0,
            },
        })
    }

    /// 覆盖层跟着已发布的那一帧走：帧 `N` 的快照按 `N % 2` 存放，
    /// 只会在 `N + 2` 提交时被覆盖。
    #[test]
    fn guide_snapshots_follow_the_published_frame_parity() {
        let mut frames = GuideFrames::default();
        assert!(frames.published(0).is_none());

        frames.submit(0, guide_frame(0.0));
        frames.submit(1, guide_frame(1.0));
        assert_eq!(frames.published(0).unwrap().segments[0].start.x, 0.0);
        assert_eq!(frames.published(1).unwrap().segments[0].start.x, 1.0);
        assert_eq!(frames.published(0).unwrap().camera.position.x, 0.0);
        assert_eq!(frames.published(1).unwrap().camera.position.x, 1.0);

        frames.submit(2, guide_frame(2.0));
        assert_eq!(frames.published(2).unwrap().segments[0].start.x, 2.0);
        assert_eq!(frames.published(2).unwrap().camera.position.x, 2.0);

        frames.clear();
        assert!(frames.published(0).is_none());
    }

    #[test]
    fn path_tracing_compute_shader_is_valid() {
        validate_wgsl(include_str!("path_trace.wgsl"));
    }

    /// 用细网格独立积分 `∫ weight · q dω`，验证中心在法线方向的高斯反射能量收敛到 1。
    fn gaussian_energy(sigma_theta: f32, sigma_phi: f32) -> f32 {
        let gaussian = |value: f32, sigma: f32| (-value * value / (2.0 * sigma * sigma)).exp();
        let wrap = |angle: f32| {
            (angle + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI
        };
        const STEPS: usize = 1024;
        let dtheta = std::f32::consts::FRAC_PI_2 / STEPS as f32;
        let dphi = std::f32::consts::TAU / STEPS as f32;
        let mut n_phi = 0.0_f32;
        for j in 0..STEPS {
            let phi = (j as f32 + 0.5) * dphi;
            n_phi += gaussian(wrap(phi), sigma_phi) * dphi;
        }
        let (mut n_theta, mut z) = (0.0_f32, 0.0_f32);
        for i in 0..STEPS {
            let theta = (i as f32 + 0.5) * dtheta;
            let gt = gaussian(theta, sigma_theta);
            n_theta += gt * dtheta;
            for j in 0..STEPS {
                let phi = (j as f32 + 0.5) * dphi;
                let gp = gaussian(wrap(phi), sigma_phi);
                z += gt * gp * theta.cos() * theta.sin() * dtheta * dphi;
            }
        }
        gaussian_normalization(sigma_theta, sigma_phi).0 * z / (n_theta * n_phi)
    }

    #[test]
    fn gaussian_reflection_is_energy_conserving() {
        for (sigma_theta, sigma_phi) in [(0.3, 0.4), (0.6, 0.5), (0.2, 0.3), (1.2, 2.0)] {
            let energy = gaussian_energy(sigma_theta, sigma_phi);
            assert!((energy - 1.0).abs() < 1e-2, "高斯反射能量 {energy} 偏离 1");
        }
    }

    /// 参数图单个通道的能量：`∫ factor/norm · g · cosθ sinθ dω = 1`（再乘反射强度）。
    fn mapped_channel_energy(sigma_theta: f32, sigma_phi: f32, reflectance: f32) -> f32 {
        let (factor, norm) = gaussian_normalization(sigma_theta, sigma_phi);
        let gaussian = |value: f32, sigma: f32| (-value * value / (2.0 * sigma * sigma)).exp();
        let wrap = |angle: f32| {
            (angle + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI
        };
        const STEPS: usize = 1024;
        let dtheta = std::f32::consts::FRAC_PI_2 / STEPS as f32;
        let dphi = std::f32::consts::TAU / STEPS as f32;
        let mut integral = 0.0_f32;
        for i in 0..STEPS {
            let theta = (i as f32 + 0.5) * dtheta;
            let gt = gaussian(theta, sigma_theta);
            for j in 0..STEPS {
                let phi = (j as f32 + 0.5) * dphi;
                let gp = gaussian(wrap(phi), sigma_phi);
                integral += gt * gp * theta.cos() * theta.sin() * dtheta * dphi;
            }
        }
        reflectance * factor * integral / norm
    }

    #[test]
    fn mapped_reflection_channels_are_energy_conserving() {
        for (sigma_theta, sigma_phi, reflectance) in [
            (0.3, 0.4, 0.2),
            (0.6, 0.5, 0.4),
            (0.25, 0.8, 0.6),
            (1.2, 2.0, 1.0),
        ] {
            let energy = mapped_channel_energy(sigma_theta, sigma_phi, reflectance);
            assert!(
                (energy - reflectance).abs() < 1e-2,
                "参数图通道能量 {energy} 偏离 {reflectance}"
            );
        }
    }

    /// 围绕 `center` 正交的一组坐标轴：`(切线、副切线)`。
    fn disk_basis(center: Vec3) -> (Vec3, Vec3) {
        let helper = if center.y.abs() < 0.999 {
            Vec3::X
        } else {
            Vec3::Y
        };
        let tangent = center.cross(helper).normalize();
        (tangent, center.cross(tangent))
    }

    /// 与 `path_trace.wgsl` 的 `sun_direction` 一致：在角半径 `alpha`、中心 `center` 的盘内
    /// 按立体角均匀取一个方向，`sample` 的两个分量都在 `[0, 1)`。
    fn sun_disk_direction(center: Vec3, one_minus_cosine: f32, sample: [f32; 2]) -> Vec3 {
        let offset = sample[0] * one_minus_cosine;
        let cosine = 1.0 - offset;
        let sine = (offset * (2.0 - offset)).sqrt();
        let (tangent, bitangent) = disk_basis(center);
        let angle = std::f32::consts::TAU * sample[1];
        (center * cosine + tangent * (sine * angle.cos()) + bitangent * (sine * angle.sin()))
            .normalize()
    }

    /// 与 `path_trace.wgsl` 的 `reflection_density` 一致的高斯反射分布值：镜像方向为 `+Z`，
    /// 极角从 `+Z` 量起、方位角在 `XY` 平面内量起。
    fn gaussian_reflection_density(
        sigma: [f32; 2],
        normalization: (f32, f32),
        incident: Vec3,
    ) -> f32 {
        let (factor, norm) = normalization;
        let gaussian = |value: f32, sigma: f32| (-value * value / (2.0 * sigma * sigma)).exp();
        let theta = incident.z.clamp(-1.0, 1.0).acos();
        let phi = incident.y.atan2(incident.x).abs();
        let wrapped = phi.min(std::f32::consts::TAU - phi);
        gaussian(theta, sigma[0]) * gaussian(wrapped, sigma[1]) * factor / norm
    }

    /// 直接在角半径 `alpha` 的盘上积分 `∫ f · cosθ dω`，作为单样本估计的对照。
    fn sun_disk_integral(
        sigma: [f32; 2],
        normalization: (f32, f32),
        center: Vec3,
        alpha: f32,
    ) -> f32 {
        const RADIAL_STEPS: usize = 256;
        const ANGULAR_STEPS: usize = 512;
        let (tangent, bitangent) = disk_basis(center);
        let radial_step = alpha / RADIAL_STEPS as f32;
        let angular_step = std::f32::consts::TAU / ANGULAR_STEPS as f32;
        let mut total = 0.0;
        for radial in 0..RADIAL_STEPS {
            let distance = (radial as f32 + 0.5) * radial_step;
            let (sin_distance, cos_distance) = distance.sin_cos();
            for angular in 0..ANGULAR_STEPS {
                let angle = (angular as f32 + 0.5) * angular_step;
                let incident = (center * cos_distance
                    + tangent * (sin_distance * angle.cos())
                    + bitangent * (sin_distance * angle.sin()))
                .normalize();
                total += gaussian_reflection_density(sigma, normalization, incident)
                    * incident.z.max(0.0)
                    * sin_distance;
            }
        }
        total * radial_step * angular_step
    }

    /// 与 `path_trace.wgsl` 的 `sun_contribution` 一致的单样本估计在盘上的均值。
    fn sun_disk_estimate(
        sigma: [f32; 2],
        normalization: (f32, f32),
        center: Vec3,
        one_minus_cosine: f32,
    ) -> f32 {
        const RADIAL_STEPS: usize = 192;
        const ANGULAR_STEPS: usize = 384;
        let solid_angle = std::f32::consts::TAU * one_minus_cosine;
        let mut total = 0.0;
        for radial in 0..RADIAL_STEPS {
            for angular in 0..ANGULAR_STEPS {
                let sample = [
                    (radial as f32 + 0.5) / RADIAL_STEPS as f32,
                    (angular as f32 + 0.5) / ANGULAR_STEPS as f32,
                ];
                let incident = sun_disk_direction(center, one_minus_cosine, sample);
                total += gaussian_reflection_density(sigma, normalization, incident)
                    * incident.z.max(0.0);
            }
        }
        total * solid_angle / (RADIAL_STEPS * ANGULAR_STEPS) as f32
    }

    #[test]
    fn sun_disk_samples_integrate_the_reflection_distribution() {
        for sigma in [[0.05, 0.05], [0.1, 0.25], [0.4, 0.3]] {
            let normalization = gaussian_normalization(sigma[0], sigma[1]);
            for alpha in [0.005_f32, 0.05] {
                let one_minus_cosine = (1.0 - f64::from(alpha).cos()) as f32;
                // 盘心分别落在波瓣中心、波瓣边缘与波瓣之外，都按较宽的那一方取值。
                let scale = alpha.max(sigma[0]);
                for offset in [0.0_f32, 0.5, 1.5] {
                    let center = Vec3::new((offset * scale).sin(), 0.0, (offset * scale).cos());
                    let expected = sun_disk_integral(sigma, normalization, center, alpha);
                    let estimated =
                        sun_disk_estimate(sigma, normalization, center, one_minus_cosine);
                    assert!(expected > 0.0);
                    assert!(
                        (estimated - expected).abs() < 0.02 * expected,
                        "σ {sigma:?}、角半径 {alpha}、偏移 {offset} 的太阳盘积分 \
                         {estimated} 偏离 {expected}"
                    );
                }
            }
        }
    }
}
