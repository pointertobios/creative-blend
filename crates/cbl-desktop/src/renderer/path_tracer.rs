use std::{
    sync::{Arc, RwLock},
    time::Instant,
};

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec2, Vec3};
use wgpu::{
    Backend, BindGroup, BindGroupLayout, BindGroupLayoutEntry, BindingType, Buffer,
    BufferBindingType, BufferUsages, ComputePipeline, ComputePipelineDescriptor, Device,
    PipelineCompilationOptions, PipelineLayoutDescriptor, PollType, Queue, ShaderModuleDescriptor,
    ShaderSource, ShaderStages, SubmissionIndex, util::DeviceExt,
};

use crate::{
    profile::profile_scope,
    world::{DirectionalLight, NodeKind, Sbvh, Texture},
};

use super::gpu_timer::GpuProfiler;

const WORKGROUP_SIZE: u32 = 8;

/// 每条采样路径允许的最小反射次数；1 次即主射线命中后直接采样光源。
pub(crate) const MIN_REFLECTIONS: u32 = 1;
/// 每条采样路径允许的最大反射次数。
pub(crate) const MAX_REFLECTIONS: u32 = 32;

/// 每像素每帧的最小采样次数。
pub(crate) const MIN_SAMPLES: u32 = 1;
/// 每像素每帧的最大采样次数。
pub(crate) const MAX_SAMPLES: u32 = 256;
/// 每像素每帧的默认采样次数。
pub(crate) const DEFAULT_SAMPLES: u32 = 32;

/// 每像素历史样本数上限的下限：0 表示完全丢弃历史，只用当前帧采样。
pub(crate) const MIN_HISTORY_CAP: u32 = 0;
/// 每像素历史样本数上限的最大值。
pub(crate) const MAX_HISTORY_CAP: u32 = 8192;
/// 每像素历史样本数上限的默认值。
pub(crate) const DEFAULT_HISTORY_CAP: u32 = 256;

fn clamp_history_cap(value: u32) -> u32 {
    value.clamp(MIN_HISTORY_CAP, MAX_HISTORY_CAP)
}

/// EMA 与精确累积交叉淡入的起止样本数取值范围下限/上限。
pub(crate) const MIN_CONVERGE_BLEND: u32 = 0;
pub(crate) const MIN_CONVERGE_BLEND_SPAN: u32 = 1;
pub(crate) const MAX_CONVERGE_BLEND: u32 = 8192;
/// 交叉淡入起点（精确累积样本数）的默认值：与默认 `history cap + 2×samples` 一致。
pub(crate) const DEFAULT_CONVERGE_BLEND_START: u32 = 320;
/// 交叉淡入跨度（样本数）的默认值。
pub(crate) const DEFAULT_CONVERGE_BLEND_SPAN: u32 = 320;

fn clamp_converge_blend_start(value: u32) -> u32 {
    value.clamp(MIN_CONVERGE_BLEND, MAX_CONVERGE_BLEND)
}

fn clamp_converge_blend_span(value: u32) -> u32 {
    value.clamp(MIN_CONVERGE_BLEND_SPAN, MAX_CONVERGE_BLEND)
}

/// 法线来源的 GPU 编码，与 WGSL 中的常量一致。
pub(crate) const NORMAL_MODE_FLAT: u32 = 0;
pub(crate) const NORMAL_MODE_VERTEX_SMOOTH: u32 = 1;
pub(crate) const NORMAL_MODE_VERTEX_FLAT: u32 = 2;
pub(crate) const NORMAL_MODE_MAP: u32 = 3;

/// 反射类型的 GPU 编码，与 WGSL 中的常量一致。
pub(crate) const REFLECTION_MODE_DIFFUSE: u32 = 0;
pub(crate) const REFLECTION_MODE_GAUSSIAN: u32 = 1;
pub(crate) const REFLECTION_MODE_SPECULAR: u32 = 2;
pub(crate) const REFLECTION_MODE_MAP: u32 = 3;

/// 未引用贴图时的索引。
pub(crate) const NO_TEXTURE: u32 = u32::MAX;

/// GPU 侧的三角形：`a` 与两条边给出几何；三个顶点法线与 uv 支持平滑插值与贴图；
/// `material` 指向材质缓冲。
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
#[repr(C)]
pub(crate) struct TraceTriangle {
    pub a: [f32; 4],
    pub edge1: [f32; 4],
    pub edge2: [f32; 4],
    pub normal_a: [f32; 4],
    pub normal_b: [f32; 4],
    pub normal_c: [f32; 4],
    pub uv_a: [f32; 4],
    pub uv_b: [f32; 4],
    pub uv_c: [f32; 4],
    /// `x` 为材质索引，其余未使用。
    pub material: [u32; 4],
}

impl TraceTriangle {
    pub fn new(positions: [Vec3; 3], normals: [Vec3; 3], uvs: [Vec2; 3], material: u32) -> Self {
        let [a, b, c] = positions;
        let edge1 = b - a;
        let edge2 = c - a;
        Self {
            a: a.extend(0.0).to_array(),
            edge1: edge1.extend(0.0).to_array(),
            edge2: edge2.extend(0.0).to_array(),
            normal_a: normals[0].extend(0.0).to_array(),
            normal_b: normals[1].extend(0.0).to_array(),
            normal_c: normals[2].extend(0.0).to_array(),
            uv_a: [uvs[0].x, uvs[0].y, 0.0, 0.0],
            uv_b: [uvs[1].x, uvs[1].y, 0.0, 0.0],
            uv_c: [uvs[2].x, uvs[2].y, 0.0, 0.0],
            material: [material, 0, 0, 0],
        }
    }

    /// 还原三个顶点：`edge1`、`edge2` 存的是相对 `a` 的边。
    pub fn vertices(&self) -> [Vec3; 3] {
        let a = Vec3::new(self.a[0], self.a[1], self.a[2]);
        let edge1 = Vec3::new(self.edge1[0], self.edge1[1], self.edge1[2]);
        let edge2 = Vec3::new(self.edge2[0], self.edge2[1], self.edge2[2]);
        [a, a + edge1, a + edge2]
    }
}

/// GPU 侧的材质，与 WGSL 中的 `Material` 对齐。
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
#[repr(C)]
pub(crate) struct TraceMaterial {
    /// `x` 为法线来源，`y` 为法线贴图索引。
    pub normals: [u32; 4],
    /// `x` 为反射类型，`y` 为参数贴图索引。
    pub reflection: [u32; 4],
    /// 显式反射的 RGB 强度；参数贴图的标量强度放在 `x`。
    pub reflectance: [f32; 4],
    /// 高斯中心 θ、φ 与宽度 σθ、σφ（弧度）。
    pub gaussian: [f32; 4],
    /// 高斯采样的权重系数，参数贴图由贴图逐 texel 提供。
    pub weight_scale: [f32; 4],
}

/// GPU 侧的贴图元数据：`x` 为起始 texel 偏移，`y`、`z` 为宽高。
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
#[repr(C)]
pub(crate) struct TraceTextureInfo {
    pub extent: [u32; 4],
}

/// 所有内嵌贴图打包成的全局缓冲：像素是 RGBA8，权重是参数图逐 texel 的
/// `(factor, norm)` 对（交错排列，每个 texel 两个 `f32`）。
#[derive(Clone, Debug, Default)]
pub(crate) struct SceneTextures {
    pub infos: Vec<TraceTextureInfo>,
    pub pixels: Vec<u32>,
    pub weights: Vec<f32>,
}

impl SceneTextures {
    /// 追加一张法线贴图，返回其索引。
    pub fn push_normal_map(&mut self, texture: &Texture) -> u32 {
        let weights = vec![0.0; texture.texel_count() * 2];
        self.push(texture, &weights)
    }

    /// 追加一张高斯参数贴图，返回其索引。逐 texel 预计算 `(factor, norm)`。
    pub fn push_reflection_map(&mut self, texture: &Texture) -> u32 {
        let mut weights = Vec::with_capacity(texture.texel_count() * 2);
        for index in 0..texture.texel_count() {
            let sigma = texture.gaussian_sigmas(index);
            let (factor, norm) = gaussian_normalization(sigma[0], sigma[1]);
            weights.push(factor);
            weights.push(norm);
        }
        self.push(texture, &weights)
    }

    fn push(&mut self, texture: &Texture, weights: &[f32]) -> u32 {
        let index = u32::try_from(self.infos.len()).expect("贴图数量超过 u32::MAX");
        let offset = u32::try_from(self.pixels.len()).expect("贴图像素数量超过 u32::MAX");
        self.infos.push(TraceTextureInfo {
            extent: [
                offset,
                texture.width.max(1),
                texture.height.max(1),
                0,
            ],
        });
        let texels = texture.texel_count();
        let mut packed = Vec::with_capacity(texels);
        packed.extend(
            texture
                .pixels
                .as_chunks::<4>()
                .0
                .iter()
                .take(texels)
                .map(|pixel| u32::from_le_bytes(*pixel)),
        );
        packed.resize(texels, 0);
        self.pixels.extend(packed);
        let mut weight_data = weights.to_vec();
        weight_data.resize(texels * 2, 0.0);
        self.weights.extend(weight_data);
        index
    }
}

impl Texture {
    fn texel_count(&self) -> usize {
        (self.width as usize)
            .saturating_mul(self.height as usize)
            .max(1)
    }

    /// 解码某个 texel 为高斯宽度 `[σθ, σφ]`：红通道按 `π/2`、绿通道按 `π` 归一化。
    fn gaussian_sigmas(&self, index: usize) -> [f32; 2] {
        let pixel = self
            .pixels
            .get(index * 4..index * 4 + 4)
            .unwrap_or(&[0, 0, 0, 0]);
        [
            pixel[0] as f32 / 255.0 * std::f32::consts::FRAC_PI_2,
            pixel[1] as f32 / 255.0 * std::f32::consts::PI,
        ]
    }
}

/// 高斯反射的归一化常数，θ 以波瓣轴（高斯反射为理想镜面出射方向）为 0。
///
/// 返回 `(factor, norm)`：
/// - `norm = Nθ · Nφ`，其中 `Nθ = ∫_0^{π/2} gθ dθ`、`Nφ = ∫_0^{2π} gφ dφ`；
/// - `factor = norm / Z`，`Z = ∫ gθ gφ cosθ sinθ dθ dφ = Kθ · Nφ`，
///   即 `factor = Nθ / Kθ`。
///
/// 反射函数为 `f = reflectance · g / Z`，方向密度正比于 `g`。
pub(crate) fn gaussian_normalization(sigma_theta: f32, sigma_phi: f32) -> (f32, f32) {
    let sigma = sigma_theta.max(1.0e-4);
    let (n_theta, k_theta) = if sigma < 0.05 {
        // 窄峰解析近似：Nθ ≈ σ√(π/2)，Kθ ≈ σ²。
        (sigma * std::f32::consts::FRAC_PI_2.sqrt(), sigma * sigma)
    } else {
        let gaussian = |value: f32| (-value * value / (2.0 * sigma * sigma)).exp();
        const STEPS: usize = 512;
        let step = std::f32::consts::FRAC_PI_2 / STEPS as f32;
        let (mut n_theta, mut k_theta) = (0.0_f32, 0.0_f32);
        for index in 0..STEPS {
            let theta = (index as f32 + 0.5) * step;
            let value = gaussian(theta);
            n_theta += value * step;
            k_theta += value * theta.cos() * theta.sin() * step;
        }
        (n_theta, k_theta)
    };
    let sigma_phi = sigma_phi.max(1.0e-4);
    let n_phi = if sigma_phi < 0.05 {
        sigma_phi * std::f32::consts::TAU.sqrt()
    } else {
        let gaussian = |phi: f32| {
            let wrapped = phi.min(std::f32::consts::TAU - phi);
            (-wrapped * wrapped / (2.0 * sigma_phi * sigma_phi)).exp()
        };
        const STEPS: usize = 512;
        let step = std::f32::consts::TAU / STEPS as f32;
        (0..STEPS)
            .map(|index| gaussian((index as f32 + 0.5) * step) * step)
            .sum::<f32>()
    };
    let norm = n_theta * n_phi;
    if k_theta <= 1.0e-9 || norm <= 1.0e-12 {
        (0.0, norm)
    } else {
        (n_theta / k_theta, norm)
    }
}

#[derive(Clone)]
struct TraceInput {
    width: u32,
    height: u32,
    world_revision: u64,
    view_projection: [[f32; 4]; 4],
    inverse_view_projection: [[f32; 4]; 4],
    camera_position: [f32; 4],
    triangles: Arc<[TraceTriangle]>,
    materials: Arc<[TraceMaterial]>,
    textures: Arc<SceneTextures>,
    bvh: Arc<Sbvh>,
    light: DirectionalLight,
    reflections: u32,
    samples: u32,
    history_cap: u32,
    converge_blend_start: u32,
    converge_blend_span: u32,
}

impl TraceInput {
    /// 决定历史累积能否复用的场景标识：只有分辨率、几何、光源或反射次数变化时才重建。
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
    light: DirectionalLight,
    reflections: u32,
}

/// 一个 tick 交给路径追踪的不可变场景快照：分辨率、相机、几何、S-BVH、光源与参数。
pub(crate) struct TraceFrame {
    pub width: u32,
    pub height: u32,
    pub world_revision: u64,
    pub view_projection: Mat4,
    pub camera_position: Vec3,
    pub triangles: Arc<[TraceTriangle]>,
    pub materials: Arc<[TraceMaterial]>,
    pub textures: Arc<SceneTextures>,
    pub bvh: Arc<Sbvh>,
    pub light: DirectionalLight,
    pub settings: PathTracingSettings,
}

/// 路径追踪菜单可调参数：反射次数、每像素采样次数、每像素历史样本上限，
/// 以及 EMA 与精确累积交叉淡入的起止样本数。
#[derive(Clone, Copy)]
pub(crate) struct PathTracingSettings {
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
    light: DirectionalLight,
    reflections: u32,
    samples: u32,
    history_cap: u32,
    converge_blend_start: u32,
    converge_blend_span: u32,
}

pub(crate) struct LatestFrame {
    pub pixels: Arc<Buffer>,
    pub spatial_frequency: Arc<Buffer>,
    pub width: u32,
    pub height: u32,
    pub fps: f32,
}

/// 在飞计算提交的 FIFO，最多保留两个。
///
/// 帧首用 [`Self::take_wait_target`] 取出需要等待的提交，提交后用 [`Self::push`] 入队，
/// 因此 GPU 上同时最多执行两帧：本帧的编码与提交能和上一帧的执行重叠，又不会无限排队。
struct InflightSubmissions<T> {
    slots: [Option<T>; 2],
}

impl<T> Default for InflightSubmissions<T> {
    fn default() -> Self {
        Self { slots: [None, None] }
    }
}

impl<T> InflightSubmissions<T> {
    fn push(&mut self, submission: Option<T>) {
        if submission.is_some() {
            self.slots[0] = self.slots[1].take();
            self.slots[1] = submission;
        }
    }

    /// 两帧都在飞时返回最旧的一个，其余情况返回 `None`（不必等待）。
    fn take_wait_target(&mut self) -> Option<T> {
        self.slots[0].take()
    }
}

/// 每帧把场景快照交给一个 tokio 任务；任务之间共享这些 GPU 资源。
///
/// 计算提交只等待最旧的一帧，因此同时最多两帧在 GPU 上在飞（见
/// [`PathTracer::wait_oldest_submission`]）：本帧的编码与提交与上一帧的执行重叠。
pub(crate) struct PathTracer {
    device: Arc<Device>,
    queue: Arc<Queue>,
    geometry_pipeline: ComputePipeline,
    spatial_pipeline: ComputePipeline,
    trace_pipeline: ComputePipeline,
    bind_group_layout: BindGroupLayout,
    gpu_profiler: GpuProfiler,
    buffers: Option<TraceBuffers>,
    input: Option<TraceInput>,
    read_index: usize,
    frame_index: u32,
    frame_seed: u32,
    previous_view_projection: [[f32; 4]; 4],
    /// 在飞的计算提交，最多两个。
    inflight: InflightSubmissions<SubmissionIndex>,
    /// 上一帧提交完成的时刻，用于计算渲染吞吐；`None` 表示还没有可用的采样。
    last_completion_at: Option<Instant>,
    /// 已提交的计算帧数，用于把冷启动计时与具体提交对齐。
    submitted: u64,
    /// 需要报告冷启动耗时的「提交编号、编码开始时刻」。
    first_frame_probe: Option<(u64, Instant)>,
    smoothed_fps: f32,
    last_key: Option<TraceKey>,
}

impl PathTracer {
    pub fn new(device: Arc<Device>, queue: Arc<Queue>, backend: Backend) -> Self {
        let shader = profile_scope!("path_tracer.init.shader", {
            device.create_shader_module(ShaderModuleDescriptor {
                label: Some("path tracing compute shader"),
                source: ShaderSource::Wgsl(include_str!("path_trace.wgsl").into()),
            })
        });
        let compute_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("path tracing"),
                entries: &[
                    uniform_entry(0),
                    storage_entry(1, true),
                    storage_entry(2, false),
                    storage_entry(3, true),
                    uniform_entry(4),
                    storage_entry(5, false),
                    storage_entry(6, true),
                    storage_entry(7, false),
                    storage_entry(8, true),
                    storage_entry(9, true),
                    storage_entry(10, true),
                    storage_entry(11, true),
                    storage_entry(12, true),
                    storage_entry(13, true),
                    storage_entry(14, true),
                    storage_entry(15, false),
                    storage_entry(16, false),
                    storage_entry(17, false),
                ],
            });
        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("path tracing"),
            bind_group_layouts: &[Some(&compute_bind_group_layout)],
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
        let geometry_pipeline = profile_scope!("path_tracer.init.geometry_pipeline", {
            create_pipeline("path tracing geometry", "geometry")
        });
        let spatial_pipeline = profile_scope!("path_tracer.init.spatial_pipeline", {
            create_pipeline("path tracing spatial frequency", "spatial")
        });
        let trace_pipeline = profile_scope!("path_tracer.init.trace_pipeline", {
            create_pipeline("path tracing", "trace")
        });
        let gpu_profiler = profile_scope!("path_tracer.init.gpu_profiler", {
            GpuProfiler::new(
                &device,
                &queue,
                &["gpu.trace.geometry", "gpu.trace.paths"],
                backend,
                "wgpu trace",
            )
        });

        Self {
            device,
            queue,
            geometry_pipeline,
            spatial_pipeline,
            trace_pipeline,
            bind_group_layout: compute_bind_group_layout,
            gpu_profiler,
            buffers: None,
            input: None,
            read_index: 0,
            frame_index: 0,
            frame_seed: random_frame_seed(),
            previous_view_projection: Mat4::IDENTITY.to_cols_array_2d(),
            inflight: InflightSubmissions::default(),
            last_completion_at: None,
            submitted: 0,
            first_frame_probe: None,
            smoothed_fps: 0.0,
            last_key: None,
        }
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
    viewport_frame: [u32; 4],
    path_settings: [u32; 4],
    path_parameters: [f32; 4],
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct LightUniform {
    direction: [f32; 4],
    radiance: [f32; 4],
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
    display: Arc<Buffer>,
    spatial_frequency: Arc<Buffer>,
    bind_groups: [BindGroup; 2],
    scene_key: SceneKey,
    width: u32,
    height: u32,
}

fn random_frame_seed() -> u32 {
    use std::hash::{BuildHasher, Hasher};

    std::collections::hash_map::RandomState::new()
        .build_hasher()
        .finish() as u32
}

impl PathTracer {
    /// 等待最旧的在飞计算提交完成，把在飞帧数限制为 2，使本帧的编码与提交能和上一帧的
    /// GPU 执行重叠；返回 `false` 表示等待失败，调用方应停止后续 tick。
    ///
    /// 跨帧共享的显存全部由同一队列按提交顺序访问（双缓冲的历史缓冲、单缓冲的
    /// `exact_accumulation`/`display`、每帧一次的相机 uniform 写入），因此等待只为节奏与
    /// 吞吐，不是显存安全的必要条件。
    fn wait_oldest_submission(&mut self) -> bool {
        let Some(previous) = self.inflight.take_wait_target() else {
            return true;
        };
        let poll_result = profile_scope!("trace.gpu_wait", {
            self.device.poll(PollType::Wait {
                submission_index: Some(previous),
                timeout: None,
            })
        });
        if let Err(error) = poll_result {
            log::error!("路径追踪计算提交失败：{error}");
            return false;
        }
        let now = Instant::now();
        let waited = self.submitted.saturating_sub(1);
        if let Some((probe, started)) = self.first_frame_probe
            && probe == waited
        {
            self.first_frame_probe = None;
            log::info!(
                "First path tracing sample completed in {:.2}s",
                now.duration_since(started).as_secs_f32()
            );
        }
        if let Some(previous_completion) = self.last_completion_at {
            let elapsed = now.duration_since(previous_completion).as_secs_f32();
            if elapsed > 0.0 {
                let current_fps = elapsed.recip();
                self.smoothed_fps = if self.smoothed_fps == 0.0 {
                    current_fps
                } else {
                    self.smoothed_fps * 0.8 + current_fps * 0.2
                };
            }
        }
        self.last_completion_at = Some(now);
        true
    }

    /// 渲染一个 tick 的帧：先等待最旧的在飞提交，再编码并提交本帧。返回 `false` 表示
    /// GPU 提交失败，调用方应停止后续 tick。
    pub fn render_frame(
        &mut self,
        frame: TraceFrame,
        latest_frame: &RwLock<Option<LatestFrame>>,
    ) -> bool {
        if !self.wait_oldest_submission() {
            return false;
        }
        let reflections = frame
            .settings
            .reflections
            .clamp(MIN_REFLECTIONS, MAX_REFLECTIONS);
        let samples = frame.settings.samples.clamp(MIN_SAMPLES, MAX_SAMPLES);
        let history_cap = clamp_history_cap(frame.settings.history_cap);
        let converge_blend_start =
            clamp_converge_blend_start(frame.settings.converge_blend_start);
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
        };
        if self.last_key != Some(key) {
            self.last_key = Some(key);
            log::info!(
                "Path tracing scene updated: {}x{}, {} triangles, {reflections} reflections, {samples} samples, {history_cap} history cap, blend {converge_blend_start}+{converge_blend_span} samples",
                frame.width,
                frame.height,
                frame.triangles.len(),
            );
            self.input = Some(TraceInput {
                width: frame.width,
                height: frame.height,
                world_revision: frame.world_revision,
                view_projection: frame.view_projection.to_cols_array_2d(),
                inverse_view_projection: frame.view_projection.inverse().to_cols_array_2d(),
                camera_position: frame.camera_position.extend(1.0).to_array(),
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
            });
        }
        let input = self.input.as_ref().expect("场景快照在 key 变化时写入");
        let scene_key = input.scene_key();
        if self
            .buffers
            .as_ref()
            .is_none_or(|buffers| buffers.scene_key != scene_key)
        {
            log::info!("Path tracing worker rebuilding scene buffers");
            self.buffers = Some(profile_scope!("trace.create_buffers", {
                create_trace_buffers(&self.device, &self.bind_group_layout, input)
            }));
            self.read_index = 0;
            self.frame_index = 0;
        }

        let read_index = self.read_index;
        let write_index = 1 - read_index;
        let frame_index = self.frame_index;
        let frame_seed = self.frame_seed;
        let camera_moved = input.view_projection != self.previous_view_projection;
        let geometry_needed = frame_index == 0 || camera_moved;
        let camera_uniform = CameraUniform {
            inverse_view_projection: input.inverse_view_projection,
            previous_view_projection: self.previous_view_projection,
            camera_position: input.camera_position,
            viewport_frame: [input.width, input.height, frame_index, frame_seed],
            path_settings: [
                input.reflections,
                input.samples,
                u32::from(camera_moved),
                u32::from(geometry_needed),
            ],
            path_parameters: [
                input.history_cap as f32,
                input.converge_blend_start as f32,
                input.converge_blend_span as f32,
                0.0,
            ],
        };

        let (camera_buffer, bind_group, width, height, publish_pixels, publish_frequency) = {
            let buffers = self.buffers.as_ref().expect("scene buffers created above");
            (
                buffers.camera.clone(),
                buffers.bind_groups[read_index].clone(),
                buffers.width,
                buffers.height,
                buffers.display.clone(),
                buffers.spatial_frequency.clone(),
            )
        };
        let frame_start = Instant::now();
        profile_scope!(
            "trace.frame",
            triangles = input.triangles.len(),
            width = width,
            height = height
        );
        self.gpu_profiler.begin_frame();
        profile_scope!("trace.camera_uniform", {
            self.queue
                .write_buffer(&camera_buffer, 0, bytemuck::bytes_of(&camera_uniform));
        });
        if frame_index == 0 {
            log::info!(
                "Path tracing started: {}x{}, {} triangles",
                width,
                height,
                input.triangles.len()
            );
        }
        let mut encoder = profile_scope!("trace.encode", {
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("path tracing frame"),
                });
            let groups_x = width.div_ceil(WORKGROUP_SIZE);
            let groups_y = height.div_ceil(WORKGROUP_SIZE);
            if geometry_needed {
                self.gpu_profiler.begin_region(&mut encoder, 0);
                profile_scope!("trace.dispatch.geometry", {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("path tracing geometry"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&self.geometry_pipeline);
                    pass.set_bind_group(0, &bind_group, &[]);
                    pass.dispatch_workgroups(groups_x, groups_y, 1);
                });
                profile_scope!("trace.dispatch.spatial_frequency", {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("path tracing spatial frequency"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&self.spatial_pipeline);
                    pass.set_bind_group(0, &bind_group, &[]);
                    pass.dispatch_workgroups(groups_x, groups_y, 1);
                });
                self.gpu_profiler.end_region(&mut encoder, 0);
            }
            self.gpu_profiler.begin_region(&mut encoder, 1);
            profile_scope!("trace.dispatch.paths", {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("path tracing"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.trace_pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.dispatch_workgroups(groups_x, groups_y, 1);
            });
            self.gpu_profiler.end_region(&mut encoder, 1);
            encoder
        });
        profile_scope!("trace.gpu_queries", {
            self.gpu_profiler.finish(&mut encoder);
        });
        let submission = profile_scope!("trace.submit", { self.queue.submit([encoder.finish()]) });
        if submission.is_some() {
            self.submitted = self.submitted.saturating_add(1);
            if frame_index == 0 {
                self.first_frame_probe = Some((self.submitted, frame_start));
            }
        }
        self.inflight.push(submission);
        self.gpu_profiler.submitted();
        self.read_index = write_index;
        self.previous_view_projection = input.view_projection;
        self.frame_index = frame_index.saturating_add(1);
        self.frame_seed = frame_seed.wrapping_add(0x9e37_79b9);
        *latest_frame.write().unwrap() = Some(LatestFrame {
            pixels: publish_pixels,
            spatial_frequency: publish_frequency,
            width,
            height,
            fps: self.smoothed_fps,
        });
        true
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
    let display = Arc::new(device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("path tracing display"),
        size: pixel_buffer_size,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    }));
    let frequency_buffer_size = pixel_count
        .checked_mul(std::mem::size_of::<f32>())
        .expect("几何空间频率缓冲区大小溢出");
    let spatial_frequency = Arc::new(device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("geometry spatial frequency"),
        size: u64::try_from(frequency_buffer_size).expect("几何空间频率缓冲区大小溢出"),
        usage: BufferUsages::STORAGE,
        mapped_at_creation: false,
    }));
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
            viewport_frame: [input.width, input.height, 0, 0],
            path_settings: [input.reflections, input.samples, 0, 0],
            path_parameters: [
                input.history_cap as f32,
                input.converge_blend_start as f32,
                input.converge_blend_span as f32,
                0.0,
            ],
        }),
        usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
    });
    let light_direction = Vec3::from_array(input.light.direction).normalize();
    let light = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("global directional light"),
        contents: bytemuck::bytes_of(&LightUniform {
            direction: light_direction.extend(0.0).to_array(),
            radiance: Vec3::from_array(input.light.radiance)
                .extend(0.0)
                .to_array(),
            counts: [
                node_count,
                u32::try_from(input.triangles.len()).expect("三角形数量超过 u32::MAX"),
                0,
                0,
            ],
        }),
        usage: BufferUsages::UNIFORM,
    });
    let bind_groups = std::array::from_fn(|read_index| {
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
                    resource: spatial_frequency.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: positions[read_index].as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: positions[write_index].as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: node_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: reference_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: material_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 11,
                    resource: texture_info_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 12,
                    resource: texture_pixel_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 13,
                    resource: texture_weight_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 14,
                    resource: guides[read_index].as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 15,
                    resource: guides[write_index].as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 16,
                    resource: exact.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 17,
                    resource: display.as_entire_binding(),
                },
            ],
        })
    });
    TraceBuffers {
        camera,
        display,
        spatial_frequency,
        bind_groups,
        scene_key: input.scene_key(),
        width: input.width,
        height: input.height,
    }
}

#[cfg(test)]
mod tests {
    use super::{InflightSubmissions, gaussian_normalization};

    /// 帧首取等待目标、帧尾入队；稳态下每帧等待的是两帧之前的提交。
    #[test]
    fn inflight_submissions_keep_two_frames_on_the_gpu() {
        let mut inflight = InflightSubmissions::default();
        assert_eq!(inflight.take_wait_target(), None);
        inflight.push(Some(1));
        assert_eq!(inflight.take_wait_target(), None);
        inflight.push(Some(2));
        assert_eq!(inflight.take_wait_target(), Some(1));
        inflight.push(Some(3));
        assert_eq!(inflight.take_wait_target(), Some(2));
        inflight.push(Some(4));
        assert_eq!(inflight.take_wait_target(), Some(3));
    }

    fn validate_wgsl(source: &str) {
        let module = naga::front::wgsl::parse_str(source).expect("WGSL source should parse");
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("WGSL module should validate");
    }

    #[test]
    fn path_tracing_compute_shader_is_valid() {
        validate_wgsl(include_str!("path_trace.wgsl"));
    }

    #[test]
    fn path_tracing_presentation_shader_is_valid() {
        validate_wgsl(include_str!("present.wgsl"));
    }

    /// 用细网格独立积分 `∫ weight · q dω`，验证中心在法线方向的高斯反射能量收敛到 1。
    fn gaussian_energy(sigma_theta: f32, sigma_phi: f32) -> f32 {
        let gaussian = |value: f32, sigma: f32| (-value * value / (2.0 * sigma * sigma)).exp();
        let wrap = |angle: f32| {
            (angle + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU)
                - std::f32::consts::PI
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
            assert!(
                (energy - 1.0).abs() < 1e-2,
                "高斯反射能量 {energy} 偏离 1"
            );
        }
    }

    /// 参数图单个通道的能量：`∫ factor/norm · g · cosθ sinθ dω = 1`（再乘反射强度）。
    fn mapped_channel_energy(sigma_theta: f32, sigma_phi: f32, reflectance: f32) -> f32 {
        let (factor, norm) = gaussian_normalization(sigma_theta, sigma_phi);
        let gaussian = |value: f32, sigma: f32| (-value * value / (2.0 * sigma * sigma)).exp();
        let wrap = |angle: f32| {
            (angle + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU)
                - std::f32::consts::PI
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
}
