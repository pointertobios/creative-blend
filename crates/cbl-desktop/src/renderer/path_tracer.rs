use std::{
    sync::{Arc, RwLock},
    time::Instant,
};

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec2, Vec3};
use wgpu::{
    Backend, BindGroup, BindGroupLayout, BindGroupLayoutEntry, BindingType, Buffer,
    BufferBindingType, BufferUsages, ComputePipeline, ComputePipelineDescriptor, Device,
    PipelineCompilationOptions, PipelineLayoutDescriptor, Queue, ShaderModuleDescriptor,
    ShaderSource, ShaderStages, util::DeviceExt,
};

use crate::{
    profile::profile_scope,
    world::{DirectionalLight, NodeKind, Sbvh, Texture},
};

use super::allocation::DeviceAllocation;
use super::gpu_timer::GpuProfiler;
use super::overlay::{GuideFrame, GuideSegment};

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
            extent: [offset, texture.width.max(1), texture.height.max(1), 0],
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
    camera_forward: [f32; 4],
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
    pub camera_forward: Vec3,
    /// 摄像机前方单位深度处每世界单位的物理像素数。
    pub pixels_per_world: f32,
    pub triangles: Arc<[TraceTriangle]>,
    pub materials: Arc<[TraceMaterial]>,
    pub textures: Arc<SceneTextures>,
    pub bvh: Arc<Sbvh>,
    pub light: DirectionalLight,
    pub settings: PathTracingSettings,
    /// 本帧要叠加的空间引导线；空切片表示不画覆盖层。不参与光学模拟与历史累积。
    pub guides: Arc<[GuideSegment]>,
    /// 本帧各采样设备的整屏行分工。
    pub allocation: DeviceAllocation,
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

/// 在飞计算提交的 FIFO，最多保留两个。
///
/// 帧首用 [`Self::take_wait_target`] 取出需要等待的提交，提交后用 [`Self::push`] 入队，
/// 因此 GPU 上同时最多执行两帧：本帧的编码与提交能和上一帧的执行重叠，又不会无限排队。
struct InflightSubmissions<T> {
    slots: [Option<T>; 2],
}

impl<T> Default for InflightSubmissions<T> {
    fn default() -> Self {
        Self {
            slots: [None, None],
        }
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

/// 单个 GPU 设备上的路径追踪计算管线与绑定布局。
struct GpuPipelines {
    geometry: ComputePipeline,
    spatial: ComputePipeline,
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
            spatial: create_pipeline("path tracing spatial frequency", "spatial"),
            trace: create_pipeline("path tracing", "trace"),
            layout,
        }
    }
}

/// 多 GPU 采样调度：每块显卡各自维护历史缓冲与「两帧在飞」提交，按分配的行分工；
/// 其中一块设备负责呈现，其余设备的结果经宿主回传到它的呈现缓冲。
pub(crate) struct PathTracer {
    workers: Vec<GpuWorker>,
    presenting: usize,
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
    last_allocation: Option<DeviceAllocation>,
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
    pub fn new(backend: Backend, gpus: Vec<(String, Arc<Device>, Arc<Queue>, bool)>) -> Self {
        let presenting = gpus
            .iter()
            .position(|(_, _, _, presenting)| *presenting)
            .expect("至少需要一个负责呈现的 GPU");
        let workers = gpus
            .into_iter()
            .map(|(id, device, queue, presenting)| {
                GpuWorker::new(id, device, queue, presenting, backend)
            })
            .collect();
        Self {
            workers,
            presenting,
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
            last_allocation: None,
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
    /// 摄像机朝向；`xyz` 有效。
    forward: [f32; 4],
    viewport_frame: [u32; 4],
    path_settings: [u32; 4],
    path_parameters: [f32; 4],
    row_bounds: [u32; 4],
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
    /// 按帧序号奇偶分开的合成目标：相邻两帧同时写同一块缓冲会撕裂，也无法整帧拷贝。
    display: [Arc<Buffer>; 2],
    spatial_frequency: [Arc<Buffer>; 2],
    bind_groups: [[BindGroup; 2]; 2],
    scene_key: SceneKey,
    width: u32,
}

/// 一整帧全部算完后拷贝到这里的呈现缓冲；呈现线程只读它，新一帧的写入不会与呈现交错。
struct PublishBuffers {
    display: Arc<Buffer>,
    spatial_frequency: Arc<Buffer>,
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
    let spatial_frequency = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("path tracing published frequency"),
        size: pixel_count * 4,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    PublishBuffers {
        display: Arc::new(display),
        spatial_frequency: Arc::new(spatial_frequency),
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

impl PathTracer {
    /// 渲染一个 tick 的帧。所有 GPU 各自提交本帧分到的行（两帧在飞），负责呈现的设备直接写
    /// 呈现缓冲，其余设备在等到更早的提交后回传结果。
    /// 返回 `false` 表示呈现设备提交失败，调用方应停止后续 tick。
    pub fn render_frame(
        &mut self,
        frame: TraceFrame,
        latest_frame: &RwLock<Option<LatestFrame>>,
    ) -> bool {
        let allocation = frame.allocation.clone();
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
            });
        }

        if self.last_allocation.as_ref() != Some(&allocation) {
            self.last_allocation = Some(allocation.clone());
            self.restart_accumulation();
        }

        // 呈现设备的缓冲是所有设备结果的合成目标，必须始终可用；场景变化时它会被重建。
        let buffers_rebuilt = {
            let input = self.input.as_ref().expect("场景快照在 key 变化时写入");
            self.workers[self.presenting].ensure_buffers(input)
        };
        if buffers_rebuilt {
            log::info!("Path tracing scene buffers rebuilt");
            self.restart_accumulation();
        }
        let (width, height) = {
            let input = self.input.as_ref().expect("场景快照在 key 变化时写入");
            (input.width, input.height)
        };
        self.ensure_publish_buffers(width, height);

        let present_target = {
            let worker = &self.workers[self.presenting];
            let buffers = worker.buffers.as_ref().expect("呈现设备缓冲已创建");
            PresentTarget {
                queue: worker.queue.clone(),
                display: buffers.display.clone(),
                frequency: buffers.spatial_frequency.clone(),
            }
        };

        let rows = allocation.row_ranges(height);
        let mut assignments: Vec<Option<std::ops::Range<u32>>> = vec![None; self.workers.len()];
        for (device_index, range) in &rows {
            let id = &allocation.devices[*device_index].id;
            if let Some(position) = self.workers.iter().position(|worker| &worker.id == id) {
                assignments[position] = Some(range.clone());
            }
        }

        // 先让每块设备退休自己最旧的一次提交，等所有设备都把同一帧算完再发布，
        // 否则各设备进度不同，屏幕上会同时出现不同帧的行（撕裂）。
        let active: Vec<bool> = (0..self.workers.len())
            .map(|index| {
                self.workers[index].presenting
                    || assignments[index]
                        .as_ref()
                        .is_some_and(|rows| !rows.is_empty())
            })
            .collect();
        if let Some(completed) = self.retire_completed_frame(&present_target, &active) {
            self.publish(completed, &present_target, latest_frame);
        }

        let input = self.input.as_ref().expect("场景快照在 key 变化时写入");
        let frame_index = self.frame_index;
        let frame_seed = self.frame_seed;
        let read_index = self.read_index;
        let camera_moved = input.view_projection != self.previous_view_projection;
        let params = FrameParams {
            frame_index,
            frame_seed,
            camera_moved,
            previous_view_projection: self.previous_view_projection,
            read_index,
        };
        self.guide_frames.submit(
            frame_index,
            Arc::new(GuideFrame {
                segments: frame.guides.clone(),
                view_projection: frame.view_projection,
                pixels_per_world: frame.pixels_per_world,
            }),
        );

        for index in 0..self.workers.len() {
            let rows = assignments[index].clone().unwrap_or(0..0);
            if !self.workers[index].presenting && rows.is_empty() {
                continue;
            }
            let submitted = self.workers[index].submit(input, &params, &rows);
            if index == self.presenting && !submitted {
                return false;
            }
        }

        self.read_index = 1 - read_index;
        self.previous_view_projection = input.view_projection;
        self.frame_index = frame_index.saturating_add(1);
        self.frame_seed = frame_seed.wrapping_add(0x9e37_79b9);
        true
    }

    /// 让每块设备退休自己最旧的一次提交，结果随之上传到呈现缓冲。
    ///
    /// 只有所有参与本帧的设备都完成了同一帧才返回该帧序号（进度不齐时取最慢的那个），
    /// 并且不会重复返回已经发布过的帧。
    fn retire_completed_frame(&mut self, present: &PresentTarget, active: &[bool]) -> Option<u32> {
        let completed: Vec<Option<u32>> = self
            .workers
            .iter_mut()
            .map(|worker| {
                if let Some(frame) = worker.retire_oldest(present) {
                    worker.completed_frame = Some(frame);
                }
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
        let Some(publish) = self.publish_buffers.as_ref() else {
            return;
        };
        self.published_frame = Some(frame_index);
        let (width, height) = (publish.width, publish.height);
        let published_display = publish.display.clone();
        let published_frequency = publish.spatial_frequency.clone();
        let guides = self.guide_frames.published(frame_index);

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
        encoder.copy_buffer_to_buffer(
            present.frequency(frame_index),
            0,
            &published_frequency,
            0,
            u64::from(width) * u64::from(height) * 4,
        );
        present.queue.submit([encoder.finish()]);

        let now = Instant::now();
        if let Some(previous) = self.last_publish_at {
            let elapsed = now.duration_since(previous).as_secs_f32();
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

        *latest_frame.write().unwrap() = Some(LatestFrame {
            pixels: published_display,
            spatial_frequency: published_frequency,
            guides,
            width,
            height,
            fps: self.smoothed_fps,
        });
    }

    /// 呈现缓冲按整屏尺寸创建，分辨率变化时重建。
    fn ensure_publish_buffers(&mut self, width: u32, height: u32) {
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

    /// 丢弃所有设备的在飞提交与历史结果，从第 0 帧重新累积。
    ///
    /// 只在历史缓冲失效时调用：场景缓冲重建或设备分配变化。仅相机或参数变化不重置，
    /// 否则时序积累与「两帧在飞」的节流都会被打断。
    fn restart_accumulation(&mut self) {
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

/// 一次在飞提交：提交序号与它负责的像素行。
struct WorkerFrame {
    submission: Option<wgpu::SubmissionIndex>,
    frame_index: u32,
    rows: std::ops::Range<u32>,
}

/// 呈现设备的合成目标；其它显卡按帧序号奇偶把结果写进对应的那组缓冲。
struct PresentTarget {
    queue: Arc<Queue>,
    display: [Arc<Buffer>; 2],
    frequency: [Arc<Buffer>; 2],
}

impl PresentTarget {
    fn display(&self, frame_index: u32) -> &Arc<Buffer> {
        &self.display[frame_index as usize % 2]
    }

    fn frequency(&self, frame_index: u32) -> &Arc<Buffer> {
        &self.frequency[frame_index as usize % 2]
    }
}

/// 一块参与采样的显卡。设备之间完全对等，各自持有管线、历史缓冲与「两帧在飞」提交；
/// 区别仅在于负责呈现的设备直接把结果写进呈现缓冲，其余设备在旧提交完成后回读结果并上传。
struct GpuWorker {
    id: String,
    device: Arc<Device>,
    queue: Arc<Queue>,
    pipelines: GpuPipelines,
    profiler: GpuProfiler,
    presenting: bool,
    buffers: Option<TraceBuffers>,
    inflight: InflightSubmissions<WorkerFrame>,
    /// 该设备最近一次退休完成、结果已经上传的帧。
    completed_frame: Option<u32>,
}

impl GpuWorker {
    fn new(
        id: String,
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
                &format!("wgpu trace {id}"),
            )
        });
        Self {
            id,
            device,
            queue,
            pipelines,
            profiler,
            presenting,
            buffers: None,
            inflight: InflightSubmissions::default(),
            completed_frame: None,
        }
    }

    /// 确保历史缓冲与当前场景匹配；返回 `true` 表示缓冲被重建、旧的在飞结果已失效。
    fn ensure_buffers(&mut self, input: &TraceInput) -> bool {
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

    /// 编码并提交本帧分到的 `rows`，并用自己的 GPU 上下文记录两个计算阶段的耗时。
    fn submit(
        &mut self,
        input: &TraceInput,
        params: &FrameParams,
        rows: &std::ops::Range<u32>,
    ) -> bool {
        let count = u32::try_from(rows.len()).unwrap_or(0);
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("path tracing frame"),
            });
        self.profiler.begin_frame();
        if count > 0 {
            if self.ensure_buffers(input) {
                self.clear_inflight();
            }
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
                    0.0,
                ],
                row_bounds: [rows.start, count, 0, 0],
            };
            self.queue
                .write_buffer(&buffers.camera, 0, bytemuck::bytes_of(&camera_uniform));
            let bind_group =
                buffers.bind_groups[params.frame_index as usize % 2][params.read_index].clone();
            let groups_x = width.div_ceil(WORKGROUP_SIZE);
            let groups_y = count.div_ceil(WORKGROUP_SIZE);
            if geometry_needed {
                self.profiler.begin_region(&mut encoder, 0);
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("path tracing geometry"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&self.pipelines.geometry);
                    pass.set_bind_group(0, &bind_group, &[]);
                    pass.dispatch_workgroups(groups_x, groups_y, 1);
                }
                self.profiler.end_region(&mut encoder, 0);
            }
            self.profiler.begin_region(&mut encoder, 1);
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("path tracing"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.pipelines.trace);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.dispatch_workgroups(groups_x, groups_y, 1);
            }
            // 边缘遮罩取自本帧的锚点与视深度，必须在 `trace` 之后。
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("path tracing spatial frequency"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.pipelines.spatial);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.dispatch_workgroups(groups_x, groups_y, 1);
            }
            self.profiler.end_region(&mut encoder, 1);
        }
        self.profiler.finish(&mut encoder);
        let submission = self.queue.submit([encoder.finish()]);
        self.profiler.submitted();
        self.profiler.report();
        // 呈现设备即使一行都没分到也要记录提交，其它设备靠它判断整帧是否完成。
        self.inflight.push(Some(WorkerFrame {
            submission,
            frame_index: params.frame_index,
            rows: rows.clone(),
        }));
        true
    }

    /// 等待更早的那次提交完成；非呈现设备随即把结果回读并上传到呈现缓冲。
    /// 返回该次提交对应的帧序号，没有在飞提交时为 `None`。
    fn retire_oldest(&mut self, present: &PresentTarget) -> Option<u32> {
        let oldest = self.inflight.take_wait_target()?;
        let _ = self.device.poll(wgpu::PollType::Wait {
            submission_index: oldest.submission,
            timeout: None,
        });
        if self.presenting {
            return Some(oldest.frame_index);
        }
        let Some(buffers) = self.buffers.as_ref() else {
            return Some(oldest.frame_index);
        };
        let count = u32::try_from(oldest.rows.len()).unwrap_or(0);
        if count == 0 {
            return Some(oldest.frame_index);
        }
        let width = u64::from(buffers.width);
        let row_pixels = u64::from(count) * width;
        let display_offset = u64::from(oldest.rows.start) * width * 16;
        let Some(display_bytes) = read_buffer_blocking(
            &self.device,
            &self.queue,
            &buffers.display[oldest.frame_index as usize % 2],
            display_offset,
            row_pixels * 16,
        ) else {
            log::error!("显卡 {} 的第 {} 帧回读失败", self.id, oldest.frame_index);
            return Some(oldest.frame_index);
        };
        let frequency_offset = u64::from(oldest.rows.start) * width * 4;
        let Some(frequency_bytes) = read_buffer_blocking(
            &self.device,
            &self.queue,
            &buffers.spatial_frequency[oldest.frame_index as usize % 2],
            frequency_offset,
            row_pixels * 4,
        ) else {
            log::error!("显卡 {} 的第 {} 帧回读失败", self.id, oldest.frame_index);
            return Some(oldest.frame_index);
        };
        present.queue.write_buffer(
            present.display(oldest.frame_index),
            display_offset,
            &display_bytes,
        );
        present.queue.write_buffer(
            present.frequency(oldest.frame_index),
            frequency_offset,
            &frequency_bytes,
        );
        Some(oldest.frame_index)
    }

    /// 丢弃在飞提交记录；设备换场景或分配变化时调用。
    fn clear_inflight(&mut self) {
        self.inflight = InflightSubmissions::default();
        self.completed_frame = None;
    }
}

/// 阻塞读取 `buffer` 的一段字节；用于把其它显卡的结果取回宿主。
fn read_buffer_blocking(
    device: &Device,
    queue: &Queue,
    buffer: &Buffer,
    offset: u64,
    size: u64,
) -> Option<Vec<u8>> {
    if size == 0 {
        return Some(Vec::new());
    }
    let (sender, receiver) = std::sync::mpsc::channel();
    let slice = buffer.slice(offset..offset + size);
    wgpu::util::DownloadBuffer::read_buffer(device, queue, &slice, move |result| {
        let _ = sender.send(result);
    });
    for _ in 0..100_000 {
        match receiver.try_recv() {
            Ok(Ok(download)) => return Some(download.to_vec()),
            Ok(Err(error)) => {
                log::error!("其它显卡结果回读失败：{error:?}");
                return None;
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => {
                let _ = device.poll(wgpu::PollType::Wait {
                    submission_index: None,
                    timeout: None,
                });
            }
            Err(std::sync::mpsc::TryRecvError::Disconnected) => return None,
        }
    }
    log::error!("其它显卡结果回读超时");
    None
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
    let frequency_buffer_size = pixel_count
        .checked_mul(std::mem::size_of::<f32>())
        .expect("几何空间频率缓冲区大小溢出");
    let spatial_frequency: [Arc<Buffer>; 2] = std::array::from_fn(|index| {
        Arc::new(device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(if index == 0 {
                "geometry spatial frequency A"
            } else {
                "geometry spatial frequency B"
            }),
            size: u64::try_from(frequency_buffer_size).expect("几何空间频率缓冲区大小溢出"),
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
                0.0,
            ],
            row_bounds: [0, input.height, 0, 0],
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
                        resource: spatial_frequency[parity].as_entire_binding(),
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
                        resource: display[parity].as_entire_binding(),
                    },
                ],
            })
        })
    });
    TraceBuffers {
        camera,
        display,
        spatial_frequency,
        bind_groups,
        scene_key: input.scene_key(),
        width: input.width,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use glam::{Mat4, Vec3};

    use super::{GuideFrames, InflightSubmissions, completed_frame, gaussian_normalization};
    use crate::renderer::{
        overlay::{GuideFrame, GuideSegment},
        validate_wgsl,
    };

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

    fn guide_frame(marker: f32) -> Arc<GuideFrame> {
        Arc::new(GuideFrame {
            segments: Arc::from([GuideSegment {
                start: Vec3::new(marker, 0.0, 0.0),
                end: Vec3::new(marker, 1.0, 0.0),
                color: [1.0; 3],
                width: 2.0,
            }]),
            view_projection: Mat4::IDENTITY,
            pixels_per_world: 100.0,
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

        frames.submit(2, guide_frame(2.0));
        assert_eq!(frames.published(2).unwrap().segments[0].start.x, 2.0);

        frames.clear();
        assert!(frames.published(0).is_none());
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
}
