use std::{
    sync::{
        Arc, Mutex, RwLock,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use tokio::runtime::{Builder, Runtime};
use wgpu::{
    Backend, BindGroup, BindGroupLayout, BindGroupLayoutEntry, BindingType, Buffer,
    BufferBindingType, BufferUsages, ComputePipeline, ComputePipelineDescriptor, Device,
    PipelineCompilationOptions, PipelineLayoutDescriptor, PollType, Queue, ShaderModuleDescriptor,
    ShaderSource, ShaderStages, util::DeviceExt,
};
use winit::event_loop::EventLoopProxy;

use crate::{
    camera::Camera,
    profile::profile_scope,
    world::{DirectionalLight, NodeKind, Sbvh},
};

use super::{UserEvent, gpu_timer::GpuProfiler};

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

/// 历史复用权重下限：0 表示完全丢弃历史，只用当前帧采样。
pub(crate) const MIN_HISTORY_WEIGHT: f32 = 0.0;
/// 历史复用权重上限：1 表示历史不再更新。
pub(crate) const MAX_HISTORY_WEIGHT: f32 = 1.0;
/// 历史复用权重的默认值（90%）。
pub(crate) const DEFAULT_HISTORY_WEIGHT: f32 = 0.9;

fn clamp_history_weight(value: f32) -> f32 {
    if value.is_finite() {
        value.clamp(MIN_HISTORY_WEIGHT, MAX_HISTORY_WEIGHT)
    } else {
        MIN_HISTORY_WEIGHT
    }
}

/// GPU 侧的三角形：`a` 是第一个顶点、`b` 和 `c` 存从 `a` 出发的两条边，
/// 三个 `w` 分量合起来存预计算好的单位几何法线。这样着色器命中三角形时无需再
/// 求边、叉积和归一化，且结构仍是 64 字节。
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
#[repr(C)]
pub(crate) struct TraceTriangle {
    pub a: [f32; 4],
    pub b: [f32; 4],
    pub c: [f32; 4],
    pub albedo: [f32; 4],
}

impl TraceTriangle {
    /// 退化三角形（两边共线）的法线为零向量。
    pub fn new(a: Vec3, b: Vec3, c: Vec3, albedo: Vec3) -> Self {
        let edge1 = b - a;
        let edge2 = c - a;
        let normal = edge1.cross(edge2).normalize_or_zero();
        Self {
            a: [a.x, a.y, a.z, normal.x],
            b: [edge1.x, edge1.y, edge1.z, normal.y],
            c: [edge2.x, edge2.y, edge2.z, normal.z],
            albedo: albedo.extend(1.0).to_array(),
        }
    }

    /// 还原三个顶点：`b`、`c` 分量存的是相对 `a` 的边。
    pub fn vertices(&self) -> [Vec3; 3] {
        let a = Vec3::new(self.a[0], self.a[1], self.a[2]);
        let edge1 = Vec3::new(self.b[0], self.b[1], self.b[2]);
        let edge2 = Vec3::new(self.c[0], self.c[1], self.c[2]);
        [a, a + edge1, a + edge2]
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
    bvh: Arc<Sbvh>,
    light: DirectionalLight,
    reflections: u32,
    samples: u32,
    history_weight: f32,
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

/// 一次路径追踪所需的场景快照：分辨率、几何、S-BVH、光源与路径追踪参数。
pub(crate) struct TraceScene {
    pub width: u32,
    pub height: u32,
    pub world_revision: u64,
    pub triangles: Arc<[TraceTriangle]>,
    pub bvh: Arc<Sbvh>,
    pub light: DirectionalLight,
    pub settings: PathTracingSettings,
}

/// 路径追踪菜单可调参数：反射次数、每像素采样次数与历史复用权重。
#[derive(Clone, Copy)]
pub(crate) struct PathTracingSettings {
    pub reflections: u32,
    pub samples: u32,
    pub history_weight: f32,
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
    history_weight: f32,
}

pub(crate) struct LatestFrame {
    pub pixels: Arc<Buffer>,
    pub spatial_frequency: Arc<Buffer>,
    pub width: u32,
    pub height: u32,
    pub fps: f32,
}

/// 每帧把场景快照交给一个 tokio 任务；任务之间共享这些 GPU 资源。
struct RenderResources {
    device: Arc<Device>,
    queue: Arc<Queue>,
    geometry_pipeline: ComputePipeline,
    spatial_pipeline: ComputePipeline,
    trace_pipeline: ComputePipeline,
    bind_group_layout: BindGroupLayout,
}

/// 跨 tick 的累积状态。渲染任务整帧持有该锁，因此同一时刻只会有一个 tick 在跑。
struct TickState {
    buffers: Option<TraceBuffers>,
    read_index: usize,
    frame_index: u32,
    frame_seed: u32,
    previous_view_projection: [[f32; 4]; 4],
    last_frame_at: Instant,
    smoothed_fps: f32,
    gpu_profiler: GpuProfiler,
}

pub(crate) struct PathTracer {
    runtime: Runtime,
    resources: Arc<RenderResources>,
    state: Arc<Mutex<TickState>>,
    latest_input: Arc<Mutex<Option<Arc<TraceInput>>>>,
    latest_frame: Arc<RwLock<Option<LatestFrame>>>,
    /// 保证同一时刻最多一个 tick 任务在跑；任务结束时会请求下一帧重绘来驱动下一个 tick。
    tick_in_flight: Arc<AtomicBool>,
    stopped: Arc<AtomicBool>,
    event_loop_proxy: EventLoopProxy<UserEvent>,
    last_key: Option<TraceKey>,
}

impl PathTracer {
    pub fn new(
        device: Arc<Device>,
        queue: Arc<Queue>,
        event_loop_proxy: EventLoopProxy<UserEvent>,
        backend: Backend,
    ) -> Self {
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

        let resources = Arc::new(RenderResources {
            device: device.clone(),
            queue: queue.clone(),
            geometry_pipeline,
            spatial_pipeline,
            trace_pipeline,
            bind_group_layout: compute_bind_group_layout,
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
        let state = Arc::new(Mutex::new(TickState {
            buffers: None,
            read_index: 0,
            frame_index: 0,
            frame_seed: random_frame_seed(),
            previous_view_projection: Mat4::IDENTITY.to_cols_array_2d(),
            last_frame_at: Instant::now(),
            smoothed_fps: 0.0,
            gpu_profiler,
        }));
        let runtime = profile_scope!("path_tracer.init.runtime", {
            Builder::new_multi_thread()
                .enable_all()
                .build()
                .expect("无法创建路径追踪 Tokio runtime")
        });

        Self {
            runtime,
            resources,
            state,
            latest_input: Arc::new(Mutex::new(None)),
            latest_frame: Arc::new(RwLock::new(None)),
            tick_in_flight: Arc::new(AtomicBool::new(false)),
            stopped: Arc::new(AtomicBool::new(false)),
            event_loop_proxy,
            last_key: None,
        }
    }

    pub fn update(&mut self, camera: &Camera, scene: TraceScene) {
        let reflections = scene
            .settings
            .reflections
            .clamp(MIN_REFLECTIONS, MAX_REFLECTIONS);
        let samples = scene.settings.samples.clamp(MIN_SAMPLES, MAX_SAMPLES);
        let history_weight = clamp_history_weight(scene.settings.history_weight);
        profile_scope!(
            "path_tracer.update",
            triangles = scene.triangles.len(),
            reflections = reflections,
            samples = samples
        );
        let view_projection = profile_scope!("path_tracer.update.view_projection", {
            camera.view_projection(scene.width as f32 / scene.height.max(1) as f32)
        });
        let key = TraceKey {
            width: scene.width,
            height: scene.height,
            world_revision: scene.world_revision,
            view_projection,
            light: scene.light,
            reflections,
            samples,
            history_weight,
        };
        if self.last_key == Some(key) {
            self.spawn_tick();
            return;
        }
        self.last_key = Some(key);
        log::info!(
            "Path tracing scene updated: {}x{}, {} triangles, {reflections} reflections, {samples} samples, {:.1}% history",
            scene.width,
            scene.height,
            scene.triangles.len(),
            history_weight * 100.0
        );
        *self.latest_input.lock().unwrap() = Some(Arc::new(TraceInput {
            width: scene.width,
            height: scene.height,
            world_revision: scene.world_revision,
            view_projection: view_projection.to_cols_array_2d(),
            inverse_view_projection: view_projection.inverse().to_cols_array_2d(),
            camera_position: camera.position().extend(1.0).to_array(),
            triangles: scene.triangles,
            bvh: scene.bvh,
            light: scene.light,
            reflections,
            samples,
            history_weight,
        }));
        self.spawn_tick();
    }

    /// 为当前 tick spawn 一个只渲染一帧的任务；已有任务在跑时跳过，由它结束时请求的
    /// 重绘来驱动下一个 tick。
    fn spawn_tick(&self) {
        if self.stopped.load(Ordering::Acquire) || self.tick_in_flight.swap(true, Ordering::AcqRel)
        {
            return;
        }
        let Some(input) = self.latest_input.lock().unwrap().clone() else {
            self.tick_in_flight.store(false, Ordering::Release);
            return;
        };
        let resources = self.resources.clone();
        let state = self.state.clone();
        let latest_frame = self.latest_frame.clone();
        let tick_in_flight = self.tick_in_flight.clone();
        let stopped = self.stopped.clone();
        let event_loop_proxy = self.event_loop_proxy.clone();
        self.runtime.spawn(async move {
            let keep_going = render_tick(&resources, &state, &input, &latest_frame);
            tick_in_flight.store(false, Ordering::Release);
            if keep_going && !stopped.load(Ordering::Acquire) {
                let _ = event_loop_proxy.send_event(UserEvent::RequestRedraw);
            } else if !keep_going {
                stopped.store(true, Ordering::Release);
            }
        });
    }

    pub fn latest_frame(&self) -> Option<LatestFrame> {
        self.latest_frame
            .read()
            .unwrap()
            .as_ref()
            .map(|frame| LatestFrame {
                pixels: frame.pixels.clone(),
                spatial_frequency: frame.spatial_frequency.clone(),
                width: frame.width,
                height: frame.height,
                fps: frame.fps,
            })
    }

    pub fn fps(&self) -> Option<f32> {
        self.latest_frame
            .read()
            .unwrap()
            .as_ref()
            .map(|frame| frame.fps)
    }
}

impl Drop for PathTracer {
    fn drop(&mut self) {
        self.stopped.store(true, Ordering::Release);
        // runtime 析构会等待在途的 tick 任务；每个任务只渲染一帧，因此等待有界。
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
    pixels: [Arc<Buffer>; 2],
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

/// 渲染当前 tick 的一帧。返回 `false` 表示 GPU 提交失败、应停止后续 tick；
/// 任务结束时由调用方请求下一帧重绘，驱动下一个 tick。
fn render_tick(
    resources: &RenderResources,
    state: &Mutex<TickState>,
    input: &TraceInput,
    latest_frame: &RwLock<Option<LatestFrame>>,
) -> bool {
    let RenderResources {
        device,
        queue,
        geometry_pipeline,
        spatial_pipeline,
        trace_pipeline,
        bind_group_layout,
    } = resources;

    let mut state = state.lock().unwrap();
    let scene_key = input.scene_key();
    if state
        .buffers
        .as_ref()
        .is_none_or(|buffers| buffers.scene_key != scene_key)
    {
        log::info!("Path tracing worker rebuilding scene buffers");
        state.buffers = Some(profile_scope!("trace.create_buffers", {
            create_trace_buffers(device, bind_group_layout, input)
        }));
        state.read_index = 0;
        state.frame_index = 0;
    }

    let read_index = state.read_index;
    let write_index = 1 - read_index;
    let frame_index = state.frame_index;
    let frame_seed = state.frame_seed;
    let camera_moved = input.view_projection != state.previous_view_projection;
    let camera_uniform = CameraUniform {
        inverse_view_projection: input.inverse_view_projection,
        previous_view_projection: state.previous_view_projection,
        camera_position: input.camera_position,
        viewport_frame: [input.width, input.height, frame_index, frame_seed],
        path_settings: [input.reflections, input.samples, u32::from(camera_moved), 0],
        path_parameters: [input.history_weight, 0.0, 0.0, 0.0],
    };
    let geometry_needed = frame_index == 0 || camera_moved;

    let (camera_buffer, bind_group, width, height, publish_pixels, publish_frequency) = {
        let buffers = state.buffers.as_ref().expect("scene buffers created above");
        (
            buffers.camera.clone(),
            buffers.bind_groups[read_index].clone(),
            buffers.width,
            buffers.height,
            buffers.pixels[write_index].clone(),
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
    state.gpu_profiler.begin_frame();
    profile_scope!("trace.camera_uniform", {
        queue.write_buffer(&camera_buffer, 0, bytemuck::bytes_of(&camera_uniform));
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
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("path tracing frame"),
        });
        let groups_x = width.div_ceil(WORKGROUP_SIZE);
        let groups_y = height.div_ceil(WORKGROUP_SIZE);
        if geometry_needed {
            state.gpu_profiler.begin_region(&mut encoder, 0);
            profile_scope!("trace.dispatch.geometry", {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("path tracing geometry"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(geometry_pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.dispatch_workgroups(groups_x, groups_y, 1);
            });
            profile_scope!("trace.dispatch.spatial_frequency", {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("path tracing spatial frequency"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(spatial_pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.dispatch_workgroups(groups_x, groups_y, 1);
            });
            state.gpu_profiler.end_region(&mut encoder, 0);
        }
        state.gpu_profiler.begin_region(&mut encoder, 1);
        profile_scope!("trace.dispatch.paths", {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("path tracing"),
                timestamp_writes: None,
            });
            pass.set_pipeline(trace_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(groups_x, groups_y, 1);
        });
        state.gpu_profiler.end_region(&mut encoder, 1);
        encoder
    });
    profile_scope!("trace.gpu_queries", {
        state.gpu_profiler.finish(&mut encoder);
    });
    let submission = profile_scope!("trace.submit", { queue.submit([encoder.finish()]) });
    state.gpu_profiler.submitted();
    let poll_result = profile_scope!("trace.gpu_wait", {
        device.poll(PollType::Wait {
            submission_index: submission,
            timeout: None,
        })
    });
    if let Err(error) = poll_result {
        log::error!("路径追踪计算提交失败：{error}");
        return false;
    }
    profile_scope!("trace.gpu_report", {
        state.gpu_profiler.report();
    });
    let now = Instant::now();
    let elapsed = now.duration_since(state.last_frame_at).as_secs_f32();
    state.last_frame_at = now;
    if frame_index == 0 {
        log::info!(
            "First path tracing sample completed in {:.2}s",
            frame_start.elapsed().as_secs_f32()
        );
    }
    if elapsed > 0.0 {
        let current_fps = elapsed.recip();
        state.smoothed_fps = if state.smoothed_fps == 0.0 {
            current_fps
        } else {
            state.smoothed_fps * 0.8 + current_fps * 0.2
        };
    }
    state.read_index = write_index;
    state.previous_view_projection = input.view_projection;
    state.frame_index = frame_index.saturating_add(1);
    state.frame_seed = frame_seed.wrapping_add(0x9e37_79b9);
    *latest_frame.write().unwrap() = Some(LatestFrame {
        pixels: publish_pixels,
        spatial_frequency: publish_frequency,
        width,
        height,
        fps: state.smoothed_fps,
    });
    true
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
    let pixels = std::array::from_fn(|index| {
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
            path_parameters: [input.history_weight, 0.0, 0.0, 0.0],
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
            ],
        })
    });
    TraceBuffers {
        camera,
        pixels,
        spatial_frequency,
        bind_groups,
        scene_key: input.scene_key(),
        width: input.width,
        height: input.height,
    }
}

#[cfg(test)]
mod tests {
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
}
