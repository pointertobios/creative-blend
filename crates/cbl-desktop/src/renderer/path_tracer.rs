use std::{
    sync::{Arc, RwLock},
    time::{Duration, Instant},
};

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use tokio::{
    runtime::{Builder, Runtime},
    sync::watch,
};
use wgpu::{
    BindGroup, BindGroupLayout, BindGroupLayoutEntry, BindingType, Buffer, BufferBindingType,
    BufferUsages, ComputePipeline, ComputePipelineDescriptor, Device, PipelineCompilationOptions,
    PipelineLayoutDescriptor, PollType, Queue, ShaderModuleDescriptor, ShaderSource, ShaderStages,
    util::DeviceExt,
};
use winit::window::Window;

use crate::{camera::Camera, world::DirectionalLight};

const WORKGROUP_SIZE: u32 = 8;
const SAMPLE_INTERVAL: Duration = Duration::from_millis(32);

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

#[derive(Clone, Copy, Debug, Pod, Zeroable)]
#[repr(C)]
pub(crate) struct TraceTriangle {
    pub a: [f32; 4],
    pub b: [f32; 4],
    pub c: [f32; 4],
    pub albedo: [f32; 4],
}

impl TraceTriangle {
    pub fn new(a: Vec3, b: Vec3, c: Vec3, albedo: Vec3) -> Self {
        Self {
            a: a.extend(1.0).to_array(),
            b: b.extend(1.0).to_array(),
            c: c.extend(1.0).to_array(),
            albedo: albedo.extend(1.0).to_array(),
        }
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
    triangles: Vec<TraceTriangle>,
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

/// 一次路径追踪所需的场景快照：分辨率、几何、光源与路径追踪参数。
pub(crate) struct TraceScene {
    pub width: u32,
    pub height: u32,
    pub world_revision: u64,
    pub triangles: Vec<TraceTriangle>,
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

pub(crate) struct PathTracer {
    input_sender: watch::Sender<Option<Arc<TraceInput>>>,
    latest_frame: Arc<RwLock<Option<LatestFrame>>>,
    _runtime: Runtime,
    last_key: Option<TraceKey>,
}

impl PathTracer {
    pub fn new(device: Arc<Device>, queue: Arc<Queue>, window: Arc<Window>) -> Self {
        let shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("path tracing compute shader"),
            source: ShaderSource::Wgsl(include_str!("path_trace.wgsl").into()),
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
                ],
            });
        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("path tracing"),
            bind_group_layouts: &[Some(&compute_bind_group_layout)],
            immediate_size: 0,
        });
        let compute_pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("path tracing"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("trace"),
            compilation_options: PipelineCompilationOptions::default(),
            cache: None,
        });

        let (input_sender, input_receiver) = watch::channel(None);
        let latest_frame = Arc::new(RwLock::new(None));
        let worker_latest_frame = latest_frame.clone();
        let worker_device = device.clone();
        let worker_queue = queue.clone();
        let runtime = Builder::new_multi_thread()
            .enable_all()
            .build()
            .expect("无法创建路径追踪 Tokio runtime");
        runtime.spawn(async move {
            trace_worker(
                worker_device,
                worker_queue,
                compute_pipeline,
                compute_bind_group_layout,
                input_receiver,
                worker_latest_frame,
                window,
            )
            .await;
        });

        Self {
            input_sender,
            latest_frame,
            _runtime: runtime,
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
        let view_projection =
            camera.view_projection(scene.width as f32 / scene.height.max(1) as f32);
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
        self.input_sender.send_replace(Some(Arc::new(TraceInput {
            width: scene.width,
            height: scene.height,
            world_revision: scene.world_revision,
            view_projection: view_projection.to_cols_array_2d(),
            inverse_view_projection: view_projection.inverse().to_cols_array_2d(),
            camera_position: camera.position().extend(1.0).to_array(),
            triangles: scene.triangles,
            light: scene.light,
            reflections,
            samples,
            history_weight,
        })));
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
        self.input_sender.send_replace(None);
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
    counts: [u32; 4],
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

async fn trace_worker(
    device: Arc<Device>,
    queue: Arc<Queue>,
    pipeline: ComputePipeline,
    bind_group_layout: BindGroupLayout,
    mut input_receiver: watch::Receiver<Option<Arc<TraceInput>>>,
    latest_frame: Arc<RwLock<Option<LatestFrame>>>,
    window: Arc<Window>,
) {
    log::info!("Path tracing worker started");
    let mut input: Option<Arc<TraceInput>> = None;
    let mut buffers: Option<TraceBuffers> = None;
    let mut previous_view_projection = Mat4::IDENTITY.to_cols_array_2d();
    let mut read_index = 0;
    let mut frame_index = 0_u32;
    let mut frame_seed = random_frame_seed();
    let mut last_frame_at = Instant::now();
    let mut smoothed_fps = 0.0;

    loop {
        if input_receiver.has_changed().unwrap_or(false) {
            if !update_scene_buffers(
                &mut input_receiver,
                &device,
                &bind_group_layout,
                &mut input,
                &mut buffers,
                &mut read_index,
                &mut frame_index,
            ) {
                return;
            }
        }

        let (Some(input), Some(buffers)) = (&input, &buffers) else {
            if input_receiver.changed().await.is_err() {
                return;
            }
            if !update_scene_buffers(
                &mut input_receiver,
                &device,
                &bind_group_layout,
                &mut input,
                &mut buffers,
                &mut read_index,
                &mut frame_index,
            ) {
                return;
            }
            continue;
        };

        let camera_moved = input.view_projection != previous_view_projection;
        let camera_uniform = CameraUniform {
            inverse_view_projection: input.inverse_view_projection,
            previous_view_projection,
            camera_position: input.camera_position,
            viewport_frame: [input.width, input.height, frame_index, frame_seed],
            path_settings: [input.reflections, input.samples, u32::from(camera_moved), 0],
            path_parameters: [input.history_weight, 0.0, 0.0, 0.0],
        };
        queue.write_buffer(&buffers.camera, 0, bytemuck::bytes_of(&camera_uniform));
        let write_index = 1 - read_index;
        let frame_start = Instant::now();
        if frame_index == 0 {
            log::info!(
                "Path tracing started: {}x{}, {} triangles",
                buffers.width,
                buffers.height,
                input.triangles.len()
            );
        }
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("path tracing frame"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("path tracing"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &buffers.bind_groups[read_index], &[]);
            pass.dispatch_workgroups(
                buffers.width.div_ceil(WORKGROUP_SIZE),
                buffers.height.div_ceil(WORKGROUP_SIZE),
                1,
            );
        }
        let submission = queue.submit([encoder.finish()]);
        if let Err(error) = device.poll(PollType::Wait {
            submission_index: submission,
            timeout: None,
        }) {
            log::error!("路径追踪计算提交失败：{error}");
            return;
        }
        let now = Instant::now();
        let elapsed = now.duration_since(last_frame_at).as_secs_f32();
        last_frame_at = now;
        if frame_index == 0 {
            log::info!(
                "First path tracing sample completed in {:.2}s",
                frame_start.elapsed().as_secs_f32()
            );
        }
        if elapsed > 0.0 {
            let current_fps = elapsed.recip();
            smoothed_fps = if smoothed_fps == 0.0 {
                current_fps
            } else {
                smoothed_fps * 0.8 + current_fps * 0.2
            };
        }
        read_index = write_index;
        previous_view_projection = input.view_projection;
        frame_index = frame_index.saturating_add(1);
        frame_seed = frame_seed.wrapping_add(0x9e37_79b9);
        *latest_frame.write().unwrap() = Some(LatestFrame {
            pixels: buffers.pixels[read_index].clone(),
            spatial_frequency: buffers.spatial_frequency.clone(),
            width: buffers.width,
            height: buffers.height,
            fps: smoothed_fps,
        });
        window.request_redraw();
        tokio::time::sleep(SAMPLE_INTERVAL).await;
    }
}

fn take_pending_input<T: Clone>(receiver: &mut watch::Receiver<Option<Arc<T>>>) -> Option<Arc<T>> {
    receiver.borrow_and_update().clone()
}

fn update_scene_buffers(
    input_receiver: &mut watch::Receiver<Option<Arc<TraceInput>>>,
    device: &Device,
    bind_group_layout: &BindGroupLayout,
    input: &mut Option<Arc<TraceInput>>,
    buffers: &mut Option<TraceBuffers>,
    read_index: &mut usize,
    frame_index: &mut u32,
) -> bool {
    let Some(new_input) = take_pending_input(input_receiver) else {
        return false;
    };
    let new_key = new_input.scene_key();
    if buffers
        .as_ref()
        .is_none_or(|buffers| buffers.scene_key != new_key)
    {
        log::info!("Path tracing worker rebuilding scene buffers");
        *buffers = Some(create_trace_buffers(device, bind_group_layout, &new_input));
        *read_index = 0;
        *frame_index = 0;
    }
    *input = Some(new_input);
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
    let empty_pixels = vec![[0.0_f32; 4]; pixel_count];
    let pixels = std::array::from_fn(|index| {
        Arc::new(
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(if index == 0 {
                    "path tracing history A"
                } else {
                    "path tracing history B"
                }),
                contents: bytemuck::cast_slice(&empty_pixels),
                usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            }),
        )
    });
    let empty_positions = vec![[0.0_f32; 4]; pixel_count];
    let positions: [Arc<Buffer>; 2] = std::array::from_fn(|index| {
        Arc::new(
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(if index == 0 {
                    "path tracing positions A"
                } else {
                    "path tracing positions B"
                }),
                contents: bytemuck::cast_slice(&empty_positions),
                usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            }),
        )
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
    let triangles = if input.triangles.is_empty() {
        vec![TraceTriangle::zeroed()]
    } else {
        input.triangles.clone()
    };
    let triangle_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("path tracing triangles"),
        contents: bytemuck::cast_slice(&triangles),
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
            counts: [input.triangles.len() as u32, 0, 0, 0],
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
    use super::take_pending_input;
    use std::sync::Arc;
    use tokio::sync::watch;

    #[tokio::test]
    async fn input_changed_wait_can_be_followed_by_reading_input() {
        let (sender, mut receiver) = watch::channel(None);
        sender.send_replace(Some(Arc::new(7)));

        assert!(receiver.changed().await.is_ok());
        assert_eq!(*take_pending_input(&mut receiver).unwrap(), 7);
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
}
