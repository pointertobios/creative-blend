//! wgpu rendering resources for asynchronous path tracing and presentation.

mod gpu_timer;
mod gui;
pub(crate) mod path_tracer;

use std::sync::Arc;

use wgpu::{
    BindGroup, BindGroupLayout, BindGroupLayoutEntry, BindingType, BlendState, Buffer,
    BufferBindingType, ColorTargetState, ColorWrites, CommandEncoderDescriptor,
    CurrentSurfaceTexture, Device, DeviceDescriptor, Features, FragmentState, Instance, LoadOp,
    Operations, PipelineCompilationOptions, PipelineLayoutDescriptor, PowerPreference, PresentMode,
    PrimitiveState, Queue, RenderPassColorAttachment, RenderPassDescriptor, RenderPipeline,
    RenderPipelineDescriptor, RequestAdapterOptions, ShaderModuleDescriptor, ShaderSource,
    ShaderStages, StoreOp, Surface, SurfaceConfiguration, VertexState, util::DeviceExt,
};
use winit::{event_loop::EventLoopProxy, window::Window};

use crate::{
    camera::Camera,
    gui::GuiLayer,
    profile::profile_scope,
    renderer::{
        gpu_timer::GpuProfiler,
        path_tracer::{LatestFrame, PathTracer, PathTracingSettings, TraceScene, TraceTriangle},
    },
    world::{DirectionalLight, Sbvh},
};

/// 后台路径追踪线程发往事件循环的用户事件。
///
/// 计算线程用事件循环代理请求重绘，而不是直接持有窗口，从而保证窗口始终在
/// 事件循环线程上销毁。
pub(crate) enum UserEvent {
    RequestRedraw,
}

/// 呈现阶段的 GPU 测量区间，名称即 Tracy 中的 GPU zone 名。
const GPU_REGIONS: &[&str] = &["gpu.present", "gpu.gui"];

const BACKGROUND: wgpu::Color = wgpu::Color {
    r: 0.02,
    g: 0.02,
    b: 0.025,
    a: 1.0,
};

#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct ScreenUniform {
    size: [u32; 4],
}

pub struct Renderer {
    surface: Surface<'static>,
    device: Arc<Device>,
    queue: Arc<Queue>,
    config: SurfaceConfiguration,
    pipeline: RenderPipeline,
    bind_group_layout: BindGroupLayout,
    screen_buffer: Buffer,
    path_tracer: PathTracer,
    gui_renderer: gui::GuiRenderer,
    gpu_profiler: GpuProfiler,
    /// 呈现绑定组按像素/频率缓冲缓存；两套历史缓冲交替使用，因此保留少量条目。
    present_cache: Vec<(Arc<Buffer>, Arc<Buffer>, BindGroup)>,
}

impl Renderer {
    /// 为窗口创建表面、路径追踪器与显示管线。
    ///
    /// # Panics
    ///
    /// 窗口无法作为渲染目标、系统没有可用的图形适配器，或设备创建失败时 panic。
    pub fn new(window: Arc<Window>, event_loop_proxy: EventLoopProxy<UserEvent>) -> Self {
        let size = window.inner_size();
        let instance = Instance::default();
        let surface = instance
            .create_surface(window.clone())
            .expect("无法为窗口创建渲染表面");
        let adapter = profile_scope!("renderer.init.adapter", {
            pollster::block_on(instance.request_adapter(&RequestAdapterOptions {
                power_preference: PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
                ..Default::default()
            }))
            .expect("没有可用的图形适配器")
        });
        log::info!("{:?}", adapter.get_info());
        let backend = adapter.get_info().backend;

        let (device, queue) = profile_scope!("renderer.init.device", {
            let mut required_features = Features::empty();
            if cfg!(feature = "profile") {
                let timestamp_queries =
                    Features::TIMESTAMP_QUERY | Features::TIMESTAMP_QUERY_INSIDE_ENCODERS;
                if adapter.features().contains(timestamp_queries) {
                    required_features |= timestamp_queries;
                }
            }
            pollster::block_on(adapter.request_device(&DeviceDescriptor {
                label: Some("cbl"),
                required_features,
                ..Default::default()
            }))
            .expect("无法创建图形设备")
        });
        let device = Arc::new(device);
        let queue = Arc::new(queue);

        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .find(|format| format.has_srgb_suffix())
            .copied()
            .unwrap_or(caps.formats[0]);
        let mut config = surface
            .get_default_config(&adapter, size.width.max(1), size.height.max(1))
            .expect("窗口表面不支持任何纹理格式");
        config.format = format;
        config.present_mode = PresentMode::AutoVsync;
        surface.configure(&device, &config);

        let shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("path tracing presentation"),
            source: ShaderSource::Wgsl(include_str!("renderer/present.wgsl").into()),
        });
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("path tracing presentation"),
            entries: &[
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 2,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("path tracing presentation"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("path tracing presentation"),
            layout: Some(&pipeline_layout),
            vertex: VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: PipelineCompilationOptions::default(),
                buffers: &[],
            },
            primitive: PrimitiveState::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: PipelineCompilationOptions::default(),
                targets: &[Some(ColorTargetState {
                    format: config.format,
                    blend: Some(BlendState::REPLACE),
                    write_mask: ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let screen_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("screen dimensions"),
            contents: bytemuck::bytes_of(&screen_uniform(config.width, config.height)),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let path_tracer = profile_scope!("renderer.init.path_tracer", {
            PathTracer::new(device.clone(), queue.clone(), event_loop_proxy, backend)
        });
        let gui_renderer = profile_scope!("renderer.init.gui", {
            gui::GuiRenderer::new(&device, config.format, config.width, config.height)
        });
        let gpu_profiler = profile_scope!("renderer.init.gpu_profiler", {
            GpuProfiler::new(&device, &queue, GPU_REGIONS, backend, "wgpu present")
        });

        Self {
            surface,
            device,
            queue,
            config,
            pipeline,
            bind_group_layout,
            screen_buffer,
            path_tracer,
            gui_renderer,
            gpu_profiler,
            present_cache: Vec::new(),
        }
    }

    /// 跟随窗口尺寸重建表面配置；宽或高为 0（最小化）时忽略。
    pub fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        profile_scope!("renderer.resize", {
            self.config.width = width;
            self.config.height = height;
            self.surface.configure(&self.device, &self.config);
            self.gui_renderer.resize(&self.device, width, height);
            self.queue.write_buffer(
                &self.screen_buffer,
                0,
                bytemuck::bytes_of(&screen_uniform(width, height)),
            );
        });
    }

    pub fn update_trace(
        &mut self,
        camera: &Camera,
        world_revision: u64,
        triangles: Arc<[TraceTriangle]>,
        bvh: Arc<Sbvh>,
        light: DirectionalLight,
        settings: PathTracingSettings,
    ) {
        profile_scope!("renderer.update_trace", {
            self.path_tracer.update(
                camera,
                TraceScene {
                    width: self.config.width,
                    height: self.config.height,
                    world_revision,
                    triangles,
                    bvh,
                    light,
                    settings,
                },
            );
        });
    }

    pub fn render_fps(&self) -> Option<f32> {
        self.path_tracer.fps()
    }

    /// 显示最近一次已提交的路径追踪结果，不等待计算任务完成。
    pub fn render(&mut self, gui_layer: Option<&GuiLayer>) {
        let frame = profile_scope!("renderer.acquire_surface", {
            match self.surface.get_current_texture() {
                CurrentSurfaceTexture::Success(frame)
                | CurrentSurfaceTexture::Suboptimal(frame) => frame,
                CurrentSurfaceTexture::Outdated | CurrentSurfaceTexture::Lost => {
                    self.surface.configure(&self.device, &self.config);
                    return;
                }
                CurrentSurfaceTexture::Validation => {
                    log::error!("获取表面纹理时发生校验错误");
                    return;
                }
                CurrentSurfaceTexture::Timeout | CurrentSurfaceTexture::Occluded => return,
            }
        });
        let view = profile_scope!("renderer.create_view", {
            frame
                .texture
                .create_view(&wgpu::TextureViewDescriptor::default())
        });
        let path_frame = self.path_tracer.latest_frame();
        let bind_group = profile_scope!("renderer.present_bind_group", {
            path_frame
                .as_ref()
                .filter(|frame| {
                    frame.width == self.config.width && frame.height == self.config.height
                })
                .map(|frame| self.create_present_bind_group(frame))
        });
        let gui_vertices = gui_layer.map_or(&[][..], GuiLayer::vertices);

        let mut encoder = profile_scope!("renderer.command_encoder", {
            self.device
                .create_command_encoder(&CommandEncoderDescriptor {
                    label: Some("presentation"),
                })
        });
        self.gpu_profiler.begin_frame();
        self.gpu_profiler.begin_region(&mut encoder, 0);
        profile_scope!("renderer.trace_present_pass", {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("latest path tracing result"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: Operations {
                        load: LoadOp::Clear(BACKGROUND),
                        store: StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            if let Some(bind_group) = &bind_group {
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, bind_group, &[]);
                pass.draw(0..3, 0..1);
            }
        });
        self.gpu_profiler.end_region(&mut encoder, 0);
        if gui_layer.is_some() {
            self.gpu_profiler.begin_region(&mut encoder, 1);
            profile_scope!("renderer.gui_pass", {
                self.gui_renderer
                    .draw(&self.device, &mut encoder, &view, gui_vertices);
            });
            self.gpu_profiler.end_region(&mut encoder, 1);
        }
        profile_scope!("renderer.gpu_queries", {
            self.gpu_profiler.finish(&mut encoder);
        });
        profile_scope!("renderer.submit", {
            self.queue.submit([encoder.finish()]);
        });
        self.gpu_profiler.submitted();
        profile_scope!("renderer.present", {
            self.queue.present(frame);
        });
        if self.gpu_profiler.is_enabled() {
            profile_scope!("renderer.gpu_readback", {
                let _ = self.device.poll(wgpu::PollType::Poll);
                self.gpu_profiler.report();
            });
        }
    }

    fn create_present_bind_group(&mut self, frame: &LatestFrame) -> BindGroup {
        // 场景重建会同时更换像素与频率缓冲；先丢弃属于旧频率缓冲的缓存。
        self.present_cache
            .retain(|(_, frequency, _)| Arc::ptr_eq(frequency, &frame.spatial_frequency));
        if let Some((_, _, bind_group)) = self
            .present_cache
            .iter()
            .find(|(pixels, _, _)| Arc::ptr_eq(pixels, &frame.pixels))
        {
            return bind_group.clone();
        }
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("latest path tracing result"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: frame.pixels.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.screen_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: frame.spatial_frequency.as_entire_binding(),
                },
            ],
        });
        self.present_cache.push((
            frame.pixels.clone(),
            frame.spatial_frequency.clone(),
            bind_group.clone(),
        ));
        bind_group
    }
}

fn screen_uniform(width: u32, height: u32) -> ScreenUniform {
    ScreenUniform {
        size: [width, height, 0, 0],
    }
}
