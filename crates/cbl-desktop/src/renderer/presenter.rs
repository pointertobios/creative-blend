//! 呈现器：表面与交换链、HDR 场景缓冲、各层合成与最终输出。

use std::sync::Arc;

use cbl_path_tracer::{GpuProfiler, LatestFrame, PresentPacing};
use cbl_uifw::render::GuiRenderer;
use tokio::runtime::Handle;
use wgpu::{
    BindGroup, BindGroupLayout, BindGroupLayoutEntry, BindingType, BlendState, Buffer,
    BufferBindingType, Color, ColorTargetState, ColorWrites, CommandEncoderDescriptor,
    CompositeAlphaMode, Device, FragmentState, Instance, LoadOp, Operations,
    PipelineCompilationOptions, PipelineLayoutDescriptor, PowerPreference, PresentMode,
    PrimitiveState, Queue, RenderPassColorAttachment, RenderPassDescriptor, RenderPipeline,
    RenderPipelineDescriptor, RequestAdapterOptions, ShaderModuleDescriptor, ShaderSource,
    ShaderStages, StoreOp, Surface, SurfaceConfiguration, SurfaceTexture, TextureFormat,
    TextureSampleType, TextureViewDescriptor, TextureViewDimension, VertexState, util::DeviceExt,
};
use winit::window::Window;

use crate::{
    gui::GuiLayer,
    profile::profile_scope,
    renderer::{
        Viewport,
        gpu::{self, GpuPrewarm, PresentedGpu},
        layers::LayeredTarget,
        overlay::{OverlayFrame, OverlayRenderer},
        raster::{RasterFrame, RasterRenderer},
        scene::{self, SceneTarget},
    },
};

/// 呈现绑定组缓存上限：发布像素缓冲只在视口尺寸变化时更换，保留最近两份即可覆盖切换前后。
const PRESENT_CACHE_CAPACITY: usize = 2;

#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct ScreenUniform {
    /// `xy` 是路径追踪画面的物理像素尺寸，`zw` 是它在窗口中的左上角偏移。
    size: [u32; 4],
}

fn screen_uniform(viewport: &Viewport) -> ScreenUniform {
    ScreenUniform {
        size: [viewport.width, viewport.height, viewport.x, viewport.y],
    }
}

/// 呈现表面及其 GPU 设备、队列与交换链配置。
struct GpuSurface {
    surface: Arc<Surface<'static>>,
    device: Arc<Device>,
    queue: Arc<Queue>,
    config: SurfaceConfiguration,
}

/// 世界画面与外壳内容在窗口中的物理像素矩形。
struct Viewports {
    /// 世界画面。
    world: Viewport,
    /// 外壳内容（窗口调整区以内），用来给世界画面衬不透明底色。
    content: Viewport,
}

/// 线性 HDR 场景缓冲及其输出管线。
struct OutputPass {
    format: TextureFormat,
    target: SceneTarget,
    layout: BindGroupLayout,
    pipeline: RenderPipeline,
}

/// 世界画面合成到场景缓冲的管线：路径追踪结果、内容底色与呈现绑定组缓存。
struct CompositionPass {
    trace_pipeline: RenderPipeline,
    backdrop_pipeline: RenderPipeline,
    bind_group_layout: BindGroupLayout,
    screen_buffer: Buffer,
    present_cache: Vec<(Arc<Buffer>, BindGroup)>,
}

/// 覆盖层、光栅层与界面各自的渲染器及共享的层目标。
struct LayerRenderers {
    gui: GuiRenderer,
    overlay: OverlayRenderer,
    raster: RasterRenderer,
    targets: LayeredTarget,
}

/// GPU 计时器：当前实例与后台线程正在创建的替换实例。
struct GpuProfilerState {
    profiler: GpuProfiler,
    pending: Option<std::sync::mpsc::Receiver<GpuProfiler>>,
}

pub struct Presenter {
    gpu: GpuSurface,
    layout: Viewports,
    output: OutputPass,
    composition: CompositionPass,
    renderers: LayerRenderers,
    profiler: GpuProfilerState,
    pacing: Arc<PresentPacing>,
}

impl Presenter {
    /// 为窗口创建表面与显示管线，并把共享设备/队列交给调用方用于后台路径追踪。
    ///
    /// `prewarm` 是窗口就绪前在后台线程建好的呈现资源；适配器与表面不兼容或创建失败时，
    /// 退回在当前线程完成完整初始化。`handle` 用来驱动 wgpu 的异步初始化，调用线程不能处于
    /// 异步上下文中。`pacing` 与后台路径追踪共享，每次呈现后更新 EMA 帧间隔并释放一个
    /// 分块许可。
    ///
    /// # Panics
    ///
    /// 窗口无法作为渲染目标、系统没有可用的图形适配器，或设备创建失败时 panic。
    pub fn new(
        window: Arc<Window>,
        prewarm: Option<GpuPrewarm>,
        handle: &Handle,
        pacing: Arc<PresentPacing>,
    ) -> (Self, PresentedGpu) {
        let size = window.inner_size();
        let prewarmed = prewarm.and_then(|prewarm| {
            profile_scope!("renderer.init.surface", {
                let surface = prewarm.instance.create_surface(window.clone()).ok()?;
                surface.get_default_config(
                    &prewarm.adapter,
                    size.width.max(1),
                    size.height.max(1),
                )?;
                Some((prewarm, surface))
            })
        });
        let (surface, adapter, device, queue, compute) = match prewarmed {
            Some((prewarm, surface)) => {
                let GpuPrewarm {
                    adapter,
                    device,
                    queue,
                    compute,
                    ..
                } = prewarm;
                (surface, adapter, Arc::new(device), Arc::new(queue), compute)
            }
            None => {
                let instance = profile_scope!("renderer.init.instance", { Instance::default() });
                let surface = profile_scope!("renderer.init.surface", {
                    instance
                        .create_surface(window.clone())
                        .expect("无法为窗口创建渲染表面")
                });
                let adapter = profile_scope!("renderer.init.adapter", {
                    handle
                        .block_on(instance.request_adapter(&RequestAdapterOptions {
                            power_preference: PowerPreference::HighPerformance,
                            compatible_surface: Some(&surface),
                            force_fallback_adapter: false,
                            ..Default::default()
                        }))
                        .expect("没有可用的图形适配器")
                });
                let (device, queue) = profile_scope!("renderer.init.device", {
                    handle
                        .block_on(
                            adapter.request_device(&gpu::presentation_device_descriptor(&adapter)),
                        )
                        .expect("无法创建图形设备")
                });
                let compute = gpu::spawn_compute_devices(handle, instance, adapter.get_info());
                (surface, adapter, Arc::new(device), Arc::new(queue), compute)
            }
        };
        let surface = Arc::new(surface);
        log::info!("{:?}", adapter.get_info());
        let presenting_info = adapter.get_info();
        let backend = presenting_info.backend;

        let scene_format = scene::scene_buffer_format(
            adapter.get_texture_format_features(TextureFormat::Rgba16Float),
        );
        let msaa_samples = if adapter
            .get_texture_format_features(scene_format)
            .flags
            .sample_count_supported(4)
            && adapter
                .get_texture_format_features(TextureFormat::Depth32Float)
                .flags
                .sample_count_supported(4)
        {
            4
        } else {
            1
        };
        let config = profile_scope!("renderer.init.surface_config", {
            let caps = surface.get_capabilities(&adapter);
            let (format, color_space) =
                scene::presentation_target(&caps, scene_format == TextureFormat::Rgba16Float)
                    .expect("窗口表面不支持任何纹理格式");
            let mut config = surface
                .get_default_config(&adapter, size.width.max(1), size.height.max(1))
                .expect("窗口表面不支持任何纹理格式");
            config.format = format;
            config.color_space = color_space;
            // 调整区要透出桌面与窗口阴影，表面必须使用能保留 alpha 的合成方式。
            config.alpha_mode = if caps
                .alpha_modes
                .contains(&CompositeAlphaMode::PreMultiplied)
            {
                CompositeAlphaMode::PreMultiplied
            } else if caps
                .alpha_modes
                .contains(&CompositeAlphaMode::PostMultiplied)
            {
                CompositeAlphaMode::PostMultiplied
            } else {
                CompositeAlphaMode::Opaque
            };
            // 呈现与显示器刷新同步：取图像会等到下一个刷新周期，界面随之每次刷新只出一帧。
            config.present_mode = PresentMode::Fifo;
            surface.configure(&device, &config);
            config
        });
        let display = surface.display_hdr_info(&adapter);
        let peak = scene::tone_map_peak(config.color_space, &display);
        log::info!(
            "surface: {:?} / {:?}, tone map peak: {peak}, display HDR: {display:?}",
            config.format,
            config.color_space,
        );

        let (bind_group_layout, trace_pipeline) =
            profile_scope!("renderer.init.present_pipeline", {
                let shader = device.create_shader_module(ShaderModuleDescriptor {
                    label: Some("path tracing presentation"),
                    source: ShaderSource::Wgsl(include_str!("present.wgsl").into()),
                });
                let bind_group_layout =
                    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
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
                            format: scene_format,
                            blend: Some(BlendState::REPLACE),
                            write_mask: ColorWrites::ALL,
                        })],
                    }),
                    multiview_mask: None,
                    cache: None,
                });
                (bind_group_layout, pipeline)
            });
        let viewport = Viewport::from_size(config.width, config.height);
        let backdrop_pipeline = profile_scope!("renderer.init.backdrop_pipeline", {
            let backdrop_shader = device.create_shader_module(ShaderModuleDescriptor {
                label: Some("content backdrop"),
                source: ShaderSource::Wgsl(include_str!("backdrop.wgsl").into()),
            });
            device.create_render_pipeline(&RenderPipelineDescriptor {
                label: Some("content backdrop"),
                layout: None,
                vertex: VertexState {
                    module: &backdrop_shader,
                    entry_point: Some("vs_main"),
                    compilation_options: PipelineCompilationOptions::default(),
                    buffers: &[],
                },
                primitive: PrimitiveState::default(),
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(FragmentState {
                    module: &backdrop_shader,
                    entry_point: Some("fs_main"),
                    compilation_options: PipelineCompilationOptions::default(),
                    targets: &[Some(ColorTargetState {
                        format: scene_format,
                        blend: Some(BlendState::REPLACE),
                        write_mask: ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        });
        let screen_buffer = profile_scope!("renderer.init.screen_buffer", {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("screen dimensions"),
                contents: bytemuck::bytes_of(&screen_uniform(&viewport)),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            })
        });
        let gui_renderer = profile_scope!("renderer.init.gui", {
            GuiRenderer::new(
                &device,
                scene_format,
                config.width,
                config.height,
                cbl_uifw::render::supported_sample_count(&adapter),
            )
        });
        let overlay_renderer = profile_scope!("renderer.init.overlay", {
            OverlayRenderer::new(&device, scene_format, msaa_samples)
        });
        let raster_renderer = profile_scope!("renderer.init.raster", {
            RasterRenderer::new(&device, scene_format, msaa_samples)
        });
        let layers = profile_scope!("renderer.init.layers", {
            LayeredTarget::new(
                &device,
                scene_format,
                msaa_samples,
                config.width,
                config.height,
            )
        });
        let output_layout = profile_scope!("renderer.init.output_layout", {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("surface output"),
                entries: &[BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Float { filterable: false },
                        view_dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                }],
            })
        });
        let hdr_target = profile_scope!("renderer.init.scene", {
            SceneTarget::new(
                &device,
                &output_layout,
                scene_format,
                config.width,
                config.height,
            )
        });
        let output_pipeline = profile_scope!("renderer.init.output_pipeline", {
            let shader = device.create_shader_module(ShaderModuleDescriptor {
                label: Some("surface output"),
                source: ShaderSource::Wgsl(include_str!("output.wgsl").into()),
            });
            let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
                label: Some("surface output"),
                bind_group_layouts: &[Some(&output_layout)],
                immediate_size: 0,
            });
            device.create_render_pipeline(&RenderPipelineDescriptor {
                label: Some("surface output"),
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
                    entry_point: Some(scene::output_entry_point(config.color_space)),
                    compilation_options: PipelineCompilationOptions {
                        constants: &[("SDR_WHITE_NITS", f64::from(scene::SDR_WHITE_NITS))],
                        ..Default::default()
                    },
                    targets: &[Some(ColorTargetState {
                        format: config.format,
                        blend: Some(BlendState::REPLACE),
                        write_mask: ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        });
        let gpu_profiler = GpuProfiler::disabled();
        let profiler_pending = {
            let (sender, receiver) = std::sync::mpsc::channel();
            let device = device.clone();
            let queue = queue.clone();
            let handle = handle.clone();
            let context_name = presenting_info.name.clone();
            handle.spawn_blocking(move || {
                let profiler = profile_scope!("renderer.init.gpu_profiler", {
                    GpuProfiler::new(
                        &device,
                        &queue,
                        cbl_path_tracer::gpu_regions!(
                            "gpu.present",
                            "gpu.overlay",
                            "gpu.raster",
                            "gpu.composite",
                            "gpu.gui",
                            "gpu.output",
                        ),
                        backend,
                        &context_name,
                    )
                });
                let _ = sender.send(profiler);
            });
            receiver
        };

        (
            Self {
                gpu: GpuSurface {
                    surface,
                    device: device.clone(),
                    queue: queue.clone(),
                    config,
                },
                layout: Viewports {
                    world: viewport,
                    content: viewport,
                },
                output: OutputPass {
                    format: scene_format,
                    target: hdr_target,
                    layout: output_layout,
                    pipeline: output_pipeline,
                },
                composition: CompositionPass {
                    trace_pipeline,
                    backdrop_pipeline,
                    bind_group_layout,
                    screen_buffer,
                    present_cache: Vec::new(),
                },
                renderers: LayerRenderers {
                    gui: gui_renderer,
                    overlay: overlay_renderer,
                    raster: raster_renderer,
                    targets: layers,
                },
                profiler: GpuProfilerState {
                    profiler: gpu_profiler,
                    pending: Some(profiler_pending),
                },
                pacing,
            },
            PresentedGpu {
                backend,
                info: presenting_info,
                device,
                queue,
                compute,
                tone_map_peak: peak,
            },
        )
    }

    /// 跟随窗口尺寸重建表面配置；宽或高为 0（最小化）时忽略。
    ///
    /// 视口与内容矩形都重置为整个窗口，随后应由 [`Presenter::set_viewport`] 与
    /// [`Presenter::set_content`] 提交实际矩形。
    pub fn resize(&mut self, width: u32, height: u32) {
        if width == 0
            || height == 0
            || (self.gpu.config.width == width && self.gpu.config.height == height)
        {
            return;
        }
        profile_scope!("renderer.resize", {
            self.gpu.config.width = width;
            self.gpu.config.height = height;
            self.gpu
                .surface
                .configure(&self.gpu.device, &self.gpu.config);
            self.output.target = SceneTarget::new(
                &self.gpu.device,
                &self.output.layout,
                self.output.format,
                width,
                height,
            );
            self.renderers.gui.resize(&self.gpu.device, width, height);
            self.renderers
                .targets
                .resize(&self.gpu.device, width, height);
            self.set_viewport(Viewport::from_size(width, height));
            self.layout.content = Viewport::from_size(width, height);
        });
    }

    /// 供取出下一张表面纹理的阻塞任务使用。
    pub(crate) fn surface(&self) -> Arc<Surface<'static>> {
        self.gpu.surface.clone()
    }

    /// 按当前配置重建表面；取图返回 `Outdated`/`Lost` 后调用。
    ///
    /// # Panics
    ///
    /// 调用时仍有 [`wgpu::SurfaceTexture`] 存活会 panic；调用方需先丢弃已取到的纹理。
    pub(crate) fn reconfigure(&mut self) {
        profile_scope!("renderer.reconfigure");
        self.gpu
            .surface
            .configure(&self.gpu.device, &self.gpu.config);
    }

    /// 设置世界画面在窗口中的物理像素矩形，并更新呈现用的尺寸与偏移。
    pub(crate) fn set_viewport(&mut self, viewport: Viewport) {
        self.layout.world = viewport.clamp(self.gpu.config.width, self.gpu.config.height);
        self.gpu.queue.write_buffer(
            &self.composition.screen_buffer,
            0,
            bytemuck::bytes_of(&screen_uniform(&self.layout.world)),
        );
    }

    /// 设置外壳内容在窗口中的物理像素矩形；世界画面与界面之外的部分保持透明。
    pub(crate) fn set_content(&mut self, content: [u32; 4]) {
        self.layout.content =
            Viewport::from_array(content).clamp(self.gpu.config.width, self.gpu.config.height);
    }

    /// 当前表面配置的物理像素尺寸。
    pub(crate) fn window_size(&self) -> (u32, u32) {
        (self.gpu.config.width, self.gpu.config.height)
    }

    /// 把已取到的表面纹理绘制为给定的世界帧；取图与等待垂直同步都在阻塞任务里完成，
    /// 这里不再阻塞。`path_frame` 同时决定路径追踪画面、引导线与光栅层使用的相机。
    pub fn render(
        &mut self,
        gui_layer: Option<&GuiLayer>,
        raster_frame: &RasterFrame,
        path_frame: Option<&LatestFrame>,
        frame: SurfaceTexture,
    ) {
        profile_scope!("renderer.render");
        if let Some(receiver) = self.profiler.pending.as_ref()
            && let Ok(profiler) = receiver.try_recv()
        {
            self.profiler.profiler = profiler;
            self.profiler.pending = None;
        }
        let surface_view = profile_scope!("renderer.create_view", {
            frame.texture.create_view(&TextureViewDescriptor::default())
        });
        let bind_group = profile_scope!("renderer.present_bind_group", {
            path_frame
                .filter(|frame| {
                    frame.width == self.layout.world.width
                        && frame.height == self.layout.world.height
                })
                .map(|frame| self.create_present_bind_group(frame))
        });
        let gui_vertices = gui_layer.map_or(&[][..], GuiLayer::vertices);

        let mut encoder = profile_scope!("renderer.command_encoder", {
            self.gpu
                .device
                .create_command_encoder(&CommandEncoderDescriptor {
                    label: Some("presentation"),
                })
        });
        self.profiler.profiler.begin_frame();
        self.profiler.profiler.begin_region(&mut encoder, 0);
        profile_scope!("renderer.backdrop_and_trace_pass", {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("content backdrop and latest path tracing result"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &self.output.target.view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: Operations {
                        load: LoadOp::Clear(Color::TRANSPARENT),
                        store: StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            // 外壳内容先铺一层不透明底色：调整区之外保持透明，世界画面未就绪时内容也不会透出桌面。
            pass.set_scissor_rect(
                self.layout.content.x,
                self.layout.content.y,
                self.layout.content.width,
                self.layout.content.height,
            );
            pass.set_pipeline(&self.composition.backdrop_pipeline);
            pass.draw(0..3, 0..1);
            if let Some(bind_group) = &bind_group {
                pass.set_viewport(
                    self.layout.world.x as f32,
                    self.layout.world.y as f32,
                    self.layout.world.width as f32,
                    self.layout.world.height as f32,
                    0.0,
                    1.0,
                );
                pass.set_scissor_rect(
                    self.layout.world.x,
                    self.layout.world.y,
                    self.layout.world.width,
                    self.layout.world.height,
                );
                pass.set_pipeline(&self.composition.trace_pipeline);
                pass.set_bind_group(0, bind_group, &[]);
                pass.draw(0..3, 0..1);
            }
        });
        self.profiler.profiler.end_region(&mut encoder, 0);
        let mut first_layer_pass = true;
        if let Some(frame) = path_frame
            && frame.width == self.layout.world.width
            && frame.height == self.layout.world.height
            && let Some(guides) = &frame.guides
        {
            self.profiler.profiler.begin_region(&mut encoder, 1);
            profile_scope!("renderer.overlay_pass", {
                let drew = self.renderers.overlay.draw(
                    &self.gpu.device,
                    &self.gpu.queue,
                    &mut encoder,
                    &self.renderers.targets,
                    first_layer_pass,
                    OverlayFrame {
                        guides,
                        display: &frame.pixels,
                        width: frame.width,
                        height: frame.height,
                        origin: [self.layout.world.x, self.layout.world.y],
                    },
                );
                first_layer_pass &= !drew;
            });
            self.profiler.profiler.end_region(&mut encoder, 1);
        }
        self.profiler.profiler.begin_region(&mut encoder, 2);
        profile_scope!("renderer.raster_pass", {
            let drew = self.renderers.raster.draw(
                &self.gpu.device,
                &self.gpu.queue,
                &mut encoder,
                &self.renderers.targets,
                first_layer_pass,
                raster_frame,
            );
            first_layer_pass &= !drew;
        });
        self.profiler.profiler.end_region(&mut encoder, 2);
        if !first_layer_pass {
            self.profiler.profiler.begin_region(&mut encoder, 3);
            profile_scope!("renderer.composite_pass", {
                self.renderers
                    .targets
                    .composite(&mut encoder, &self.output.target.view);
            });
            self.profiler.profiler.end_region(&mut encoder, 3);
        }
        if gui_layer.is_some() {
            self.profiler.profiler.begin_region(&mut encoder, 4);
            profile_scope!("renderer.gui_pass", {
                self.renderers.gui.draw(
                    &self.gpu.device,
                    &self.gpu.queue,
                    &mut encoder,
                    &self.output.target.view,
                    gui_vertices,
                );
            });
            self.profiler.profiler.end_region(&mut encoder, 4);
        }
        self.profiler.profiler.begin_region(&mut encoder, 5);
        profile_scope!("renderer.output_pass", {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("surface output"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &surface_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: Operations {
                        load: LoadOp::Clear(Color::TRANSPARENT),
                        store: StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.output.pipeline);
            pass.set_bind_group(0, &self.output.target.bind_group, &[]);
            pass.draw(0..3, 0..1);
        });
        self.profiler.profiler.end_region(&mut encoder, 5);
        profile_scope!("renderer.gpu_queries", {
            self.profiler.profiler.finish(&mut encoder);
        });
        profile_scope!("renderer.submit", {
            self.gpu.queue.submit([encoder.finish()]);
        });
        self.profiler.profiler.submitted();
        profile_scope!("renderer.present", {
            self.gpu.queue.present(frame);
        });
        profile_scope!("renderer.pacing_frame_presented", {
            self.pacing.frame_presented();
        });
        if self.profiler.profiler.is_timing() {
            profile_scope!("renderer.gpu_readback", {
                let _ = self.gpu.device.poll(wgpu::PollType::Poll);
                profile_scope!("renderer.pacing_record_present_gpu", {
                    for timing in self.profiler.profiler.take_timings() {
                        if let Some(span) = timing.span {
                            self.pacing.record_present_gpu_time(span);
                        }
                    }
                });
            });
        }
    }

    fn create_present_bind_group(&mut self, frame: &LatestFrame) -> BindGroup {
        if let Some((_, bind_group)) = self
            .composition
            .present_cache
            .iter()
            .find(|(pixels, _)| Arc::ptr_eq(pixels, &frame.pixels))
        {
            return bind_group.clone();
        }
        let bind_group = self
            .gpu
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("latest path tracing result"),
                layout: &self.composition.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: frame.pixels.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.composition.screen_buffer.as_entire_binding(),
                    },
                ],
            });
        if self.composition.present_cache.len() >= PRESENT_CACHE_CAPACITY {
            self.composition.present_cache.remove(0);
        }
        self.composition
            .present_cache
            .push((frame.pixels.clone(), bind_group.clone()));
        bind_group
    }
}

#[cfg(test)]
mod tests;
