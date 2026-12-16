//! 呈现器：表面与交换链、HDR 场景缓冲、内容底色、界面绘制与最终输出。

use std::{cell::RefCell, rc::Rc, sync::Arc};

use cbl_path_tracer::{GpuProfiler, PresentPacing};
use cbl_uifw::render::GuiRenderer;
use tokio::runtime::Handle;
use wgpu::{
    BindGroupLayout, BindGroupLayoutEntry, BindingType, BlendState, Color, ColorTargetState,
    ColorWrites, CommandEncoderDescriptor, CompositeAlphaMode, Device, FragmentState, Instance,
    LoadOp, Operations, PipelineCompilationOptions, PipelineLayoutDescriptor, PowerPreference,
    PresentMode, PrimitiveState, Queue, RenderPassColorAttachment, RenderPassDescriptor,
    RenderPipeline, RenderPipelineDescriptor, RequestAdapterOptions, ShaderModuleDescriptor,
    ShaderSource, ShaderStages, StoreOp, Surface, SurfaceConfiguration, SurfaceTexture,
    TextureFormat, TextureSampleType, TextureViewDescriptor, TextureViewDimension, VertexState,
};
use winit::window::Window;

use crate::{
    gui::GuiLayer,
    profile::profile_scope,
    renderer::{
        Viewport,
        gpu::{self, GpuPrewarm, PresentedGpu},
        scene::{self, SceneTarget},
    },
};

/// 呈现表面及其 GPU 设备、队列与交换链配置。
struct GpuSurface {
    surface: Arc<Surface<'static>>,
    device: Arc<Device>,
    queue: Arc<Queue>,
    config: SurfaceConfiguration,
}

/// 线性 HDR 场景缓冲及其输出管线。
struct OutputPass {
    format: TextureFormat,
    target: SceneTarget,
    layout: BindGroupLayout,
    pipeline: RenderPipeline,
}

/// GPU 计时器：当前实例与后台线程正在创建的替换实例。
struct GpuProfilerState {
    profiler: Rc<RefCell<GpuProfiler>>,
    pending: Option<std::sync::mpsc::Receiver<GpuProfiler>>,
}

/// 创建自定义渲染管线所需的呈现设备资源。
pub(crate) struct PipelineResources {
    pub(crate) device: Arc<Device>,
    pub(crate) scene_format: TextureFormat,
    pub(crate) msaa_samples: u32,
    pub(crate) profiler: Rc<RefCell<GpuProfiler>>,
}

pub struct Presenter {
    gpu: GpuSurface,
    /// 外壳内容（窗口调整区以内），用来给界面衬不透明底色。
    content: Viewport,
    output: OutputPass,
    backdrop_pipeline: RenderPipeline,
    gui: GuiRenderer,
    msaa_samples: u32,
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
        let gui_renderer = profile_scope!("renderer.init.gui", {
            GuiRenderer::new(
                &device,
                scene_format,
                config.width,
                config.height,
                cbl_uifw::render::supported_sample_count(&adapter),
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
        let profiler = Rc::new(RefCell::new(GpuProfiler::disabled()));
        let content = Viewport::from_size(config.width, config.height);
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
                content,
                output: OutputPass {
                    format: scene_format,
                    target: hdr_target,
                    layout: output_layout,
                    pipeline: output_pipeline,
                },
                backdrop_pipeline,
                gui: gui_renderer,
                msaa_samples,
                profiler: GpuProfilerState {
                    profiler,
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
    /// 内容矩形重置为整个窗口，随后应由 [`Presenter::set_content`] 提交实际矩形。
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
            self.gui.resize(&self.gpu.device, width, height);
            self.content = Viewport::from_size(width, height);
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

    /// 设置外壳内容在窗口中的物理像素矩形；世界画面与界面之外的部分保持透明。
    pub(crate) fn set_content(&mut self, content: [u32; 4]) {
        self.content =
            Viewport::from_array(content).clamp(self.gpu.config.width, self.gpu.config.height);
    }

    /// 取得创建自定义渲染管线所需的设备资源。
    pub(crate) fn pipeline_resources(&self) -> PipelineResources {
        PipelineResources {
            device: self.gpu.device.clone(),
            scene_format: self.output.format,
            msaa_samples: self.msaa_samples,
            profiler: self.profiler.profiler.clone(),
        }
    }

    /// 当前表面配置的物理像素尺寸。
    pub(crate) fn window_size(&self) -> (u32, u32) {
        (self.gpu.config.width, self.gpu.config.height)
    }

    /// 把已取到的表面纹理绘制并呈现；取图与等待垂直同步都在阻塞任务里完成，这里不再阻塞。
    ///
    /// 界面控件树交给 [`GuiRenderer::render`] 按控件树先序绘制；没有界面时只画内容底色。
    pub fn render(&mut self, gui_layer: Option<&mut GuiLayer>, frame: SurfaceTexture) {
        profile_scope!("renderer.render");
        if let Some(receiver) = self.profiler.pending.as_ref()
            && let Ok(profiler) = receiver.try_recv()
        {
            *self.profiler.profiler.borrow_mut() = profiler;
            self.profiler.pending = None;
        }
        let surface_view = profile_scope!("renderer.create_view", {
            frame.texture.create_view(&TextureViewDescriptor::default())
        });

        let mut encoder = profile_scope!("renderer.command_encoder", {
            self.gpu
                .device
                .create_command_encoder(&CommandEncoderDescriptor {
                    label: Some("presentation"),
                })
        });
        self.profiler.profiler.borrow_mut().begin_frame();
        profile_scope!("renderer.backdrop_pass", {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("content backdrop"),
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
                self.content.x,
                self.content.y,
                self.content.width,
                self.content.height,
            );
            pass.set_pipeline(&self.backdrop_pipeline);
            pass.draw(0..3, 0..1);
        });
        if let Some(gui) = gui_layer {
            self.profiler
                .profiler
                .borrow_mut()
                .begin_region(&mut encoder, 4);
            profile_scope!("renderer.gui_pass", {
                self.gui.render(
                    &self.gpu.device,
                    &self.gpu.queue,
                    &mut encoder,
                    &self.output.target.view,
                    gui.ui_mut(),
                );
            });
            self.profiler
                .profiler
                .borrow_mut()
                .end_region(&mut encoder, 4);
        }
        self.profiler
            .profiler
            .borrow_mut()
            .begin_region(&mut encoder, 5);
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
        self.profiler
            .profiler
            .borrow_mut()
            .end_region(&mut encoder, 5);
        profile_scope!("renderer.gpu_queries", {
            self.profiler.profiler.borrow_mut().finish(&mut encoder);
        });
        profile_scope!("renderer.submit", {
            self.gpu.queue.submit([encoder.finish()]);
        });
        self.profiler.profiler.borrow_mut().submitted();
        profile_scope!("renderer.present", {
            self.gpu.queue.present(frame);
        });
        profile_scope!("renderer.pacing_frame_presented", {
            self.pacing.frame_presented();
        });
        if self.profiler.profiler.borrow().is_timing() {
            profile_scope!("renderer.gpu_readback", {
                let _ = self.gpu.device.poll(wgpu::PollType::Poll);
                profile_scope!("renderer.pacing_record_present_gpu", {
                    let timings = self.profiler.profiler.borrow_mut().take_timings();
                    for timing in timings {
                        if let Some(span) = timing.span {
                            self.pacing.record_present_gpu_time(span);
                        }
                    }
                });
            });
        }
    }
}
