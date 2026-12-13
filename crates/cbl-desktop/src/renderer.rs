//! 呈现层的 wgpu 资源：把世界任务产出的最新帧绘制到窗口表面。
//!
//! 世界画面由三层叠加而成：底层是路径追踪结果，中间是空间引导线覆盖层，最上层是与路径追踪
//! 完全独立的光栅层（编辑把手与世界三向轴）。三层都取自同一个已发布世界帧的相机快照，
//! 相机移动时不会相对画面滑动。引导线与光栅层共用多重采样离屏缓冲，解析后按预乘 alpha 叠到
//! 一张线性 HDR 场景缓冲，再由输出管线编码成表面色彩空间要求的信号：HDR10（PQ）、scRGB 或
//! SDR，按硬件能力选择。

mod layers;
mod overlay;
pub(crate) mod raster;

use cbl_path_tracer::{GpuProfiler, LatestFrame};
use cbl_uifw::render::GuiRenderer;
use std::sync::Arc;

use tokio::runtime::Handle;
use wgpu::{
    Backend, Backends, BindGroup, BindGroupLayout, BindGroupLayoutEntry, BindingResource,
    BindingType, BlendState, Buffer, BufferBindingType, Color, ColorTargetState, ColorWrites,
    CommandEncoderDescriptor, CompositeAlphaMode, CurrentSurfaceTexture, Device, DeviceDescriptor,
    DisplayHdrInfo, Extent3d, Features, FragmentState, Instance, LoadOp, Operations,
    PipelineCompilationOptions, PipelineLayoutDescriptor, PowerPreference, PresentMode,
    PrimitiveState, Queue, RenderPassColorAttachment, RenderPassDescriptor, RenderPipeline,
    RenderPipelineDescriptor, RequestAdapterOptions, ShaderModuleDescriptor, ShaderSource,
    ShaderStages, StoreOp, Surface, SurfaceCapabilities, SurfaceColorSpace, SurfaceColorSpaces,
    SurfaceConfiguration, SurfaceTexture, Texture, TextureDescriptor, TextureDimension,
    TextureFormat, TextureFormatFeatureFlags, TextureFormatFeatures, TextureSampleType,
    TextureUsages, TextureView, TextureViewDescriptor, TextureViewDimension, VertexState,
    util::DeviceExt,
};
use winit::window::Window;

use crate::{
    gui::GuiLayer,
    profile::profile_scope,
    renderer::{
        layers::LayeredTarget,
        overlay::{OverlayFrame, OverlayRenderer},
        raster::{RasterFrame, RasterRenderer},
    },
};

/// 后台阻塞任务发回事件循环的用户事件。
pub(crate) enum UserEvent {
    /// 表面纹理的获取结果；取图可能阻塞到垂直同步，因此在阻塞任务里完成。
    SurfaceFrame(CurrentSurfaceTexture),
    /// 后台构建好的画笔；主线程用它建立 GUI 控件树。
    GuiReady(Box<cbl_uifw::Painter>),
}

/// 呈现阶段的 GPU 测量区间，名称即 Tracy 中的 GPU zone 名。
const GPU_REGIONS: &[&str] = &[
    "gpu.present",
    "gpu.overlay",
    "gpu.raster",
    "gpu.composite",
    "gpu.gui",
    "gpu.output",
];

#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct ScreenUniform {
    /// `xy` 是路径追踪画面的物理像素尺寸，`zw` 是它在窗口中的左上角偏移。
    size: [u32; 4],
}

/// 窗口中的一块物理像素矩形。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Viewport {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl Viewport {
    fn from_size(width: u32, height: u32) -> Self {
        Self {
            x: 0,
            y: 0,
            width: width.max(1),
            height: height.max(1),
        }
    }

    /// 收进 `width`×`height` 的窗口内，宽高至少为 1。
    fn clamp(self, width: u32, height: u32) -> Self {
        let x = self.x.min(width.saturating_sub(1));
        let y = self.y.min(height.saturating_sub(1));
        Self {
            x,
            y,
            width: self.width.clamp(1, width.saturating_sub(x).max(1)),
            height: self.height.clamp(1, height.saturating_sub(y).max(1)),
        }
    }

    fn from_array(rect: [u32; 4]) -> Self {
        Self {
            x: rect[0],
            y: rect[1],
            width: rect[2],
            height: rect[3],
        }
    }
}

/// 呈现层初始化后交给世界任务的 GPU 资源。
pub(crate) struct PresentedGpu {
    pub backend: Backend,
    pub info: wgpu::AdapterInfo,
    pub device: Arc<Device>,
    pub queue: Arc<Queue>,
    /// 其余 GPU 的计算设备；后台线程创建完成后一次性发来。
    pub compute: std::sync::mpsc::Receiver<Vec<ComputeGpu>>,
    /// 色调映射的目标峰值，相对 SDR 白；路径追踪按它逐样本映射。
    pub tone_map_peak: f32,
}

/// 一块参与采样的非呈现 GPU 及其计算设备。
pub(crate) struct ComputeGpu {
    pub name: String,
    pub device: Device,
    pub queue: Queue,
}

/// 窗口就绪前在后台线程创建好的呈现资源；不含表面与交换链。
///
/// [`Presenter::new`] 用它跳过实例、适配器与设备的等待；创建失败或与表面不兼容时退回完整初始化。
pub(crate) struct GpuPrewarm {
    instance: Instance,
    adapter: wgpu::Adapter,
    device: Device,
    queue: Queue,
    compute: std::sync::mpsc::Receiver<Vec<ComputeGpu>>,
}

impl GpuPrewarm {
    /// 创建呈现 GPU 的实例、适配器与设备；任何一步失败都返回 `None`。
    ///
    /// 选定呈现适配器后立即并行准备其余 GPU 的计算设备。不接触窗口，因此可以在事件循环
    /// 启动前于阻塞线程运行；`handle` 只用于驱动 wgpu 的异步初始化。
    pub(crate) fn create(handle: &Handle) -> Option<Self> {
        let instance = profile_scope!("gpu_prewarm.instance", { Instance::default() });
        let adapter = profile_scope!("gpu_prewarm.adapter", {
            handle
                .block_on(instance.request_adapter(&RequestAdapterOptions {
                    power_preference: PowerPreference::HighPerformance,
                    compatible_surface: None,
                    force_fallback_adapter: false,
                    ..Default::default()
                }))
                .ok()?
        });
        let info = adapter.get_info();
        // GL 的实例与其表面上下文有线程亲和性，仍留在事件循环线程完整初始化。
        if info.backend == Backend::Gl {
            return None;
        }
        let compute = spawn_compute_devices(handle, instance.clone(), info);
        let (device, queue) = profile_scope!("gpu_prewarm.device", {
            handle
                .block_on(adapter.request_device(&presentation_device_descriptor(&adapter)))
                .ok()?
        });
        Some(Self {
            instance,
            adapter,
            device,
            queue,
            compute,
        })
    }
}

pub struct Presenter {
    surface: Arc<Surface<'static>>,
    device: Arc<Device>,
    queue: Arc<Queue>,
    config: SurfaceConfiguration,
    /// 世界画面在窗口中的物理像素矩形。
    viewport: Viewport,
    /// 外壳内容（窗口调整区以内）的物理像素矩形，用来给世界画面衬不透明底色。
    content: Viewport,
    pipeline: RenderPipeline,
    backdrop_pipeline: RenderPipeline,
    bind_group_layout: BindGroupLayout,
    /// 线性 HDR 场景缓冲的格式，随适配器能力确定。
    scene_format: TextureFormat,
    /// 所有内容先画到这张线性 HDR 缓冲，再由输出管线编码成表面色彩空间的信号。
    scene: SceneTarget,
    output_layout: BindGroupLayout,
    output_pipeline: RenderPipeline,
    screen_buffer: Buffer,
    gui_renderer: GuiRenderer,
    overlay_renderer: OverlayRenderer,
    raster_renderer: RasterRenderer,
    layers: LayeredTarget,
    gpu_profiler: GpuProfiler,
    /// 后台线程正在创建的 GPU 计时器；就绪后在下一次绘制时替换。
    profiler_pending: Option<std::sync::mpsc::Receiver<GpuProfiler>>,
    /// 呈现绑定组按像素缓冲缓存；两套历史缓冲交替使用，因此保留少量条目。
    present_cache: Vec<(Arc<Buffer>, BindGroup)>,
}

impl Presenter {
    /// 为窗口创建表面与显示管线，并把共享设备/队列交给调用方用于后台路径追踪。
    ///
    /// `prewarm` 是窗口就绪前在后台线程建好的呈现资源；适配器与表面不兼容或创建失败时，
    /// 退回在当前线程完成完整初始化。`handle` 用来驱动 wgpu 的异步初始化，调用线程不能处于
    /// 异步上下文中。
    ///
    /// # Panics
    ///
    /// 窗口无法作为渲染目标、系统没有可用的图形适配器，或设备创建失败时 panic。
    pub fn new(
        window: Arc<Window>,
        prewarm: Option<GpuPrewarm>,
        handle: &Handle,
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
                        .block_on(adapter.request_device(&presentation_device_descriptor(&adapter)))
                        .expect("无法创建图形设备")
                });
                let compute = spawn_compute_devices(handle, instance, adapter.get_info());
                (surface, adapter, Arc::new(device), Arc::new(queue), compute)
            }
        };
        let surface = Arc::new(surface);
        log::info!("{:?}", adapter.get_info());
        let presenting_info = adapter.get_info();
        let backend = presenting_info.backend;

        let scene_format =
            scene_buffer_format(adapter.get_texture_format_features(TextureFormat::Rgba16Float));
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
                presentation_target(&caps, scene_format == TextureFormat::Rgba16Float)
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
        let peak = tone_map_peak(config.color_space, &display);
        log::info!(
            "surface: {:?} / {:?}, tone map peak: {peak}, display HDR: {display:?}",
            config.format,
            config.color_space,
        );

        let (bind_group_layout, pipeline) = profile_scope!("renderer.init.present_pipeline", {
            let shader = device.create_shader_module(ShaderModuleDescriptor {
                label: Some("path tracing presentation"),
                source: ShaderSource::Wgsl(include_str!("renderer/present.wgsl").into()),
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
                source: ShaderSource::Wgsl(include_str!("renderer/backdrop.wgsl").into()),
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
            GuiRenderer::new(&device, scene_format, config.width, config.height)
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
        let scene = profile_scope!("renderer.init.scene", {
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
                source: ShaderSource::Wgsl(include_str!("renderer/output.wgsl").into()),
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
                    entry_point: Some(output_entry_point(config.color_space)),
                    compilation_options: PipelineCompilationOptions {
                        constants: &[("SDR_WHITE_NITS", f64::from(SDR_WHITE_NITS))],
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
                    GpuProfiler::new(&device, &queue, GPU_REGIONS, backend, &context_name)
                });
                let _ = sender.send(profiler);
            });
            receiver
        };

        (
            Self {
                surface,
                device: device.clone(),
                queue: queue.clone(),
                config,
                viewport,
                content: viewport,
                pipeline,
                backdrop_pipeline,
                bind_group_layout,
                scene_format,
                scene,
                output_layout,
                output_pipeline,
                screen_buffer,
                gui_renderer,
                overlay_renderer,
                raster_renderer,
                layers,
                gpu_profiler,
                profiler_pending: Some(profiler_pending),
                present_cache: Vec::new(),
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
        if width == 0 || height == 0 || (self.config.width == width && self.config.height == height)
        {
            return;
        }
        profile_scope!("renderer.resize", {
            self.config.width = width;
            self.config.height = height;
            self.surface.configure(&self.device, &self.config);
            self.scene = SceneTarget::new(
                &self.device,
                &self.output_layout,
                self.scene_format,
                width,
                height,
            );
            self.gui_renderer.resize(&self.device, width, height);
            self.layers.resize(&self.device, width, height);
            self.set_viewport(Viewport::from_size(width, height));
            self.content = Viewport::from_size(width, height);
        });
    }

    /// 供取出下一张表面纹理的阻塞任务使用。
    pub(crate) fn surface(&self) -> Arc<Surface<'static>> {
        self.surface.clone()
    }

    /// 按当前配置重建表面；取图返回 `Outdated`/`Lost` 后调用。
    ///
    /// # Panics
    ///
    /// 调用时仍有 [`wgpu::SurfaceTexture`] 存活会 panic；调用方需先丢弃已取到的纹理。
    pub(crate) fn reconfigure(&mut self) {
        profile_scope!("renderer.reconfigure");
        self.surface.configure(&self.device, &self.config);
    }

    /// 设置世界画面在窗口中的物理像素矩形，并更新呈现用的尺寸与偏移。
    pub(crate) fn set_viewport(&mut self, viewport: Viewport) {
        self.viewport = viewport.clamp(self.config.width, self.config.height);
        self.queue.write_buffer(
            &self.screen_buffer,
            0,
            bytemuck::bytes_of(&screen_uniform(&self.viewport)),
        );
    }

    /// 设置外壳内容在窗口中的物理像素矩形；世界画面与界面之外的部分保持透明。
    pub(crate) fn set_content(&mut self, content: [u32; 4]) {
        self.content = Viewport::from_array(content).clamp(self.config.width, self.config.height);
    }

    /// 当前表面配置的物理像素尺寸。
    pub(crate) fn window_size(&self) -> (u32, u32) {
        (self.config.width, self.config.height)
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
        if let Some(receiver) = self.profiler_pending.as_ref()
            && let Ok(profiler) = receiver.try_recv()
        {
            self.gpu_profiler = profiler;
            self.profiler_pending = None;
        }
        let surface_view = profile_scope!("renderer.create_view", {
            frame
                .texture
                .create_view(&wgpu::TextureViewDescriptor::default())
        });
        let bind_group = profile_scope!("renderer.present_bind_group", {
            path_frame
                .filter(|frame| {
                    frame.width == self.viewport.width && frame.height == self.viewport.height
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
        profile_scope!("renderer.backdrop_and_trace_pass", {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("content backdrop and latest path tracing result"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &self.scene.view,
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
            if let Some(bind_group) = &bind_group {
                pass.set_viewport(
                    self.viewport.x as f32,
                    self.viewport.y as f32,
                    self.viewport.width as f32,
                    self.viewport.height as f32,
                    0.0,
                    1.0,
                );
                pass.set_scissor_rect(
                    self.viewport.x,
                    self.viewport.y,
                    self.viewport.width,
                    self.viewport.height,
                );
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, bind_group, &[]);
                pass.draw(0..3, 0..1);
            }
        });
        self.gpu_profiler.end_region(&mut encoder, 0);
        let mut first_layer_pass = true;
        if let Some(frame) = path_frame
            && frame.width == self.viewport.width
            && frame.height == self.viewport.height
            && let Some(guides) = &frame.guides
        {
            self.gpu_profiler.begin_region(&mut encoder, 1);
            profile_scope!("renderer.overlay_pass", {
                let drew = self.overlay_renderer.draw(
                    &self.device,
                    &self.queue,
                    &mut encoder,
                    &self.layers,
                    first_layer_pass,
                    OverlayFrame {
                        guides,
                        display: &frame.pixels,
                        width: frame.width,
                        height: frame.height,
                        origin: [self.viewport.x, self.viewport.y],
                    },
                );
                first_layer_pass &= !drew;
            });
            self.gpu_profiler.end_region(&mut encoder, 1);
        }
        self.gpu_profiler.begin_region(&mut encoder, 2);
        profile_scope!("renderer.raster_pass", {
            let drew = self.raster_renderer.draw(
                &self.device,
                &self.queue,
                &mut encoder,
                &self.layers,
                first_layer_pass,
                raster_frame,
            );
            first_layer_pass &= !drew;
        });
        self.gpu_profiler.end_region(&mut encoder, 2);
        if !first_layer_pass {
            self.gpu_profiler.begin_region(&mut encoder, 3);
            profile_scope!("renderer.composite_pass", {
                self.layers.composite(&mut encoder, &self.scene.view);
            });
            self.gpu_profiler.end_region(&mut encoder, 3);
        }
        if gui_layer.is_some() {
            self.gpu_profiler.begin_region(&mut encoder, 4);
            profile_scope!("renderer.gui_pass", {
                self.gui_renderer
                    .draw(&self.device, &mut encoder, &self.scene.view, gui_vertices);
            });
            self.gpu_profiler.end_region(&mut encoder, 4);
        }
        self.gpu_profiler.begin_region(&mut encoder, 5);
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
            pass.set_pipeline(&self.output_pipeline);
            pass.set_bind_group(0, &self.scene.bind_group, &[]);
            pass.draw(0..3, 0..1);
        });
        self.gpu_profiler.end_region(&mut encoder, 5);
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
        if let Some((_, bind_group)) = self
            .present_cache
            .iter()
            .find(|(pixels, _)| Arc::ptr_eq(pixels, &frame.pixels))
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
            ],
        });
        self.present_cache
            .push((frame.pixels.clone(), bind_group.clone()));
        bind_group
    }
}

/// 呈现前的线性 HDR 画面缓冲。
///
/// 路径追踪、覆盖层与界面都画到这张缓冲上，混合发生在保留完整范围的线性空间；最后由输出
/// 管线一次性编码成表面色彩空间要求的信号，各管线不再各自做色彩空间转换。
struct SceneTarget {
    _texture: Texture,
    view: TextureView,
    bind_group: BindGroup,
}

impl SceneTarget {
    fn new(
        device: &Device,
        layout: &BindGroupLayout,
        format: TextureFormat,
        width: u32,
        height: u32,
    ) -> Self {
        let texture = device.create_texture(&TextureDescriptor {
            label: Some("linear HDR scene"),
            size: Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = texture.create_view(&TextureViewDescriptor::default());
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("linear HDR scene"),
            layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: BindingResource::TextureView(&view),
            }],
        });
        Self {
            _texture: texture,
            view,
            bind_group,
        }
    }
}

/// 场景缓冲的格式：优先保留完整动态范围的 16 位浮点，不能作为混合目标时退回 8 位。
fn scene_buffer_format(rgba16f: TextureFormatFeatures) -> TextureFormat {
    let usages = TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING;
    if rgba16f.allowed_usages.contains(usages)
        && rgba16f.flags.contains(TextureFormatFeatureFlags::BLENDABLE)
    {
        TextureFormat::Rgba16Float
    } else {
        TextureFormat::Rgba8Unorm
    }
}

/// 表面呈现用的纹理格式与色彩空间，按画面质量从高到低选择。
///
/// 首选 HDR10：`Rgb10a2Unorm` + `Bt2100Pq`，10 位、BT.2020 色域、PQ 绝对亮度。其次 scRGB：
/// `Rgba16Float` + `ExtendedSrgbLinear`，sRGB 基色的线性扩展范围。都不支持时退回 sRGB 格式的
/// SDR 输出。`hdr_range` 为 `false`（场景缓冲存不下超过 `1.0` 的值）时 HDR 色彩空间没有意义，
/// 直接走 SDR。表面与适配器不兼容（没有任何可用格式）时返回 `None`。
fn presentation_target(
    caps: &SurfaceCapabilities,
    hdr_range: bool,
) -> Option<(TextureFormat, SurfaceColorSpace)> {
    if hdr_range && let Some(format) = pq_format(caps) {
        return Some((format, SurfaceColorSpace::Bt2100Pq));
    }
    if hdr_range
        && caps
            .color_spaces(TextureFormat::Rgba16Float)
            .contains(SurfaceColorSpaces::EXTENDED_SRGB_LINEAR)
    {
        return Some((
            TextureFormat::Rgba16Float,
            SurfaceColorSpace::ExtendedSrgbLinear,
        ));
    }
    caps.formats
        .iter()
        .find(|format| format.has_srgb_suffix())
        .or_else(|| caps.formats.first())
        .map(|&format| (format, SurfaceColorSpace::Auto))
}

/// 能承载 PQ 的表面格式：10 位整型是标准载体，优先选它，其余按驱动报告的顺序。
fn pq_format(caps: &SurfaceCapabilities) -> Option<TextureFormat> {
    let pq = SurfaceColorSpaces::BT2100_PQ;
    if caps.color_spaces(TextureFormat::Rgb10a2Unorm).contains(pq) {
        return Some(TextureFormat::Rgb10a2Unorm);
    }
    caps.format_capabilities
        .iter()
        .find(|format| format.color_spaces.contains(pq))
        .map(|format| format.format)
}

/// 输出着色器里把线性场景缓冲编码成目标色彩空间的入口。
fn output_entry_point(color_space: SurfaceColorSpace) -> &'static str {
    match color_space {
        SurfaceColorSpace::Bt2100Pq => "fs_pq",
        _ => "fs_linear",
    }
}

/// BT.2408 的图形参考白亮度，nits；线性辐射 `1.0` 按它换算成绝对亮度。
const SDR_WHITE_NITS: f32 = 203.0;

/// 拿不到显示余量时，HDR 输出按 4 倍 SDR 白的目标峰值做色调映射。
const DEFAULT_HDR_PEAK: f32 = 4.0;
/// 色调映射峰值的上限，避免异常余量把画面压得过暗。
const MAX_TONE_MAP_PEAK: f32 = 16.0;

/// 色调映射的目标峰值，相对 SDR 白。
///
/// 优先用系统报告的显示余量；拿不到时 SDR 输出按 `1.0`，HDR 输出按 [`DEFAULT_HDR_PEAK`]，
/// 否则 HDR 信号只能压到 SDR 白。峰值在初始化时确定，之后不随系统 HDR 开关变化。
fn tone_map_peak(color_space: SurfaceColorSpace, display: &DisplayHdrInfo) -> f32 {
    let fallback = if color_space.is_hdr() {
        DEFAULT_HDR_PEAK
    } else {
        1.0
    };
    display
        .tone_map_headroom()
        .unwrap_or(fallback)
        .clamp(1.0, MAX_TONE_MAP_PEAK)
}

fn screen_uniform(viewport: &Viewport) -> ScreenUniform {
    ScreenUniform {
        size: [viewport.width, viewport.height, viewport.x, viewport.y],
    }
}

/// 预乘 alpha 混合：源颜色已乘过覆盖率，目标颜色按剩余透明度衰减。
fn premultiplied_alpha_blend() -> BlendState {
    let component = wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::One,
        dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
        operation: wgpu::BlendOperation::Add,
    };
    BlendState {
        color: component,
        alpha: component,
    }
}

/// 解析并校验 WGSL，供各渲染模块的着色器测试复用。
#[cfg(test)]
pub(crate) fn validate_wgsl(source: &str) {
    let module = naga::front::wgsl::parse_str(source).expect("WGSL source should parse");
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .expect("WGSL module should validate");
}

/// 启用 `profile` 且适配器支持时请求 GPU 计时特性，否则不请求。
fn timestamp_features(adapter: &wgpu::Adapter) -> Features {
    if !cfg!(feature = "profile") {
        return Features::empty();
    }
    let timestamp_queries = Features::TIMESTAMP_QUERY | Features::TIMESTAMP_QUERY_INSIDE_ENCODERS;
    if adapter.features().contains(timestamp_queries) {
        timestamp_queries
    } else {
        Features::empty()
    }
}

/// 后端优劣排序：同一物理设备有多个后端时优先选择可做计算、成熟度更高的后端。
fn backend_rank(backend: Backend) -> u8 {
    match backend {
        Backend::Vulkan => 4,
        Backend::Dx12 => 3,
        Backend::Metal => 2,
        Backend::Gl => 1,
        _ => 0,
    }
}

/// 呈现设备的创建参数：路径追踪一次绑定 12 个存储缓冲，超过 WebGPU 默认的 8 个。
fn presentation_device_descriptor(adapter: &wgpu::Adapter) -> DeviceDescriptor<'_> {
    let mut limits = wgpu::Limits::default();
    limits.max_storage_buffers_per_shader_stage = adapter
        .limits()
        .max_storage_buffers_per_shader_stage
        .max(12);
    DeviceDescriptor {
        label: Some("cbl"),
        required_features: timestamp_features(adapter),
        required_limits: limits,
        ..Default::default()
    }
}

/// 在阻塞线程上枚举其余 GPU 并创建计算设备；结果通过返回的接收端交给世界任务。
fn spawn_compute_devices(
    handle: &Handle,
    instance: Instance,
    presenting: wgpu::AdapterInfo,
) -> std::sync::mpsc::Receiver<Vec<ComputeGpu>> {
    let (sender, receiver) = std::sync::mpsc::channel();
    let task_handle = handle.clone();
    handle.spawn_blocking(move || {
        let devices = profile_scope!("gpu_prewarm.compute", {
            let mut devices = Vec::new();
            for (name, adapter) in profile_scope!("gpu_prewarm.compute.enumerate", {
                compute_adapters(&instance, &presenting, &task_handle)
            }) {
                match create_worker_device(&adapter, &task_handle) {
                    Some((device, queue)) => devices.push(ComputeGpu {
                        name,
                        device,
                        queue,
                    }),
                    None => log::warn!("适配器 {name} 不满足路径追踪限制，暂不参与计算"),
                }
            }
            devices
        });
        let _ = sender.send(devices);
    });
    receiver
}

/// 枚举呈现设备之外可用于路径追踪的 GPU；同一物理设备只保留后端最优的一份。
///
/// 会在阻塞线程上枚举所有适配器，因此只应由世界任务在初始化时调用。
fn compute_adapters(
    instance: &Instance,
    presenting: &wgpu::AdapterInfo,
    handle: &Handle,
) -> Vec<(String, wgpu::Adapter)> {
    let enumerated = handle.block_on(instance.enumerate_adapters(Backends::all()));
    let mut groups: Vec<((u32, u32), Vec<wgpu::Adapter>)> = Vec::new();
    for candidate in enumerated {
        let info = candidate.get_info();
        // 同一物理设备的 OpenGL 副本无法承担计算，直接忽略。
        if !same_adapter(&info, presenting) && info.backend == Backend::Gl {
            continue;
        }
        let key = (info.vendor, info.device);
        match groups.iter_mut().find(|(group_key, _)| *group_key == key) {
            Some((_, members)) => members.push(candidate),
            None => groups.push((key, vec![candidate])),
        }
    }
    groups
        .into_iter()
        .filter_map(|(_, candidates)| {
            let chosen = candidates
                .iter()
                .enumerate()
                .max_by_key(|(_, candidate)| backend_rank(candidate.get_info().backend))
                .map(|(position, _)| position)
                .unwrap_or(0);
            let info = candidates[chosen].get_info();
            if same_adapter(&info, presenting) {
                return None;
            }
            if !matches!(
                info.backend,
                Backend::Vulkan | Backend::Metal | Backend::Dx12
            ) {
                log::warn!("适配器 {} 后端不支持计算，暂不参与计算", info.name);
                return None;
            }
            let mut candidates = candidates;
            Some((info.name, candidates.swap_remove(chosen)))
        })
        .collect()
}

/// 两个适配器信息是否描述同一块 GPU 的同一后端。
pub(crate) fn same_adapter(left: &wgpu::AdapterInfo, right: &wgpu::AdapterInfo) -> bool {
    left.backend == right.backend && left.device == right.device && left.name == right.name
}

/// 为一块参与采样的显卡创建计算设备；不满足路径追踪资源限制时返回 `None`。
fn create_worker_device(adapter: &wgpu::Adapter, handle: &Handle) -> Option<(Device, Queue)> {
    let adapter_limits = adapter.limits();
    if adapter_limits.max_storage_buffers_per_shader_stage < 12 {
        return None;
    }
    let limits = wgpu::Limits {
        max_storage_buffers_per_shader_stage: adapter_limits.max_storage_buffers_per_shader_stage,
        max_storage_buffer_binding_size: adapter_limits.max_storage_buffer_binding_size,
        max_buffer_size: adapter_limits.max_buffer_size,
        ..Default::default()
    };
    handle
        .block_on(adapter.request_device(&DeviceDescriptor {
            label: Some("cbl worker"),
            required_features: timestamp_features(adapter),
            required_limits: limits,
            ..Default::default()
        }))
        .ok()
}

#[cfg(test)]
mod tests {
    use super::{
        Viewport, backend_rank, presentation_target, scene_buffer_format, screen_uniform,
        tone_map_peak, validate_wgsl,
    };
    use wgpu::{
        Backend, CompositeAlphaMode, DisplayHdrInfo, DisplayHeadroom, PresentMode,
        SurfaceCapabilities, SurfaceColorSpace, SurfaceColorSpaces, SurfaceFormatCapabilities,
        TextureFormat, TextureFormatFeatureFlags, TextureFormatFeatures, TextureUsages,
    };

    #[test]
    fn path_tracing_presentation_shader_is_valid() {
        validate_wgsl(include_str!("renderer/present.wgsl"));
    }

    #[test]
    fn backdrop_shader_is_valid() {
        validate_wgsl(include_str!("renderer/backdrop.wgsl"));
    }

    #[test]
    fn output_shader_is_valid() {
        validate_wgsl(include_str!("renderer/output.wgsl"));
    }

    #[test]
    fn screen_uniform_packs_viewport_size_then_offset() {
        let uniform = screen_uniform(&Viewport {
            x: 12,
            y: 34,
            width: 56,
            height: 78,
        });

        assert_eq!(uniform.size, [56, 78, 12, 34]);
    }

    #[test]
    fn tone_map_peak_prefers_display_headroom() {
        let display = DisplayHdrInfo {
            headroom: Some(DisplayHeadroom {
                current: Some(2.5),
                ..Default::default()
            }),
            ..Default::default()
        };
        assert_eq!(tone_map_peak(SurfaceColorSpace::Bt2100Pq, &display), 2.5);
        assert_eq!(
            tone_map_peak(SurfaceColorSpace::Bt2100Pq, &DisplayHdrInfo::default()),
            4.0
        );
        assert_eq!(
            tone_map_peak(SurfaceColorSpace::Srgb, &DisplayHdrInfo::default()),
            1.0
        );
    }

    #[test]
    fn backend_rank_prefers_compute_capable_backends() {
        assert!(backend_rank(Backend::Vulkan) > backend_rank(Backend::Dx12));
        assert!(backend_rank(Backend::Dx12) > backend_rank(Backend::Metal));
        assert!(backend_rank(Backend::Metal) > backend_rank(Backend::Gl));
    }

    fn capabilities(entries: &[(TextureFormat, SurfaceColorSpaces)]) -> SurfaceCapabilities {
        SurfaceCapabilities {
            formats: entries.iter().map(|(format, _)| *format).collect(),
            format_capabilities: entries
                .iter()
                .map(|&(format, color_spaces)| SurfaceFormatCapabilities {
                    format,
                    color_spaces,
                })
                .collect(),
            present_modes: vec![PresentMode::Fifo],
            alpha_modes: vec![CompositeAlphaMode::Opaque],
            usages: TextureUsages::RENDER_ATTACHMENT,
        }
    }

    #[test]
    fn presentation_target_prefers_hdr10() {
        let caps = capabilities(&[
            (
                TextureFormat::Rgba16Float,
                SurfaceColorSpaces::EXTENDED_SRGB_LINEAR,
            ),
            (
                TextureFormat::Rgb10a2Unorm,
                SurfaceColorSpaces::SRGB | SurfaceColorSpaces::BT2100_PQ,
            ),
        ]);

        assert_eq!(
            presentation_target(&caps, true),
            Some((TextureFormat::Rgb10a2Unorm, SurfaceColorSpace::Bt2100Pq))
        );
    }

    #[test]
    fn presentation_target_uses_scrgb_without_pq() {
        let caps = capabilities(&[
            (
                TextureFormat::Rgba16Float,
                SurfaceColorSpaces::EXTENDED_SRGB_LINEAR,
            ),
            (TextureFormat::Bgra8UnormSrgb, SurfaceColorSpaces::SRGB),
        ]);

        assert_eq!(
            presentation_target(&caps, true),
            Some((
                TextureFormat::Rgba16Float,
                SurfaceColorSpace::ExtendedSrgbLinear
            ))
        );
    }

    #[test]
    fn presentation_target_falls_back_to_srgb_surface() {
        let caps = capabilities(&[
            (TextureFormat::Bgra8Unorm, SurfaceColorSpaces::SRGB),
            (TextureFormat::Bgra8UnormSrgb, SurfaceColorSpaces::SRGB),
        ]);

        assert_eq!(
            presentation_target(&caps, true),
            Some((TextureFormat::Bgra8UnormSrgb, SurfaceColorSpace::Auto))
        );
        assert_eq!(presentation_target(&capabilities(&[]), true), None);
    }

    #[test]
    fn presentation_target_stays_sdr_without_hdr_scene_range() {
        let caps = capabilities(&[(
            TextureFormat::Rgb10a2Unorm,
            SurfaceColorSpaces::SRGB | SurfaceColorSpaces::BT2100_PQ,
        )]);

        assert_eq!(
            presentation_target(&caps, false),
            Some((TextureFormat::Rgb10a2Unorm, SurfaceColorSpace::Auto))
        );
    }

    #[test]
    fn scene_buffer_keeps_hdr_range_only_when_blendable() {
        let supported = TextureFormatFeatures {
            allowed_usages: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
            flags: TextureFormatFeatureFlags::BLENDABLE,
        };
        assert_eq!(scene_buffer_format(supported), TextureFormat::Rgba16Float);

        let unblendable = TextureFormatFeatures {
            allowed_usages: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
            flags: TextureFormatFeatureFlags::empty(),
        };
        assert_eq!(scene_buffer_format(unblendable), TextureFormat::Rgba8Unorm);
    }
}
