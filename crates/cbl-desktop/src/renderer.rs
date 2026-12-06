//! wgpu 渲染器：持有窗口表面、渲染管线与立方体网格，并负责逐帧绘制。

mod axes;
mod cube;
mod gui;

use std::sync::Arc;

use wgpu::{
    BindGroup, BindGroupLayoutEntry, BindingType, BlendState, Buffer, BufferBindingType,
    ColorTargetState, ColorWrites, CommandEncoderDescriptor, CompareFunction,
    CurrentSurfaceTexture, DepthStencilState, Device, DeviceDescriptor, FragmentState, Instance,
    LoadOp, MultisampleState, Operations, PipelineCompilationOptions, PipelineLayoutDescriptor,
    PowerPreference, PresentMode, PrimitiveState, Queue, RenderPassColorAttachment,
    RenderPassDescriptor, RenderPipeline, RenderPipelineDescriptor, RequestAdapterOptions,
    ShaderModuleDescriptor, ShaderSource, ShaderStages, StoreOp, Surface, SurfaceConfiguration,
    TextureDescriptor, TextureDimension, TextureFormat, TextureUsages, TextureView, VertexState,
    util::DeviceExt,
};
use winit::window::Window;

use crate::camera::Camera;
use crate::gui::GuiLayer;

const DEPTH_FORMAT: TextureFormat = TextureFormat::Depth32Float;
const CUBE_HALF_EXTENT: f32 = 0.5;
const BACKGROUND: wgpu::Color = wgpu::Color {
    r: 0.05,
    g: 0.06,
    b: 0.08,
    a: 1.0,
};

pub struct Renderer {
    surface: Surface<'static>,
    device: Device,
    queue: Queue,
    config: SurfaceConfiguration,
    depth_view: TextureView,
    pipeline: RenderPipeline,
    axes_pipeline: RenderPipeline,
    gui_renderer: gui::GuiRenderer,
    bind_group: BindGroup,
    camera_buffer: Buffer,
    vertex_buffer: Buffer,
    index_buffer: Buffer,
    index_count: u32,
    axes_vertex_buffer: Buffer,
}

impl Renderer {
    /// 为窗口创建表面与渲染资源。
    ///
    /// # Panics
    ///
    /// 窗口无法作为渲染目标、系统没有可用的图形适配器，或设备创建失败时 panic。
    pub fn new(window: Arc<Window>) -> Self {
        let size = window.inner_size();
        let instance = Instance::default();
        let surface = instance
            .create_surface(window)
            .expect("无法为窗口创建渲染表面");
        let adapter = pollster::block_on(instance.request_adapter(&RequestAdapterOptions {
            power_preference: PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .expect("没有可用的图形适配器");
        log::info!("{:?}", adapter.get_info());

        let (device, queue) = pollster::block_on(adapter.request_device(&DeviceDescriptor {
            label: Some("cbl"),
            ..Default::default()
        }))
        .expect("无法创建图形设备");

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

        let depth_view = create_depth_view(&device, &config);

        let shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("cube"),
            source: ShaderSource::Wgsl(include_str!("renderer/cube.wgsl").into()),
        });

        let camera_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("camera"),
            size: size_of::<[[f32; 4]; 4]>() as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("camera"),
            entries: &[BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::VERTEX,
                ty: BindingType::Buffer {
                    ty: BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("camera"),
            layout: &bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: camera_buffer.as_entire_binding(),
            }],
        });

        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("cube"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("cube"),
            layout: Some(&pipeline_layout),
            vertex: VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: PipelineCompilationOptions::default(),
                buffers: &[Some(cube::Vertex::LAYOUT)],
            },
            primitive: PrimitiveState {
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(CompareFunction::Less),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: MultisampleState::default(),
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
        let axes_shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("world axes"),
            source: ShaderSource::Wgsl(include_str!("renderer/axes.wgsl").into()),
        });
        let axes_pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("world axes"),
            bind_group_layouts: &[],
            immediate_size: 0,
        });
        let axes_pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("world axes"),
            layout: Some(&axes_pipeline_layout),
            vertex: VertexState {
                module: &axes_shader,
                entry_point: Some("vs_main"),
                compilation_options: PipelineCompilationOptions::default(),
                buffers: &[Some(axes::Vertex::LAYOUT)],
            },
            primitive: PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: Some(DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: MultisampleState::default(),
            fragment: Some(FragmentState {
                module: &axes_shader,
                entry_point: Some("fs_main"),
                compilation_options: PipelineCompilationOptions::default(),
                targets: &[Some(ColorTargetState {
                    format: config.format,
                    blend: Some(BlendState::ALPHA_BLENDING),
                    write_mask: ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let gui_renderer =
            gui::GuiRenderer::new(&device, config.format, config.width, config.height);

        let (vertices, indices) = cube::cube(CUBE_HALF_EXTENT);
        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("cube vertices"),
            contents: bytemuck::cast_slice(&vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("cube indices"),
            contents: bytemuck::cast_slice(&indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        let axes_vertices = [axes::Vertex::default(); 18];
        let axes_vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("world axes vertices"),
            contents: bytemuck::cast_slice(&axes_vertices),
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        });

        Self {
            surface,
            device,
            queue,
            config,
            depth_view,
            pipeline,
            axes_pipeline,
            gui_renderer,
            bind_group,
            camera_buffer,
            vertex_buffer,
            index_buffer,
            index_count: indices.len() as u32,
            axes_vertex_buffer,
        }
    }

    /// 跟随窗口尺寸重建表面配置与深度缓冲，宽或高为 0（最小化）时忽略。
    pub fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        self.config.width = width;
        self.config.height = height;
        self.surface.configure(&self.device, &self.config);
        self.depth_view = create_depth_view(&self.device, &self.config);
        self.gui_renderer.resize(&self.device, width, height);
    }

    /// 绘制一帧。
    ///
    /// 表面过期或丢失时重建配置并跳过该帧；被遮挡或超时也直接跳过，
    /// 校验错误记录日志后跳过。
    pub fn render(&mut self, camera: &Camera, gui_layer: Option<&GuiLayer>) {
        let aspect = self.config.width as f32 / self.config.height as f32;
        self.queue.write_buffer(
            &self.camera_buffer,
            0,
            bytemuck::bytes_of(&camera.view_projection(aspect).to_cols_array_2d()),
        );

        let frame = match self.surface.get_current_texture() {
            CurrentSurfaceTexture::Success(frame) | CurrentSurfaceTexture::Suboptimal(frame) => {
                frame
            }
            CurrentSurfaceTexture::Outdated | CurrentSurfaceTexture::Lost => {
                self.surface.configure(&self.device, &self.config);
                return;
            }
            CurrentSurfaceTexture::Validation => {
                log::error!("获取表面纹理时发生校验错误");
                return;
            }
            CurrentSurfaceTexture::Timeout | CurrentSurfaceTexture::Occluded => return,
        };
        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let gui_vertices = gui_layer.map_or(&[][..], GuiLayer::vertices);
        let axes_vertices = axes::axes(
            camera.view_projection(aspect),
            self.config.width,
            self.config.height,
        );
        if !axes_vertices.is_empty() {
            self.queue.write_buffer(
                &self.axes_vertex_buffer,
                0,
                bytemuck::cast_slice(&axes_vertices),
            );
        }

        let mut encoder = self
            .device
            .create_command_encoder(&CommandEncoderDescriptor {
                label: Some("frame"),
            });
        {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("cube"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: Operations {
                        load: LoadOp::Clear(BACKGROUND),
                        store: StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(Operations {
                        load: LoadOp::Clear(1.0),
                        store: StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.set_vertex_buffer(0, self.vertex_buffer.slice(..));
            pass.set_index_buffer(self.index_buffer.slice(..), wgpu::IndexFormat::Uint16);
            pass.draw_indexed(0..self.index_count, 0, 0..1);
        }
        if !axes_vertices.is_empty() {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("world axes"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: Operations {
                        load: LoadOp::Load,
                        store: StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(Operations {
                        load: LoadOp::Load,
                        store: StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.axes_pipeline);
            pass.set_vertex_buffer(0, self.axes_vertex_buffer.slice(..));
            pass.draw(0..axes_vertices.len() as u32, 0..1);
        }

        if gui_layer.is_some() {
            self.gui_renderer
                .draw(&self.device, &mut encoder, &view, gui_vertices);
        }

        self.queue.submit([encoder.finish()]);
        self.queue.present(frame);
    }
}

fn create_depth_view(device: &Device, config: &SurfaceConfiguration) -> TextureView {
    device
        .create_texture(&TextureDescriptor {
            label: Some("depth"),
            size: wgpu::Extent3d {
                width: config.width,
                height: config.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
        .create_view(&wgpu::TextureViewDescriptor::default())
}
