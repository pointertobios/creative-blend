//! 把 [`Vertex`] 绘制并合成到窗口表面的 wgpu 渲染器，以及 Render 控件的渲染管线接口。
//!
//! 图元先画到指定采样数的透明目标（适配器不支持多重采样时由调用方传入 `1`），
//! 再以预乘 alpha 合成到表面；表面格式由构造时传入，目标尺寸变化时调用
//! [`GuiRenderer::resize`]。[`GuiRenderer::render`] 按控件树先序绘制，GUI 图元与 Render
//! 控件管线在树中的相对位置决定叠放顺序。

mod control;

pub use control::{RenderFrame, RenderPipeline};

use crate::ui::Ui;
use wgpu::{
    BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayout, BindGroupLayoutDescriptor,
    BindGroupLayoutEntry, BindingType, BlendState, Buffer, BufferDescriptor, BufferUsages, Color,
    ColorTargetState, ColorWrites, CommandEncoder, Device, FragmentState, LoadOp, Operations,
    PipelineCompilationOptions, PipelineLayoutDescriptor, PrimitiveState, Queue,
    RenderPassColorAttachment, RenderPassDescriptor, RenderPipeline as WgpuRenderPipeline,
    RenderPipelineDescriptor, ShaderModuleDescriptor, ShaderSource, ShaderStages, StoreOp, Texture,
    TextureDescriptor, TextureDimension, TextureFormat, TextureSampleType, TextureUsages,
    TextureView, TextureViewDescriptor, VertexState,
};

use crate::paint::Vertex;
use crate::profile::profile_scope;

/// 首选的多重采样数；适配器不支持时调用方退化为 1。
pub const ANTIALIAS_SAMPLE_COUNT: u32 = 4;
const GUI_FORMAT: TextureFormat = TextureFormat::Rgba8Unorm;
const INITIAL_VERTEX_BYTES: u64 = 4096;

/// 适配器对 GUI 目标格式支持的采样数：能用 [`ANTIALIAS_SAMPLE_COUNT`] 就用，否则为 1。
pub fn supported_sample_count(adapter: &wgpu::Adapter) -> u32 {
    if adapter
        .get_texture_format_features(GUI_FORMAT)
        .flags
        .sample_count_supported(ANTIALIAS_SAMPLE_COUNT)
    {
        ANTIALIAS_SAMPLE_COUNT
    } else {
        1
    }
}

struct Targets {
    _multisampled_texture: Option<Texture>,
    _resolve_texture: Texture,
    multisampled_view: Option<TextureView>,
    resolve_view: TextureView,
    composite_bind_group: BindGroup,
}

impl Targets {
    fn new(
        device: &Device,
        bind_group_layout: &BindGroupLayout,
        width: u32,
        height: u32,
        sample_count: u32,
    ) -> Self {
        let multisampled_texture = (sample_count > 1).then(|| {
            device.create_texture(&TextureDescriptor {
                label: Some("ui msaa"),
                size: extent(width, height),
                mip_level_count: 1,
                sample_count,
                dimension: TextureDimension::D2,
                format: GUI_FORMAT,
                usage: TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
        });
        let resolve_texture = device.create_texture(&TextureDescriptor {
            label: Some("ui resolve"),
            size: extent(width, height),
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: GUI_FORMAT,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let multisampled_view = multisampled_texture
            .as_ref()
            .map(|texture| texture.create_view(&TextureViewDescriptor::default()));
        let resolve_view = resolve_texture.create_view(&TextureViewDescriptor::default());
        let composite_bind_group = device.create_bind_group(&BindGroupDescriptor {
            label: Some("ui composite"),
            layout: bind_group_layout,
            entries: &[BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&resolve_view),
            }],
        });

        Self {
            _multisampled_texture: multisampled_texture,
            _resolve_texture: resolve_texture,
            multisampled_view,
            resolve_view,
            composite_bind_group,
        }
    }
}

pub struct GuiRenderer {
    draw_pipeline: WgpuRenderPipeline,
    composite_pipeline: WgpuRenderPipeline,
    composite_bind_group_layout: BindGroupLayout,
    targets: Targets,
    target_format: TextureFormat,
    sample_count: u32,
    vertex_buffer: Buffer,
}

impl GuiRenderer {
    /// 创建渲染器；`sample_count` 必须是适配器支持 GUI 目标格式的采样数，`1` 表示关闭
    /// 多重采样。调用方负责探测能力并选择回退值。
    ///
    /// # Panics
    ///
    /// `sample_count` 为 0 时 panic。
    pub fn new(
        device: &Device,
        surface_format: TextureFormat,
        width: u32,
        height: u32,
        sample_count: u32,
    ) -> Self {
        assert!(sample_count > 0, "多重采样数必须为正");
        let draw_shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("ui"),
            source: ShaderSource::Wgsl(include_str!("render/gui.wgsl").into()),
        });
        let draw_pipeline = profile_scope!("gui.init.draw_pipeline", {
            device.create_render_pipeline(&RenderPipelineDescriptor {
                label: Some("ui msaa"),
                layout: None,
                vertex: VertexState {
                    module: &draw_shader,
                    entry_point: Some("vs_main"),
                    compilation_options: PipelineCompilationOptions::default(),
                    buffers: &[Some(Vertex::LAYOUT)],
                },
                primitive: PrimitiveState {
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: wgpu::MultisampleState {
                    count: sample_count,
                    ..Default::default()
                },
                fragment: Some(FragmentState {
                    module: &draw_shader,
                    entry_point: Some("fs_main"),
                    compilation_options: PipelineCompilationOptions::default(),
                    targets: &[Some(ColorTargetState {
                        format: GUI_FORMAT,
                        blend: Some(BlendState::ALPHA_BLENDING),
                        write_mask: ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        });

        let composite_shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("ui composite"),
            source: ShaderSource::Wgsl(include_str!("render/gui_composite.wgsl").into()),
        });
        let composite_bind_group_layout =
            device.create_bind_group_layout(&BindGroupLayoutDescriptor {
                label: Some("ui composite"),
                entries: &[BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                }],
            });
        let composite_pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("ui composite"),
            bind_group_layouts: &[Some(&composite_bind_group_layout)],
            immediate_size: 0,
        });
        let composite_pipeline = profile_scope!("gui.init.composite_pipeline", {
            device.create_render_pipeline(&RenderPipelineDescriptor {
                label: Some("ui composite"),
                layout: Some(&composite_pipeline_layout),
                vertex: VertexState {
                    module: &composite_shader,
                    entry_point: Some("vs_main"),
                    compilation_options: PipelineCompilationOptions::default(),
                    buffers: &[],
                },
                primitive: PrimitiveState {
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(FragmentState {
                    module: &composite_shader,
                    entry_point: Some("fs_main"),
                    compilation_options: PipelineCompilationOptions::default(),
                    targets: &[Some(ColorTargetState {
                        format: surface_format,
                        blend: Some(premultiplied_alpha_blend()),
                        write_mask: ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        });

        let targets = profile_scope!("gui.init.targets", {
            Targets::new(
                device,
                &composite_bind_group_layout,
                width.max(1),
                height.max(1),
                sample_count,
            )
        });
        Self {
            draw_pipeline,
            composite_pipeline,
            composite_bind_group_layout,
            targets,
            target_format: surface_format,
            sample_count,
            vertex_buffer: create_vertex_buffer(device, INITIAL_VERTEX_BYTES),
        }
    }

    pub fn resize(&mut self, device: &Device, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        profile_scope!("gui.resize", {
            self.targets = Targets::new(
                device,
                &self.composite_bind_group_layout,
                width,
                height,
                self.sample_count,
            );
        });
    }

    /// 按控件树先序绘制界面图元与 Render 控件。
    ///
    /// 连续的 GUI 图元合成一批画到 `target_view`；遇到 Render 控件时先画完此前累积的图元，
    /// 再在控件矩形内调用其管线，之后继续绘制后续控件。
    pub fn render(
        &mut self,
        device: &Device,
        queue: &Queue,
        encoder: &mut CommandEncoder,
        target_view: &TextureView,
        ui: &mut Ui,
    ) {
        let draw_list = ui.build_draw_list();
        let size = ui.physical_size();
        if !draw_list.vertices.is_empty() {
            self.upload_vertices(device, queue, &draw_list.vertices);
        }
        let mut drawn = 0;
        for slot in &draw_list.render_slots {
            if slot.vertex_end > drawn {
                self.draw_vertex_range(encoder, target_view, drawn, slot.vertex_end);
                drawn = slot.vertex_end;
            }
            if let Some(pipeline) = ui.render_pipeline_mut(slot.control) {
                let mut frame = RenderFrame {
                    device,
                    queue,
                    encoder,
                    target: target_view,
                    format: self.target_format,
                    size,
                };
                pipeline.render(&mut frame, slot.region);
            }
        }
        if drawn < draw_list.vertices.len() {
            self.draw_vertex_range(encoder, target_view, drawn, draw_list.vertices.len());
        }
    }

    /// 写入可增长复用的顶点缓冲，缓冲只增不减；顶点过多时重新分配并保留 25% 余量。
    ///
    /// 一帧内所有 GUI 图元只在开始时上传一次，各批绘制通过顶点区间取用，
    /// 避免同一缓冲在提交前被多次 `write_buffer` 覆盖。
    fn upload_vertices(&mut self, device: &Device, queue: &Queue, vertices: &[Vertex]) {
        let bytes = bytemuck::cast_slice(vertices);
        profile_scope!("gui.upload_vertices", {
            if bytes.len() as u64 > self.vertex_buffer.size() {
                let capacity = bytes.len() as u64 * 5 / 4;
                self.vertex_buffer = create_vertex_buffer(device, capacity);
            }
            queue.write_buffer(&self.vertex_buffer, 0, bytes);
        });
    }

    /// 绘制顶点缓冲的一段并合成到表面。
    fn draw_vertex_range(
        &mut self,
        encoder: &mut CommandEncoder,
        surface_view: &TextureView,
        first_vertex: usize,
        vertex_end: usize,
    ) {
        if vertex_end <= first_vertex {
            return;
        }
        profile_scope!("gui.msaa_pass", {
            let (draw_view, resolve_target) = match &self.targets.multisampled_view {
                Some(view) => (view, Some(&self.targets.resolve_view)),
                None => (&self.targets.resolve_view, None),
            };
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("ui msaa"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: draw_view,
                    depth_slice: None,
                    resolve_target,
                    ops: Operations {
                        load: LoadOp::Clear(Color::TRANSPARENT),
                        store: if resolve_target.is_some() {
                            StoreOp::Discard
                        } else {
                            StoreOp::Store
                        },
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.draw_pipeline);
            pass.set_vertex_buffer(0, self.vertex_buffer.slice(..));
            pass.draw(first_vertex as u32..vertex_end as u32, 0..1);
        });
        profile_scope!("gui.composite_pass", {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("ui composite"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: surface_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: Operations {
                        load: LoadOp::Load,
                        store: StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.composite_pipeline);
            pass.set_bind_group(0, &self.targets.composite_bind_group, &[]);
            pass.draw(0..3, 0..1);
        });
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

fn extent(width: u32, height: u32) -> wgpu::Extent3d {
    wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    }
}

fn create_vertex_buffer(device: &Device, size: u64) -> Buffer {
    device.create_buffer(&BufferDescriptor {
        label: Some("ui vertices"),
        size,
        usage: BufferUsages::VERTEX | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

#[cfg(test)]
mod tests;
