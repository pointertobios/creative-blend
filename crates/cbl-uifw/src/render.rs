//! 把 [`Vertex`] 绘制并合成到窗口表面的 wgpu 渲染器。
//!
//! 图元先画到带 4 倍多重采样的透明目标，再以预乘 alpha 合成到表面；
//! 表面格式由构造时传入，目标尺寸变化时调用 [`GuiRenderer::resize`]。

use wgpu::{
    BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayout, BindGroupLayoutDescriptor,
    BindGroupLayoutEntry, BindingType, BlendState, Color, ColorTargetState, ColorWrites,
    CommandEncoder, Device, FragmentState, LoadOp, Operations, PipelineCompilationOptions,
    PipelineLayoutDescriptor, PrimitiveState, RenderPassColorAttachment, RenderPassDescriptor,
    RenderPipeline, RenderPipelineDescriptor, ShaderModuleDescriptor, ShaderSource, ShaderStages,
    StoreOp, Texture, TextureDescriptor, TextureDimension, TextureFormat, TextureSampleType,
    TextureUsages, TextureView, TextureViewDescriptor, VertexState, util::DeviceExt,
};

use crate::paint::Vertex;
use crate::profile::profile_scope;

const ANTIALIAS_SAMPLE_COUNT: u32 = 4;
const GUI_FORMAT: TextureFormat = TextureFormat::Rgba8Unorm;

struct Targets {
    _multisampled_texture: Texture,
    _resolve_texture: Texture,
    multisampled_view: TextureView,
    resolve_view: TextureView,
    composite_bind_group: BindGroup,
}

impl Targets {
    fn new(device: &Device, bind_group_layout: &BindGroupLayout, width: u32, height: u32) -> Self {
        let multisampled_texture = device.create_texture(&TextureDescriptor {
            label: Some("ui msaa"),
            size: extent(width, height),
            mip_level_count: 1,
            sample_count: ANTIALIAS_SAMPLE_COUNT,
            dimension: TextureDimension::D2,
            format: GUI_FORMAT,
            usage: TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
            texture_binding_view_dimension: None,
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
        let multisampled_view = multisampled_texture.create_view(&TextureViewDescriptor::default());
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
    draw_pipeline: RenderPipeline,
    composite_pipeline: RenderPipeline,
    composite_bind_group_layout: BindGroupLayout,
    targets: Targets,
}

impl GuiRenderer {
    pub fn new(device: &Device, surface_format: TextureFormat, width: u32, height: u32) -> Self {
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
                    count: ANTIALIAS_SAMPLE_COUNT,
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
            )
        });
        Self {
            draw_pipeline,
            composite_pipeline,
            composite_bind_group_layout,
            targets,
        }
    }

    pub fn resize(&mut self, device: &Device, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        profile_scope!("gui.resize", {
            self.targets = Targets::new(device, &self.composite_bind_group_layout, width, height);
        });
    }

    /// 绘制图元并合成到表面；顶点为空时不启动任何渲染通道。
    pub fn draw(
        &self,
        device: &Device,
        encoder: &mut CommandEncoder,
        surface_view: &TextureView,
        vertices: &[Vertex],
    ) {
        if vertices.is_empty() {
            return;
        }
        let buffer = profile_scope!("gui.upload_vertices", {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("ui vertices"),
                contents: bytemuck::cast_slice(vertices),
                usage: wgpu::BufferUsages::VERTEX,
            })
        });
        profile_scope!("gui.msaa_pass", {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("ui msaa"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &self.targets.multisampled_view,
                    depth_slice: None,
                    resolve_target: Some(&self.targets.resolve_view),
                    ops: Operations {
                        load: LoadOp::Clear(Color::TRANSPARENT),
                        store: StoreOp::Discard,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.draw_pipeline);
            pass.set_vertex_buffer(0, buffer.slice(..));
            pass.draw(0..vertices.len() as u32, 0..1);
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

#[cfg(test)]
mod tests;
