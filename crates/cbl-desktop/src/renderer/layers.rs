//! 世界叠加层的共享离屏缓冲：引导线层与光栅层先画到同一张多重采样目标，解析后一次叠到场景。
//!
//! 两层各自决定是否清空颜色与深度；最终由 [`LayeredTarget::composite`] 按预乘 alpha 合成，
//! 因此引导线、编辑把手与世界三向轴共享同一套抗锯齿与叠放顺序。

use wgpu::{
    BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayout, BindGroupLayoutDescriptor,
    BindGroupLayoutEntry, BindingType, ColorTargetState, ColorWrites, CommandEncoder, Device,
    Extent3d, FragmentState, LoadOp, MultisampleState, Operations, PipelineCompilationOptions,
    PipelineLayoutDescriptor, PrimitiveState, RenderPassColorAttachment, RenderPassDescriptor,
    RenderPipeline, RenderPipelineDescriptor, ShaderModuleDescriptor, ShaderSource, ShaderStages,
    StoreOp, Texture, TextureDescriptor, TextureDimension, TextureFormat, TextureSampleType,
    TextureUsages, TextureView, TextureViewDimension, VertexState,
};

use crate::profile::profile_scope;

/// 引导线与光栅层共用的离屏颜色、解析结果、深度与合成管线。
pub(crate) struct LayeredTarget {
    size: [u32; 2],
    format: TextureFormat,
    samples: u32,
    layout: BindGroupLayout,
    pipeline: RenderPipeline,
    targets: Targets,
}

struct Targets {
    _color: Texture,
    color_view: TextureView,
    _resolve: Option<Texture>,
    resolve_view: Option<TextureView>,
    _depth: Texture,
    depth_view: TextureView,
    composite: BindGroup,
}

impl LayeredTarget {
    pub(crate) fn new(
        device: &Device,
        format: TextureFormat,
        samples: u32,
        width: u32,
        height: u32,
    ) -> Self {
        let shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("layer composite"),
            source: ShaderSource::Wgsl(include_str!("layer_composite.wgsl").into()),
        });
        let layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("layer composite"),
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
        });
        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("layer composite"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = profile_scope!("layers.init.composite", {
            device.create_render_pipeline(&RenderPipelineDescriptor {
                label: Some("layer composite"),
                layout: Some(&pipeline_layout),
                vertex: VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    compilation_options: PipelineCompilationOptions::default(),
                    buffers: &[],
                },
                primitive: PrimitiveState::default(),
                depth_stencil: None,
                multisample: MultisampleState::default(),
                fragment: Some(FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    compilation_options: PipelineCompilationOptions::default(),
                    targets: &[Some(ColorTargetState {
                        format,
                        blend: Some(super::premultiplied_alpha_blend()),
                        write_mask: ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        });
        let targets = create_targets(device, &layout, format, width, height, samples);
        Self {
            size: [width, height],
            format,
            samples,
            layout,
            pipeline,
            targets,
        }
    }

    /// 窗口尺寸变化时重建颜色、解析与深度缓冲；宽或高为 0 时忽略。
    pub(crate) fn resize(&mut self, device: &Device, width: u32, height: u32) {
        if width == 0 || height == 0 || self.size == [width, height] {
            return;
        }
        self.targets = create_targets(
            device,
            &self.layout,
            self.format,
            width,
            height,
            self.samples,
        );
        self.size = [width, height];
    }

    pub(crate) fn size(&self) -> [u32; 2] {
        self.size
    }

    pub(crate) fn color_view(&self) -> &TextureView {
        &self.targets.color_view
    }

    pub(crate) fn depth_view(&self) -> &TextureView {
        &self.targets.depth_view
    }

    pub(crate) fn resolve_view(&self) -> Option<&TextureView> {
        self.targets.resolve_view.as_ref()
    }

    /// 把解析后的叠加结果按预乘 alpha 叠到场景缓冲。
    pub(crate) fn composite(&self, encoder: &mut CommandEncoder, scene: &TextureView) {
        let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some("layer composite"),
            color_attachments: &[Some(RenderPassColorAttachment {
                view: scene,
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
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.targets.composite, &[]);
        pass.draw(0..3, 0..1);
    }
}

fn create_targets(
    device: &Device,
    layout: &BindGroupLayout,
    format: TextureFormat,
    width: u32,
    height: u32,
    samples: u32,
) -> Targets {
    let size = Extent3d {
        width: width.max(1),
        height: height.max(1),
        depth_or_array_layers: 1,
    };
    let mut color_usage = TextureUsages::RENDER_ATTACHMENT;
    if samples == 1 {
        color_usage |= TextureUsages::TEXTURE_BINDING;
    }
    let color = device.create_texture(&TextureDescriptor {
        label: Some("layer color"),
        size,
        mip_level_count: 1,
        sample_count: samples,
        dimension: TextureDimension::D2,
        format,
        usage: color_usage,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let color_view = color.create_view(&Default::default());
    let (resolve, resolve_view) = if samples > 1 {
        let resolve = device.create_texture(&TextureDescriptor {
            label: Some("layer resolve"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = resolve.create_view(&Default::default());
        (Some(resolve), Some(view))
    } else {
        (None, None)
    };
    let composite_source = resolve_view.as_ref().unwrap_or(&color_view);
    let composite = device.create_bind_group(&BindGroupDescriptor {
        label: Some("layer composite"),
        layout,
        entries: &[BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::TextureView(composite_source),
        }],
    });
    let depth = device.create_texture(&TextureDescriptor {
        label: Some("layer depth"),
        size,
        mip_level_count: 1,
        sample_count: samples,
        dimension: TextureDimension::D2,
        format: TextureFormat::Depth32Float,
        usage: TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let depth_view = depth.create_view(&Default::default());
    Targets {
        _color: color,
        color_view,
        _resolve: resolve,
        resolve_view,
        _depth: depth,
        depth_view,
        composite,
    }
}

/// 把物理像素矩形收进 `size` 内；完全在目标之外时返回 `None`。
pub(crate) fn clip_rect(rect: [u32; 4], size: [u32; 2]) -> Option<[u32; 4]> {
    let [width, height] = size;
    if width == 0
        || height == 0
        || rect[0] >= width
        || rect[1] >= height
        || rect[2] == 0
        || rect[3] == 0
    {
        return None;
    }
    let clipped_width = rect[2].min(width - rect[0]);
    let clipped_height = rect[3].min(height - rect[1]);
    Some([rect[0], rect[1], clipped_width, clipped_height])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::renderer::validate_wgsl;

    #[test]
    fn layer_composite_shader_is_valid() {
        validate_wgsl(include_str!("layer_composite.wgsl"));
    }

    #[test]
    fn clip_rect_rejects_rects_outside_the_target() {
        assert_eq!(clip_rect([0, 0, 10, 10], [10, 10]), Some([0, 0, 10, 10]));
        assert_eq!(clip_rect([10, 0, 4, 4], [10, 10]), None);
        assert_eq!(clip_rect([0, 0, 0, 4], [10, 10]), None);
        assert_eq!(clip_rect([8, 8, 4, 4], [10, 10]), Some([8, 8, 2, 2]));
    }
}
