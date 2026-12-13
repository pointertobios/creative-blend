//! 空间引导线覆盖层：把世界空间线段按恒定物理像素宽度画到共享的世界叠加层上。
//!
//! 线段在顶点着色器里按像素扩张，片元读取已发布帧 `display` 的 alpha（中心主射线的视深度）
//! 逐像素做隐藏线消除，因此被几何遮挡的部分不画，贴在表面上的线也不会因深度相当而消失。
//! 标记为 `always_on_top` 的线段跳过隐藏线消除，始终叠加在最上层。
//! 引导线与光栅层共用多重采样目标，解析后一次性叠到路径追踪画面；覆盖层本身不进入 BVH、
//! 材质、光照与路径追踪的历史累积。

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use cbl_path_tracer::{GuideFrame, GuideSegment};
use wgpu::{
    BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayout, BindGroupLayoutDescriptor,
    BindGroupLayoutEntry, BindingType, Buffer, BufferBindingType, BufferUsages, Color,
    ColorTargetState, ColorWrites, CommandEncoder, Device, FragmentState, LoadOp, MultisampleState,
    Operations, PipelineCompilationOptions, PipelineLayoutDescriptor, PrimitiveState,
    PrimitiveTopology, Queue, RenderPassColorAttachment, RenderPassDescriptor, RenderPipeline,
    RenderPipelineDescriptor, ShaderModuleDescriptor, ShaderSource, ShaderStages, StoreOp,
    TextureFormat, VertexState, util::DeviceExt,
};

use crate::profile::profile_scope;

use super::{layers::LayeredTarget, premultiplied_alpha_blend};

/// 遮挡判定允许线段比场景表面靠前多少像素的视深度。
///
/// 贴在网格表面上的线需要一点宽容度才不会闪烁消失；过大则线会穿透近处薄几何。
const DEPTH_BIAS_PIXELS: f32 = 1.0;

/// 覆盖层一次的输入：与已发布画面同帧的引导线、`display` 缓冲与视口尺寸。
pub(crate) struct OverlayFrame<'a> {
    pub guides: &'a GuideFrame,
    /// 同一帧的 `display` 缓冲，alpha 是中心主射线的视深度。
    pub display: &'a Arc<Buffer>,
    pub width: u32,
    pub height: u32,
    /// 视口左上角在窗口中的物理像素偏移。
    pub origin: [u32; 2],
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct GuideInstance {
    /// `xyz` 起点，`w` 线宽。
    start: [f32; 4],
    /// `xyz` 终点。
    end: [f32; 4],
    /// `rgb` 线性空间颜色。
    color: [f32; 4],
}

impl From<&GuideSegment> for GuideInstance {
    fn from(segment: &GuideSegment) -> Self {
        Self {
            start: segment.start.extend(segment.width).to_array(),
            end: segment.end.extend(0.0).to_array(),
            color: [
                segment.color[0],
                segment.color[1],
                segment.color[2],
                if segment.always_on_top { 1.0 } else { 0.0 },
            ],
        }
    }
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct OverlayUniform {
    view_projection: [[f32; 4]; 4],
    viewport: [f32; 4],
    /// `x` 每世界单位的物理像素数，`y` 深度容差（像素）。
    depth: [f32; 4],
}

/// 覆盖层管线；线段缓冲只在内容更换时重建，绑定组随线段缓冲与已发布像素缓冲缓存。
pub(crate) struct OverlayRenderer {
    pipeline: RenderPipeline,
    layout: BindGroupLayout,
    uniform: Buffer,
    cache: Option<(Arc<[GuideSegment]>, Arc<Buffer>, BindGroup)>,
}

impl OverlayRenderer {
    pub fn new(device: &Device, surface_format: TextureFormat, samples: u32) -> Self {
        let shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("spatial guides"),
            source: ShaderSource::Wgsl(include_str!("overlay.wgsl").into()),
        });
        let layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("spatial guides"),
            entries: &[
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::VERTEX_FRAGMENT,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::VERTEX,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Storage { read_only: true },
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
            label: Some("spatial guides"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = profile_scope!("overlay.init.pipeline", {
            device.create_render_pipeline(&RenderPipelineDescriptor {
                label: Some("spatial guides"),
                layout: Some(&pipeline_layout),
                vertex: VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    compilation_options: PipelineCompilationOptions::default(),
                    buffers: &[],
                },
                primitive: PrimitiveState {
                    topology: PrimitiveTopology::TriangleStrip,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: MultisampleState {
                    count: samples,
                    ..Default::default()
                },
                fragment: Some(FragmentState {
                    module: &shader,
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
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("spatial guides"),
            size: std::mem::size_of::<OverlayUniform>() as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            pipeline,
            layout,
            uniform,
            cache: None,
        }
    }

    /// 把 `overlay` 的线段画到共享离屏缓冲；返回是否真的画了线段。
    ///
    /// `clear_color` 表示本次绘制是否是引导线层与光栅层中的第一次；只有第一次才清空颜色。
    pub fn draw(
        &mut self,
        device: &Device,
        queue: &Queue,
        encoder: &mut CommandEncoder,
        target: &LayeredTarget,
        clear_color: bool,
        overlay: OverlayFrame<'_>,
    ) -> bool {
        let OverlayFrame {
            guides: frame,
            display,
            width,
            height,
            origin,
        } = overlay;
        if frame.segments.is_empty() {
            return false;
        }
        queue.write_buffer(
            &self.uniform,
            0,
            bytemuck::bytes_of(&OverlayUniform {
                view_projection: frame.camera.view_projection.to_cols_array_2d(),
                viewport: [
                    width as f32,
                    height as f32,
                    origin[0] as f32,
                    origin[1] as f32,
                ],
                depth: [frame.camera.pixels_per_world, DEPTH_BIAS_PIXELS, 0.0, 0.0],
            }),
        );
        let bind_group = self.bind_group(device, frame, display);
        let instances = u32::try_from(frame.segments.len()).expect("线段数量超过 u32::MAX");

        let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some("spatial guides"),
            color_attachments: &[Some(RenderPassColorAttachment {
                view: target.color_view(),
                depth_slice: None,
                resolve_target: target.resolve_view(),
                ops: Operations {
                    load: if clear_color {
                        LoadOp::Clear(Color::TRANSPARENT)
                    } else {
                        LoadOp::Load
                    },
                    store: StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_viewport(
            origin[0] as f32,
            origin[1] as f32,
            width as f32,
            height as f32,
            0.0,
            1.0,
        );
        pass.set_scissor_rect(origin[0], origin[1], width, height);
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.draw(0..4, 0..instances);
        true
    }

    fn bind_group(
        &mut self,
        device: &Device,
        frame: &GuideFrame,
        published: &Arc<Buffer>,
    ) -> BindGroup {
        if let Some((segments, pixels, bind_group)) = &self.cache
            && Arc::ptr_eq(segments, &frame.segments)
            && Arc::ptr_eq(pixels, published)
        {
            return bind_group.clone();
        }
        let instances: Vec<GuideInstance> =
            frame.segments.iter().map(GuideInstance::from).collect();
        let segment_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("spatial guide segments"),
            contents: bytemuck::cast_slice(&instances),
            usage: BufferUsages::STORAGE,
        });
        let bind_group = device.create_bind_group(&BindGroupDescriptor {
            label: Some("spatial guides"),
            layout: &self.layout,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: self.uniform.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: segment_buffer.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: published.as_entire_binding(),
                },
            ],
        });
        self.cache = Some((
            frame.segments.clone(),
            published.clone(),
            bind_group.clone(),
        ));
        bind_group
    }
}

#[cfg(test)]
mod tests {
    use crate::renderer::validate_wgsl;

    #[test]
    fn spatial_guide_shader_is_valid() {
        validate_wgsl(include_str!("overlay.wgsl"));
    }
}
