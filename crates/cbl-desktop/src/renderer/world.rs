//! 世界渲染管线：作为 GUI 控件树中 Render 控件的渲染管线，把路径追踪结果、引导线与光栅层
//! 画进场景缓冲的控件矩形。
//!
//! 路径追踪结果只在该矩形内复制；引导线与光栅层共用多重采样离屏目标，解析后按预乘 alpha
//! 一次性叠到场景缓冲。世界画面、引导线与光栅层使用同一份已发布帧的相机快照。
//! 管线完全由 Render 控件持有，每帧输入从共享的世界渲染输入读取。

use std::{
    cell::RefCell,
    rc::Rc,
    sync::{Arc, RwLock},
};

use cbl_path_tracer::{GpuProfiler, LatestFrame};
use cbl_uifw::{RenderFrame, RenderPipeline as RenderControlPipeline};
use wgpu::{
    BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayout, BindGroupLayoutDescriptor,
    BindGroupLayoutEntry, BindingType, Buffer, BufferBindingType, BufferUsages, ColorTargetState,
    ColorWrites, Device, FragmentState, LoadOp, Operations, PipelineCompilationOptions,
    PipelineLayoutDescriptor, PrimitiveState, RenderPassColorAttachment, RenderPassDescriptor,
    RenderPipeline, RenderPipelineDescriptor, ShaderModuleDescriptor, ShaderSource, ShaderStages,
    StoreOp, TextureFormat, VertexState, util::DeviceExt,
};

use crate::{
    profile::profile_scope,
    renderer::{
        Viewport,
        layers::LayeredTarget,
        overlay::{OverlayFrame, OverlayRenderer},
        raster::{RasterFrame, RasterRenderer},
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

/// 世界 Render 控件每帧读取的画面输入。
#[derive(Default)]
pub(crate) struct WorldRenderInputs {
    pub latest: Option<LatestFrame>,
    pub raster: RasterFrame,
}

/// 世界渲染管线：由 Render 控件独占持有，负责路径追踪结果、引导线与光栅层的合成。
pub(crate) struct WorldRenderer {
    trace_pipeline: RenderPipeline,
    trace_layout: BindGroupLayout,
    screen_buffer: Buffer,
    present_cache: Vec<(Arc<Buffer>, BindGroup)>,
    overlay: OverlayRenderer,
    raster: RasterRenderer,
    layers: LayeredTarget,
    inputs: Arc<RwLock<WorldRenderInputs>>,
    profiler: Rc<RefCell<GpuProfiler>>,
}

impl WorldRenderer {
    pub(crate) fn new(
        device: &Device,
        scene_format: TextureFormat,
        msaa_samples: u32,
        profiler: Rc<RefCell<GpuProfiler>>,
        inputs: Arc<RwLock<WorldRenderInputs>>,
    ) -> Self {
        let (trace_layout, trace_pipeline) = profile_scope!("renderer.init.present_pipeline", {
            let shader = device.create_shader_module(ShaderModuleDescriptor {
                label: Some("path tracing presentation"),
                source: ShaderSource::Wgsl(include_str!("present.wgsl").into()),
            });
            let layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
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
                bind_group_layouts: &[Some(&layout)],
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
                        blend: Some(wgpu::BlendState::REPLACE),
                        write_mask: ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            });
            (layout, pipeline)
        });
        let screen_buffer = profile_scope!("renderer.init.screen_buffer", {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("screen dimensions"),
                contents: bytemuck::bytes_of(&screen_uniform(&Viewport::from_size(1, 1))),
                usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            })
        });
        let overlay = profile_scope!("renderer.init.overlay", {
            OverlayRenderer::new(device, scene_format, msaa_samples)
        });
        let raster = profile_scope!("renderer.init.raster", {
            RasterRenderer::new(device, scene_format, msaa_samples)
        });
        let layers = profile_scope!("renderer.init.layers", {
            LayeredTarget::new(device, scene_format, msaa_samples, 1, 1)
        });
        Self {
            trace_pipeline,
            trace_layout,
            screen_buffer,
            present_cache: Vec::new(),
            overlay,
            raster,
            layers,
            inputs,
            profiler,
        }
    }

    fn draw(&mut self, frame: &mut RenderFrame<'_>, region: [u32; 4]) {
        profile_scope!("world.render");
        let device = frame.device;
        let queue = frame.queue;
        let encoder = &mut *frame.encoder;
        let target = frame.target;
        let size = frame.size;
        let Some(region) = crate::renderer::layers::clip_rect(region, size) else {
            return;
        };
        if self.layers.size() != size {
            self.layers.resize(device, size[0], size[1]);
        }
        queue.write_buffer(
            &self.screen_buffer,
            0,
            bytemuck::bytes_of(&screen_uniform(&Viewport::from_array(region))),
        );
        let inputs = self.inputs.read().unwrap();
        let latest = inputs.latest.as_ref();
        let raster_frame = &inputs.raster;
        let bind_group = latest
            .filter(|frame| frame.width == region[2] && frame.height == region[3])
            .map(|frame| {
                present_bind_group(
                    device,
                    &self.trace_layout,
                    &self.screen_buffer,
                    &mut self.present_cache,
                    frame,
                )
            });

        self.profiler.borrow_mut().begin_region(encoder, 0);
        if let Some(bind_group) = &bind_group {
            profile_scope!("renderer.trace_pass", {
                let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                    label: Some("latest path tracing result"),
                    color_attachments: &[Some(RenderPassColorAttachment {
                        view: target,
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
                pass.set_viewport(
                    region[0] as f32,
                    region[1] as f32,
                    region[2] as f32,
                    region[3] as f32,
                    0.0,
                    1.0,
                );
                pass.set_scissor_rect(region[0], region[1], region[2], region[3]);
                pass.set_pipeline(&self.trace_pipeline);
                pass.set_bind_group(0, bind_group, &[]);
                pass.draw(0..3, 0..1);
            });
        }
        self.profiler.borrow_mut().end_region(encoder, 0);

        let mut first_layer_pass = true;
        if let Some(frame) = latest
            && frame.width == region[2]
            && frame.height == region[3]
            && let Some(guides) = &frame.guides
        {
            self.profiler.borrow_mut().begin_region(encoder, 1);
            let drew = profile_scope!("renderer.overlay_pass", {
                self.overlay.draw(
                    device,
                    queue,
                    encoder,
                    &self.layers,
                    first_layer_pass,
                    OverlayFrame {
                        guides,
                        display: &frame.pixels,
                        width: frame.width,
                        height: frame.height,
                        origin: [region[0], region[1]],
                    },
                )
            });
            first_layer_pass &= !drew;
            self.profiler.borrow_mut().end_region(encoder, 1);
        }
        self.profiler.borrow_mut().begin_region(encoder, 2);
        let drew = profile_scope!("renderer.raster_pass", {
            self.raster.draw(
                device,
                queue,
                encoder,
                &self.layers,
                first_layer_pass,
                raster_frame,
            )
        });
        first_layer_pass &= !drew;
        self.profiler.borrow_mut().end_region(encoder, 2);
        if !first_layer_pass {
            self.profiler.borrow_mut().begin_region(encoder, 3);
            profile_scope!("renderer.composite_pass", {
                self.layers.composite(encoder, target);
            });
            self.profiler.borrow_mut().end_region(encoder, 3);
        }
    }
}

fn present_bind_group(
    device: &Device,
    layout: &BindGroupLayout,
    screen_buffer: &Buffer,
    cache: &mut Vec<(Arc<Buffer>, BindGroup)>,
    frame: &LatestFrame,
) -> BindGroup {
    if let Some((_, bind_group)) = cache
        .iter()
        .find(|(pixels, _)| Arc::ptr_eq(pixels, &frame.pixels))
    {
        return bind_group.clone();
    }
    let bind_group = device.create_bind_group(&BindGroupDescriptor {
        label: Some("latest path tracing result"),
        layout,
        entries: &[
            BindGroupEntry {
                binding: 0,
                resource: frame.pixels.as_entire_binding(),
            },
            BindGroupEntry {
                binding: 1,
                resource: screen_buffer.as_entire_binding(),
            },
        ],
    });
    if cache.len() >= PRESENT_CACHE_CAPACITY {
        cache.remove(0);
    }
    cache.push((frame.pixels.clone(), bind_group.clone()));
    bind_group
}

impl RenderControlPipeline for WorldRenderer {
    fn render(&mut self, frame: &mut RenderFrame<'_>, region: [u32; 4]) {
        self.draw(frame, region);
    }
}

#[cfg(test)]
mod tests;
