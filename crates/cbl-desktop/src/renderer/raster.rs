//! 与路径追踪完全独立的三维光栅层：编辑把手与世界三向轴在这里用带光照的实体网格绘制。
//!
//! 每帧从场景侧拿到一组 [`RasterPrimitive`]，按网格种类分组后实例化绘制。实体与引导线共用
//! 离屏的多重采样颜色与深度缓冲，再由 [`super::layers::LayeredTarget`] 一次性叠到场景缓冲，
//! 因此边缘获得抗锯齿。本层只在本层内部做遮挡判定，不与路径追踪结果交换深度，所以实体始终
//! 完整显示在画面最上层。世界把手与世界三向轴用两次绘制完成：后者在自己的小视口里重新清空
//! 深度，避免与把手互相遮挡。

use std::mem::size_of;

use bytemuck::{Pod, Zeroable};
use glam::{Mat3, Mat4};
use wgpu::{
    BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayoutDescriptor,
    BindGroupLayoutEntry, BindingType, BlendState, Buffer, BufferBindingType, BufferUsages, Color,
    ColorTargetState, ColorWrites, CommandEncoder, CompareFunction, DepthBiasState,
    DepthStencilState, Device, FragmentState, IndexFormat, LoadOp, MultisampleState, Operations,
    PipelineCompilationOptions, PipelineLayoutDescriptor, PrimitiveState, PrimitiveTopology, Queue,
    RenderPassColorAttachment, RenderPassDepthStencilAttachment, RenderPassDescriptor,
    RenderPipeline, RenderPipelineDescriptor, ShaderModuleDescriptor, ShaderSource, ShaderStages,
    StencilState, StoreOp, TextureFormat, VertexState, util::DeviceExt,
};

use crate::profile::profile_scope;

use super::layers::{LayeredTarget, clip_rect};

/// 光栅层可用的实体网格。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MeshKind {
    Sphere,
    Cylinder,
    Cone,
    Cube,
    Ring,
    Quad,
    QuadFrame,
}

impl MeshKind {
    const ALL: [Self; 7] = [
        Self::Sphere,
        Self::Cylinder,
        Self::Cone,
        Self::Cube,
        Self::Ring,
        Self::Quad,
        Self::QuadFrame,
    ];

    fn index(self) -> usize {
        self as usize
    }
}

/// 一个待光栅化的实体：网格种类、模型矩阵、线性空间颜色与悬停高亮强度。
#[derive(Clone, Copy, Debug)]
pub(crate) struct RasterPrimitive {
    pub mesh: MeshKind,
    pub model: Mat4,
    pub color: [f32; 3],
    pub highlight: f32,
}

/// 一次光栅绘制：相机矩阵、视口矩形与全部实体。
pub(crate) struct RasterPass {
    pub view_projection: Mat4,
    /// 摄像机旋转（世界法线到视空间法线）；平移部分不起作用。
    pub view: Mat4,
    /// `[x, y, width, height]`，物理像素；投影映射到这块区域。
    pub viewport: [u32; 4],
    /// `[x, y, width, height]`，物理像素；只在这块区域内产生片元。
    pub scissor: [u32; 4],
    pub primitives: Vec<RasterPrimitive>,
}

/// 一帧的光栅层内容；两个通道各自独立清空深度。
#[derive(Default)]
pub(crate) struct RasterFrame {
    /// 世界中选中实体的编辑把手。
    pub world: Option<RasterPass>,
    /// 右上角的世界三向轴。
    pub axis: Option<RasterPass>,
}

/// 光栅层渲染器；网格常驻，实例缓冲按需增长。
pub(crate) struct RasterRenderer {
    pipeline: RenderPipeline,
    layers: [Layer; 2],
    meshes: [GpuMesh; 7],
}

struct Layer {
    uniform: Buffer,
    bind_group: BindGroup,
    instances: InstanceStorage,
}

struct InstanceStorage {
    buffer: Buffer,
    capacity: u64,
}

struct GpuMesh {
    vertices: Buffer,
    indices: Buffer,
    index_count: u32,
}

#[derive(Clone, Copy)]
struct InstanceGroup {
    kind: MeshKind,
    start: u32,
    count: u32,
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct SceneUniform {
    view_projection: [[f32; 4]; 4],
    view_rotation: [[f32; 4]; 4],
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct MeshVertex {
    position: [f32; 3],
    normal: [f32; 3],
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct InstanceRaw {
    model: [[f32; 4]; 4],
    normal: [[f32; 4]; 3],
    /// `rgb` 颜色，`a` 是悬停高亮强度。
    color: [f32; 4],
}

const INITIAL_INSTANCE_BYTES: u64 = 128 * 32;

/// 面片圆环的内半径相对外半径的比例；环宽为外半径的 15%。
pub(crate) const RING_INNER_RATIO: f32 = 0.85;

impl RasterRenderer {
    /// `samples` 为共享离屏目标的采样数；不支持多重采样时传 1。
    pub(crate) fn new(device: &Device, format: TextureFormat, samples: u32) -> Self {
        let shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("raster layer"),
            source: ShaderSource::Wgsl(include_str!("raster.wgsl").into()),
        });
        let layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("raster layer"),
            entries: &[BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::VERTEX_FRAGMENT,
                ty: BindingType::Buffer {
                    ty: BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("raster layer"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = profile_scope!("raster.init.pipeline", {
            create_pipeline(device, &shader, &pipeline_layout, format, samples)
        });
        let layers = std::array::from_fn(|_| {
            let uniform = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("raster layer"),
                size: size_of::<SceneUniform>() as u64,
                usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bind_group = device.create_bind_group(&BindGroupDescriptor {
                label: Some("raster layer"),
                layout: &layout,
                entries: &[BindGroupEntry {
                    binding: 0,
                    resource: uniform.as_entire_binding(),
                }],
            });
            Layer {
                uniform,
                bind_group,
                instances: InstanceStorage {
                    buffer: device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("raster layer instances"),
                        size: INITIAL_INSTANCE_BYTES,
                        usage: BufferUsages::VERTEX | BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    }),
                    capacity: INITIAL_INSTANCE_BYTES,
                },
            }
        });
        let meshes = MeshKind::ALL.map(|kind| {
            let mesh = mesh_data(kind);
            let vertices = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("raster mesh vertices"),
                contents: bytemuck::cast_slice(&mesh.vertices),
                usage: BufferUsages::VERTEX,
            });
            let indices = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("raster mesh indices"),
                contents: bytemuck::cast_slice(&mesh.indices),
                usage: BufferUsages::INDEX,
            });
            GpuMesh {
                vertices,
                indices,
                index_count: mesh.indices.len() as u32,
            }
        });
        Self {
            pipeline,
            layers,
            meshes,
        }
    }

    /// 把 `frame` 的两层依次画到共享离屏缓冲；返回是否真的画了实体。
    ///
    /// `clear_color` 表示本次绘制是否是引导线层与光栅层中的第一次；只有第一次才清空颜色。
    pub(crate) fn draw(
        &mut self,
        device: &Device,
        queue: &Queue,
        encoder: &mut CommandEncoder,
        target: &LayeredTarget,
        clear_color: bool,
        frame: &RasterFrame,
    ) -> bool {
        let mut drew = false;
        if let Some(pass) = &frame.world {
            drew |= self.draw_pass(
                device,
                queue,
                encoder,
                target,
                0,
                pass,
                clear_color && !drew,
            );
        }
        if let Some(pass) = &frame.axis {
            drew |= self.draw_pass(
                device,
                queue,
                encoder,
                target,
                1,
                pass,
                clear_color && !drew,
            );
        }
        drew
    }

    fn draw_pass(
        &mut self,
        device: &Device,
        queue: &Queue,
        encoder: &mut CommandEncoder,
        target: &LayeredTarget,
        index: usize,
        pass: &RasterPass,
        clear_color: bool,
    ) -> bool {
        let Some(viewport) = clip_rect(pass.viewport, target.size()) else {
            return false;
        };
        let Some(scissor) = clip_rect(pass.scissor, target.size()) else {
            return false;
        };
        profile_scope!("raster.draw_pass", {
            queue.write_buffer(
                &self.layers[index].uniform,
                0,
                bytemuck::bytes_of(&SceneUniform {
                    view_projection: pass.view_projection.to_cols_array_2d(),
                    view_rotation: pass.view.to_cols_array_2d(),
                }),
            );
            let (instances, groups) = build_instances(&pass.primitives);
            if instances.is_empty() {
                return false;
            }
            self.layers[index]
                .instances
                .upload(device, queue, bytemuck::cast_slice(&instances));
            let layer = &self.layers[index];
            let mut render_pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("raster layer"),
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
                depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                    view: target.depth_view(),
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
            render_pass.set_viewport(
                viewport[0] as f32,
                viewport[1] as f32,
                viewport[2] as f32,
                viewport[3] as f32,
                0.0,
                1.0,
            );
            render_pass.set_scissor_rect(scissor[0], scissor[1], scissor[2], scissor[3]);
            render_pass.set_pipeline(&self.pipeline);
            render_pass.set_bind_group(0, &layer.bind_group, &[]);
            for group in groups {
                let mesh = &self.meshes[group.kind.index()];
                let stride = size_of::<InstanceRaw>() as u64;
                let start = group.start as u64 * stride;
                let end = (group.start + group.count) as u64 * stride;
                render_pass.set_vertex_buffer(0, mesh.vertices.slice(..));
                render_pass.set_vertex_buffer(1, layer.instances.buffer.slice(start..end));
                render_pass.set_index_buffer(mesh.indices.slice(..), IndexFormat::Uint32);
                render_pass.draw_indexed(0..mesh.index_count, 0, 0..group.count);
            }
            true
        })
    }
}

impl InstanceStorage {
    fn upload(&mut self, device: &Device, queue: &Queue, bytes: &[u8]) {
        let required = bytes.len() as u64;
        if required > self.capacity {
            self.capacity = required.next_power_of_two();
            self.buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("raster layer instances"),
                size: self.capacity,
                usage: BufferUsages::VERTEX | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        queue.write_buffer(&self.buffer, 0, bytes);
    }
}

fn build_instances(primitives: &[RasterPrimitive]) -> (Vec<InstanceRaw>, Vec<InstanceGroup>) {
    let mut instances = Vec::with_capacity(primitives.len());
    let mut groups = Vec::new();
    for kind in MeshKind::ALL {
        let start = instances.len() as u32;
        for primitive in primitives.iter().filter(|primitive| primitive.mesh == kind) {
            let normal = Mat3::from_mat4(primitive.model).inverse().transpose();
            instances.push(InstanceRaw {
                model: primitive.model.to_cols_array_2d(),
                normal: [
                    [normal.x_axis.x, normal.y_axis.x, normal.z_axis.x, 0.0],
                    [normal.x_axis.y, normal.y_axis.y, normal.z_axis.y, 0.0],
                    [normal.x_axis.z, normal.y_axis.z, normal.z_axis.z, 0.0],
                ],
                color: [
                    primitive.color[0],
                    primitive.color[1],
                    primitive.color[2],
                    primitive.highlight,
                ],
            });
        }
        let count = instances.len() as u32 - start;
        if count > 0 {
            groups.push(InstanceGroup { kind, start, count });
        }
    }
    (instances, groups)
}

fn create_pipeline(
    device: &Device,
    shader: &wgpu::ShaderModule,
    pipeline_layout: &wgpu::PipelineLayout,
    format: TextureFormat,
    samples: u32,
) -> RenderPipeline {
    device.create_render_pipeline(&RenderPipelineDescriptor {
        label: Some("raster layer"),
        layout: Some(pipeline_layout),
        vertex: VertexState {
            module: shader,
            entry_point: Some("vs_main"),
            compilation_options: PipelineCompilationOptions::default(),
            buffers: &[Some(mesh_layout()), Some(instance_layout())],
        },
        primitive: PrimitiveState {
            topology: PrimitiveTopology::TriangleList,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: Some(DepthStencilState {
            format: TextureFormat::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(CompareFunction::Less),
            stencil: StencilState::default(),
            bias: DepthBiasState::default(),
        }),
        multisample: MultisampleState {
            count: samples,
            ..Default::default()
        },
        fragment: Some(FragmentState {
            module: shader,
            entry_point: Some("fs_main"),
            compilation_options: PipelineCompilationOptions::default(),
            targets: &[Some(ColorTargetState {
                format,
                blend: Some(BlendState::REPLACE),
                write_mask: ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

fn mesh_layout() -> wgpu::VertexBufferLayout<'static> {
    wgpu::VertexBufferLayout {
        array_stride: size_of::<MeshVertex>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &[
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x3,
                offset: 0,
                shader_location: 0,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x3,
                offset: 12,
                shader_location: 1,
            },
        ],
    }
}

fn instance_layout() -> wgpu::VertexBufferLayout<'static> {
    const VEC4: u64 = 16;
    wgpu::VertexBufferLayout {
        array_stride: size_of::<InstanceRaw>() as u64,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: &[
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x4,
                offset: 0,
                shader_location: 2,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x4,
                offset: VEC4,
                shader_location: 3,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x4,
                offset: 2 * VEC4,
                shader_location: 4,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x4,
                offset: 3 * VEC4,
                shader_location: 5,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x4,
                offset: 4 * VEC4,
                shader_location: 6,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x4,
                offset: 5 * VEC4,
                shader_location: 7,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x4,
                offset: 6 * VEC4,
                shader_location: 8,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x4,
                offset: 7 * VEC4,
                shader_location: 9,
            },
        ],
    }
}

struct MeshData {
    vertices: Vec<MeshVertex>,
    indices: Vec<u32>,
}

impl MeshData {
    fn new() -> Self {
        Self {
            vertices: Vec::new(),
            indices: Vec::new(),
        }
    }

    fn vertex(&mut self, position: [f32; 3], normal: [f32; 3]) -> u32 {
        let index = self.vertices.len() as u32;
        self.vertices.push(MeshVertex { position, normal });
        index
    }

    fn triangle(&mut self, a: u32, b: u32, c: u32) {
        self.indices.extend([a, b, c]);
    }
}

fn mesh_data(kind: MeshKind) -> MeshData {
    match kind {
        MeshKind::Sphere => sphere(20, 32),
        MeshKind::Cylinder => cylinder(32),
        MeshKind::Cone => cone(32),
        MeshKind::Cube => cube(),
        MeshKind::Ring => ring(96),
        MeshKind::Quad => quad(),
        MeshKind::QuadFrame => quad_frame(),
    }
}

fn sphere(stacks: u32, slices: u32) -> MeshData {
    let mut mesh = MeshData::new();
    for stack in 0..=stacks {
        let theta = std::f32::consts::PI * stack as f32 / stacks as f32;
        let (sin_theta, cos_theta) = theta.sin_cos();
        for slice in 0..=slices {
            let phi = std::f32::consts::TAU * slice as f32 / slices as f32;
            let (sin_phi, cos_phi) = phi.sin_cos();
            let normal = [sin_theta * cos_phi, cos_theta, sin_theta * sin_phi];
            mesh.vertex(normal, normal);
        }
    }
    let row = slices + 1;
    for stack in 0..stacks {
        for slice in 0..slices {
            let a = stack * row + slice;
            let b = a + row;
            mesh.triangle(a, b, a + 1);
            mesh.triangle(a + 1, b, b + 1);
        }
    }
    mesh
}

fn cylinder(slices: u32) -> MeshData {
    let mut mesh = MeshData::new();
    let mut bottom = Vec::with_capacity(slices as usize);
    let mut top = Vec::with_capacity(slices as usize);
    for slice in 0..=slices {
        let phi = std::f32::consts::TAU * slice as f32 / slices as f32;
        let (sin_phi, cos_phi) = phi.sin_cos();
        let normal = [cos_phi, 0.0, sin_phi];
        bottom.push(mesh.vertex([cos_phi, -1.0, sin_phi], normal));
        top.push(mesh.vertex([cos_phi, 1.0, sin_phi], normal));
    }
    for slice in 0..slices as usize {
        let b0 = bottom[slice];
        let b1 = bottom[slice + 1];
        let t0 = top[slice];
        let t1 = top[slice + 1];
        mesh.triangle(b0, b1, t0);
        mesh.triangle(t0, b1, t1);
    }
    let bottom_center = mesh.vertex([0.0, -1.0, 0.0], [0.0, -1.0, 0.0]);
    let mut bottom_ring = Vec::with_capacity(slices as usize);
    for slice in 0..slices {
        let phi = std::f32::consts::TAU * slice as f32 / slices as f32;
        let (sin_phi, cos_phi) = phi.sin_cos();
        bottom_ring.push(mesh.vertex([cos_phi, -1.0, sin_phi], [0.0, -1.0, 0.0]));
    }
    for slice in 0..slices as usize {
        mesh.triangle(
            bottom_center,
            bottom_ring[(slice + 1) % bottom_ring.len()],
            bottom_ring[slice],
        );
    }
    let top_center = mesh.vertex([0.0, 1.0, 0.0], [0.0, 1.0, 0.0]);
    let mut top_ring = Vec::with_capacity(slices as usize);
    for slice in 0..slices {
        let phi = std::f32::consts::TAU * slice as f32 / slices as f32;
        let (sin_phi, cos_phi) = phi.sin_cos();
        top_ring.push(mesh.vertex([cos_phi, 1.0, sin_phi], [0.0, 1.0, 0.0]));
    }
    for slice in 0..slices as usize {
        mesh.triangle(
            top_center,
            top_ring[slice],
            top_ring[(slice + 1) % top_ring.len()],
        );
    }
    mesh
}

fn cone(slices: u32) -> MeshData {
    let mut mesh = MeshData::new();
    let mut sides = Vec::with_capacity(slices as usize + 1);
    for slice in 0..=slices {
        let phi = std::f32::consts::TAU * slice as f32 / slices as f32;
        let (sin_phi, cos_phi) = phi.sin_cos();
        let normal = [2.0 * cos_phi, 1.0, 2.0 * sin_phi];
        let length = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
        let normal = [normal[0] / length, normal[1] / length, normal[2] / length];
        let bottom = mesh.vertex([cos_phi, -1.0, sin_phi], normal);
        let apex = mesh.vertex([0.0, 1.0, 0.0], normal);
        sides.push((bottom, apex));
    }
    for slice in 0..slices as usize {
        let (b0, a0) = sides[slice];
        let (b1, a1) = sides[slice + 1];
        mesh.triangle(b0, b1, a0);
        mesh.triangle(a0, b1, a1);
    }
    let center = mesh.vertex([0.0, -1.0, 0.0], [0.0, -1.0, 0.0]);
    let mut ring = Vec::with_capacity(slices as usize);
    for slice in 0..slices {
        let phi = std::f32::consts::TAU * slice as f32 / slices as f32;
        let (sin_phi, cos_phi) = phi.sin_cos();
        ring.push(mesh.vertex([cos_phi, -1.0, sin_phi], [0.0, -1.0, 0.0]));
    }
    for slice in 0..slices as usize {
        mesh.triangle(center, ring[(slice + 1) % ring.len()], ring[slice]);
    }
    mesh
}

fn cube() -> MeshData {
    const FACES: [([f32; 3], [f32; 3], [f32; 3]); 6] = [
        ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
        ([-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
        ([0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]),
        ([0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]),
        ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
        ([0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
    ];
    let mut mesh = MeshData::new();
    for (normal, u, v) in FACES {
        let start = mesh.vertices.len() as u32;
        for (su, sv) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
            let position = [
                normal[0] + u[0] * su + v[0] * sv,
                normal[1] + u[1] * su + v[1] * sv,
                normal[2] + u[2] * su + v[2] * sv,
            ];
            mesh.vertex(position, normal);
        }
        mesh.triangle(start, start + 1, start + 2);
        mesh.triangle(start, start + 2, start + 3);
    }
    mesh
}

fn quad() -> MeshData {
    let mut mesh = MeshData::new();
    for (x, y) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
        mesh.vertex([x, y, 0.0], [0.0, 0.0, 1.0]);
    }
    mesh.triangle(0, 1, 2);
    mesh.triangle(0, 2, 3);
    mesh
}

fn quad_frame() -> MeshData {
    const INNER: f32 = 0.72;
    let mut mesh = MeshData::new();
    let outer = [
        mesh.vertex([-1.0, -1.0, 0.0], [0.0, 0.0, 1.0]),
        mesh.vertex([1.0, -1.0, 0.0], [0.0, 0.0, 1.0]),
        mesh.vertex([1.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
        mesh.vertex([-1.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
    ];
    let inner = [
        mesh.vertex([-INNER, -INNER, 0.0], [0.0, 0.0, 1.0]),
        mesh.vertex([INNER, -INNER, 0.0], [0.0, 0.0, 1.0]),
        mesh.vertex([INNER, INNER, 0.0], [0.0, 0.0, 1.0]),
        mesh.vertex([-INNER, INNER, 0.0], [0.0, 0.0, 1.0]),
    ];
    for side in 0..4 {
        let next = (side + 1) % 4;
        mesh.triangle(outer[side], outer[next], inner[next]);
        mesh.triangle(outer[side], inner[next], inner[side]);
    }
    mesh
}

fn ring(segments: u32) -> MeshData {
    let mut mesh = MeshData::new();
    let mut outer = Vec::with_capacity(segments as usize + 1);
    let mut inner = Vec::with_capacity(segments as usize + 1);
    for segment in 0..=segments {
        let angle = std::f32::consts::TAU * segment as f32 / segments as f32;
        let (sin, cos) = angle.sin_cos();
        outer.push(mesh.vertex([cos, sin, 0.0], [0.0, 0.0, 1.0]));
        inner.push(mesh.vertex(
            [cos * RING_INNER_RATIO, sin * RING_INNER_RATIO, 0.0],
            [0.0, 0.0, 1.0],
        ));
    }
    for segment in 0..segments as usize {
        let o0 = outer[segment];
        let o1 = outer[segment + 1];
        let i0 = inner[segment];
        let i1 = inner[segment + 1];
        mesh.triangle(o0, o1, i1);
        mesh.triangle(o0, i1, i0);
    }
    mesh
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::renderer::validate_wgsl;

    #[test]
    fn raster_shader_is_valid() {
        validate_wgsl(include_str!("raster.wgsl"));
    }

    #[test]
    fn every_mesh_is_indexed_with_finite_unit_normals() {
        for kind in MeshKind::ALL {
            let mesh = mesh_data(kind);
            assert!(!mesh.vertices.is_empty(), "{kind:?}");
            assert_eq!(mesh.indices.len() % 3, 0, "{kind:?}");
            assert!(
                mesh.indices
                    .iter()
                    .all(|index| (*index as usize) < mesh.vertices.len()),
                "{kind:?}"
            );
            for vertex in &mesh.vertices {
                assert!(
                    vertex.position.iter().all(|value| value.is_finite()),
                    "{kind:?}"
                );
                let length = (vertex.normal[0] * vertex.normal[0]
                    + vertex.normal[1] * vertex.normal[1]
                    + vertex.normal[2] * vertex.normal[2])
                    .sqrt();
                assert!(
                    (length - 1.0).abs() < 1e-4,
                    "{kind:?} normal length {length}"
                );
            }
        }
    }

    #[test]
    fn instances_are_grouped_by_mesh_with_stable_ranges() {
        let primitives = [
            RasterPrimitive {
                mesh: MeshKind::Ring,
                model: Mat4::IDENTITY,
                color: [1.0, 0.0, 0.0],
                highlight: 0.0,
            },
            RasterPrimitive {
                mesh: MeshKind::Sphere,
                model: Mat4::IDENTITY,
                color: [0.0, 1.0, 0.0],
                highlight: 1.0,
            },
            RasterPrimitive {
                mesh: MeshKind::Ring,
                model: Mat4::IDENTITY,
                color: [0.0, 0.0, 1.0],
                highlight: 0.0,
            },
        ];
        let (instances, groups) = build_instances(&primitives);
        assert_eq!(instances.len(), 3);
        assert_eq!(groups.len(), 2);
        assert_eq!(groups[0].kind, MeshKind::Sphere);
        assert_eq!((groups[0].start, groups[0].count), (0, 1));
        assert_eq!(groups[1].kind, MeshKind::Ring);
        assert_eq!((groups[1].start, groups[1].count), (1, 2));
        assert_eq!(instances[0].color[3], 1.0);
    }

    #[test]
    fn ring_mesh_is_a_flat_annulus() {
        let mesh = mesh_data(MeshKind::Ring);
        assert!(mesh.vertices.iter().all(|vertex| vertex.position[2] == 0.0));
        let radii: Vec<f32> = mesh
            .vertices
            .iter()
            .map(|vertex| vertex.position[0].hypot(vertex.position[1]))
            .collect();
        let outer = radii.iter().copied().fold(0.0_f32, f32::max);
        let inner = radii.iter().copied().fold(f32::INFINITY, f32::min);
        assert!((outer - 1.0).abs() < 1e-5);
        assert!((inner - RING_INNER_RATIO).abs() < 1e-5);
    }
}
