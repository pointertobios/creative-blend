//! 单位立方体的顶点数据。

use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use wgpu::vertex_attr_array;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Vertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
}

impl Vertex {
    pub const LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: size_of::<Vertex>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &vertex_attr_array![0 => Float32x3, 1 => Float32x3],
    };
}

/// 生成以原点为中心、棱长为 `2 * half_extent` 的立方体。
///
/// 每个面独立顶点以携带面法线，三角形按外向逆时针绕序排列，索引为 `u16`。
pub fn cube(half_extent: f32) -> (Vec<Vertex>, Vec<u16>) {
    let axes = [Vec3::X, Vec3::Y, Vec3::Z];
    let mut vertices = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);

    for (axis, normal) in axes.into_iter().enumerate() {
        for sign in [1.0_f32, -1.0] {
            // (u, v, normal) 保持右手系，保证从法线一侧看过去四个角是逆时针的。
            let (u, v) = match sign {
                1.0 => (axes[(axis + 1) % 3], axes[(axis + 2) % 3]),
                _ => (axes[(axis + 2) % 3], axes[(axis + 1) % 3]),
            };
            let center = normal * sign;
            let base = vertices.len() as u16;
            for (su, sv) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                vertices.push(Vertex {
                    position: ((center + u * su + v * sv) * half_extent).to_array(),
                    normal: (normal * sign).to_array(),
                });
            }
            indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
    }

    (vertices, indices)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_triangle_faces_outward() {
        let (vertices, indices) = cube(1.0);
        assert_eq!(vertices.len(), 24);
        assert_eq!(indices.len(), 36);

        for triangle in indices.chunks(3) {
            let [a, b, c] = [triangle[0], triangle[1], triangle[2]]
                .map(|i| Vec3::from(vertices[i as usize].position));
            let geometric_normal = (b - a).cross(c - a);
            let centroid = (a + b + c) / 3.0;
            assert!(
                geometric_normal.dot(centroid) > 0.0,
                "三角形 {a:?} {b:?} {c:?} 的绕序与法线方向不一致"
            );
        }
    }
}
