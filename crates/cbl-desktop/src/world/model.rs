use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Pod, Serialize, Zeroable)]
#[repr(C)]
pub(crate) struct MeshVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub(crate) struct MeshModel {
    pub vertices: Vec<MeshVertex>,
    pub indices: Vec<u32>,
    pub albedo: [f32; 3],
}

impl MeshModel {
    pub fn unit_cube() -> Self {
        let axes = [Vec3::X, Vec3::Y, Vec3::Z];
        let mut vertices = Vec::with_capacity(24);
        let mut indices = Vec::with_capacity(36);

        for (axis, normal) in axes.into_iter().enumerate() {
            for sign in [1.0_f32, -1.0] {
                let (u, v) = match sign {
                    1.0 => (axes[(axis + 1) % 3], axes[(axis + 2) % 3]),
                    _ => (axes[(axis + 2) % 3], axes[(axis + 1) % 3]),
                };
                let center = normal * sign;
                let base = vertices.len() as u32;
                for (su, sv) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                    vertices.push(MeshVertex {
                        position: ((center + u * su + v * sv) * 0.5).to_array(),
                        normal: (normal * sign).to_array(),
                    });
                }
                indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
            }
        }

        Self {
            vertices,
            indices,
            albedo: [0.85, 0.55, 0.35],
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub(crate) struct EnvelopeModel {
    pub points: Vec<[f32; 3]>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(tag = "type", content = "data")]
pub(crate) enum Model {
    Mesh(MeshModel),
    Envelope(EnvelopeModel),
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(default)]
pub(crate) struct Transform {
    pub translation: [f32; 3],
    pub rotation: [f32; 4],
    pub scale: [f32; 3],
}

impl Default for Transform {
    fn default() -> Self {
        Self {
            translation: [0.0; 3],
            rotation: [0.0, 0.0, 0.0, 1.0],
            scale: [1.0; 3],
        }
    }
}

impl Transform {
    pub fn matrix(self) -> glam::Mat4 {
        glam::Mat4::from_scale_rotation_translation(
            Vec3::from_array(self.scale),
            glam::Quat::from_array(self.rotation),
            Vec3::from_array(self.translation),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unit_cube_mesh_has_outward_triangles() {
        let cube = MeshModel::unit_cube();
        assert_eq!(cube.vertices.len(), 24);
        assert_eq!(cube.indices.len(), 36);

        for triangle in cube.indices.chunks(3) {
            let [a, b, c] = [triangle[0], triangle[1], triangle[2]]
                .map(|index| Vec3::from(cube.vertices[index as usize].position));
            let geometric_normal = (b - a).cross(c - a);
            let centroid = (a + b + c) / 3.0;
            assert!(geometric_normal.dot(centroid) > 0.0);
        }
    }

    #[test]
    fn transform_defaults_to_identity() {
        let point = Transform::default().matrix() * glam::Vec4::new(1.0, 2.0, 3.0, 1.0);
        assert_eq!(point, glam::Vec4::new(1.0, 2.0, 3.0, 1.0));
    }
}
