use std::f32::consts::{PI, TAU};

use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use serde::{Deserialize, Serialize};

/// 球面的半径，与 [`MeshModel::unit_cube`] 的边长一致，两者直径相同。
const SPHERE_RADIUS: f32 = 0.5;

/// 顶点：世界展开会分别用 `position` 求几何、用 `normal` 做逐顶点法线插值、
/// 用 `uv` 采样法线图与参数图。
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Pod, Serialize, Zeroable)]
#[repr(C)]
pub(crate) struct MeshVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
}

/// 行优先的 RGBA8 贴图，`pixels.len()` 必须等于 `width * height * 4`。
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub(crate) struct Texture {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
}

/// 法线的来源，每个实体选择一种。
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(tag = "type", content = "data")]
pub(crate) enum NormalSource {
    /// 每个表面使用其几何法线（平面着色）。
    Flat,
    /// 每个顶点一个法线，按实体指定的方式插值。
    Vertex { interpolation: NormalInterpolation },
    /// 切线空间法线图，按 uv 采样；红绿蓝对应切线空间的 x/y/z。
    Map(Texture),
}

/// 顶点法线的插值方式。
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
pub(crate) enum NormalInterpolation {
    /// 重心坐标线性插值。
    Smooth,
    /// 忽略顶点法线，改用面法线。
    Flat,
}

/// 以法线为极轴的反射函数。`reflectance` 是半球上 `∫ f · cosθ dω` 的总反射强度，
/// 每通道必须在 `[0, 1]`，从而保证能量守恒。
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(tag = "type", content = "data")]
pub(crate) enum Reflection {
    /// 理想漫反射：半球上强度与入射方向无关。
    Diffuse { reflectance: [f32; 3] },
    /// θ/φ 可分离二维高斯反射，中心为理想镜面出射方向 `reflect(ω_i, n)`；
    /// `sigma = [σθ, σφ]` 单位为弧度，σ 越小越接近镜面。φ 以 uv 的 u 方向在镜面方向
    /// 垂直平面上的投影为 0。
    Gaussian {
        sigma: [f32; 2],
        reflectance: [f32; 3],
    },
    /// 镜面反射：只有镜面方向有强度。
    Specular { reflectance: [f32; 3] },
}

/// 参数图反射的单个颜色通道：形状贴图与标量反射强度。
///
/// 贴图每个 texel 的红、绿通道编码高斯宽度 σθ、σφ，分别按 `π/2`、`π` 归一化；
/// 蓝、Alpha 通道未使用。
#[derive(Clone, Debug, Deserialize, Serialize)]
pub(crate) struct GaussianChannel {
    pub texture: Texture,
    pub reflectance: f32,
}

/// 反射函数参数的组织形式。
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(tag = "type", content = "data")]
pub(crate) enum ReflectionSource {
    /// 全实体统一一个反射函数。
    Uniform(Reflection),
    /// 每个三角形一个 id，指向 `functions` 中的反射函数；缺失或越界的 id 视为全黑。
    Groups {
        functions: Vec<Reflection>,
        triangle_ids: Vec<u32>,
    },
    /// 三个颜色通道各自提供一张高斯形状贴图与一个标量反射强度，顺序为 R、G、B。
    Map { channels: Box<[GaussianChannel; 3]> },
}

/// 表面外观：法线来源与反射函数来源。
#[derive(Clone, Debug, Deserialize, Serialize)]
pub(crate) struct Surface {
    pub normals: NormalSource,
    pub reflections: ReflectionSource,
}

impl Surface {
    /// 平面着色 + 漫反射，常用于程序化生成的占位实体。
    pub fn diffuse_flat(reflectance: [f32; 3]) -> Self {
        Self {
            normals: NormalSource::Flat,
            reflections: ReflectionSource::Uniform(Reflection::Diffuse { reflectance }),
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub(crate) struct MeshModel {
    pub vertices: Vec<MeshVertex>,
    pub indices: Vec<u32>,
    pub surface: Surface,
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
                        uv: [(su + 1.0) * 0.5, (sv + 1.0) * 0.5],
                    });
                }
                indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
            }
        }

        Self {
            vertices,
            indices,
            surface: Surface::diffuse_flat([0.85, 0.55, 0.35]),
        }
    }

    /// 经纬网格球，`latitude_divisions` 个纬度带、`longitude_divisions` 个经度带。
    ///
    /// 顶点法线取归一化位置，插值后得到光滑球面。`u` 沿经度递增，`v` 从北极到南极。
    /// 两极为每个经度带各自的顶点，位置相同但 `u` 不同以保持经度连续；极点处的
    /// 退化三角形不生成索引。
    ///
    /// # Panics
    ///
    /// 任一方向的等分数少于 2 时 panic。
    pub fn uv_sphere(latitude_divisions: u32, longitude_divisions: u32) -> Self {
        assert!(latitude_divisions >= 2, "纬度等分数必须至少为 2");
        assert!(longitude_divisions >= 2, "经度等分数必须至少为 2");

        let latitude_bands = latitude_divisions as usize;
        let longitude_bands = longitude_divisions as usize;
        let mut vertices = Vec::with_capacity((latitude_bands + 1) * (longitude_bands + 1));

        for latitude in 0..=latitude_bands {
            let theta = PI * latitude as f32 / latitude_divisions as f32;
            let (sin_theta, cos_theta) = theta.sin_cos();
            for longitude in 0..=longitude_bands {
                let phi = TAU * longitude as f32 / longitude_divisions as f32;
                let (sin_phi, cos_phi) = phi.sin_cos();
                let normal = Vec3::new(sin_theta * cos_phi, cos_theta, sin_theta * sin_phi);
                vertices.push(MeshVertex {
                    position: (normal * SPHERE_RADIUS).to_array(),
                    normal: normal.to_array(),
                    uv: [
                        longitude as f32 / longitude_divisions as f32,
                        latitude as f32 / latitude_divisions as f32,
                    ],
                });
            }
        }

        let mut indices = Vec::with_capacity(latitude_bands * longitude_bands * 6);
        let row = longitude_bands + 1;
        for latitude in 0..latitude_bands {
            for longitude in 0..longitude_bands {
                let north_west = (latitude * row + longitude) as u32;
                let north_east = north_west + 1;
                let south_west = ((latitude + 1) * row + longitude) as u32;
                let south_east = south_west + 1;
                if latitude != 0 {
                    indices.extend_from_slice(&[north_west, north_east, south_east]);
                }
                if latitude + 1 != latitude_bands {
                    indices.extend_from_slice(&[north_west, south_east, south_west]);
                }
            }
        }

        Self {
            vertices,
            indices,
            surface: Surface {
                normals: NormalSource::Vertex {
                    interpolation: NormalInterpolation::Smooth,
                },
                reflections: ReflectionSource::Uniform(Reflection::Diffuse {
                    reflectance: [0.85; 3],
                }),
            },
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
    fn uv_sphere_has_outward_triangles_and_radial_normals() {
        let sphere = MeshModel::uv_sphere(24, 16);
        assert_eq!(sphere.vertices.len(), 25 * 17);
        assert_eq!(sphere.indices.len(), (24 * 16 * 2 - 16 * 2) * 3);

        for vertex in &sphere.vertices {
            let position = Vec3::from(vertex.position);
            let normal = Vec3::from(vertex.normal);
            assert!((position.length() - SPHERE_RADIUS).abs() < 1e-6);
            assert!((normal - position.normalize()).length() < 1e-6);
        }

        for triangle in sphere.indices.chunks(3) {
            let [a, b, c] = [triangle[0], triangle[1], triangle[2]]
                .map(|index| Vec3::from(sphere.vertices[index as usize].position));
            let geometric_normal = (b - a).cross(c - a);
            let centroid = (a + b + c) / 3.0;
            assert!(geometric_normal.dot(centroid) > 0.0);
        }
    }

    #[test]
    fn unit_cube_uvs_cover_each_face() {
        let cube = MeshModel::unit_cube();
        for face in cube.vertices.chunks(4) {
            let uvs: Vec<_> = face.iter().map(|vertex| vertex.uv).collect();
            assert!(uvs.contains(&[0.0, 0.0]));
            assert!(uvs.contains(&[1.0, 0.0]));
            assert!(uvs.contains(&[1.0, 1.0]));
            assert!(uvs.contains(&[0.0, 1.0]));
        }
    }

    #[test]
    fn transform_defaults_to_identity() {
        let point = Transform::default().matrix() * glam::Vec4::new(1.0, 2.0, 3.0, 1.0);
        assert_eq!(point, glam::Vec4::new(1.0, 2.0, 3.0, 1.0));
    }
}
