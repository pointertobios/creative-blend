//! GPU 侧的路径追踪场景描述：三角形、材质、贴图与方向光。

use bytemuck::{Pod, Zeroable};
use glam::{Vec2, Vec3};
use serde::{Deserialize, Serialize};

/// 未引用贴图时的索引。
pub const NO_TEXTURE: u32 = u32::MAX;

/// 法线来源的 GPU 编码，与 WGSL 中的常量一致。
pub const NORMAL_MODE_FLAT: u32 = 0;
pub const NORMAL_MODE_VERTEX_SMOOTH: u32 = 1;
pub const NORMAL_MODE_VERTEX_FLAT: u32 = 2;
pub const NORMAL_MODE_MAP: u32 = 3;

/// 反射类型的 GPU 编码，与 WGSL 中的常量一致。
pub const REFLECTION_MODE_DIFFUSE: u32 = 0;
pub const REFLECTION_MODE_GAUSSIAN: u32 = 1;
pub const REFLECTION_MODE_SPECULAR: u32 = 2;
pub const REFLECTION_MODE_MAP: u32 = 3;

/// 全局方向光：`direction` 指向光源，只有与它夹角不超过 45° 的方向收到光，
/// 锥边缘做 smoothstep 淡出。`radiance` 是锥内正对光源方向时的辐射亮度。
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
pub struct DirectionalLight {
    pub direction: [f32; 3],
    pub radiance: [f32; 3],
}

impl Default for DirectionalLight {
    fn default() -> Self {
        Self {
            direction: [0.6, 1.0, 0.4],
            radiance: [2.0; 3],
        }
    }
}

impl DirectionalLight {
    #[cfg(test)]
    fn radiance_from(self, sample_direction: Vec3) -> Vec3 {
        let direction = Vec3::from_array(self.direction).normalize();
        let cutoff_cos = std::f32::consts::FRAC_1_SQRT_2;
        let falloff =
            ((sample_direction.dot(direction) - cutoff_cos) / (1.0 - cutoff_cos)).clamp(0.0, 1.0);
        let falloff = falloff * falloff * (3.0 - 2.0 * falloff);
        Vec3::from_array(self.radiance) * falloff
    }
}

/// GPU 侧的三角形：`a` 与两条边给出几何；三个顶点法线与 uv 支持平滑插值与贴图；
/// `material` 指向材质缓冲。
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
#[repr(C)]
pub struct TraceTriangle {
    pub a: [f32; 4],
    pub edge1: [f32; 4],
    pub edge2: [f32; 4],
    pub normal_a: [f32; 4],
    pub normal_b: [f32; 4],
    pub normal_c: [f32; 4],
    pub uv_a: [f32; 4],
    pub uv_b: [f32; 4],
    pub uv_c: [f32; 4],
    /// `x` 为材质索引，其余未使用。
    pub material: [u32; 4],
}

impl TraceTriangle {
    pub fn new(positions: [Vec3; 3], normals: [Vec3; 3], uvs: [Vec2; 3], material: u32) -> Self {
        let [a, b, c] = positions;
        let edge1 = b - a;
        let edge2 = c - a;
        Self {
            a: a.extend(0.0).to_array(),
            edge1: edge1.extend(0.0).to_array(),
            edge2: edge2.extend(0.0).to_array(),
            normal_a: normals[0].extend(0.0).to_array(),
            normal_b: normals[1].extend(0.0).to_array(),
            normal_c: normals[2].extend(0.0).to_array(),
            uv_a: [uvs[0].x, uvs[0].y, 0.0, 0.0],
            uv_b: [uvs[1].x, uvs[1].y, 0.0, 0.0],
            uv_c: [uvs[2].x, uvs[2].y, 0.0, 0.0],
            material: [material, 0, 0, 0],
        }
    }

    /// 还原三个顶点：`edge1`、`edge2` 存的是相对 `a` 的边。
    pub fn vertices(&self) -> [Vec3; 3] {
        let a = Vec3::new(self.a[0], self.a[1], self.a[2]);
        let edge1 = Vec3::new(self.edge1[0], self.edge1[1], self.edge1[2]);
        let edge2 = Vec3::new(self.edge2[0], self.edge2[1], self.edge2[2]);
        [a, a + edge1, a + edge2]
    }
}

/// GPU 侧的材质，与 WGSL 中的 `Material` 对齐。
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
#[repr(C)]
pub struct TraceMaterial {
    /// `x` 为法线来源，`y` 为法线贴图索引。
    pub normals: [u32; 4],
    /// `x` 为反射类型，`y` 为参数贴图索引。
    pub reflection: [u32; 4],
    /// 显式反射的 RGB 强度；参数贴图的标量强度放在 `x`。
    pub reflectance: [f32; 4],
    /// 高斯中心 θ、φ 与宽度 σθ、σφ（弧度）。
    pub gaussian: [f32; 4],
    /// 高斯采样的权重系数，参数贴图由贴图逐 texel 提供。
    pub weight_scale: [f32; 4],
}

/// GPU 侧的贴图元数据：`x` 为起始 texel 偏移，`y`、`z` 为宽高。
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
#[repr(C)]
pub struct TraceTextureInfo {
    pub extent: [u32; 4],
}

/// 所有内嵌贴图打包成的全局缓冲：像素是 RGBA8，权重是参数图逐 texel 的
/// `(factor, norm)` 对（交错排列，每个 texel 两个 `f32`）。
#[derive(Clone, Debug, Default)]
pub struct SceneTextures {
    pub infos: Vec<TraceTextureInfo>,
    pub pixels: Vec<u32>,
    pub weights: Vec<f32>,
}

impl SceneTextures {
    /// 追加一张法线贴图，返回其索引。`pixels` 是行优先的 RGBA8，长度不足时补零。
    pub fn push_normal_map(&mut self, width: u32, height: u32, pixels: &[u8]) -> u32 {
        let weights = vec![0.0; texel_count(width, height) * 2];
        self.push(width, height, pixels, &weights)
    }

    /// 追加一张高斯参数贴图，返回其索引。逐 texel 预计算 `(factor, norm)`。
    ///
    /// 参数图每个 texel 的红、绿通道以 `π/2`、`π` 归一化编码 `[σθ, σφ]`，其余通道未使用。
    pub fn push_reflection_map(&mut self, width: u32, height: u32, pixels: &[u8]) -> u32 {
        let texels = texel_count(width, height);
        let mut weights = Vec::with_capacity(texels * 2);
        for index in 0..texels {
            let sigma = gaussian_sigmas(pixels, index);
            let (factor, norm) = gaussian_normalization(sigma[0], sigma[1]);
            weights.push(factor);
            weights.push(norm);
        }
        self.push(width, height, pixels, &weights)
    }

    fn push(&mut self, width: u32, height: u32, pixels: &[u8], weights: &[f32]) -> u32 {
        let index = u32::try_from(self.infos.len()).expect("贴图数量超过 u32::MAX");
        let offset = u32::try_from(self.pixels.len()).expect("贴图像素数量超过 u32::MAX");
        self.infos.push(TraceTextureInfo {
            extent: [offset, width.max(1), height.max(1), 0],
        });
        let texels = texel_count(width, height);
        let mut packed = Vec::with_capacity(texels);
        packed.extend(
            pixels
                .as_chunks::<4>()
                .0
                .iter()
                .take(texels)
                .map(|pixel| u32::from_le_bytes(*pixel)),
        );
        packed.resize(texels, 0);
        self.pixels.extend(packed);
        let mut weight_data = weights.to_vec();
        weight_data.resize(texels * 2, 0.0);
        self.weights.extend(weight_data);
        index
    }
}

fn texel_count(width: u32, height: u32) -> usize {
    (width as usize).saturating_mul(height as usize).max(1)
}

/// 解码某个 texel 为高斯宽度 `[σθ, σφ]`：红通道按 `π/2`、绿通道按 `π` 归一化。
fn gaussian_sigmas(pixels: &[u8], index: usize) -> [f32; 2] {
    let pixel = pixels
        .get(index * 4..index * 4 + 4)
        .unwrap_or(&[0, 0, 0, 0]);
    [
        pixel[0] as f32 / 255.0 * std::f32::consts::FRAC_PI_2,
        pixel[1] as f32 / 255.0 * std::f32::consts::PI,
    ]
}

/// 高斯反射的归一化常数，θ 以波瓣轴（高斯反射为理想镜面出射方向）为 0。
///
/// 返回 `(factor, norm)`：
/// - `norm = Nθ · Nφ`，其中 `Nθ = ∫_0^{π/2} gθ dθ`、`Nφ = ∫_0^{2π} gφ dφ`；
/// - `factor = norm / Z`，`Z = ∫ gθ gφ cosθ sinθ dθ dφ = Kθ · Nφ`，
///   即 `factor = Nθ / Kθ`。
///
/// 反射函数为 `f = reflectance · g / Z`，方向密度正比于 `g`。
pub fn gaussian_normalization(sigma_theta: f32, sigma_phi: f32) -> (f32, f32) {
    let sigma = sigma_theta.max(1.0e-4);
    let (n_theta, k_theta) = if sigma < 0.05 {
        // 窄峰解析近似：Nθ ≈ σ√(π/2)，Kθ ≈ σ²。
        (sigma * std::f32::consts::FRAC_PI_2.sqrt(), sigma * sigma)
    } else {
        let gaussian = |value: f32| (-value * value / (2.0 * sigma * sigma)).exp();
        const STEPS: usize = 512;
        let step = std::f32::consts::FRAC_PI_2 / STEPS as f32;
        let (mut n_theta, mut k_theta) = (0.0_f32, 0.0_f32);
        for index in 0..STEPS {
            let theta = (index as f32 + 0.5) * step;
            let value = gaussian(theta);
            n_theta += value * step;
            k_theta += value * theta.cos() * theta.sin() * step;
        }
        (n_theta, k_theta)
    };
    let sigma_phi = sigma_phi.max(1.0e-4);
    let n_phi = if sigma_phi < 0.05 {
        sigma_phi * std::f32::consts::TAU.sqrt()
    } else {
        let gaussian = |phi: f32| {
            let wrapped = phi.min(std::f32::consts::TAU - phi);
            (-wrapped * wrapped / (2.0 * sigma_phi * sigma_phi)).exp()
        };
        const STEPS: usize = 512;
        let step = std::f32::consts::TAU / STEPS as f32;
        (0..STEPS)
            .map(|index| gaussian((index as f32 + 0.5) * step) * step)
            .sum::<f32>()
    };
    let norm = n_theta * n_phi;
    if k_theta <= 1.0e-9 || norm <= 1.0e-12 {
        (0.0, norm)
    } else {
        (n_theta / k_theta, norm)
    }
}

#[cfg(test)]
mod tests {
    use super::DirectionalLight;
    use glam::Vec3;

    #[test]
    fn directional_light_fades_to_zero_at_45_degrees() {
        let light = DirectionalLight::default();
        let direction = Vec3::from_array(light.direction).normalize();
        let tangent = direction.cross(Vec3::Y).normalize();
        let direction_at_cutoff = (direction + tangent).normalize();
        let direction_inside_cone = direction * (std::f32::consts::FRAC_PI_8).cos()
            + tangent * (std::f32::consts::FRAC_PI_8).sin();

        assert_eq!(
            light.radiance_from(direction),
            Vec3::from_array(light.radiance)
        );
        assert!(light.radiance_from(direction_inside_cone).max_element() > 0.0);
        assert!(light.radiance_from(direction_at_cutoff).max_element() < 1e-6);
        assert_eq!(light.radiance_from(-direction), Vec3::ZERO);
    }
}
