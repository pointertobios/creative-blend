struct Camera {
    inverse_view_projection: mat4x4<f32>,
    previous_view_projection: mat4x4<f32>,
    position: vec4<f32>,
    /// 摄像机朝向；`xyz` 有效，用于把主射线命中距离换算成视深度。
    forward: vec4<f32>,
    viewport_frame: vec4<u32>,
    /// `x` 反射次数、`y` 每像素采样数、`z` 相机是否移动、
    /// `w` 本帧是否运行了几何阶段（其中心命中可被 `trace` 复用）。
    path_settings: vec4<u32>,
    /// `x` 历史累积的样本上限、`y` 与 `z` 是交叉淡入的起点与跨度，`w` 是色调映射的峰值。
    path_parameters: vec4<f32>,
    /// `x` 本次分块的起始像素行，`y` 本次分块的行数；`z` 本设备负责的起始像素行，`w` 行数。
    /// 几何阶段与 `trace` 都按当前分块调度，`z`/`w` 只用于历史采样的设备边界校验。
    row_bounds: vec4<u32>,
};

struct Light {
    /// 太阳圆盘中心方向（单位向量）。
    direction: vec4<f32>,
    /// 太阳圆盘内的辐射亮度。
    radiance: vec4<f32>,
    /// `x` 为 `1 - cos(α)`，`y` 为圆盘边缘的弦长 `2 sin(α/2)`，
    /// `z` 为圆盘立体角 `2π(1 - cos α)`。
    sun: vec4<f32>,
    /// `x` 是 S-BVH 节点数量，`y` 是三角形数量。
    counts: vec4<u32>,
};

struct Triangle {
    /// `xyz` 是第一个顶点。
    a: vec4<f32>,
    /// `xyz` 是从 `a` 出发的第一条边。
    edge1: vec4<f32>,
    /// `xyz` 是从 `a` 出发的第二条边。
    edge2: vec4<f32>,
    normal_a: vec4<f32>,
    normal_b: vec4<f32>,
    normal_c: vec4<f32>,
    uv_a: vec4<f32>,
    uv_b: vec4<f32>,
    uv_c: vec4<f32>,
    /// `x` 是材质索引。
    material: vec4<u32>,
};

struct Material {
    /// `x` 法线来源，`y` 法线贴图索引。
    normals: vec4<u32>,
    /// `x` 反射类型，`y`/`z`/`w` 为 R/G/B 三个通道的参数贴图索引。
    reflection: vec4<u32>,
    /// 显式反射的 RGB 强度；参数图为三个通道各自的标量强度。
    reflectance: vec4<f32>,
    /// 高斯宽度 `x = σθ`、`y = σφ`（弧度，中心为镜面出射方向）。
    gaussian: vec4<f32>,
    /// `x` 是高斯采样的权重系数 `Nθ / Kθ`，`y` 是归一化常数 `Nθ · Nφ`。
    weight_scale: vec4<f32>,
};

struct TextureInfo {
    /// `x` 起始 texel 偏移，`y`、`z` 宽高。
    extent: vec4<u32>,
};

struct Node {
    minimum: vec4<f32>,
    maximum: vec4<f32>,
    indices: vec4<u32>,
};

struct Candidate {
    distance: f32,
    index: u32,
    /// 重心坐标中除 `a` 之外的两个权重 `(u, v)`。
    bary: vec2<f32>,
    found: bool,
};

struct SurfaceHit {
    normal: vec3<f32>,
    tangent: vec3<f32>,
    bitangent: vec3<f32>,
    reflection_mode: u32,
    /// 显式反射的 RGB 强度；参数图为三个通道各自的标量强度。
    reflectance: vec3<f32>,
    /// 显式高斯的宽度 σθ、σφ。
    gaussian: vec4<f32>,
    /// 显式高斯的采样权重系数 `Nθ / Kθ`。
    factor: f32,
    /// 显式高斯的归一化常数 `Nθ · Nφ`。
    norm: f32,
    /// 参数图各通道宽度：`(σθ0, σφ0, σθ1, σφ1)`。
    map_sigma_a: vec4<f32>,
    /// 参数图各通道宽度：`(σθ2, σφ2, 0, 0)`。
    map_sigma_b: vec4<f32>,
    /// 参数图各通道的归一化系数。
    map_factor: vec3<f32>,
    /// 参数图各通道的 `Nθ·Nφ`。
    map_norm: vec3<f32>,
};

struct ReflectionSample {
    direction: vec3<f32>,
    weight: vec3<f32>,
};

@group(0) @binding(0) var<uniform> camera: Camera;
@group(0) @binding(1) var<storage, read> previous_pixels: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> next_pixels: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> triangles: array<Triangle>;
@group(0) @binding(4) var<uniform> light: Light;
@group(0) @binding(5) var<storage, read> previous_positions: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> next_positions: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> nodes: array<Node>;
@group(0) @binding(8) var<storage, read> references: array<u32>;
@group(0) @binding(9) var<storage, read> materials: array<Material>;
@group(0) @binding(10) var<storage, read> texture_infos: array<TextureInfo>;
@group(0) @binding(11) var<storage, read> texture_pixels: array<u32>;
/// 逐 texel 的 `(factor, norm)` 对，按 texel 索引交错排列，因此直接按 `vec2` 读取。
@group(0) @binding(12) var<storage, read> texture_weights: array<vec2<f32>>;
/// 每像素上一帧锚点的几何法线 `xyz` 与材质索引 `w`，用于重投影历史校验；
/// 天空像素的 `xyz` 是主射线方向，`w` 是 [`SKY_MATERIAL`]。
@group(0) @binding(13) var<storage, read> previous_guides: array<vec4<f32>>;
/// 每像素历史锚点的几何法线 `xyz` 与材质索引 `w`，天空像素改存主射线方向：
/// 上一帧由 `trace` 写入，本帧先由 `geometry` 写入中心命中供 `trace` 复用，
/// 再被 `trace` 覆盖为最终锚点。
@group(0) @binding(14) var<storage, read_write> next_guides: array<vec4<f32>>;
/// 无条件等权累积的精确结果：`rgb` 为运行均值，`w` 为已累积样本数。仅相机静止时累积。
@group(0) @binding(15) var<storage, read_write> exact_accumulation: array<vec4<f32>>;
/// 呈现缓冲：`rgb` 为 EMA 与精确累积交叉淡入后的辐射，`a` 为中心主射线的视深度
/// （未命中为 -1），供覆盖层做隐藏线消除。`present` 只输出 `rgb`，alpha 固定为 1。
@group(0) @binding(16) var<storage, read_write> display_pixels: array<vec4<f32>>;

const PI = 3.141592653589793;
const TAU = 6.283185307179586;
const LEAF_MARKER = 4294967295u;
/// 二叉遍历栈容量。树深上限是该常量本身（`world/bvh.rs` 的 `MAX_DEPTH`，48），
/// 内节点最深在第 47 层；每条路径最多挂 47 个待访问兄弟，再计入当前访问的节点与刚压入的
/// 第二个孩子，峰值不超过 49 个元素。因此遍历里不再做容量检查，改动 `MAX_DEPTH` 必须同步这里。
const MAX_TRAVERSAL_STACK = 50u;
const FAR_DISTANCE = 1.0e30;
/// 重投影历史校验的法线点积阈值：低于它（夹角过大或背面）视为不同表面。
/// 取较小正值以容忍曲面相邻三角形的法线差，同时拒绝背面与背景锚点。
const HISTORY_NORMAL_THRESHOLD = 0.1;
/// 天空历史在材质槽里的标记：这类像素的 `next_guides.xyz` 改存主射线方向。
const SKY_MATERIAL: f32 = -1.0;
/// 天空历史的方向点积阈值：低于它说明重投影落到了不同的天空区域。
const SKY_HISTORY_THRESHOLD: f32 = 0.9999;

const NORMAL_VERTEX_SMOOTH = 1u;
const NORMAL_MAP = 3u;

const REFLECTION_DIFFUSE = 0u;
const REFLECTION_SPECULAR = 2u;
const REFLECTION_MAP = 3u;

/// 参数贴图的解码尺度：红通道 σθ 用 π/2，绿通道 σφ 用 π。
const TEXTURE_SIGMA_THETA_SCALE = 1.5707963267948966;
const TEXTURE_SIGMA_PHI_SCALE = 3.141592653589793;

/// 参数图 texel 解码为高斯宽度 `(σθ, σφ)`。
fn decode_sigma(params: vec4<f32>) -> vec2<f32> {
    return vec2<f32>(
        params.r * TEXTURE_SIGMA_THETA_SCALE,
        params.g * TEXTURE_SIGMA_PHI_SCALE,
    );
}

fn random(seed: u32) -> f32 {
    var value = seed;
    value = (value ^ (value >> 16u)) * 2146121005u;
    value = (value ^ (value >> 15u)) * 2221713035u;
    value = value ^ (value >> 16u);
    return f32(value & 16777215u) / 16777216.0;
}

/// 反转 32 位整数，用于构造 base-2 radical inverse。
fn reverse_bits(value: u32) -> u32 {
    var bits = value;
    bits = (bits << 16u) | (bits >> 16u);
    bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xAAAAAAAAu) >> 1u);
    bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xCCCCCCCCu) >> 2u);
    bits = ((bits & 0x0F0F0F0Fu) << 4u) | ((bits & 0xF0F0F0F0u) >> 4u);
    bits = ((bits & 0x00FF00FFu) << 8u) | ((bits & 0xFF00FF00u) >> 8u);
    return bits;
}

fn radical_inverse_base2(index: u32) -> f32 {
    return f32(reverse_bits(index)) * 2.3283064365386963e-10;
}

/// 一个像素在一帧内的采样序列位置。
///
/// `rotation_seed` 只由像素与帧决定、同一帧内所有样本共用：Cranley–Patterson 旋转
/// 必须让整族点一起平移，若随 `sample_index` 变化，Hammersley 的分层会退化成
/// 独立的均匀随机。1D 采样器的逐样本种子由 `sample_seed` 派生。
struct SampleSequence {
    rotation_seed: u32,
    sample_index: u32,
    sample_count: u32,
}

/// 从序列位置派生逐样本种子，供截断/环绕正态与通道选择使用。
fn sample_seed(sequence: SampleSequence) -> u32 {
    return sequence.rotation_seed + sequence.sample_index * 277803737u;
}

/// 对任意采样次数都均匀铺满 [0,1)² 的 2D Hammersley 点集，
/// 再按 (像素, 帧, 维度) 做 Cranley–Patterson 旋转以逐帧去相关。
fn low_discrepancy_sample2d(sequence: SampleSequence, dimension: u32) -> vec2<f32> {
    let base = vec2<f32>(
        (f32(sequence.sample_index) + 0.5) / f32(max(sequence.sample_count, 1u)),
        radical_inverse_base2(sequence.sample_index),
    );
    let offset = vec2<f32>(
        random(sequence.rotation_seed + dimension * 2u),
        random(sequence.rotation_seed + dimension * 2u + 1u),
    );
    return fract(base + offset);
}

fn safe_normalize(value: vec3<f32>) -> vec3<f32> {
    let length_squared = dot(value, value);
    if length_squared < 1.0e-12 {
        return vec3<f32>(0.0, 0.0, 1.0);
    }
    return value * inverseSqrt(length_squared);
}

fn unpack_pixel(packed: u32) -> vec4<f32> {
    return vec4<f32>(
        f32(packed & 255u),
        f32((packed >> 8u) & 255u),
        f32((packed >> 16u) & 255u),
        f32((packed >> 24u) & 255u),
    ) / 255.0;
}

/// 双线性采样所需的四邻 texel 线性索引 `(左上, 右上, 左下, 右下)` 与插值权重 `(fx, fy)`。
struct TexelSpan {
    indices: vec4<u32>,
    fractions: vec2<f32>,
};

fn texel_span(info_index: u32, uv: vec2<f32>) -> TexelSpan {
    let extent = texture_infos[info_index].extent;
    let width = i32(extent.y);
    let height = i32(extent.z);
    let x = uv.x * f32(width) - 0.5;
    let y = uv.y * f32(height) - 0.5;
    let x0 = floor(x);
    let y0 = floor(y);
    let ix0 = clamp(i32(x0), 0, width - 1);
    let iy0 = clamp(i32(y0), 0, height - 1);
    let ix1 = clamp(i32(x0) + 1, 0, width - 1);
    let iy1 = clamp(i32(y0) + 1, 0, height - 1);
    let row = u32(width);
    let offset = extent.x;
    return TexelSpan(
        vec4<u32>(
            offset + u32(iy0) * row + u32(ix0),
            offset + u32(iy0) * row + u32(ix1),
            offset + u32(iy1) * row + u32(ix0),
            offset + u32(iy1) * row + u32(ix1),
        ),
        vec2<f32>(fract(x), fract(y)),
    );
}

fn bilinear_color(span: TexelSpan) -> vec4<f32> {
    let top = mix(
        unpack_pixel(texture_pixels[span.indices.x]),
        unpack_pixel(texture_pixels[span.indices.y]),
        span.fractions.x,
    );
    let bottom = mix(
        unpack_pixel(texture_pixels[span.indices.z]),
        unpack_pixel(texture_pixels[span.indices.w]),
        span.fractions.x,
    );
    return mix(top, bottom, span.fractions.y);
}

fn bilinear_weight(span: TexelSpan) -> vec2<f32> {
    let top = mix(
        texture_weights[span.indices.x],
        texture_weights[span.indices.y],
        span.fractions.x,
    );
    let bottom = mix(
        texture_weights[span.indices.z],
        texture_weights[span.indices.w],
        span.fractions.x,
    );
    return mix(top, bottom, span.fractions.y);
}

fn sample_pixel(info_index: u32, uv: vec2<f32>) -> vec4<f32> {
    return bilinear_color(texel_span(info_index, uv));
}

/// 参数图同时需要 texel 颜色与逐 texel 权重，共用一次索引计算。
struct ChannelSample {
    color: vec4<f32>,
    weight: vec2<f32>,
};

fn sample_channel(info_index: u32, uv: vec2<f32>) -> ChannelSample {
    let span = texel_span(info_index, uv);
    return ChannelSample(bilinear_color(span), bilinear_weight(span));
}

/// 只加载求交需要的三个字段；`Triangle` 其余成员仅着色时使用。
fn intersect_triangle(
    origin: vec3<f32>,
    direction: vec3<f32>,
    triangle_index: u32,
) -> Candidate {
    let a = triangles[triangle_index].a.xyz;
    let edge1 = triangles[triangle_index].edge1.xyz;
    let edge2 = triangles[triangle_index].edge2.xyz;
    let p = cross(direction, edge2);
    let determinant = dot(edge1, p);
    if abs(determinant) < 0.000001 {
        return Candidate(0.0, 0u, vec2<f32>(0.0), false);
    }

    let inverse_determinant = 1.0 / determinant;
    let offset = origin - a;
    let u = dot(offset, p) * inverse_determinant;
    if u < 0.0 || u > 1.0 {
        return Candidate(0.0, 0u, vec2<f32>(0.0), false);
    }
    let q = cross(offset, edge1);
    let v = dot(direction, q) * inverse_determinant;
    if v < 0.0 || u + v > 1.0 {
        return Candidate(0.0, 0u, vec2<f32>(0.0), false);
    }
    let distance = dot(edge2, q) * inverse_determinant;
    if distance <= 0.0001 {
        return Candidate(0.0, 0u, vec2<f32>(0.0), false);
    }

    return Candidate(distance, triangle_index, vec2<f32>(u, v), true);
}

/// `inverse_direction` 是该条射线 `direction` 的逐分量倒数，已由调用方按射线算好，
/// 避免每个节点重复做三次除法。
///
/// 三个轴同时求交：方向分量为 0 的轴不参与限制——原点在 slab 内视为无限区间，
/// 在 slab 外则由 `near > far` 判为未命中。平行轴的区间用 `select` 直接覆盖，
/// 因此即使其倒数产生的 `NaN` 也只会落在被丢弃的分量上。
fn bounds_entry(
    origin: vec3<f32>,
    direction: vec3<f32>,
    inverse_direction: vec3<f32>,
    node: Node,
) -> f32 {
    let minimum = node.minimum.xyz;
    let maximum = node.maximum.xyz;
    let first = (minimum - origin) * inverse_direction;
    let second = (maximum - origin) * inverse_direction;
    let parallel = abs(direction) < vec3<f32>(1.0e-8);
    let inside = (origin >= minimum) & (origin <= maximum);
    let low = select(
        min(first, second),
        select(vec3<f32>(FAR_DISTANCE), vec3<f32>(-FAR_DISTANCE), inside),
        parallel,
    );
    let high = select(
        max(first, second),
        select(vec3<f32>(-FAR_DISTANCE), vec3<f32>(FAR_DISTANCE), inside),
        parallel,
    );
    let near = max(max(low.x, low.y), max(low.z, 0.0));
    let far = min(min(high.x, high.y), high.z);
    return select(-1.0, near, near <= far);
}

fn trace_primary_ray(origin: vec3<f32>, direction: vec3<f32>) -> Candidate {
    var closest = Candidate(0.0, 0u, vec2<f32>(0.0), false);
    if light.counts.x == 0u {
        return closest;
    }

    let inverse_direction = 1.0 / direction;
    var nearest = FAR_DISTANCE;
    var stack: array<u32, MAX_TRAVERSAL_STACK>;
    var stack_size = 1u;
    stack[0] = 0u;
    loop {
        if stack_size == 0u {
            break;
        }
        stack_size -= 1u;
        let node = nodes[stack[stack_size]];
        let entry = bounds_entry(origin, direction, inverse_direction, node);
        if entry < 0.0 || entry > nearest {
            continue;
        }
        if node.indices.x == LEAF_MARKER {
            let first = node.indices.z;
            let count = node.indices.w;
            for (var index = 0u; index < count; index += 1u) {
                let triangle_index = references[first + index];
                let hit = intersect_triangle(origin, direction, triangle_index);
                if hit.found && hit.distance < nearest {
                    nearest = hit.distance;
                    closest = hit;
                }
            }
        } else {
            let left_index = node.indices.x;
            let right_index = node.indices.y;
            let left_entry = bounds_entry(
                origin,
                direction,
                inverse_direction,
                nodes[left_index],
            );
            let right_entry = bounds_entry(
                origin,
                direction,
                inverse_direction,
                nodes[right_index],
            );
            let left_visible = left_entry >= 0.0 && left_entry <= nearest;
            let right_visible = right_entry >= 0.0 && right_entry <= nearest;
            // 先访问更近的一侧；两个都在视锥内时把较远的一侧压栈。
            if left_visible && right_visible {
                if left_entry <= right_entry {
                    stack[stack_size] = right_index;
                    stack_size += 1u;
                    stack[stack_size] = left_index;
                    stack_size += 1u;
                } else {
                    stack[stack_size] = left_index;
                    stack_size += 1u;
                    stack[stack_size] = right_index;
                    stack_size += 1u;
                }
            } else if left_visible {
                stack[stack_size] = left_index;
                stack_size += 1u;
            } else if right_visible {
                stack[stack_size] = right_index;
                stack_size += 1u;
            }
        }
    }
    return closest;
}

fn geometric_normal(triangle: Triangle) -> vec3<f32> {
    return safe_normalize(cross(triangle.edge1.xyz, triangle.edge2.xyz));
}

fn is_occluded(origin: vec3<f32>, direction: vec3<f32>) -> bool {
    if light.counts.x == 0u {
        return false;
    }

    let inverse_direction = 1.0 / direction;
    var stack: array<u32, MAX_TRAVERSAL_STACK>;
    var stack_size = 1u;
    stack[0] = 0u;
    loop {
        if stack_size == 0u {
            break;
        }
        stack_size -= 1u;
        let node = nodes[stack[stack_size]];
        if bounds_entry(origin, direction, inverse_direction, node) < 0.0 {
            continue;
        }

        if node.indices.x == LEAF_MARKER {
            let first = node.indices.z;
            let count = node.indices.w;
            for (var index = 0u; index < count; index += 1u) {
                let triangle_index = references[first + index];
                if intersect_triangle(origin, direction, triangle_index).found {
                    return true;
                }
            }
        } else {
            stack[stack_size] = node.indices.x;
            stack_size += 1u;
            stack[stack_size] = node.indices.y;
            stack_size += 1u;
        }
    }
    return false;
}

/// 给定法线构造一组正交基，`x` 为切线、`y` 为副切线、`z` 为法线。
fn arbitrary_basis(normal: vec3<f32>) -> mat3x3<f32> {
    let helper = select(
        vec3<f32>(1.0, 0.0, 0.0),
        vec3<f32>(0.0, 1.0, 0.0),
        abs(normal.y) < 0.999,
    );
    let tangent = normalize(cross(helper, normal));
    let bitangent = cross(normal, tangent);
    return mat3x3<f32>(tangent, bitangent, normal);
}

/// 把命中点解析成可着色的表面：法线来源、切线框架与反射参数。
fn resolve_surface(hit: Candidate, direction: vec3<f32>) -> SurfaceHit {
    let triangle = triangles[hit.index];
    let material = materials[triangle.material.x];
    let edge1 = triangle.edge1.xyz;
    let edge2 = triangle.edge2.xyz;
    let bary = vec3<f32>(1.0 - hit.bary.x - hit.bary.y, hit.bary.x, hit.bary.y);
    let uv = triangle.uv_a.xy * bary.x
        + triangle.uv_b.xy * bary.y
        + triangle.uv_c.xy * bary.z;
    let geometric = geometric_normal(triangle);

    let duv1 = triangle.uv_b.xy - triangle.uv_a.xy;
    let duv2 = triangle.uv_c.xy - triangle.uv_a.xy;
    let determinant = duv1.x * duv2.y - duv2.x * duv1.y;
    var tangent: vec3<f32>;
    var bitangent: vec3<f32>;
    if abs(determinant) > 1.0e-8 {
        let inverse = 1.0 / determinant;
        tangent = (edge1 * duv2.y - edge2 * duv1.y) * inverse;
        bitangent = (edge2 * duv1.x - edge1 * duv2.x) * inverse;
    } else {
        let basis = arbitrary_basis(geometric);
        tangent = basis[0];
        bitangent = basis[1];
    }

    var normal: vec3<f32>;
    if material.normals.x == NORMAL_VERTEX_SMOOTH {
        normal = safe_normalize(
            triangle.normal_a.xyz * bary.x
                + triangle.normal_b.xyz * bary.y
                + triangle.normal_c.xyz * bary.z,
        );
    } else if material.normals.x == NORMAL_MAP {
        let base = safe_normalize(
            triangle.normal_a.xyz * bary.x
                + triangle.normal_b.xyz * bary.y
                + triangle.normal_c.xyz * bary.z,
        );
        var tangent_base = tangent - base * dot(base, tangent);
        if dot(tangent_base, tangent_base) < 1.0e-12 {
            tangent_base = arbitrary_basis(base)[0];
        }
        tangent_base = normalize(tangent_base);
        var bitangent_base = cross(base, tangent_base);
        if dot(bitangent_base, bitangent) < 0.0 {
            bitangent_base = -bitangent_base;
        }
        let sampled = sample_pixel(material.normals.y, uv).rgb * 2.0 - vec3<f32>(1.0);
        normal = safe_normalize(
            tangent_base * sampled.x + bitangent_base * sampled.y + base * sampled.z,
        );
    } else {
        normal = geometric;
    }
    if dot(normal, direction) > 0.0 {
        normal = -normal;
    }

    var frame_tangent = tangent - normal * dot(normal, tangent);
    if dot(frame_tangent, frame_tangent) < 1.0e-12 {
        frame_tangent = arbitrary_basis(normal)[0];
    }
    frame_tangent = normalize(frame_tangent);
    let frame_bitangent = cross(normal, frame_tangent);

    let reflection_mode = material.reflection.x;
    let reflectance = material.reflectance.rgb;
    var gaussian = material.gaussian;
    var factor = material.weight_scale.x;
    var map_sigma_a = vec4<f32>(0.0);
    var map_sigma_b = vec4<f32>(0.0);
    var map_factor = vec3<f32>(0.0);
    var map_norm = vec3<f32>(0.0);
    if reflection_mode == REFLECTION_MAP {
        let channel_0 = sample_channel(material.reflection.y, uv);
        let channel_1 = sample_channel(material.reflection.z, uv);
        let channel_2 = sample_channel(material.reflection.w, uv);
        let sigma_0 = decode_sigma(channel_0.color);
        let sigma_1 = decode_sigma(channel_1.color);
        let sigma_2 = decode_sigma(channel_2.color);
        map_sigma_a = vec4<f32>(sigma_0, sigma_1);
        map_sigma_b = vec4<f32>(sigma_2, 0.0, 0.0);
        map_factor = vec3<f32>(channel_0.weight.x, channel_1.weight.x, channel_2.weight.x);
        map_norm = vec3<f32>(channel_0.weight.y, channel_1.weight.y, channel_2.weight.y);
        gaussian = vec4<f32>(0.0);
        factor = 0.0;
    }

    return SurfaceHit(
        normal,
        frame_tangent,
        frame_bitangent,
        reflection_mode,
        reflectance,
        gaussian,
        factor,
        material.weight_scale.y,
        map_sigma_a,
        map_sigma_b,
        map_factor,
        map_norm,
    );
}

fn cosine_hemisphere_in_frame(
    u: f32,
    v: f32,
    normal: vec3<f32>,
    tangent: vec3<f32>,
    bitangent: vec3<f32>,
) -> vec3<f32> {
    let radius = sqrt(u);
    let angle = 2.0 * PI * v;
    let local = vec3<f32>(radius * cos(angle), radius * sin(angle), sqrt(1.0 - u));
    return normalize(tangent * local.x + bitangent * local.y + normal * local.z);
}

/// 在以 0 为中心、`sigma` 为标准差的正态分布上采样，并用拒绝采样截断到 `[0, π/2]`。
fn sample_truncated_normal(sigma: f32, seed: u32) -> f32 {
    for (var attempt = 0u; attempt < 64u; attempt += 1u) {
        let index = seed + attempt * 3u;
        let u1 = max(random(index), 1.0e-6);
        let u2 = random(index + 1u);
        let value = sigma * sqrt(-2.0 * log(u1)) * cos(2.0 * PI * u2);
        if value >= 0.0 && value <= PI * 0.5 {
            return value;
        }
    }
    return 0.0;
}

/// 从以 0 为中心、`sigma` 为标准差的正态分布采样并折叠到 `[0, 2π)`。
fn sample_wrapped_normal(sigma: f32, seed: u32) -> f32 {
    let u1 = max(random(seed + 500u), 1.0e-6);
    let u2 = random(seed + 501u);
    let phi = sigma * sqrt(-2.0 * log(u1)) * cos(2.0 * PI * u2);
    return phi - 2.0 * PI * floor(phi / (2.0 * PI));
}

/// 按反射函数采样一个出射方向，并返回 `f · cosθ / pdf` 的权重。
fn sample_reflection(
    surface: SurfaceHit,
    incoming: vec3<f32>,
    sequence: SampleSequence,
    dimension: u32,
) -> ReflectionSample {
    if surface.reflection_mode == REFLECTION_SPECULAR {
        let reflected = normalize(
            incoming - 2.0 * dot(incoming, surface.normal) * surface.normal,
        );
        return ReflectionSample(reflected, surface.reflectance);
    }
    if surface.reflection_mode == REFLECTION_DIFFUSE {
        let uv = low_discrepancy_sample2d(sequence, dimension);
        let direction = cosine_hemisphere_in_frame(
            uv.x,
            uv.y,
            surface.normal,
            surface.tangent,
            surface.bitangent,
        );
        return ReflectionSample(direction, surface.reflectance);
    }

    let seed = sample_seed(sequence) + dimension * 2u;
    if surface.reflection_mode == REFLECTION_MAP {
        return sample_mapped_reflection(surface, incoming, seed);
    }

    let mirror = normalize(
        incoming - 2.0 * dot(incoming, surface.normal) * surface.normal,
    );
    let frame = mirror_frame(surface, mirror);
    let sigma_theta = max(surface.gaussian.x, 0.0001);
    let sigma_phi = max(surface.gaussian.y, 0.0001);
    let theta = sample_truncated_normal(sigma_theta, seed);
    let phi = sample_wrapped_normal(sigma_phi, seed + 17u);
    let sin_theta = sin(theta);
    let local = vec3<f32>(sin_theta * cos(phi), sin_theta * sin(phi), cos(theta));
    let direction = normalize(frame * local);
    let weight = surface.reflectance * surface.factor * (cos(theta) * sin_theta);
    let visible = dot(direction, surface.normal) > 0.0;
    return ReflectionSample(direction, select(vec3<f32>(0.0), max(weight, vec3<f32>(0.0)), visible));
}

/// 以镜面出射方向为 z 轴、并让 x 轴尽量对齐 uv 切线的正交基。
fn mirror_frame(surface: SurfaceHit, mirror: vec3<f32>) -> mat3x3<f32> {
    var tangent = surface.tangent - mirror * dot(mirror, surface.tangent);
    if dot(tangent, tangent) < 1.0e-12 {
        tangent = arbitrary_basis(mirror)[0];
    }
    tangent = normalize(tangent);
    let bitangent = cross(mirror, tangent);
    return mat3x3<f32>(tangent, bitangent, mirror);
}

/// 未归一化的可分离高斯核 `gθ(θ) · gφ(φ)`；`*_squared` 是已平方的角距离（φ 取环绕距离），
/// 三个通道共用同一次平方运算。
fn gaussian_density(theta_squared: f32, phi_squared: f32, sigma: vec2<f32>) -> f32 {
    let sigma_theta = max(sigma.x, 0.0001);
    let sigma_phi = max(sigma.y, 0.0001);
    return exp(-theta_squared / (2.0 * sigma_theta * sigma_theta))
        * exp(-phi_squared / (2.0 * sigma_phi * sigma_phi));
}

/// 参数图反射：三个通道各有独立的高斯形状，都以镜面出射方向为中心；
/// 按三者的混合密度做重要性采样，每个通道仍用 `f·cosθ/pdf` 的权重。
fn sample_mapped_reflection(
    surface: SurfaceHit,
    incoming: vec3<f32>,
    seed: u32,
) -> ReflectionSample {
    let sigma_theta = vec3<f32>(
        surface.map_sigma_a.x,
        surface.map_sigma_a.z,
        surface.map_sigma_b.x,
    );
    let sigma_phi = vec3<f32>(
        surface.map_sigma_a.y,
        surface.map_sigma_a.w,
        surface.map_sigma_b.y,
    );

    let channel = min(u32(random(seed + 700u) * 3.0), 2u);
    let channel_sigma = select(
        select(
            vec2<f32>(sigma_theta.x, sigma_phi.x),
            vec2<f32>(sigma_theta.y, sigma_phi.y),
            channel == 1u,
        ),
        vec2<f32>(sigma_theta.z, sigma_phi.z),
        channel == 2u,
    );
    let theta = sample_truncated_normal(max(channel_sigma.x, 0.0001), seed);
    let phi = sample_wrapped_normal(max(channel_sigma.y, 0.0001), seed + 17u);

    let theta_squared = theta * theta;
    let wrapped = min(phi, 2.0 * PI - phi);
    let phi_squared = wrapped * wrapped;
    var densities = vec3<f32>(0.0);
    for (var index = 0u; index < 3u; index += 1u) {
        densities[index] =
            gaussian_density(
                theta_squared,
                phi_squared,
                vec2<f32>(sigma_theta[index], sigma_phi[index]),
            )
            / max(surface.map_norm[index], 1.0e-12);
    }
    let total = densities.x + densities.y + densities.z;
    let lobe_factor = cos(theta) * sin(theta) / max(total, 1.0e-12);
    let weight = 3.0 * surface.reflectance * surface.map_factor * densities * lobe_factor;

    let sin_theta = sin(theta);
    let local = vec3<f32>(sin_theta * cos(phi), sin_theta * sin(phi), cos(theta));
    let mirror = normalize(
        incoming - 2.0 * dot(incoming, surface.normal) * surface.normal,
    );
    let direction = normalize(mirror_frame(surface, mirror) * local);
    let visible = dot(direction, surface.normal) > 0.0;
    return ReflectionSample(direction, select(vec3<f32>(0.0), max(weight, vec3<f32>(0.0)), visible));
}

/// 太阳圆盘是一个以 `light.direction` 为中心、角半径 α 的均匀白色圆盘，圆盘之外是黑天空。
/// `light.direction` 与 `light.sun` 已在 CPU 端算好，这里不再做三角运算。
fn is_inside_sun(direction: vec3<f32>) -> bool {
    // 比较弦长而非点积：角半径很小时 `dot` 在 1 附近的分辨率不足，弦长的相对精度高得多。
    return length(direction - light.direction.xyz) <= light.sun.y;
}

/// 无穷远的太阳：方向落在圆盘内就是圆盘的辐射亮度，其余方向是黑天空。
fn sun_radiance(direction: vec3<f32>) -> vec3<f32> {
    return select(vec3<f32>(0.0), light.radiance.rgb, is_inside_sun(direction));
}

/// 在圆盘内按立体角均匀取一个方向：`sample.x` 线性缩放余弦，`sample.y` 是方位角。
fn sun_direction(sample: vec2<f32>) -> vec3<f32> {
    let center = light.direction.xyz;
    // 均匀采样的是 `1 - cosθ`；正弦用 `(1-cosθ)(1+cosθ)` 求，避免 `1 - cos²θ` 在极点附近
    // 相消到 0，那会把整个样本压到极点、丢掉方位。
    let offset = sample.x * light.sun.x;
    let cosine = 1.0 - offset;
    let sine = sqrt(offset * (2.0 - offset));
    let angle = TAU * sample.y;
    let basis = arbitrary_basis(center);
    return normalize(
        basis[0] * (sine * cos(angle)) + basis[1] * (sine * sin(angle)) + center * cosine,
    );
}

/// 材质在给定入射方向上的反射分布值 `f`（逐通道，单位 1/sr）。
///
/// 镜面反射是狄拉克分布，没有有限的分布值，由 `sun_contribution` 直接判定镜像方向。
fn reflection_density(surface: SurfaceHit, incoming: vec3<f32>, incident: vec3<f32>) -> vec3<f32> {
    if surface.reflection_mode == REFLECTION_DIFFUSE {
        return surface.reflectance * (1.0 / PI);
    }

    let mirror = normalize(incoming - 2.0 * dot(incoming, surface.normal) * surface.normal);
    let frame = mirror_frame(surface, mirror);
    let local = vec3<f32>(
        dot(frame[0], incident),
        dot(frame[1], incident),
        dot(frame[2], incident),
    );
    let theta = acos(clamp(local.z, -1.0, 1.0));
    let theta_squared = theta * theta;
    let phi = atan2(local.y, local.x);
    let wrapped = min(abs(phi), TAU - abs(phi));
    let phi_squared = wrapped * wrapped;

    if surface.reflection_mode == REFLECTION_MAP {
        let sigma_theta = vec3<f32>(
            surface.map_sigma_a.x,
            surface.map_sigma_a.z,
            surface.map_sigma_b.x,
        );
        let sigma_phi = vec3<f32>(
            surface.map_sigma_a.y,
            surface.map_sigma_a.w,
            surface.map_sigma_b.y,
        );
        var density = vec3<f32>(0.0);
        for (var channel = 0u; channel < 3u; channel += 1u) {
            density[channel] = surface.map_factor[channel]
                * gaussian_density(
                    theta_squared,
                    phi_squared,
                    vec2<f32>(sigma_theta[channel], sigma_phi[channel]),
                )
                / max(surface.map_norm[channel], 1.0e-12);
        }
        return surface.reflectance * density;
    }

    return surface.reflectance * surface.factor
        * gaussian_density(
            theta_squared,
            phi_squared,
            vec2<f32>(surface.gaussian.x, surface.gaussian.y),
        )
        / max(surface.norm, 1.0e-12);
}

/// 每个表面收到的太阳辐射：在圆盘内按立体角取一个方向，用材质的反射分布加权，
/// 即 `∫ f · L · cosθ dω` 的单样本估计。被实体遮挡时该样本不贡献，多次主射线采样会把它
/// 摊平成阴影边缘。镜面反射只能整体判定：镜像方向落在盘内就收到整块圆盘的光。
fn sun_contribution(
    surface: SurfaceHit,
    position: vec3<f32>,
    incoming: vec3<f32>,
    sequence: SampleSequence,
    dimension: u32,
) -> vec3<f32> {
    let origin = position + surface.normal * 0.0001;
    if surface.reflection_mode == REFLECTION_SPECULAR {
        let mirror = normalize(incoming - 2.0 * dot(incoming, surface.normal) * surface.normal);
        if !is_inside_sun(mirror) || is_occluded(origin, mirror) {
            return vec3<f32>(0.0);
        }
        return light.radiance.rgb * surface.reflectance;
    }

    let incident = sun_direction(low_discrepancy_sample2d(sequence, dimension));
    let cosine = dot(surface.normal, incident);
    if cosine <= 0.0 || is_occluded(origin, incident) {
        return vec3<f32>(0.0);
    }
    return light.radiance.rgb * light.sun.z * cosine
        * reflection_density(surface, incoming, incident);
}

/// 从首个可见表面出发计算一条路径：每个表面都按反射分布对太阳圆盘积分一次（下一个事件
/// 估计），再按反射分布采样一个方向继续路径。反射后没有命中实体就结束路径：天空只有太阳，
/// 而该表面的太阳已经在它自己的积分里计过，不再额外累加。
fn trace_reflections(
    hit: Candidate,
    position: vec3<f32>,
    incoming: vec3<f32>,
    sequence: SampleSequence,
    reflections: u32,
) -> vec3<f32> {
    var current_hit = hit;
    var current_position = position;
    var current_incoming = incoming;
    var sample_dimension = 1u;
    var remaining = max(reflections, 1u);
    var throughput = vec3<f32>(1.0);
    var radiance = vec3<f32>(0.0);
    loop {
        let surface = resolve_surface(current_hit, current_incoming);
        // 每个表面占两个维度：太阳方向与反射方向不能共用同一组随机数。
        let dimension = sample_dimension * 2u;
        radiance += throughput
            * sun_contribution(
                surface,
                current_position,
                current_incoming,
                sequence,
                dimension,
            );
        if remaining <= 1u {
            return radiance;
        }
        let sample = sample_reflection(surface, current_incoming, sequence, dimension + 1u);
        let ray_origin = current_position + surface.normal * 0.0001;
        let next_hit = trace_primary_ray(ray_origin, sample.direction);
        if !next_hit.found {
            return radiance;
        }
        throughput *= sample.weight;
        current_position = ray_origin + sample.direction * next_hit.distance;
        current_incoming = sample.direction;
        current_hit = next_hit;
        sample_dimension += 1u;
        remaining -= 1u;
    }
    return radiance;
}

/// AgX 的基色压缩与还原矩阵（sRGB/Rec.709 基色）。
///
/// 压缩后的色域让高光在压暗时按人眼的方式去饱和，而不是变成同样的白。
const AGX_INSET: mat3x3<f32> = mat3x3<f32>(
    vec3<f32>(0.856627153315983, 0.137318972929847, 0.11189821299995),
    vec3<f32>(0.0951212405381588, 0.761241990602591, 0.0767994186031903),
    vec3<f32>(0.0482516061458583, 0.101439036467562, 0.811302368396859),
);
const AGX_OUTSET: mat3x3<f32> = mat3x3<f32>(
    vec3<f32>(1.1271005818144368, -0.1413297634984383, -0.14132976349843826),
    vec3<f32>(-0.11060664309660323, 1.157823702216272, -0.11060664309660294),
    vec3<f32>(-0.016493938717834573, -0.016493938717834257, 1.2519364065950405),
);
/// AgX 曲线覆盖的曝光范围（log2）：约 1.8e-4 到 16.3。
const AGX_MIN_EV: f32 = -12.47393;
const AGX_MAX_EV: f32 = 4.026069;

/// Blender AgX 基色对比曲线的多项式拟合。
fn agx_contrast(x: vec3<f32>) -> vec3<f32> {
    let x2 = x * x;
    let x4 = x2 * x2;
    return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x
        + 0.4298 * x2
        + 0.1191 * x
        - 0.00232;
}

/// AgX 色调映射：把 `[0, ∞)` 的线性辐射压进 `[0, peak]`。
///
/// 逐样本应用后再累加，部分覆盖的边缘因此按覆盖率线性过渡：每个命中太阳的样本先压成
/// 显示值，边缘像素再对这些显示值求平均。若先平均辐射再压缩，超出曲线饱和点的光源会让
/// 很小的覆盖率就接近纯白，边缘退化成「有没有样本命中」的硬边。
fn tonemap(linear: vec3<f32>, peak: f32) -> vec3<f32> {
    var value = AGX_INSET * max(linear / peak, vec3<f32>(0.0));
    value = max(value, vec3<f32>(1.0e-10));
    value = clamp(
        (log2(value) - AGX_MIN_EV) / (AGX_MAX_EV - AGX_MIN_EV),
        vec3<f32>(0.0),
        vec3<f32>(1.0),
    );
    value = agx_contrast(value);
    value = AGX_OUTSET * value;
    // 还原矩阵的输出是 sRGB 编码的显示值，转会线性显示空间后再缩放回目标峰值。
    value = pow(max(value, vec3<f32>(0.0)), vec3<f32>(2.2));
    return min(value, vec3<f32>(1.0)) * peak;
}

/// 追踪每个像素的中心主射线，把命中距离写入 `next_positions.x`（未命中为 -1），
/// 并把未翻转的几何法线与材质写入 `next_guides`，供 `trace` 直接复用为历史锚点。
/// 仅在场景重建或相机移动时调度。
@compute @workgroup_size(64, 1)
fn geometry(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let width = camera.viewport_frame.x;
    let height = camera.viewport_frame.y;
    if invocation.x >= width || invocation.y >= camera.row_bounds.y {
        return;
    }
    let y = camera.row_bounds.x + invocation.y;
    let pixel_index = y * width + invocation.x;
    let pixel_center = vec2<f32>(f32(invocation.x), f32(y)) + vec2<f32>(0.5);
    let ndc = vec2<f32>(
        2.0 * pixel_center.x / f32(width) - 1.0,
        1.0 - 2.0 * pixel_center.y / f32(height),
    );
    let far_point = camera.inverse_view_projection * vec4<f32>(ndc, 1.0, 1.0);
    let direction = normalize(far_point.xyz / far_point.w - camera.position.xyz);
    let hit = trace_primary_ray(camera.position.xyz, direction);
    var guide = vec4<f32>(0.0);
    if hit.found {
        let geometric = geometric_normal(triangles[hit.index]);
        guide = vec4<f32>(geometric, f32(triangles[hit.index].material.x));
    }
    // `trace` 只需要这里算出的中心命中距离；法线与材质走 `next_guides`。
    next_positions[pixel_index] = vec4<f32>(
        select(-1.0, hit.distance, hit.found),
        0.0,
        0.0,
        0.0,
    );
    next_guides[pixel_index] = guide;
}

@compute @workgroup_size(64, 1)
fn trace(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let width = camera.viewport_frame.x;
    let height = camera.viewport_frame.y;
    if invocation.x >= width || invocation.y >= camera.row_bounds.y {
        return;
    }

    let y = camera.row_bounds.x + invocation.y;
    let pixel_index = y * width + invocation.x;
    let frame = camera.viewport_frame.z;
    let frame_seed = camera.viewport_frame.w;

    let center_ndc = vec2<f32>(
        2.0 * (f32(invocation.x) + 0.5) / f32(width) - 1.0,
        1.0 - 2.0 * (f32(y) + 0.5) / f32(height),
    );
    let center_far = camera.inverse_view_projection * vec4<f32>(center_ndc, 1.0, 1.0);
    let center_direction = normalize(center_far.xyz / center_far.w - camera.position.xyz);
    // 几何阶段已用完全相同的中心射线算过命中，这里直接换算锚点；
    // 只有几何阶段未运行的静止帧才需要重新追踪。
    let geometry_ran = camera.path_settings.w != 0u;
    var center_hit = Candidate(0.0, 0u, vec2<f32>(0.0), false);
    if !geometry_ran {
        center_hit = trace_primary_ray(camera.position.xyz, center_direction);
    }
    // 遮挡深度写进 display 的 alpha：几何阶段把中心命中距离留在 `next_positions.x`，
    // 几何阶段未运行时用刚追踪的命中。视深度与投影的 `clip.w` 同量纲，未命中写 -1。
    let stored_distance = select(-1.0, next_positions[pixel_index].x, geometry_ran);
    let center_distance = select(stored_distance, center_hit.distance, center_hit.found);
    let occlusion_depth = select(
        -1.0,
        center_distance * dot(center_direction, camera.forward.xyz),
        center_distance >= 0.0,
    );

    let sample_count = max(camera.path_settings.y, 1u);
    let rotation_seed = pixel_index * 747796405u + frame_seed * 2891336453u;
    var sample_radiance = vec3<f32>(0.0);
    var sample_hit_count = 0u;
    var first_hit_position = vec3<f32>(0.0);
    var first_hit_normal = vec3<f32>(0.0);
    var first_hit_material = 0.0;
    for (var sample_index = 0u; sample_index < sample_count; sample_index += 1u) {
        let sequence = SampleSequence(rotation_seed, sample_index, sample_count);
        let jitter = low_discrepancy_sample2d(sequence, 0u);
        let pixel = vec2<f32>(f32(invocation.x), f32(y)) + jitter;
        let ndc = vec2<f32>(
            2.0 * pixel.x / f32(width) - 1.0,
            1.0 - 2.0 * pixel.y / f32(height),
        );
        let far_point = camera.inverse_view_projection * vec4<f32>(ndc, 1.0, 1.0);
        let ray_direction = normalize(far_point.xyz / far_point.w - camera.position.xyz);
        let hit = trace_primary_ray(camera.position.xyz, ray_direction);
        // 主射线没有命中实体时看到的是天空：方向落在圆盘内就是太阳本身，其余为黑。
        // 被实体挡住的样本在此之前已经命中几何，因此阴影自然成立。
        var radiance = sun_radiance(ray_direction);
        if hit.found {
            let hit_position = camera.position.xyz + ray_direction * hit.distance;
            if sample_hit_count == 0u {
                first_hit_position = hit_position;
                first_hit_normal = geometric_normal(triangles[hit.index]);
                first_hit_material = f32(triangles[hit.index].material.x);
            }
            sample_hit_count += 1u;
            radiance = trace_reflections(
                hit,
                hit_position,
                ray_direction,
                sequence,
                camera.path_settings.x,
            );
        }
        // 逐样本色调映射后再累加：太阳这类远超曲线饱和点的光源不会因为 1% 覆盖率就接近
        // 纯白，边缘保持按覆盖率的线性过渡。代价是累加值已经是显示域，曝光/曲线改动需要重来。
        sample_radiance += tonemap(radiance, camera.path_parameters.w);
    }

    // 中心主射线的命中作为历史锚点：几何阶段跑过时直接复用它的结果（同一射线、同一场景），
    // 否则用上面刚追踪出的命中。轮廓像素的中心射线可能落在背景上，此时改用首个命中样本的
    // 位置/法线/材质，让边缘像素也参与历史复用，而不是被中心命中判定排除在外。
    var anchor_valid = center_hit.found;
    var anchor_position = select(
        vec3<f32>(0.0),
        camera.position.xyz + center_direction * center_hit.distance,
        center_hit.found,
    );
    var anchor_normal = vec3<f32>(0.0);
    var anchor_material = 0.0;
    if center_hit.found {
        anchor_normal = geometric_normal(triangles[center_hit.index]);
        anchor_material = f32(triangles[center_hit.index].material.x);
    } else if geometry_ran {
        let stored = next_positions[pixel_index];
        if stored.x >= 0.0 {
            anchor_valid = true;
            anchor_position = camera.position.xyz + center_direction * stored.x;
            let guide = next_guides[pixel_index];
            anchor_normal = guide.xyz;
            anchor_material = guide.w;
        }
    }
    if !anchor_valid && sample_hit_count > 0u {
        anchor_position = first_hit_position;
        anchor_normal = first_hit_normal;
        anchor_material = first_hit_material;
        anchor_valid = true;
    }

    // 统一为“带长度上限的样本计数累积”：无论相机是否移动，历史计数都由 history cap 封顶，
    // 旧样本按几何级数衰减。静止时取同像素历史，移动时取重投影且校验通过的历史；
    // 天空按方向重投影，没有几何锚点也能累积。
    var history_color = vec3<f32>(0.0);
    var history_count = 0.0;
    if frame > 0u {
        if camera.path_settings.z != 0u {
            if anchor_valid {
                let clip = camera.previous_view_projection * vec4<f32>(anchor_position, 1.0);
                if clip.w > 0.0 {
                    let uv =
                        vec2<f32>(clip.x / clip.w * 0.5 + 0.5, 0.5 - clip.y / clip.w * 0.5);
                    if all(uv >= vec2<f32>(0.0)) && all(uv < vec2<f32>(1.0)) {
                        let history_pixel = vec2<u32>(uv * vec2<f32>(f32(width), f32(height)));
                        let history_index = history_pixel.y * width + history_pixel.x;
                        let history_position = previous_positions[history_index];
                        let history_guide = previous_guides[history_index];
                        let tolerance =
                            0.01 * length(anchor_position - camera.position.xyz) + 0.001;
                        let same_surface = history_position.w > 0.0
                            && history_pixel.y >= camera.row_bounds.z
                            && history_pixel.y < camera.row_bounds.z + camera.row_bounds.w
                            && distance(history_position.xyz, anchor_position) <= tolerance
                            && dot(history_guide.xyz, anchor_normal) >= HISTORY_NORMAL_THRESHOLD
                            && history_guide.w == anchor_material;
                        if same_surface {
                            history_count = min(history_position.w, camera.path_parameters.x);
                            history_color = previous_pixels[history_index].rgb;
                        }
                    }
                }
            } else {
                // 天空没有几何锚点，按主射线方向重投影：平移不改变方向，旋转时方向跟着转，
                // 因此历史像素由上一帧的视投影决定，而不是当前位置。
                let clip = camera.previous_view_projection * vec4<f32>(center_direction, 0.0);
                if clip.w > 0.0 {
                    let uv =
                        vec2<f32>(clip.x / clip.w * 0.5 + 0.5, 0.5 - clip.y / clip.w * 0.5);
                    if all(uv >= vec2<f32>(0.0)) && all(uv < vec2<f32>(1.0)) {
                        let history_pixel = vec2<u32>(uv * vec2<f32>(f32(width), f32(height)));
                        let history_index = history_pixel.y * width + history_pixel.x;
                        let history_guide = previous_guides[history_index];
                        let same_sky = history_guide.w == SKY_MATERIAL
                            && history_pixel.y >= camera.row_bounds.z
                            && history_pixel.y < camera.row_bounds.z + camera.row_bounds.w
                            && dot(history_guide.xyz, center_direction) >= SKY_HISTORY_THRESHOLD;
                        if same_sky {
                            history_count =
                                min(previous_positions[history_index].w, camera.path_parameters.x);
                            history_color = previous_pixels[history_index].rgb;
                        }
                    }
                }
            }
        } else {
            // 相机静止：屏幕像素固定，直接复用同像素历史；同样受 cap 限制使旧样本衰减。
            history_count = min(previous_positions[pixel_index].w, camera.path_parameters.x);
            history_color = previous_pixels[pixel_index].rgb;
        }
    }
    let total_samples = history_count + f32(sample_count);
    let result = (history_color * history_count + sample_radiance) / total_samples;
    next_pixels[pixel_index] = vec4<f32>(result, 1.0);
    next_positions[pixel_index] = vec4<f32>(
        select(vec3<f32>(0.0), anchor_position, anchor_valid),
        total_samples,
    );
    // 天空像素没有几何锚点，改存主射线方向，下一帧按方向重投影。
    next_guides[pixel_index] = select(
        vec4<f32>(center_direction, SKY_MATERIAL),
        vec4<f32>(anchor_normal, anchor_material),
        anchor_valid,
    );

    // 无条件等权累积：相机静止时保留全部样本，方差随样本数降到 0 而真正收敛；
    // 相机移动或首帧重置，使停下后从新样本重新累积。
    var exact_color = sample_radiance * (1.0 / f32(sample_count));
    var exact_count = f32(sample_count);
    if frame > 0u && camera.path_settings.z == 0u {
        let exact_previous = exact_accumulation[pixel_index];
        exact_count = exact_previous.w + f32(sample_count);
        exact_color =
            (exact_previous.rgb * exact_previous.w + sample_radiance) / exact_count;
    }
    exact_accumulation[pixel_index] = vec4<f32>(exact_color, exact_count);

    // 在精确累积达到「Converge blend」起点之前用 EMA 呈现，避免前期帧间闪烁；
    // 之后在「Blend ramp」跨度内按样本数交叉淡入到精确结果，最终显示无噪的理想图。
    let fade_start = camera.path_parameters.y;
    let fade_span = max(camera.path_parameters.z, 1.0);
    let exact_blend = smoothstep(fade_start, fade_start + fade_span, exact_count);
    display_pixels[pixel_index] = vec4<f32>(mix(result, exact_color, exact_blend), occlusion_depth);
}
