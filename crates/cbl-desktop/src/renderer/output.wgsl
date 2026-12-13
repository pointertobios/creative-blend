//! 把线性 HDR 场景缓冲编码成表面色彩空间要求的信号。
//!
//! 场景缓冲保存线性、预乘 alpha 的光照值，`1.0` 是 SDR 参考白。`fs_pq` 用于 HDR10：按
//! BT.2408 把参考白定在 203 nits，转换到 BT.2020 基色后做 PQ 编码，超过 10000 nits 的部分
//! 截断。`fs_linear` 原样输出，供 scRGB 的线性扩展范围与 sRGB 格式的表面使用。

@group(0) @binding(0) var scene: texture_2d<f32>;

/// BT.2408 的图形参考白亮度，nits；呈现层用同一常量覆盖。
override SDR_WHITE_NITS: f32 = 203.0;

/// SMPTE ST 2084（PQ）编码常数。
const PQ_M1: f32 = 0.1593017578125;
const PQ_M2: f32 = 78.84375;
const PQ_C1: f32 = 0.8359375;
const PQ_C2: f32 = 18.8515625;
const PQ_C3: f32 = 18.6875;

/// 线性 BT.709 → 线性 BT.2020（D65）。
const BT709_TO_BT2020: mat3x3<f32> = mat3x3<f32>(
    vec3<f32>(0.6274, 0.0691, 0.0164),
    vec3<f32>(0.3293, 0.9195, 0.0880),
    vec3<f32>(0.0433, 0.0114, 0.8956),
);

/// 线性辐射值 → PQ 编码值；负数与超过 10000 nits 的部分按 0 与 1 截断。
fn pq_encode(linear: vec3<f32>) -> vec3<f32> {
    let luminance = clamp(
        linear * SDR_WHITE_NITS / 10000.0,
        vec3<f32>(0.0),
        vec3<f32>(1.0),
    );
    let power = pow(luminance, vec3<f32>(PQ_M1));
    return pow(
        (vec3<f32>(PQ_C1) + PQ_C2 * power) / (vec3<f32>(1.0) + PQ_C3 * power),
        vec3<f32>(PQ_M2),
    );
}

@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> @builtin(position) vec4<f32> {
    let positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    return vec4<f32>(positions[vertex_index], 0.0, 1.0);
}

@fragment
fn fs_linear(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    return textureLoad(scene, vec2<i32>(position.xy), 0);
}

@fragment
fn fs_pq(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let linear = textureLoad(scene, vec2<i32>(position.xy), 0);
    // 色域映射可能把超出 BT.2020 的颜色推到负值，PQ 编码前先截断到 0。
    let wide = max(BT709_TO_BT2020 * linear.rgb, vec3<f32>(0.0));
    return vec4<f32>(pq_encode(wide), linear.a);
}
