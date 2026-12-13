struct Scene {
    view_projection: mat4x4<f32>,
    /// 摄像机旋转（世界法线到视空间法线）；平移部分不起作用。
    view_rotation: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> scene: Scene;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) model_0: vec4<f32>,
    @location(3) model_1: vec4<f32>,
    @location(4) model_2: vec4<f32>,
    @location(5) model_3: vec4<f32>,
    /// 法线矩阵的三行，抵消非均匀缩放。
    @location(6) normal_0: vec4<f32>,
    @location(7) normal_1: vec4<f32>,
    @location(8) normal_2: vec4<f32>,
    /// `rgb` 线性空间颜色，`a` 是悬停高亮强度。
    @location(9) color: vec4<f32>,
};

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) normal_view: vec3<f32>,
    @location(1) color: vec4<f32>,
};

@vertex
fn vs_main(input: VertexInput) -> VertexOutput {
    let model = mat4x4<f32>(input.model_0, input.model_1, input.model_2, input.model_3);
    let world = model * vec4<f32>(input.position, 1.0);
    let normal_world = vec3<f32>(
        dot(input.normal_0.xyz, input.normal),
        dot(input.normal_1.xyz, input.normal),
        dot(input.normal_2.xyz, input.normal),
    );
    var output: VertexOutput;
    output.position = scene.view_projection * world;
    output.normal_view = (scene.view_rotation * vec4<f32>(normalize(normal_world), 0.0)).xyz;
    output.color = input.color;
    return output;
}

const LIGHT: vec3<f32> = vec3<f32>(-0.35, 0.62, 0.70);
const HALF_VECTOR: vec3<f32> = vec3<f32>(-0.190, 0.337, 0.922);
/// 环境项压低、漫反射项抬高，让背光侧与受光侧的明暗差更明显。
const AMBIENT: f32 = 0.16;
const DIFFUSE: f32 = 0.84;
/// 与法线无关的自发光，给暗面留出可辨认的底色，避免细长轴管整根发黑。
const EMISSIVE: f32 = 0.10;

@fragment
fn fs_main(
    input: VertexOutput,
    @builtin(front_facing) front_facing: bool,
) -> @location(0) vec4<f32> {
    let normal = normalize(select(-input.normal_view, input.normal_view, front_facing));
    let diffuse = max(dot(normal, normalize(LIGHT)), 0.0);
    let specular = pow(max(dot(normal, HALF_VECTOR), 0.0), 48.0);
    let rim = pow(1.0 - clamp(abs(normal.z), 0.0, 1.0), 2.0);
    let base = input.color.rgb;
    // 高光乘在自身颜色上而不是叠加白色，避免高亮区域被冲淡成灰白。
    let lit = base
        * (EMISSIVE + AMBIENT + DIFFUSE * diffuse + rim * 0.16 + specular * 0.35);
    let glow = base * input.color.a * 0.45;
    return vec4<f32>(lit + glow, 1.0);
}
