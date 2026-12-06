struct Camera {
    view_projection: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> camera: Camera;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) normal: vec3<f32>,
};

@vertex
fn vs_main(input: VertexInput) -> VertexOutput {
    var output: VertexOutput;
    output.clip_position = camera.view_projection * vec4<f32>(input.position, 1.0);
    output.normal = input.normal;
    return output;
}

const LIGHT_DIRECTION = vec3<f32>(0.6, 1.0, 0.4);
const ALBEDO = vec3<f32>(0.85, 0.55, 0.35);
const AMBIENT = 0.2;

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    let lambert = max(dot(normalize(input.normal), normalize(LIGHT_DIRECTION)), 0.0);
    return vec4<f32>(ALBEDO * (AMBIENT + (1.0 - AMBIENT) * lambert), 1.0);
}
