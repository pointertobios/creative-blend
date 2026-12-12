// 外壳内容的不透明底色。窗口调整区由外壳绘制半透明阴影，其余像素保持透明以透出桌面。

const BACKDROP: vec4<f32> = vec4<f32>(0.02, 0.02, 0.025, 1.0);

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
fn fs_main() -> @location(0) vec4<f32> {
    return BACKDROP;
}
