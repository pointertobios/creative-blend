//! 把路径追踪画面复制到场景缓冲；色调映射已经在路径追踪的采样阶段完成。

struct Screen {
    /// `xy` 是路径追踪画面的像素尺寸，`zw` 是画面左上角在窗口中的像素偏移。
    size: vec4<u32>,
};

@group(0) @binding(0) var<storage, read> pixels: array<vec4<f32>>;
@group(0) @binding(1) var<uniform> screen: Screen;

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> VertexOutput {
    let positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    var output: VertexOutput;
    output.position = vec4<f32>(positions[vertex_index], 0.0, 1.0);
    return output;
}

@fragment
fn fs_main(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let coordinate = vec2<i32>(position.xy) - vec2<i32>(screen.size.zw);
    let pixel_index = u32(coordinate.y) * screen.size.x + u32(coordinate.x);
    return vec4<f32>(pixels[pixel_index].rgb, 1.0);
}
