struct Screen {
    /// `xy` 是路径追踪画面的像素尺寸，`zw` 是画面左上角在窗口中的像素偏移。
    size: vec4<u32>,
};

@group(0) @binding(0) var<storage, read> pixels: array<vec4<f32>>;
@group(0) @binding(1) var<uniform> screen: Screen;
@group(0) @binding(2) var<storage, read> spatial_frequency: array<f32>;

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
    let dimensions = vec2<i32>(screen.size.xy);
    let maximum_coordinate = dimensions - vec2<i32>(1);
    let pixel_index = u32(coordinate.y) * screen.size.x + u32(coordinate.x);
    let center = pixels[pixel_index];
    let center_frequency = spatial_frequency[pixel_index];
    var filtered_color = vec3<f32>(0.0);
    var total_weight = 0.0;

    // 5x5 边缘感知滤波：越靠近几何边缘（spatial_frequency 越大）越少平滑，
    // 平坦区域用更大的核换取更强的降噪。
    for (var y = -2; y <= 2; y += 1) {
        for (var x = -2; x <= 2; x += 1) {
            let neighbor_coordinate = clamp(
                coordinate + vec2<i32>(x, y),
                vec2<i32>(0),
                maximum_coordinate,
            );
            let neighbor_index = u32(neighbor_coordinate.y) * screen.size.x
                + u32(neighbor_coordinate.x);
            let neighbor_frequency = spatial_frequency[neighbor_index];
            let spatial_weight = 1.0 / (1.0 + f32(x * x + y * y));
            let frequency_weight = 1.0
                / (1.0 + 24.0 * abs(center_frequency - neighbor_frequency));
            let weight = spatial_weight * frequency_weight;
            filtered_color += pixels[neighbor_index].rgb * weight;
            total_weight += weight;
        }
    }

    let denoising_strength = 0.90 * (1.0 - center_frequency);
    let denoised_color = mix(center.rgb, filtered_color / total_weight, denoising_strength);
    return vec4<f32>(denoised_color, 1.0);
}
