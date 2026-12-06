struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) color: vec3<f32>,
    @location(2) edge_distance: f32,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) color: vec3<f32>,
    @location(1) edge_distance: f32,
};

@vertex
fn vs_main(input: VertexInput) -> VertexOutput {
    var output: VertexOutput;
    output.clip_position = vec4<f32>(input.position, 1.0);
    output.color = input.color;
    output.edge_distance = input.edge_distance;
    return output;
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    let edge_width = max(fwidth(input.edge_distance), 0.001);
    let coverage = 1.0 - smoothstep(
        0.5 - edge_width * 0.5,
        0.5 + edge_width * 0.5,
        abs(input.edge_distance),
    );
    return vec4<f32>(input.color, coverage);
}
