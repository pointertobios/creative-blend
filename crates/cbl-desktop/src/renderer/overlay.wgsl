struct Parameters {
    view_projection: mat4x4<f32>,
    /// `xy` 是视口的物理像素尺寸，`zw` 是视口左上角在窗口中的像素偏移。
    viewport: vec4<f32>,
    /// `x` 是摄像机前方单位深度处每世界单位的物理像素数，`y` 是深度判定容差（像素）。
    depth: vec4<f32>,
};

struct Guide {
    /// `xyz` 是起点，`w` 是线宽（物理像素）。
    start: vec4<f32>,
    /// `xyz` 是终点，`w` 未使用。
    end: vec4<f32>,
    /// `rgb` 是线性空间颜色；`a` 大于 0.5 表示跳过隐藏线消除。
    color: vec4<f32>,
};

@group(0) @binding(0) var<uniform> parameters: Parameters;
@group(0) @binding(1) var<storage, read> guides: array<Guide>;
@group(0) @binding(2) var<storage, read> pixels: array<vec4<f32>>;

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    /// 线段中心线两端在像素坐标系中的位置（`x` 向右、`y` 向下）。
    @location(0) @interpolate(flat) start: vec2<f32>,
    @location(1) @interpolate(flat) end: vec2<f32>,
    @location(2) @interpolate(flat) color: vec3<f32>,
    @location(3) @interpolate(flat) half_width: f32,
    /// 中心线两端的视深度（`clip.w`）。
    @location(4) @interpolate(flat) start_depth: f32,
    @location(5) @interpolate(flat) end_depth: f32,
    /// 是否跳过隐藏线消除。
    @location(6) @interpolate(flat) always_on_top: f32,
};

fn to_pixels(clip: vec4<f32>) -> vec2<f32> {
    let ndc = clip.xy / clip.w;
    return (ndc * vec2<f32>(0.5, -0.5) + vec2<f32>(0.5)) * parameters.viewport.xy;
}

fn to_ndc(pixel: vec2<f32>) -> vec2<f32> {
    return (pixel / parameters.viewport.xy - vec2<f32>(0.5)) * vec2<f32>(2.0, -2.0);
}

@vertex
fn vs_main(
    @builtin(vertex_index) vertex_index: u32,
    @builtin(instance_index) instance_index: u32,
) -> VertexOutput {
    let guide = guides[instance_index];
    var near = parameters.view_projection * vec4<f32>(guide.start.xyz, 1.0);
    var far = parameters.view_projection * vec4<f32>(guide.end.xyz, 1.0);

    // DirectX 风格投影：近平面在 `z = 0`，视深度是 `w`。跨越近平面的线段按 `z = 0` 缩短。
    let near_inside = near.z >= 0.0 && near.w > 0.0;
    let far_inside = far.z >= 0.0 && far.w > 0.0;
    var visible = near_inside || far_inside;
    if near_inside != far_inside {
        if near_inside {
            let depth_span = near.z - far.z;
            visible = depth_span != 0.0;
            if visible {
                far = mix(near, far, clamp(near.z / depth_span, 0.0, 1.0));
            }
        } else {
            let depth_span = far.z - near.z;
            visible = depth_span != 0.0;
            if visible {
                near = mix(far, near, clamp(far.z / depth_span, 0.0, 1.0));
            }
        }
        visible = visible && near.w > 0.0 && far.w > 0.0;
    }

    var output: VertexOutput;
    if !visible {
        // 整段都在近平面背后：所有顶点落在裁剪体之外，不产生任何片元。
        output.position = vec4<f32>(0.0, 0.0, -1.0, 1.0);
        output.start = vec2<f32>(0.0);
        output.end = vec2<f32>(0.0);
        output.color = vec3<f32>(0.0);
        output.half_width = 0.0;
        output.start_depth = 1.0;
        output.end_depth = 1.0;
        output.always_on_top = 0.0;
        return output;
    }

    let start = to_pixels(near);
    let end = to_pixels(far);
    let span = end - start;
    let segment_length = length(span);
    var direction = vec2<f32>(1.0, 0.0);
    if segment_length > 0.0 {
        direction = span / segment_length;
    }
    let normal = vec2<f32>(-direction.y, direction.x);
    let half_width = max(guide.start.w, 0.0) * 0.5;
    // 端点沿方向多伸出半个线宽，给片元的圆头留出覆盖区域。
    let along = select(segment_length + half_width, -half_width, vertex_index < 2u);
    let side = select(half_width, -half_width, vertex_index % 2u == 0u);
    let corner = start + direction * along + normal * side;

    var endpoint = near;
    if vertex_index >= 2u {
        endpoint = far;
    }
    // 乘回端点自己的 `w`：透视除法后横向偏移恒为给定像素宽度，与深度无关。
    output.position = vec4<f32>(to_ndc(corner) * endpoint.w, endpoint.z, endpoint.w);
    output.start = start;
    output.end = end;
    output.color = guide.color.rgb;
    output.half_width = half_width;
    output.start_depth = near.w;
    output.end_depth = far.w;
    output.always_on_top = guide.color.a;
    return output;
}

/// 片元在中心线上的参数：起点为 0、终点为 1，两端之外夹到端点上。
fn segment_parameter(point: vec2<f32>, start: vec2<f32>, end: vec2<f32>) -> f32 {
    let span = end - start;
    let length_squared = dot(span, span);
    if length_squared <= 0.0 {
        return 0.0;
    }
    return clamp(dot(point - start, span) / length_squared, 0.0, 1.0);
}

fn distance_to_segment(point: vec2<f32>, start: vec2<f32>, end: vec2<f32>) -> f32 {
    let span = end - start;
    if dot(span, span) <= 0.0 {
        return distance(point, start);
    }
    return distance(point, start + span * segment_parameter(point, start, end));
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    // 视口在窗口中的位置决定 `@builtin(position)` 与视口内像素坐标的偏移。
    let viewport_position = input.position.xy - parameters.viewport.zw;
    let offset = distance_to_segment(viewport_position, input.start, input.end);
    var coverage = 1.0 - smoothstep(input.half_width - 0.5, input.half_width + 0.5, offset);
    // 线宽不足 1 像素时按宽度淡出，而不是强行画满 1 像素。
    coverage *= min(input.half_width * 2.0, 1.0);
    if coverage <= 0.0 {
        discard;
    }

    // 扩张后的四角与中心线不共面，插值 `w` 的偏差随线宽增长；这里按片元在中心线上的
    // 参数重建精确的中心线深度（`1/w` 沿屏幕上的直线线性变化）。
    let t = segment_parameter(viewport_position, input.start, input.end);
    let view_depth = 1.0 / mix(1.0 / input.start_depth, 1.0 / input.end_depth, t);
    let pixel = vec2<u32>(viewport_position);
    let index = pixel.y * u32(parameters.viewport.x) + pixel.x;
    let scene_depth = pixels[index].a;
    let bias = parameters.depth.y * view_depth / parameters.depth.x;
    if input.always_on_top < 0.5 && scene_depth >= 0.0 && view_depth > scene_depth + bias {
        discard;
    }
    return vec4<f32>(input.color * coverage, coverage);
}
