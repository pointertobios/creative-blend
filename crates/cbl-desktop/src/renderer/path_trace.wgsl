struct Camera {
    inverse_view_projection: mat4x4<f32>,
    previous_view_projection: mat4x4<f32>,
    position: vec4<f32>,
    viewport_frame: vec4<u32>,
    path_settings: vec4<u32>,
    path_parameters: vec4<f32>,
};

struct Light {
    direction: vec4<f32>,
    radiance: vec4<f32>,
    counts: vec4<u32>,
};

struct Triangle {
    a: vec4<f32>,
    b: vec4<f32>,
    c: vec4<f32>,
    albedo: vec4<f32>,
};

struct Hit {
    distance: f32,
    normal: vec3<f32>,
    albedo: vec3<f32>,
    found: bool,
};

@group(0) @binding(0) var<uniform> camera: Camera;
@group(0) @binding(1) var<storage, read> previous_pixels: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> next_pixels: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> triangles: array<Triangle>;
@group(0) @binding(4) var<uniform> light: Light;
@group(0) @binding(5) var<storage, read_write> spatial_frequency: array<f32>;
@group(0) @binding(6) var<storage, read> previous_positions: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> next_positions: array<vec4<f32>>;

const PI = 3.141592653589793;
const LIGHT_CUTOFF_COS = 0.7071067811865476;
/// 精确累积时每像素历史样本数的上限，避免长期运行后浮点精度下降。
const MAX_SAMPLE_HISTORY = 1.0e7;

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

/// 对任意采样次数都均匀铺满 [0,1)² 的 2D Hammersley 点集，
/// 再按 (像素, 帧, 维度) 做 Cranley–Patterson 旋转以逐帧去相关。
fn low_discrepancy_sample2d(
    sample_index: u32,
    sample_count: u32,
    seed: u32,
    dimension: u32,
) -> vec2<f32> {
    let base = vec2<f32>(
        (f32(sample_index) + 0.5) / f32(max(sample_count, 1u)),
        radical_inverse_base2(sample_index),
    );
    let offset = vec2<f32>(
        random(seed + dimension * 2u),
        random(seed + dimension * 2u + 1u),
    );
    return fract(base + offset);
}

fn intersect_triangle(origin: vec3<f32>, direction: vec3<f32>, triangle: Triangle) -> Hit {
    let a = triangle.a.xyz;
    let edge1 = triangle.b.xyz - a;
    let edge2 = triangle.c.xyz - a;
    let p = cross(direction, edge2);
    let determinant = dot(edge1, p);
    if abs(determinant) < 0.000001 {
        return Hit(0.0, vec3<f32>(0.0), vec3<f32>(0.0), false);
    }

    let inverse_determinant = 1.0 / determinant;
    let offset = origin - a;
    let u = dot(offset, p) * inverse_determinant;
    if u < 0.0 || u > 1.0 {
        return Hit(0.0, vec3<f32>(0.0), vec3<f32>(0.0), false);
    }
    let q = cross(offset, edge1);
    let v = dot(direction, q) * inverse_determinant;
    if v < 0.0 || u + v > 1.0 {
        return Hit(0.0, vec3<f32>(0.0), vec3<f32>(0.0), false);
    }
    let distance = dot(edge2, q) * inverse_determinant;
    if distance <= 0.0001 {
        return Hit(0.0, vec3<f32>(0.0), vec3<f32>(0.0), false);
    }

    var normal = normalize(cross(edge1, edge2));
    if dot(normal, direction) > 0.0 {
        normal = -normal;
    }
    return Hit(distance, normal, triangle.albedo.rgb, true);
}

fn trace_primary_ray(origin: vec3<f32>, direction: vec3<f32>) -> Hit {
    var closest = Hit(0.0, vec3<f32>(0.0), vec3<f32>(0.0), false);
    var nearest_distance = 1.0e30;
    for (var index = 0u; index < light.counts.x; index += 1u) {
        let hit = intersect_triangle(origin, direction, triangles[index]);
        if hit.found && hit.distance < nearest_distance {
            closest = hit;
            nearest_distance = hit.distance;
        }
    }
    return closest;
}

fn trace_geometry_pixel(pixel: vec2<u32>) -> Hit {
    let pixel_center = vec2<f32>(pixel) + vec2<f32>(0.5);
    let ndc = vec2<f32>(
        2.0 * pixel_center.x / f32(camera.viewport_frame.x) - 1.0,
        1.0 - 2.0 * pixel_center.y / f32(camera.viewport_frame.y),
    );
    let far_point = camera.inverse_view_projection * vec4<f32>(ndc, 1.0, 1.0);
    let direction = normalize(far_point.xyz / far_point.w - camera.position.xyz);
    return trace_primary_ray(camera.position.xyz, direction);
}

fn geometry_spatial_frequency(pixel: vec2<u32>) -> f32 {
    let center = trace_geometry_pixel(pixel);
    let offsets = array<vec2<i32>, 4>(
        vec2<i32>(-1, 0),
        vec2<i32>(1, 0),
        vec2<i32>(0, -1),
        vec2<i32>(0, 1),
    );
    let maximum_pixel = vec2<i32>(camera.viewport_frame.xy) - vec2<i32>(1);
    var frequency = 0.0;
    for (var index = 0u; index < 4u; index += 1u) {
        let neighbor_pixel = vec2<u32>(clamp(
            vec2<i32>(pixel) + offsets[index],
            vec2<i32>(0),
            maximum_pixel,
        ));
        let neighbor = trace_geometry_pixel(neighbor_pixel);
        if center.found != neighbor.found {
            return 1.0;
        }
        if center.found {
            let normal_difference = 1.0 - clamp(dot(center.normal, neighbor.normal), 0.0, 1.0);
            let depth_difference = abs(center.distance - neighbor.distance)
                / max(max(center.distance, neighbor.distance), 1.0);
            frequency = max(frequency, max(normal_difference, depth_difference * 8.0));
        }
    }
    return clamp(frequency, 0.0, 1.0);
}

fn is_occluded(origin: vec3<f32>, direction: vec3<f32>) -> bool {
    for (var index = 0u; index < light.counts.x; index += 1u) {
        if intersect_triangle(origin, direction, triangles[index]).found {
            return true;
        }
    }
    return false;
}

fn cosine_hemisphere_sample(normal: vec3<f32>, u: f32, v: f32) -> vec3<f32> {
    let radius = sqrt(u);
    let angle = 2.0 * PI * v;
    let local = vec3<f32>(radius * cos(angle), radius * sin(angle), sqrt(1.0 - u));
    let helper = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(normal.y) < 0.999);
    let tangent = normalize(cross(helper, normal));
    let bitangent = cross(normal, tangent);
    return normalize(tangent * local.x + bitangent * local.y + normal * local.z);
}

fn direct_light(direction: vec3<f32>) -> vec3<f32> {
    let angular_radiance = smoothstep(
        LIGHT_CUTOFF_COS,
        1.0,
        dot(direction, normalize(light.direction.xyz)),
    );
    return light.radiance.rgb * angular_radiance;
}

fn sample_light(
    hit: Hit,
    position: vec3<f32>,
    seed: u32,
    sample_index: u32,
    dimension: u32,
    sample_count: u32,
) -> vec3<f32> {
    let uv = low_discrepancy_sample2d(sample_index, sample_count, seed, dimension);
    let direction = cosine_hemisphere_sample(hit.normal, uv.x, uv.y);
    let angular_radiance = smoothstep(
        LIGHT_CUTOFF_COS,
        1.0,
        dot(direction, normalize(light.direction.xyz)),
    );
    if angular_radiance <= 0.0 || is_occluded(position + hit.normal * 0.0001, direction) {
        return vec3<f32>(0.0);
    }
    return hit.albedo * light.radiance.rgb * angular_radiance;
}

/// 从首个可见表面出发计算一条路径：`reflections` > 1 时先做
/// `reflections` - 1 次漫反射，最后一个表面直接采样光源。
fn trace_reflections(
    hit: Hit,
    position: vec3<f32>,
    seed: u32,
    sample_index: u32,
    reflections: u32,
    sample_count: u32,
) -> vec3<f32> {
    var current_hit = hit;
    var current_position = position;
    var current_seed = seed;
    var sample_dimension = 1u;
    var remaining = max(reflections, 1u);
    var throughput = vec3<f32>(1.0);
    while remaining > 1u {
        let uv =
            low_discrepancy_sample2d(sample_index, sample_count, current_seed, sample_dimension);
        let direction = cosine_hemisphere_sample(current_hit.normal, uv.x, uv.y);
        let ray_origin = current_position + current_hit.normal * 0.0001;
        let next_hit = trace_primary_ray(ray_origin, direction);
        throughput *= current_hit.albedo;
        if !next_hit.found {
            return throughput * direct_light(direction);
        }
        current_position = ray_origin + direction * next_hit.distance;
        current_hit = next_hit;
        current_seed += 2u;
        sample_dimension += 1u;
        remaining -= 1u;
    }
    return throughput
        * sample_light(
            current_hit,
            current_position,
            current_seed,
            sample_index,
            sample_dimension,
            sample_count,
        );
}

@compute @workgroup_size(8, 8)
fn trace(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let width = camera.viewport_frame.x;
    let height = camera.viewport_frame.y;
    if invocation.x >= width || invocation.y >= height {
        return;
    }

    let pixel_index = invocation.y * width + invocation.x;
    let frame = camera.viewport_frame.z;
    let frame_seed = camera.viewport_frame.w;
    // 场景重建或相机移动时几何边缘在屏幕上会移动，需重新生成降噪用的边缘遮罩。
    if frame == 0u || camera.path_settings.z != 0u {
        spatial_frequency[pixel_index] = geometry_spatial_frequency(invocation.xy);
    }

    let center_ndc = vec2<f32>(
        2.0 * (f32(invocation.x) + 0.5) / f32(width) - 1.0,
        1.0 - 2.0 * (f32(invocation.y) + 0.5) / f32(height),
    );
    let center_far = camera.inverse_view_projection * vec4<f32>(center_ndc, 1.0, 1.0);
    let center_direction = normalize(center_far.xyz / center_far.w - camera.position.xyz);
    let center_hit = trace_primary_ray(camera.position.xyz, center_direction);
    var primary_position = vec3<f32>(0.0);
    if center_hit.found {
        primary_position = camera.position.xyz + center_direction * center_hit.distance;
    }

    let sample_count = max(camera.path_settings.y, 1u);
    var sample_radiance = vec3<f32>(0.0);
    for (var sample_index = 0u; sample_index < sample_count; sample_index += 1u) {
        let seed = pixel_index * 747796405u
            + frame_seed * 2891336453u
            + sample_index * 277803737u;
        let jitter = low_discrepancy_sample2d(sample_index, sample_count, seed, 0u);
        let pixel = vec2<f32>(invocation.xy) + jitter;
        let ndc = vec2<f32>(
            2.0 * pixel.x / f32(width) - 1.0,
            1.0 - 2.0 * pixel.y / f32(height),
        );
        let far_point = camera.inverse_view_projection * vec4<f32>(ndc, 1.0, 1.0);
        let ray_direction = normalize(far_point.xyz / far_point.w - camera.position.xyz);
        let hit = trace_primary_ray(camera.position.xyz, ray_direction);
        if hit.found {
            let hit_position = camera.position.xyz + ray_direction * hit.distance;
            sample_radiance += trace_reflections(
                hit,
                hit_position,
                seed + 2u,
                sample_index,
                camera.path_settings.x,
                sample_count,
            );
        }
    }

    var result = sample_radiance / f32(sample_count);
    var sample_weight = f32(sample_count);
    if frame > 0u && center_hit.found {
        let clip = camera.previous_view_projection * vec4<f32>(primary_position, 1.0);
        if clip.w > 0.0 {
            let uv = vec2<f32>(clip.x / clip.w * 0.5 + 0.5, 0.5 - clip.y / clip.w * 0.5);
            if all(uv >= vec2<f32>(0.0)) && all(uv < vec2<f32>(1.0)) {
                let history_pixel = vec2<u32>(uv * vec2<f32>(f32(width), f32(height)));
                let history_index = history_pixel.y * width + history_pixel.x;
                let history_position = previous_positions[history_index];
                let tolerance =
                    0.01 * length(primary_position - camera.position.xyz) + 0.001;
                if history_position.w > 0.0
                    && distance(history_position.xyz, primary_position) <= tolerance
                {
                    // z 为 1 表示相机在动：用可配置权重的 EMA 避免拖影。
                    // 相机静止时（z 为 0）改用精确累积，噪声可随样本数真正收敛。
                    if camera.path_settings.z != 0u {
                        let history_weight = camera.path_parameters.x;
                        result = previous_pixels[history_index].rgb * history_weight
                            + result * (1.0 - history_weight);
                    } else {
                        let history_count = min(history_position.w, MAX_SAMPLE_HISTORY);
                        sample_weight = history_count + f32(sample_count);
                        result = (
                            previous_pixels[history_index].rgb * history_count
                                + sample_radiance
                        ) / sample_weight;
                    }
                }
            }
        }
    }
    next_pixels[pixel_index] = vec4<f32>(result, 1.0);
    next_positions[pixel_index] = vec4<f32>(
        primary_position,
        select(0.0, sample_weight, center_hit.found),
    );
}
