//! 将世界坐标系中的无限三轴投影到视口。

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec2, Vec3, Vec4};
use wgpu::vertex_attr_array;

const CLIP_EPSILON: f32 = 1e-6;
const LINE_RADIUS_PIXELS: f32 = 0.5;
const AA_FRINGE_PIXELS: f32 = 1.0;
const AXES: [(Vec3, [f32; 3]); 3] = [
    (Vec3::X, [1.0, 0.15, 0.15]),
    (Vec3::Y, [0.2, 1.0, 0.2]),
    (Vec3::Z, [0.2, 0.45, 1.0]),
];

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
pub struct Vertex {
    pub position: [f32; 3],
    pub color: [f32; 3],
    pub edge_distance: f32,
}

#[derive(Clone, Copy)]
struct ProjectedPoint {
    position: Vec2,
    depth: f32,
}

impl Vertex {
    pub const LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: size_of::<Vertex>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32],
    };
}

pub fn axes(view_projection: Mat4, viewport_width: u32, viewport_height: u32) -> Vec<Vertex> {
    if viewport_width == 0 || viewport_height == 0 {
        return Vec::new();
    }

    let origin = view_projection * Vec4::W;
    let mut vertices = Vec::with_capacity(18);

    for (direction, color) in AXES {
        let projected_direction = view_projection * direction.extend(0.0);
        if let Some([start, end]) = clip_axis_to_viewport(origin, projected_direction) {
            expand_line(
                start,
                end,
                color,
                viewport_width as f32,
                viewport_height as f32,
                &mut vertices,
            );
        }
    }

    vertices
}

fn expand_line(
    start: ProjectedPoint,
    end: ProjectedPoint,
    color: [f32; 3],
    viewport_width: f32,
    viewport_height: f32,
    vertices: &mut Vec<Vertex>,
) {
    let pixel_delta = Vec2::new(
        (end.position.x - start.position.x) * viewport_width * 0.5,
        (end.position.y - start.position.y) * viewport_height * 0.5,
    );
    let length = pixel_delta.length();
    if length <= CLIP_EPSILON {
        return;
    }
    let normal_pixels = Vec2::new(-pixel_delta.y, pixel_delta.x) / length;
    let normal_ndc = Vec2::new(
        normal_pixels.x * 2.0 / viewport_width,
        normal_pixels.y * 2.0 / viewport_height,
    );
    let fringe_distance = LINE_RADIUS_PIXELS + AA_FRINGE_PIXELS;
    let offset = normal_ndc * fringe_distance;

    let start_negative = vertex(
        start.position - offset,
        start.depth,
        color,
        -fringe_distance,
    );
    let start_positive = vertex(start.position + offset, start.depth, color, fringe_distance);
    let end_negative = vertex(end.position - offset, end.depth, color, -fringe_distance);
    let end_positive = vertex(end.position + offset, end.depth, color, fringe_distance);
    vertices.extend_from_slice(&[
        start_negative,
        start_positive,
        end_positive,
        start_negative,
        end_positive,
        end_negative,
    ]);
}

fn clip_axis_to_viewport(origin: Vec4, direction: Vec4) -> Option<[ProjectedPoint; 2]> {
    let mut interval = [f32::NEG_INFINITY, f32::INFINITY];
    let planes = [
        (direction.x + direction.w, origin.x + origin.w),
        (direction.w - direction.x, origin.w - origin.x),
        (direction.y + direction.w, origin.y + origin.w),
        (direction.w - direction.y, origin.w - origin.y),
        (direction.z, origin.z),
        (direction.w, origin.w - CLIP_EPSILON),
    ];

    for (slope, intercept) in planes {
        if !clip_half_space(&mut interval, slope, intercept) {
            return None;
        }
    }

    let start = project_axis_point(origin, direction, interval[0])?;
    let end = project_axis_point(origin, direction, interval[1])?;
    (start.position.distance_squared(end.position) > CLIP_EPSILON * CLIP_EPSILON)
        .then_some([start, end])
}

fn clip_half_space(interval: &mut [f32; 2], slope: f32, intercept: f32) -> bool {
    if slope.abs() <= CLIP_EPSILON {
        return intercept >= 0.0;
    }

    let crossing = -intercept / slope;
    if slope > 0.0 {
        interval[0] = interval[0].max(crossing);
    } else {
        interval[1] = interval[1].min(crossing);
    }
    interval[0] <= interval[1]
}

fn project_axis_point(origin: Vec4, direction: Vec4, parameter: f32) -> Option<ProjectedPoint> {
    let clip = if parameter.is_finite() {
        origin + direction * parameter
    } else {
        direction
    };
    if clip.w.abs() <= CLIP_EPSILON {
        return None;
    }

    let ndc = Vec2::new(clip.x / clip.w, clip.y / clip.w);
    if ndc.x < -1.0 - CLIP_EPSILON
        || ndc.x > 1.0 + CLIP_EPSILON
        || ndc.y < -1.0 - CLIP_EPSILON
        || ndc.y > 1.0 + CLIP_EPSILON
    {
        return None;
    }

    Some(ProjectedPoint {
        position: ndc.clamp(Vec2::splat(-1.0), Vec2::splat(1.0)),
        depth: (clip.z / clip.w).clamp(0.0, 1.0),
    })
}

fn vertex(position: Vec2, depth: f32, color: [f32; 3], edge_distance: f32) -> Vertex {
    Vertex {
        position: [position.x, position.y, depth],
        color,
        edge_distance,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::camera::rh::{proj::directx, view};

    fn view_projection(position: Vec3) -> Mat4 {
        let direction = -position.normalize();
        directx::perspective(45_f32.to_radians(), 1.6, 0.05, 1000.0)
            * view::look_to_mat4(position, direction, Vec3::Y)
    }

    #[test]
    fn axes_project_to_viewport_beyond_the_camera_far_plane() {
        let vertices = axes(
            view_projection(Vec3::new(50_000.0, 40_000.0, 30_000.0)),
            1600,
            1000,
        );
        assert_eq!(vertices.len(), 18);

        for axis in vertices.as_chunks::<6>().0 {
            for vertex in axis {
                assert!((0.0..=1.0).contains(&vertex.position[2]));
                assert!(vertex.edge_distance.abs() > LINE_RADIUS_PIXELS);
            }
            assert!(axis.iter().all(|vertex| vertex.color == axis[0].color));
        }
    }

    #[test]
    fn axes_are_anti_aliased_lines_clipped_to_the_viewport() {
        let viewport_width = 1600.0;
        let viewport_height = 1000.0;
        let vertices = axes(
            view_projection(Vec3::new(2.0, 1.6, 3.0)),
            viewport_width as u32,
            viewport_height as u32,
        );
        assert_eq!(vertices.len(), 18);
        assert!(vertices.iter().any(|vertex| vertex.position[2] < 1.0));

        for [
            start_negative,
            start_positive,
            end_positive,
            _,
            _,
            end_negative,
        ] in vertices.as_chunks::<6>().0
        {
            let screen_point = |vertex: &Vertex| Vec2::new(vertex.position[0], vertex.position[1]);
            let start = (screen_point(start_negative) + screen_point(start_positive)) * 0.5;
            let end = (screen_point(end_negative) + screen_point(end_positive)) * 0.5;
            let pixel_width = Vec2::new(
                (start_positive.position[0] - start_negative.position[0]) * viewport_width * 0.5,
                (start_positive.position[1] - start_negative.position[1]) * viewport_height * 0.5,
            )
            .length();
            assert!((pixel_width - 2.0 * (LINE_RADIUS_PIXELS + AA_FRINGE_PIXELS)).abs() < 1e-4);
            let on_boundary = |point: Vec2| point.x.abs() == 1.0 || point.y.abs() == 1.0;
            assert!(on_boundary(start) || on_boundary(end));
            assert_ne!(start, end);
        }
    }
}
