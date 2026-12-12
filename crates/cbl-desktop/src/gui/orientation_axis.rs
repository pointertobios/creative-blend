//! 悬浮在世界视口右上角的三向轴；不阻隔指针事件。

use cbl_uifw::{Rect as GuiRect, TEXT_FONT_SIZE};
use glam::Vec3;

use super::GuiLayer;
use crate::camera::Camera;

const AXIS_REGION_SIZE: f32 = 88.0;
const AXIS_MARGIN: f32 = 12.0;
const AXIS_DOT_THRESHOLD: f32 = 0.25;
const AXIS_BACK_COLOR_FACTOR: f32 = 0.42;
const COLOR_AXIS_X: [f32; 4] = [0.95, 0.28, 0.25, 1.0];
const COLOR_AXIS_Y: [f32; 4] = [0.30, 0.85, 0.42, 1.0];
const COLOR_AXIS_Z: [f32; 4] = [0.30, 0.57, 1.0, 1.0];
const COLOR_AXIS_SPHERE_RIM: [f32; 4] = [0.10, 0.13, 0.16, 1.0];
const COLOR_AXIS_SPHERE_BODY: [f32; 4] = [0.42, 0.49, 0.53, 1.0];
const COLOR_AXIS_SPHERE_LIGHT: [f32; 4] = [0.73, 0.79, 0.81, 1.0];
const COLOR_AXIS_SPHERE_HIGHLIGHT: [f32; 4] = [0.94, 0.97, 0.98, 1.0];

#[derive(Clone, Copy)]
struct ProjectedAxis {
    projected: [f32; 2],
    projected_length: f32,
    depth: f32,
    label: char,
    label_position: [f32; 2],
    color: [f32; 4],
}

/// 三向轴在世界视口中的矩形。
pub(super) fn axis_rect(viewport: GuiRect) -> GuiRect {
    let size = AXIS_REGION_SIZE.min(viewport.width).min(viewport.height);
    GuiRect {
        x: (viewport.x + viewport.width - size - AXIS_MARGIN).max(viewport.x),
        y: viewport.y + AXIS_MARGIN.min((viewport.height - size).max(0.0)),
        width: size,
        height: size,
    }
}

impl GuiLayer {
    /// 为三向轴更新朝向并生成当前帧图元。
    pub fn draw_orientation_axis(&mut self, camera: &Camera) {
        let (width, height) = self.ui.logical_size();
        if width == 0.0 || height == 0.0 {
            return;
        }
        let Some(region) = self.ui.bounds(self.axis_region) else {
            return;
        };
        let size = region.width.min(region.height);
        let axis_length = size * 0.36;

        let forward = camera.direction();
        let right = forward.cross(Vec3::Y).normalize();
        let up = right.cross(forward);
        let center = [region.width * 0.5, region.height * 0.5];
        let ball_radius = size * 0.07;
        let mut axes = [
            (Vec3::X, COLOR_AXIS_X, 'X'),
            (Vec3::Y, COLOR_AXIS_Y, 'Y'),
            (Vec3::Z, COLOR_AXIS_Z, 'Z'),
        ]
        .map(|(axis, color, label)| {
            let projected = [axis.dot(right), -axis.dot(up)];
            let projected_length = projected[0].hypot(projected[1]);
            let label_position = if projected_length < AXIS_DOT_THRESHOLD {
                [center[0] + size * 0.07, center[1] - size * 0.11]
            } else {
                let direction = [
                    projected[0] / projected_length,
                    projected[1] / projected_length,
                ];
                let tip = [
                    center[0] + projected[0] * axis_length,
                    center[1] + projected[1] * axis_length,
                ];
                [
                    tip[0] + direction[0] * size * 0.05 - 4.0,
                    tip[1] + direction[1] * size * 0.05 - 5.0,
                ]
            };
            ProjectedAxis {
                projected,
                projected_length,
                depth: axis.dot(forward),
                label,
                label_position,
                color,
            }
        });
        axes.sort_by(|left, right| right.depth.total_cmp(&left.depth));

        for axis in axes.iter().filter(|axis| axis.depth > 0.0) {
            self.draw_projected_axis(*axis, center, size, ball_radius);
        }

        self.draw_orientation_center_sphere(center, size);

        for axis in axes.iter().filter(|axis| axis.depth <= 0.0) {
            self.draw_projected_axis(*axis, center, size, ball_radius);
        }

        for axis in axes {
            self.draw_axis_label(axis.label, axis.label_position, TEXT_FONT_SIZE, axis.color);
        }
    }

    fn draw_projected_axis(
        &mut self,
        axis: ProjectedAxis,
        center: [f32; 2],
        size: f32,
        ball_radius: f32,
    ) {
        let axis_length = size * 0.36;
        let arrow_length = size * 0.085;
        let arrow_width = size * 0.043;
        let line_width = (size * 0.032).max(1.0);
        let color = if axis.depth > 0.0 {
            [
                axis.color[0] * AXIS_BACK_COLOR_FACTOR,
                axis.color[1] * AXIS_BACK_COLOR_FACTOR,
                axis.color[2] * AXIS_BACK_COLOR_FACTOR,
                axis.color[3],
            ]
        } else {
            axis.color
        };
        let region = self.axis_region;
        if axis.projected_length < AXIS_DOT_THRESHOLD {
            self.ui.paint(region, |painter| {
                painter.disc(center, size * 0.03, color);
            });
            return;
        }

        let direction = [
            axis.projected[0] / axis.projected_length,
            axis.projected[1] / axis.projected_length,
        ];
        let tip = [
            center[0] + axis.projected[0] * axis_length,
            center[1] + axis.projected[1] * axis_length,
        ];
        let head_base = [
            tip[0] - direction[0] * arrow_length,
            tip[1] - direction[1] * arrow_length,
        ];
        let start = if axis.depth <= 0.0 {
            [
                center[0] + direction[0] * ball_radius * 0.9,
                center[1] + direction[1] * ball_radius * 0.9,
            ]
        } else {
            center
        };
        let side = [-direction[1] * arrow_width, direction[0] * arrow_width];
        self.ui.paint(region, |painter| {
            painter.line(start, head_base, line_width, color);
            painter.triangle(
                tip,
                [head_base[0] + side[0], head_base[1] + side[1]],
                [head_base[0] - side[0], head_base[1] - side[1]],
                color,
            );
        });
    }

    fn draw_orientation_center_sphere(&mut self, center: [f32; 2], size: f32) {
        let region = self.axis_region;
        self.ui.paint(region, |painter| {
            painter.disc(center, size * 0.07, COLOR_AXIS_SPHERE_RIM);
            painter.disc(center, size * 0.055, COLOR_AXIS_SPHERE_BODY);
            painter.disc(
                [center[0] - size * 0.012, center[1] - size * 0.014],
                size * 0.04,
                COLOR_AXIS_SPHERE_LIGHT,
            );
            painter.disc(
                [center[0] - size * 0.022, center[1] - size * 0.025],
                size * 0.012,
                COLOR_AXIS_SPHERE_HIGHLIGHT,
            );
        });
    }

    fn draw_axis_label(&mut self, label: char, origin: [f32; 2], font_size: f32, color: [f32; 4]) {
        let Some(region) = self.ui.bounds(self.axis_region) else {
            return;
        };
        let origin = [
            origin[0].clamp(2.0, (region.width - 12.0).max(2.0)),
            origin[1].clamp(2.0, (region.height - 16.0).max(2.0)),
        ];
        let region_id = self.axis_region;
        self.ui.paint(region_id, |painter| {
            painter.text(&label.to_string(), origin, font_size, color);
        });
    }
}

#[cfg(test)]
mod tests;
