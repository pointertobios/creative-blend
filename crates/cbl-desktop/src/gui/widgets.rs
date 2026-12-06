use super::style::TEXT_FONT_SIZE;
use super::{GuiLayer, GuiRect, GuiRegionId};

const PLAY_BUTTON_SIZE: f32 = 36.0;
const PLAY_BUTTON_MARGIN: f32 = 12.0;
const CAMERA_MENU_BUTTON_WIDTH: f32 = 84.0;
const CAMERA_MENU_BUTTON_HEIGHT: f32 = 28.0;
const CAMERA_MENU_BUTTON_GAP: f32 = 6.0;
const CAMERA_MENU_WIDTH: f32 = 236.0;
const CAMERA_MENU_HEIGHT: f32 = 78.0;
const CAMERA_MENU_HEADER_HEIGHT: f32 = 20.0;
const CAMERA_MENU_ROW_HEIGHT: f32 = 24.0;
const CAMERA_MENU_ROW_GAP: f32 = 2.0;
const COLOR_CONTROL: [f32; 4] = [0.075, 0.090, 0.110, 0.98];
const COLOR_CONTROL_FOCUSED: [f32; 4] = [0.105, 0.135, 0.155, 0.99];
const COLOR_BORDER: [f32; 4] = [0.22, 0.28, 0.32, 0.95];
const COLOR_TEXT: [f32; 4] = [0.78, 0.84, 0.87, 1.0];
const COLOR_VALUE: [f32; 4] = [0.94, 0.97, 0.98, 1.0];
const COLOR_ACCENT: [f32; 4] = [0.20, 0.68, 0.82, 1.0];
const COLOR_PANEL: [f32; 4] = [0.035, 0.045, 0.060, 0.96];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CameraMenuControl {
    Toggle,
    BuildMoveDistance,
    Fovb,
}

pub(super) fn play_button_rect(width: f32, height: f32) -> GuiRect {
    let size = PLAY_BUTTON_SIZE.min(width).min(height);
    GuiRect {
        x: PLAY_BUTTON_MARGIN.min((width - size).max(0.0)),
        y: PLAY_BUTTON_MARGIN.min((height - size).max(0.0)),
        width: size,
        height: size,
    }
}

pub(super) fn camera_menu_button_rect(width: f32, height: f32) -> GuiRect {
    let button = play_button_rect(width, height);
    let button_height = CAMERA_MENU_BUTTON_HEIGHT.min(height);
    let x = (button.x + button.width + CAMERA_MENU_BUTTON_GAP).min(width);
    GuiRect {
        x,
        y: button.y,
        width: CAMERA_MENU_BUTTON_WIDTH.min((width - x).max(0.0)),
        height: button_height,
    }
}

pub(super) fn camera_menu_panel_rect(width: f32, height: f32) -> GuiRect {
    let button = camera_menu_button_rect(width, height);
    let panel_width = CAMERA_MENU_WIDTH.min((width - button.x).max(0.0));
    let panel_height = CAMERA_MENU_HEIGHT.min(height);
    let preferred_y = button.y + button.height + CAMERA_MENU_BUTTON_GAP;
    GuiRect {
        x: button.x,
        y: if preferred_y + panel_height <= height {
            preferred_y
        } else {
            (height - panel_height).max(0.0)
        },
        width: panel_width,
        height: panel_height,
    }
}

pub(super) fn camera_menu_row_rect(width: f32, height: f32, row: usize) -> GuiRect {
    let panel = camera_menu_panel_rect(width, height);
    let available_height = (panel.height - CAMERA_MENU_HEADER_HEIGHT - 6.0).max(0.0);
    let row_height =
        ((available_height - CAMERA_MENU_ROW_GAP) * 0.5).clamp(0.0, CAMERA_MENU_ROW_HEIGHT);
    GuiRect {
        x: panel.x + 6.0,
        y: panel.y
            + CAMERA_MENU_HEADER_HEIGHT
            + 3.0
            + row as f32 * (row_height + CAMERA_MENU_ROW_GAP),
        width: (panel.width - 12.0).max(0.0),
        height: row_height,
    }
}

impl GuiLayer {
    pub fn draw_play_button(&mut self) {
        let rect = self.control_rect(self.play_button_region);
        let focused = self.ui.focused_path().last() == Some(&self.play_button_region);
        self.draw_rect(
            self.play_button_region,
            GuiRect {
                x: 0.0,
                y: 0.0,
                width: rect.width,
                height: rect.height,
            },
            if focused {
                COLOR_CONTROL_FOCUSED
            } else {
                COLOR_CONTROL
            },
        );
        self.draw_rect_outline(
            self.play_button_region,
            rect.width,
            rect.height,
            COLOR_BORDER,
        );
        if focused {
            self.draw_rect(
                self.play_button_region,
                GuiRect {
                    x: 0.0,
                    y: 0.0,
                    width: 2.0,
                    height: rect.height,
                },
                COLOR_ACCENT,
            );
        }

        let size = rect.height.min(rect.width) * 0.30;
        let center = [rect.width * 0.5, rect.height * 0.5];
        self.draw_triangle(
            self.play_button_region,
            [center[0] - size * 0.4, center[1] - size],
            [center[0] - size * 0.4, center[1] + size],
            [center[0] + size, center[1]],
            COLOR_ACCENT,
        );
    }

    pub fn draw_camera_menu_button(&mut self) {
        let rect = self.control_rect(self.camera_menu_button_region);
        let region = self.camera_menu_button_region;
        let focused = self.ui.focused_path().last() == Some(&region);
        let menu_open = self.camera_menu_open();
        let color = if menu_open || focused {
            COLOR_CONTROL_FOCUSED
        } else {
            COLOR_CONTROL
        };
        self.draw_rect(
            region,
            GuiRect {
                x: 0.0,
                y: 0.0,
                width: rect.width,
                height: rect.height,
            },
            color,
        );
        self.draw_rect_outline(region, rect.width, rect.height, COLOR_BORDER);
        if menu_open || focused {
            self.draw_rect(
                region,
                GuiRect {
                    x: 0.0,
                    y: 0.0,
                    width: 2.0,
                    height: rect.height,
                },
                COLOR_ACCENT,
            );
        }
        let text_y = ((rect.height - TEXT_FONT_SIZE * 1.25) * 0.5).max(0.0);
        self.draw_text(region, "Camera", [10.0, text_y], TEXT_FONT_SIZE, COLOR_TEXT);
        let chevron_x = rect.width - 14.0;
        let chevron_y = rect.height * 0.5;
        let chevron_color = if menu_open { COLOR_ACCENT } else { COLOR_TEXT };
        let direction = if menu_open { 1.0 } else { -1.0 };
        self.draw_line(
            region,
            [chevron_x - 3.0, chevron_y - direction * 2.0],
            [chevron_x, chevron_y + direction * 1.0],
            1.5,
            chevron_color,
        );
        self.draw_line(
            region,
            [chevron_x, chevron_y + direction * 1.0],
            [chevron_x + 3.0, chevron_y - direction * 2.0],
            1.5,
            chevron_color,
        );
    }

    pub fn draw_camera_menu(&mut self, build_move_distance: f32, fovb: f32) {
        if !self.camera_menu_open() {
            return;
        }

        let panel = self.control_rect(self.camera_menu_panel_region);
        self.draw_rect(
            self.camera_menu_panel_region,
            GuiRect {
                x: 0.0,
                y: 0.0,
                width: panel.width,
                height: panel.height,
            },
            COLOR_PANEL,
        );
        self.draw_rect_outline(
            self.camera_menu_panel_region,
            panel.width,
            panel.height,
            COLOR_BORDER,
        );
        self.draw_rect(
            self.camera_menu_panel_region,
            GuiRect {
                x: 0.0,
                y: 0.0,
                width: 2.0,
                height: panel.height,
            },
            COLOR_ACCENT,
        );
        self.draw_text(
            self.camera_menu_panel_region,
            "Camera / Parameters",
            [9.0, 4.0],
            10.0,
            COLOR_TEXT,
        );
        self.draw_line(
            self.camera_menu_panel_region,
            [8.0, CAMERA_MENU_HEADER_HEIGHT],
            [panel.width - 8.0, CAMERA_MENU_HEADER_HEIGHT],
            1.0,
            COLOR_BORDER,
        );
        self.draw_camera_parameter_row(
            self.build_move_distance_region,
            "Move speed",
            &format!("{build_move_distance:.2}"),
        );
        self.draw_camera_parameter_row(self.fovb_region, "Fovb", &format!("{fovb:.2}"));
    }

    fn draw_camera_parameter_row(&mut self, region: GuiRegionId, label: &str, value: &str) {
        let rect = self.control_rect(region);
        if rect.width <= 16.0 || rect.height < 14.0 {
            return;
        }
        let focused = self.ui.focused_path().last() == Some(&region);
        let color = if focused {
            COLOR_CONTROL_FOCUSED
        } else {
            COLOR_CONTROL
        };
        self.draw_rect(
            region,
            GuiRect {
                x: 0.0,
                y: 0.0,
                width: rect.width,
                height: rect.height,
            },
            color,
        );
        if focused {
            self.draw_rect(
                region,
                GuiRect {
                    x: 0.0,
                    y: 0.0,
                    width: 2.0,
                    height: rect.height,
                },
                COLOR_ACCENT,
            );
        }
        let value_width = value.chars().count() as f32 * TEXT_FONT_SIZE * 0.62;
        if rect.width < value_width + 16.0 {
            return;
        }
        let text_y = ((rect.height - TEXT_FONT_SIZE * 1.25) * 0.5).max(0.0);
        self.draw_text(region, label, [8.0, text_y], TEXT_FONT_SIZE, COLOR_TEXT);
        self.draw_text(
            region,
            value,
            [rect.width - 8.0 - value_width, text_y],
            TEXT_FONT_SIZE,
            COLOR_VALUE,
        );
    }
}

#[cfg(test)]
mod tests;
