use super::style::TEXT_FONT_SIZE;
use super::{GuiLayer, GuiMenu, GuiRect, GuiRegionId};

const PLAY_BUTTON_SIZE: f32 = 36.0;
const PLAY_BUTTON_MARGIN: f32 = 12.0;
const MENU_BUTTON_HEIGHT: f32 = 28.0;
const MENU_BUTTON_GAP: f32 = 6.0;
const MENU_PANEL_WIDTH: f32 = 236.0;
const MENU_HEADER_HEIGHT: f32 = 20.0;
const MENU_ROW_HEIGHT: f32 = 24.0;
const MENU_ROW_GAP: f32 = 2.0;
const MENU_PANEL_PADDING: f32 = 3.0;
const COLOR_CONTROL: [f32; 4] = [0.075, 0.090, 0.110, 0.98];
const COLOR_CONTROL_FOCUSED: [f32; 4] = [0.105, 0.135, 0.155, 0.99];
const COLOR_BORDER: [f32; 4] = [0.22, 0.28, 0.32, 0.95];
const COLOR_TEXT: [f32; 4] = [0.78, 0.84, 0.87, 1.0];
const COLOR_VALUE: [f32; 4] = [0.94, 0.97, 0.98, 1.0];
const COLOR_ACCENT: [f32; 4] = [0.20, 0.68, 0.82, 1.0];
const COLOR_PANEL: [f32; 4] = [0.035, 0.045, 0.060, 0.96];

pub(super) fn play_button_rect(width: f32, height: f32) -> GuiRect {
    let size = PLAY_BUTTON_SIZE.min(width).min(height);
    GuiRect {
        x: PLAY_BUTTON_MARGIN.min((width - size).max(0.0)),
        y: PLAY_BUTTON_MARGIN.min((height - size).max(0.0)),
        width: size,
        height: size,
    }
}

fn menu_button_width(menu: GuiMenu) -> f32 {
    match menu {
        GuiMenu::Camera => 84.0,
        GuiMenu::PathTracing => 104.0,
    }
}

pub(super) fn menu_button_rect(width: f32, height: f32, menu: GuiMenu) -> GuiRect {
    let play_button = play_button_rect(width, height);
    let mut x = play_button.x + play_button.width + MENU_BUTTON_GAP;
    for previous in GuiMenu::ALL {
        if previous == menu {
            break;
        }
        x += menu_button_width(previous) + MENU_BUTTON_GAP;
    }
    let x = x.min(width);
    GuiRect {
        x,
        y: play_button.y,
        width: menu_button_width(menu).min((width - x).max(0.0)),
        height: MENU_BUTTON_HEIGHT.min(height),
    }
}

pub(super) fn menu_panel_rect(width: f32, height: f32, menu: GuiMenu) -> GuiRect {
    let button = menu_button_rect(width, height, menu);
    let panel_width = MENU_PANEL_WIDTH.min((width - button.x).max(0.0));
    let rows = menu.row_count();
    let content_height = if rows == 0 {
        0.0
    } else {
        MENU_PANEL_PADDING * 2.0
            + rows as f32 * MENU_ROW_HEIGHT
            + (rows as f32 - 1.0) * MENU_ROW_GAP
    };
    let panel_height = (MENU_HEADER_HEIGHT + content_height).min(height);
    let preferred_y = button.y + button.height + MENU_BUTTON_GAP;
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

pub(super) fn menu_row_rect(width: f32, height: f32, menu: GuiMenu, row: usize) -> GuiRect {
    let panel = menu_panel_rect(width, height, menu);
    GuiRect {
        x: panel.x + 6.0,
        y: panel.y
            + MENU_HEADER_HEIGHT
            + MENU_PANEL_PADDING
            + row as f32 * (MENU_ROW_HEIGHT + MENU_ROW_GAP),
        width: (panel.width - 12.0).max(0.0),
        height: MENU_ROW_HEIGHT,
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

    pub(crate) fn draw_menu_button(&mut self, menu: GuiMenu) {
        let region = self.menus[menu.index()].button;
        let rect = self.control_rect(region);
        let focused = self.ui.focused_path().last() == Some(&region);
        let menu_open = self.menu_open(menu);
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
        self.draw_text(
            region,
            menu.label(),
            [10.0, text_y],
            TEXT_FONT_SIZE,
            COLOR_TEXT,
        );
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

    /// 绘制已展开的参数菜单；`rows` 依次对应菜单的每一行 `(标签, 数值)`。
    pub(crate) fn draw_parameter_menu(
        &mut self,
        menu: GuiMenu,
        title: &str,
        rows: &[(&str, &str)],
    ) {
        if !self.menu_open(menu) {
            return;
        }
        let (panel_region, row_regions) = {
            let regions = &self.menus[menu.index()];
            (regions.panel, regions.rows.clone())
        };

        let panel = self.control_rect(panel_region);
        self.draw_rect(
            panel_region,
            GuiRect {
                x: 0.0,
                y: 0.0,
                width: panel.width,
                height: panel.height,
            },
            COLOR_PANEL,
        );
        self.draw_rect_outline(panel_region, panel.width, panel.height, COLOR_BORDER);
        self.draw_rect(
            panel_region,
            GuiRect {
                x: 0.0,
                y: 0.0,
                width: 2.0,
                height: panel.height,
            },
            COLOR_ACCENT,
        );
        self.draw_text(panel_region, title, [9.0, 4.0], 10.0, COLOR_TEXT);
        self.draw_line(
            panel_region,
            [8.0, MENU_HEADER_HEIGHT],
            [panel.width - 8.0, MENU_HEADER_HEIGHT],
            1.0,
            COLOR_BORDER,
        );
        for (region, (label, value)) in row_regions.iter().zip(rows) {
            self.draw_parameter_row(*region, label, value);
        }
    }

    fn draw_parameter_row(&mut self, region: GuiRegionId, label: &str, value: &str) {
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
