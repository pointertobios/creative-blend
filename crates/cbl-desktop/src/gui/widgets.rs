use super::style::TEXT_FONT_SIZE;
use super::{GuiLayer, GuiMenu, GuiRect, GuiRegionId};
use crate::renderer::allocation::DeviceAllocation;

const PLAY_BUTTON_SIZE: f32 = 30.0;
const PLAY_BUTTON_MARGIN: f32 = 8.0;
const MENU_BUTTON_HEIGHT: f32 = 26.0;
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

pub(super) fn play_button_rect(toolbar: GuiRect) -> GuiRect {
    let size = PLAY_BUTTON_SIZE.min(toolbar.height).min(toolbar.width);
    GuiRect {
        x: toolbar.x + PLAY_BUTTON_MARGIN.min((toolbar.width - size).max(0.0)),
        y: toolbar.y + ((toolbar.height - size) * 0.5).max(0.0),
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

pub(super) fn menu_button_rect(toolbar: GuiRect, width: f32, menu: GuiMenu) -> GuiRect {
    let play_button = play_button_rect(toolbar);
    let mut x = play_button.x + play_button.width + MENU_BUTTON_GAP;
    for previous in GuiMenu::ALL {
        if previous == menu {
            break;
        }
        x += menu_button_width(previous) + MENU_BUTTON_GAP;
    }
    let x = x.min(width);
    let height = MENU_BUTTON_HEIGHT.min(toolbar.height);
    GuiRect {
        x,
        y: toolbar.y + ((toolbar.height - height) * 0.5).max(0.0),
        width: menu_button_width(menu).min((width - x).max(0.0)),
        height,
    }
}

pub(super) fn menu_panel_rect(toolbar: GuiRect, width: f32, height: f32, menu: GuiMenu) -> GuiRect {
    let button = menu_button_rect(toolbar, width, menu);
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
    let preferred_y = toolbar.y + toolbar.height + MENU_BUTTON_GAP;
    GuiRect {
        x: button.x,
        y: preferred_y.min((height - panel_height).max(0.0)),
        width: panel_width,
        height: panel_height,
    }
}

pub(super) fn menu_row_rect(
    toolbar: GuiRect,
    width: f32,
    height: f32,
    menu: GuiMenu,
    row: usize,
) -> GuiRect {
    let panel = menu_panel_rect(toolbar, width, height, menu);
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

// ---- 设备分配悬浮子窗口 ----

const ALLOC_PANEL_WIDTH: f32 = 340.0;
const ALLOC_HEADER_HEIGHT: f32 = 26.0;
const ALLOC_ROW_HEIGHT: f32 = 34.0;
const ALLOC_PADDING: f32 = 10.0;
const ALLOC_BUTTON_HEIGHT: f32 = 28.0;
const ALLOC_TRACK_HEIGHT: f32 = 8.0;

/// 设备分配子窗口的绝对布局（逻辑像素）。
pub(crate) struct AllocationLayout {
    pub panel: GuiRect,
    pub close: GuiRect,
    pub rows: Vec<GuiRect>,
    pub tracks: Vec<GuiRect>,
    pub apply: GuiRect,
    pub cancel: GuiRect,
}

pub(crate) fn allocation_layout(width: f32, height: f32, device_count: usize) -> AllocationLayout {
    let count = device_count.max(1);
    let panel_width = ALLOC_PANEL_WIDTH.min((width - 16.0).max(200.0));
    let panel_height = (ALLOC_HEADER_HEIGHT
        + ALLOC_PADDING * 2.0
        + count as f32 * ALLOC_ROW_HEIGHT
        + ALLOC_BUTTON_HEIGHT
        + ALLOC_PADDING)
        .min(height);
    let panel_x = ((width - panel_width) * 0.5).max(8.0);
    let panel_y = ((height - panel_height) * 0.5).max(8.0);
    let panel = GuiRect {
        x: panel_x,
        y: panel_y,
        width: panel_width,
        height: panel_height,
    };
    let inner_x = panel_x + ALLOC_PADDING;
    let inner_width = (panel_width - ALLOC_PADDING * 2.0).max(0.0);
    let rows_top = panel_y + ALLOC_HEADER_HEIGHT + ALLOC_PADDING;
    let mut rows = Vec::with_capacity(count);
    let mut tracks = Vec::with_capacity(count);
    for index in 0..count {
        let row_y = rows_top + index as f32 * ALLOC_ROW_HEIGHT;
        rows.push(GuiRect {
            x: inner_x,
            y: row_y,
            width: inner_width,
            height: ALLOC_ROW_HEIGHT,
        });
        tracks.push(GuiRect {
            x: inner_x,
            y: row_y + 18.0,
            width: inner_width,
            height: ALLOC_TRACK_HEIGHT,
        });
    }
    let buttons_y = panel_y + panel_height - ALLOC_PADDING - ALLOC_BUTTON_HEIGHT;
    let button_width = ((inner_width - ALLOC_PADDING) * 0.5).max(0.0);
    let apply = GuiRect {
        x: inner_x,
        y: buttons_y,
        width: button_width,
        height: ALLOC_BUTTON_HEIGHT,
    };
    let cancel = GuiRect {
        x: inner_x + button_width + ALLOC_PADDING,
        y: buttons_y,
        width: button_width,
        height: ALLOC_BUTTON_HEIGHT,
    };
    let close = GuiRect {
        x: panel_x + panel_width - 24.0,
        y: panel_y + 5.0,
        width: 18.0,
        height: 18.0,
    };
    AllocationLayout {
        panel,
        close,
        rows,
        tracks,
        apply,
        cancel,
    }
}

impl GuiLayer {
    /// 绘制设备分配子窗口；`allocation` 为编辑中的占比。
    pub(crate) fn draw_allocation_panel(&mut self, allocation: &DeviceAllocation) {
        let (width, height) = self.logical_size();
        let layout = allocation_layout(width, height, allocation.devices.len());
        let origin = [layout.panel.x, layout.panel.y];
        let local = |rect: &GuiRect| GuiRect {
            x: rect.x - origin[0],
            y: rect.y - origin[1],
            width: rect.width,
            height: rect.height,
        };
        let panel = self.allocation_panel_region;
        let panel_local = GuiRect {
            x: 0.0,
            y: 0.0,
            width: layout.panel.width,
            height: layout.panel.height,
        };
        self.draw_rect(panel, panel_local, COLOR_PANEL);
        self.draw_rect_outline(panel, layout.panel.width, layout.panel.height, COLOR_BORDER);
        self.draw_rect(
            panel,
            GuiRect {
                x: 0.0,
                y: 0.0,
                width: 2.0,
                height: layout.panel.height,
            },
            COLOR_ACCENT,
        );
        self.draw_text(panel, "Device Allocation", [10.0, 4.0], 10.0, COLOR_TEXT);

        // 关闭按钮：两条交叉线。
        let close = local(&layout.close);
        let cross = COLOR_TEXT;
        self.draw_line(
            panel,
            [close.x, close.y + 4.0],
            [close.x + close.width, close.y + close.height - 4.0],
            1.5,
            cross,
        );
        self.draw_line(
            panel,
            [close.x, close.y + close.height - 4.0],
            [close.x + close.width, close.y + 4.0],
            1.5,
            cross,
        );

        let percents = display_percents(allocation);
        for (index, (device, track)) in allocation.devices.iter().zip(&layout.tracks).enumerate() {
            let row = local(&layout.rows[index]);
            let track = local(track);
            let label = &device.name;
            self.draw_text(panel, label, [row.x, row.y], TEXT_FONT_SIZE, COLOR_TEXT);
            let percent = format!("{}%", percents[index]);
            let percent_width = percent.chars().count() as f32 * TEXT_FONT_SIZE * 0.62;
            self.draw_text(
                panel,
                &percent,
                [row.x + row.width - percent_width, row.y],
                TEXT_FONT_SIZE,
                if device.adjustable() {
                    COLOR_VALUE
                } else {
                    COLOR_TEXT
                },
            );
            // 滑轨。
            self.draw_rect(
                panel,
                GuiRect {
                    x: track.x,
                    y: track.y + track.height * 0.5 - 2.0,
                    width: track.width,
                    height: 4.0,
                },
                COLOR_BORDER,
            );
            // 已填充部分。
            let fraction = if device.adjustable() {
                device.share.clamp(0.0, 1.0)
            } else {
                0.0
            };
            self.draw_rect(
                panel,
                GuiRect {
                    x: track.x,
                    y: track.y + track.height * 0.5 - 2.0,
                    width: track.width * fraction,
                    height: 4.0,
                },
                if device.adjustable() {
                    COLOR_ACCENT
                } else {
                    COLOR_BORDER
                },
            );
            if device.adjustable() {
                let handle_x = track.x + track.width * fraction;
                self.draw_rect(
                    panel,
                    GuiRect {
                        x: (handle_x - 5.0).max(track.x),
                        y: track.y + track.height * 0.5 - 6.0,
                        width: 10.0,
                        height: 12.0,
                    },
                    COLOR_VALUE,
                );
            }
        }

        self.draw_allocation_button(panel, local(&layout.apply), "Apply");
        self.draw_allocation_button(panel, local(&layout.cancel), "Cancel");
    }

    fn draw_allocation_button(&mut self, panel: GuiRegionId, rect: GuiRect, label: &str) {
        self.draw_rect(panel, rect, COLOR_CONTROL);
        self.draw_rect_outline(panel, rect.width, rect.height, COLOR_BORDER);
        let text_width = label.chars().count() as f32 * TEXT_FONT_SIZE * 0.62;
        let text_y = (rect.height - TEXT_FONT_SIZE * 1.25) * 0.5;
        self.draw_text(
            panel,
            label,
            [
                rect.x + (rect.width - text_width) * 0.5,
                rect.y + text_y.max(0.0),
            ],
            TEXT_FONT_SIZE,
            COLOR_VALUE,
        );
    }
}

/// 各设备显示用百分比；对可调整设备按最大余数法取整，使总和恰为 100。
fn display_percents(allocation: &DeviceAllocation) -> Vec<u32> {
    let mut percents: Vec<u32> = allocation
        .devices
        .iter()
        .map(|device| {
            if device.adjustable() {
                (device.share * 100.0).floor().max(0.0) as u32
            } else {
                0
            }
        })
        .collect();
    let total: i64 = percents.iter().map(|value| i64::from(*value)).sum();
    let mut remainder = 100 - total;
    if remainder != 0 {
        let mut order: Vec<usize> = allocation
            .devices
            .iter()
            .enumerate()
            .filter(|(_, device)| device.adjustable())
            .map(|(index, _)| index)
            .collect();
        order.sort_by(|&a, &b| {
            let fa = allocation.devices[a].share * 100.0 - percents[a] as f32;
            let fb = allocation.devices[b].share * 100.0 - percents[b] as f32;
            fb.partial_cmp(&fa).unwrap_or(std::cmp::Ordering::Equal)
        });
        let mut cursor = 0;
        while remainder > 0 && !order.is_empty() {
            percents[order[cursor % order.len()]] += 1;
            remainder -= 1;
            cursor += 1;
        }
    }
    percents
}
