//! 窗口外壳的绘制：顶部菜单栏与工具栏、底部状态栏、左右侧栏及其拖拽手柄。

use super::layout::SidebarSide;
use super::{GuiLayer, GuiRect, GuiRegionId, WindowControl};

pub(super) const COLOR_STATUS_TEXT: [f32; 4] = [0.80, 0.86, 0.90, 1.0];

const COLOR_MENU_BAR: [f32; 4] = [0.050, 0.058, 0.070, 1.0];
const COLOR_TOOLBAR: [f32; 4] = [0.070, 0.080, 0.094, 1.0];
const COLOR_STATUS_BAR: [f32; 4] = [0.050, 0.058, 0.070, 1.0];
const COLOR_SIDEBAR: [f32; 4] = [0.044, 0.052, 0.064, 1.0];
pub(super) const COLOR_DIVIDER: [f32; 4] = [0.14, 0.18, 0.22, 1.0];
const COLOR_HANDLE: [f32; 4] = [0.18, 0.23, 0.28, 1.0];
const COLOR_HANDLE_ACTIVE: [f32; 4] = [0.20, 0.68, 0.82, 1.0];
pub(super) const COLOR_WINDOW_BUTTON_HOVER: [f32; 4] = [0.13, 0.15, 0.18, 1.0];
pub(super) const COLOR_WINDOW_BUTTON_PRESSED: [f32; 4] = [0.21, 0.24, 0.28, 1.0];
pub(super) const COLOR_CLOSE_HOVER: [f32; 4] = [0.45, 0.13, 0.13, 1.0];
pub(super) const COLOR_CLOSE_PRESSED: [f32; 4] = [0.62, 0.18, 0.18, 1.0];
const COLOR_WINDOW_GLYPH: [f32; 4] = [0.80, 0.86, 0.90, 1.0];
const COLOR_WINDOW_GLYPH_ACTIVE: [f32; 4] = [0.96, 0.98, 1.0, 1.0];
const COLOR_CLOSE_GLYPH: [f32; 4] = [0.90, 0.46, 0.42, 1.0];
const COLOR_CLOSE_GLYPH_ACTIVE: [f32; 4] = [1.0, 0.94, 0.93, 1.0];

/// 窗口按钮的交互状态：最大化决定图标，悬停与按下决定底色。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct WindowControlState {
    pub maximized: bool,
    pub hovered: Option<WindowControl>,
    pub pressed: Option<WindowControl>,
}

impl GuiLayer {
    /// 绘制菜单栏、工具栏、状态栏、两侧侧栏与侧栏拖拽手柄。
    pub(crate) fn draw_shell(&mut self) {
        let shell = self.shell();
        for (region, rect, color) in [
            (self.menu_bar_region, shell.menu_bar, COLOR_MENU_BAR),
            (self.toolbar_region, shell.toolbar, COLOR_TOOLBAR),
            (self.status_bar_region, shell.status_bar, COLOR_STATUS_BAR),
        ] {
            self.fill_region(region, rect, color);
        }
        self.draw_rect(
            self.toolbar_region,
            bottom_edge(shell.toolbar),
            COLOR_DIVIDER,
        );
        self.draw_rect(
            self.status_bar_region,
            GuiRect {
                x: 0.0,
                y: 0.0,
                width: shell.status_bar.width,
                height: 1.0,
            },
            COLOR_DIVIDER,
        );

        for side in SidebarSide::ALL {
            let (panel_region, handle_region) = {
                let regions = &self.sidebar_regions[side.index()];
                (regions.panel, regions.handle)
            };
            let panel = shell.sidebar(side);
            self.fill_region(panel_region, panel, COLOR_SIDEBAR);
            let handle = shell.handle(side);
            let color = if self.resizing_sidebar == Some(side) {
                COLOR_HANDLE_ACTIVE
            } else {
                COLOR_HANDLE
            };
            self.draw_rect(
                handle_region,
                GuiRect {
                    x: ((handle.width - 1.0) * 0.5).max(0.0),
                    y: 0.0,
                    width: 1.0,
                    height: handle.height,
                },
                color,
            );
        }
    }

    fn fill_region(&mut self, region: GuiRegionId, rect: GuiRect, color: [f32; 4]) {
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
    }

    /// 绘制菜单栏右端的窗口按钮；悬停与按下分别使用不同底色。
    pub(crate) fn draw_window_controls(&mut self, state: WindowControlState) {
        for control in WindowControl::ALL {
            self.draw_window_control(control, state);
        }
    }

    fn draw_window_control(&mut self, control: WindowControl, state: WindowControlState) {
        let region = self.window_buttons[control.index()];
        let rect = self.control_rect(region);
        if rect.width <= 0.0 || rect.height <= 0.0 {
            return;
        }
        let pressed = state.pressed == Some(control);
        let hovered = state.hovered == Some(control);
        let background = match (pressed, hovered, control) {
            (true, _, WindowControl::Close) => COLOR_CLOSE_PRESSED,
            (true, _, _) => COLOR_WINDOW_BUTTON_PRESSED,
            (false, true, WindowControl::Close) => COLOR_CLOSE_HOVER,
            (false, true, _) => COLOR_WINDOW_BUTTON_HOVER,
            (false, false, _) => COLOR_MENU_BAR,
        };
        self.fill_region(region, rect, background);
        let center = [rect.width * 0.5, rect.height * 0.5];
        let highlighted = pressed || hovered;
        let glyph = match control {
            WindowControl::Close if highlighted => COLOR_CLOSE_GLYPH_ACTIVE,
            WindowControl::Close => COLOR_CLOSE_GLYPH,
            _ if highlighted => COLOR_WINDOW_GLYPH_ACTIVE,
            _ => COLOR_WINDOW_GLYPH,
        };
        match control {
            WindowControl::Minimize => self.draw_rect(
                region,
                GuiRect {
                    x: center[0] - 5.0,
                    y: center[1],
                    width: 10.0,
                    height: 1.0,
                },
                glyph,
            ),
            WindowControl::Maximize if state.maximized => {
                self.draw_outline(region, center[0] - 5.0, center[1] - 5.0, 7.0, 7.0, glyph);
                self.draw_outline(region, center[0] - 1.5, center[1] - 1.5, 7.0, 7.0, glyph);
            }
            WindowControl::Maximize => {
                self.draw_outline(region, center[0] - 4.5, center[1] - 4.5, 9.0, 9.0, glyph);
            }
            WindowControl::Close => {
                self.draw_line(
                    region,
                    [center[0] - 4.5, center[1] - 4.5],
                    [center[0] + 4.5, center[1] + 4.5],
                    1.5,
                    glyph,
                );
                self.draw_line(
                    region,
                    [center[0] - 4.5, center[1] + 4.5],
                    [center[0] + 4.5, center[1] - 4.5],
                    1.5,
                    glyph,
                );
            }
        }
    }

    fn draw_outline(
        &mut self,
        region: GuiRegionId,
        x: f32,
        y: f32,
        width: f32,
        height: f32,
        color: [f32; 4],
    ) {
        for rect in [
            GuiRect {
                x,
                y,
                width,
                height: 1.0,
            },
            GuiRect {
                x,
                y: y + height - 1.0,
                width,
                height: 1.0,
            },
            GuiRect {
                x,
                y,
                width: 1.0,
                height,
            },
            GuiRect {
                x: x + width - 1.0,
                y,
                width: 1.0,
                height,
            },
        ] {
            self.draw_rect(region, rect, color);
        }
    }
}

fn bottom_edge(rect: GuiRect) -> GuiRect {
    GuiRect {
        x: 0.0,
        y: (rect.height - 1.0).max(0.0),
        width: rect.width,
        height: 1.0,
    }
}
