//! 窗口外壳布局：顶部菜单栏与工具栏、底部状态栏、左右侧栏，中间是世界视口。

use super::GuiRect;
use super::WindowControl;

pub(crate) const MENU_BAR_HEIGHT: f32 = 30.0;
const TOOLBAR_HEIGHT: f32 = 40.0;
const STATUS_BAR_HEIGHT: f32 = 22.0;
pub(crate) const SIDEBAR_DEFAULT_WIDTH: f32 = 240.0;
pub(crate) const SIDEBAR_MIN_WIDTH: f32 = 120.0;
pub(crate) const SIDEBAR_HANDLE_WIDTH: f32 = 8.0;
const WINDOW_BUTTON_WIDTH: f32 = 46.0;
/// 窗口过窄时侧栏按比例让出的空间，保证世界视口仍可显示。
const MIN_VIEWPORT_WIDTH: f32 = 160.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SidebarSide {
    Left,
    Right,
}

impl SidebarSide {
    pub(crate) const ALL: [SidebarSide; 2] = [SidebarSide::Left, SidebarSide::Right];

    pub(crate) fn index(self) -> usize {
        self as usize
    }

    pub(crate) fn other(self) -> Self {
        match self {
            SidebarSide::Left => SidebarSide::Right,
            SidebarSide::Right => SidebarSide::Left,
        }
    }
}

/// 外壳各区域在逻辑像素下的绝对矩形；所有区域互不重叠。
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ShellLayout {
    pub menu_bar: GuiRect,
    pub toolbar: GuiRect,
    pub status_bar: GuiRect,
    pub left_sidebar: GuiRect,
    pub right_sidebar: GuiRect,
    pub left_handle: GuiRect,
    pub right_handle: GuiRect,
    pub viewport: GuiRect,
}

impl ShellLayout {
    pub(crate) fn sidebar(&self, side: SidebarSide) -> GuiRect {
        match side {
            SidebarSide::Left => self.left_sidebar,
            SidebarSide::Right => self.right_sidebar,
        }
    }

    pub(crate) fn handle(&self, side: SidebarSide) -> GuiRect {
        match side {
            SidebarSide::Left => self.left_handle,
            SidebarSide::Right => self.right_handle,
        }
    }

    pub(crate) fn window_button(&self, control: WindowControl) -> GuiRect {
        window_button_rect(self.menu_bar, control)
    }
}

/// 菜单栏右端的窗口按钮；三个按钮自左向右依次是最小化、最大化、关闭。
pub(crate) fn window_button_rect(menu_bar: GuiRect, control: WindowControl) -> GuiRect {
    let count = WindowControl::ALL.len() as f32;
    let width = WINDOW_BUTTON_WIDTH.min(menu_bar.width / count);
    let from_right = (WindowControl::ALL.len() - control.index()) as f32;
    GuiRect {
        x: menu_bar.x + menu_bar.width - from_right * width,
        y: menu_bar.y,
        width,
        height: menu_bar.height,
    }
}

/// 按请求宽度排布外壳；窗口过窄时两侧侧栏按比例压缩，`viewport` 始终位于两条手柄之间。
pub(crate) fn shell_layout(
    width: f32,
    height: f32,
    left_width: f32,
    right_width: f32,
) -> ShellLayout {
    let width = width.max(0.0);
    let height = height.max(0.0);
    let menu_bar_height = MENU_BAR_HEIGHT.min(height);
    let toolbar_height = TOOLBAR_HEIGHT.min(height - menu_bar_height);
    let status_bar_height = STATUS_BAR_HEIGHT.min(height - menu_bar_height - toolbar_height);
    let content_top = menu_bar_height + toolbar_height;
    let content_bottom = height - status_bar_height;
    let content_height = (content_bottom - content_top).max(0.0);
    let (left, right) = fit_sidebar_widths(width, left_width, right_width);

    let left_handle_width = SIDEBAR_HANDLE_WIDTH.min((width - left).max(0.0));
    let right_handle_width = SIDEBAR_HANDLE_WIDTH.min((width - right - left_handle_width).max(0.0));
    let viewport_x = left + left_handle_width;
    let viewport_width = (width - right - right_handle_width - viewport_x).max(0.0);
    let right_handle_x = viewport_x + viewport_width;
    let right_sidebar_x = right_handle_x + right_handle_width;
    ShellLayout {
        menu_bar: GuiRect {
            x: 0.0,
            y: 0.0,
            width,
            height: menu_bar_height,
        },
        toolbar: GuiRect {
            x: 0.0,
            y: menu_bar_height,
            width,
            height: toolbar_height,
        },
        status_bar: GuiRect {
            x: 0.0,
            y: content_bottom,
            width,
            height: status_bar_height,
        },
        left_sidebar: GuiRect {
            x: 0.0,
            y: content_top,
            width: left,
            height: content_height,
        },
        right_sidebar: GuiRect {
            x: right_sidebar_x,
            y: content_top,
            width: right,
            height: content_height,
        },
        left_handle: GuiRect {
            x: left,
            y: content_top,
            width: left_handle_width,
            height: content_height,
        },
        right_handle: GuiRect {
            x: right_handle_x,
            y: content_top,
            width: right_handle_width,
            height: content_height,
        },
        viewport: GuiRect {
            x: viewport_x,
            y: content_top,
            width: viewport_width,
            height: content_height,
        },
    }
}

/// 两侧侧栏可用的总宽度。
pub(crate) fn sidebar_width_budget(width: f32) -> f32 {
    (width - 2.0 * SIDEBAR_HANDLE_WIDTH - MIN_VIEWPORT_WIDTH).max(0.0)
}

fn fit_sidebar_widths(width: f32, left: f32, right: f32) -> (f32, f32) {
    let budget = sidebar_width_budget(width);
    let left = left.clamp(0.0, budget);
    let right = right.clamp(0.0, budget);
    let total = left + right;
    if total <= budget {
        return (left, right);
    }
    let scale = budget / total;
    (left * scale, right * scale)
}

#[cfg(test)]
mod tests;
