//! 窗口外壳：菜单栏、工具栏、状态栏、左右可调宽度的侧栏，中间的世界视口是 Render 控件。
//!
//! 外壳声明并维护这些区域的控件，按窗口尺寸与侧栏宽度重排；外壳内容整体内缩
//! [`WINDOW_RESIZE_BORDER`]，让出的边缘带是窗口的调整区，[`Shell::draw_chrome`] 在其中
//! 绘制半透明阴影，并绘制底色、分隔线与侧栏手柄，[`Shell::draw_window_controls`] 绘制
//! 菜单栏右端的窗口按钮。

use crate::{geometry::Rect, render::RenderPipeline, tree::ControlId, ui::Ui};

pub const MENU_BAR_HEIGHT: f32 = 30.0;
const TOOLBAR_HEIGHT: f32 = 40.0;
const STATUS_BAR_HEIGHT: f32 = 22.0;
pub const SIDEBAR_DEFAULT_WIDTH: f32 = 240.0;
pub const SIDEBAR_MIN_WIDTH: f32 = 120.0;
pub const SIDEBAR_HANDLE_WIDTH: f32 = 8.0;
const WINDOW_BUTTON_WIDTH: f32 = 46.0;
/// 窗口过窄时侧栏按比例让出的空间，保证世界视口仍可显示。
const MIN_VIEWPORT_WIDTH: f32 = 160.0;
/// 窗口边缘的调整区宽度（逻辑像素）；外壳内容整体内缩这么多，带子里绘制窗口阴影。
pub const WINDOW_RESIZE_BORDER: f32 = 8.0;
/// 窗口阴影相对内容的右下偏移（逻辑像素），与内容一起构成窗口框。
const SHADOW_OFFSET: f32 = 4.0;
/// 窗口阴影的不透明度：深色窗口的硬阴影。
const SHADOW_ALPHA: f32 = 0.35;

pub(crate) const COLOR_DIVIDER: [f32; 4] = [0.14, 0.18, 0.22, 1.0];
const COLOR_MENU_BAR: [f32; 4] = [0.050, 0.058, 0.070, 1.0];
const COLOR_TOOLBAR: [f32; 4] = [0.070, 0.080, 0.094, 1.0];
const COLOR_STATUS_BAR: [f32; 4] = [0.050, 0.058, 0.070, 1.0];
const COLOR_SIDEBAR: [f32; 4] = [0.044, 0.052, 0.064, 1.0];
const COLOR_HANDLE: [f32; 4] = [0.18, 0.23, 0.28, 1.0];
const COLOR_HANDLE_ACTIVE: [f32; 4] = [0.20, 0.68, 0.82, 1.0];
pub(crate) const COLOR_WINDOW_BUTTON_HOVER: [f32; 4] = [0.13, 0.15, 0.18, 1.0];
pub(crate) const COLOR_WINDOW_BUTTON_PRESSED: [f32; 4] = [0.21, 0.24, 0.28, 1.0];
pub(crate) const COLOR_CLOSE_HOVER: [f32; 4] = [0.45, 0.13, 0.13, 1.0];
pub(crate) const COLOR_CLOSE_PRESSED: [f32; 4] = [0.62, 0.18, 0.18, 1.0];
pub(crate) const COLOR_WINDOW_GLYPH: [f32; 4] = [0.80, 0.86, 0.90, 1.0];
pub(crate) const COLOR_WINDOW_GLYPH_ACTIVE: [f32; 4] = [0.96, 0.98, 1.0, 1.0];
pub(crate) const COLOR_CLOSE_GLYPH: [f32; 4] = [0.90, 0.46, 0.42, 1.0];
pub(crate) const COLOR_CLOSE_GLYPH_ACTIVE: [f32; 4] = [1.0, 0.94, 0.93, 1.0];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SidebarSide {
    Left,
    Right,
}

impl SidebarSide {
    pub const ALL: [SidebarSide; 2] = [SidebarSide::Left, SidebarSide::Right];

    pub fn index(self) -> usize {
        self as usize
    }

    pub fn other(self) -> Self {
        match self {
            SidebarSide::Left => SidebarSide::Right,
            SidebarSide::Right => SidebarSide::Left,
        }
    }
}

/// 菜单栏右侧的自绘窗口按钮。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WindowControl {
    Minimize,
    Maximize,
    Close,
}

impl WindowControl {
    pub const ALL: [WindowControl; 3] = [
        WindowControl::Minimize,
        WindowControl::Maximize,
        WindowControl::Close,
    ];

    pub fn index(self) -> usize {
        self as usize
    }
}

/// 窗口按钮的交互状态：最大化决定图标，悬停与按下决定底色。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WindowControlState {
    pub maximized: bool,
    pub hovered: Option<WindowControl>,
    pub pressed: Option<WindowControl>,
}

/// 外壳各区域在逻辑像素下的绝对矩形；所有区域互不重叠，且都落在 `content` 之内。
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ShellLayout {
    /// 调整区以内、外壳内容占据的矩形。
    pub content: Rect,
    pub menu_bar: Rect,
    pub toolbar: Rect,
    pub status_bar: Rect,
    pub left_sidebar: Rect,
    pub right_sidebar: Rect,
    pub left_handle: Rect,
    pub right_handle: Rect,
    pub viewport: Rect,
}

impl ShellLayout {
    pub fn sidebar(&self, side: SidebarSide) -> Rect {
        match side {
            SidebarSide::Left => self.left_sidebar,
            SidebarSide::Right => self.right_sidebar,
        }
    }

    pub fn handle(&self, side: SidebarSide) -> Rect {
        match side {
            SidebarSide::Left => self.left_handle,
            SidebarSide::Right => self.right_handle,
        }
    }

    pub fn window_button(&self, control: WindowControl) -> Rect {
        window_button_rect(self.menu_bar, control)
    }
}

/// 菜单栏右端的窗口按钮；三个按钮自左向右依次是最小化、最大化、关闭。
pub fn window_button_rect(menu_bar: Rect, control: WindowControl) -> Rect {
    let count = WindowControl::ALL.len() as f32;
    let width = WINDOW_BUTTON_WIDTH.min(menu_bar.width / count);
    let from_right = (WindowControl::ALL.len() - control.index()) as f32;
    Rect {
        x: menu_bar.x + menu_bar.width - from_right * width,
        y: menu_bar.y,
        width,
        height: menu_bar.height,
    }
}

/// 按请求宽度排布外壳；窗口过窄时两侧侧栏按比例压缩，`viewport` 始终位于两条手柄之间。
///
/// `border` 是窗口四周的调整区宽度，外壳内容从它之内开始，并且不会超过窗口的一半。
pub fn shell_layout(
    width: f32,
    height: f32,
    left_width: f32,
    right_width: f32,
    border: f32,
) -> ShellLayout {
    let width = width.max(0.0);
    let height = height.max(0.0);
    let border = border.max(0.0).min(width.min(height) * 0.5);
    let content = Rect::new(
        border,
        border,
        (width - 2.0 * border).max(0.0),
        (height - 2.0 * border).max(0.0),
    );
    let menu_bar_height = MENU_BAR_HEIGHT.min(content.height);
    let toolbar_height = TOOLBAR_HEIGHT.min(content.height - menu_bar_height);
    let status_bar_height =
        STATUS_BAR_HEIGHT.min(content.height - menu_bar_height - toolbar_height);
    let content_top = content.y + menu_bar_height + toolbar_height;
    let content_bottom = content.y + content.height - status_bar_height;
    let content_height = (content_bottom - content_top).max(0.0);
    let (left, right) = fit_sidebar_widths(content.width, left_width, right_width);

    let left_handle_width = SIDEBAR_HANDLE_WIDTH.min((content.width - left).max(0.0));
    let right_handle_width =
        SIDEBAR_HANDLE_WIDTH.min((content.width - right - left_handle_width).max(0.0));
    let viewport_x = content.x + left + left_handle_width;
    let viewport_width =
        (content.width - right - right_handle_width - left - left_handle_width).max(0.0);
    let right_handle_x = viewport_x + viewport_width;
    let right_sidebar_x = right_handle_x + right_handle_width;
    ShellLayout {
        content,
        menu_bar: Rect::new(content.x, content.y, content.width, menu_bar_height),
        toolbar: Rect::new(
            content.x,
            content.y + menu_bar_height,
            content.width,
            toolbar_height,
        ),
        status_bar: Rect::new(content.x, content_bottom, content.width, status_bar_height),
        left_sidebar: Rect::new(content.x, content_top, left, content_height),
        right_sidebar: Rect::new(right_sidebar_x, content_top, right, content_height),
        left_handle: Rect::new(
            content.x + left,
            content_top,
            left_handle_width,
            content_height,
        ),
        right_handle: Rect::new(
            right_handle_x,
            content_top,
            right_handle_width,
            content_height,
        ),
        viewport: Rect::new(viewport_x, content_top, viewport_width, content_height),
    }
}

/// 两侧侧栏可用的总宽度；`width` 是外壳内容的宽度。
pub fn sidebar_width_budget(width: f32) -> f32 {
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

struct SidebarRegions {
    panel: ControlId,
    handle: ControlId,
}

/// 外壳控件与当前布局。
pub struct Shell {
    layout: ShellLayout,
    sidebar_widths: [f32; 2],
    resizing_sidebar: Option<SidebarSide>,
    /// 窗口四周的调整区宽度（逻辑像素）；最大化时为 0，外壳内容铺满窗口。
    border: f32,
    frame: ControlId,
    menu_bar: ControlId,
    window_buttons: [ControlId; 3],
    toolbar: ControlId,
    status_bar: ControlId,
    sidebars: [SidebarRegions; 2],
    viewport: ControlId,
}

impl Shell {
    /// 在 `ui` 的根控件下声明外壳区域并完成首次布局；世界视口是携带 `viewport_pipeline` 的 Render 控件。
    pub fn new(ui: &mut Ui, viewport_pipeline: impl RenderPipeline + 'static) -> Self {
        let root = ui.root();
        let tree = ui.tree_mut();
        // 窗口边缘的调整区属于窗口框而不是内容，指针落在其中时不交给世界层。
        let frame = tree.add_control(root, None, true);
        tree.set_focusable(frame, false);
        let menu_bar = tree.add_control(root, None, true);
        let window_buttons = WindowControl::ALL.map(|_| tree.add_control(root, None, true));
        let toolbar = tree.add_control(root, None, true);
        let status_bar = tree.add_control(root, None, true);
        let sidebars = SidebarSide::ALL.map(|_| {
            let panel = tree.add_control(root, None, true);
            let handle = tree.add_control(root, None, true);
            SidebarRegions { panel, handle }
        });
        let viewport = tree.add_render_control(root, None, false, Box::new(viewport_pipeline));
        let mut shell = Self {
            layout: ShellLayout::default(),
            sidebar_widths: [SIDEBAR_DEFAULT_WIDTH; 2],
            resizing_sidebar: None,
            border: WINDOW_RESIZE_BORDER,
            frame,
            menu_bar,
            window_buttons,
            toolbar,
            status_bar,
            sidebars,
            viewport,
        };
        shell.relayout(ui);
        shell
    }

    pub fn relayout(&mut self, ui: &mut Ui) {
        let (width, height) = ui.logical_size();
        self.layout = shell_layout(
            width,
            height,
            self.sidebar_widths[SidebarSide::Left.index()],
            self.sidebar_widths[SidebarSide::Right.index()],
            self.border,
        );
        let layout = self.layout;
        let tree = ui.tree_mut();
        tree.set_bounds(self.frame, Some(Rect::new(0.0, 0.0, width, height)));
        tree.set_bounds(self.menu_bar, Some(layout.menu_bar));
        for control in WindowControl::ALL {
            tree.set_bounds(
                self.window_buttons[control.index()],
                Some(layout.window_button(control)),
            );
        }
        tree.set_bounds(self.toolbar, Some(layout.toolbar));
        tree.set_bounds(self.status_bar, Some(layout.status_bar));
        for side in SidebarSide::ALL {
            let regions = &self.sidebars[side.index()];
            tree.set_bounds(regions.panel, Some(layout.sidebar(side)));
            tree.set_bounds(regions.handle, Some(layout.handle(side)));
        }
        tree.set_bounds(self.viewport, Some(layout.viewport));
    }

    pub fn layout(&self) -> ShellLayout {
        self.layout
    }

    /// 窗口调整区宽度（逻辑像素）；为 0 时内容铺满窗口，不绘制窗口阴影。
    pub fn border(&self) -> f32 {
        self.border
    }

    pub fn set_border(&mut self, ui: &mut Ui, border: f32) {
        let border = border.max(0.0);
        if self.border == border {
            return;
        }
        self.border = border;
        self.relayout(ui);
    }

    pub fn menu_bar_control(&self) -> ControlId {
        self.menu_bar
    }

    pub fn toolbar_control(&self) -> ControlId {
        self.toolbar
    }

    pub fn status_bar_control(&self) -> ControlId {
        self.status_bar
    }

    pub fn sidebar_panel(&self, side: SidebarSide) -> ControlId {
        self.sidebars[side.index()].panel
    }

    pub fn sidebar_handle(&self, side: SidebarSide) -> ControlId {
        self.sidebars[side.index()].handle
    }

    pub fn window_button_control(&self, control: WindowControl) -> ControlId {
        self.window_buttons[control.index()]
    }

    pub fn viewport_control(&self) -> ControlId {
        self.viewport
    }

    /// 侧栏当前显示的宽度；窗口过窄时可能小于请求宽度。
    pub fn sidebar_width(&self, side: SidebarSide) -> f32 {
        self.layout.sidebar(side).width
    }

    /// 设置侧栏宽度；结果限制在最小宽度与「另一侧栏保持、世界视口保留最小宽度」之间。
    pub fn set_sidebar_width(&mut self, ui: &mut Ui, side: SidebarSide, width: f32) {
        let (window_width, _) = ui.logical_size();
        let other = self.layout.sidebar(side.other()).width;
        let budget = sidebar_width_budget((window_width - 2.0 * self.border).max(0.0));
        let maximum = (budget - other).max(0.0);
        let minimum = SIDEBAR_MIN_WIDTH.min(maximum);
        self.sidebar_widths[side.index()] = width.clamp(minimum, maximum);
        self.relayout(ui);
    }

    /// 逻辑坐标落在哪一侧的侧栏拖拽手柄上。
    pub fn sidebar_handle_at(&self, point: [f64; 2]) -> Option<SidebarSide> {
        SidebarSide::ALL
            .into_iter()
            .find(|side| self.layout.handle(*side).contains(point))
    }

    /// 逻辑坐标下的窗口按钮。
    pub fn window_control_at(&self, point: [f64; 2]) -> Option<WindowControl> {
        WindowControl::ALL
            .into_iter()
            .find(|control| self.layout.window_button(*control).contains(point))
    }

    pub fn resizing_sidebar(&self) -> Option<SidebarSide> {
        self.resizing_sidebar
    }

    pub fn set_resizing_sidebar(&mut self, side: Option<SidebarSide>) {
        self.resizing_sidebar = side;
    }

    /// 绘制边缘调整区里的窗口阴影，以及菜单栏、工具栏、状态栏、两侧侧栏与侧栏拖拽手柄。
    ///
    /// 阴影越靠近外壳内容越深，向窗口边缘逐层淡出；`border` 为 0 时整个窗口都是内容，不绘制阴影。
    pub fn draw_chrome(&self, ui: &mut Ui) {
        let layout = self.layout;
        self.draw_window_shadow(ui);
        for (control, rect, color) in [
            (self.menu_bar, layout.menu_bar, COLOR_MENU_BAR),
            (self.toolbar, layout.toolbar, COLOR_TOOLBAR),
            (self.status_bar, layout.status_bar, COLOR_STATUS_BAR),
        ] {
            ui.paint(control, |painter| {
                painter.rect(Rect::from_size(rect.width, rect.height), color);
            });
        }
        ui.paint(self.toolbar, |painter| {
            painter.rect(
                Rect::new(
                    0.0,
                    (layout.toolbar.height - 1.0).max(0.0),
                    layout.toolbar.width,
                    1.0,
                ),
                COLOR_DIVIDER,
            );
        });
        ui.paint(self.status_bar, |painter| {
            painter.rect(
                Rect::new(0.0, 0.0, layout.status_bar.width, 1.0),
                COLOR_DIVIDER,
            );
        });

        for side in SidebarSide::ALL {
            let panel = layout.sidebar(side);
            ui.paint(self.sidebar_panel(side), |painter| {
                painter.rect(Rect::from_size(panel.width, panel.height), COLOR_SIDEBAR);
            });
            let handle = layout.handle(side);
            let color = if self.resizing_sidebar == Some(side) {
                COLOR_HANDLE_ACTIVE
            } else {
                COLOR_HANDLE
            };
            ui.paint(self.sidebar_handle(side), |painter| {
                painter.rect(
                    Rect::new(
                        ((handle.width - 1.0) * 0.5).max(0.0),
                        0.0,
                        1.0,
                        handle.height,
                    ),
                    color,
                );
            });
        }
    }

    /// 在调整区绘制窗口阴影：阴影是内容向右下平移 [`SHADOW_OFFSET`] 后的硬矩形，
    /// 只画从内容右侧与下侧露出来的 L 形部分，避免盖住视口与其他内容。
    fn draw_window_shadow(&self, ui: &mut Ui) {
        if self.border <= 0.0 {
            return;
        }
        let content = self.layout.content;
        if content.width <= 0.0 || content.height <= 0.0 {
            return;
        }
        let color = [0.0, 0.0, 0.0, SHADOW_ALPHA];
        ui.paint(self.frame, |painter| {
            painter.rect(
                Rect::new(
                    content.x + content.width,
                    content.y + SHADOW_OFFSET,
                    SHADOW_OFFSET,
                    content.height,
                ),
                color,
            );
            painter.rect(
                Rect::new(
                    content.x + SHADOW_OFFSET,
                    content.y + content.height,
                    (content.width - SHADOW_OFFSET).max(0.0),
                    SHADOW_OFFSET,
                ),
                color,
            );
        });
    }

    /// 绘制菜单栏右端的窗口按钮；悬停与按下分别使用不同底色。
    pub fn draw_window_controls(&self, ui: &mut Ui, state: WindowControlState) {
        for control in WindowControl::ALL {
            self.draw_window_control(ui, control, state);
        }
    }

    fn draw_window_control(&self, ui: &mut Ui, control: WindowControl, state: WindowControlState) {
        let region = self.window_button_control(control);
        let Some(rect) = ui.bounds(region) else {
            return;
        };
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
        let center = [rect.width * 0.5, rect.height * 0.5];
        let highlighted = pressed || hovered;
        let glyph = match control {
            WindowControl::Close if highlighted => COLOR_CLOSE_GLYPH_ACTIVE,
            WindowControl::Close => COLOR_CLOSE_GLYPH,
            _ if highlighted => COLOR_WINDOW_GLYPH_ACTIVE,
            _ => COLOR_WINDOW_GLYPH,
        };
        ui.paint(region, |painter| {
            painter.rect(Rect::from_size(rect.width, rect.height), background);
            match control {
                WindowControl::Minimize => {
                    painter.rect(Rect::new(center[0] - 5.0, center[1], 10.0, 1.0), glyph)
                }
                WindowControl::Maximize if state.maximized => {
                    painter.rect_outline_at(center[0] - 5.0, center[1] - 5.0, 7.0, 7.0, glyph);
                    painter.rect_outline_at(center[0] - 1.5, center[1] - 1.5, 7.0, 7.0, glyph);
                }
                WindowControl::Maximize => {
                    painter.rect_outline_at(center[0] - 4.5, center[1] - 4.5, 9.0, 9.0, glyph);
                }
                WindowControl::Close => {
                    painter.line(
                        [center[0] - 4.5, center[1] - 4.5],
                        [center[0] + 4.5, center[1] + 4.5],
                        1.5,
                        glyph,
                    );
                    painter.line(
                        [center[0] - 4.5, center[1] + 4.5],
                        [center[0] + 4.5, center[1] - 4.5],
                        1.5,
                        glyph,
                    );
                }
            }
        });
    }
}

#[cfg(test)]
mod tests;
