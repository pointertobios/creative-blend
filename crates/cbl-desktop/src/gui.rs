//! 屏幕空间 GUI 层。
//!
//! UI 通过声明矩形区域和阻隔标记来路由指针输入，并可在区域内提交矩形、线段和三角形。
//! 非阻隔区域只绘制，不接收输入，事件继续交给世界层。
//!
//! 窗口外壳由顶部菜单栏与工具栏、底部状态栏、左右可调宽度的侧栏组成，中间区域是世界视口；
//! 三向轴悬浮在视口右上角，视口本身不阻隔事件。
//!
//! 菜单栏同时是自绘标题栏：空白处由应用拖动窗口，右端依次是最小化、最大化与关闭按钮。
//! 左侧栏显示世界实体树，行高亮与选中实体一致，先序列出全部实体，超出的行不显示。

use bytemuck::{Pod, Zeroable};
use cosmic_text::{
    Attrs, Buffer, Color as TextColor, Family, FontSystem, Metrics, Shaping, SwashCache, Wrap,
};
use glam::Vec3;
use wgpu::vertex_attr_array;

use crate::profile::profile_scope;
use crate::ui::{ControlId, UiAction, UiTree};
pub use crate::ui::{UiEvent as GuiInputEvent, UiRect as GuiRect};
pub(crate) use widgets::AllocationLayout;

mod font;
mod layout;
mod orientation_axis;
mod shell;
mod style;
mod tree;
mod widgets;

pub type GuiRegionId = ControlId;
pub(crate) use layout::SidebarSide;
pub(crate) use shell::WindowControlState;
pub(crate) use tree::EntityTreeRow;

/// 工具栏里可展开的参数菜单。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GuiMenu {
    Camera,
    PathTracing,
}

impl GuiMenu {
    pub(crate) const ALL: [GuiMenu; 2] = [GuiMenu::Camera, GuiMenu::PathTracing];

    pub(crate) fn index(self) -> usize {
        self as usize
    }

    pub(crate) fn label(self) -> &'static str {
        match self {
            GuiMenu::Camera => "Camera",
            GuiMenu::PathTracing => "Path Tracing",
        }
    }

    pub(crate) fn row_count(self) -> usize {
        match self {
            GuiMenu::Camera => 2,
            GuiMenu::PathTracing => 6,
        }
    }
}

/// 参数菜单内控件产生的输入；`row` 是菜单内从 0 开始的行号。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MenuEvent {
    Toggle(GuiMenu),
    Row { menu: GuiMenu, row: usize },
}

/// 菜单栏右侧的自绘窗口按钮。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WindowControl {
    Minimize,
    Maximize,
    Close,
}

impl WindowControl {
    pub(crate) const ALL: [WindowControl; 3] = [
        WindowControl::Minimize,
        WindowControl::Maximize,
        WindowControl::Close,
    ];

    pub(crate) fn index(self) -> usize {
        self as usize
    }
}

struct MenuRegions {
    scope: GuiRegionId,
    button: GuiRegionId,
    panel: GuiRegionId,
    rows: Vec<GuiRegionId>,
}

struct SidebarRegions {
    panel: GuiRegionId,
    handle: GuiRegionId,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct GuiVertex {
    position: [f32; 2],
    color: [f32; 4],
}

impl GuiVertex {
    pub const LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: size_of::<GuiVertex>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &vertex_attr_array![0 => Float32x2, 1 => Float32x4],
    };
}

pub struct GuiLayer {
    width: u32,
    height: u32,
    scale_factor: f64,
    ui: UiTree,
    menu_bar_region: GuiRegionId,
    window_buttons: [GuiRegionId; 3],
    toolbar_region: GuiRegionId,
    status_bar_region: GuiRegionId,
    sidebar_regions: [SidebarRegions; 2],
    sidebar_widths: [f32; 2],
    resizing_sidebar: Option<SidebarSide>,
    entity_tree_rows: Vec<GuiRegionId>,
    viewport_region: GuiRegionId,
    axis_region: GuiRegionId,
    play_button_region: GuiRegionId,
    menus: Vec<MenuRegions>,
    allocation_panel_region: GuiRegionId,
    allocation_device_count: usize,
    vertices: Vec<GuiVertex>,
    font_system: FontSystem,
    swash_cache: SwashCache,
    system_font_family: Option<String>,
}

impl GuiLayer {
    pub fn new(width: u32, height: u32) -> Self {
        Self::with_scale_factor(width, height, 1.0)
    }

    pub(crate) fn with_scale_factor(width: u32, height: u32, scale_factor: f64) -> Self {
        assert!(
            scale_factor.is_finite() && scale_factor > 0.0,
            "GUI 缩放因子必须是正有限数"
        );
        let font_system = FontSystem::new();
        let system_font_family = font::system_font_family(&font_system);
        let mut ui = UiTree::new();
        let root = ui.root();
        let menu_bar_region = ui.add_control(root, None, true);
        let window_buttons = WindowControl::ALL.map(|_| ui.add_control(root, None, true));
        let toolbar_region = ui.add_control(root, None, true);
        let status_bar_region = ui.add_control(root, None, true);
        let sidebar_regions = SidebarSide::ALL.map(|_| {
            let panel = ui.add_control(root, None, true);
            let handle = ui.add_control(root, None, true);
            SidebarRegions { panel, handle }
        });
        let viewport_region = ui.add_control(root, None, false);
        let axis_region = ui.add_control(viewport_region, None, false);
        let play_button_region = ui.add_control(root, None, true);
        let menus = GuiMenu::ALL
            .into_iter()
            .map(|menu| {
                let scope = ui.add_control(root, None, false);
                let button = ui.add_control(scope, None, true);
                let panel = ui.add_control(scope, None, true);
                let rows = (0..menu.row_count())
                    .map(|_| ui.add_control(panel, None, true))
                    .collect();
                ui.on_focus_lose(scope, move |_| {
                    vec![UiAction::SetVisible {
                        control: panel,
                        visible: false,
                    }]
                });
                ui.set_visible(panel, false);
                MenuRegions {
                    scope,
                    button,
                    panel,
                    rows,
                }
            })
            .collect();
        let allocation_panel_region = ui.add_control(root, None, true);
        ui.set_visible(allocation_panel_region, false);
        let mut layer = Self {
            width,
            height,
            scale_factor,
            ui,
            menu_bar_region,
            window_buttons,
            toolbar_region,
            status_bar_region,
            sidebar_regions,
            sidebar_widths: [layout::SIDEBAR_DEFAULT_WIDTH; 2],
            resizing_sidebar: None,
            entity_tree_rows: Vec::new(),
            viewport_region,
            axis_region,
            play_button_region,
            menus,
            allocation_panel_region,
            allocation_device_count: 2,
            vertices: Vec::new(),
            font_system,
            swash_cache: SwashCache::new(),
            system_font_family,
        };
        layer.update_layout();
        layer
    }

    /// 声明一个屏幕空间区域。阻隔区域会接收指针事件并阻止事件传递给世界层。
    pub fn declare_region(&mut self, rect: GuiRect, blocks_events: bool) -> GuiRegionId {
        let root = self.ui.root();
        self.ui.add_control(root, Some(rect), blocks_events)
    }

    /// 声明一个由已存在父区域拥有的控件区域。
    ///
    /// `parent` 不是此层级中的有效区域时会 panic。
    pub fn declare_child_region(
        &mut self,
        parent: GuiRegionId,
        rect: GuiRect,
        blocks_events: bool,
    ) -> GuiRegionId {
        self.ui.add_control(parent, Some(rect), blocks_events)
    }

    /// 更新已声明区域的位置、尺寸和事件阻隔行为。
    pub fn update_region(&mut self, id: GuiRegionId, rect: GuiRect, blocks_events: bool) -> bool {
        self.ui.set_bounds(id, Some(rect)) && self.ui.set_blocks_events(id, blocks_events)
    }

    /// 更新窗口尺寸并重排外壳、三向轴与菜单区域。
    pub fn resize(&mut self, width: u32, height: u32) {
        self.width = width;
        self.height = height;
        self.update_layout();
    }

    pub(crate) fn set_scale_factor(&mut self, scale_factor: f64) {
        assert!(
            scale_factor.is_finite() && scale_factor > 0.0,
            "GUI 缩放因子必须是正有限数"
        );
        self.scale_factor = scale_factor;
        self.update_layout();
    }

    fn update_layout(&mut self) {
        let (width, height) = logical_size(self.width, self.height, self.scale_factor);
        let shell = self.shell();
        self.ui
            .set_bounds(self.menu_bar_region, Some(shell.menu_bar));
        for control in WindowControl::ALL {
            self.ui.set_bounds(
                self.window_buttons[control.index()],
                Some(shell.window_button(control)),
            );
        }
        self.ui.set_bounds(self.toolbar_region, Some(shell.toolbar));
        self.ui
            .set_bounds(self.status_bar_region, Some(shell.status_bar));
        for side in SidebarSide::ALL {
            let regions = &self.sidebar_regions[side.index()];
            self.ui.set_bounds(regions.panel, Some(shell.sidebar(side)));
            self.ui.set_bounds(regions.handle, Some(shell.handle(side)));
        }
        self.update_entity_tree(shell.sidebar(SidebarSide::Left));
        self.ui
            .set_bounds(self.viewport_region, Some(shell.viewport));
        self.ui.set_bounds(
            self.axis_region,
            Some(orientation_axis::axis_rect(shell.viewport)),
        );
        self.ui.set_bounds(
            self.play_button_region,
            Some(widgets::play_button_rect(shell.toolbar)),
        );
        for menu in GuiMenu::ALL {
            let (button, panel, rows) = {
                let regions = &self.menus[menu.index()];
                (regions.button, regions.panel, regions.rows.clone())
            };
            self.ui.set_bounds(
                button,
                Some(widgets::menu_button_rect(shell.toolbar, width, menu)),
            );
            self.ui.set_bounds(
                panel,
                Some(widgets::menu_panel_rect(shell.toolbar, width, height, menu)),
            );
            for (row, region) in rows.into_iter().enumerate() {
                self.ui.set_bounds(
                    region,
                    Some(widgets::menu_row_rect(
                        shell.toolbar,
                        width,
                        height,
                        menu,
                        row,
                    )),
                );
            }
        }
        let allocation = widgets::allocation_layout(width, height, self.allocation_device_count);
        self.ui
            .set_bounds(self.allocation_panel_region, Some(allocation.panel));
    }

    /// 当前逻辑尺寸下的外壳布局。
    pub(crate) fn shell(&self) -> layout::ShellLayout {
        let (width, height) = self.logical_size();
        layout::shell_layout(
            width,
            height,
            self.sidebar_widths[SidebarSide::Left.index()],
            self.sidebar_widths[SidebarSide::Right.index()],
        )
    }

    /// 侧栏当前显示的宽度；窗口过窄时可能小于请求宽度。
    pub(crate) fn sidebar_width(&self, side: SidebarSide) -> f32 {
        self.shell().sidebar(side).width
    }

    /// 设置侧栏宽度；结果限制在最小宽度与「另一侧栏保持、世界视口保留最小宽度」之间。
    pub(crate) fn set_sidebar_width(&mut self, side: SidebarSide, width: f32) {
        let (window_width, _) = self.logical_size();
        let other = self.shell().sidebar(side.other()).width;
        let budget = layout::sidebar_width_budget(window_width);
        let maximum = (budget - other).max(0.0);
        let minimum = layout::SIDEBAR_MIN_WIDTH.min(maximum);
        self.sidebar_widths[side.index()] = width.clamp(minimum, maximum);
        self.update_layout();
    }

    /// 逻辑坐标落在哪一侧的侧栏拖拽手柄上。
    pub(crate) fn sidebar_handle_at(&self, point: [f64; 2]) -> Option<SidebarSide> {
        let shell = self.shell();
        SidebarSide::ALL
            .into_iter()
            .find(|side| shell.handle(*side).contains(point))
    }

    /// 拖动中的侧栏；`None` 时不强调任何手柄。
    pub(crate) fn set_resizing_sidebar(&mut self, side: Option<SidebarSide>) {
        self.resizing_sidebar = side;
    }

    /// 世界视口的逻辑矩形。
    pub(crate) fn viewport_rect(&self) -> GuiRect {
        self.control_rect(self.viewport_region)
    }

    /// 世界视口的物理像素矩形 `[x, y, width, height]`，宽高至少为 1。
    pub(crate) fn viewport_physical(&self) -> [u32; 4] {
        let rect = self.viewport_rect();
        let scale = self.scale_factor as f32;
        let x = (rect.x * scale).round().max(0.0) as u32;
        let y = (rect.y * scale).round().max(0.0) as u32;
        let right = ((rect.x + rect.width) * scale).round().max(0.0) as u32;
        let bottom = ((rect.y + rect.height) * scale).round().max(0.0) as u32;
        [
            x,
            y,
            right.saturating_sub(x).max(1),
            bottom.saturating_sub(y).max(1),
        ]
    }

    pub(crate) fn logical_position(&self, position: [f64; 2]) -> [f64; 2] {
        [
            position[0] / self.scale_factor,
            position[1] / self.scale_factor,
        ]
    }

    /// 将指针事件交给最上层命中的阻隔区域；返回 `true` 表示世界层不得处理该事件。
    ///
    /// 命中非阻隔区域或没有命中区域时返回 `false`，由调用方决定是否交给世界层。
    pub fn route_event(&mut self, position: [f64; 2], event: GuiInputEvent) -> bool {
        let position = self.logical_position(position);
        let event = match event {
            GuiInputEvent::CursorMoved { .. } => GuiInputEvent::CursorMoved { position },
            event => event,
        };
        self.ui.dispatch_pointer(position, event)
    }

    pub fn route_keyboard_event(
        &mut self,
        key: winit::keyboard::KeyCode,
        state: winit::event::ElementState,
    ) -> bool {
        self.ui
            .dispatch_focused(GuiInputEvent::KeyInput { key, state })
    }

    pub(crate) fn play_button_contains(&self, position: [f64; 2]) -> bool {
        self.ui
            .bounds(self.play_button_region)
            .expect("play button has bounds")
            .contains(self.logical_position(position))
    }

    pub(crate) fn take_play_button_events(&mut self) -> Vec<GuiInputEvent> {
        self.take_events(self.play_button_region)
    }

    pub fn focus_region(&mut self, region: GuiRegionId) -> bool {
        self.ui.focus(region)
    }

    pub fn clear_focus(&mut self) {
        self.ui.clear_focus();
    }

    pub fn control_tree(&self) -> &UiTree {
        &self.ui
    }

    pub fn control_tree_mut(&mut self) -> &mut UiTree {
        &mut self.ui
    }

    /// 当前唯一获得焦点的控件路径，从最外层控件到具体控件。
    pub fn focused_path(&self) -> &[GuiRegionId] {
        self.ui.focused_path()
    }

    /// 显示或隐藏参数菜单；关闭时若焦点在菜单内，则将焦点留在菜单按钮。
    pub(crate) fn set_menu_open(&mut self, menu: GuiMenu, open: bool) {
        let (scope, button, panel) = {
            let regions = &self.menus[menu.index()];
            (regions.scope, regions.button, regions.panel)
        };
        if !open && self.ui.focused_path().contains(&panel) {
            self.ui.focus(button);
        }
        self.ui.set_visible(panel, open);
        if open && !self.ui.focused_path().contains(&scope) {
            self.ui.focus(button);
        }
    }

    pub(crate) fn menu_open(&self, menu: GuiMenu) -> bool {
        self.ui.is_visible(self.menus[menu.index()].panel)
    }

    /// 当前逻辑尺寸（逻辑像素）。
    pub(crate) fn logical_size(&self) -> (f32, f32) {
        logical_size(self.width, self.height, self.scale_factor)
    }

    pub(crate) fn allocation_panel_open(&self) -> bool {
        self.ui.is_visible(self.allocation_panel_region)
    }

    pub(crate) fn set_allocation_panel_open(&mut self, open: bool) {
        self.ui.set_visible(self.allocation_panel_region, open);
    }

    pub(crate) fn set_allocation_device_count(&mut self, count: usize) {
        if self.allocation_device_count != count {
            self.allocation_device_count = count;
            self.update_layout();
        }
    }

    /// 设备分配子窗口的当前布局（逻辑像素，绝对坐标）。
    pub(crate) fn allocation_layout(&self, device_count: usize) -> AllocationLayout {
        let (width, height) = self.logical_size();
        widgets::allocation_layout(width, height, device_count)
    }

    pub(crate) fn take_menu_events(&mut self) -> Vec<(MenuEvent, GuiInputEvent)> {
        let mut events = Vec::new();
        for menu in GuiMenu::ALL {
            let (button, rows) = {
                let regions = &self.menus[menu.index()];
                (regions.button, regions.rows.clone())
            };
            for event in self.take_events(button) {
                events.push((MenuEvent::Toggle(menu), event));
            }
            for (row, region) in rows.into_iter().enumerate() {
                for event in self.take_events(region) {
                    events.push((MenuEvent::Row { menu, row }, event));
                }
            }
        }
        events
    }

    /// 取出并清空菜单栏窗口按钮收到的输入。
    pub(crate) fn take_window_control_events(&mut self) -> Vec<(WindowControl, GuiInputEvent)> {
        let mut events = Vec::new();
        for control in WindowControl::ALL {
            let region = self.window_buttons[control.index()];
            for event in self.take_events(region) {
                events.push((control, event));
            }
        }
        events
    }

    /// 逻辑坐标是否位于菜单栏上可拖动窗口的空白区（窗口按钮之外）。
    pub(crate) fn window_drag_area_at(&self, point: [f64; 2]) -> bool {
        let shell = self.shell();
        shell.menu_bar.contains(point) && self.window_control_at(point).is_none()
    }

    /// 逻辑坐标下的窗口按钮。
    pub(crate) fn window_control_at(&self, point: [f64; 2]) -> Option<WindowControl> {
        let shell = self.shell();
        WindowControl::ALL
            .into_iter()
            .find(|control| shell.window_button(*control).contains(point))
    }

    /// 取出并清空指定区域收到的输入事件。
    pub fn take_events(&mut self, region: GuiRegionId) -> Vec<GuiInputEvent> {
        self.ui.take_events(region)
    }

    /// 清空当前帧的图元。
    pub fn begin_frame(&mut self) {
        self.vertices.clear();
    }

    pub(crate) fn draw_world_render_fps(&mut self, fps: Option<f32>) {
        let text = fps.map_or_else(|| "-- fps".to_owned(), |fps| format!("{fps:.1} fps"));
        let rect = self.control_rect(self.status_bar_region);
        let text_y = ((rect.height - style::TEXT_FONT_SIZE * 1.25) * 0.5).max(0.0);
        self.draw_text(
            self.status_bar_region,
            &text,
            [10.0, text_y],
            style::TEXT_FONT_SIZE,
            shell::COLOR_STATUS_TEXT,
        );
    }

    fn control_rect(&self, control: GuiRegionId) -> GuiRect {
        self.ui.bounds(control).expect("GUI control has bounds")
    }
    /// 绘制一个填充矩形，坐标以区域左上角为原点。
    pub fn draw_rect(&mut self, region: GuiRegionId, rect: GuiRect, color: [f32; 4]) {
        let Some(region_rect) = self.ui.bounds(region) else {
            return;
        };
        let left = rect.x;
        let top = rect.y;
        let right = left + rect.width;
        let bottom = top + rect.height;
        self.push_triangle(
            region_rect,
            [left, top],
            [right, top],
            [right, bottom],
            color,
        );
        self.push_triangle(
            region_rect,
            [left, top],
            [right, bottom],
            [left, bottom],
            color,
        );
    }

    fn draw_rect_outline(&mut self, region: GuiRegionId, width: f32, height: f32, color: [f32; 4]) {
        self.draw_rect(
            region,
            GuiRect {
                x: 0.0,
                y: 0.0,
                width,
                height: 1.0,
            },
            color,
        );
        self.draw_rect(
            region,
            GuiRect {
                x: 0.0,
                y: (height - 1.0).max(0.0),
                width,
                height: 1.0,
            },
            color,
        );
        self.draw_rect(
            region,
            GuiRect {
                x: 0.0,
                y: 0.0,
                width: 1.0,
                height,
            },
            color,
        );
        self.draw_rect(
            region,
            GuiRect {
                x: (width - 1.0).max(0.0),
                y: 0.0,
                width: 1.0,
                height,
            },
            color,
        );
    }

    /// 绘制一个粗线段，坐标以区域左上角为原点。
    pub fn draw_line(
        &mut self,
        region: GuiRegionId,
        start: [f32; 2],
        end: [f32; 2],
        width: f32,
        color: [f32; 4],
    ) {
        let Some(region_rect) = self.ui.bounds(region) else {
            return;
        };
        let direction = Vec3::new(end[0] - start[0], end[1] - start[1], 0.0);
        let length = direction.length();
        if length == 0.0 || width <= 0.0 {
            return;
        }
        let normal = Vec3::new(-direction.y, direction.x, 0.0) * (width * 0.5 / length);
        let a = [start[0] + normal.x, start[1] + normal.y];
        let b = [start[0] - normal.x, start[1] - normal.y];
        let c = [end[0] + normal.x, end[1] + normal.y];
        let d = [end[0] - normal.x, end[1] - normal.y];
        self.push_triangle(region_rect, a, b, c, color);
        self.push_triangle(region_rect, c, b, d, color);
    }

    /// 绘制一个实心三角形，坐标以区域左上角为原点。
    pub fn draw_triangle(
        &mut self,
        region: GuiRegionId,
        a: [f32; 2],
        b: [f32; 2],
        c: [f32; 2],
        color: [f32; 4],
    ) {
        let Some(region_rect) = self.ui.bounds(region) else {
            return;
        };
        self.push_triangle(region_rect, a, b, c, color);
    }

    pub(crate) fn vertices(&self) -> &[GuiVertex] {
        &self.vertices
    }

    fn draw_disc(&mut self, region: GuiRegionId, center: [f32; 2], radius: f32, color: [f32; 4]) {
        let Some(region_rect) = self.ui.bounds(region) else {
            return;
        };
        for segment in 0..12 {
            let start = std::f32::consts::TAU * segment as f32 / 12.0;
            let end = std::f32::consts::TAU * (segment + 1) as f32 / 12.0;
            self.push_triangle(
                region_rect,
                center,
                [
                    center[0] + start.cos() * radius,
                    center[1] + start.sin() * radius,
                ],
                [
                    center[0] + end.cos() * radius,
                    center[1] + end.sin() * radius,
                ],
                color,
            );
        }
    }

    fn draw_text(
        &mut self,
        region: GuiRegionId,
        text: &str,
        origin: [f32; 2],
        font_size: f32,
        color: [f32; 4],
    ) {
        let Some(region_rect) = self.ui.bounds(region) else {
            return;
        };
        let buffer_width = (region_rect.width - origin[0]).max(0.0);
        let buffer_height = (region_rect.height - origin[1]).max(0.0);
        if text.is_empty() || buffer_width <= 0.0 || buffer_height <= 0.0 {
            return;
        }

        profile_scope!("gui.text");
        let scale = self.scale_factor as f32;
        let metrics = Metrics::new(font_size * scale, font_size * 1.3 * scale);
        let mut buffer = Buffer::new(&mut self.font_system, metrics);
        buffer.set_size(Some(buffer_width * scale), Some(buffer_height * scale));
        buffer.set_wrap(Wrap::None);
        let attrs = match self.system_font_family.as_deref() {
            Some(family) => Attrs::new().family(Family::Name(family)),
            None => Attrs::new().family(Family::SansSerif),
        };
        buffer.set_text(text, &attrs, Shaping::Advanced, None);

        let [red, green, blue, alpha] = color.map(|component| (component * 255.0) as u8);
        let mut pixels = Vec::new();
        buffer.draw(
            &mut self.font_system,
            &mut self.swash_cache,
            TextColor::rgba(red, green, blue, alpha),
            |x, y, width, height, glyph_color| {
                let [r, g, b, a] = glyph_color.as_rgba();
                pixels.push((
                    x,
                    y,
                    width,
                    height,
                    [
                        r as f32 / 255.0,
                        g as f32 / 255.0,
                        b as f32 / 255.0,
                        a as f32 / 255.0,
                    ],
                ));
            },
        );

        for (x, y, width, height, glyph_color) in pixels {
            let left = (origin[0] + x as f32 / scale).max(origin[0]);
            let top = (origin[1] + y as f32 / scale).max(origin[1]);
            let right = (origin[0] + (x as f32 + width as f32) / scale).min(region_rect.width);
            let bottom = (origin[1] + (y as f32 + height as f32) / scale).min(region_rect.height);
            if right > left && bottom > top {
                self.draw_rect(
                    region,
                    GuiRect {
                        x: left,
                        y: top,
                        width: right - left,
                        height: bottom - top,
                    },
                    glyph_color,
                );
            }
        }
    }

    fn push_triangle(
        &mut self,
        region: GuiRect,
        a: [f32; 2],
        b: [f32; 2],
        c: [f32; 2],
        color: [f32; 4],
    ) {
        self.push_vertex(region, a, color);
        self.push_vertex(region, b, color);
        self.push_vertex(region, c, color);
    }

    fn push_vertex(&mut self, region: GuiRect, local: [f32; 2], color: [f32; 4]) {
        if self.width == 0 || self.height == 0 {
            return;
        }
        let x = (region.x + local[0]) * self.scale_factor as f32;
        let y = (region.y + local[1]) * self.scale_factor as f32;
        self.vertices.push(GuiVertex {
            position: [
                2.0 * x / self.width as f32 - 1.0,
                1.0 - 2.0 * y / self.height as f32,
            ],
            color,
        });
    }
}

fn logical_size(width: u32, height: u32, scale_factor: f64) -> (f32, f32) {
    (
        (width as f64 / scale_factor) as f32,
        (height as f64 / scale_factor) as f32,
    )
}

#[cfg(test)]
mod tests;
