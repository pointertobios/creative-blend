//! 屏幕空间 GUI 层：业务菜单与实体树。
//!
//! 控件树、事件传播、焦点、窗口外壳与通用菜单/树控件由 `cbl-uifw` 提供；
//! 本模块只描述界面里的业务内容：菜单项标签与参数行、实体树的行。
//!
//! 窗口外壳由顶部菜单栏与工具栏、底部状态栏、左右可调宽度的侧栏组成，中间区域是世界视口；
//! 世界视口是控件树中的 Render 控件，由调用方提供的渲染管线绘制。窗口边缘是缩放热区，
//! 外壳内容整体内缩，内容向右下投出硬阴影。
//! 工具栏左端是播放按钮，中间是编辑模式复选组；视口右上角的世界三向轴由光栅层绘制。
//!
//! 菜单栏同时是自绘标题栏：左端依次是摄像机与路径追踪参数菜单，
//! 空白处由应用拖动窗口，右端依次是最小化、最大化与关闭按钮。
//! 左侧栏显示世界实体树，行高亮与选中实体一致；有子实体的行可用行首箭头折叠或展开，
//! 超出的行不显示。

use cbl_uifw::{
    CheckGroup, ControlId, MenuBar, MenuEvent as BarMenuEvent, MenuSpec, Painter, RenderPipeline,
    Shell, TreeRow, TreeView, Ui,
};

use crate::edit_mode::EditMode;
use crate::profile::profile_scope;
use crate::world::EntityId;

pub use cbl_uifw::TEXT_FONT_SIZE;
pub use cbl_uifw::{
    Event as GuiInputEvent, Rect as GuiRect, SidebarSide, WINDOW_RESIZE_BORDER, WindowControl,
    WindowControlState,
};

mod edit_modes;
mod toolbar;

pub type GuiRegionId = ControlId;

const COLOR_STATUS_TEXT: [f32; 4] = [0.80, 0.86, 0.90, 1.0];

/// 菜单栏里可展开的参数菜单。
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

    pub(crate) fn from_index(index: usize) -> Option<Self> {
        Self::ALL.get(index).copied()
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
            GuiMenu::PathTracing => 5,
        }
    }
}

/// 参数菜单内控件产生的输入；`row` 是菜单内从 0 开始的行号。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MenuEvent {
    Toggle(GuiMenu),
    Row { menu: GuiMenu, row: usize },
}

/// 实体树的一行：缩进层级、名称、是否选中，以及能否折叠子树与当前是否已折叠。
pub(crate) struct EntityTreeRow<'a> {
    pub id: EntityId,
    pub name: &'a str,
    pub depth: u32,
    pub selected: bool,
    pub has_children: bool,
    pub collapsed: bool,
}

pub struct GuiLayer {
    ui: Ui,
    shell: Shell,
    menus: MenuBar,
    entity_tree: TreeView,
    edit_modes: CheckGroup,
    axis_rect: GuiRect,
    play_button_region: GuiRegionId,
}

#[cfg(test)]
struct TestRenderPipeline;

#[cfg(test)]
impl RenderPipeline for TestRenderPipeline {
    fn render(&mut self, _frame: &mut cbl_uifw::RenderFrame<'_>, _region: [u32; 4]) {}
}

impl GuiLayer {
    #[cfg(test)]
    pub fn new(width: u32, height: u32) -> Self {
        Self::with_scale_factor(width, height, 1.0)
    }

    #[cfg(test)]
    pub(crate) fn with_scale_factor(width: u32, height: u32, scale_factor: f64) -> Self {
        Self::with_painter(
            Painter::new(width, height, scale_factor),
            TestRenderPipeline,
        )
    }

    /// 用后台构建好的画笔与视口 Render 控件的渲染管线建立界面。
    pub(crate) fn with_painter(
        painter: Painter,
        viewport_pipeline: impl RenderPipeline + 'static,
    ) -> Self {
        let mut ui = profile_scope!("gui.init.ui", { Ui::with_painter(painter) });
        let shell = profile_scope!("gui.init.shell", { Shell::new(&mut ui, viewport_pipeline) });
        let play_button_region = ui.declare_region(GuiRect::ZERO, true);
        let menus = profile_scope!("gui.init.menus", {
            MenuBar::new(
                &mut ui,
                GuiMenu::ALL
                    .into_iter()
                    .map(|menu| MenuSpec::new(menu.label(), menu.row_count())),
                shell.layout().menu_bar,
            )
        });
        let entity_tree = profile_scope!("gui.init.entity_tree", {
            TreeView::new(&mut ui, shell.sidebar_panel(SidebarSide::Left), "Entities")
        });
        let mut edit_modes = profile_scope!("gui.init.edit_modes", {
            CheckGroup::new(&mut ui, shell.toolbar_control(), edit_modes::specs(), true)
        });
        edit_modes.select(Some(EditMode::Normal.index()));
        let mut layer = Self {
            ui,
            shell,
            menus,
            entity_tree,
            edit_modes,
            axis_rect: GuiRect::ZERO,
            play_button_region,
        };
        profile_scope!("gui.init.layout", { layer.update_layout() });
        layer
    }

    /// 声明一个屏幕空间区域。阻隔区域会接收指针事件并阻止事件传递给世界层。
    pub fn declare_region(&mut self, rect: GuiRect, blocks_events: bool) -> GuiRegionId {
        self.ui.declare_region(rect, blocks_events)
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
        self.ui.declare_child_region(parent, rect, blocks_events)
    }

    /// 更新已声明区域的位置、尺寸和事件阻隔行为。
    pub fn update_region(&mut self, id: GuiRegionId, rect: GuiRect, blocks_events: bool) -> bool {
        self.ui.update_region(id, rect, blocks_events)
    }

    /// 更新窗口尺寸并重排外壳、三向轴、菜单与实体树行。
    pub fn resize(&mut self, width: u32, height: u32) {
        self.ui.resize(width, height);
        self.update_layout();
    }

    pub(crate) fn set_scale_factor(&mut self, scale_factor: f64) {
        self.ui.set_scale_factor(scale_factor);
        self.update_layout();
    }

    fn update_layout(&mut self) {
        self.shell.relayout(&mut self.ui);
        let layout = self.shell.layout();
        self.menus.relayout(&mut self.ui, layout.menu_bar);
        self.entity_tree
            .relayout(&mut self.ui, layout.sidebar(SidebarSide::Left));
        self.edit_modes.layout_centered(
            &mut self.ui,
            layout.toolbar,
            edit_modes::BUTTON_SIZE,
            edit_modes::BUTTON_SIZE,
            edit_modes::BUTTON_GAP,
        );
        self.ui.tree_mut().set_bounds(
            self.play_button_region,
            Some(toolbar::play_button_rect(layout.toolbar)),
        );
        self.axis_rect = crate::world_axis::rect(layout.viewport);
    }

    /// 当前逻辑尺寸下的外壳布局。
    #[cfg(test)]
    pub(crate) fn shell(&self) -> cbl_uifw::ShellLayout {
        self.shell.layout()
    }

    /// 侧栏当前显示的宽度；窗口过窄时可能小于请求宽度。
    pub(crate) fn sidebar_width(&self, side: SidebarSide) -> f32 {
        self.shell.sidebar_width(side)
    }

    /// 设置侧栏宽度；结果限制在最小宽度与「另一侧栏保持、世界视口保留最小宽度」之间。
    pub(crate) fn set_sidebar_width(&mut self, side: SidebarSide, width: f32) {
        self.shell.set_sidebar_width(&mut self.ui, side, width);
        self.update_layout();
    }

    /// 逻辑坐标落在哪一侧的侧栏拖拽手柄上。
    pub(crate) fn sidebar_handle_at(&self, point: [f64; 2]) -> Option<SidebarSide> {
        self.shell.sidebar_handle_at(point)
    }

    pub(crate) fn set_resizing_sidebar(&mut self, side: Option<SidebarSide>) {
        self.shell.set_resizing_sidebar(side);
    }

    /// 世界视口的逻辑矩形，即 Render 控件在控件树中的矩形。
    pub(crate) fn viewport_rect(&self) -> GuiRect {
        self.ui
            .bounds(self.shell.viewport_control())
            .expect("视口控件排布后必有矩形")
    }

    /// 世界视口的物理像素矩形 `[x, y, width, height]`，宽高至少为 1。
    pub(crate) fn viewport_physical(&self) -> [u32; 4] {
        physical_rect(self.viewport_rect(), self.ui.scale_factor())
    }

    /// 世界三向轴在视口右上角的逻辑矩形。
    #[cfg(test)]
    pub(crate) fn world_axis_rect(&self) -> GuiRect {
        self.axis_rect
    }

    /// 世界三向轴的物理像素矩形 `[x, y, width, height]`，宽高至少为 1。
    pub(crate) fn world_axis_physical(&self) -> [u32; 4] {
        physical_rect(self.axis_rect, self.ui.scale_factor())
    }

    pub(crate) fn scale_factor(&self) -> f64 {
        self.ui.scale_factor()
    }

    /// 外壳内容（窗口调整区以内）的物理像素矩形 `[x, y, width, height]`，宽高至少为 1。
    ///
    /// 向外取整，让内容底色盖住逻辑边界，避免与调整区阴影之间留下透明缝隙。
    pub(crate) fn content_physical(&self) -> [u32; 4] {
        covering_physical_rect(self.shell.layout().content, self.ui.scale_factor())
    }

    /// 当前窗口调整区宽度（逻辑像素）；窗口最大化时为 0。
    pub(crate) fn border(&self) -> f32 {
        self.shell.border()
    }

    /// 设置窗口调整区宽度；为 0 时内容铺满窗口，例如窗口最大化时。
    pub(crate) fn set_border(&mut self, border: f32) {
        self.shell.set_border(&mut self.ui, border);
        self.update_layout();
    }

    pub(crate) fn logical_position(&self, position: [f64; 2]) -> [f64; 2] {
        self.ui.logical_position(position)
    }

    /// 将指针事件交给最上层命中的阻隔区域；返回 `true` 表示世界层不得处理该事件。
    pub fn route_event(&mut self, position: [f64; 2], event: GuiInputEvent) -> bool {
        self.ui.pointer_event(position, event)
    }

    /// 指针离开窗口后不再有任何控件处于悬停状态。
    pub(crate) fn clear_pointer(&mut self) {
        self.ui.clear_pointer();
    }

    /// 窗口失焦时取消焦点、悬停与指针捕获。
    pub(crate) fn cancel_interaction(&mut self) {
        self.ui.cancel_interaction();
    }

    /// 启用或禁用整个 GUI；禁用后不接收输入，并以统一的不透明度绘制。
    pub(crate) fn set_enabled(&mut self, enabled: bool) {
        self.ui.set_enabled(enabled);
    }

    pub fn is_enabled(&self) -> bool {
        self.ui.is_enabled()
    }

    pub fn route_keyboard_event(
        &mut self,
        key: winit::keyboard::KeyCode,
        state: winit::event::ElementState,
        modifiers: winit::keyboard::ModifiersState,
    ) -> bool {
        self.ui.key_event(key, state, modifiers)
    }

    pub(crate) fn play_button_contains(&self, position: [f64; 2]) -> bool {
        self.ui
            .bounds(self.play_button_region)
            .expect("play button has bounds")
            .contains(self.ui.logical_position(position))
    }

    pub(crate) fn take_play_button_events(&mut self) -> Vec<GuiInputEvent> {
        self.take_events(self.play_button_region)
    }

    /// 取出并清空工具栏编辑模式按钮产生的输入，索引即模式顺序。
    pub(crate) fn take_edit_mode_events(&mut self) -> Vec<EditMode> {
        edit_modes::take_events(self)
    }

    #[cfg(test)]
    pub(crate) fn edit_mode_button(&self, mode: EditMode) -> ControlId {
        self.edit_modes
            .button(mode.index())
            .expect("edit mode buttons are created for every mode")
    }

    pub fn focus_region(&mut self, region: GuiRegionId) -> bool {
        self.ui.focus(region)
    }

    pub fn clear_focus(&mut self) {
        self.ui.clear_focus();
    }

    /// 当前唯一获得焦点的控件路径，从最外层控件到具体控件。
    pub fn focused_path(&self) -> &[GuiRegionId] {
        self.ui.focused_path()
    }

    /// 显示或隐藏参数菜单；关闭时若焦点在菜单内，则将焦点留在菜单按钮。
    pub(crate) fn set_menu_open(&mut self, menu: GuiMenu, open: bool) {
        self.menus.set_open(&mut self.ui, menu.index(), open);
    }

    pub(crate) fn menu_open(&self, menu: GuiMenu) -> bool {
        self.menus.is_open(&self.ui, menu.index())
    }

    pub(crate) fn take_menu_events(&mut self) -> Vec<(MenuEvent, GuiInputEvent)> {
        let mut events = Vec::new();
        for (event, payload) in self.menus.take_events(&mut self.ui) {
            let event = match event {
                BarMenuEvent::Toggle(menu) => match GuiMenu::from_index(menu) {
                    Some(menu) => MenuEvent::Toggle(menu),
                    None => continue,
                },
                BarMenuEvent::Row { menu, row } => match GuiMenu::from_index(menu) {
                    Some(menu) => MenuEvent::Row { menu, row },
                    None => continue,
                },
            };
            events.push((event, payload));
        }
        events
    }

    /// 取出并清空菜单栏窗口按钮收到的输入。
    pub(crate) fn take_window_control_events(&mut self) -> Vec<(WindowControl, GuiInputEvent)> {
        let mut events = Vec::new();
        for control in WindowControl::ALL {
            let region = self.shell.window_button_control(control);
            for event in self.ui.take_events(region) {
                events.push((control, event));
            }
        }
        events
    }

    /// 逻辑坐标是否位于菜单栏上可拖动窗口的空白区（窗口按钮与菜单按钮之外）。
    pub(crate) fn window_drag_area_at(&self, point: [f64; 2]) -> bool {
        self.shell.layout().menu_bar.contains(point)
            && self.window_control_at(point).is_none()
            && !self.menus.button_contains(&self.ui, point)
    }

    /// 指针当前悬停的菜单栏项；指针不在任何菜单项上时为 `None`。
    pub(crate) fn hovered_menu_button(&self) -> Option<GuiMenu> {
        self.menus.hovered(&self.ui).and_then(GuiMenu::from_index)
    }

    /// 逻辑坐标下的窗口按钮。
    pub(crate) fn window_control_at(&self, point: [f64; 2]) -> Option<WindowControl> {
        self.shell.window_control_at(point)
    }

    /// 取出并清空指定区域收到的输入事件。
    pub fn take_events(&mut self, region: GuiRegionId) -> Vec<GuiInputEvent> {
        self.ui.take_events(region)
    }

    /// 界面控件树与画笔，供界面渲染器按控件树顺序绘制。
    pub(crate) fn ui_mut(&mut self) -> &mut Ui {
        &mut self.ui
    }

    /// 清空当前帧的图元。
    pub fn begin_frame(&mut self) {
        self.ui.begin_frame();
    }

    #[cfg(test)]
    pub(crate) fn vertices(&self) -> &[cbl_uifw::Vertex] {
        self.ui.vertices()
    }

    pub(crate) fn draw_world_render_fps(&mut self, fps: Option<f32>) {
        let text = fps.map_or_else(|| "-- fps".to_owned(), |fps| format!("{fps:.1} fps"));
        let status_bar = self.shell.status_bar_control();
        let Some(rect) = self.ui.bounds(status_bar) else {
            return;
        };
        let text_y = ((rect.height - TEXT_FONT_SIZE * 1.25) * 0.5).max(0.0);
        self.ui.paint(status_bar, |painter| {
            painter.text(&text, [10.0, text_y], TEXT_FONT_SIZE, COLOR_STATUS_TEXT);
        });
    }

    /// 绘制菜单栏、工具栏、状态栏、两侧侧栏与侧栏拖拽手柄。
    pub(crate) fn draw_shell(&mut self) {
        self.shell.draw_chrome(&mut self.ui);
    }

    pub(crate) fn draw_window_controls(&mut self, state: WindowControlState) {
        self.shell.draw_window_controls(&mut self.ui, state);
    }

    /// 绘制实体树标题与给定的行；行高亮与实体选中状态一致。
    pub(crate) fn draw_entity_tree(&mut self, rows: &[EntityTreeRow<'_>]) {
        let widget_rows: Vec<TreeRow<'_>> = rows
            .iter()
            .map(|row| TreeRow {
                label: row.name,
                depth: row.depth,
                selected: row.selected,
                has_children: row.has_children,
                collapsed: row.collapsed,
            })
            .collect();
        profile_scope!("gui.entity_tree", {
            self.entity_tree.draw(&mut self.ui, &widget_rows);
        });
    }

    /// 指针当前悬停的实体树行；指针不在任何可见行上时为 `None`。
    pub(crate) fn hovered_entity_tree_row(&self) -> Option<usize> {
        self.entity_tree.hovered_row(&self.ui)
    }

    /// 取出并清空实体树各行收到的输入，索引即行号。
    pub(crate) fn take_entity_tree_events(&mut self) -> Vec<(usize, GuiInputEvent)> {
        self.entity_tree.take_row_events(&mut self.ui)
    }

    /// 取出并清空实体树各行行首箭头收到的输入，索引即行号。
    pub(crate) fn take_entity_tree_toggle_events(&mut self) -> Vec<(usize, GuiInputEvent)> {
        self.entity_tree.take_toggle_events(&mut self.ui)
    }

    pub(crate) fn draw_play_button(&mut self) {
        toolbar::draw_play_button(self);
    }

    /// 绘制工具栏中间的编辑模式复选组。
    pub(crate) fn draw_edit_modes(&mut self) {
        edit_modes::draw(self);
    }

    /// 菜单栏项：平时只有标签文字，悬停、聚焦或展开时铺一层扁平高亮。
    pub(crate) fn draw_menu_button(&mut self, menu: GuiMenu) {
        self.menus.draw_button(&mut self.ui, menu.index());
    }

    /// 绘制已展开的参数菜单；`rows` 依次对应菜单的每一行 `(标签, 数值)`。
    pub(crate) fn draw_parameter_menu(
        &mut self,
        menu: GuiMenu,
        title: &str,
        rows: &[(&str, &str)],
    ) {
        self.menus
            .draw_panel(&mut self.ui, menu.index(), title, rows);
    }
}

/// 逻辑矩形换算成物理像素矩形；边缘先取整，宽高至少为 1。
fn physical_rect(rect: GuiRect, scale_factor: f64) -> [u32; 4] {
    let scale = scale_factor as f32;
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

/// 逻辑矩形向外取整成物理像素矩形，保证物理矩形完整覆盖逻辑边界，宽高至少为 1。
fn covering_physical_rect(rect: GuiRect, scale_factor: f64) -> [u32; 4] {
    let scale = scale_factor as f32;
    let x = (rect.x * scale).floor().max(0.0) as u32;
    let y = (rect.y * scale).floor().max(0.0) as u32;
    let right = ((rect.x + rect.width) * scale).ceil().max(0.0) as u32;
    let bottom = ((rect.y + rect.height) * scale).ceil().max(0.0) as u32;
    [
        x,
        y,
        right.saturating_sub(x).max(1),
        bottom.saturating_sub(y).max(1),
    ]
}

#[cfg(test)]
mod tests;
