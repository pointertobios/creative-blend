//! 菜单栏与从菜单栏展开的参数面板。
//!
//! 每个菜单项由标签、按钮与弹出面板组成；面板展开时按钮获得焦点，焦点离开菜单时面板自动收起。

use crate::{
    TEXT_FONT_SIZE,
    geometry::Rect,
    shell::{WindowControl, window_button_rect},
    tree::{Action, ControlId, Response},
    ui::Ui,
};

/// 菜单项标签左右的内边距；项之间没有间隙，文本宽度决定项宽。
const MENU_ITEM_PADDING: f32 = 10.0;
/// 第一个菜单项与菜单栏左端的距离。
const MENU_ITEM_LEFT: f32 = 10.0;
/// 菜单面板与菜单栏下沿的间距。
const MENU_PANEL_GAP: f32 = 2.0;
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

/// 一个菜单项：标签与可滚轮调整的行数。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MenuSpec {
    pub label: String,
    pub row_count: usize,
}

impl MenuSpec {
    pub fn new(label: impl Into<String>, row_count: usize) -> Self {
        Self {
            label: label.into(),
            row_count,
        }
    }
}

/// 菜单栏产生的输入；索引是菜单项在构造时的顺序。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MenuEvent {
    Toggle(usize),
    Row { menu: usize, row: usize },
}

struct Entry {
    label: String,
    scope: ControlId,
    button: ControlId,
    panel: ControlId,
    rows: Vec<ControlId>,
}

/// 菜单栏控件；面板的标题与行内容每次绘制时提供。
pub struct MenuBar {
    entries: Vec<Entry>,
}

impl MenuBar {
    /// 在 `ui` 的根控件下声明菜单项并注册「失焦即收起」，按 `menu_bar` 完成首次排布。
    pub fn new(ui: &mut Ui, specs: impl IntoIterator<Item = MenuSpec>, menu_bar: Rect) -> Self {
        let root = ui.root();
        let mut entries = Vec::new();
        for spec in specs {
            let scope = ui.tree_mut().add_control(root, None, false);
            let button = ui.tree_mut().add_control(scope, None, true);
            let panel = ui.tree_mut().add_control(scope, None, true);
            let rows = (0..spec.row_count)
                .map(|_| ui.tree_mut().add_control(panel, None, true))
                .collect();
            ui.on_focus_lose(scope, move |_| {
                Response::actions([Action::SetVisible {
                    control: panel,
                    visible: false,
                }])
            });
            ui.set_visible(panel, false);
            entries.push(Entry {
                label: spec.label,
                scope,
                button,
                panel,
                rows,
            });
        }
        let mut menu = Self { entries };
        menu.relayout(ui, menu_bar);
        menu
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn label(&self, menu: usize) -> Option<&str> {
        self.entries.get(menu).map(|entry| entry.label.as_str())
    }

    pub fn button(&self, menu: usize) -> Option<ControlId> {
        self.entries.get(menu).map(|entry| entry.button)
    }

    pub fn panel(&self, menu: usize) -> Option<ControlId> {
        self.entries.get(menu).map(|entry| entry.panel)
    }

    pub fn scope(&self, menu: usize) -> Option<ControlId> {
        self.entries.get(menu).map(|entry| entry.scope)
    }

    pub fn rows(&self, menu: usize) -> &[ControlId] {
        self.entries
            .get(menu)
            .map_or(&[], |entry| entry.rows.as_slice())
    }

    pub fn row(&self, menu: usize, row: usize) -> Option<ControlId> {
        self.entries.get(menu)?.rows.get(row).copied()
    }

    pub fn row_count(&self, menu: usize) -> usize {
        self.entries.get(menu).map_or(0, |entry| entry.rows.len())
    }

    /// 按当前字体重新测量标签宽度并排布按钮、面板与行。
    pub fn relayout(&mut self, ui: &mut Ui, menu_bar: Rect) {
        let widths: Vec<f32> = self
            .entries
            .iter()
            .map(|entry| {
                let text = entry.label.clone();
                (ui.measure_text(&text, TEXT_FONT_SIZE) + MENU_ITEM_PADDING * 2.0).ceil()
            })
            .collect();
        let (width, height) = ui.logical_size();
        for (index, entry) in self.entries.iter().enumerate() {
            let button = menu_button_rect(menu_bar, &widths, index);
            let panel = menu_panel_rect(menu_bar, &widths, width, height, index, entry.rows.len());
            ui.tree_mut().set_bounds(entry.button, Some(button));
            ui.tree_mut().set_bounds(entry.panel, Some(panel));
            for (row, region) in entry.rows.iter().enumerate() {
                let rect = menu_row_rect(&panel, row);
                ui.tree_mut().set_bounds(*region, Some(rect));
            }
        }
    }

    pub fn is_open(&self, ui: &Ui, menu: usize) -> bool {
        self.entries
            .get(menu)
            .is_some_and(|entry| ui.is_visible(entry.panel))
    }

    /// 展开或收起菜单；展开时把焦点移到菜单按钮，收起时若焦点在面板内则移回按钮。
    pub fn set_open(&mut self, ui: &mut Ui, menu: usize, open: bool) {
        let Some(entry) = self.entries.get(menu) else {
            return;
        };
        let (scope, button, panel) = (entry.scope, entry.button, entry.panel);
        if !open && ui.is_focused(panel) {
            ui.focus(button);
        }
        ui.set_visible(panel, open);
        if open && !ui.is_focused(scope) {
            ui.focus(button);
        }
    }

    pub fn close_all(&mut self, ui: &mut Ui) {
        for menu in 0..self.entries.len() {
            self.set_open(ui, menu, false);
        }
    }

    /// 菜单按钮的当前矩形；菜单尚未排布时为 `None`。
    pub fn button_rect(&self, ui: &Ui, menu: usize) -> Option<Rect> {
        ui.bounds(self.button(menu)?)
    }

    pub fn panel_rect(&self, ui: &Ui, menu: usize) -> Option<Rect> {
        ui.bounds(self.panel(menu)?)
    }

    pub fn row_rect(&self, ui: &Ui, menu: usize, row: usize) -> Option<Rect> {
        ui.bounds(self.row(menu, row)?)
    }

    /// 指针悬停的菜单项。
    pub fn hovered(&self, ui: &Ui) -> Option<usize> {
        self.entries
            .iter()
            .position(|entry| ui.is_hovered(entry.button))
    }

    pub fn button_contains(&self, ui: &Ui, point: [f64; 2]) -> bool {
        self.entries.iter().any(|entry| {
            ui.bounds(entry.button)
                .is_some_and(|rect| rect.contains(point))
        })
    }

    /// 取出并清空所有菜单按钮与面板行收到的输入。
    pub fn take_events(&mut self, ui: &mut Ui) -> Vec<(MenuEvent, crate::Event)> {
        let mut events = Vec::new();
        for (index, entry) in self.entries.iter().enumerate() {
            for event in ui.take_events(entry.button) {
                events.push((MenuEvent::Toggle(index), event));
            }
            for (row, region) in entry.rows.iter().enumerate() {
                for event in ui.take_events(*region) {
                    events.push((MenuEvent::Row { menu: index, row }, event));
                }
            }
        }
        events
    }

    /// 菜单栏项：平时只有标签文字，悬停、聚焦或展开时铺一层扁平高亮。
    pub fn draw_button(&self, ui: &mut Ui, menu: usize) {
        let Some(entry) = self.entries.get(menu) else {
            return;
        };
        let Some(rect) = ui.bounds(entry.button) else {
            return;
        };
        let highlighted =
            self.is_open(ui, menu) || ui.is_hovered(entry.button) || ui.is_focused(entry.button);
        let label = entry.label.clone();
        ui.paint(entry.button, |painter| {
            if highlighted {
                painter.rect(
                    Rect::from_size(rect.width, rect.height),
                    COLOR_CONTROL_FOCUSED,
                );
            }
            let text_y = ((rect.height - TEXT_FONT_SIZE * 1.25) * 0.5).max(0.0);
            painter.text(
                &label,
                [MENU_ITEM_PADDING, text_y],
                TEXT_FONT_SIZE,
                if highlighted { COLOR_VALUE } else { COLOR_TEXT },
            );
        });
    }

    /// 绘制展开的面板；`rows` 依次对应菜单的每一行 `(标签, 数值)`。
    pub fn draw_panel(&self, ui: &mut Ui, menu: usize, title: &str, rows: &[(&str, &str)]) {
        let Some(entry) = self.entries.get(menu) else {
            return;
        };
        if !self.is_open(ui, menu) {
            return;
        }
        let Some(panel) = ui.bounds(entry.panel) else {
            return;
        };
        ui.paint(entry.panel, |painter| {
            painter.rect(Rect::from_size(panel.width, panel.height), COLOR_PANEL);
            painter.rect_outline(panel.width, panel.height, COLOR_BORDER);
            painter.rect(Rect::new(0.0, 0.0, 2.0, panel.height), COLOR_ACCENT);
            painter.text(title, [9.0, 4.0], 10.0, COLOR_TEXT);
            painter.line(
                [8.0, MENU_HEADER_HEIGHT],
                [panel.width - 8.0, MENU_HEADER_HEIGHT],
                1.0,
                COLOR_BORDER,
            );
        });
        for (region, (label, value)) in entry.rows.iter().zip(rows) {
            self.draw_row(ui, *region, label, value);
        }
    }

    fn draw_row(&self, ui: &mut Ui, region: ControlId, label: &str, value: &str) {
        let Some(rect) = ui.bounds(region) else {
            return;
        };
        if rect.width <= 16.0 || rect.height < 14.0 {
            return;
        }
        let focused = ui.is_focused(region);
        ui.paint(region, |painter| {
            painter.rect(
                Rect::from_size(rect.width, rect.height),
                if focused {
                    COLOR_CONTROL_FOCUSED
                } else {
                    COLOR_CONTROL
                },
            );
            if focused {
                painter.rect(Rect::new(0.0, 0.0, 2.0, rect.height), COLOR_ACCENT);
            }
            let value_width = value.chars().count() as f32 * TEXT_FONT_SIZE * 0.62;
            if rect.width < value_width + 16.0 {
                return;
            }
            let text_y = ((rect.height - TEXT_FONT_SIZE * 1.25) * 0.5).max(0.0);
            painter.text(label, [8.0, text_y], TEXT_FONT_SIZE, COLOR_TEXT);
            painter.text(
                value,
                [rect.width - 8.0 - value_width, text_y],
                TEXT_FONT_SIZE,
                COLOR_VALUE,
            );
        });
    }
}

/// 菜单项宽度：标签实际排版宽度加左右内边距，项与项紧贴排列。
fn menu_button_rect(menu_bar: Rect, widths: &[f32], menu: usize) -> Rect {
    let mut x = menu_bar.x + MENU_ITEM_LEFT;
    for width in &widths[..menu.min(widths.len())] {
        x += width;
    }
    let buttons_left = window_button_rect(menu_bar, WindowControl::Minimize).x;
    Rect {
        x,
        y: menu_bar.y,
        width: widths
            .get(menu)
            .copied()
            .unwrap_or(0.0)
            .min((buttons_left - x).max(0.0)),
        height: menu_bar.height,
    }
}

/// 菜单面板从菜单栏下沿展开；`width`、`height` 是窗口的逻辑尺寸。
fn menu_panel_rect(
    menu_bar: Rect,
    widths: &[f32],
    width: f32,
    height: f32,
    menu: usize,
    row_count: usize,
) -> Rect {
    let button = menu_button_rect(menu_bar, widths, menu);
    let panel_width = MENU_PANEL_WIDTH.min((width - button.x).max(0.0));
    let content_height = if row_count == 0 {
        0.0
    } else {
        MENU_PANEL_PADDING * 2.0
            + row_count as f32 * MENU_ROW_HEIGHT
            + (row_count as f32 - 1.0) * MENU_ROW_GAP
    };
    let panel_height = (MENU_HEADER_HEIGHT + content_height).min(height);
    let preferred_y = menu_bar.y + menu_bar.height + MENU_PANEL_GAP;
    Rect {
        x: button.x,
        y: preferred_y.min((height - panel_height).max(0.0)),
        width: panel_width,
        height: panel_height,
    }
}

fn menu_row_rect(panel: &Rect, row: usize) -> Rect {
    Rect {
        x: panel.x + 6.0,
        y: panel.y
            + MENU_HEADER_HEIGHT
            + MENU_PANEL_PADDING
            + row as f32 * (MENU_ROW_HEIGHT + MENU_ROW_GAP),
        width: (panel.width - 12.0).max(0.0),
        height: MENU_ROW_HEIGHT,
    }
}

#[cfg(test)]
mod tests;
