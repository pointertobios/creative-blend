//! 树形列表：按展开状态显示的行，缩进与导引线表示层级，行首箭头折叠或展开子树。

use crate::{TEXT_FONT_SIZE, event::Event, geometry::Rect, tree::ControlId, ui::Ui};

const HEADER_HEIGHT: f32 = 30.0;
const ROW_HEIGHT: f32 = 22.0;
/// 每一级层级缩进的逻辑像素。
const INDENT: f32 = 14.0;
const PADDING: f32 = 10.0;
/// 行首箭头区域的边长，有子实体的行可点击它折叠或展开。
const TOGGLE_SIZE: f32 = 14.0;
/// 箭头区域之后的名称文字起始偏移。
const LABEL_OFFSET: f32 = 16.0;
const CHEVRON_SIZE: f32 = 10.0;
const COLOR_HEADER_TEXT: [f32; 4] = [0.56, 0.64, 0.69, 1.0];
const COLOR_ROW_TEXT: [f32; 4] = [0.78, 0.84, 0.87, 1.0];
const COLOR_ROW_TEXT_HOVER: [f32; 4] = [0.90, 0.94, 0.96, 1.0];
const COLOR_ROW_TEXT_SELECTED: [f32; 4] = [0.97, 0.99, 1.0, 1.0];
const COLOR_ROW_HOVER: [f32; 4] = [0.10, 0.13, 0.16, 1.0];
const COLOR_ROW_SELECTED: [f32; 4] = [0.10, 0.28, 0.35, 1.0];
const COLOR_SELECTED_BAR: [f32; 4] = [0.20, 0.68, 0.82, 1.0];
const COLOR_SEPARATOR: [f32; 4] = [0.14, 0.18, 0.22, 1.0];
const COLOR_INDENT_GUIDE: [f32; 4] = [0.16, 0.20, 0.24, 1.0];
const COLOR_CHEVRON: [f32; 4] = [0.45, 0.53, 0.58, 1.0];

/// 树形列表的一行：缩进层级、标签、是否选中，以及能否折叠子树与当前是否已折叠。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TreeRow<'a> {
    pub label: &'a str,
    pub depth: u32,
    pub selected: bool,
    pub has_children: bool,
    pub collapsed: bool,
}

struct RowControls {
    region: ControlId,
    toggle: ControlId,
}

/// 树形列表控件；行内容每次绘制时提供。
pub struct TreeView {
    panel: ControlId,
    title: String,
    rows: Vec<RowControls>,
}

impl TreeView {
    /// 在 `panel` 下声明行控件；行的显示数量由 [`Self::draw`] 与面板高度决定。
    pub fn new(ui: &mut Ui, panel: ControlId, title: impl Into<String>) -> Self {
        let title = title.into();
        let mut view = Self {
            panel,
            title,
            rows: Vec::new(),
        };
        if let Some(panel_rect) = ui.bounds(panel) {
            view.relayout(ui, panel_rect);
        }
        view
    }

    pub fn title(&self) -> &str {
        &self.title
    }

    pub fn row(&self, index: usize) -> Option<ControlId> {
        self.rows.get(index).map(|row| row.region)
    }

    pub fn toggle(&self, index: usize) -> Option<ControlId> {
        self.rows.get(index).map(|row| row.toggle)
    }

    /// 已声明的行控件数量；不超过面板高度能容纳的行数。
    pub fn row_count(&self) -> usize {
        self.rows.len()
    }

    /// 侧栏高度内能完整显示的行数。
    pub fn capacity(panel: Rect) -> usize {
        ((panel.height - HEADER_HEIGHT) / ROW_HEIGHT)
            .floor()
            .max(0.0) as usize
    }

    pub fn header_rect(panel: Rect) -> Rect {
        Rect::new(
            panel.x,
            panel.y,
            panel.width,
            HEADER_HEIGHT.min(panel.height),
        )
    }

    /// 为面板高度补齐行控件并更新它们的矩形；行的显隐由 [`Self::draw`] 决定。
    pub fn relayout(&mut self, ui: &mut Ui, panel: Rect) {
        let needed = Self::capacity(panel);
        while self.rows.len() < needed {
            let index = self.rows.len();
            let region =
                ui.tree_mut()
                    .add_control(self.panel, Some(Self::row_rect(panel, index)), true);
            let toggle = ui.tree_mut().add_control(region, None, true);
            ui.set_visible(region, false);
            ui.set_visible(toggle, false);
            self.rows.push(RowControls { region, toggle });
        }
        for (index, row) in self.rows.iter().enumerate() {
            ui.tree_mut()
                .set_bounds(row.region, Some(Self::row_rect(panel, index)));
        }
    }

    fn row_rect(panel: Rect, index: usize) -> Rect {
        Rect::new(
            panel.x,
            panel.y + HEADER_HEIGHT + index as f32 * ROW_HEIGHT,
            panel.width,
            ROW_HEIGHT,
        )
    }

    /// 行内层级原点：标签与箭头都从这里按缩进向右排布。
    fn depth_origin(depth: u32) -> f32 {
        PADDING + depth as f32 * INDENT
    }

    fn toggle_rect(row: Rect, depth: u32) -> Rect {
        Rect::new(
            row.x + Self::depth_origin(depth),
            row.y + ((row.height - TOGGLE_SIZE) * 0.5).max(0.0),
            TOGGLE_SIZE,
            TOGGLE_SIZE,
        )
    }

    /// 只显示前 `count` 行；超出面板高度的行既不可见也不接收输入。
    pub fn set_row_count(&mut self, ui: &mut Ui, count: usize) {
        let capacity = ui
            .bounds(self.panel)
            .map_or(self.rows.len(), Self::capacity);
        let visible_count = count.min(capacity).min(self.rows.len());
        for (index, row) in self.rows.iter().enumerate() {
            ui.set_visible(row.region, index < visible_count);
            if index >= visible_count {
                ui.set_visible(row.toggle, false);
            }
        }
    }

    /// 绘制标题与给定的行；行高亮与选中状态一致。
    pub fn draw(&mut self, ui: &mut Ui, rows: &[TreeRow<'_>]) {
        self.set_row_count(ui, rows.len());
        let capacity = ui
            .bounds(self.panel)
            .map_or(self.rows.len(), Self::capacity);
        let visible_count = rows.len().min(capacity);
        for (index, row) in rows.iter().take(visible_count).enumerate() {
            let Some(controls) = self.rows.get(index) else {
                break;
            };
            let Some(rect) = ui.bounds(controls.region) else {
                continue;
            };
            ui.tree_mut()
                .set_bounds(controls.toggle, Some(Self::toggle_rect(rect, row.depth)));
            ui.set_visible(controls.toggle, row.has_children);
            let hovered = !row.selected && ui.is_hovered(controls.region);
            self.draw_row(ui, controls.region, controls.toggle, *row, hovered);
        }

        let Some(panel_rect) = ui.bounds(self.panel) else {
            return;
        };
        let header = Self::header_rect(panel_rect);
        let title = self.title.clone();
        ui.paint(self.panel, |painter| {
            let text_y = ((header.height - TEXT_FONT_SIZE * 1.25) * 0.5).max(0.0);
            painter.text(&title, [PADDING, text_y], TEXT_FONT_SIZE, COLOR_HEADER_TEXT);
            painter.rect(
                Rect::new(0.0, (header.height - 1.0).max(0.0), panel_rect.width, 1.0),
                COLOR_SEPARATOR,
            );
        });
    }

    fn draw_row(
        &self,
        ui: &mut Ui,
        region: ControlId,
        toggle: ControlId,
        row: TreeRow<'_>,
        hovered: bool,
    ) {
        let Some(rect) = ui.bounds(region) else {
            return;
        };
        if rect.width <= 0.0 || rect.height < 12.0 {
            return;
        }
        let toggle_color = if row.selected || hovered {
            COLOR_SELECTED_BAR
        } else {
            COLOR_CHEVRON
        };
        ui.paint(region, |painter| {
            if row.selected {
                painter.rect(Rect::from_size(rect.width, rect.height), COLOR_ROW_SELECTED);
                painter.rect(Rect::new(0.0, 0.0, 2.0, rect.height), COLOR_SELECTED_BAR);
            } else if hovered {
                painter.rect(Rect::from_size(rect.width, rect.height), COLOR_ROW_HOVER);
            }

            for level in 0..row.depth {
                let x = Self::depth_origin(level) + TOGGLE_SIZE * 0.5;
                painter.line([x, 0.0], [x, rect.height], 1.0, COLOR_INDENT_GUIDE);
            }

            let text_color = if row.selected {
                COLOR_ROW_TEXT_SELECTED
            } else if hovered {
                COLOR_ROW_TEXT_HOVER
            } else {
                COLOR_ROW_TEXT
            };
            let text_y = ((rect.height - TEXT_FONT_SIZE * 1.25) * 0.5).max(0.0);
            painter.text(
                row.label,
                [Self::depth_origin(row.depth) + LABEL_OFFSET, text_y],
                TEXT_FONT_SIZE,
                text_color,
            );
        });
        ui.paint(toggle, |painter| {
            draw_chevron(
                painter,
                [TOGGLE_SIZE * 0.5, TOGGLE_SIZE * 0.5],
                row.collapsed,
                toggle_color,
            );
        });
    }

    /// 指针当前悬停的行；指针不在任何可见行上时为 `None`。
    pub fn hovered_row(&self, ui: &Ui) -> Option<usize> {
        self.rows
            .iter()
            .position(|row| ui.is_visible(row.region) && ui.is_hovered(row.region))
    }

    /// 取出并清空各行收到的输入，索引即行号。
    pub fn take_row_events(&mut self, ui: &mut Ui) -> Vec<(usize, Event)> {
        take_row_events(ui, &self.rows, |row| row.region)
    }

    /// 取出并清空各行行首箭头收到的输入，索引即行号。
    pub fn take_toggle_events(&mut self, ui: &mut Ui) -> Vec<(usize, Event)> {
        take_row_events(ui, &self.rows, |row| row.toggle)
    }
}

fn take_row_events(
    ui: &mut Ui,
    rows: &[RowControls],
    region: impl Fn(&RowControls) -> ControlId,
) -> Vec<(usize, Event)> {
    let mut events = Vec::new();
    for (index, row) in rows.iter().enumerate() {
        for event in ui.take_events(region(row)) {
            events.push((index, event));
        }
    }
    events
}

/// 展开时箭头朝下，折叠时朝右。
fn draw_chevron(painter: &mut crate::Painter, center: [f32; 2], collapsed: bool, color: [f32; 4]) {
    let half = CHEVRON_SIZE * 0.5;
    if collapsed {
        painter.triangle(
            [center[0] - half * 0.5, center[1] - half],
            [center[0] - half * 0.5, center[1] + half],
            [center[0] + half * 0.5, center[1]],
            color,
        );
    } else {
        painter.triangle(
            [center[0] - half, center[1] - half * 0.5],
            [center[0] + half, center[1] - half * 0.5],
            [center[0], center[1] + half * 0.5],
            color,
        );
    }
}

#[cfg(test)]
mod tests;
