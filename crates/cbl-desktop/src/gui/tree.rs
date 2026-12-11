//! 左栏的世界实体树：先序排列的实体行，缩进表示层级，选中实体高亮。

use super::layout::SidebarSide;
use super::style::TEXT_FONT_SIZE;
use super::{GuiInputEvent, GuiLayer, GuiRect, GuiRegionId};

const TREE_HEADER_HEIGHT: f32 = 26.0;
const TREE_ROW_HEIGHT: f32 = 20.0;
/// 每一级层级缩进的逻辑像素。
const TREE_INDENT: f32 = 12.0;
const TREE_PADDING: f32 = 8.0;
const COLOR_HEADER_TEXT: [f32; 4] = [0.62, 0.70, 0.75, 1.0];
const COLOR_ROW_TEXT: [f32; 4] = [0.82, 0.87, 0.90, 1.0];
const COLOR_ROW_SELECTED: [f32; 4] = [0.12, 0.32, 0.40, 1.0];
const COLOR_SELECTED_BAR: [f32; 4] = [0.20, 0.68, 0.82, 1.0];
const COLOR_SEPARATOR: [f32; 4] = [0.14, 0.18, 0.22, 1.0];

/// 实体树的一行：缩进层级、名称与是否选中。
pub(crate) struct EntityTreeRow<'a> {
    pub name: &'a str,
    pub depth: u32,
    pub selected: bool,
}

fn header_rect(sidebar: GuiRect) -> GuiRect {
    GuiRect {
        x: sidebar.x,
        y: sidebar.y,
        width: sidebar.width,
        height: TREE_HEADER_HEIGHT.min(sidebar.height),
    }
}

fn row_rect(sidebar: GuiRect, index: usize) -> GuiRect {
    GuiRect {
        x: sidebar.x,
        y: sidebar.y + TREE_HEADER_HEIGHT + index as f32 * TREE_ROW_HEIGHT,
        width: sidebar.width,
        height: TREE_ROW_HEIGHT,
    }
}

/// 侧栏高度内能完整显示的行数。
fn visible_row_count(sidebar: GuiRect) -> usize {
    ((sidebar.height - TREE_HEADER_HEIGHT) / TREE_ROW_HEIGHT)
        .floor()
        .max(0.0) as usize
}

impl GuiLayer {
    /// 为侧栏高度补齐行控件并更新它们的矩形；行的显隐由 [`Self::set_entity_tree_rows`] 决定。
    pub(super) fn update_entity_tree(&mut self, sidebar: GuiRect) {
        let panel = self.sidebar_regions[SidebarSide::Left.index()].panel;
        let needed = visible_row_count(sidebar);
        while self.entity_tree_rows.len() < needed {
            let index = self.entity_tree_rows.len();
            let region = self
                .ui
                .add_control(panel, Some(row_rect(sidebar, index)), true);
            self.ui.set_visible(region, false);
            self.entity_tree_rows.push(region);
        }
        for (index, region) in self.entity_tree_rows.iter().enumerate() {
            self.ui.set_bounds(*region, Some(row_rect(sidebar, index)));
        }
    }

    /// 设置实体树要显示的行数；超出侧栏高度的行不会显示，也不会接收输入。
    pub(crate) fn set_entity_tree_rows(&mut self, count: usize) {
        let capacity = visible_row_count(self.shell().sidebar(SidebarSide::Left));
        let visible_count = count.min(capacity);
        for index in 0..self.entity_tree_rows.len() {
            let region = self.entity_tree_rows[index];
            let visible = index < visible_count;
            if self.ui.is_visible(region) != visible {
                self.ui.set_visible(region, visible);
            }
        }
    }

    /// 绘制实体树标题与给定的行；行高亮与实体选中状态一致。
    pub(crate) fn draw_entity_tree(&mut self, rows: &[EntityTreeRow<'_>]) {
        let sidebar = self.shell().sidebar(SidebarSide::Left);
        let panel = self.sidebar_regions[SidebarSide::Left.index()].panel;
        self.set_entity_tree_rows(rows.len());

        let header = header_rect(sidebar);
        let header_text_y = ((header.height - TEXT_FONT_SIZE * 1.25) * 0.5).max(0.0);
        self.draw_text(
            panel,
            "Entities",
            [TREE_PADDING, header_text_y],
            TEXT_FONT_SIZE,
            COLOR_HEADER_TEXT,
        );
        self.draw_rect(
            panel,
            GuiRect {
                x: 0.0,
                y: (header.height - 1.0).max(0.0),
                width: header.width,
                height: 1.0,
            },
            COLOR_SEPARATOR,
        );

        for (index, row) in rows.iter().enumerate() {
            let Some(region) = self.entity_tree_rows.get(index).copied() else {
                break;
            };
            self.draw_entity_tree_row(region, row);
        }
    }

    fn draw_entity_tree_row(&mut self, region: GuiRegionId, row: &EntityTreeRow<'_>) {
        let rect = self.control_rect(region);
        if rect.width <= 0.0 || rect.height < 12.0 {
            return;
        }
        if row.selected {
            self.draw_rect(region, rect_from_size(rect), COLOR_ROW_SELECTED);
            self.draw_rect(
                region,
                GuiRect {
                    x: 0.0,
                    y: 0.0,
                    width: 2.0,
                    height: rect.height,
                },
                COLOR_SELECTED_BAR,
            );
        }
        let text_y = ((rect.height - TEXT_FONT_SIZE * 1.25) * 0.5).max(0.0);
        self.draw_text(
            region,
            row.name,
            [TREE_PADDING + row.depth as f32 * TREE_INDENT, text_y],
            TEXT_FONT_SIZE,
            COLOR_ROW_TEXT,
        );
    }

    /// 取出并清空实体树各行收到的输入，索引即行号。
    pub(crate) fn take_entity_tree_events(&mut self) -> Vec<(usize, GuiInputEvent)> {
        let mut events = Vec::new();
        for index in 0..self.entity_tree_rows.len() {
            let region = self.entity_tree_rows[index];
            for event in self.take_events(region) {
                events.push((index, event));
            }
        }
        events
    }
}

fn rect_from_size(rect: GuiRect) -> GuiRect {
    GuiRect {
        x: 0.0,
        y: 0.0,
        width: rect.width,
        height: rect.height,
    }
}

#[cfg(test)]
mod tests;
