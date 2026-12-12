//! 可切换的复选按钮与复选组。
//!
//! 复选按钮是可聚焦的阻断控件：鼠标在按钮内按下并在按钮内松开，或获得焦点后按空格/回车，
//! 都会切换选中状态。按钮内容可以是图标、文字，或左侧图标加右侧文字。
//!
//! 复选组按顺序容纳若干按钮。独占组始终最多有一个选中项，点击已选中的按钮不会取消选中；
//! 非独占组允许多个选中项。组本身不参与焦点，焦点和事件都落在各按钮上。

use winit::{event::ElementState, keyboard::KeyCode};

use crate::{TEXT_FONT_SIZE, event::Event, geometry::Rect, paint::Icon, tree::ControlId, ui::Ui};

const COLOR_BACKGROUND: [f32; 4] = [0.0, 0.0, 0.0, 0.0];
const COLOR_HOVER: [f32; 4] = [0.10, 0.13, 0.16, 1.0];
const COLOR_PRESSED: [f32; 4] = [0.14, 0.18, 0.22, 1.0];
const COLOR_CHECKED: [f32; 4] = [0.10, 0.28, 0.35, 1.0];
const COLOR_CHECKED_BORDER: [f32; 4] = [0.20, 0.68, 0.82, 0.85];
const COLOR_FOCUS: [f32; 4] = [0.34, 0.78, 0.90, 1.0];
const COLOR_FOREGROUND: [f32; 4] = [0.62, 0.70, 0.75, 1.0];
const COLOR_FOREGROUND_ACTIVE: [f32; 4] = [0.94, 0.97, 0.98, 1.0];
const COLOR_FOREGROUND_DISABLED: [f32; 4] = [0.42, 0.47, 0.50, 1.0];

/// 图标占按钮短边的比例。
const ICON_RATIO: f32 = 0.55;
/// 左侧图标与右侧文字之间的间距。
const ICON_TEXT_GAP: f32 = 5.0;

/// 复选按钮的内容：图标、文字，或两者。
#[derive(Clone, Debug, Default)]
pub struct CheckButtonSpec {
    pub icon: Option<Icon>,
    pub label: Option<String>,
}

impl CheckButtonSpec {
    pub fn icon(icon: Icon) -> Self {
        Self {
            icon: Some(icon),
            label: None,
        }
    }

    pub fn label(label: impl Into<String>) -> Self {
        Self {
            icon: None,
            label: Some(label.into()),
        }
    }

    pub fn icon_and_label(icon: Icon, label: impl Into<String>) -> Self {
        Self {
            icon: Some(icon),
            label: Some(label.into()),
        }
    }
}

/// 一个可切换选中状态的按钮。
pub struct CheckButton {
    region: ControlId,
    spec: CheckButtonSpec,
    checked: bool,
    pressed: bool,
    key_pressed: bool,
}

impl CheckButton {
    pub fn new(ui: &mut Ui, parent: ControlId, rect: Rect, spec: CheckButtonSpec) -> Self {
        let region = ui.tree_mut().add_control(parent, Some(rect), true);
        Self {
            region,
            spec,
            checked: false,
            pressed: false,
            key_pressed: false,
        }
    }

    pub fn region(&self) -> ControlId {
        self.region
    }

    pub fn checked(&self) -> bool {
        self.checked
    }

    pub fn set_checked(&mut self, checked: bool) -> bool {
        if self.checked == checked {
            return false;
        }
        self.checked = checked;
        true
    }

    /// 处理按钮收到的输入；被鼠标或键盘激活时切换选中状态并返回 `true`。
    ///
    /// 按下后移出按钮再松开不会激活；失去焦点会清除尚未完成的按下状态。
    pub fn take_activation(&mut self, ui: &mut Ui) -> bool {
        if !ui.is_focused(self.region) {
            self.pressed = false;
            self.key_pressed = false;
        }
        let mut activated = false;
        for event in ui.take_events(self.region) {
            match event {
                Event::PointerButton {
                    button: winit::event::MouseButton::Left,
                    state: ElementState::Pressed,
                } => {
                    self.pressed = true;
                    ui.tree_mut().capture_pointer(Some(self.region));
                }
                Event::PointerButton {
                    button: winit::event::MouseButton::Left,
                    state: ElementState::Released,
                } => {
                    if self.pressed && ui.is_hovered(self.region) {
                        activated = true;
                    }
                    self.pressed = false;
                }
                Event::Key {
                    key: KeyCode::Space | KeyCode::Enter | KeyCode::NumpadEnter,
                    state: ElementState::Pressed,
                    ..
                } => {
                    if !self.key_pressed {
                        self.key_pressed = true;
                        activated = true;
                    }
                }
                Event::Key {
                    key: KeyCode::Space | KeyCode::Enter | KeyCode::NumpadEnter,
                    state: ElementState::Released,
                    ..
                } => self.key_pressed = false,
                _ => {}
            }
        }
        if activated {
            self.checked = !self.checked;
        }
        activated
    }

    /// 绘制按钮；选中、悬停、按下与聚焦分别使用不同底色和前景色。
    pub fn draw(&self, ui: &mut Ui) {
        let Some(rect) = ui.bounds(self.region) else {
            return;
        };
        if rect.width <= 0.0 || rect.height <= 0.0 {
            return;
        }
        let enabled = ui.tree().is_enabled(self.region);
        let focused = ui.is_focused(self.region);
        let hovered = enabled && ui.is_hovered(self.region);
        let checked = self.checked && enabled;
        let pressed = self.pressed && enabled;

        let background = if pressed {
            COLOR_PRESSED
        } else if checked {
            COLOR_CHECKED
        } else if hovered {
            COLOR_HOVER
        } else {
            COLOR_BACKGROUND
        };
        let border = if focused {
            Some(COLOR_FOCUS)
        } else if checked {
            Some(COLOR_CHECKED_BORDER)
        } else {
            None
        };
        let foreground = if !enabled {
            COLOR_FOREGROUND_DISABLED
        } else if checked || hovered || focused {
            COLOR_FOREGROUND_ACTIVE
        } else {
            COLOR_FOREGROUND
        };

        let icon_size = (rect.height.min(rect.width) * ICON_RATIO)
            .min((rect.height - 4.0).max(0.0))
            .max(0.0);
        let label = self.spec.label.as_deref().filter(|label| !label.is_empty());
        let label_width = label.map_or(0.0, |label| ui.measure_text(label, TEXT_FONT_SIZE));
        let icon_width = self.spec.icon.as_ref().map_or(0.0, |_| icon_size);
        let gap = if icon_width > 0.0 && label_width > 0.0 {
            ICON_TEXT_GAP
        } else {
            0.0
        };
        let content_width = icon_width + gap + label_width;
        let content_left = ((rect.width - content_width) * 0.5).max(0.0);
        let icon_rect = Rect::new(
            content_left,
            (rect.height - icon_size) * 0.5,
            icon_size,
            icon_size,
        );
        let text_x = content_left + icon_width + gap;
        let text_y = ((rect.height - TEXT_FONT_SIZE * 1.25) * 0.5).max(0.0);

        ui.paint(self.region, |painter| {
            if background[3] > 0.0 {
                painter.rect(Rect::from_size(rect.width, rect.height), background);
            }
            if let Some(border) = border {
                painter.rect_outline(rect.width, rect.height, border);
            }
            if let Some(icon) = &self.spec.icon {
                painter.icon(icon, icon_rect, foreground);
            }
            if let Some(label) = label {
                painter.text(label, [text_x, text_y], TEXT_FONT_SIZE, foreground);
            }
        });
    }
}

/// 复选组里的按钮被激活；`index` 是按钮在组内的顺序。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CheckEvent {
    Toggled { index: usize, checked: bool },
}

/// 按顺序排列的一组复选按钮。
pub struct CheckGroup {
    scope: ControlId,
    buttons: Vec<CheckButton>,
    exclusive: bool,
}

impl CheckGroup {
    /// 在 `parent` 下为每个内容项声明按钮；布局由 [`Self::layout_centered`] 完成。
    ///
    /// `exclusive` 为 `true` 时组内最多只有一个选中项。
    pub fn new(
        ui: &mut Ui,
        parent: ControlId,
        specs: impl IntoIterator<Item = CheckButtonSpec>,
        exclusive: bool,
    ) -> Self {
        let scope = ui.tree_mut().add_control(parent, None, false);
        let buttons = specs
            .into_iter()
            .map(|spec| CheckButton::new(ui, scope, Rect::ZERO, spec))
            .collect();
        Self {
            scope,
            buttons,
            exclusive,
        }
    }

    pub fn len(&self) -> usize {
        self.buttons.len()
    }

    pub fn is_empty(&self) -> bool {
        self.buttons.is_empty()
    }

    pub fn is_exclusive(&self) -> bool {
        self.exclusive
    }

    pub fn button(&self, index: usize) -> Option<ControlId> {
        self.buttons.get(index).map(CheckButton::region)
    }

    /// 当前选中项；非独占组返回第一个选中项。
    pub fn selected(&self) -> Option<usize> {
        self.buttons.iter().position(CheckButton::checked)
    }

    /// 把按钮等宽排成一行并居中于 `area`；高度为 `item_height`。
    pub fn layout_centered(
        &mut self,
        ui: &mut Ui,
        area: Rect,
        item_width: f32,
        item_height: f32,
        gap: f32,
    ) {
        if self.buttons.is_empty() {
            ui.tree_mut().set_bounds(self.scope, Some(Rect::ZERO));
            return;
        }
        let count = self.buttons.len() as f32;
        let total_width = count * item_width + (count - 1.0) * gap;
        let left = area.x + ((area.width - total_width) * 0.5).max(0.0);
        let top = area.y + ((area.height - item_height) * 0.5).max(0.0);
        ui.tree_mut().set_bounds(
            self.scope,
            Some(Rect::new(
                left,
                top,
                total_width.min(area.width).max(0.0),
                item_height.min(area.height).max(0.0),
            )),
        );
        for (index, button) in self.buttons.iter().enumerate() {
            let x = left + index as f32 * (item_width + gap);
            ui.tree_mut().set_bounds(
                button.region,
                Some(Rect::new(x, top, item_width, item_height)),
            );
        }
    }

    /// 独占组选中 `index`（`None` 取消全部选中）；非独占组只选中 `index`。
    pub fn select(&mut self, index: Option<usize>) {
        for (current, button) in self.buttons.iter_mut().enumerate() {
            button.set_checked(index == Some(current));
        }
    }

    pub fn set_checked(&mut self, index: usize, checked: bool) -> bool {
        self.buttons
            .get_mut(index)
            .is_some_and(|button| button.set_checked(checked))
    }

    /// 处理按钮输入并返回状态变化。
    ///
    /// 独占组点击已选中的按钮不会产生事件；非独占组每次激活都会切换该按钮。
    pub fn take_events(&mut self, ui: &mut Ui) -> Vec<CheckEvent> {
        let mut events = Vec::new();
        for index in 0..self.buttons.len() {
            let was_checked = self.buttons[index].checked();
            if !self.buttons[index].take_activation(ui) {
                continue;
            }
            if self.exclusive {
                for (current, button) in self.buttons.iter_mut().enumerate() {
                    button.set_checked(current == index);
                }
                if !was_checked {
                    events.push(CheckEvent::Toggled {
                        index,
                        checked: true,
                    });
                }
            } else {
                events.push(CheckEvent::Toggled {
                    index,
                    checked: self.buttons[index].checked(),
                });
            }
        }
        events
    }

    pub fn draw(&self, ui: &mut Ui) {
        for button in &self.buttons {
            button.draw(ui);
        }
    }
}

#[cfg(test)]
mod tests;
