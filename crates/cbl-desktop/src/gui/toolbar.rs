//! 工具栏播放按钮的布局与绘制。

use cbl_uifw::Rect as GuiRect;

use super::GuiLayer;

const PLAY_BUTTON_SIZE: f32 = 30.0;
const PLAY_BUTTON_MARGIN: f32 = 8.0;
const COLOR_CONTROL: [f32; 4] = [0.075, 0.090, 0.110, 0.98];
const COLOR_CONTROL_FOCUSED: [f32; 4] = [0.105, 0.135, 0.155, 0.99];
const COLOR_BORDER: [f32; 4] = [0.22, 0.28, 0.32, 0.95];
pub(super) const COLOR_ACCENT: [f32; 4] = [0.20, 0.68, 0.82, 1.0];

pub(super) fn play_button_rect(toolbar: GuiRect) -> GuiRect {
    let size = PLAY_BUTTON_SIZE.min(toolbar.height).min(toolbar.width);
    GuiRect {
        x: toolbar.x + PLAY_BUTTON_MARGIN.min((toolbar.width - size).max(0.0)),
        y: toolbar.y + ((toolbar.height - size) * 0.5).max(0.0),
        width: size,
        height: size,
    }
}

pub(super) fn draw_play_button(layer: &mut GuiLayer) {
    let region = layer.play_button_region;
    let Some(rect) = layer.ui.bounds(region) else {
        return;
    };
    let focused = layer.ui.is_focused(region);
    layer.ui.paint(region, |painter| {
        painter.rect(
            GuiRect::from_size(rect.width, rect.height),
            if focused {
                COLOR_CONTROL_FOCUSED
            } else {
                COLOR_CONTROL
            },
        );
        painter.rect_outline(rect.width, rect.height, COLOR_BORDER);
        if focused {
            painter.rect(GuiRect::new(0.0, 0.0, 2.0, rect.height), COLOR_ACCENT);
        }

        let size = rect.height.min(rect.width) * 0.30;
        let center = [rect.width * 0.5, rect.height * 0.5];
        painter.triangle(
            [center[0] - size * 0.4, center[1] - size],
            [center[0] - size * 0.4, center[1] + size],
            [center[0] + size, center[1]],
            COLOR_ACCENT,
        );
    });
}

#[cfg(test)]
mod tests;
