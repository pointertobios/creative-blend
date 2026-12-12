//! 工具栏编辑模式复选组与图标。

use cbl_uifw::{CheckButtonSpec, CheckEvent, Icon};

use crate::edit_mode::EditMode;

use super::GuiLayer;

pub(super) const BUTTON_SIZE: f32 = 30.0;
pub(super) const BUTTON_GAP: f32 = 2.0;

const CURSOR: &str = include_str!("../../assets/edit-modes/cursor.svg");
const VERTEX_EDIT: &str = include_str!("../../assets/edit-modes/vertex-edit.svg");
const POSITION_EDIT: &str = include_str!("../../assets/edit-modes/position-edit.svg");
const ROTATION_EDIT: &str = include_str!("../../assets/edit-modes/rotation-edit.svg");
const SCALE_EDIT: &str = include_str!("../../assets/edit-modes/scale-edit.svg");

fn icon(mode: EditMode) -> &'static str {
    match mode {
        EditMode::Normal => CURSOR,
        EditMode::Vertex => VERTEX_EDIT,
        EditMode::Position => POSITION_EDIT,
        EditMode::Rotation => ROTATION_EDIT,
        EditMode::Scale => SCALE_EDIT,
    }
}

pub(super) fn specs() -> Vec<CheckButtonSpec> {
    EditMode::ALL
        .into_iter()
        .map(|mode| CheckButtonSpec::icon(Icon::from_svg(icon(mode))))
        .collect()
}

pub(super) fn draw(layer: &mut GuiLayer) {
    layer.edit_modes.draw(&mut layer.ui);
}

pub(super) fn take_events(layer: &mut GuiLayer) -> Vec<EditMode> {
    layer
        .edit_modes
        .take_events(&mut layer.ui)
        .into_iter()
        .filter_map(|event| match event {
            CheckEvent::Toggled {
                index,
                checked: true,
            } => EditMode::from_index(index),
            CheckEvent::Toggled { checked: false, .. } => None,
        })
        .collect()
}
