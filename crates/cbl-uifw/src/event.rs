//! 交给控件树的输入事件。
//!
//! 指针位置不由事件携带，而是由 [`crate::Ui::pointer_event`] 随事件一起传入。

use winit::{
    event::{ElementState, MouseButton},
    keyboard::{KeyCode, ModifiersState},
};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Event {
    /// 指针移动到新位置。
    PointerMoved,
    /// 指针进入一个此前未被它覆盖的控件。
    PointerEnter,
    /// 指针离开一个此前被它覆盖的控件。
    PointerLeave,
    PointerButton {
        button: MouseButton,
        state: ElementState,
    },
    Wheel {
        delta: [f32; 2],
    },
    Key {
        key: KeyCode,
        state: ElementState,
        modifiers: ModifiersState,
    },
    FocusGained,
    FocusLost,
}
