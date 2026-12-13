//! 窗口句柄与窗口级的指针、键盘状态：创建参数、系统移动与缩放、光标形状，
//! 以及把 winit 输入翻译成世界命令。
//!
//! 菜单栏里的窗口按钮属于界面层，这里只处理操作系统窗口本身。

use std::sync::Arc;

use winit::{
    dpi::{LogicalSize, PhysicalPosition, PhysicalSize},
    event::{DeviceEvent, ElementState, Modifiers, MouseButton, MouseScrollDelta, WindowEvent},
    keyboard::{KeyCode, PhysicalKey},
    window::{CursorGrabMode, CursorIcon, ResizeDirection, Window},
};

use crate::{
    gui_state::WindowGeometry,
    world::{MovementDirection, WorldCommand},
};

use super::{App, world::GizmoInteraction};

const WINDOW_TITLE: &str = "creative-blend";
const INITIAL_SIZE: LogicalSize<u32> = LogicalSize::new(1280, 800);
const SCROLL_PIXELS_PER_LINE: f32 = 50.0;
/// 菜单栏移动窗口或边缘缩放从按下到启动所需的最小位移（物理像素）。
const WINDOW_DRAG_THRESHOLD: f64 = 2.0;

/// 菜单栏或窗口边缘按下后等待位移再启动的系统窗口操作。
#[derive(Clone, Copy)]
pub(super) enum WindowDragPress {
    Move {
        start: [f64; 2],
    },
    Resize {
        direction: ResizeDirection,
        start: [f64; 2],
    },
}

/// 窗口句柄与窗口级的指针、键盘状态。
#[derive(Default)]
pub(super) struct WindowState {
    pub(super) handle: Option<Arc<Window>>,
    /// 指针在窗口内的物理位置；指针离开窗口后为 `None`。
    pub(super) cursor: Option<PhysicalPosition<f64>>,
    pub(super) modifiers: Modifiers,
    /// 最近一次从窗口查询到的最大化状态。
    pub(super) maximized: bool,
    /// Play 模式是否捕获了鼠标。
    pub(super) mouse_captured: bool,
    press: Option<WindowDragPress>,
    drag_active: bool,
}

impl WindowState {
    /// 记录一次等待位移的窗口移动或缩放。
    pub(super) fn wait_for_drag(&mut self, press: WindowDragPress) {
        self.press = Some(press);
    }

    /// 取消等待中的窗口操作以及正在进行的系统拖动。
    pub(super) fn reset_drag(&mut self) {
        self.press = None;
        self.drag_active = false;
    }

    pub(super) fn waiting_for_drag(&self) -> bool {
        self.press.is_some()
    }

    pub(super) fn dragging(&self) -> bool {
        self.drag_active
    }
}

/// 窗口创建参数：有保存的几何时恢复位置与大小，否则使用初始尺寸。
///
/// 平台不支持通过参数设置位置时（如 Wayland）该位置被忽略。
pub(super) fn attributes(saved: Option<WindowGeometry>) -> winit::window::WindowAttributes {
    let attributes = Window::default_attributes()
        .with_title(WINDOW_TITLE)
        .with_decorations(false)
        .with_transparent(true);
    match saved {
        Some(geometry) => attributes
            .with_inner_size(PhysicalSize::new(
                geometry.width.max(1),
                geometry.height.max(1),
            ))
            .with_position(PhysicalPosition::new(geometry.x, geometry.y)),
        None => attributes.with_inner_size(INITIAL_SIZE),
    }
}

/// 一次 winit 事件翻译成世界命令时需要的窗口状态。
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct WinitInputContext {
    play_mode: bool,
    control_pressed: bool,
    mouse_captured: bool,
    drag_button: Option<MouseButton>,
    pointer_delta: Option<[f32; 2]>,
    viewport_height: f32,
}

impl App {
    /// 指针应按当前交互显示的形状：拖动窗口、侧栏手柄或把手时显示对应的调整光标。
    pub(super) fn pointer_icon(&self) -> CursorIcon {
        if matches!(self.world.editor.gizmo, Some(GizmoInteraction::Dragging(_))) {
            return CursorIcon::Grabbing;
        }
        if self.interface.sidebar.active.is_some() {
            return CursorIcon::ColResize;
        }
        if self.world.camera.drag_started
            && self.world.camera.drag_button == Some(MouseButton::Middle)
        {
            return CursorIcon::Grabbing;
        }
        let Some(position) = self.window.cursor else {
            return CursorIcon::Default;
        };
        if let Some(direction) = self.window_resize_direction([position.x, position.y]) {
            return window_resize_cursor(direction);
        }
        if self.sidebar_handle_under_cursor() {
            return CursorIcon::ColResize;
        }
        CursorIcon::Default
    }

    pub(super) fn update_drag_cursor(&self) {
        if let Some(window) = &self.window.handle {
            window.set_cursor(self.pointer_icon());
        }
    }

    /// 窗口当前的位置与大小；尺寸为 0（最小化）或平台不提供位置时不返回。
    pub(super) fn window_geometry(&self) -> Option<WindowGeometry> {
        let window = self.window.handle.as_ref()?;
        let size = window.inner_size();
        let position = window.inner_position().ok();
        stored_window_geometry(
            position.map(|position| [position.x, position.y]),
            [size.width, size.height],
        )
    }

    /// 指针落在自绘窗口边框上时返回系统缩放方向；窗口最大化时边框不参与缩放。
    pub(super) fn window_resize_direction(&self, physical: [f64; 2]) -> Option<ResizeDirection> {
        let window = self.window.handle.as_ref()?;
        if window.is_maximized() {
            return None;
        }
        let size = window.inner_size();
        resize_direction_at(
            [size.width as f64, size.height as f64],
            window.scale_factor(),
            physical,
        )
    }

    /// 按键保持期间越过阈值后启动系统窗口移动或缩放；返回 `true` 表示光标位移已被消费。
    ///
    /// 系统拖动期间由窗口管理器接管指针，调用返回后即视为操作结束。
    pub(super) fn update_window_drag(&mut self, physical: [f64; 2]) -> bool {
        let Some(press) = self.window.press else {
            return false;
        };
        let (start, resize) = match press {
            WindowDragPress::Move { start } => (start, None),
            WindowDragPress::Resize { direction, start } => (start, Some(direction)),
        };
        if (physical[0] - start[0]).hypot(physical[1] - start[1]) < WINDOW_DRAG_THRESHOLD {
            return true;
        }
        self.window.press = None;
        let Some(window) = self.window.handle.as_ref().cloned() else {
            return true;
        };
        self.window.drag_active = true;
        let result = match resize {
            Some(direction) => window.drag_resize_window(direction),
            None => window.drag_window(),
        };
        self.window.drag_active = false;
        if let Err(error) = result {
            log::warn!("无法启动系统窗口操作：{error}");
        }
        self.update_drag_cursor();
        true
    }

    pub(super) fn capture_play_mouse(&mut self) {
        let Some(window) = self.window.handle.as_ref().cloned() else {
            return;
        };
        let captured = match window.set_cursor_grab(CursorGrabMode::Locked) {
            Ok(()) => true,
            Err(locked_error) => match window.set_cursor_grab(CursorGrabMode::Confined) {
                Ok(()) => {
                    log::warn!("无法锁定鼠标光标，已改为限制在窗口内：{locked_error}");
                    true
                }
                Err(confined_error) => {
                    log::error!(
                        "无法捕获鼠标光标（Locked: {locked_error}; Confined: {confined_error}）"
                    );
                    false
                }
            },
        };
        self.window.mouse_captured = captured;
        if captured {
            window.set_cursor_visible(false);
        }
    }

    pub(super) fn release_play_mouse(&mut self) {
        if let Some(window) = self.window.handle.as_ref().cloned() {
            if self.window.mouse_captured
                && let Err(error) = window.set_cursor_grab(CursorGrabMode::None)
            {
                log::error!("无法释放鼠标光标捕获：{error}");
            }
            window.set_cursor_visible(true);
        }
        self.window.mouse_captured = false;
    }

    pub(super) fn request_redraw(&self) {
        if let Some(window) = &self.window.handle {
            window.request_redraw();
        }
    }

    pub(super) fn world_input_context(&self, pointer_delta: Option<[f32; 2]>) -> WinitInputContext {
        WinitInputContext {
            play_mode: self.world.camera.play_mode,
            control_pressed: self.window.modifiers.state().control_key(),
            mouse_captured: self.window.mouse_captured,
            drag_button: self.world.camera.drag_button,
            pointer_delta,
            viewport_height: self
                .interface
                .layer
                .as_ref()
                .map_or(0.0, |gui| gui.viewport_physical()[3] as f32),
        }
    }
}

pub(super) fn world_commands_from_window_event(
    event: &WindowEvent,
    context: WinitInputContext,
) -> Vec<WorldCommand> {
    match event {
        WindowEvent::CursorMoved { .. } if !context.play_mode => {
            let (Some(button), Some([dx, dy])) = (context.drag_button, context.pointer_delta)
            else {
                return Vec::new();
            };
            if dx == 0.0 && dy == 0.0 {
                return Vec::new();
            }
            match button {
                MouseButton::Right => vec![WorldCommand::RotateCamera { delta: [dx, dy] }],
                MouseButton::Middle => vec![WorldCommand::PanCamera {
                    delta: [dx, dy],
                    viewport_height: context.viewport_height,
                }],
                _ => Vec::new(),
            }
        }
        WindowEvent::MouseWheel { delta, .. } => {
            let (_, steps) = scroll_lines(delta);
            if steps == 0.0 {
                return Vec::new();
            }
            if context.play_mode || context.control_pressed {
                vec![WorldCommand::AdjustVerticalFov { steps }]
            } else {
                vec![WorldCommand::MoveCameraForward { steps }]
            }
        }
        WindowEvent::KeyboardInput { event, .. } if context.play_mode => {
            let PhysicalKey::Code(key) = event.physical_key else {
                return Vec::new();
            };
            movement_direction(key)
                .map(|direction| {
                    vec![WorldCommand::SetMovement {
                        direction,
                        active: event.state == ElementState::Pressed,
                    }]
                })
                .unwrap_or_default()
        }
        WindowEvent::Focused(false) => vec![WorldCommand::ClearMovement],
        _ => Vec::new(),
    }
}

pub(super) fn world_commands_from_device_event(
    event: &DeviceEvent,
    context: WinitInputContext,
) -> Vec<WorldCommand> {
    match event {
        DeviceEvent::MouseMotion { delta }
            if context.play_mode
                && context.mouse_captured
                && (delta.0 != 0.0 || delta.1 != 0.0) =>
        {
            vec![WorldCommand::RotateCamera {
                delta: [delta.0 as f32, delta.1 as f32],
            }]
        }
        _ => Vec::new(),
    }
}

/// 自绘窗口边框的缩放方向：物理尺寸、缩放因子与指针位置共同决定命中哪条边或哪个角。
fn resize_direction_at(
    size: [f64; 2],
    scale_factor: f64,
    physical: [f64; 2],
) -> Option<ResizeDirection> {
    use ResizeDirection::{East, North, NorthEast, NorthWest, South, SouthEast, SouthWest, West};

    if physical[0] < 0.0 || physical[1] < 0.0 || physical[0] >= size[0] || physical[1] >= size[1] {
        return None;
    }
    let border = f64::from(crate::gui::WINDOW_RESIZE_BORDER) * scale_factor;
    let left = physical[0] < border;
    let right = physical[0] >= size[0] - border;
    let top = physical[1] < border;
    let bottom = physical[1] >= size[1] - border;
    match (top, bottom, left, right) {
        (true, _, true, _) => Some(NorthWest),
        (true, _, _, true) => Some(NorthEast),
        (_, true, true, _) => Some(SouthWest),
        (_, true, _, true) => Some(SouthEast),
        (true, _, _, _) => Some(North),
        (_, true, _, _) => Some(South),
        (_, _, true, _) => Some(West),
        (_, _, _, true) => Some(East),
        _ => None,
    }
}

/// 系统窗口缩放方向对应的鼠标光标。
fn window_resize_cursor(direction: ResizeDirection) -> CursorIcon {
    match direction {
        ResizeDirection::North | ResizeDirection::South => CursorIcon::NsResize,
        ResizeDirection::East | ResizeDirection::West => CursorIcon::EwResize,
        ResizeDirection::NorthWest | ResizeDirection::SouthEast => CursorIcon::NwseResize,
        ResizeDirection::NorthEast | ResizeDirection::SouthWest => CursorIcon::NeswResize,
    }
}

fn movement_direction(key: KeyCode) -> Option<MovementDirection> {
    match key {
        KeyCode::KeyW => Some(MovementDirection::Forward),
        KeyCode::KeyS => Some(MovementDirection::Backward),
        KeyCode::KeyA => Some(MovementDirection::Left),
        KeyCode::KeyD => Some(MovementDirection::Right),
        KeyCode::Space => Some(MovementDirection::Up),
        KeyCode::AltLeft => Some(MovementDirection::Down),
        _ => None,
    }
}

pub(super) fn scroll_lines(delta: &MouseScrollDelta) -> (f32, f32) {
    match delta {
        MouseScrollDelta::LineDelta(x, y) => (*x, *y),
        MouseScrollDelta::PixelDelta(offset) => (
            offset.x as f32 / SCROLL_PIXELS_PER_LINE,
            offset.y as f32 / SCROLL_PIXELS_PER_LINE,
        ),
    }
}

/// 需要持久化的窗口几何：尺寸为 0 或位置不可用时返回 `None`。
fn stored_window_geometry(position: Option<[i32; 2]>, size: [u32; 2]) -> Option<WindowGeometry> {
    let [x, y] = position?;
    if size[0] == 0 || size[1] == 0 {
        return None;
    }
    Some(WindowGeometry {
        x,
        y,
        width: size[0],
        height: size[1],
    })
}

#[cfg(test)]
mod tests;
