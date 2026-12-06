//! 窗口应用：优先路由输入到 GUI，再把未拦截的事件转换成世界命令。
//!
//! - 右键拖动：旋转摄像机视角。
//! - 中键拖动：上下左右平移摄像机。
//! - Build 模式滚轮：沿视线前后移动；左 Ctrl+滚轮调整垂直视场角。
//! - Play 模式滚轮：调整垂直视场角。
//! - 左上角摄像机菜单：调整 Build 滚轮位移与 FOVb。
//! - 右上角三向轴：GUI 非阻隔区域，指针事件继续传递给世界层。
//!
//! 平时使用 `ControlFlow::Wait` 只在输入或尺寸变化时重绘；滚轮移动尚未结束时
//! 切换到 `ControlFlow::Poll` 连续出帧，到位后回到等待。

use std::{
    collections::BTreeSet,
    sync::{Arc, mpsc::Sender},
    time::{Duration, Instant},
};

use winit::{
    application::ApplicationHandler,
    dpi::{LogicalSize, PhysicalPosition},
    event::{
        DeviceEvent, DeviceId, ElementState, KeyEvent, Modifiers, MouseButton, MouseScrollDelta,
        WindowEvent,
    },
    event_loop::{ActiveEventLoop, ControlFlow},
    keyboard::{KeyCode, PhysicalKey},
    window::{CursorGrabMode, CursorIcon, Window, WindowId},
};

use crate::{
    gui::{CameraMenuControl, GuiInputEvent, GuiLayer},
    gui_state::{GuiState, GuiStateSection, GuiStateStore},
    world::{MovementDirection, WorldCommand, WorldLayer},
};

const WINDOW_TITLE: &str = "creative-blend";
const INITIAL_SIZE: LogicalSize<u32> = LogicalSize::new(1280, 800);
const SCROLL_PIXELS_PER_LINE: f32 = 50.0;
/// 单帧计入的最大间隔，避免长时间空闲后第一帧一次性走完剩余路程。
const MAX_FRAME_TIME: Duration = Duration::from_millis(50);
const GUI_STATE_SAVE_DELAY: Duration = Duration::from_millis(500);

pub struct App {
    window: Option<Arc<Window>>,
    gui: Option<GuiLayer>,
    world: WorldLayer,
    world_command_sender: Sender<WorldCommand>,
    cursor: Option<PhysicalPosition<f64>>,
    world_drag_button: Option<MouseButton>,
    world_drag_started: bool,
    play_mode: bool,
    mouse_captured: bool,
    play_button_pressed: bool,
    camera_menu_pressed: bool,
    gui_state: GuiState,
    gui_state_store: Option<GuiStateStore>,
    dirty_gui_state_sections: BTreeSet<GuiStateSection>,
    gui_state_changed_at: Option<Instant>,
    modifiers: Modifiers,
    last_frame: Instant,
}

impl Default for App {
    fn default() -> Self {
        let (world, world_command_sender) = WorldLayer::new();
        let (gui_state_store, gui_state) = match GuiStateStore::open_default() {
            Ok(store) => {
                let state = match store.load() {
                    Ok(state) => state,
                    Err(error) => {
                        log::error!("无法加载 GUI 状态，使用默认值：{error}");
                        GuiState::default()
                    }
                };
                (Some(store), state)
            }
            Err(error) => {
                log::error!("无法打开 GUI 状态目录，状态不会持久化：{error}");
                (None, GuiState::default())
            }
        };
        Self {
            window: None,
            gui: None,
            world,
            world_command_sender,
            cursor: None,
            world_drag_button: None,
            world_drag_started: false,
            play_mode: false,
            mouse_captured: false,
            play_button_pressed: false,
            camera_menu_pressed: false,
            gui_state,
            gui_state_store,
            dirty_gui_state_sections: BTreeSet::new(),
            gui_state_changed_at: None,
            modifiers: Modifiers::default(),
            last_frame: Instant::now(),
        }
    }
}

impl ApplicationHandler for App {
    fn device_event(
        &mut self,
        _event_loop: &ActiveEventLoop,
        _device_id: DeviceId,
        event: DeviceEvent,
    ) {
        let context = self.world_input_context(None);
        let commands = world_commands_from_device_event(&event, context);
        self.forward_world_commands(commands);
    }

    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let window = Arc::new(
            event_loop
                .create_window(
                    Window::default_attributes()
                        .with_title(WINDOW_TITLE)
                        .with_inner_size(INITIAL_SIZE),
                )
                .expect("无法创建窗口"),
        );
        let size = window.inner_size();
        self.world.camera_mut().resize(size.width, size.height);
        if let Err(error) = self
            .world
            .camera_mut()
            .restore_gui_settings(&self.gui_state.camera)
        {
            log::error!("无法恢复摄像机设置，使用默认值：{error}");
            self.gui_state.camera = Default::default();
        }
        let mut gui = GuiLayer::with_scale_factor(size.width, size.height, window.scale_factor());
        gui.set_camera_menu_open(self.gui_state.interface.camera_settings_menu.open);
        gui.begin_frame();
        gui.draw_orientation_axis(self.world.camera());
        gui.draw_play_button();
        gui.draw_camera_menu_button();
        gui.draw_camera_menu(
            self.world.camera().build_move_distance(),
            self.world.camera().fovb(),
        );
        self.gui = Some(gui);
        self.world.initialize_renderer(window.clone());
        self.window = Some(window);
        self.request_redraw();
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        let original_event = event.clone();
        match event {
            WindowEvent::CloseRequested => {
                self.save_gui_state(true);
                event_loop.exit();
            }
            WindowEvent::Resized(size) => {
                self.world.resize(size.width, size.height);
                if let Some(gui) = &mut self.gui {
                    gui.resize(size.width, size.height);
                    if !self.play_mode {
                        gui.begin_frame();
                        gui.draw_orientation_axis(self.world.camera());
                        gui.draw_play_button();
                        gui.draw_camera_menu_button();
                        gui.draw_camera_menu(
                            self.world.camera().build_move_distance(),
                            self.world.camera().fovb(),
                        );
                    }
                }
                self.request_redraw();
            }
            WindowEvent::ScaleFactorChanged { scale_factor, .. } => {
                if let Some(gui) = &mut self.gui {
                    gui.set_scale_factor(scale_factor);
                }
                self.request_redraw();
            }
            WindowEvent::RedrawRequested => {
                let effects = self.world.process_commands();
                self.apply_world_effects(effects);
                let now = Instant::now();
                let dt = now.duration_since(self.last_frame).min(MAX_FRAME_TIME);
                self.last_frame = now;
                self.world.update(dt);
                if !self.play_mode
                    && let Some(gui) = &mut self.gui
                {
                    gui.begin_frame();
                    gui.draw_orientation_axis(self.world.camera());
                    gui.draw_play_button();
                    gui.draw_camera_menu_button();
                    gui.draw_camera_menu(
                        self.world.camera().build_move_distance(),
                        self.world.camera().fovb(),
                    );
                }
                self.world.render(if self.play_mode {
                    None
                } else {
                    self.gui.as_ref()
                });
            }
            WindowEvent::MouseInput { state, button, .. } => {
                let position = self
                    .cursor
                    .map_or([-1.0, -1.0], |position| [position.x, position.y]);
                let camera_menu_was_open =
                    self.gui.as_ref().is_some_and(GuiLayer::camera_menu_open);
                let (gui_blocked, play_button_events, camera_menu_events) = if self.play_mode {
                    (false, Vec::new(), Vec::new())
                } else if let Some(gui) = &mut self.gui {
                    let blocked =
                        gui.route_event(position, GuiInputEvent::MouseInput { button, state });
                    (
                        blocked,
                        gui.take_play_button_events(),
                        gui.take_camera_menu_events(),
                    )
                } else {
                    (false, Vec::new(), Vec::new())
                };
                self.sync_camera_menu_focus(camera_menu_was_open);
                if button == MouseButton::Left && !self.play_mode {
                    let mut activate = false;
                    for event in play_button_events {
                        if let GuiInputEvent::MouseInput {
                            button: MouseButton::Left,
                            state,
                        } = event
                        {
                            match state {
                                ElementState::Pressed => self.play_button_pressed = true,
                                ElementState::Released => {
                                    activate = self.play_button_pressed;
                                    self.play_button_pressed = false;
                                }
                            }
                        }
                    }
                    if state == ElementState::Released {
                        self.play_button_pressed = false;
                    }
                    if activate {
                        self.enter_play_mode();
                    }
                } else if button == MouseButton::Left && state == ElementState::Released {
                    self.play_button_pressed = false;
                }
                if button == MouseButton::Left && !self.play_mode {
                    let mut toggle_camera_menu = false;
                    for (control, event) in camera_menu_events {
                        if control == CameraMenuControl::Toggle {
                            toggle_camera_menu |= handle_camera_menu_button_event(
                                &mut self.camera_menu_pressed,
                                event,
                            );
                        }
                    }
                    if state == ElementState::Released {
                        self.camera_menu_pressed = false;
                    }
                    if toggle_camera_menu && let Some(gui) = &mut self.gui {
                        let open = !gui.camera_menu_open();
                        gui.set_camera_menu_open(open);
                        self.gui_state.interface.camera_settings_menu.open = open;
                        self.mark_gui_state_dirty(GuiStateSection::CameraSettingsMenu);
                        self.request_redraw();
                    }
                }
                if gui_blocked {
                    if state == ElementState::Released && self.world_drag_button == Some(button) {
                        self.world_drag_button = None;
                        self.world_drag_started = false;
                        self.update_drag_cursor();
                    }
                    self.request_redraw();
                    return;
                }
                if !self.play_mode && matches!(button, MouseButton::Right | MouseButton::Middle) {
                    if state == ElementState::Pressed {
                        self.world_drag_button = Some(button);
                        self.world_drag_started = false;
                        self.update_drag_cursor();
                    } else if self.world_drag_button == Some(button) {
                        self.world_drag_button = None;
                        self.world_drag_started = false;
                        self.update_drag_cursor();
                    }
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                let previous = self.cursor.replace(position);
                if self.play_mode {
                    return;
                }
                let camera_menu_was_open =
                    self.gui.as_ref().is_some_and(GuiLayer::camera_menu_open);
                let gui_blocked = self.gui.as_mut().is_some_and(|gui| {
                    let pointer = [position.x, position.y];
                    let hit_play_button = gui.play_button_contains(pointer);
                    let blocked =
                        gui.route_event(pointer, GuiInputEvent::CursorMoved { position: pointer });
                    if hit_play_button {
                        gui.take_play_button_events();
                    }
                    gui.take_camera_menu_events();
                    blocked
                });
                self.sync_camera_menu_focus(camera_menu_was_open);
                if gui_blocked {
                    self.request_redraw();
                    return;
                }
                if let Some(previous) = previous {
                    let pointer_delta = [
                        (position.x - previous.x) as f32,
                        (position.y - previous.y) as f32,
                    ];
                    let context = self.world_input_context(Some(pointer_delta));
                    let commands = world_commands_from_window_event(&original_event, context);
                    if !self.world_drag_started
                        && commands
                            .iter()
                            .any(|command| matches!(command, WorldCommand::PanCamera { .. }))
                    {
                        self.world_drag_started = true;
                        self.update_drag_cursor();
                    }
                    self.forward_world_commands(commands);
                }
            }
            WindowEvent::CursorLeft { .. } => self.cursor = None,
            WindowEvent::ModifiersChanged(modifiers) => self.modifiers = modifiers,
            WindowEvent::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(key) = event.physical_key
                    && !self.play_mode
                    && self
                        .gui
                        .as_mut()
                        .is_some_and(|gui| gui.route_keyboard_event(key, event.state))
                {
                    return;
                }
                if self.handle_keyboard_input(event) {
                    return;
                }
                let context = self.world_input_context(None);
                let commands = world_commands_from_window_event(&original_event, context);
                self.forward_world_commands(commands);
            }
            WindowEvent::Focused(false) => {
                self.play_button_pressed = false;
                self.camera_menu_pressed = false;
                self.world_drag_button = None;
                self.world_drag_started = false;
                self.update_drag_cursor();
                let commands = world_commands_from_window_event(
                    &original_event,
                    self.world_input_context(None),
                );
                self.forward_world_commands(commands);
                if self.play_mode {
                    self.release_play_mouse();
                    self.request_redraw();
                }
            }
            WindowEvent::Focused(true) if self.play_mode => self.capture_play_mouse(),
            WindowEvent::MouseWheel { delta, .. } => {
                let (horizontal, vertical) = scroll_lines(&delta);
                let position = self
                    .cursor
                    .map_or([-1.0, -1.0], |position| [position.x, position.y]);
                let camera_menu_was_open =
                    self.gui.as_ref().is_some_and(GuiLayer::camera_menu_open);
                let (gui_blocked, camera_menu_events) = if !self.play_mode {
                    self.gui.as_mut().map_or((false, Vec::new()), |gui| {
                        let blocked = gui.route_event(
                            position,
                            GuiInputEvent::MouseWheel {
                                delta: [horizontal, vertical],
                            },
                        );
                        gui.take_play_button_events();
                        (blocked, gui.take_camera_menu_events())
                    })
                } else {
                    (false, Vec::new())
                };
                self.sync_camera_menu_focus(camera_menu_was_open);
                if gui_blocked {
                    for (control, event) in camera_menu_events {
                        if let Some(command) = camera_menu_wheel_command(control, event) {
                            self.send_world_command(command);
                        }
                    }
                    self.request_redraw();
                    return;
                }
                let context = self.world_input_context(None);
                let commands = world_commands_from_window_event(&original_event, context);
                self.forward_world_commands(commands);
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        if self.world.is_animating() || (self.play_mode && self.world.has_movement_input()) {
            event_loop.set_control_flow(ControlFlow::Poll);
            self.request_redraw();
        } else if let Some(changed_at) = self.gui_state_changed_at {
            let save_at = changed_at + GUI_STATE_SAVE_DELAY;
            if Instant::now() >= save_at {
                if self.save_gui_state(false) {
                    event_loop.set_control_flow(ControlFlow::Wait);
                } else {
                    event_loop.set_control_flow(ControlFlow::WaitUntil(
                        Instant::now() + GUI_STATE_SAVE_DELAY,
                    ));
                }
            } else {
                event_loop.set_control_flow(ControlFlow::WaitUntil(save_at));
            }
        } else {
            event_loop.set_control_flow(ControlFlow::Wait);
        }
    }
}

impl App {
    fn handle_keyboard_input(&mut self, event: KeyEvent) -> bool {
        if !self.play_mode {
            return false;
        }
        let PhysicalKey::Code(key) = event.physical_key else {
            return false;
        };
        if key == KeyCode::Escape && event.state == ElementState::Pressed {
            self.play_mode = false;
            self.release_play_mouse();
            self.play_button_pressed = false;
            self.send_world_command(WorldCommand::SetPlayMode(false));
            self.send_world_command(WorldCommand::ClearMovement);
            self.request_redraw();
            return true;
        }
        false
    }

    fn enter_play_mode(&mut self) {
        self.play_mode = true;
        self.cursor = None;
        self.world_drag_button = None;
        self.world_drag_started = false;
        self.play_button_pressed = false;
        self.camera_menu_pressed = false;
        self.send_world_command(WorldCommand::SetPlayMode(true));
        if let Some(gui) = &mut self.gui {
            gui.set_camera_menu_open(false);
            gui.clear_focus();
        }
        self.capture_play_mouse();
        self.request_redraw();
    }

    fn world_input_context(&self, pointer_delta: Option<[f32; 2]>) -> WinitInputContext {
        WinitInputContext {
            play_mode: self.play_mode,
            control_pressed: self.modifiers.state().control_key(),
            mouse_captured: self.mouse_captured,
            drag_button: self.world_drag_button,
            pointer_delta,
            viewport_height: self
                .window
                .as_ref()
                .map_or(0.0, |window| window.inner_size().height as f32),
        }
    }

    fn send_world_command(&self, command: WorldCommand) {
        self.world_command_sender
            .send(command)
            .expect("world command receiver remains available");
    }

    fn send_world_commands(&self, commands: impl IntoIterator<Item = WorldCommand>) -> bool {
        let mut sent = false;
        for command in commands {
            self.send_world_command(command);
            sent = true;
        }
        sent
    }

    fn forward_world_commands(&mut self, commands: Vec<WorldCommand>) {
        if commands.is_empty() {
            return;
        }
        let camera_menu_was_open = self.gui.as_ref().is_some_and(GuiLayer::camera_menu_open);
        if let Some(gui) = &mut self.gui {
            gui.clear_focus();
        }
        self.sync_camera_menu_focus(camera_menu_was_open);
        self.send_world_commands(commands);
        self.request_redraw();
    }

    fn apply_world_effects(&mut self, effects: crate::world::WorldEffects) {
        if effects.camera_lens_changed {
            self.mark_gui_state_dirty(GuiStateSection::CameraLens);
        }
        if effects.camera_build_changed {
            self.mark_gui_state_dirty(GuiStateSection::CameraBuild);
        }
    }

    fn mark_gui_state_dirty(&mut self, section: GuiStateSection) {
        if self.gui_state_store.is_none() {
            return;
        }
        self.dirty_gui_state_sections.insert(section);
        self.gui_state_changed_at = Some(Instant::now());
    }

    fn sync_camera_menu_focus(&mut self, was_open: bool) {
        let is_open = self.gui.as_ref().is_some_and(GuiLayer::camera_menu_open);
        if was_open != is_open {
            self.gui_state.interface.camera_settings_menu.open = is_open;
            self.mark_gui_state_dirty(GuiStateSection::CameraSettingsMenu);
            self.request_redraw();
        }
    }

    fn save_gui_state(&mut self, force: bool) -> bool {
        let effects = self.world.process_commands();
        self.apply_world_effects(effects);
        let sections = if force {
            vec![
                GuiStateSection::CameraLens,
                GuiStateSection::CameraBuild,
                GuiStateSection::CameraSettingsMenu,
            ]
        } else {
            self.dirty_gui_state_sections.iter().copied().collect()
        };
        if sections.is_empty() {
            return true;
        }
        let Some(store) = self.gui_state_store.as_ref() else {
            return true;
        };

        self.gui_state.camera = self.world.camera().gui_settings();
        if let Some(gui) = &self.gui {
            self.gui_state.interface.camera_settings_menu.open = gui.camera_menu_open();
        }
        match store.save_sections(&self.gui_state, &sections) {
            Ok(()) => {
                self.dirty_gui_state_sections.clear();
                self.gui_state_changed_at = None;
                true
            }
            Err(error) => {
                log::error!("无法保存 GUI 状态：{error}");
                self.gui_state_changed_at = Some(Instant::now());
                false
            }
        }
    }

    fn capture_play_mouse(&mut self) {
        let Some(window) = self.window.as_ref().cloned() else {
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
        self.mouse_captured = captured;
        if captured {
            window.set_cursor_visible(false);
        }
    }

    fn release_play_mouse(&mut self) {
        if let Some(window) = self.window.as_ref().cloned() {
            if self.mouse_captured
                && let Err(error) = window.set_cursor_grab(CursorGrabMode::None)
            {
                log::error!("无法释放鼠标光标捕获：{error}");
            }
            window.set_cursor_visible(true);
        }
        self.mouse_captured = false;
    }

    fn update_drag_cursor(&self) {
        let icon = if self.world_drag_started && self.world_drag_button == Some(MouseButton::Middle)
        {
            CursorIcon::Grabbing
        } else {
            CursorIcon::Default
        };
        if let Some(window) = &self.window {
            window.set_cursor(icon);
        }
    }

    fn request_redraw(&self) {
        if let Some(window) = &self.window {
            window.request_redraw();
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct WinitInputContext {
    play_mode: bool,
    control_pressed: bool,
    mouse_captured: bool,
    drag_button: Option<MouseButton>,
    pointer_delta: Option<[f32; 2]>,
    viewport_height: f32,
}

fn world_commands_from_window_event(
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

fn world_commands_from_device_event(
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

fn scroll_lines(delta: &MouseScrollDelta) -> (f32, f32) {
    match delta {
        MouseScrollDelta::LineDelta(x, y) => (*x, *y),
        MouseScrollDelta::PixelDelta(offset) => (
            offset.x as f32 / SCROLL_PIXELS_PER_LINE,
            offset.y as f32 / SCROLL_PIXELS_PER_LINE,
        ),
    }
}

fn camera_menu_wheel_command(
    control: CameraMenuControl,
    event: GuiInputEvent,
) -> Option<WorldCommand> {
    let GuiInputEvent::MouseWheel {
        delta: [_, vertical],
    } = event
    else {
        return None;
    };
    match control {
        CameraMenuControl::BuildMoveDistance => {
            Some(WorldCommand::AdjustBuildMoveDistance { steps: vertical })
        }
        CameraMenuControl::Fovb => Some(WorldCommand::AdjustVerticalFov { steps: vertical }),
        CameraMenuControl::Toggle => None,
    }
}

fn handle_camera_menu_button_event(pressed: &mut bool, event: GuiInputEvent) -> bool {
    let GuiInputEvent::MouseInput {
        button: MouseButton::Left,
        state,
    } = event
    else {
        return false;
    };
    match state {
        ElementState::Pressed => {
            *pressed = true;
            false
        }
        ElementState::Released => {
            let activate = *pressed;
            *pressed = false;
            activate
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn winit_events_map_to_semantic_world_commands() {
        let drag_context = WinitInputContext {
            drag_button: Some(MouseButton::Right),
            pointer_delta: Some([2.0, -3.0]),
            viewport_height: 800.0,
            ..WinitInputContext::default()
        };
        let cursor_event = WindowEvent::CursorMoved {
            device_id: DeviceId::dummy(),
            position: PhysicalPosition::new(1.0, 1.0),
        };
        assert!(matches!(
            world_commands_from_window_event(&cursor_event, drag_context).as_slice(),
            [WorldCommand::RotateCamera { delta: [2.0, -3.0] }]
        ));

        let wheel_event = WindowEvent::MouseWheel {
            device_id: DeviceId::dummy(),
            delta: MouseScrollDelta::LineDelta(0.0, 2.0),
            phase: winit::event::TouchPhase::Moved,
        };
        assert!(matches!(
            world_commands_from_window_event(&wheel_event, drag_context).as_slice(),
            [WorldCommand::MoveCameraForward { steps: 2.0 }]
        ));
        assert!(
            world_commands_from_window_event(&cursor_event, WinitInputContext::default())
                .is_empty()
        );
        let click_event = WindowEvent::MouseInput {
            device_id: DeviceId::dummy(),
            state: ElementState::Pressed,
            button: MouseButton::Left,
        };
        assert!(world_commands_from_window_event(&click_event, drag_context).is_empty());
        assert_eq!(
            movement_direction(KeyCode::KeyW),
            Some(MovementDirection::Forward)
        );
        let motion_event = DeviceEvent::MouseMotion { delta: (1.5, -2.0) };
        assert!(matches!(
            world_commands_from_device_event(
                &motion_event,
                WinitInputContext {
                    play_mode: true,
                    mouse_captured: true,
                    ..WinitInputContext::default()
                }
            )
            .as_slice(),
            [WorldCommand::RotateCamera { delta: [1.5, -2.0] }]
        ));
    }

    #[test]
    fn gui_focus_is_cleared_only_when_world_commands_are_forwarded() {
        let mut gui = GuiLayer::new(200, 100);
        let region = gui.declare_region(
            crate::gui::GuiRect {
                x: 0.0,
                y: 0.0,
                width: 40.0,
                height: 40.0,
            },
            true,
        );
        assert!(gui.route_event(
            [10.0, 10.0],
            GuiInputEvent::MouseInput {
                button: MouseButton::Left,
                state: ElementState::Pressed,
            },
        ));
        let (world, world_command_sender) = WorldLayer::new();
        let mut app = App {
            window: None,
            gui: Some(gui),
            world,
            world_command_sender,
            cursor: None,
            world_drag_button: None,
            world_drag_started: false,
            play_mode: false,
            mouse_captured: false,
            play_button_pressed: false,
            camera_menu_pressed: false,
            gui_state: GuiState::default(),
            gui_state_store: None,
            dirty_gui_state_sections: BTreeSet::new(),
            gui_state_changed_at: None,
            modifiers: Modifiers::default(),
            last_frame: Instant::now(),
        };
        assert_eq!(
            app.gui.as_ref().unwrap().focused_path().last(),
            Some(&region)
        );

        app.forward_world_commands(Vec::new());

        assert_eq!(
            app.gui.as_ref().unwrap().focused_path().last(),
            Some(&region)
        );

        app.forward_world_commands(vec![WorldCommand::MoveCameraForward { steps: 1.0 }]);

        assert!(app.gui.as_ref().unwrap().focused_path().is_empty());
    }

    #[test]
    fn camera_menu_button_activates_only_after_matching_left_release() {
        let mut pressed = false;
        assert!(!handle_camera_menu_button_event(
            &mut pressed,
            GuiInputEvent::MouseInput {
                button: MouseButton::Right,
                state: ElementState::Pressed,
            },
        ));
        assert!(!handle_camera_menu_button_event(
            &mut pressed,
            GuiInputEvent::MouseInput {
                button: MouseButton::Left,
                state: ElementState::Pressed,
            },
        ));
        assert!(handle_camera_menu_button_event(
            &mut pressed,
            GuiInputEvent::MouseInput {
                button: MouseButton::Left,
                state: ElementState::Released,
            },
        ));
        assert!(!pressed);
    }
}
