//! 屏幕空间界面层与自绘控件的交互状态：窗口按钮、菜单、播放按钮、侧栏手柄与实体树。

use cbl_path_tracer::PathTracingSettings;
use winit::{
    event::{ElementState, MouseButton},
    event_loop::ActiveEventLoop,
};

use crate::{
    camera::Camera,
    gui::{
        EntityTreeRow, GuiInputEvent, GuiLayer, GuiMenu, MenuEvent, SidebarSide,
        WINDOW_RESIZE_BORDER, WindowControl, WindowControlState,
    },
    gui_state::GuiStateSection,
    profile::profile_scope,
    world::WorldCommand,
};

use super::{App, path_tracing::Parameter};

/// 侧栏手柄按下但尚未开始拖动的状态；按键保持期间出现位移后才进入拖动。
#[derive(Clone, Copy)]
pub(super) struct SidebarPress {
    side: SidebarSide,
    start_x: f64,
    start_width: f32,
}

/// 侧栏手柄：按下后等待指针位移才进入拖动。
#[derive(Clone, Copy, Default)]
pub(super) struct SidebarDrag {
    pub(super) press: Option<SidebarPress>,
    pub(super) active: Option<SidebarSide>,
}

/// 自绘控件的按下状态，用于在释放时判定激活。
pub(super) struct Presses {
    pub(super) menu: [bool; GuiMenu::ALL.len()],
    pub(super) play: bool,
    pub(super) window_control: [bool; WindowControl::ALL.len()],
}

impl Default for Presses {
    fn default() -> Self {
        Self {
            menu: [false; GuiMenu::ALL.len()],
            play: false,
            window_control: [false; WindowControl::ALL.len()],
        }
    }
}

/// 屏幕空间界面层及其控件交互状态。
#[derive(Default)]
pub(super) struct Interface {
    pub(super) layer: Option<GuiLayer>,
    pub(super) sidebar: SidebarDrag,
    pub(super) presses: Presses,
}

/// 一帧 GUI 的显示模式：Play 模式隐藏编辑菜单，最大化时窗口按钮显示还原图标，
/// 窗口按钮的悬停与按下状态决定其底色。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct GuiMode {
    pub(super) maximized: bool,
    pub(super) hovered_window_control: Option<WindowControl>,
    pub(super) pressed_window_control: Option<WindowControl>,
}

/// 一帧 GUI 需要的世界与编辑状态；实体树的行借用场景快照中的名称。
pub(super) struct GuiFrame<'a> {
    pub(super) camera: &'a Camera,
    pub(super) fps: Option<f32>,
    pub(super) settings: PathTracingSettings,
    pub(super) mode: GuiMode,
    pub(super) entity_rows: Vec<EntityTreeRow<'a>>,
}

impl App {
    /// 指针下的窗口按钮。
    pub(super) fn window_control_under_cursor(&self) -> Option<WindowControl> {
        let position = self.window.cursor?;
        let gui = self.interface.layer.as_ref()?;
        gui.window_control_at(gui.logical_position([position.x, position.y]))
    }

    pub(super) fn window_control_at(&self, physical: [f64; 2]) -> Option<WindowControl> {
        let gui = self.interface.layer.as_ref()?;
        gui.window_control_at(gui.logical_position(physical))
    }

    /// 正在被按住的窗口按钮。
    pub(super) fn pressed_window_control(&self) -> Option<WindowControl> {
        WindowControl::ALL
            .into_iter()
            .find(|control| self.interface.presses.window_control[control.index()])
    }

    /// 处理侧栏手柄上的左键按下/抬起；返回 `true` 表示事件已被消费。
    pub(super) fn handle_sidebar_mouse(
        &mut self,
        button: MouseButton,
        state: ElementState,
        physical: [f64; 2],
    ) -> bool {
        if button != MouseButton::Left || self.world.camera.play_mode {
            return false;
        }
        match state {
            ElementState::Pressed => {
                let Some(gui) = self.interface.layer.as_ref() else {
                    return false;
                };
                let logical = gui.logical_position(physical);
                let Some(side) = gui.sidebar_handle_at(logical) else {
                    return false;
                };
                self.interface.sidebar.press = Some(SidebarPress {
                    side,
                    start_x: logical[0],
                    start_width: gui.sidebar_width(side),
                });
                true
            }
            ElementState::Released => {
                let pressed = self.interface.sidebar.press.take();
                let dragged = self.interface.sidebar.active.take();
                if pressed.is_none() && dragged.is_none() {
                    return false;
                }
                if let Some(gui) = &mut self.interface.layer {
                    gui.set_resizing_sidebar(None);
                }
                self.update_drag_cursor();
                true
            }
        }
    }

    /// 按键保持期间越过起点后开始拖动侧栏；返回 `true` 表示光标位移已被消费。
    pub(super) fn update_sidebar_drag(&mut self, physical: [f64; 2]) -> bool {
        let Some(press) = self.interface.sidebar.press else {
            return false;
        };
        let Some(gui) = self.interface.layer.as_ref() else {
            return false;
        };
        let logical = gui.logical_position(physical);
        if self.interface.sidebar.active.is_none() {
            if (logical[0] - press.start_x).abs() < 0.5 {
                return true;
            }
            self.interface.sidebar.active = Some(press.side);
            if let Some(gui) = &mut self.interface.layer {
                gui.set_resizing_sidebar(Some(press.side));
            }
            self.update_drag_cursor();
        }
        let delta = (logical[0] - press.start_x) as f32;
        let width = match press.side {
            SidebarSide::Left => press.start_width + delta,
            SidebarSide::Right => press.start_width - delta,
        };
        let Some(gui) = &mut self.interface.layer else {
            return true;
        };
        gui.set_sidebar_width(press.side, width);
        self.apply_viewport();
        true
    }

    pub(super) fn cancel_sidebar_drag(&mut self) {
        self.interface.sidebar.press = None;
        self.interface.sidebar.active = None;
        if let Some(gui) = &mut self.interface.layer {
            gui.set_resizing_sidebar(None);
        }
    }

    pub(super) fn sidebar_handle_under_cursor(&self) -> bool {
        let (Some(position), Some(gui)) = (self.window.cursor, self.interface.layer.as_ref())
        else {
            return false;
        };
        gui.sidebar_handle_at(gui.logical_position([position.x, position.y]))
            .is_some()
    }

    /// 执行菜单栏窗口按钮的动作；关闭按钮与系统关闭请求走同一条退出路径。
    pub(super) fn activate_window_control(
        &mut self,
        control: WindowControl,
        event_loop: &ActiveEventLoop,
    ) {
        let Some(window) = self.window.handle.as_ref().cloned() else {
            return;
        };
        match control {
            WindowControl::Minimize => window.set_minimized(true),
            WindowControl::Maximize => {
                let maximized = !window.is_maximized();
                window.set_maximized(maximized);
                self.window.maximized = maximized;
            }
            WindowControl::Close => {
                self.save_gui_state(true);
                self.shutdown_world();
                event_loop.exit();
                return;
            }
        }
        self.request_redraw();
    }

    pub(super) fn sync_camera_menu_focus(&mut self, was_open: bool) {
        let is_open = self
            .interface
            .layer
            .as_ref()
            .is_some_and(|gui| gui.menu_open(GuiMenu::Camera));
        if was_open != is_open {
            self.persistence.state.interface.camera_settings_menu.open = is_open;
            self.mark_gui_state_dirty(GuiStateSection::CameraSettingsMenu);
            self.request_redraw();
        }
    }

    /// 按滚轮行数调整菜单参数：摄像机参数发给世界任务，路径追踪参数就地生效。
    pub(super) fn handle_menu_wheel(&mut self, menu_event: MenuEvent, event: GuiInputEvent) {
        let GuiInputEvent::Wheel {
            delta: [_, vertical],
        } = event
        else {
            return;
        };
        match menu_event {
            MenuEvent::Row {
                menu: GuiMenu::Camera,
                row: 0,
            } => self.send_world_command(WorldCommand::AdjustBuildMoveDistance { steps: vertical }),
            MenuEvent::Row {
                menu: GuiMenu::Camera,
                row: 1,
            } => self.send_world_command(WorldCommand::AdjustVerticalFov { steps: vertical }),
            MenuEvent::Row {
                menu: GuiMenu::PathTracing,
                row,
            } => {
                let Some(parameter) = Parameter::from_row(row) else {
                    return;
                };
                if self.path_tracing.adjust(parameter, vertical) {
                    self.mark_gui_state_dirty(GuiStateSection::PathTracing);
                    self.request_redraw();
                }
            }
            _ => {}
        }
    }

    /// 最大化时去掉窗口调整区，让外壳内容铺满窗口；恢复时重新让出调整区，供边缘缩放与阴影使用。
    pub(super) fn sync_window_border(&mut self) {
        let border = if self.window.maximized {
            0.0
        } else {
            WINDOW_RESIZE_BORDER
        };
        let Some(gui) = &mut self.interface.layer else {
            return;
        };
        if gui.border() == border {
            return;
        }
        gui.set_border(border);
        self.apply_viewport();
        self.request_redraw();
    }
}

/// 绘制当前帧的全部屏幕空间 GUI；Play 模式下隐藏菜单与三向轴，外壳与实体树保留。
pub(super) fn draw_gui(gui: &mut GuiLayer, frame: GuiFrame<'_>) {
    let GuiFrame {
        camera,
        fps,
        settings,
        mode,
        entity_rows,
    } = frame;
    gui.begin_frame();
    profile_scope!("gui.shell", {
        gui.draw_shell();
        gui.draw_window_controls(WindowControlState {
            maximized: mode.maximized,
            hovered: mode.hovered_window_control,
            pressed: mode.pressed_window_control,
        });
        gui.draw_entity_tree(&entity_rows);
    });
    profile_scope!("gui.play_button", {
        gui.draw_play_button();
    });
    profile_scope!("gui.edit_modes", {
        gui.draw_edit_modes();
    });
    profile_scope!("gui.menus", {
        for menu in GuiMenu::ALL {
            gui.draw_menu_button(menu);
        }
        let move_speed = format!("{:.2}", camera.build_move_distance());
        let fovb = format!("{:.2}", camera.fovb());
        gui.draw_parameter_menu(
            GuiMenu::Camera,
            "Camera / Parameters",
            &[("Move speed", move_speed.as_str()), ("Fovb", fovb.as_str())],
        );
        let reflections = settings.reflections.to_string();
        let samples = settings.samples.to_string();
        let history = settings.history_cap.to_string();
        let blend_start = settings.converge_blend_start.to_string();
        let blend_span = settings.converge_blend_span.to_string();
        gui.draw_parameter_menu(
            GuiMenu::PathTracing,
            "Path Tracing / Parameters",
            &[
                ("Reflections", reflections.as_str()),
                ("Samples", samples.as_str()),
                ("History cap", history.as_str()),
                ("Converge blend", blend_start.as_str()),
                ("Blend ramp", blend_span.as_str()),
            ],
        );
    });
    profile_scope!("gui.status_bar", {
        gui.draw_world_render_fps(fps);
    });
}

pub(super) fn handle_button_activation(pressed: &mut bool, event: GuiInputEvent) -> bool {
    let GuiInputEvent::PointerButton {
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
mod tests;
