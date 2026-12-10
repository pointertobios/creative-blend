//! 窗口应用：优先路由输入到 GUI，再把未拦截的事件转换成世界命令。
//!
//! - 右键拖动：旋转摄像机视角。
//! - 中键拖动：上下左右平移摄像机。
//! - Build 模式滚轮：沿视线前后移动；左 Ctrl+滚轮调整垂直视场角。
//! - Play 模式滚轮：调整垂直视场角。
//! - 左上角摄像机菜单：调整 Build 滚轮位移与 FOVb。
//! - 左上角路径追踪菜单：滚轮依次调整反射次数、每像素采样次数、历史样本上限、交叉淡入起点与跨度。
//! - 路径追踪菜单的 `Devices` 行：打开设备分配悬浮窗，按占比把整屏像素行分给各显卡；
//!   Apply 提交并重启采样，Cancel 恢复为调整前的占比，只有右上角关闭按钮收起窗口。
//! - 右上角三向轴：GUI 非阻隔区域，指针事件继续传递给世界层。
//!
//! 平时使用 `ControlFlow::Wait` 只在输入或尺寸变化时重绘；滚轮移动尚未结束时
//! 切换到 `ControlFlow::Poll` 连续出帧，到位后回到等待。

use std::{
    collections::BTreeSet,
    sync::{Arc, RwLock},
    time::{Duration, Instant},
};

use tokio::{
    runtime::{Builder, Runtime},
    sync::mpsc::UnboundedSender,
    task::JoinHandle,
};
use winit::{
    application::ApplicationHandler,
    dpi::{LogicalSize, PhysicalPosition},
    event::{
        DeviceEvent, DeviceId, ElementState, KeyEvent, Modifiers, MouseButton, MouseScrollDelta,
        WindowEvent,
    },
    event_loop::{ActiveEventLoop, ControlFlow, EventLoopProxy},
    keyboard::{KeyCode, PhysicalKey},
    window::{CursorGrabMode, CursorIcon, Window, WindowId},
};

use crate::{
    camera::Camera,
    gui::{AllocationLayout, GuiInputEvent, GuiLayer, GuiMenu, MenuEvent},
    gui_state::{AllocationShare, GuiState, GuiStateSection, GuiStateStore},
    profile::{self, profile_scope},
    renderer::{
        Presenter, UserEvent,
        allocation::{DeviceAllocation, SamplingDevice, SamplingDeviceKind},
        path_tracer::{
            LatestFrame, MAX_CONVERGE_BLEND, MAX_HISTORY_CAP, MAX_REFLECTIONS, MAX_SAMPLES,
            MIN_CONVERGE_BLEND, MIN_CONVERGE_BLEND_SPAN, MIN_HISTORY_CAP, MIN_REFLECTIONS,
            MIN_SAMPLES, PathTracingSettings,
        },
    },
    selection::{Selection, pick_entity},
    world::{
        MeshModel, Model, MovementDirection, NormalSource, Reflection, ReflectionSource,
        SceneSnapshot, SharedScene, SharedView, Surface, Transform, ViewState, WorldCommand,
        WorldTaskSetup, spawn_world_task,
    },
};

const WINDOW_TITLE: &str = "creative-blend";
const INITIAL_SIZE: LogicalSize<u32> = LogicalSize::new(1280, 800);
const SCROLL_PIXELS_PER_LINE: f32 = 50.0;
const GUI_STATE_SAVE_DELAY: Duration = Duration::from_millis(500);
/// 每个滚轮行调整的每像素历史样本上限步长。
const HISTORY_CAP_STEP: u32 = 16;
/// 每个滚轮行调整的交叉淡入起止样本数步长。
const CONVERGE_BLEND_STEP: u32 = 16;

pub struct App {
    gui: Option<GuiLayer>,
    presenter: Option<Presenter>,
    view: SharedView,
    settings: Arc<RwLock<PathTracingSettings>>,
    allocation: Arc<RwLock<DeviceAllocation>>,
    allocation_editing: DeviceAllocation,
    allocation_drag: Option<usize>,
    latest_frame: Arc<RwLock<Option<LatestFrame>>>,
    /// 世界发布给业务层的场景快照，用于拾取与生成引导线。
    scene: SharedScene,
    selection: Selection,
    world_commands: Option<UnboundedSender<WorldCommand>>,
    world_runtime: Option<Runtime>,
    world_task: Option<JoinHandle<()>>,
    cursor: Option<PhysicalPosition<f64>>,
    world_drag_button: Option<MouseButton>,
    world_drag_started: bool,
    play_mode: bool,
    mouse_captured: bool,
    play_button_pressed: bool,
    menu_pressed: [bool; GuiMenu::ALL.len()],
    reflection_count: u32,
    reflection_wheel: f32,
    sample_count: u32,
    sample_wheel: f32,
    history_cap: u32,
    history_cap_wheel: f32,
    converge_blend_start: u32,
    converge_blend_start_wheel: f32,
    converge_blend_span: u32,
    converge_blend_span_wheel: f32,
    gui_state: GuiState,
    gui_state_store: Option<GuiStateStore>,
    dirty_gui_state_sections: BTreeSet<GuiStateSection>,
    gui_state_changed_at: Option<Instant>,
    modifiers: Modifiers,
    // 窗口必须最后声明：`Presenter`/世界任务持有的 GPU 与任务资源先于窗口析构。
    window: Option<Arc<Window>>,
    /// 仅用于把后台世界任务的重绘请求送回事件循环；单元测试不创建窗口时为 `None`。
    event_loop_proxy: Option<EventLoopProxy<UserEvent>>,
}

impl App {
    /// 创建应用；`event_loop_proxy` 把后台世界任务的重绘请求送回事件循环。
    pub fn new(event_loop_proxy: EventLoopProxy<UserEvent>) -> Self {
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
        let reflection_count = gui_state
            .path_tracing
            .reflections
            .clamp(MIN_REFLECTIONS, MAX_REFLECTIONS);
        let sample_count = gui_state
            .path_tracing
            .samples
            .clamp(MIN_SAMPLES, MAX_SAMPLES);
        let history_cap = gui_state
            .path_tracing
            .history_cap
            .clamp(MIN_HISTORY_CAP, MAX_HISTORY_CAP);
        let converge_blend_start = gui_state
            .path_tracing
            .converge_blend_start
            .clamp(MIN_CONVERGE_BLEND, MAX_CONVERGE_BLEND);
        let converge_blend_span = gui_state
            .path_tracing
            .converge_blend_span
            .clamp(MIN_CONVERGE_BLEND_SPAN, MAX_CONVERGE_BLEND);
        let settings = PathTracingSettings {
            reflections: reflection_count,
            samples: sample_count,
            history_cap,
            converge_blend_start,
            converge_blend_span,
        };
        let mut allocation = default_allocation();
        apply_stored_shares(&mut allocation, &gui_state.path_tracing.allocation);
        Self {
            gui: None,
            presenter: None,
            view: Arc::new(RwLock::new(ViewState::default())),
            settings: Arc::new(RwLock::new(settings)),
            allocation: Arc::new(RwLock::new(allocation.clone())),
            allocation_editing: allocation,
            allocation_drag: None,
            latest_frame: Arc::new(RwLock::new(None)),
            scene: Arc::new(RwLock::new(Arc::new(SceneSnapshot::default()))),
            selection: Selection::default(),
            world_commands: None,
            world_runtime: None,
            world_task: None,
            cursor: None,
            world_drag_button: None,
            world_drag_started: false,
            play_mode: false,
            mouse_captured: false,
            play_button_pressed: false,
            menu_pressed: [false; GuiMenu::ALL.len()],
            reflection_count,
            reflection_wheel: 0.0,
            sample_count,
            sample_wheel: 0.0,
            history_cap,
            history_cap_wheel: 0.0,
            converge_blend_start,
            converge_blend_start_wheel: 0.0,
            converge_blend_span,
            converge_blend_span_wheel: 0.0,
            gui_state,
            gui_state_store,
            dirty_gui_state_sections: BTreeSet::new(),
            gui_state_changed_at: None,
            modifiers: Modifiers::default(),
            window: None,
            event_loop_proxy: Some(event_loop_proxy),
        }
    }
}

/// 尚未枚举适配器时的默认分配：单显卡独占。
fn default_allocation() -> DeviceAllocation {
    DeviceAllocation::new(vec![SamplingDevice {
        id: "gpu:0".to_owned(),
        name: "GPU".to_owned(),
        kind: SamplingDeviceKind::Gpu,
        share: 1.0,
    }])
}

fn initial_world_commands() -> [WorldCommand; 3] {
    let mut ground = MeshModel::unit_cube();
    ground.surface = Surface {
        normals: NormalSource::Flat,
        reflections: ReflectionSource::Uniform(Reflection::Gaussian {
            sigma: [0.6, 0.6],
            reflectance: [1.0; 3],
        }),
    };
    let mut sphere = MeshModel::uv_sphere(48, 64);
    sphere.surface.reflections = ReflectionSource::Uniform(Reflection::Specular {
        reflectance: [0.99, 0.99, 0.99],
    });
    [
        WorldCommand::CreateEntity {
            parent: None,
            model: Model::Mesh(ground),
            transform: Transform {
                translation: [0.0, -0.5, 0.0],
                scale: [10.0, 1.0, 10.0],
                ..Transform::default()
            },
        },
        WorldCommand::CreateEntity {
            parent: None,
            model: Model::Mesh(MeshModel::unit_cube()),
            transform: Transform {
                translation: [0.0, 0.6, 0.0],
                ..Transform::default()
            },
        },
        WorldCommand::CreateEntity {
            parent: None,
            model: Model::Mesh(sphere),
            transform: Transform {
                translation: [1.5, 0.5, 1.0],
                ..Transform::default()
            },
        },
    ]
}

impl ApplicationHandler<UserEvent> for App {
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
        {
            let mut view = self.view.write().unwrap();
            view.camera.resize(size.width, size.height);
            if let Err(error) = view.camera.restore_gui_settings(&self.gui_state.camera) {
                log::error!("无法恢复摄像机设置，使用默认值：{error}");
                self.gui_state.camera = Default::default();
            }
            view.width = size.width;
            view.height = size.height;
        }
        let mut gui = GuiLayer::with_scale_factor(size.width, size.height, window.scale_factor());
        gui.set_menu_open(
            GuiMenu::Camera,
            self.gui_state.interface.camera_settings_menu.open,
        );
        self.gui = Some(gui);
        let (presenter, backend, adapters) = profile_scope!("renderer.init", {
            Presenter::new(window.clone(), self.latest_frame.clone())
        });
        self.presenter = Some(presenter);
        let mut allocation = build_allocation(
            adapters
                .iter()
                .map(|entry| (entry.id.clone(), entry.name.clone(), entry.device.is_some())),
        );
        apply_stored_shares(&mut allocation, &self.gui_state.path_tracing.allocation);
        *self.allocation.write().unwrap() = allocation.clone();
        self.allocation_editing = allocation;
        let gpu_workers: Vec<_> = adapters
            .iter()
            .filter_map(|entry| {
                entry.device.as_ref().map(|(device, queue)| {
                    (
                        entry.id.clone(),
                        device.clone(),
                        queue.clone(),
                        entry.presenting,
                    )
                })
            })
            .collect();

        let (world_commands, world_command_receiver) = tokio::sync::mpsc::unbounded_channel();
        self.world_commands = Some(world_commands);
        let event_loop_proxy = self
            .event_loop_proxy
            .clone()
            .expect("窗口创建后应持有事件循环代理");
        let runtime = profile_scope!("world_runtime.init", {
            Builder::new_multi_thread()
                .enable_all()
                .build()
                .expect("无法创建世界 Tokio runtime")
        });
        let world_task = spawn_world_task(
            &runtime,
            WorldTaskSetup {
                backend,
                gpu_workers,
                view: self.view.clone(),
                scene: self.scene.clone(),
                settings: self.settings.clone(),
                allocation: self.allocation.clone(),
                latest_frame: self.latest_frame.clone(),
                event_loop_proxy,
                initial_commands: initial_world_commands().to_vec(),
            },
            world_command_receiver,
        );
        self.world_runtime = Some(runtime);
        self.world_task = Some(world_task);
        self.window = Some(window);
        self.request_redraw();
    }

    fn user_event(&mut self, _event_loop: &ActiveEventLoop, event: UserEvent) {
        match event {
            UserEvent::RequestRedraw => self.request_redraw(),
        }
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
                self.shutdown_world();
                self.save_gui_state(true);
                event_loop.exit();
            }
            WindowEvent::Resized(size) => {
                profile_scope!("app.resize", {
                    if let Some(presenter) = &mut self.presenter {
                        presenter.resize(size.width, size.height);
                    }
                    {
                        let mut view = self.view.write().unwrap();
                        view.camera.resize(size.width, size.height);
                        view.width = size.width;
                        view.height = size.height;
                    }
                    if let Some(gui) = &mut self.gui {
                        gui.resize(size.width, size.height);
                    }
                    self.request_redraw();
                });
            }
            WindowEvent::ScaleFactorChanged { scale_factor, .. } => {
                if let Some(gui) = &mut self.gui {
                    gui.set_scale_factor(scale_factor);
                }
                self.request_redraw();
            }
            WindowEvent::RedrawRequested => {
                profile_scope!("frame", {
                    profile::frame_mark();
                    let scene = self.scene.read().unwrap().clone();
                    if self.selection.observe_scene(&scene) {
                        self.refresh_guides();
                    }
                    let settings = self.path_tracing_settings();
                    let fps = self
                        .latest_frame
                        .read()
                        .unwrap()
                        .as_ref()
                        .map(|frame| frame.fps);
                    if let Some(gui) = &mut self.gui {
                        let view = self.view.read().unwrap();
                        let allocation_open = gui.allocation_panel_open();
                        let allocation = &self.allocation_editing;
                        profile_scope!("gui.build", {
                            draw_gui(
                                gui,
                                &view.camera,
                                fps,
                                settings,
                                self.play_mode,
                                allocation,
                                allocation_open,
                            );
                        });
                    }
                    if let Some(presenter) = &mut self.presenter {
                        profile_scope!("present", {
                            presenter.render(self.gui.as_ref());
                        });
                    }
                });
            }
            WindowEvent::MouseInput { state, button, .. } => {
                let position = self
                    .cursor
                    .map_or([-1.0, -1.0], |position| [position.x, position.y]);
                let camera_menu_was_open = self
                    .gui
                    .as_ref()
                    .is_some_and(|gui| gui.menu_open(GuiMenu::Camera));
                let (gui_blocked, play_button_events, menu_events) = if self.play_mode {
                    (false, Vec::new(), Vec::new())
                } else if let Some(gui) = &mut self.gui {
                    let blocked =
                        gui.route_event(position, GuiInputEvent::MouseInput { button, state });
                    (
                        blocked,
                        gui.take_play_button_events(),
                        gui.take_menu_events(),
                    )
                } else {
                    (false, Vec::new(), Vec::new())
                };
                self.sync_camera_menu_focus(camera_menu_was_open);
                if !self.play_mode && self.handle_allocation_mouse(button, state, position) {
                    self.request_redraw();
                    return;
                }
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
                    let mut toggles = [false; GuiMenu::ALL.len()];
                    let mut open_allocation = false;
                    for (menu_event, event) in menu_events {
                        match menu_event {
                            MenuEvent::Toggle(menu) => {
                                toggles[menu.index()] |= handle_menu_button_event(
                                    &mut self.menu_pressed[menu.index()],
                                    event,
                                );
                            }
                            MenuEvent::Row {
                                menu: GuiMenu::PathTracing,
                                row: 5,
                            } => {
                                if matches!(
                                    event,
                                    GuiInputEvent::MouseInput {
                                        button: MouseButton::Left,
                                        state: ElementState::Released,
                                    }
                                ) {
                                    open_allocation = true;
                                }
                            }
                            MenuEvent::Row { .. } => {}
                        }
                    }
                    if open_allocation {
                        self.open_allocation_panel();
                    }
                    if state == ElementState::Released {
                        self.menu_pressed = [false; GuiMenu::ALL.len()];
                    }
                    for menu in GuiMenu::ALL {
                        if !toggles[menu.index()] {
                            continue;
                        }
                        let open = self.gui.as_ref().is_some_and(|gui| !gui.menu_open(menu));
                        if let Some(gui) = &mut self.gui {
                            gui.set_menu_open(menu, open);
                        }
                        if menu == GuiMenu::Camera {
                            self.gui_state.interface.camera_settings_menu.open = open;
                            self.mark_gui_state_dirty(GuiStateSection::CameraSettingsMenu);
                        }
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
                if !self.play_mode && button == MouseButton::Left && state == ElementState::Pressed
                {
                    self.select_at_cursor();
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                let previous = self.cursor.replace(position);
                if self.play_mode {
                    return;
                }
                if self.allocation_drag.is_some() {
                    self.update_allocation_drag([position.x, position.y]);
                    self.request_redraw();
                    return;
                }
                let camera_menu_was_open = self
                    .gui
                    .as_ref()
                    .is_some_and(|gui| gui.menu_open(GuiMenu::Camera));
                let gui_blocked = self.gui.as_mut().is_some_and(|gui| {
                    let pointer = [position.x, position.y];
                    let hit_play_button = gui.play_button_contains(pointer);
                    let blocked =
                        gui.route_event(pointer, GuiInputEvent::CursorMoved { position: pointer });
                    if hit_play_button {
                        gui.take_play_button_events();
                    }
                    gui.take_menu_events();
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
                self.menu_pressed = [false; GuiMenu::ALL.len()];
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
                let camera_menu_was_open = self
                    .gui
                    .as_ref()
                    .is_some_and(|gui| gui.menu_open(GuiMenu::Camera));
                let (gui_blocked, menu_events) = if !self.play_mode {
                    self.gui.as_mut().map_or((false, Vec::new()), |gui| {
                        let blocked = gui.route_event(
                            position,
                            GuiInputEvent::MouseWheel {
                                delta: [horizontal, vertical],
                            },
                        );
                        gui.take_play_button_events();
                        (blocked, gui.take_menu_events())
                    })
                } else {
                    (false, Vec::new())
                };
                self.sync_camera_menu_focus(camera_menu_was_open);
                if gui_blocked {
                    for (menu_event, event) in menu_events {
                        self.handle_menu_wheel(menu_event, event);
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
        if let Some(changed_at) = self.gui_state_changed_at {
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
            self.refresh_guides();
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
        self.menu_pressed = [false; GuiMenu::ALL.len()];
        self.send_world_command(WorldCommand::SetPlayMode(true));
        if let Some(gui) = &mut self.gui {
            for menu in GuiMenu::ALL {
                gui.set_menu_open(menu, false);
            }
            gui.clear_focus();
        }
        self.capture_play_mouse();
        self.refresh_guides();
        self.request_redraw();
    }

    /// 用光标射线在世界里拾取实体；点到空处清空选中。目前最多选中一个实体。
    fn select_at_cursor(&mut self) {
        let Some(position) = self.cursor else {
            return;
        };
        let ray = {
            let view = self.view.read().unwrap();
            if view.width == 0 || view.height == 0 {
                return;
            }
            let uv = glam::Vec2::new(
                position.x as f32 / view.width as f32,
                position.y as f32 / view.height as f32,
            );
            view.camera.ray(uv, view.width as f32 / view.height as f32)
        };
        let scene = self.scene.read().unwrap().clone();
        self.selection.click(pick_entity(&scene, ray.0, ray.1));
        self.refresh_guides();
        self.request_redraw();
    }

    /// 把选中实体的引导线交给世界；Play 模式不显示任何引导线。
    fn refresh_guides(&mut self) {
        let scene = self.scene.read().unwrap().clone();
        let segments = self.selection.displayed_guides(&scene, self.play_mode);
        self.send_world_command(WorldCommand::SetGuides { segments });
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

    fn send_world_command(&mut self, command: WorldCommand) {
        match &command {
            WorldCommand::AdjustVerticalFov { steps } if *steps != 0.0 => {
                self.mark_gui_state_dirty(GuiStateSection::CameraLens);
            }
            WorldCommand::AdjustBuildMoveDistance { steps } if *steps != 0.0 => {
                self.mark_gui_state_dirty(GuiStateSection::CameraBuild);
            }
            _ => {}
        }
        if let Some(sender) = &self.world_commands {
            let _ = sender.send(command);
        }
    }

    fn send_world_commands(&mut self, commands: impl IntoIterator<Item = WorldCommand>) -> bool {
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
        let camera_menu_was_open = self
            .gui
            .as_ref()
            .is_some_and(|gui| gui.menu_open(GuiMenu::Camera));
        if let Some(gui) = &mut self.gui {
            gui.clear_focus();
        }
        self.sync_camera_menu_focus(camera_menu_was_open);
        self.send_world_commands(commands);
        self.request_redraw();
    }

    /// 通知世界任务停止并等待其结束（最多等待一个路径追踪帧），随后丢弃 runtime。
    fn shutdown_world(&mut self) {
        if let Some(sender) = self.world_commands.take() {
            let _ = sender.send(WorldCommand::Stop);
        }
        let Some(runtime) = self.world_runtime.take() else {
            return;
        };
        if let Some(task) = self.world_task.take() {
            let _ = runtime.block_on(task);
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
        let is_open = self
            .gui
            .as_ref()
            .is_some_and(|gui| gui.menu_open(GuiMenu::Camera));
        if was_open != is_open {
            self.gui_state.interface.camera_settings_menu.open = is_open;
            self.mark_gui_state_dirty(GuiStateSection::CameraSettingsMenu);
            self.request_redraw();
        }
    }

    /// 按滚轮行数调整每条采样路径的反射次数，不足一格的滚动量累加到下一次。
    fn handle_menu_wheel(&mut self, menu_event: MenuEvent, event: GuiInputEvent) {
        let GuiInputEvent::MouseWheel {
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
                row: 0,
            } => self.adjust_reflection_count(vertical),
            MenuEvent::Row {
                menu: GuiMenu::PathTracing,
                row: 1,
            } => self.adjust_sample_count(vertical),
            MenuEvent::Row {
                menu: GuiMenu::PathTracing,
                row: 2,
            } => self.adjust_history_cap(vertical),
            MenuEvent::Row {
                menu: GuiMenu::PathTracing,
                row: 3,
            } => self.adjust_converge_blend_start(vertical),
            MenuEvent::Row {
                menu: GuiMenu::PathTracing,
                row: 4,
            } => self.adjust_converge_blend_span(vertical),
            _ => {}
        }
    }

    fn adjust_reflection_count(&mut self, steps: f32) {
        self.reflection_wheel += steps;
        let whole = self.reflection_wheel.trunc();
        if whole == 0.0 {
            return;
        }
        self.reflection_wheel -= whole;
        let count = (self.reflection_count as i64 + whole as i64)
            .clamp(MIN_REFLECTIONS as i64, MAX_REFLECTIONS as i64) as u32;
        if count != self.reflection_count {
            self.reflection_count = count;
            self.publish_settings();
            self.mark_gui_state_dirty(GuiStateSection::PathTracing);
            self.request_redraw();
        }
    }

    /// 按滚轮行数调整每像素采样次数，每行 1 次，不足一行的滚动量累加到下一次。
    fn adjust_sample_count(&mut self, steps: f32) {
        self.sample_wheel += steps;
        let whole = self.sample_wheel.trunc();
        if whole == 0.0 {
            return;
        }
        self.sample_wheel -= whole;
        let count = (self.sample_count as i64 + whole as i64)
            .clamp(MIN_SAMPLES as i64, MAX_SAMPLES as i64) as u32;
        if count != self.sample_count {
            self.sample_count = count;
            self.publish_settings();
            self.mark_gui_state_dirty(GuiStateSection::PathTracing);
            self.request_redraw();
        }
    }

    /// 按滚轮行数调整每像素历史样本上限，每行 `HISTORY_CAP_STEP`，不足一行的滚动量累加到下一次。
    fn adjust_history_cap(&mut self, steps: f32) {
        self.history_cap_wheel += steps;
        let whole = self.history_cap_wheel.trunc();
        if whole == 0.0 {
            return;
        }
        self.history_cap_wheel -= whole;
        let count = (self.history_cap as i64 + whole as i64 * i64::from(HISTORY_CAP_STEP))
            .clamp(MIN_HISTORY_CAP as i64, MAX_HISTORY_CAP as i64) as u32;
        if count != self.history_cap {
            self.history_cap = count;
            self.publish_settings();
            self.mark_gui_state_dirty(GuiStateSection::PathTracing);
            self.request_redraw();
        }
    }

    /// 按滚轮行数调整交叉淡入起点（精确累积样本数），不足一行的滚动量累加到下一次。
    fn adjust_converge_blend_start(&mut self, steps: f32) {
        self.converge_blend_start_wheel += steps;
        let whole = self.converge_blend_start_wheel.trunc();
        if whole == 0.0 {
            return;
        }
        self.converge_blend_start_wheel -= whole;
        let count = (self.converge_blend_start as i64
            + whole as i64 * i64::from(CONVERGE_BLEND_STEP))
        .clamp(MIN_CONVERGE_BLEND as i64, MAX_CONVERGE_BLEND as i64) as u32;
        if count != self.converge_blend_start {
            self.converge_blend_start = count;
            self.publish_settings();
            self.mark_gui_state_dirty(GuiStateSection::PathTracing);
            self.request_redraw();
        }
    }

    /// 按滚轮行数调整交叉淡入跨度（样本数），不足一行的滚动量累加到下一次。
    fn adjust_converge_blend_span(&mut self, steps: f32) {
        self.converge_blend_span_wheel += steps;
        let whole = self.converge_blend_span_wheel.trunc();
        if whole == 0.0 {
            return;
        }
        self.converge_blend_span_wheel -= whole;
        let count = (self.converge_blend_span as i64
            + whole as i64 * i64::from(CONVERGE_BLEND_STEP))
        .clamp(MIN_CONVERGE_BLEND_SPAN as i64, MAX_CONVERGE_BLEND as i64)
            as u32;
        if count != self.converge_blend_span {
            self.converge_blend_span = count;
            self.publish_settings();
            self.mark_gui_state_dirty(GuiStateSection::PathTracing);
            self.request_redraw();
        }
    }

    fn publish_settings(&self) {
        *self.settings.write().unwrap() = self.path_tracing_settings();
    }

    fn path_tracing_settings(&self) -> PathTracingSettings {
        PathTracingSettings {
            reflections: self.reflection_count,
            samples: self.sample_count,
            history_cap: self.history_cap,
            converge_blend_start: self.converge_blend_start,
            converge_blend_span: self.converge_blend_span,
        }
    }

    fn save_gui_state(&mut self, force: bool) -> bool {
        let sections = if force {
            vec![
                GuiStateSection::CameraLens,
                GuiStateSection::CameraBuild,
                GuiStateSection::CameraSettingsMenu,
                GuiStateSection::PathTracing,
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

        self.gui_state.camera = self.view.read().unwrap().camera.gui_settings();
        self.gui_state.path_tracing.reflections = self.reflection_count;
        self.gui_state.path_tracing.samples = self.sample_count;
        self.gui_state.path_tracing.history_cap = self.history_cap;
        self.gui_state.path_tracing.converge_blend_start = self.converge_blend_start;
        self.gui_state.path_tracing.converge_blend_span = self.converge_blend_span;
        self.gui_state.path_tracing.allocation =
            allocation_shares(&self.allocation.read().unwrap());
        if let Some(gui) = &self.gui {
            self.gui_state.interface.camera_settings_menu.open = gui.menu_open(GuiMenu::Camera);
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

    fn open_allocation_panel(&mut self) {
        self.allocation_drag = None;
        self.allocation_editing = self.allocation.read().unwrap().clone();
        if let Some(gui) = &mut self.gui {
            gui.set_allocation_device_count(self.allocation_editing.devices.len());
            gui.set_allocation_panel_open(true);
        }
        self.request_redraw();
    }

    fn close_allocation_panel(&mut self) {
        self.allocation_drag = None;
        if let Some(gui) = &mut self.gui {
            gui.set_allocation_panel_open(false);
        }
        self.request_redraw();
    }

    fn apply_allocation(&mut self) {
        *self.allocation.write().unwrap() = self.allocation_editing.clone();
        self.mark_gui_state_dirty(GuiStateSection::PathTracing);
    }

    fn cancel_allocation(&mut self) {
        self.allocation_editing = self.allocation.read().unwrap().clone();
    }

    /// 处理设备分配子窗口内的鼠标按下/抬起；返回 `true` 表示事件已被消费。
    fn handle_allocation_mouse(
        &mut self,
        button: MouseButton,
        state: ElementState,
        physical: [f64; 2],
    ) -> bool {
        if button != MouseButton::Left {
            return false;
        }
        let Some(gui) = self.gui.as_ref() else {
            return false;
        };
        if !gui.allocation_panel_open() {
            return false;
        }
        let logical = gui.logical_position(physical);
        let count = self.allocation_editing.devices.len();
        let layout = gui.allocation_layout(count);
        match state {
            ElementState::Pressed => {
                if rect_contains(&layout.close, logical) {
                    self.close_allocation_panel();
                    return true;
                }
                if rect_contains(&layout.apply, logical) {
                    self.apply_allocation();
                    self.request_redraw();
                    return true;
                }
                if rect_contains(&layout.cancel, logical) {
                    self.cancel_allocation();
                    self.request_redraw();
                    return true;
                }
                if let Some(index) = slider_index_at(&layout, &self.allocation_editing, logical) {
                    self.allocation_drag = Some(index);
                    self.update_allocation_from_pointer(logical);
                    self.request_redraw();
                    return true;
                }
                rect_contains(&layout.panel, logical)
            }
            ElementState::Released => {
                if self.allocation_drag.take().is_some() {
                    return true;
                }
                rect_contains(&layout.panel, logical)
            }
        }
    }

    fn update_allocation_drag(&mut self, physical: [f64; 2]) {
        let Some(gui) = self.gui.as_ref() else {
            return;
        };
        let logical = gui.logical_position(physical);
        self.update_allocation_from_pointer(logical);
    }

    fn update_allocation_from_pointer(&mut self, logical: [f64; 2]) {
        let Some(index) = self.allocation_drag else {
            return;
        };
        let Some(gui) = self.gui.as_ref() else {
            return;
        };
        let count = self.allocation_editing.devices.len();
        let layout = gui.allocation_layout(count);
        let Some(track) = layout.tracks.get(index) else {
            return;
        };
        if track.width <= 0.0 {
            return;
        }
        let value = ((logical[0] as f32 - track.x) / track.width).clamp(0.0, 1.0);
        self.allocation_editing.set_share(index, value);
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

fn rect_contains(rect: &crate::gui::GuiRect, point: [f64; 2]) -> bool {
    rect.contains(point)
}

fn slider_index_at(
    layout: &AllocationLayout,
    allocation: &DeviceAllocation,
    point: [f64; 2],
) -> Option<usize> {
    for (index, track) in layout.tracks.iter().enumerate() {
        let Some(device) = allocation.devices.get(index) else {
            continue;
        };
        if !device.adjustable() {
            continue;
        }
        let top = track.y - 6.0;
        let bottom = track.y + track.height + 6.0;
        if point[0] >= track.x as f64
            && point[0] < (track.x + track.width) as f64
            && point[1] >= top as f64
            && point[1] < bottom as f64
        {
            return Some(index);
        }
    }
    None
}

fn allocation_shares(allocation: &DeviceAllocation) -> Vec<AllocationShare> {
    allocation
        .devices
        .iter()
        .filter(|device| device.adjustable())
        .map(|device| AllocationShare {
            id: device.id.clone(),
            share: device.share,
        })
        .collect()
}

/// 按枚举结果生成默认分配：所有能参与计算的显卡平分整屏像素行。
fn build_allocation(gpus: impl IntoIterator<Item = (String, String, bool)>) -> DeviceAllocation {
    let mut devices: Vec<SamplingDevice> = gpus
        .into_iter()
        .map(|(id, name, computes)| SamplingDevice {
            id,
            name,
            kind: if computes {
                SamplingDeviceKind::Gpu
            } else {
                SamplingDeviceKind::UnavailableGpu
            },
            share: 0.0,
        })
        .collect();
    let computing = devices
        .iter()
        .filter(|device| device.kind == SamplingDeviceKind::Gpu)
        .count();
    if computing == 0 {
        devices.insert(
            0,
            SamplingDevice {
                id: "gpu:0".to_owned(),
                name: "GPU".to_owned(),
                kind: SamplingDeviceKind::Gpu,
                share: 1.0,
            },
        );
    } else {
        let share = 1.0 / computing as f32;
        for device in &mut devices {
            if device.kind == SamplingDeviceKind::Gpu {
                device.share = share;
            }
        }
    }
    DeviceAllocation::new(devices)
}

fn apply_stored_shares(allocation: &mut DeviceAllocation, stored: &[AllocationShare]) {
    for device in &mut allocation.devices {
        if let Some(saved) = stored.iter().find(|saved| saved.id == device.id) {
            device.share = saved.share;
        }
    }
    allocation.normalize();
}

/// 绘制当前帧的全部屏幕空间 GUI；Play 模式下隐藏菜单与三向轴。
fn draw_gui(
    gui: &mut GuiLayer,
    camera: &Camera,
    fps: Option<f32>,
    settings: PathTracingSettings,
    play_mode: bool,
    allocation: &DeviceAllocation,
    allocation_open: bool,
) {
    gui.begin_frame();
    if !play_mode {
        profile_scope!("gui.orientation_axis", {
            gui.draw_orientation_axis(camera);
        });
        profile_scope!("gui.play_button", {
            gui.draw_play_button();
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
                    ("Devices", "open"),
                ],
            );
            if allocation_open {
                gui.set_allocation_device_count(allocation.devices.len());
                gui.draw_allocation_panel(allocation);
            }
        });
    }
    profile_scope!("gui.fps_overlay", {
        gui.draw_world_render_fps(fps);
    });
}

fn handle_menu_button_event(pressed: &mut bool, event: GuiInputEvent) -> bool {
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
    use crate::renderer::path_tracer::{
        DEFAULT_CONVERGE_BLEND_SPAN, DEFAULT_CONVERGE_BLEND_START, DEFAULT_HISTORY_CAP,
        DEFAULT_SAMPLES,
    };

    /// 两块显卡各占一半的分配，用于检查多显卡的拖动与提交行为。
    fn two_gpu_allocation() -> DeviceAllocation {
        build_allocation(vec![
            ("gpu:0".to_owned(), "A".to_owned(), true),
            ("gpu:1".to_owned(), "B".to_owned(), true),
        ])
    }

    #[test]
    fn play_mode_sends_no_guide_segments() {
        let (world_commands, mut receiver) = tokio::sync::mpsc::unbounded_channel();
        let mut app = test_app(None);
        app.world_commands = Some(world_commands);
        let id = crate::world::EntityId::from_index(0);
        let positions = [
            glam::Vec3::new(-1.0, 0.0, -2.0),
            glam::Vec3::new(1.0, 0.0, -2.0),
            glam::Vec3::new(0.0, 1.0, -2.0),
        ];
        *app.scene.write().unwrap() = Arc::new(SceneSnapshot {
            revision: 1,
            entities: Arc::from([crate::world::EntityMesh {
                id,
                positions: Arc::from(positions),
                indices: Arc::from([0, 1, 2]),
            }]),
        });
        app.selection.click(Some(id));

        app.play_mode = true;
        app.refresh_guides();
        assert!(matches!(
            receiver.try_recv(),
            Ok(WorldCommand::SetGuides { segments }) if segments.is_empty()
        ));

        app.play_mode = false;
        app.refresh_guides();
        assert!(matches!(
            receiver.try_recv(),
            Ok(WorldCommand::SetGuides { segments }) if segments.len() == 3
        ));
    }

    fn test_app(gui: Option<GuiLayer>) -> App {
        let (world_commands, _world_command_receiver) = tokio::sync::mpsc::unbounded_channel();
        App {
            gui,
            presenter: None,
            view: Arc::new(RwLock::new(ViewState::default())),
            settings: Arc::new(RwLock::new(PathTracingSettings {
                reflections: MIN_REFLECTIONS,
                samples: DEFAULT_SAMPLES,
                history_cap: DEFAULT_HISTORY_CAP,
                converge_blend_start: DEFAULT_CONVERGE_BLEND_START,
                converge_blend_span: DEFAULT_CONVERGE_BLEND_SPAN,
            })),
            allocation: Arc::new(RwLock::new(default_allocation())),
            allocation_editing: default_allocation(),
            allocation_drag: None,
            latest_frame: Arc::new(RwLock::new(None)),
            scene: Arc::new(RwLock::new(Arc::new(SceneSnapshot::default()))),
            selection: Selection::default(),
            world_commands: Some(world_commands),
            world_runtime: None,
            world_task: None,
            window: None,
            event_loop_proxy: None,
            cursor: None,
            world_drag_button: None,
            world_drag_started: false,
            play_mode: false,
            mouse_captured: false,
            play_button_pressed: false,
            menu_pressed: [false; GuiMenu::ALL.len()],
            reflection_count: MIN_REFLECTIONS,
            reflection_wheel: 0.0,
            sample_count: DEFAULT_SAMPLES,
            sample_wheel: 0.0,
            history_cap: DEFAULT_HISTORY_CAP,
            history_cap_wheel: 0.0,
            converge_blend_start: DEFAULT_CONVERGE_BLEND_START,
            converge_blend_start_wheel: 0.0,
            converge_blend_span: DEFAULT_CONVERGE_BLEND_SPAN,
            converge_blend_span_wheel: 0.0,
            gui_state: GuiState::default(),
            gui_state_store: None,
            dirty_gui_state_sections: BTreeSet::new(),
            gui_state_changed_at: None,
            modifiers: Modifiers::default(),
        }
    }

    #[test]
    fn reflection_count_accumulates_fractional_scroll_and_saturates() {
        let mut app = test_app(None);

        app.adjust_reflection_count(0.5);
        assert_eq!(app.reflection_count, MIN_REFLECTIONS);
        app.adjust_reflection_count(0.5);
        assert_eq!(app.reflection_count, MIN_REFLECTIONS + 1);

        app.adjust_reflection_count(1000.0);
        assert_eq!(app.reflection_count, MAX_REFLECTIONS);
        app.adjust_reflection_count(-1000.0);
        assert_eq!(app.reflection_count, MIN_REFLECTIONS);
    }

    #[test]
    fn sample_count_accumulates_fractional_scroll_and_saturates() {
        let mut app = test_app(None);

        app.adjust_sample_count(0.5);
        assert_eq!(app.sample_count, DEFAULT_SAMPLES);
        app.adjust_sample_count(0.5);
        assert_eq!(app.sample_count, DEFAULT_SAMPLES + 1);

        app.adjust_sample_count(100000.0);
        assert_eq!(app.sample_count, MAX_SAMPLES);
        app.adjust_sample_count(-100000.0);
        assert_eq!(app.sample_count, MIN_SAMPLES);
    }

    #[test]
    fn history_cap_accumulates_fractional_scroll_and_saturates() {
        let mut app = test_app(None);
        assert_eq!(app.history_cap, DEFAULT_HISTORY_CAP);

        app.adjust_history_cap(0.5);
        assert_eq!(app.history_cap, DEFAULT_HISTORY_CAP);
        app.adjust_history_cap(0.5);
        assert_eq!(app.history_cap, DEFAULT_HISTORY_CAP + HISTORY_CAP_STEP);

        app.adjust_history_cap(100000.0);
        assert_eq!(app.history_cap, MAX_HISTORY_CAP);
        app.adjust_history_cap(-100000.0);
        assert_eq!(app.history_cap, MIN_HISTORY_CAP);
    }

    #[test]
    fn converge_blend_start_accumulates_fractional_scroll_and_saturates() {
        let mut app = test_app(None);
        assert_eq!(app.converge_blend_start, DEFAULT_CONVERGE_BLEND_START);

        app.adjust_converge_blend_start(0.5);
        assert_eq!(app.converge_blend_start, DEFAULT_CONVERGE_BLEND_START);
        app.adjust_converge_blend_start(0.5);
        assert_eq!(
            app.converge_blend_start,
            DEFAULT_CONVERGE_BLEND_START + CONVERGE_BLEND_STEP
        );

        app.adjust_converge_blend_start(100000.0);
        assert_eq!(app.converge_blend_start, MAX_CONVERGE_BLEND);
        app.adjust_converge_blend_start(-100000.0);
        assert_eq!(app.converge_blend_start, MIN_CONVERGE_BLEND);
    }

    #[test]
    fn converge_blend_span_accumulates_fractional_scroll_and_saturates() {
        let mut app = test_app(None);
        assert_eq!(app.converge_blend_span, DEFAULT_CONVERGE_BLEND_SPAN);

        app.adjust_converge_blend_span(0.5);
        assert_eq!(app.converge_blend_span, DEFAULT_CONVERGE_BLEND_SPAN);
        app.adjust_converge_blend_span(0.5);
        assert_eq!(
            app.converge_blend_span,
            DEFAULT_CONVERGE_BLEND_SPAN + CONVERGE_BLEND_STEP
        );

        app.adjust_converge_blend_span(100000.0);
        assert_eq!(app.converge_blend_span, MAX_CONVERGE_BLEND);
        app.adjust_converge_blend_span(-100000.0);
        assert_eq!(app.converge_blend_span, MIN_CONVERGE_BLEND_SPAN);
    }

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
        let mut app = test_app(Some(gui));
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
    fn menu_button_activates_only_after_matching_left_release() {
        let mut pressed = false;
        assert!(!handle_menu_button_event(
            &mut pressed,
            GuiInputEvent::MouseInput {
                button: MouseButton::Right,
                state: ElementState::Pressed,
            },
        ));
        assert!(!handle_menu_button_event(
            &mut pressed,
            GuiInputEvent::MouseInput {
                button: MouseButton::Left,
                state: ElementState::Pressed,
            },
        ));
        assert!(handle_menu_button_event(
            &mut pressed,
            GuiInputEvent::MouseInput {
                button: MouseButton::Left,
                state: ElementState::Released,
            },
        ));
        assert!(!pressed);
    }
    #[test]
    fn allocation_drag_scales_other_devices_proportionally() {
        let mut app = test_app(Some(GuiLayer::new(800, 600)));
        *app.allocation.write().unwrap() = two_gpu_allocation();
        app.open_allocation_panel();
        let count = app.allocation_editing.devices.len();
        let layout = app.gui.as_ref().unwrap().allocation_layout(count);
        let track = layout.tracks[0];
        let physical = [
            (track.x + track.width * 0.8) as f64,
            (track.y + track.height * 0.5) as f64,
        ];
        assert!(app.handle_allocation_mouse(MouseButton::Left, ElementState::Pressed, physical));
        let shares: Vec<f32> = app
            .allocation_editing
            .devices
            .iter()
            .map(|device| device.share)
            .collect();
        assert!((shares[0] - 0.8).abs() < 0.05, "dragged share {shares:?}");
        assert!((shares.iter().sum::<f32>() - 1.0).abs() < 1e-4);
        assert!(app.allocation_drag.is_some());
        assert!(app.handle_allocation_mouse(MouseButton::Left, ElementState::Released, physical));
        assert!(app.allocation_drag.is_none());
    }

    #[test]
    fn default_allocation_splits_rows_evenly_across_computing_gpus() {
        let allocation = build_allocation(vec![
            ("gpu:0".to_owned(), "A".to_owned(), true),
            ("gpu:1".to_owned(), "B".to_owned(), true),
            ("gpu:2".to_owned(), "C".to_owned(), false),
        ]);
        assert!((allocation.devices[0].share - 0.5).abs() < 1e-6);
        assert!((allocation.devices[1].share - 0.5).abs() < 1e-6);
        assert_eq!(allocation.devices[2].share, 0.0, "不可用显卡不参与分配");
        assert_eq!(allocation.devices.len(), 3);
    }

    #[test]
    fn allocation_apply_commits_and_cancel_reverts() {
        let mut app = test_app(Some(GuiLayer::new(800, 600)));
        *app.allocation.write().unwrap() = two_gpu_allocation();
        app.open_allocation_panel();
        app.allocation_editing.set_share(0, 0.5);
        app.cancel_allocation();
        assert_eq!(app.allocation_editing, *app.allocation.read().unwrap());

        app.allocation_editing.set_share(0, 1.0);
        app.apply_allocation();
        assert_eq!(*app.allocation.read().unwrap(), app.allocation_editing);
        assert_eq!(
            app.allocation.read().unwrap().devices[1].share,
            0.0,
            "另一块显卡的占比应为 0"
        );
    }
}
