//! 窗口应用：优先路由输入到 GUI，再把未拦截的事件转换成世界命令。
//!
//! - 右键拖动：旋转摄像机视角。
//! - 中键拖动：上下左右平移摄像机。
//! - Build 模式滚轮：沿视线前后移动；左 Ctrl+滚轮调整垂直视场角。
//! - Play 模式滚轮：调整垂直视场角。
//! - 工具栏摄像机菜单：调整 Build 滚轮位移与 FOVb。
//! - 工具栏路径追踪菜单：滚轮依次调整反射次数、每像素采样次数、历史样本上限、交叉淡入起点与跨度。
//! - 路径追踪菜单的 `Devices` 行：打开设备分配悬浮窗，按占比把视口像素行分给各显卡；
//!   Apply 提交并重启采样，Cancel 恢复为调整前的占比，只有右上角关闭按钮收起窗口。
//! - 世界画在视口中：顶部是菜单栏与工具栏，底部是状态栏，左右是可通过手柄拖拽调整宽度的侧栏。
//! - 左侧栏是实体树：点击行选中对应实体，行高亮与视口拾取保持同步。
//! - 首启场景由实体创建命令组成；球体的父实体由快照里的 `Cube` 解析，成为立方体的子物体。
//! - 三向轴悬浮在视口右上角，视口本身是非阻隔区域，指针事件继续传递给世界层。
//! - 窗口关闭系统装饰：菜单栏同时充当标题栏，空白处拖动窗口，右端是最小化、最大化、关闭按钮；
//!   窗口四边与四角的自绘热区通过系统拖动完成缩放。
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
    dpi::{LogicalSize, PhysicalPosition, PhysicalSize},
    event::{
        DeviceEvent, DeviceId, ElementState, KeyEvent, Modifiers, MouseButton, MouseScrollDelta,
        WindowEvent,
    },
    event_loop::{ActiveEventLoop, ControlFlow, EventLoopProxy},
    keyboard::{KeyCode, PhysicalKey},
    window::{CursorGrabMode, CursorIcon, ResizeDirection, Window, WindowId},
};

use crate::{
    camera::Camera,
    gui::{
        AllocationLayout, EntityTreeRow, GuiInputEvent, GuiLayer, GuiMenu, MenuEvent, SidebarSide,
        WindowControl, WindowControlState,
    },
    gui_state::{AllocationShare, GuiState, GuiStateSection, GuiStateStore, WindowGeometry},
    profile::{self, profile_scope},
    renderer::{
        Presenter, UserEvent, Viewport,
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
/// 自绘窗口边框的拖拽缩放热区宽度（逻辑像素）。
const WINDOW_RESIZE_BORDER: f64 = 6.0;
/// 菜单栏移动窗口或边缘缩放从按下到启动所需的最小位移（物理像素）。
const WINDOW_DRAG_THRESHOLD: f64 = 2.0;

/// 侧栏手柄按下但尚未开始拖动的状态；按键保持期间出现位移后才进入拖动。
#[derive(Clone, Copy)]
struct SidebarPress {
    side: SidebarSide,
    start_x: f64,
    start_width: f32,
}

/// 菜单栏或窗口边缘按下后等待位移再启动的系统窗口操作。
#[derive(Clone, Copy)]
enum WindowDragPress {
    Move {
        start: [f64; 2],
    },
    Resize {
        direction: ResizeDirection,
        start: [f64; 2],
    },
}

/// 一帧 GUI 的显示模式：Play 模式隐藏编辑菜单，最大化时窗口按钮显示还原图标，
/// 窗口按钮的悬停与按下状态决定其底色。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct GuiMode {
    play_mode: bool,
    maximized: bool,
    hovered_window_control: Option<WindowControl>,
    pressed_window_control: Option<WindowControl>,
}

/// 等待父实体出现后再创建的子实体；`sent` 表示命令已发出、等待快照确认。
struct PendingEntity {
    parent_name: &'static str,
    name: &'static str,
    model: MeshModel,
    transform: Transform,
    sent: bool,
}

pub struct App {
    gui: Option<GuiLayer>,
    presenter: Option<Presenter>,
    view: SharedView,
    settings: Arc<RwLock<PathTracingSettings>>,
    allocation: Arc<RwLock<DeviceAllocation>>,
    allocation_editing: DeviceAllocation,
    allocation_drag: Option<usize>,
    sidebar_press: Option<SidebarPress>,
    sidebar_drag: Option<SidebarSide>,
    pending_entities: Vec<PendingEntity>,
    window_press: Option<WindowDragPress>,
    window_drag_active: bool,
    window_control_pressed: [bool; WindowControl::ALL.len()],
    maximized: bool,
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
    /// 窗口创建参数：有保存的几何时恢复位置与大小，否则使用初始尺寸。
    ///
    /// 平台不支持通过参数设置位置时（如 Wayland）该位置被忽略。
    fn window_attributes(&self) -> winit::window::WindowAttributes {
        let attributes = Window::default_attributes()
            .with_title(WINDOW_TITLE)
            .with_decorations(false);
        match self.gui_state.window {
            Some(geometry) => attributes
                .with_inner_size(PhysicalSize::new(
                    geometry.width.max(1),
                    geometry.height.max(1),
                ))
                .with_position(PhysicalPosition::new(geometry.x, geometry.y)),
            None => attributes.with_inner_size(INITIAL_SIZE),
        }
    }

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
            sidebar_press: None,
            sidebar_drag: None,
            pending_entities: Vec::new(),
            window_press: None,
            window_drag_active: false,
            window_control_pressed: [false; WindowControl::ALL.len()],
            maximized: false,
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

/// 首启场景里的根实体；父子关系由 [`pending_entities`] 在父实体出现后补上。
fn initial_world_commands() -> [WorldCommand; 2] {
    let mut ground = MeshModel::unit_cube();
    ground.surface = Surface {
        normals: NormalSource::Flat,
        reflections: ReflectionSource::Uniform(Reflection::Gaussian {
            sigma: [0.6, 0.6],
            reflectance: [1.0; 3],
        }),
    };
    [
        WorldCommand::CreateEntity {
            parent: None,
            name: "Ground".to_owned(),
            model: Model::Mesh(ground),
            transform: Transform {
                translation: [0.0, -0.5, 0.0],
                scale: [10.0, 1.0, 10.0],
                ..Transform::default()
            },
        },
        WorldCommand::CreateEntity {
            parent: None,
            name: "Cube".to_owned(),
            model: Model::Mesh(MeshModel::unit_cube()),
            transform: Transform {
                translation: [0.0, 0.6, 0.0],
                ..Transform::default()
            },
        },
    ]
}

/// 首启场景里等待父实体出现后再创建的子实体；局部变换让球贴在立方体旁的地面上。
///
/// 父实体由世界分配 id，业务层只能从场景快照读到，因此这条命令要等快照里出现 `Cube`
/// 之后才发出。
fn pending_entities() -> Vec<PendingEntity> {
    let mut sphere = MeshModel::uv_sphere(48, 64);
    sphere.surface.reflections = ReflectionSource::Uniform(Reflection::Specular {
        reflectance: [0.99, 0.99, 0.99],
    });
    vec![PendingEntity {
        parent_name: "Cube",
        name: "Sphere",
        model: sphere,
        transform: Transform {
            translation: [1.5, -0.1, 1.0],
            ..Transform::default()
        },
        sent: false,
    }]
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
                .create_window(self.window_attributes())
                .expect("无法创建窗口"),
        );
        let size = window.inner_size();
        let mut gui = GuiLayer::with_scale_factor(size.width, size.height, window.scale_factor());
        gui.set_menu_open(
            GuiMenu::Camera,
            self.gui_state.interface.camera_settings_menu.open,
        );
        let viewport = gui.viewport_physical();
        {
            let mut view = self.view.write().unwrap();
            view.camera.resize(viewport[2], viewport[3]);
            if let Err(error) = view.camera.restore_gui_settings(&self.gui_state.camera) {
                log::error!("无法恢复摄像机设置，使用默认值：{error}");
                self.gui_state.camera = Default::default();
            }
            view.width = viewport[2];
            view.height = viewport[3];
        }
        self.gui = Some(gui);
        let (presenter, backend, adapters) = profile_scope!("renderer.init", {
            Presenter::new(window.clone(), self.latest_frame.clone())
        });
        self.presenter = Some(presenter);
        self.apply_viewport();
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
        self.pending_entities = pending_entities();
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
                    if size.width > 0 && size.height > 0 {
                        if let Some(presenter) = &mut self.presenter {
                            presenter.resize(size.width, size.height);
                        }
                        if let Some(gui) = &mut self.gui {
                            gui.resize(size.width, size.height);
                        }
                        self.apply_viewport();
                        self.mark_gui_state_dirty(GuiStateSection::Window);
                        self.request_redraw();
                    }
                });
            }
            WindowEvent::Moved(_) => {
                self.mark_gui_state_dirty(GuiStateSection::Window);
            }
            WindowEvent::ScaleFactorChanged { scale_factor, .. } => {
                if let Some(gui) = &mut self.gui {
                    gui.set_scale_factor(scale_factor);
                }
                self.apply_viewport();
                self.request_redraw();
            }
            WindowEvent::RedrawRequested => {
                profile_scope!("frame", {
                    profile::frame_mark();
                    let scene = self.scene.read().unwrap().clone();
                    self.spawn_pending_entities(&scene);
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
                    self.maximized = self
                        .window
                        .as_ref()
                        .is_some_and(|window| window.is_maximized());
                    let maximized = self.maximized;
                    let hovered_window_control = if self.play_mode {
                        None
                    } else {
                        self.window_control_under_cursor()
                    };
                    let pressed_window_control = self.pressed_window_control();
                    let entity_rows: Vec<EntityTreeRow<'_>> = scene
                        .nodes
                        .iter()
                        .map(|node| EntityTreeRow {
                            name: &node.name,
                            depth: node.depth,
                            selected: self.selection.is_selected(node.id),
                        })
                        .collect();
                    if let Some(gui) = &mut self.gui {
                        let view = self.view.read().unwrap();
                        let allocation_open = gui.allocation_panel_open();
                        let allocation = &self.allocation_editing;
                        profile_scope!("gui.build", {
                            draw_gui(
                                gui,
                                GuiFrame {
                                    camera: &view.camera,
                                    fps,
                                    settings,
                                    mode: GuiMode {
                                        play_mode: self.play_mode,
                                        maximized,
                                        hovered_window_control,
                                        pressed_window_control,
                                    },
                                    allocation,
                                    allocation_open,
                                    entity_rows,
                                },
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
                if button == MouseButton::Left && !self.play_mode && self.cursor.is_some() {
                    match state {
                        ElementState::Pressed => {
                            if let Some(direction) = self.window_resize_direction(position) {
                                self.window_press = Some(WindowDragPress::Resize {
                                    direction,
                                    start: position,
                                });
                                self.request_redraw();
                                return;
                            }
                        }
                        ElementState::Released => {
                            self.window_press = None;
                            self.window_drag_active = false;
                        }
                    }
                }
                let camera_menu_was_open = self
                    .gui
                    .as_ref()
                    .is_some_and(|gui| gui.menu_open(GuiMenu::Camera));
                let (gui_blocked, play_button_events, menu_events, window_events, tree_events) =
                    if self.play_mode {
                        (false, Vec::new(), Vec::new(), Vec::new(), Vec::new())
                    } else if let Some(gui) = &mut self.gui {
                        let blocked =
                            gui.route_event(position, GuiInputEvent::MouseInput { button, state });
                        (
                            blocked,
                            gui.take_play_button_events(),
                            gui.take_menu_events(),
                            gui.take_window_control_events(),
                            gui.take_entity_tree_events(),
                        )
                    } else {
                        (false, Vec::new(), Vec::new(), Vec::new(), Vec::new())
                    };
                self.sync_camera_menu_focus(camera_menu_was_open);
                if !self.play_mode && self.handle_allocation_mouse(button, state, position) {
                    self.request_redraw();
                    return;
                }
                if self.handle_sidebar_mouse(button, state, position) {
                    self.request_redraw();
                    return;
                }
                if button == MouseButton::Left && !self.play_mode {
                    let mut selected = false;
                    for (row, event) in tree_events {
                        if matches!(
                            event,
                            GuiInputEvent::MouseInput {
                                button: MouseButton::Left,
                                state: ElementState::Pressed,
                            }
                        ) {
                            selected |= self.select_tree_row(row);
                        }
                    }
                    if selected {
                        self.request_redraw();
                    }
                }
                if button == MouseButton::Left && !self.play_mode {
                    let mut activated = None;
                    for (control, event) in window_events {
                        if handle_button_activation(
                            &mut self.window_control_pressed[control.index()],
                            event,
                        ) {
                            activated = Some(control);
                        }
                    }
                    if state == ElementState::Released && self.pressed_window_control().is_some() {
                        self.window_control_pressed = [false; WindowControl::ALL.len()];
                        self.request_redraw();
                    }
                    if let Some(control) = activated {
                        self.activate_window_control(control, event_loop);
                        return;
                    }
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
                                toggles[menu.index()] |= handle_button_activation(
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
                if button == MouseButton::Left
                    && state == ElementState::Pressed
                    && !self.play_mode
                    && let Some(gui) = &self.gui
                    && gui.window_drag_area_at(gui.logical_position(position))
                {
                    self.window_press = Some(WindowDragPress::Move { start: position });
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
                let hover_changed = self.window_control_under_cursor()
                    != previous
                        .and_then(|previous| self.window_control_at([previous.x, previous.y]));
                if hover_changed {
                    self.request_redraw();
                }
                if self.window_drag_active {
                    return;
                }
                if self.window_press.is_some() {
                    self.update_window_drag([position.x, position.y]);
                    return;
                }
                self.update_drag_cursor();
                if self.allocation_drag.is_some() {
                    self.update_allocation_drag([position.x, position.y]);
                    self.request_redraw();
                    return;
                }
                if self.update_sidebar_drag([position.x, position.y]) {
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
                    gui.take_window_control_events();
                    gui.take_entity_tree_events();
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
            WindowEvent::CursorLeft { .. } => {
                self.cursor = None;
                self.update_drag_cursor();
            }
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
                self.window_control_pressed = [false; WindowControl::ALL.len()];
                self.world_drag_button = None;
                self.world_drag_started = false;
                self.cancel_sidebar_drag();
                self.window_press = None;
                self.window_drag_active = false;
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
                        gui.take_window_control_events();
                        gui.take_entity_tree_events();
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
        self.cancel_sidebar_drag();
        self.window_press = None;
        self.window_drag_active = false;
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
        let Some(gui) = self.gui.as_ref() else {
            return;
        };
        let [origin_x, origin_y, width, height] = gui.viewport_physical();
        let local_x = position.x - origin_x as f64;
        let local_y = position.y - origin_y as f64;
        if local_x < 0.0 || local_y < 0.0 || local_x >= width as f64 || local_y >= height as f64 {
            return;
        }
        let uv = glam::Vec2::new(
            local_x as f32 / width as f32,
            local_y as f32 / height as f32,
        );
        let ray = {
            let view = self.view.read().unwrap();
            view.camera.ray(uv, width as f32 / height as f32)
        };
        let scene = self.scene.read().unwrap().clone();
        self.selection.click(pick_entity(&scene, ray.0, ray.1));
        self.refresh_guides();
        self.request_redraw();
    }

    /// 父实体出现在快照后为其待创建的子实体发送创建命令；子实体出现后移出队列。
    ///
    /// 同一子实体只发送一次命令，重复的帧不会造成重复创建。
    fn spawn_pending_entities(&mut self, scene: &SceneSnapshot) {
        if self.pending_entities.is_empty() {
            return;
        }
        self.pending_entities
            .retain(|pending| !scene.nodes.iter().any(|node| node.name == pending.name));
        let mut commands = Vec::new();
        for pending in &mut self.pending_entities {
            if pending.sent {
                continue;
            }
            let Some(parent) = scene
                .nodes
                .iter()
                .find(|node| node.name == pending.parent_name)
            else {
                continue;
            };
            pending.sent = true;
            commands.push(WorldCommand::CreateEntity {
                parent: Some(parent.id),
                name: pending.name.to_owned(),
                model: Model::Mesh(pending.model.clone()),
                transform: pending.transform,
            });
        }
        self.send_world_commands(commands);
    }

    /// 选中实体树第 `row` 行对应的实体；返回 `false` 表示该行没有实体。
    fn select_tree_row(&mut self, row: usize) -> bool {
        let scene = self.scene.read().unwrap().clone();
        let Some(node) = scene.nodes.get(row) else {
            return false;
        };
        self.selection.click(Some(node.id));
        self.refresh_guides();
        true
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
                .gui
                .as_ref()
                .map_or(0.0, |gui| gui.viewport_physical()[3] as f32),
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
                GuiStateSection::Window,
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

        if let Some(geometry) = self.window_geometry() {
            self.gui_state.window = Some(geometry);
        }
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

    /// 窗口当前的位置与大小；尺寸为 0（最小化）或平台不提供位置时不返回。
    fn window_geometry(&self) -> Option<WindowGeometry> {
        let window = self.window.as_ref()?;
        let size = window.inner_size();
        let position = window.inner_position().ok();
        stored_window_geometry(
            position.map(|position| [position.x, position.y]),
            [size.width, size.height],
        )
    }

    /// 指针下的窗口按钮。
    fn window_control_under_cursor(&self) -> Option<WindowControl> {
        let position = self.cursor?;
        let gui = self.gui.as_ref()?;
        gui.window_control_at(gui.logical_position([position.x, position.y]))
    }

    fn window_control_at(&self, physical: [f64; 2]) -> Option<WindowControl> {
        let gui = self.gui.as_ref()?;
        gui.window_control_at(gui.logical_position(physical))
    }

    /// 正在被按住的窗口按钮。
    fn pressed_window_control(&self) -> Option<WindowControl> {
        WindowControl::ALL
            .into_iter()
            .find(|control| self.window_control_pressed[control.index()])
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

    /// 当前指针应显示的光标：拖动窗口或侧栏手柄时显示对应的调整光标。
    fn pointer_icon(&self) -> CursorIcon {
        if self.sidebar_drag.is_some() {
            return CursorIcon::ColResize;
        }
        if self.world_drag_started && self.world_drag_button == Some(MouseButton::Middle) {
            return CursorIcon::Grabbing;
        }
        let Some(position) = self.cursor else {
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

    fn sidebar_handle_under_cursor(&self) -> bool {
        let (Some(position), Some(gui)) = (self.cursor, self.gui.as_ref()) else {
            return false;
        };
        gui.sidebar_handle_at(gui.logical_position([position.x, position.y]))
            .is_some()
    }

    fn update_drag_cursor(&self) {
        if let Some(window) = &self.window {
            window.set_cursor(self.pointer_icon());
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

    /// 世界只按视口尺寸渲染；呈现层把画面画进视口，GUI 占据其余区域。
    fn apply_viewport(&mut self) {
        let Some(gui) = self.gui.as_ref() else {
            return;
        };
        let [x, y, width, height] = gui.viewport_physical();
        {
            let mut view = self.view.write().unwrap();
            view.camera.resize(width, height);
            view.width = width;
            view.height = height;
        }
        if let Some(presenter) = &mut self.presenter {
            presenter.set_viewport(Viewport {
                x,
                y,
                width,
                height,
            });
        }
    }

    /// 处理侧栏手柄上的左键按下/抬起；返回 `true` 表示事件已被消费。
    fn handle_sidebar_mouse(
        &mut self,
        button: MouseButton,
        state: ElementState,
        physical: [f64; 2],
    ) -> bool {
        if button != MouseButton::Left || self.play_mode {
            return false;
        }
        match state {
            ElementState::Pressed => {
                let Some(gui) = self.gui.as_ref() else {
                    return false;
                };
                let logical = gui.logical_position(physical);
                let Some(side) = gui.sidebar_handle_at(logical) else {
                    return false;
                };
                self.sidebar_press = Some(SidebarPress {
                    side,
                    start_x: logical[0],
                    start_width: gui.sidebar_width(side),
                });
                true
            }
            ElementState::Released => {
                let pressed = self.sidebar_press.take();
                let dragged = self.sidebar_drag.take();
                if pressed.is_none() && dragged.is_none() {
                    return false;
                }
                if let Some(gui) = &mut self.gui {
                    gui.set_resizing_sidebar(None);
                }
                self.update_drag_cursor();
                true
            }
        }
    }

    /// 按键保持期间越过起点后开始拖动侧栏；返回 `true` 表示光标位移已被消费。
    fn update_sidebar_drag(&mut self, physical: [f64; 2]) -> bool {
        let Some(press) = self.sidebar_press else {
            return false;
        };
        let Some(gui) = self.gui.as_ref() else {
            return false;
        };
        let logical = gui.logical_position(physical);
        if self.sidebar_drag.is_none() {
            if (logical[0] - press.start_x).abs() < 0.5 {
                return true;
            }
            self.sidebar_drag = Some(press.side);
            if let Some(gui) = &mut self.gui {
                gui.set_resizing_sidebar(Some(press.side));
            }
            self.update_drag_cursor();
        }
        let delta = (logical[0] - press.start_x) as f32;
        let width = match press.side {
            SidebarSide::Left => press.start_width + delta,
            SidebarSide::Right => press.start_width - delta,
        };
        let Some(gui) = &mut self.gui else {
            return true;
        };
        gui.set_sidebar_width(press.side, width);
        self.apply_viewport();
        true
    }

    fn cancel_sidebar_drag(&mut self) {
        self.sidebar_press = None;
        self.sidebar_drag = None;
        if let Some(gui) = &mut self.gui {
            gui.set_resizing_sidebar(None);
        }
    }

    /// 执行菜单栏窗口按钮的动作；关闭按钮与系统关闭请求走同一条退出路径。
    fn activate_window_control(&mut self, control: WindowControl, event_loop: &ActiveEventLoop) {
        let Some(window) = self.window.as_ref().cloned() else {
            return;
        };
        match control {
            WindowControl::Minimize => window.set_minimized(true),
            WindowControl::Maximize => {
                let maximized = !window.is_maximized();
                window.set_maximized(maximized);
                self.maximized = maximized;
            }
            WindowControl::Close => {
                self.shutdown_world();
                self.save_gui_state(true);
                event_loop.exit();
                return;
            }
        }
        self.request_redraw();
    }

    /// 按键保持期间越过阈值后启动系统窗口移动或缩放；返回 `true` 表示光标位移已被消费。
    ///
    /// 系统拖动期间由窗口管理器接管指针，调用返回后即视为操作结束。
    fn update_window_drag(&mut self, physical: [f64; 2]) -> bool {
        let Some(press) = self.window_press else {
            return false;
        };
        let (start, resize) = match press {
            WindowDragPress::Move { start } => (start, None),
            WindowDragPress::Resize { direction, start } => (start, Some(direction)),
        };
        if (physical[0] - start[0]).hypot(physical[1] - start[1]) < WINDOW_DRAG_THRESHOLD {
            return true;
        }
        self.window_press = None;
        let Some(window) = self.window.as_ref().cloned() else {
            return true;
        };
        self.window_drag_active = true;
        let result = match resize {
            Some(direction) => window.drag_resize_window(direction),
            None => window.drag_window(),
        };
        self.window_drag_active = false;
        if let Err(error) = result {
            log::warn!("无法启动系统窗口操作：{error}");
        }
        self.update_drag_cursor();
        true
    }

    /// 指针落在自绘窗口边框上时返回系统缩放方向；窗口最大化时边框不参与缩放。
    fn window_resize_direction(&self, physical: [f64; 2]) -> Option<ResizeDirection> {
        let window = self.window.as_ref()?;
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
    let border = WINDOW_RESIZE_BORDER * scale_factor;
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

/// 按枚举结果生成默认分配：所有能参与计算的显卡平分视口像素行。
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

/// 一帧 GUI 需要的世界与编辑状态；实体树的行借用场景快照中的名称。
struct GuiFrame<'a> {
    camera: &'a Camera,
    fps: Option<f32>,
    settings: PathTracingSettings,
    mode: GuiMode,
    allocation: &'a DeviceAllocation,
    allocation_open: bool,
    entity_rows: Vec<EntityTreeRow<'a>>,
}

/// 绘制当前帧的全部屏幕空间 GUI；Play 模式下隐藏菜单与三向轴，外壳与实体树保留。
fn draw_gui(gui: &mut GuiLayer, frame: GuiFrame<'_>) {
    let GuiFrame {
        camera,
        fps,
        settings,
        mode,
        allocation,
        allocation_open,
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
    if !mode.play_mode {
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
    profile_scope!("gui.status_bar", {
        gui.draw_world_render_fps(fps);
    });
}

fn handle_button_activation(pressed: &mut bool, event: GuiInputEvent) -> bool {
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
            nodes: Arc::from([crate::world::SceneNode {
                id,
                name: "Entity".to_owned(),
                depth: 0,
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
            sidebar_press: None,
            sidebar_drag: None,
            pending_entities: Vec::new(),
            window_press: None,
            window_drag_active: false,
            window_control_pressed: [false; WindowControl::ALL.len()],
            maximized: false,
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
    fn button_activation_requires_matching_left_release() {
        let mut pressed = false;
        assert!(!handle_button_activation(
            &mut pressed,
            GuiInputEvent::MouseInput {
                button: MouseButton::Right,
                state: ElementState::Pressed,
            },
        ));
        assert!(!handle_button_activation(
            &mut pressed,
            GuiInputEvent::MouseInput {
                button: MouseButton::Left,
                state: ElementState::Pressed,
            },
        ));
        assert!(handle_button_activation(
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

    fn sidebar_handle_center(app: &App, side: SidebarSide) -> [f64; 2] {
        let handle = app.gui.as_ref().unwrap().shell().handle(side);
        [
            (handle.x + handle.width * 0.5) as f64,
            (handle.y + handle.height * 0.5) as f64,
        ]
    }

    #[test]
    fn sidebar_resize_starts_only_after_the_pointer_moves_while_pressed() {
        let mut app = test_app(Some(GuiLayer::new(1280, 800)));
        let position = sidebar_handle_center(&app, SidebarSide::Left);
        let pressed_before = app.gui.as_ref().unwrap().sidebar_width(SidebarSide::Left);

        assert!(app.handle_sidebar_mouse(MouseButton::Left, ElementState::Pressed, position));
        assert!(app.sidebar_drag.is_none());
        assert_eq!(
            app.gui.as_ref().unwrap().sidebar_width(SidebarSide::Left),
            pressed_before
        );

        assert!(app.update_sidebar_drag(position));
        assert!(app.sidebar_drag.is_none());

        let moved = [position[0] + 40.0, position[1]];
        assert!(app.update_sidebar_drag(moved));
        assert_eq!(app.sidebar_drag, Some(SidebarSide::Left));
        assert_eq!(
            app.gui.as_ref().unwrap().sidebar_width(SidebarSide::Left),
            280.0
        );
        assert_eq!(app.view.read().unwrap().width, 1280 - 280 - 240 - 16);
        let [_, _, width, height] = app.gui.as_ref().unwrap().viewport_physical();
        assert_eq!(app.view.read().unwrap().width, width);
        assert_eq!(app.view.read().unwrap().height, height);

        assert!(app.handle_sidebar_mouse(MouseButton::Left, ElementState::Released, moved));
        assert!(app.sidebar_press.is_none());
        assert!(app.sidebar_drag.is_none());
    }

    #[test]
    fn right_sidebar_widens_when_dragged_toward_the_viewport() {
        let mut app = test_app(Some(GuiLayer::new(1280, 800)));
        let position = sidebar_handle_center(&app, SidebarSide::Right);

        assert!(app.handle_sidebar_mouse(MouseButton::Left, ElementState::Pressed, position));
        assert!(app.update_sidebar_drag([position[0] - 50.0, position[1]]));
        assert_eq!(
            app.gui.as_ref().unwrap().sidebar_width(SidebarSide::Right),
            290.0
        );
        assert_eq!(
            app.gui.as_ref().unwrap().sidebar_width(SidebarSide::Left),
            240.0
        );
    }

    #[test]
    fn pressing_the_viewport_does_not_start_a_sidebar_drag() {
        let mut app = test_app(Some(GuiLayer::new(1280, 800)));
        let shell = app.gui.as_ref().unwrap().shell();
        let position = [
            (shell.viewport.x + shell.viewport.width * 0.5) as f64,
            (shell.viewport.y + shell.viewport.height * 0.5) as f64,
        ];

        assert!(!app.handle_sidebar_mouse(MouseButton::Left, ElementState::Pressed, position));
        assert!(app.sidebar_press.is_none());
    }

    fn move_cursor_to(app: &mut App, physical: [f64; 2]) {
        app.cursor = Some(PhysicalPosition::new(physical[0], physical[1]));
    }

    #[test]
    fn window_control_hover_and_press_state_follow_the_pointer_and_button() {
        let mut app = test_app(Some(GuiLayer::new(1280, 800)));
        let close = app
            .gui
            .as_ref()
            .unwrap()
            .shell()
            .window_button(WindowControl::Close);
        move_cursor_to(&mut app, [(close.x + 2.0) as f64, (close.y + 2.0) as f64]);
        assert_eq!(
            app.window_control_under_cursor(),
            Some(WindowControl::Close)
        );

        move_cursor_to(&mut app, [400.0, 400.0]);
        assert_eq!(app.window_control_under_cursor(), None);
        assert_eq!(app.pressed_window_control(), None);

        app.window_control_pressed[WindowControl::Close.index()] = true;
        assert_eq!(app.pressed_window_control(), Some(WindowControl::Close));
    }

    #[test]
    fn hovering_a_sidebar_handle_shows_the_resize_cursor() {
        let mut app = test_app(Some(GuiLayer::new(1280, 800)));
        let handle = app.gui.as_ref().unwrap().shell().handle(SidebarSide::Right);
        move_cursor_to(
            &mut app,
            [(handle.x + 1.0) as f64, (handle.y + 40.0) as f64],
        );
        assert_eq!(app.pointer_icon(), CursorIcon::ColResize);

        let sidebar = app.gui.as_ref().unwrap().shell().right_sidebar;
        move_cursor_to(
            &mut app,
            [
                (sidebar.x + sidebar.width * 0.5) as f64,
                (sidebar.y + 40.0) as f64,
            ],
        );
        assert_eq!(app.pointer_icon(), CursorIcon::Default);

        let viewport = app.gui.as_ref().unwrap().shell().viewport;
        move_cursor_to(
            &mut app,
            [(viewport.x + 20.0) as f64, (viewport.y + 20.0) as f64],
        );
        assert_eq!(app.pointer_icon(), CursorIcon::Default);
    }

    #[test]
    fn dragging_a_sidebar_keeps_the_resize_cursor_away_from_the_handle() {
        let mut app = test_app(Some(GuiLayer::new(1280, 800)));
        move_cursor_to(&mut app, [400.0, 400.0]);
        app.sidebar_drag = Some(SidebarSide::Left);

        assert_eq!(app.pointer_icon(), CursorIcon::ColResize);
    }

    #[test]
    fn window_resize_direction_covers_edges_corners_and_the_interior() {
        use ResizeDirection::{
            East, North, NorthEast, NorthWest, South, SouthEast, SouthWest, West,
        };

        let size = [1000.0, 800.0];
        assert_eq!(resize_direction_at(size, 1.0, [3.0, 400.0]), Some(West));
        assert_eq!(resize_direction_at(size, 1.0, [997.0, 400.0]), Some(East));
        assert_eq!(resize_direction_at(size, 1.0, [500.0, 3.0]), Some(North));
        assert_eq!(resize_direction_at(size, 1.0, [500.0, 797.0]), Some(South));
        assert_eq!(resize_direction_at(size, 1.0, [2.0, 2.0]), Some(NorthWest));
        assert_eq!(
            resize_direction_at(size, 1.0, [998.0, 2.0]),
            Some(NorthEast)
        );
        assert_eq!(
            resize_direction_at(size, 1.0, [2.0, 798.0]),
            Some(SouthWest)
        );
        assert_eq!(
            resize_direction_at(size, 1.0, [998.0, 798.0]),
            Some(SouthEast)
        );
        assert_eq!(resize_direction_at(size, 1.0, [500.0, 400.0]), None);
        assert_eq!(resize_direction_at(size, 1.0, [-3.0, 400.0]), None);
        assert_eq!(resize_direction_at(size, 1.0, [1000.0, 400.0]), None);

        assert_eq!(resize_direction_at(size, 2.0, [10.0, 400.0]), Some(West));
        assert_eq!(resize_direction_at(size, 2.0, [13.0, 400.0]), None);
    }

    #[test]
    fn window_move_wait_for_movement_before_starting() {
        let mut app = test_app(Some(GuiLayer::new(1280, 800)));
        app.window_press = Some(WindowDragPress::Move {
            start: [10.0, 10.0],
        });

        assert!(app.update_window_drag([10.5, 10.5]));
        assert!(app.window_press.is_some());
        assert!(!app.window_drag_active);

        assert!(app.update_window_drag([20.0, 10.0]));
        assert!(app.window_press.is_none());
        assert!(!app.window_drag_active);
    }

    fn scene_with_nodes(nodes: &[(&str, u32)]) -> Arc<SceneSnapshot> {
        Arc::new(SceneSnapshot {
            revision: 1,
            entities: Arc::from([]),
            nodes: nodes
                .iter()
                .enumerate()
                .map(|(index, (name, depth))| crate::world::SceneNode {
                    id: crate::world::EntityId::from_index(index as u32),
                    name: (*name).to_owned(),
                    depth: *depth,
                })
                .collect(),
        })
    }

    #[test]
    fn tree_rows_select_the_entity_at_the_same_index() {
        let mut app = test_app(Some(GuiLayer::new(1280, 800)));
        let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();
        app.world_commands = Some(sender);
        *app.scene.write().unwrap() = scene_with_nodes(&[("Cube", 0), ("Sphere", 1)]);
        let cube = crate::world::EntityId::from_index(0);
        let sphere = crate::world::EntityId::from_index(1);

        assert!(app.select_tree_row(1));
        assert!(app.selection.is_selected(sphere));
        assert!(!app.selection.is_selected(cube));
        assert!(matches!(
            receiver.try_recv(),
            Ok(WorldCommand::SetGuides { segments }) if segments.is_empty()
        ));

        assert!(!app.select_tree_row(7), "没有对应实体的行不改变选中");
        assert!(app.selection.is_selected(sphere));
    }

    #[test]
    fn pending_children_wait_for_their_parent_and_are_created_once() {
        let mut app = test_app(Some(GuiLayer::new(1280, 800)));
        let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();
        app.world_commands = Some(sender);
        app.pending_entities = pending_entities();

        app.spawn_pending_entities(&SceneSnapshot::default());
        assert!(receiver.try_recv().is_err(), "父实体还不存在");

        let cube = scene_with_nodes(&[("Cube", 0)]);
        app.spawn_pending_entities(&cube);
        match receiver.try_recv() {
            Ok(WorldCommand::CreateEntity { parent, name, .. }) => {
                assert_eq!(parent, Some(crate::world::EntityId::from_index(0)));
                assert_eq!(name, "Sphere");
            }
            other => panic!("expected a sphere creation command, got {other:?}"),
        }
        app.spawn_pending_entities(&cube);
        assert!(receiver.try_recv().is_err(), "同一次创建只发送一次");
        assert_eq!(app.pending_entities.len(), 1);

        app.spawn_pending_entities(&scene_with_nodes(&[("Cube", 0), ("Sphere", 1)]));
        assert!(app.pending_entities.is_empty(), "子实体出现后不再等待");
    }

    #[test]
    fn window_geometry_is_stored_only_when_the_window_has_a_position_and_size() {
        assert_eq!(
            stored_window_geometry(Some([-40, 60]), [1440, 900]),
            Some(WindowGeometry {
                x: -40,
                y: 60,
                width: 1440,
                height: 900,
            })
        );
        assert_eq!(
            stored_window_geometry(None, [1440, 900]),
            None,
            "平台不提供位置时不保存"
        );
        assert_eq!(
            stored_window_geometry(Some([0, 0]), [0, 900]),
            None,
            "最小化时尺寸为 0，不保存"
        );
    }

    #[test]
    fn window_attributes_restore_the_saved_geometry() {
        let mut app = test_app(None);
        app.gui_state.window = Some(WindowGeometry {
            x: 120,
            y: 80,
            width: 1600,
            height: 1000,
        });
        let attributes = app.window_attributes();
        assert_eq!(
            attributes.inner_size,
            Some(PhysicalSize::new(1600, 1000).into())
        );
        assert_eq!(
            attributes.position,
            Some(PhysicalPosition::new(120, 80).into())
        );

        app.gui_state.window = None;
        let attributes = app.window_attributes();
        assert_eq!(attributes.inner_size, Some(INITIAL_SIZE.into()));
        assert_eq!(attributes.position, None);
    }
}
