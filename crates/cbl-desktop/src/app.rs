//! 窗口应用：优先路由输入到 GUI，再把未拦截的事件转换成世界命令。
//!
//! - 右键拖动：旋转摄像机视角。
//! - 中键拖动：上下左右平移摄像机。
//! - Build 模式滚轮：沿视线前后移动；左 Ctrl+滚轮调整垂直视场角。
//! - Play 模式滚轮：调整垂直视场角。
//! - 菜单栏摄像机菜单：调整 Build 滚轮位移与 FOVb。
//! - 菜单栏路径追踪菜单：滚轮依次调整反射次数、每像素采样次数、历史样本上限、交叉淡入起点与跨度。
//! - 视口像素行在各显卡间的分工由路径追踪器按实测吞吐自动平衡，并记住上次标定的比例；
//!   界面不提供手动调整。
//! - Play 模式禁用整个 GUI：界面继续绘制但统一降低不透明度，且不接收指针与键盘输入；Esc 退出。
//! - 世界画在视口中：顶部是菜单栏与工具栏，底部是状态栏，左右是可通过手柄拖拽调整宽度的侧栏。
//! - 工具栏中间的编辑模式复选组切换叠加层：普通显示轮廓，顶点显示完整网格线，
//!   位置/旋转/缩放在选中实体上显示三维把手；按住把手轴拖动会把平移、旋转或缩放增量
//!   作为世界命令发给世界任务，实体几何与场景快照随之更新。
//! - 世界画面分三层：底层是路径追踪结果，中间是空间引导线，最上层是与路径追踪完全独立的光栅层；
//!   光栅层承载编辑把手与右侧的三维世界三向轴，使用与当前世界帧相同的相机快照，
//!   指针移入把手轴或轴体时对应部分提亮。
//! - 左侧栏是实体树：点击行选中对应实体，点击行首箭头折叠或展开子树；
//!   选中实体（含在视口中拾取）时自动展开它的整条父实体链，行高亮与视口拾取保持同步。
//! - 首启场景由实体创建命令组成；球体的父实体由快照里的 `Cube` 解析，成为立方体的子物体。
//! - 三向轴悬浮在视口右上角，视口本身是非阻隔区域，指针事件继续传递给世界层。
//! - 窗口关闭系统装饰：窗口背景透明，外壳内容整体内缩，内容向右下投出硬阴影，让出的调整区是缩放热区；
//!   菜单栏同时充当标题栏，空白处拖动窗口，右端是最小化、最大化、关闭按钮；
//!   调整区的四边与四角通过系统拖动完成缩放，最大化时调整区消失。
//!
//! 界面在后台阻塞任务里取下一张表面纹理：取图会等到垂直同步，事件循环本身不等待；
//! 取到后重绘一次，只取世界任务最近发布完成的一整帧。
//!
//! 呈现 GPU 的实例、适配器与设备在创建事件循环之前就交给阻塞任务准备，与事件循环和窗口
//! 创建并行；GUI 的字体系统同样在后台构建。窗口与呈现层就绪后立即出帧，GUI 就绪前的帧把
//! 整个窗口作为视口。

use std::{
    collections::BTreeSet,
    sync::{Arc, Mutex, RwLock},
    time::{Duration, Instant},
};

use cbl_path_tracer::{
    GuideSegment, LatestFrame, MAX_CONVERGE_BLEND, MAX_HISTORY_CAP, MAX_REFLECTIONS, MAX_SAMPLES,
    MIN_CONVERGE_BLEND, MIN_CONVERGE_BLEND_SPAN, MIN_HISTORY_CAP, MIN_REFLECTIONS, MIN_SAMPLES,
    PathTracingSettings,
};
use cbl_uifw::Painter;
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

use wgpu::CurrentSurfaceTexture;

use crate::{
    camera::Camera,
    edit_mode::EditMode,
    gizmo::{self, GuideView},
    gui::{
        EntityTreeRow, GuiInputEvent, GuiLayer, GuiMenu, MenuEvent, SidebarSide,
        WINDOW_RESIZE_BORDER, WindowControl, WindowControlState,
    },
    gui_state::{GpuBalanceState, GuiState, GuiStateSection, GuiStateStore, WindowGeometry},
    profile::{self, profile_scope, profile_span},
    renderer::{
        GpuPrewarm, Presenter, UserEvent, Viewport,
        raster::{RasterFrame, RasterPass},
    },
    selection::{Selection, pick_entity},
    world::{
        EntityId, MeshModel, Model, MovementDirection, NormalSource, Reflection, ReflectionSource,
        SceneSnapshot, SharedScene, SharedView, Surface, Transform, ViewState, WorldCommand,
        WorldTaskSetup, spawn_world_task,
    },
    world_axis,
};
use cbl_path_tracer::FrameCamera;

const WINDOW_TITLE: &str = "creative-blend";
const INITIAL_SIZE: LogicalSize<u32> = LogicalSize::new(1280, 800);
const SCROLL_PIXELS_PER_LINE: f32 = 50.0;
/// 界面状态保存的防抖时长。
const GUI_STATE_SAVE_DELAY: Duration = Duration::from_millis(500);
/// 拿不到显示器刷新率时按 60 Hz 计算刷新周期。
const DEFAULT_PRESENT_INTERVAL: Duration = Duration::from_micros(16_667);
/// 交换链节奏估计接受的间隔范围：低于下限的多半是同一帧里的连续取图，
/// 高于上限的多半是被卡顿或最小化拖慢的间隔。
const MIN_SWAPCHAIN_INTERVAL: Duration = Duration::from_millis(4);
const MAX_SWAPCHAIN_INTERVAL: Duration = Duration::from_millis(40);
/// 取图超时或被遮挡后的重试间隔。
const SURFACE_RETRY_DELAY: Duration = Duration::from_millis(100);
/// 每个滚轮行调整的每像素历史样本上限步长。
const HISTORY_CAP_STEP: u32 = 16;
/// 每个滚轮行调整的交叉淡入起止样本数步长。
const CONVERGE_BLEND_STEP: u32 = 16;
/// 菜单栏移动窗口或边缘缩放从按下到启动所需的最小位移（物理像素）。
const WINDOW_DRAG_THRESHOLD: f64 = 2.0;

/// GUI 状态的后台写入器：事件循环只投递快照，`fsync` 在阻塞任务里按投递顺序完成。
struct GuiStateWriter {
    requests: UnboundedSender<(GuiState, Vec<GuiStateSection>)>,
    task: JoinHandle<()>,
}

impl GuiStateWriter {
    fn spawn(handle: &tokio::runtime::Handle, store: GuiStateStore) -> Self {
        let (requests, mut receiver) =
            tokio::sync::mpsc::unbounded_channel::<(GuiState, Vec<GuiStateSection>)>();
        let task = handle.spawn(async move {
            while let Some((state, sections)) = receiver.recv().await {
                let store = store.clone();
                let record = move || store.save_sections(&state, &sections);
                match tokio::task::spawn_blocking(record).await {
                    Ok(Ok(())) => {}
                    Ok(Err(error)) => log::error!("无法保存 GUI 状态：{error}"),
                    Err(error) => log::error!("GUI 状态保存任务失败：{error}"),
                }
            }
        });
        Self { requests, task }
    }

    /// 等已投递的写入全部完成；调用前必须先丢弃 `Self::requests`。
    fn finish(self, handle: &tokio::runtime::Handle) {
        let Self { requests, task } = self;
        drop(requests);
        let _ = handle.block_on(task);
    }
}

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

/// 正在拖动的把手轴与它作用的实体。
#[derive(Clone, Copy, Debug)]
struct GizmoDragState {
    entity: EntityId,
    drag: gizmo::GizmoDrag,
}

/// 把手交互：按下后先等待指针位移，位移出现才进入拖动。
#[derive(Clone, Copy, Debug)]
enum GizmoInteraction {
    Pressed {
        state: GizmoDragState,
        cursor: [f32; 2],
    },
    Dragging(GizmoDragState),
}

impl GizmoInteraction {
    fn state(self) -> GizmoDragState {
        match self {
            GizmoInteraction::Pressed { state, .. } => state,
            GizmoInteraction::Dragging(state) => state,
        }
    }
}

/// 一帧 GUI 的显示模式：Play 模式隐藏编辑菜单，最大化时窗口按钮显示还原图标，
/// 窗口按钮的悬停与按下状态决定其底色。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct GuiMode {
    maximized: bool,
    hovered_window_control: Option<WindowControl>,
    pressed_window_control: Option<WindowControl>,
}

/// 光栅层当前被指针悬停的把手轴：`None` 表示没有悬停。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct RasterHover {
    gizmo: Option<usize>,
    axis: Option<usize>,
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
    /// 显示刷新周期；世界任务按它算路径追踪的排队上限。
    present_interval: Arc<RwLock<Duration>>,
    /// 实测的交换链节奏（相邻两次取图的间隔），优先于平台报告的刷新率。
    swapchain_interval: Option<Duration>,
    /// 上一次取到表面纹理的时刻，用于测量交换链节奏。
    last_acquire_at: Option<Instant>,
    sidebar_press: Option<SidebarPress>,
    sidebar_drag: Option<SidebarSide>,
    /// 实体树里被折叠了子树的实体；后代行不再显示。
    collapsed_entities: BTreeSet<EntityId>,
    pending_entities: Vec<PendingEntity>,
    window_press: Option<WindowDragPress>,
    window_drag_active: bool,
    window_control_pressed: [bool; WindowControl::ALL.len()],
    maximized: bool,
    latest_frame: Arc<RwLock<Option<LatestFrame>>>,
    /// 世界发布给业务层的场景快照，用于拾取与生成引导线。
    scene: SharedScene,
    selection: Selection,
    edit_mode: EditMode,
    /// 最近一次提交给世界的覆盖层线段，用于避免相机静止时重复发送。
    sent_guides: Option<Vec<GuideSegment>>,
    /// 光栅层当前悬停的把手轴，用于只在悬停状态变化时重绘。
    raster_hover: RasterHover,
    /// 正在交互的把手；按下只记录起点，指针位移后才驱动世界实体。
    gizmo_interaction: Option<GizmoInteraction>,
    world_commands: Option<UnboundedSender<WorldCommand>>,
    /// 整个程序共用的 tokio runtime：世界任务、后台阻塞工作与事件循环派发的任务都在它上面运行。
    runtime: Runtime,
    /// 窗口就绪前在后台线程预热的呈现资源；`resumed` 里取出等待。
    gpu_prewarm: Option<std::sync::mpsc::Receiver<Option<GpuPrewarm>>>,
    world_task: Option<JoinHandle<()>>,
    /// 后台取图任务是否正在进行。
    acquiring_surface: bool,
    /// 已取到、等待下次重绘呈现的表面纹理。
    acquired_surface: Option<CurrentSurfaceTexture>,
    /// 有取图任务或纹理尚未处理时推迟应用的窗口尺寸。
    pending_surface_resize: Option<(u32, u32)>,
    /// 取图超时或被遮挡后的重试时刻。
    surface_retry_at: Option<Instant>,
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
    /// 世界任务标定完成后写回的行分工，由事件循环负责记住。
    gpu_balance_result: Arc<Mutex<Option<GpuBalanceState>>>,
    gui_state: GuiState,
    gui_state_store: Option<GuiStateStore>,
    /// 后台写入器；`fsync` 不能占用事件循环线程。
    gui_state_writer: Option<GuiStateWriter>,
    dirty_gui_state_sections: BTreeSet<GuiStateSection>,
    gui_state_changed_at: Option<Instant>,
    modifiers: Modifiers,
    // 窗口必须最后声明：`Presenter`/世界任务持有的 GPU 与任务资源先于窗口析构。
    window: Option<Arc<Window>>,
    /// 供后台取图任务把结果送回事件循环；单元测试不创建窗口时为 `None`。
    event_loop_proxy: Option<EventLoopProxy<UserEvent>>,
}

impl App {
    /// 全局 tokio runtime 的句柄；任何时机都可以用它派发任务。
    fn runtime_handle(&self) -> tokio::runtime::Handle {
        self.runtime.handle().clone()
    }

    /// 窗口创建参数：有保存的几何时恢复位置与大小，否则使用初始尺寸。
    ///
    /// 窗口背景透明，只有外壳内容与调整区阴影是不透明或半透明的；平台不支持通过参数设置
    /// 位置时（如 Wayland）该位置被忽略。
    fn window_attributes(&self) -> winit::window::WindowAttributes {
        let attributes = Window::default_attributes()
            .with_title(WINDOW_TITLE)
            .with_decorations(false)
            .with_transparent(true);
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

    /// 创建应用；`event_loop_proxy` 把后台取图任务的结果送回事件循环。
    ///
    /// `runtime` 与 `gpu_prewarm` 由 [`start_runtime_and_prewarm`] 提前准备好，让呈现 GPU 的
    /// 初始化与事件循环、窗口创建并行。
    pub fn new(
        event_loop_proxy: EventLoopProxy<UserEvent>,
        runtime: Runtime,
        gpu_prewarm: std::sync::mpsc::Receiver<Option<GpuPrewarm>>,
    ) -> Self {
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
        Self {
            gui: None,
            presenter: None,
            view: Arc::new(RwLock::new(ViewState::default())),
            settings: Arc::new(RwLock::new(settings)),
            present_interval: Arc::new(RwLock::new(DEFAULT_PRESENT_INTERVAL)),
            swapchain_interval: None,
            last_acquire_at: None,
            sidebar_press: None,
            sidebar_drag: None,
            collapsed_entities: BTreeSet::new(),
            pending_entities: Vec::new(),
            window_press: None,
            window_drag_active: false,
            window_control_pressed: [false; WindowControl::ALL.len()],
            maximized: false,
            latest_frame: Arc::new(RwLock::new(None)),
            scene: Arc::new(RwLock::new(Arc::new(SceneSnapshot::default()))),
            selection: Selection::default(),
            edit_mode: EditMode::default(),
            sent_guides: None,
            raster_hover: RasterHover::default(),
            gizmo_interaction: None,
            world_commands: None,
            runtime,
            gpu_prewarm: Some(gpu_prewarm),
            world_task: None,
            acquiring_surface: false,
            acquired_surface: None,
            pending_surface_resize: None,
            surface_retry_at: None,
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
            gpu_balance_result: Arc::new(Mutex::new(None)),
            gui_state,
            gui_state_store,
            gui_state_writer: None,
            dirty_gui_state_sections: BTreeSet::new(),
            gui_state_changed_at: None,
            modifiers: Modifiers::default(),
            window: None,
            event_loop_proxy: Some(event_loop_proxy),
        }
    }
}

/// 创建全局 tokio runtime，并立即在阻塞任务里预热呈现 GPU。
///
/// 预热不接触窗口，放在创建事件循环之前即可覆盖其后的窗口初始化时间。
pub(crate) fn start_runtime_and_prewarm() -> (Runtime, std::sync::mpsc::Receiver<Option<GpuPrewarm>>)
{
    let runtime = profile_scope!("runtime.init", {
        Builder::new_multi_thread()
            .enable_all()
            .build()
            .expect("无法创建 Tokio runtime")
    });
    let (sender, receiver) = std::sync::mpsc::channel();
    let handle = runtime.handle().clone();
    runtime.spawn_blocking(move || {
        let _ = sender.send(GpuPrewarm::create(&handle));
    });
    (runtime, receiver)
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
        profile_scope!("app.resumed");
        if self.window.is_some() {
            return;
        }
        let window = profile_scope!("app.create_window", {
            Arc::new(
                event_loop
                    .create_window(self.window_attributes())
                    .expect("无法创建窗口"),
            )
        });
        let size = window.inner_size();
        let scale_factor = window.scale_factor();
        let handle = self.runtime_handle();
        self.gui_state_writer = profile_scope!("app.gui_state_writer", {
            self.gui_state_store
                .clone()
                .map(|store| GuiStateWriter::spawn(&handle, store))
        });
        // 字体系统要查询字体配置并解析字体文件，放到阻塞线程构建；GUI 就绪前先用全窗口视口出帧。
        if let Some(proxy) = self.event_loop_proxy.clone() {
            handle.spawn_blocking(move || {
                profile_scope!("app.painter_init");
                let painter = Painter::new(size.width, size.height, scale_factor);
                let _ = proxy.send_event(UserEvent::GuiReady(Box::new(painter)));
            });
        } else {
            let gui = profile_scope!("app.gui_init", {
                let mut gui = GuiLayer::with_scale_factor(size.width, size.height, scale_factor);
                gui.set_menu_open(
                    GuiMenu::Camera,
                    self.gui_state.interface.camera_settings_menu.open,
                );
                gui
            });
            self.gui = Some(gui);
        }
        let prewarm = profile_scope!("app.gpu_prewarm_wait", {
            self.gpu_prewarm
                .take()
                .and_then(|receiver| receiver.recv().ok().flatten())
        });
        let (presenter, gpu) = profile_scope!("renderer.init", {
            Presenter::new(window.clone(), prewarm, &handle)
        });
        self.presenter = Some(presenter);
        self.apply_viewport();
        self.restore_view_settings();

        let (world_commands, world_command_receiver) = profile_scope!("app.world_channel", {
            tokio::sync::mpsc::unbounded_channel()
        });
        self.world_commands = Some(world_commands);
        let initial_commands = profile_scope!("app.initial_commands", {
            initial_world_commands().to_vec()
        });
        let tone_map_peak = gpu.tone_map_peak;
        let world_task = profile_scope!("app.spawn_world_task", {
            spawn_world_task(
                &handle,
                WorldTaskSetup {
                    gpu,
                    view: self.view.clone(),
                    scene: self.scene.clone(),
                    settings: self.settings.clone(),
                    present_interval: self.present_interval.clone(),
                    latest_frame: self.latest_frame.clone(),
                    initial_commands,
                    remembered_balance: self.gui_state.gpu_balance.clone(),
                    balance_result: self.gpu_balance_result.clone(),
                    tone_map_peak,
                },
                world_command_receiver,
            )
        });
        self.pending_entities = profile_scope!("app.pending_entities", { pending_entities() });
        profile_scope!("app.install", {
            self.world_task = Some(world_task);
            self.window = Some(window);
        });
        self.update_present_interval();
        self.request_surface_frame();
    }

    fn user_event(&mut self, _event_loop: &ActiveEventLoop, event: UserEvent) {
        profile_scope!("user_event");
        match event {
            UserEvent::GuiReady(painter) => {
                profile_scope!("app.gui_ready");
                if self.gui.is_some() {
                    return;
                }
                let gui = profile_scope!("app.gui_build", {
                    let mut gui = GuiLayer::with_painter(*painter);
                    if let Some(window) = &self.window {
                        gui.set_scale_factor(window.scale_factor());
                        let size = window.inner_size();
                        gui.resize(size.width, size.height);
                    }
                    gui.set_menu_open(
                        GuiMenu::Camera,
                        self.gui_state.interface.camera_settings_menu.open,
                    );
                    gui
                });
                self.gui = Some(gui);
                self.apply_viewport();
                // 视口高度变了，按保存的 FOV 重新换算像素基准倍率。
                self.restore_view_settings();
                self.request_redraw();
            }
            UserEvent::SurfaceFrame(frame) => {
                profile::message(match &frame {
                    CurrentSurfaceTexture::Success(_) => "surface: acquired",
                    CurrentSurfaceTexture::Suboptimal(_) => "surface: acquired (suboptimal)",
                    CurrentSurfaceTexture::Timeout => "surface: acquire timeout",
                    CurrentSurfaceTexture::Occluded => "surface: acquire occluded",
                    CurrentSurfaceTexture::Outdated => "surface: acquire outdated",
                    CurrentSurfaceTexture::Lost => "surface: acquire lost",
                    CurrentSurfaceTexture::Validation => "surface: acquire validation error",
                });
                self.acquiring_surface = false;
                if matches!(
                    frame,
                    CurrentSurfaceTexture::Success(_) | CurrentSurfaceTexture::Suboptimal(_)
                ) {
                    self.observe_swapchain_frame();
                }
                self.acquired_surface = Some(frame);
                self.surface_retry_at = None;
                self.request_redraw();
            }
        }
    }

    #[allow(
        clippy::let_unit_value,
        reason = "profile_span! 在未启用 profile 时展开为 ()"
    )]
    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        let original_event = event.clone();
        let _event_scope = match &event {
            WindowEvent::ActivationTokenDone { .. } => profile_span!("event.ActivationTokenDone"),
            WindowEvent::Resized(_) => profile_span!("event.Resized"),
            WindowEvent::Moved(_) => profile_span!("event.Moved"),
            WindowEvent::CloseRequested => profile_span!("event.CloseRequested"),
            WindowEvent::Destroyed => profile_span!("event.Destroyed"),
            WindowEvent::DroppedFile(_) => profile_span!("event.DroppedFile"),
            WindowEvent::HoveredFile(_) => profile_span!("event.HoveredFile"),
            WindowEvent::HoveredFileCancelled => profile_span!("event.HoveredFileCancelled"),
            WindowEvent::Focused(_) => profile_span!("event.Focused"),
            WindowEvent::KeyboardInput { .. } => profile_span!("event.KeyboardInput"),
            WindowEvent::ModifiersChanged(_) => profile_span!("event.ModifiersChanged"),
            WindowEvent::Ime(_) => profile_span!("event.Ime"),
            WindowEvent::CursorMoved { .. } => profile_span!("event.CursorMoved"),
            WindowEvent::CursorEntered { .. } => profile_span!("event.CursorEntered"),
            WindowEvent::CursorLeft { .. } => profile_span!("event.CursorLeft"),
            WindowEvent::MouseWheel { .. } => profile_span!("event.MouseWheel"),
            WindowEvent::MouseInput { .. } => profile_span!("event.MouseInput"),
            WindowEvent::PinchGesture { .. } => profile_span!("event.PinchGesture"),
            WindowEvent::PanGesture { .. } => profile_span!("event.PanGesture"),
            WindowEvent::DoubleTapGesture { .. } => profile_span!("event.DoubleTapGesture"),
            WindowEvent::RotationGesture { .. } => profile_span!("event.RotationGesture"),
            WindowEvent::TouchpadPressure { .. } => profile_span!("event.TouchpadPressure"),
            WindowEvent::AxisMotion { .. } => profile_span!("event.AxisMotion"),
            WindowEvent::Touch(_) => profile_span!("event.Touch"),
            WindowEvent::ScaleFactorChanged { .. } => profile_span!("event.ScaleFactorChanged"),
            WindowEvent::ThemeChanged(_) => profile_span!("event.ThemeChanged"),
            WindowEvent::Occluded(_) => profile_span!("event.Occluded"),
            WindowEvent::RedrawRequested => profile_span!("event.RedrawRequested"),
        };
        match event {
            WindowEvent::CloseRequested => {
                self.save_gui_state(true);
                self.shutdown_world();
                event_loop.exit();
            }
            WindowEvent::Resized(size) => {
                profile_scope!("app.resize", {
                    if size.width > 0 && size.height > 0 {
                        if let Some(gui) = &mut self.gui {
                            gui.resize(size.width, size.height);
                        }
                        self.resize_surface(size.width, size.height);
                        self.update_present_interval();
                        self.mark_gui_state_dirty(GuiStateSection::Window);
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
                self.update_present_interval();
                self.apply_viewport();
                self.request_redraw();
            }
            WindowEvent::RedrawRequested => {
                let surface = self.acquired_surface.take();
                // 取图任务在飞时不能重建表面：交换链仍被该任务持有，配置会与取图互斥。
                if !self.acquiring_surface
                    && let Some((width, height)) = self.pending_surface_resize.take()
                {
                    profile::message(format!("surface: resize to {width}x{height}"));
                    // 旧尺寸的纹理必须在重建表面之前释放。
                    drop(surface);
                    if let Some(presenter) = &mut self.presenter {
                        presenter.resize(width, height);
                    }
                    self.apply_viewport();
                    self.request_surface_frame();
                    return;
                }
                let Some(surface) = surface else {
                    self.request_surface_frame();
                    return;
                };
                match surface {
                    CurrentSurfaceTexture::Success(frame)
                    | CurrentSurfaceTexture::Suboptimal(frame) => {
                        profile_scope!("frame", {
                            profile::frame_mark();
                            let scene = profile_scope!("app.scene_read", {
                                self.scene.read().unwrap().clone()
                            });
                            profile_scope!("app.pending_entities", {
                                self.spawn_pending_entities(&scene);
                            });
                            profile_scope!("app.selection", {
                                self.selection.observe_scene(&scene);
                            });
                            profile_scope!("app.refresh_guides", {
                                self.refresh_guides();
                            });
                            let settings =
                                profile_scope!("app.settings", { self.path_tracing_settings() });
                            let world_frame = profile_scope!("app.latest_frame_read", {
                                self.latest_frame.read().unwrap().as_ref().cloned()
                            });
                            let fps = world_frame.as_ref().map(|frame| frame.fps);
                            profile_scope!("app.window_state", {
                                self.maximized = self
                                    .window
                                    .as_ref()
                                    .is_some_and(|window| window.is_maximized());
                                self.sync_window_border();
                            });
                            let maximized = self.maximized;
                            let hovered_window_control = profile_scope!("app.hover", {
                                if self.play_mode {
                                    None
                                } else {
                                    self.window_control_under_cursor()
                                }
                            });
                            let pressed_window_control = self.pressed_window_control();
                            let entity_rows = profile_scope!("app.entity_rows", {
                                self.entity_tree_rows(&scene)
                            });
                            if let Some(gui) = &mut self.gui {
                                let view =
                                    profile_scope!("app.view_read", { self.view.read().unwrap() });
                                profile_scope!("gui.build", {
                                    draw_gui(
                                        gui,
                                        GuiFrame {
                                            camera: &view.camera,
                                            fps,
                                            settings,
                                            mode: GuiMode {
                                                maximized,
                                                hovered_window_control,
                                                pressed_window_control,
                                            },
                                            entity_rows,
                                        },
                                    );
                                });
                            }
                            let raster_hover = profile_scope!("app.raster_hover", {
                                self.raster_hover_for(world_frame.as_ref())
                            });
                            self.raster_hover = raster_hover;
                            let raster_frame = profile_scope!("app.raster_frame", {
                                self.raster_frame(world_frame.as_ref(), raster_hover)
                            });
                            if let Some(presenter) = &mut self.presenter {
                                profile_scope!("present", {
                                    presenter.render(
                                        self.gui.as_ref(),
                                        &raster_frame,
                                        world_frame.as_ref(),
                                        frame,
                                    );
                                });
                            }
                        });
                        self.request_surface_frame();
                    }
                    CurrentSurfaceTexture::Outdated | CurrentSurfaceTexture::Lost => {
                        profile::message("surface: outdated or lost, reconfiguring");
                        if let Some(presenter) = &mut self.presenter {
                            presenter.reconfigure();
                        }
                        self.request_surface_frame();
                    }
                    CurrentSurfaceTexture::Timeout | CurrentSurfaceTexture::Occluded => {
                        profile::message("surface: timeout or occluded, retrying");
                        self.surface_retry_at = Some(Instant::now() + SURFACE_RETRY_DELAY);
                    }
                    CurrentSurfaceTexture::Validation => {
                        log::error!("获取表面纹理时发生校验错误");
                        profile::message("surface: validation error, retrying");
                        self.surface_retry_at = Some(Instant::now() + SURFACE_RETRY_DELAY);
                    }
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                profile::message(format!("mouse {state:?} {button:?} at {:?}", self.cursor));
                let position = self
                    .cursor
                    .map_or([-1.0, -1.0], |position| [position.x, position.y]);
                if button == MouseButton::Left
                    && state == ElementState::Released
                    && self.gizmo_interaction.take().is_some()
                {
                    self.raster_hover = self.compute_raster_hover();
                    self.update_drag_cursor();
                    self.request_redraw();
                }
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
                let (
                    gui_blocked,
                    play_button_events,
                    edit_mode_events,
                    menu_events,
                    window_events,
                    tree_events,
                    tree_toggle_events,
                ) = if let Some(gui) = &mut self.gui {
                    let blocked =
                        gui.route_event(position, GuiInputEvent::PointerButton { button, state });
                    (
                        blocked,
                        gui.take_play_button_events(),
                        gui.take_edit_mode_events(),
                        gui.take_menu_events(),
                        gui.take_window_control_events(),
                        gui.take_entity_tree_events(),
                        gui.take_entity_tree_toggle_events(),
                    )
                } else {
                    (
                        false,
                        Vec::new(),
                        Vec::new(),
                        Vec::new(),
                        Vec::new(),
                        Vec::new(),
                        Vec::new(),
                    )
                };
                self.sync_camera_menu_focus(camera_menu_was_open);
                if !self.play_mode
                    && let Some(mode) = edit_mode_events.last().copied()
                {
                    self.set_edit_mode(mode);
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
                            GuiInputEvent::PointerButton {
                                button: MouseButton::Left,
                                state: ElementState::Pressed,
                            }
                        ) {
                            selected |= self.select_tree_row(row);
                        }
                    }
                    let mut toggled = false;
                    for (row, event) in tree_toggle_events {
                        if matches!(
                            event,
                            GuiInputEvent::PointerButton {
                                button: MouseButton::Left,
                                state: ElementState::Pressed,
                            }
                        ) {
                            toggled |= self.toggle_tree_row(row);
                        }
                    }
                    if selected || toggled {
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
                        if let GuiInputEvent::PointerButton {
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
                    for (menu_event, event) in menu_events {
                        match menu_event {
                            MenuEvent::Toggle(menu) => {
                                toggles[menu.index()] |= handle_button_activation(
                                    &mut self.menu_pressed[menu.index()],
                                    event,
                                );
                            }
                            MenuEvent::Row { .. } => {}
                        }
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
                if !self.play_mode
                    && button == MouseButton::Left
                    && state == ElementState::Pressed
                    && !self.press_gizmo_handle()
                {
                    self.select_at_cursor();
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                let previous = self.cursor.replace(position);
                let raster_hover = self.compute_raster_hover();
                let raster_changed = self.raster_hover != raster_hover;
                self.raster_hover = raster_hover;
                if self.play_mode {
                    return;
                }
                if self.advance_gizmo_interaction([position.x as f32, position.y as f32]) {
                    return;
                }
                let hover_changed = raster_changed
                    || self.window_control_under_cursor()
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
                if self.update_sidebar_drag([position.x, position.y]) {
                    self.request_redraw();
                    return;
                }
                let camera_menu_was_open = self
                    .gui
                    .as_ref()
                    .is_some_and(|gui| gui.menu_open(GuiMenu::Camera));
                let (gui_blocked, gui_hover_changed) =
                    self.gui.as_mut().map_or((false, false), |gui| {
                        let pointer = [position.x, position.y];
                        let hovered_row = gui.hovered_entity_tree_row();
                        let hovered_menu = gui.hovered_menu_button();
                        let hit_play_button = gui.play_button_contains(pointer);
                        let blocked = gui.route_event(pointer, GuiInputEvent::PointerMoved);
                        if hit_play_button {
                            gui.take_play_button_events();
                        }
                        gui.take_edit_mode_events();
                        gui.take_menu_events();
                        gui.take_window_control_events();
                        gui.take_entity_tree_events();
                        gui.take_entity_tree_toggle_events();
                        (
                            blocked,
                            gui.hovered_entity_tree_row() != hovered_row
                                || gui.hovered_menu_button() != hovered_menu,
                        )
                    });
                self.sync_camera_menu_focus(camera_menu_was_open);
                if gui_hover_changed {
                    self.request_redraw();
                }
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
                self.raster_hover = RasterHover::default();
                if let Some(gui) = &mut self.gui {
                    gui.clear_pointer();
                }
                self.update_drag_cursor();
                self.request_redraw();
            }
            WindowEvent::ModifiersChanged(modifiers) => self.modifiers = modifiers,
            WindowEvent::KeyboardInput { event, .. } => {
                profile::message(format!("key {:?} {:?}", event.physical_key, event.state));
                if let PhysicalKey::Code(key) = event.physical_key {
                    let routed = self.gui.as_mut().is_some_and(|gui| {
                        gui.route_keyboard_event(key, event.state, self.modifiers.state())
                    });
                    if routed {
                        let mode = self
                            .gui
                            .as_mut()
                            .and_then(|gui| gui.take_edit_mode_events().last().copied());
                        if let Some(mode) = mode
                            && !self.play_mode
                        {
                            self.set_edit_mode(mode);
                        }
                        return;
                    }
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
                if let Some(gui) = &mut self.gui {
                    gui.cancel_interaction();
                }
                self.world_drag_button = None;
                self.world_drag_started = false;
                self.gizmo_interaction = None;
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
            WindowEvent::Focused(true) => {
                self.update_present_interval();
                if self.play_mode {
                    self.capture_play_mouse();
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                profile::message(format!("wheel {delta:?} at {:?}", self.cursor));
                let (horizontal, vertical) = scroll_lines(&delta);
                let position = self
                    .cursor
                    .map_or([-1.0, -1.0], |position| [position.x, position.y]);
                let camera_menu_was_open = self
                    .gui
                    .as_ref()
                    .is_some_and(|gui| gui.menu_open(GuiMenu::Camera));
                let (gui_blocked, menu_events) =
                    self.gui.as_mut().map_or((false, Vec::new()), |gui| {
                        let blocked = gui.route_event(
                            position,
                            GuiInputEvent::Wheel {
                                delta: [horizontal, vertical],
                            },
                        );
                        gui.take_play_button_events();
                        gui.take_edit_mode_events();
                        gui.take_window_control_events();
                        gui.take_entity_tree_events();
                        gui.take_entity_tree_toggle_events();
                        (blocked, gui.take_menu_events())
                    });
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
            WindowEvent::Occluded(occluded) => {
                profile::message(format!("window occluded={occluded}"));
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        profile_scope!("about_to_wait");
        self.adopt_gpu_balance_result();
        let now = Instant::now();
        let mut wake_at: Option<Instant> = None;
        if let Some(retry_at) = self.surface_retry_at {
            if now >= retry_at {
                self.surface_retry_at = None;
                self.request_surface_frame();
            } else {
                wake_at = Some(retry_at);
            }
        }
        if let Some(changed_at) = self.gui_state_changed_at {
            let save_at = changed_at + GUI_STATE_SAVE_DELAY;
            if now >= save_at {
                if !self.save_gui_state(false) {
                    let retry_at = now + GUI_STATE_SAVE_DELAY;
                    wake_at = Some(wake_at.map_or(retry_at, |at| at.min(retry_at)));
                }
            } else {
                wake_at = Some(wake_at.map_or(save_at, |at| at.min(save_at)));
            }
        }
        match wake_at {
            Some(at) => event_loop.set_control_flow(ControlFlow::WaitUntil(at)),
            None => event_loop.set_control_flow(ControlFlow::Wait),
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
            self.exit_play_mode();
            return true;
        }
        false
    }

    fn exit_play_mode(&mut self) {
        self.play_mode = false;
        self.release_play_mouse();
        self.play_button_pressed = false;
        self.send_world_command(WorldCommand::SetPlayMode(false));
        self.send_world_command(WorldCommand::ClearMovement);
        if let Some(gui) = &mut self.gui {
            gui.set_enabled(true);
        }
        self.refresh_guides();
        self.request_redraw();
    }

    fn set_edit_mode(&mut self, mode: EditMode) {
        if self.edit_mode == mode {
            return;
        }
        self.edit_mode = mode;
        self.gizmo_interaction = None;
        self.update_drag_cursor();
        self.refresh_guides();
        self.request_redraw();
    }

    fn enter_play_mode(&mut self) {
        self.play_mode = true;
        self.cursor = None;
        self.world_drag_button = None;
        self.world_drag_started = false;
        self.gizmo_interaction = None;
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
            gui.set_enabled(false);
        }
        self.capture_play_mouse();
        self.refresh_guides();
        self.request_redraw();
    }

    /// 在指针位置准备拖动当前悬停的把手轴；没有可拖动的把手时返回 `false`。
    ///
    /// 按下只记录起点，不产生世界命令也不进入拖动样式；按键保持期间出现指针位移后
    /// 才由 [`App::advance_gizmo_interaction`] 转为拖动。
    fn press_gizmo_handle(&mut self) -> bool {
        let Some(axis) = self.raster_hover.gizmo else {
            return false;
        };
        let Some(entity) = self.selection.selected() else {
            return false;
        };
        let (Some(cursor), Some(gui)) = (self.cursor, self.gui.as_ref()) else {
            return false;
        };
        let viewport = gui.viewport_physical();
        let local = [
            cursor.x as f32 - viewport[0] as f32,
            cursor.y as f32 - viewport[1] as f32,
        ];
        let view = self.guide_view(viewport);
        let Some(transform) = self.selected_transform() else {
            return false;
        };
        let Some(handle) = gizmo::gizmo(self.edit_mode, transform, &view) else {
            return false;
        };
        let Some(drag) = gizmo::GizmoDrag::start(&handle, axis, &view, local) else {
            return false;
        };
        self.gizmo_interaction = Some(GizmoInteraction::Pressed {
            state: GizmoDragState { entity, drag },
            cursor: [cursor.x as f32, cursor.y as f32],
        });
        true
    }

    /// 推进把手交互；按下后第一次指针位移才进入拖动并发送世界命令。
    ///
    /// 返回 `true` 表示这次指针移动已被把手消费，不再驱动相机或其它指针交互。
    fn advance_gizmo_interaction(&mut self, cursor: [f32; 2]) -> bool {
        match self.gizmo_interaction {
            None => false,
            Some(GizmoInteraction::Pressed {
                state,
                cursor: pressed,
            }) => {
                if pressed == cursor {
                    return false;
                }
                self.gizmo_interaction = Some(GizmoInteraction::Dragging(state));
                self.update_gizmo_drag(cursor);
                self.update_drag_cursor();
                self.request_redraw();
                true
            }
            Some(GizmoInteraction::Dragging(_)) => {
                self.update_gizmo_drag(cursor);
                self.request_redraw();
                true
            }
        }
    }

    /// 把指针移动换算成所选实体的变换增量并发给世界任务。
    fn update_gizmo_drag(&mut self, cursor: [f32; 2]) {
        let Some(mut state) = self.gizmo_interaction.map(GizmoInteraction::state) else {
            return;
        };
        let Some(gui) = self.gui.as_ref() else {
            return;
        };
        let viewport = gui.viewport_physical();
        let local = [
            cursor[0] - viewport[0] as f32,
            cursor[1] - viewport[1] as f32,
        ];
        let view = self.guide_view(viewport);
        let Some(delta) = state.drag.update(&view, local) else {
            return;
        };
        self.gizmo_interaction = Some(GizmoInteraction::Dragging(state));
        let command = match delta {
            gizmo::GizmoDelta::Translate { delta } if delta == glam::Vec3::ZERO => return,
            gizmo::GizmoDelta::Rotate { angle: 0.0, .. } => return,
            gizmo::GizmoDelta::Scale { factor: 1.0, .. } => return,
            gizmo::GizmoDelta::Translate { delta } => WorldCommand::TranslateEntity {
                id: state.entity,
                delta,
            },
            gizmo::GizmoDelta::Rotate { axis, angle } => WorldCommand::RotateEntity {
                id: state.entity,
                axis,
                angle,
            },
            gizmo::GizmoDelta::Scale { axis, factor } => WorldCommand::ScaleEntity {
                id: state.entity,
                axis,
                factor,
            },
        };
        self.send_world_command(command);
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
        let picked = pick_entity(&scene, ray.0, ray.1);
        self.selection.click(picked);
        if let Some(id) = picked {
            self.reveal_entity(&scene, id);
        }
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

    /// 实体树的可见行：按先序节点顺序列出，被折叠实体的后代整段跳过。
    fn entity_tree_rows<'a>(&self, scene: &'a SceneSnapshot) -> Vec<EntityTreeRow<'a>> {
        let mut rows = Vec::with_capacity(scene.nodes.len());
        let mut collapsed_depth: Option<u32> = None;
        for (index, node) in scene.nodes.iter().enumerate() {
            if let Some(depth) = collapsed_depth {
                if node.depth > depth {
                    continue;
                }
                collapsed_depth = None;
            }
            let has_children = scene
                .nodes
                .get(index + 1)
                .is_some_and(|next| next.depth > node.depth);
            let collapsed = has_children && self.collapsed_entities.contains(&node.id);
            rows.push(EntityTreeRow {
                id: node.id,
                name: &node.name,
                depth: node.depth,
                selected: self.selection.is_selected(node.id),
                has_children,
                collapsed,
            });
            if collapsed {
                collapsed_depth = Some(node.depth);
            }
        }
        rows
    }

    /// 选中实体树第 `row` 行对应的实体；返回 `false` 表示该行没有实体。
    fn select_tree_row(&mut self, row: usize) -> bool {
        let scene = self.scene.read().unwrap().clone();
        let rows = self.entity_tree_rows(&scene);
        let Some(row) = rows.get(row) else {
            return false;
        };
        let id = row.id;
        self.selection.click(Some(id));
        self.reveal_entity(&scene, id);
        self.refresh_guides();
        true
    }

    /// 展开 `id` 的整条父实体链，让它在实体树里可见；同级实体的折叠状态不变。
    fn reveal_entity(&mut self, scene: &SceneSnapshot, id: EntityId) {
        let Some(index) = scene.nodes.iter().position(|node| node.id == id) else {
            return;
        };
        let mut depth = scene.nodes[index].depth;
        for node in scene.nodes[..index].iter().rev() {
            if node.depth >= depth {
                continue;
            }
            depth = node.depth;
            self.collapsed_entities.remove(&node.id);
            if depth == 0 {
                break;
            }
        }
    }

    /// 折叠或展开实体树第 `row` 行实体的子树；返回 `false` 表示该行没有子树。
    fn toggle_tree_row(&mut self, row: usize) -> bool {
        let scene = self.scene.read().unwrap().clone();
        let rows = self.entity_tree_rows(&scene);
        let Some(row) = rows.get(row) else {
            return false;
        };
        if !row.has_children {
            return false;
        }
        if !self.collapsed_entities.remove(&row.id) {
            self.collapsed_entities.insert(row.id);
        }
        true
    }

    /// 按当前编辑模式与选中实体重新生成覆盖层；内容未变时不重复发送。
    fn refresh_guides(&mut self) {
        let scene = self.scene.read().unwrap().clone();
        let viewport = self
            .gui
            .as_ref()
            .map_or([0, 0, 1, 1], GuiLayer::viewport_physical);
        let view = self.guide_view(viewport);
        let segments =
            self.selection
                .displayed_guides(&scene, self.play_mode, self.edit_mode, view);
        if self.sent_guides.as_deref() == Some(segments.as_slice()) {
            return;
        }
        self.sent_guides = Some(segments.clone());
        self.send_world_command(WorldCommand::SetGuides { segments });
    }

    /// 用物理像素视口构建当前的视图参数。
    fn guide_view(&self, viewport: [u32; 4]) -> GuideView {
        let view = self.view.read().unwrap();
        let camera = &view.camera;
        let aspect = viewport[2] as f32 / viewport[3].max(1) as f32;
        GuideView {
            position: camera.position(),
            direction: camera.direction(),
            pixels_per_world: camera.pixels_per_world(),
            view_projection: camera.view_projection(aspect),
            viewport: [viewport[2] as f32, viewport[3] as f32],
        }
    }

    /// 选中实体的世界变换；没有选中实体或实体已消失时为 `None`。
    fn selected_transform(&self) -> Option<glam::Mat4> {
        let id = self.selection.selected()?;
        let scene = self.scene.read().unwrap();
        scene.node(id).map(|node| node.world_transform)
    }

    /// 指针当前悬停的把手轴，使用最近发布的世界帧。
    fn compute_raster_hover(&self) -> RasterHover {
        let latest = self.latest_frame.read().unwrap();
        self.raster_hover_for(latest.as_ref())
    }

    /// 指针在世界帧上的悬停把手轴；Play 模式、指针不在视口内或没有可用世界帧时为 `None`。
    fn raster_hover_for(&self, world_frame: Option<&LatestFrame>) -> RasterHover {
        let (Some(gui), Some(cursor)) = (self.gui.as_ref(), self.cursor) else {
            return RasterHover::default();
        };
        if self.play_mode {
            return RasterHover::default();
        }
        if let Some(interaction) = &self.gizmo_interaction {
            return RasterHover {
                gizmo: Some(interaction.state().drag.axis()),
                axis: None,
            };
        }
        let viewport = gui.viewport_physical();
        let Some((view, _)) = world_frame.and_then(|frame| frame_guide_view(frame, viewport))
        else {
            return RasterHover::default();
        };
        let cursor = [cursor.x as f32, cursor.y as f32];
        let in_viewport = cursor[0] >= viewport[0] as f32
            && cursor[1] >= viewport[1] as f32
            && cursor[0] < (viewport[0] + viewport[2]) as f32
            && cursor[1] < (viewport[1] + viewport[3]) as f32;
        let hit_radius = 8.0 * gui.scale_factor() as f32;
        let local = [
            cursor[0] - viewport[0] as f32,
            cursor[1] - viewport[1] as f32,
        ];
        let gizmo = if in_viewport {
            self.selected_transform().and_then(|transform| {
                let gizmo = gizmo::gizmo(self.edit_mode, transform, &view)?;
                gizmo::hovered(&gizmo, local, &view, hit_radius)
            })
        } else {
            None
        };
        let axis_rect = gui.world_axis_physical();
        let axis_in_region = cursor[0] >= axis_rect[0] as f32
            && cursor[1] >= axis_rect[1] as f32
            && cursor[0] < (axis_rect[0] + axis_rect[2]) as f32
            && cursor[1] < (axis_rect[1] + axis_rect[3]) as f32;
        let axis = if axis_in_region {
            let axis_origin = world_axis::origin(&view, viewport, axis_rect);
            world_axis::hovered(&view, axis_origin, local, hit_radius)
        } else {
            None
        };
        RasterHover { gizmo, axis }
    }

    /// 构建与世界帧同步的光栅层内容：世界把手与右上角三向轴。
    fn raster_frame(&self, world_frame: Option<&LatestFrame>, hover: RasterHover) -> RasterFrame {
        let mut raster = RasterFrame::default();
        let Some(gui) = self.gui.as_ref() else {
            return raster;
        };
        if self.play_mode {
            return raster;
        }
        let viewport = gui.viewport_physical();
        let Some((guide, camera_view)) =
            world_frame.and_then(|frame| frame_guide_view(frame, viewport))
        else {
            return raster;
        };
        if let Some(transform) = self.selected_transform()
            && let Some(gizmo) = gizmo::gizmo(self.edit_mode, transform, &guide)
        {
            let mut primitives = Vec::new();
            gizmo::append_shapes(&gizmo, hover.gizmo, &mut primitives);
            raster.world = Some(RasterPass {
                view_projection: guide.view_projection,
                view: camera_view,
                viewport,
                scissor: viewport,
                primitives,
            });
        }
        let axis_rect = gui.world_axis_physical();
        let axis_origin = world_axis::origin(&guide, viewport, axis_rect);
        let mut primitives = Vec::new();
        world_axis::append_shapes(axis_origin, hover.axis, &mut primitives);
        raster.axis = Some(RasterPass {
            view_projection: guide.view_projection,
            view: camera_view,
            viewport,
            scissor: axis_rect,
            primitives,
        });
        raster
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

    /// 通知世界任务停止并等待其结束；runtime 随 [`App`] 析构。
    fn shutdown_world(&mut self) {
        profile_scope!("app.shutdown_world");
        if let Some(sender) = self.world_commands.take() {
            let _ = sender.send(WorldCommand::Stop);
        }
        let handle = self.runtime_handle();
        if let Some(task) = self.world_task.take() {
            let _ = handle.block_on(task);
        }
        // 等最后一次 GUI 状态写入落盘，否则进程退出会把投递出去的快照丢掉。
        if let Some(writer) = self.gui_state_writer.take() {
            writer.finish(&handle);
        }
    }

    /// 收下世界任务标定出的行分工；只有结果变化时才标记分区待保存。
    fn adopt_gpu_balance_result(&mut self) {
        let Some(result) = self.gpu_balance_result.lock().unwrap().take() else {
            return;
        };
        if self.gui_state.gpu_balance.as_ref() == Some(&result) {
            return;
        }
        self.gui_state.gpu_balance = Some(result);
        self.mark_gui_state_dirty(GuiStateSection::GpuBalance);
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

    /// 重新确定呈现节奏：优先用实测的交换链节奏，其次才用平台报告的刷新率。
    ///
    /// 变了才记录消息，避免每帧刷屏。
    fn update_present_interval(&mut self) {
        let Some(window) = self.window.as_ref() else {
            return;
        };
        let interval = self
            .swapchain_interval
            .unwrap_or_else(|| present_interval(window));
        let mut stored = self.present_interval.write().unwrap();
        if *stored != interval {
            profile::message(format!(
                "display: {:.1} Hz",
                1.0 / interval.as_secs_f64().max(f64::EPSILON)
            ));
            *stored = interval;
        }
    }

    /// 用相邻两次取图的间隔更新交换链节奏估计。
    ///
    /// 平台报告的刷新率常常高于合成器实际的呈现节奏（高刷屏按 60 Hz 合成），真正决定
    /// "界面最多等多久"的是这个间隔。
    fn observe_swapchain_frame(&mut self) {
        let now = Instant::now();
        let previous = self.last_acquire_at.replace(now);
        let Some(previous) = previous else {
            return;
        };
        let interval = now.saturating_duration_since(previous);
        if !(MIN_SWAPCHAIN_INTERVAL..=MAX_SWAPCHAIN_INTERVAL).contains(&interval) {
            return;
        }
        let interval = interval.as_secs_f32();
        self.swapchain_interval = Some(match self.swapchain_interval {
            Some(estimated) => {
                Duration::from_secs_f32(estimated.as_secs_f32() * 0.8 + interval * 0.2)
            }
            None => Duration::from_secs_f32(interval),
        });
        self.update_present_interval();
    }

    /// 把需要保存的分区交给后台写入器；返回 `false` 表示没投递出去，调用方稍后重试。
    ///
    /// 事件循环只做快照与投递，落盘（含 `fsync`）在写入器的阻塞任务里按顺序完成。
    fn save_gui_state(&mut self, force: bool) -> bool {
        profile_scope!("app.save_gui_state");
        self.adopt_gpu_balance_result();
        let sections: Vec<GuiStateSection> = if force {
            vec![
                GuiStateSection::Window,
                GuiStateSection::CameraLens,
                GuiStateSection::CameraBuild,
                GuiStateSection::CameraSettingsMenu,
                GuiStateSection::PathTracing,
                GuiStateSection::GpuBalance,
            ]
        } else {
            self.dirty_gui_state_sections.iter().copied().collect()
        };
        if sections.is_empty() {
            return true;
        }
        let Some(store) = self.gui_state_store.clone() else {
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
        if let Some(gui) = &self.gui {
            self.gui_state.interface.camera_settings_menu.open = gui.menu_open(GuiMenu::Camera);
        }
        let state = self.gui_state.clone();
        // 写入包含 `fsync`，几十毫秒起；有后台写入器时只投递快照。
        let saved = match self.gui_state_writer.as_ref() {
            Some(writer) => writer.requests.send((state, sections)).is_ok(),
            None => match store.save_sections(&state, &sections) {
                Ok(()) => true,
                Err(error) => {
                    log::error!("无法保存 GUI 状态：{error}");
                    false
                }
            },
        };
        if saved {
            self.dirty_gui_state_sections.clear();
            self.gui_state_changed_at = None;
        } else {
            self.gui_state_changed_at = Some(Instant::now());
        }
        saved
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
        if matches!(self.gizmo_interaction, Some(GizmoInteraction::Dragging(_))) {
            return CursorIcon::Grabbing;
        }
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

    /// 世界只按视口尺寸渲染；呈现层把画面画进视口，GUI 占据其余区域。
    ///
    /// GUI 尚未构建时整个世界窗口都作为视口，先让路径追踪按全窗口尺寸开始出帧。
    fn apply_viewport(&mut self) {
        profile_scope!("app.apply_viewport");
        let (content, viewport) = match self.gui.as_ref() {
            Some(gui) => (gui.content_physical(), {
                let [x, y, width, height] = gui.viewport_physical();
                Viewport {
                    x,
                    y,
                    width,
                    height,
                }
            }),
            None => {
                let Some(presenter) = self.presenter.as_ref() else {
                    return;
                };
                let (width, height) = presenter.window_size();
                (
                    [0, 0, width, height],
                    Viewport {
                        x: 0,
                        y: 0,
                        width,
                        height,
                    },
                )
            }
        };
        {
            let mut view = self.view.write().unwrap();
            view.camera.resize(viewport.width, viewport.height);
            view.width = viewport.width;
            view.height = viewport.height;
        }
        if let Some(presenter) = &mut self.presenter {
            presenter.set_viewport(viewport);
            presenter.set_content(content);
        }
    }

    /// 按保存的设置恢复摄像机 FOV 与滚轮步长；要在视口尺寸确定之后调用。
    fn restore_view_settings(&mut self) {
        profile_scope!("app.restore_view");
        let mut view = self.view.write().unwrap();
        if let Err(error) = view.camera.restore_gui_settings(&self.gui_state.camera) {
            log::error!("无法恢复摄像机设置，使用默认值：{error}");
            self.gui_state.camera = Default::default();
        }
    }

    /// 最大化时去掉窗口调整区，让外壳内容铺满窗口；恢复时重新让出调整区，供边缘缩放与阴影使用。
    fn sync_window_border(&mut self) {
        let border = if self.maximized {
            0.0
        } else {
            WINDOW_RESIZE_BORDER
        };
        let Some(gui) = &mut self.gui else {
            return;
        };
        if gui.border() == border {
            return;
        }
        gui.set_border(border);
        self.apply_viewport();
        self.request_redraw();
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
                self.save_gui_state(true);
                self.shutdown_world();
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

    /// 在阻塞任务里取下一张表面纹理；等待垂直同步不占用事件循环线程。
    ///
    /// 同一时刻只允许一次取图：已有任务在飞或已有纹理等待呈现时直接返回，避免同一表面
    /// 同时持有两张纹理。
    fn request_surface_frame(&mut self) {
        profile_scope!("app.request_surface_frame");
        if self.acquiring_surface || self.acquired_surface.is_some() {
            return;
        }
        let Some(proxy) = self.event_loop_proxy.clone() else {
            return;
        };
        let Some(presenter) = self.presenter.as_ref() else {
            return;
        };
        let surface = presenter.surface();
        self.acquiring_surface = true;
        self.runtime.spawn_blocking(move || {
            profile_scope!("surface.acquire");
            let frame = surface.get_current_texture();
            let _ = proxy.send_event(UserEvent::SurfaceFrame(frame));
        });
    }

    /// 重建表面；有取图任务或已取到的纹理时推迟到下一帧，避免配置时纹理仍存活。
    fn resize_surface(&mut self, width: u32, height: u32) {
        profile_scope!("app.resize_surface");
        if self.acquiring_surface || self.acquired_surface.is_some() {
            profile::message(format!(
                "surface: resize deferred to {width}x{height} (acquiring={}, acquired={})",
                self.acquiring_surface,
                self.acquired_surface.is_some()
            ));
            self.pending_surface_resize = Some((width, height));
            return;
        }
        profile::message(format!("surface: resize to {width}x{height}"));
        if let Some(presenter) = &mut self.presenter {
            presenter.resize(width, height);
        }
        self.apply_viewport();
        self.request_surface_frame();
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

/// 显示器刷新周期；平台未报告刷新率时按 60 Hz 计算。
///
/// 世界任务按它决定路径追踪的排队上限，界面才不会排在整帧之后错过垂直同步。
fn present_interval(window: &Window) -> Duration {
    window
        .current_monitor()
        .and_then(|monitor| monitor.refresh_rate_millihertz())
        .filter(|milli| *milli > 0)
        .map_or(DEFAULT_PRESENT_INTERVAL, |milli| {
            Duration::from_millis(1000) / milli
        })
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
    let border = f64::from(WINDOW_RESIZE_BORDER) * scale_factor;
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

/// 用已发布世界帧的相机快照构建视图；帧分辨率与当前视口不一致时返回 `None`。
///
/// 光栅层必须与路径追踪画面使用同一份相机，否则相机移动时光栅实体相对世界画面滑动。
fn frame_guide_view(frame: &LatestFrame, viewport: [u32; 4]) -> Option<(GuideView, glam::Mat4)> {
    let camera = frame.camera.as_ref()?;
    camera_guide_view(camera, [frame.width, frame.height], viewport)
}

fn camera_guide_view(
    camera: &FrameCamera,
    frame_size: [u32; 2],
    viewport: [u32; 4],
) -> Option<(GuideView, glam::Mat4)> {
    if frame_size[0] != viewport[2] || frame_size[1] != viewport[3] {
        return None;
    }
    Some((
        GuideView {
            position: camera.position,
            direction: camera.direction,
            pixels_per_world: camera.pixels_per_world,
            view_projection: camera.view_projection,
            viewport: [viewport[2] as f32, viewport[3] as f32],
        },
        camera.view,
    ))
}

/// 一帧 GUI 需要的世界与编辑状态；实体树的行借用场景快照中的名称。
struct GuiFrame<'a> {
    camera: &'a Camera,
    fps: Option<f32>,
    settings: PathTracingSettings,
    mode: GuiMode,
    entity_rows: Vec<EntityTreeRow<'a>>,
}

/// 绘制当前帧的全部屏幕空间 GUI；Play 模式下隐藏菜单与三向轴，外壳与实体树保留。
fn draw_gui(gui: &mut GuiLayer, frame: GuiFrame<'_>) {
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

fn handle_button_activation(pressed: &mut bool, event: GuiInputEvent) -> bool {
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
mod tests {
    use super::*;
    use crate::gui_state::PathTracingGuiState;
    use cbl_path_tracer::{
        DEFAULT_CONVERGE_BLEND_SPAN, DEFAULT_CONVERGE_BLEND_START, DEFAULT_HISTORY_CAP,
        DEFAULT_SAMPLES,
    };

    /// 阻塞任务可以借 runtime 句柄驱动 future；GPU 预热依赖这一点。
    #[test]
    fn blocking_tasks_can_drive_futures_with_the_runtime_handle() {
        let runtime = Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .expect("测试 runtime");
        let handle = runtime.handle().clone();
        let value = runtime.block_on(runtime.spawn_blocking(move || handle.block_on(async { 7 })));
        assert_eq!(value.expect("阻塞任务"), 7);
    }

    /// 后台写入器按投递顺序落盘，并且 `finish` 会把已投递的快照全部写完。
    #[test]
    fn gui_state_writer_flushes_every_queued_snapshot() {
        let root = std::env::temp_dir().join(format!(
            "cbl-gui-state-writer-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let store = GuiStateStore::open(&root).expect("临时状态目录");
        let runtime = Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .expect("测试 runtime");
        let writer = GuiStateWriter::spawn(runtime.handle(), store.clone());
        let mut state = GuiState::default();
        state.path_tracing.samples = 7;
        writer
            .requests
            .send((state.clone(), vec![GuiStateSection::PathTracing]))
            .expect("投递第一次保存");
        state.path_tracing.samples = 9;
        writer
            .requests
            .send((state, vec![GuiStateSection::PathTracing]))
            .expect("投递第二次保存");
        writer.finish(runtime.handle());

        let stored: PathTracingGuiState = store
            .load_section(GuiStateSection::PathTracing)
            .expect("读回状态分区");
        assert_eq!(stored.samples, 9, "最后一次投递必须最后落盘");
        std::fs::remove_dir_all(&root).ok();
    }

    /// 标定结果只收一次，并立即进入待持久化状态。
    #[test]
    fn calibration_result_is_remembered_once() {
        let mut app = test_app(None);
        let result = GpuBalanceState {
            devices: vec!["present".to_owned(), "compute".to_owned()],
            share: 0.62,
        };
        *app.gpu_balance_result.lock().unwrap() = Some(result.clone());

        app.adopt_gpu_balance_result();
        assert_eq!(app.gui_state.gpu_balance, Some(result));
        assert!(app.gpu_balance_result.lock().unwrap().is_none());

        app.adopt_gpu_balance_result();
        assert_eq!(app.gui_state.gpu_balance.as_ref().unwrap().share, 0.62);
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
                world_transform: glam::Mat4::IDENTITY,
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

    #[test]
    fn edit_mode_selects_outline_or_grid_segments() {
        let (world_commands, mut receiver) = tokio::sync::mpsc::unbounded_channel();
        let mut app = test_app(None);
        app.world_commands = Some(world_commands);
        let id = crate::world::EntityId::from_index(0);
        *app.scene.write().unwrap() = Arc::new(SceneSnapshot {
            revision: 1,
            entities: Arc::from([crate::world::EntityMesh {
                id,
                positions: Arc::from([
                    glam::Vec3::new(-1.0, -1.0, 0.0),
                    glam::Vec3::new(1.0, -1.0, 0.0),
                    glam::Vec3::new(1.0, 1.0, 0.0),
                    glam::Vec3::new(-1.0, 1.0, 0.0),
                ]),
                indices: Arc::from([0, 1, 2, 0, 2, 3]),
            }]),
            nodes: Arc::from([crate::world::SceneNode {
                id,
                name: "Quad".to_owned(),
                depth: 0,
                world_transform: glam::Mat4::IDENTITY,
            }]),
        });
        app.selection.click(Some(id));

        app.edit_mode = EditMode::Normal;
        app.refresh_guides();
        assert!(matches!(
            receiver.try_recv(),
            Ok(WorldCommand::SetGuides { segments }) if segments.len() == 4
        ));

        app.edit_mode = EditMode::Vertex;
        app.refresh_guides();
        assert!(matches!(
            receiver.try_recv(),
            Ok(WorldCommand::SetGuides { segments }) if segments.len() == 5
        ));

        app.edit_mode = EditMode::Position;
        app.refresh_guides();
        assert!(matches!(
            receiver.try_recv(),
            Ok(WorldCommand::SetGuides { segments }) if segments.len() == 4
        ));
    }

    #[test]
    fn raster_camera_comes_from_the_published_world_frame() {
        let camera = FrameCamera {
            view_projection: glam::Mat4::from_scale(glam::Vec3::splat(2.0)),
            view: glam::Mat4::from_translation(glam::Vec3::new(1.0, 2.0, 3.0)),
            position: glam::Vec3::new(4.0, 5.0, 6.0),
            direction: glam::Vec3::NEG_Z,
            pixels_per_world: 42.0,
        };
        let (view, view_matrix) =
            camera_guide_view(&camera, [800, 600], [0, 0, 800, 600]).expect("尺寸一致");
        assert_eq!(view.view_projection, camera.view_projection);
        assert_eq!(view.viewport, [800.0, 600.0]);
        assert_eq!(view.position, camera.position);
        assert_eq!(view.direction, camera.direction);
        assert_eq!(view.pixels_per_world, camera.pixels_per_world);
        assert_eq!(view_matrix, camera.view);
        assert!(camera_guide_view(&camera, [800, 600], [0, 0, 1024, 600]).is_none());
    }

    #[test]
    fn play_mode_disables_the_gui_and_exit_reenables_it() {
        let mut app = test_app(Some(GuiLayer::new(1280, 800)));
        app.enter_play_mode();
        assert!(app.play_mode);
        assert!(!app.gui.as_ref().unwrap().is_enabled());

        app.exit_play_mode();
        assert!(!app.play_mode);
        assert!(app.gui.as_ref().unwrap().is_enabled());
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
            present_interval: Arc::new(RwLock::new(DEFAULT_PRESENT_INTERVAL)),
            swapchain_interval: None,
            last_acquire_at: None,
            sidebar_press: None,
            sidebar_drag: None,
            collapsed_entities: BTreeSet::new(),
            pending_entities: Vec::new(),
            window_press: None,
            window_drag_active: false,
            window_control_pressed: [false; WindowControl::ALL.len()],
            maximized: false,
            latest_frame: Arc::new(RwLock::new(None)),
            scene: Arc::new(RwLock::new(Arc::new(SceneSnapshot::default()))),
            selection: Selection::default(),
            edit_mode: EditMode::default(),
            sent_guides: None,
            raster_hover: RasterHover::default(),
            gizmo_interaction: None,
            world_commands: Some(world_commands),
            runtime: Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("测试 runtime"),
            gpu_prewarm: None,
            world_task: None,
            acquiring_surface: false,
            acquired_surface: None,
            pending_surface_resize: None,
            surface_retry_at: None,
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
            gpu_balance_result: Arc::new(Mutex::new(None)),
            gui_state: GuiState::default(),
            gui_state_store: None,
            gui_state_writer: None,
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
            GuiInputEvent::PointerButton {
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
            GuiInputEvent::PointerButton {
                button: MouseButton::Right,
                state: ElementState::Pressed,
            },
        ));
        assert!(!handle_button_activation(
            &mut pressed,
            GuiInputEvent::PointerButton {
                button: MouseButton::Left,
                state: ElementState::Pressed,
            },
        ));
        assert!(handle_button_activation(
            &mut pressed,
            GuiInputEvent::PointerButton {
                button: MouseButton::Left,
                state: ElementState::Released,
            },
        ));
        assert!(!pressed);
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
        assert_eq!(
            app.view.read().unwrap().width,
            1280 - 2 * WINDOW_RESIZE_BORDER as u32 - 280 - 240 - 16
        );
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
        assert_eq!(resize_direction_at(size, 2.0, [17.0, 400.0]), None);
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
                    world_transform: glam::Mat4::IDENTITY,
                })
                .collect(),
        })
    }

    #[test]
    fn dragging_a_hovered_handle_sends_entity_transform_commands() {
        let mut app = test_app(Some(GuiLayer::new(1280, 800)));
        let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();
        app.world_commands = Some(sender);
        let id = EntityId::from_index(0);
        *app.scene.write().unwrap() = scene_with_nodes(&[("Cube", 0)]);
        app.selection.click(Some(id));
        app.edit_mode = EditMode::Position;

        let viewport = app.gui.as_ref().unwrap().viewport_physical();
        let view = app.guide_view(viewport);
        let handle = gizmo::gizmo(app.edit_mode, glam::Mat4::IDENTITY, &view).unwrap();
        let local = view
            .project(handle.origin + handle.axes[0] * (handle.size * 0.6))
            .unwrap();
        let start = [local[0] + viewport[0] as f32, local[1] + viewport[1] as f32];
        app.cursor = Some(PhysicalPosition::new(start[0] as f64, start[1] as f64));
        app.raster_hover = RasterHover {
            gizmo: Some(0),
            axis: None,
        };

        assert!(app.press_gizmo_handle());
        assert!(matches!(
            app.gizmo_interaction,
            Some(GizmoInteraction::Pressed { .. })
        ));
        assert_eq!(
            app.pointer_icon(),
            CursorIcon::Default,
            "按下本身不进入拖动样式"
        );
        assert!(receiver.try_recv().is_err(), "按下本身不发送世界命令");

        assert!(
            !app.advance_gizmo_interaction(start),
            "没有位移时保持按下状态"
        );
        assert!(matches!(
            app.gizmo_interaction,
            Some(GizmoInteraction::Pressed { .. })
        ));

        assert!(app.advance_gizmo_interaction([start[0] + 24.0, start[1]]));
        assert_eq!(app.pointer_icon(), CursorIcon::Grabbing);
        match receiver.try_recv() {
            Ok(WorldCommand::TranslateEntity { id: got, delta }) => {
                assert_eq!(got, id);
                assert!(delta.x > 0.0);
                assert!(delta.y.abs() < 1e-6 && delta.z.abs() < 1e-6);
            }
            other => panic!("expected a translation command, got {other:?}"),
        }
    }

    #[test]
    fn pressing_without_a_hovered_handle_does_not_start_a_gizmo_drag() {
        let mut app = test_app(Some(GuiLayer::new(1280, 800)));
        *app.scene.write().unwrap() = scene_with_nodes(&[("Cube", 0)]);
        app.selection.click(Some(EntityId::from_index(0)));
        app.edit_mode = EditMode::Position;
        app.cursor = Some(PhysicalPosition::new(400.0, 400.0));

        assert!(!app.press_gizmo_handle());
        assert!(app.gizmo_interaction.is_none());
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
    fn folding_a_parent_hides_its_descendants_from_the_tree() {
        let mut app = test_app(Some(GuiLayer::new(1280, 800)));
        *app.scene.write().unwrap() =
            scene_with_nodes(&[("Cube", 0), ("Sphere", 1), ("Ground", 0)]);
        let scene = app.scene.read().unwrap().clone();
        let names = |app: &App| -> Vec<String> {
            let scene = app.scene.read().unwrap().clone();
            app.entity_tree_rows(&scene)
                .iter()
                .map(|row| row.name.to_owned())
                .collect()
        };
        assert_eq!(names(&app), ["Cube", "Sphere", "Ground"]);
        assert!(app.entity_tree_rows(&scene)[0].has_children);

        assert!(app.toggle_tree_row(0));
        assert_eq!(names(&app), ["Cube", "Ground"]);
        assert!(app.entity_tree_rows(&scene)[0].collapsed);

        assert!(
            app.select_tree_row(1),
            "折叠后第 2 行对应 Ground 而不是被藏起的 Sphere"
        );
        assert!(app.selection.is_selected(EntityId::from_index(2)));

        assert!(!app.toggle_tree_row(1), "叶子行没有子树可折叠");
        assert!(app.toggle_tree_row(0));
        assert_eq!(names(&app), ["Cube", "Sphere", "Ground"]);
    }

    #[test]
    fn revealing_an_entity_expands_only_its_parent_chain() {
        let mut app = test_app(Some(GuiLayer::new(1280, 800)));
        *app.scene.write().unwrap() =
            scene_with_nodes(&[("A", 0), ("B", 1), ("C", 2), ("D", 0), ("E", 1)]);
        let a = EntityId::from_index(0);
        let d = EntityId::from_index(3);
        app.collapsed_entities.extend([a, d]);

        let scene = app.scene.read().unwrap().clone();
        app.reveal_entity(&scene, EntityId::from_index(2));

        assert!(!app.collapsed_entities.contains(&a), "选中实体的祖先被展开");
        assert!(
            app.collapsed_entities.contains(&d),
            "无关实体的折叠状态不变"
        );
        let names: Vec<&str> = app
            .entity_tree_rows(&scene)
            .iter()
            .map(|row| row.name)
            .collect();
        assert_eq!(names, ["A", "B", "C", "D"]);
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
