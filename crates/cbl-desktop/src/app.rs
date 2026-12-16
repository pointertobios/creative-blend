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
//! - 世界视口是 GUI 控件树中的 Render 控件，顶部是菜单栏与工具栏，底部是状态栏，
//!   左右是可通过手柄拖拽调整宽度的侧栏；视口大小与位置取自该控件的矩形。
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
//! 创建并行；GUI 的字体系统同样在后台构建。GUI 就绪前只呈现内容底色：世界视口是控件树中
//! 的 Render 控件，世界任务也在该控件创建后才启动。

mod interface;
mod path_tracing;
mod persistence;
mod surface;
mod window;
mod world;

#[cfg(test)]
mod tests;

use std::{sync::Arc, time::Instant};

use cbl_uifw::Painter;
use tokio::runtime::{Builder, Runtime};
use wgpu::CurrentSurfaceTexture;
use winit::{
    application::ApplicationHandler,
    event::{DeviceEvent, DeviceId, ElementState, MouseButton, WindowEvent},
    event_loop::{ActiveEventLoop, ControlFlow, EventLoopProxy},
    keyboard::PhysicalKey,
    window::WindowId,
};

use crate::{
    gui::{GuiInputEvent, GuiLayer, GuiMenu, MenuEvent, WindowControl},
    gui_state::GuiStateSection,
    profile::{self, profile_scope, profile_span},
    renderer::{GpuPrewarm, Presenter, UserEvent, Viewport, WorldRenderer},
    world::{WorldCommand, WorldTaskSetup, spawn_world_task},
};

/// 窗口应用：事件循环，以及按功能划分的各组状态。
pub struct App {
    surface: surface::SurfaceState,
    interface: interface::Interface,
    world: world::WorldState,
    path_tracing: path_tracing::Controls,
    persistence: persistence::Persistence,
    /// 整个程序共用的 tokio runtime：世界任务、后台阻塞工作与事件循环派发的任务都在它上面运行。
    runtime: Runtime,
    // 窗口必须最后声明：`Presenter`/世界任务持有的 GPU 与任务资源先于窗口析构。
    window: window::WindowState,
}

impl App {
    /// 全局 tokio runtime 的句柄；任何时机都可以用它派发任务。
    fn runtime_handle(&self) -> tokio::runtime::Handle {
        self.runtime.handle().clone()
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
        let persistence = persistence::Persistence::load();
        let path_tracing = path_tracing::Controls::new(&persistence.state.path_tracing);
        Self {
            surface: surface::SurfaceState::new(Some(event_loop_proxy), Some(gpu_prewarm)),
            interface: interface::Interface::default(),
            world: world::WorldState::default(),
            path_tracing,
            persistence,
            runtime,
            window: window::WindowState::default(),
        }
    }

    /// 世界只按 Render 控件的视口尺寸渲染；控件不存在时不更新世界视图。
    fn apply_viewport(&mut self) {
        profile_scope!("app.apply_viewport");
        let viewport = self.interface.layer.as_ref().map(|gui| {
            let [x, y, width, height] = gui.viewport_physical();
            Viewport {
                x,
                y,
                width,
                height,
            }
        });
        if let Some(viewport) = viewport {
            let mut view = self.world.view.write().unwrap();
            view.camera.resize(viewport.width, viewport.height);
            view.width = viewport.width;
            view.height = viewport.height;
        }
        let content = self
            .interface
            .layer
            .as_ref()
            .map(GuiLayer::content_physical);
        if let Some(presenter) = &mut self.surface.presenter {
            let content = match content {
                Some(content) => content,
                None => {
                    let (width, height) = presenter.window_size();
                    [0, 0, width, height]
                }
            };
            presenter.set_content(content);
        }
    }

    /// 用呈现器资源与世界输入创建视口 Render 控件的渲染管线。
    fn create_world_pipeline(&self) -> WorldRenderer {
        let resources = self
            .surface
            .presenter
            .as_ref()
            .expect("创建 GUI 前呈现器已经就绪")
            .pipeline_resources();
        WorldRenderer::new(
            resources.device.as_ref(),
            resources.scene_format,
            resources.msaa_samples,
            resources.profiler,
            self.world.render_inputs.clone(),
        )
    }

    /// 视口控件存在后启动世界任务；在 GUI 就绪前不创建世界任务。
    fn start_world_task(&mut self) {
        if self.world.task.handle.is_some() || self.interface.layer.is_none() {
            return;
        }
        let Some(gpu) = self.world.pending_gpu.take() else {
            return;
        };
        let handle = self.runtime_handle();
        let (world_commands, world_command_receiver) = profile_scope!("app.world_channel", {
            tokio::sync::mpsc::unbounded_channel()
        });
        self.world.task.commands = Some(world_commands);
        let initial_commands = profile_scope!("app.initial_commands", {
            world::initial_world_commands().to_vec()
        });
        let tone_map_peak = gpu.tone_map_peak;
        let world_task = profile_scope!("app.spawn_world_task", {
            spawn_world_task(
                &handle,
                WorldTaskSetup {
                    gpu,
                    view: self.world.view.clone(),
                    scene: self.world.scene.clone(),
                    settings: self.path_tracing.shared.clone(),
                    present_pacing: self.surface.pacing.clone(),
                    latest_frame: self.world.frame.clone(),
                    initial_commands,
                    remembered_balance: self.persistence.state.gpu_balance.clone(),
                    balance_result: self.world.balance_result.clone(),
                    remembered_chunk_model: self.persistence.state.chunk_model.clone(),
                    chunk_model_result: self.world.chunk_model_result.clone(),
                    tone_map_peak,
                },
                world_command_receiver,
            )
        });
        self.world.editor.pending =
            profile_scope!("app.pending_entities", { world::pending_entities() });
        self.world.task.handle = Some(world_task);
    }

    /// 通知世界任务停止并等待其结束；runtime 随 [`App`] 析构。
    fn shutdown_world(&mut self) {
        profile_scope!("app.shutdown_world");
        if let Some(sender) = self.world.task.commands.take() {
            let _ = sender.send(WorldCommand::Stop);
        }
        let handle = self.runtime_handle();
        if let Some(task) = self.world.task.handle.take() {
            let _ = handle.block_on(task);
        }
    }

    /// 世界任务停止后收下最终参数、保存并等待后台写入落盘。
    fn shutdown_and_save(&mut self) {
        profile_scope!("app.shutdown_and_save");
        self.shutdown_world();
        self.adopt_gpu_balance_result();
        self.adopt_chunk_model_result();
        self.save_gui_state(true);
        let handle = self.runtime_handle();
        if let Some(writer) = self.persistence.writer.take() {
            writer.finish(&handle);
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

impl ApplicationHandler<UserEvent> for App {
    fn device_event(
        &mut self,
        _event_loop: &ActiveEventLoop,
        _device_id: DeviceId,
        event: DeviceEvent,
    ) {
        let context = self.world_input_context(None);
        let commands = window::world_commands_from_device_event(&event, context);
        self.forward_world_commands(commands);
    }

    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        profile_scope!("app.resumed");
        if self.window.handle.is_some() {
            return;
        }
        let window = profile_scope!("app.create_window", {
            Arc::new(
                event_loop
                    .create_window(window::attributes(self.persistence.state.window))
                    .expect("无法创建窗口"),
            )
        });
        let size = window.inner_size();
        let scale_factor = window.scale_factor();
        profile_scope!("app.set_initial_present_interval", {
            self.surface
                .pacing
                .set_initial_interval(surface::present_interval(&window));
        });
        let handle = self.runtime_handle();
        self.persistence.writer = profile_scope!("app.gui_state_writer", {
            self.persistence
                .store
                .clone()
                .map(|store| persistence::GuiStateWriter::spawn(&handle, store))
        });
        // 字体系统要查询字体配置并解析字体文件，放到阻塞线程构建。
        if let Some(proxy) = self.surface.proxy.clone() {
            handle.spawn_blocking(move || {
                profile_scope!("app.painter_init");
                let painter = Painter::new(size.width, size.height, scale_factor);
                let _ = proxy.send_event(UserEvent::GuiReady(Box::new(painter)));
            });
        }
        let prewarm = profile_scope!("app.gpu_prewarm_wait", { self.surface.take_prewarm() });
        let (presenter, gpu) = profile_scope!("renderer.init", {
            Presenter::new(
                window.clone(),
                prewarm,
                &handle,
                self.surface.pacing.clone(),
            )
        });
        self.surface.presenter = Some(presenter);
        self.world.pending_gpu = Some(gpu);
        if self.surface.proxy.is_none() {
            let gui = profile_scope!("app.gui_init", {
                let pipeline = self.create_world_pipeline();
                let painter = Painter::new(size.width, size.height, scale_factor);
                let mut gui = GuiLayer::with_painter(painter, pipeline);
                gui.set_menu_open(
                    GuiMenu::Camera,
                    self.persistence.state.interface.camera_settings_menu.open,
                );
                gui
            });
            self.interface.layer = Some(gui);
            self.apply_viewport();
            self.restore_view_settings();
            self.start_world_task();
        } else {
            self.apply_viewport();
        }
        profile_scope!("app.install", {
            self.window.handle = Some(window);
        });
        self.request_surface_frame();
    }

    fn user_event(&mut self, _event_loop: &ActiveEventLoop, event: UserEvent) {
        profile_scope!("user_event");
        match event {
            UserEvent::GuiReady(painter) => {
                profile_scope!("app.gui_ready");
                if self.interface.layer.is_some() {
                    return;
                }
                let gui = profile_scope!("app.gui_build", {
                    let pipeline = self.create_world_pipeline();
                    let mut gui = GuiLayer::with_painter(*painter, pipeline);
                    if let Some(window) = &self.window.handle {
                        gui.set_scale_factor(window.scale_factor());
                        let size = window.inner_size();
                        gui.resize(size.width, size.height);
                    }
                    gui.set_menu_open(
                        GuiMenu::Camera,
                        self.persistence.state.interface.camera_settings_menu.open,
                    );
                    gui
                });
                self.interface.layer = Some(gui);
                self.apply_viewport();
                // 视口高度变了，按保存的 FOV 重新换算像素基准倍率。
                self.restore_view_settings();
                self.start_world_task();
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
                self.surface.acquiring = false;
                self.surface.acquired = Some(frame);
                self.surface.retry_at = None;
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
                self.shutdown_and_save();
                event_loop.exit();
            }
            WindowEvent::Resized(size) => {
                profile_scope!("app.resize", {
                    if size.width > 0 && size.height > 0 {
                        if let Some(gui) = &mut self.interface.layer {
                            gui.resize(size.width, size.height);
                        }
                        self.resize_surface(size.width, size.height);
                        self.mark_gui_state_dirty(GuiStateSection::Window);
                    }
                });
            }
            WindowEvent::Moved(_) => {
                self.mark_gui_state_dirty(GuiStateSection::Window);
            }
            WindowEvent::ScaleFactorChanged { scale_factor, .. } => {
                if let Some(gui) = &mut self.interface.layer {
                    gui.set_scale_factor(scale_factor);
                }
                self.apply_viewport();
                self.request_redraw();
            }
            WindowEvent::RedrawRequested => {
                let surface = self.surface.acquired.take();
                // 取图任务在飞时不能重建表面：交换链仍被该任务持有，配置会与取图互斥。
                if !self.surface.acquiring
                    && let Some((width, height)) = self.surface.pending_resize.take()
                {
                    profile::message(format!("surface: resize to {width}x{height}"));
                    // 旧尺寸的纹理必须在重建表面之前释放。
                    drop(surface);
                    if let Some(presenter) = &mut self.surface.presenter {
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
                                self.world.scene.read().unwrap().clone()
                            });
                            profile_scope!("app.pending_entities", {
                                self.spawn_pending_entities(&scene);
                            });
                            profile_scope!("app.selection", {
                                self.world.editor.selection.observe_scene(&scene);
                            });
                            profile_scope!("app.refresh_guides", {
                                self.refresh_guides();
                            });
                            let settings =
                                profile_scope!("app.settings", { self.path_tracing.settings() });
                            let world_frame = profile_scope!("app.latest_frame_read", {
                                self.world.frame.read().unwrap().as_ref().cloned()
                            });
                            let fps = world_frame.as_ref().map(|frame| frame.fps);
                            profile_scope!("app.window_state", {
                                self.window.maximized = self
                                    .window
                                    .handle
                                    .as_ref()
                                    .is_some_and(|window| window.is_maximized());
                                self.sync_window_border();
                            });
                            let maximized = self.window.maximized;
                            let hovered_window_control = profile_scope!("app.hover", {
                                if self.world.camera.play_mode {
                                    None
                                } else {
                                    self.window_control_under_cursor()
                                }
                            });
                            let pressed_window_control = self.pressed_window_control();
                            let entity_rows = profile_scope!("app.entity_rows", {
                                self.entity_tree_rows(&scene)
                            });
                            if let Some(gui) = &mut self.interface.layer {
                                let view = profile_scope!("app.view_read", {
                                    self.world.view.read().unwrap()
                                });
                                profile_scope!("gui.build", {
                                    interface::draw_gui(
                                        gui,
                                        interface::GuiFrame {
                                            camera: &view.camera,
                                            fps,
                                            settings,
                                            mode: interface::GuiMode {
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
                            self.world.editor.hover = raster_hover;
                            let raster_frame = profile_scope!("app.raster_frame", {
                                self.raster_frame(world_frame.as_ref(), raster_hover)
                            });
                            {
                                let mut inputs = self.world.render_inputs.write().unwrap();
                                inputs.latest = world_frame;
                                inputs.raster = raster_frame;
                            }
                            if let Some(presenter) = &mut self.surface.presenter {
                                profile_scope!("present", {
                                    presenter.render(self.interface.layer.as_mut(), frame);
                                });
                            }
                        });
                        self.request_surface_frame();
                    }
                    CurrentSurfaceTexture::Outdated | CurrentSurfaceTexture::Lost => {
                        profile::message("surface: outdated or lost, reconfiguring");
                        if let Some(presenter) = &mut self.surface.presenter {
                            presenter.reconfigure();
                        }
                        self.request_surface_frame();
                    }
                    CurrentSurfaceTexture::Timeout | CurrentSurfaceTexture::Occluded => {
                        profile::message("surface: timeout or occluded, retrying");
                        self.surface.retry_at = Some(Instant::now() + surface::SURFACE_RETRY_DELAY);
                    }
                    CurrentSurfaceTexture::Validation => {
                        log::error!("获取表面纹理时发生校验错误");
                        profile::message("surface: validation error, retrying");
                        self.surface.retry_at = Some(Instant::now() + surface::SURFACE_RETRY_DELAY);
                    }
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                profile::message(format!(
                    "mouse {state:?} {button:?} at {:?}",
                    self.window.cursor
                ));
                let position = self
                    .window
                    .cursor
                    .map_or([-1.0, -1.0], |position| [position.x, position.y]);
                if button == MouseButton::Left
                    && state == ElementState::Released
                    && self.world.editor.gizmo.take().is_some()
                {
                    self.world.editor.hover = self.compute_raster_hover();
                    self.update_drag_cursor();
                    self.request_redraw();
                }
                if button == MouseButton::Left
                    && !self.world.camera.play_mode
                    && self.window.cursor.is_some()
                {
                    match state {
                        ElementState::Pressed => {
                            if let Some(direction) = self.window_resize_direction(position) {
                                self.window.wait_for_drag(window::WindowDragPress::Resize {
                                    direction,
                                    start: position,
                                });
                                self.request_redraw();
                                return;
                            }
                        }
                        ElementState::Released => self.window.reset_drag(),
                    }
                }
                let camera_menu_was_open = self
                    .interface
                    .layer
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
                ) = if let Some(gui) = &mut self.interface.layer {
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
                if !self.world.camera.play_mode
                    && let Some(mode) = edit_mode_events.last().copied()
                {
                    self.set_edit_mode(mode);
                }
                if self.handle_sidebar_mouse(button, state, position) {
                    self.request_redraw();
                    return;
                }
                if button == MouseButton::Left && !self.world.camera.play_mode {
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
                if button == MouseButton::Left && !self.world.camera.play_mode {
                    let mut activated = None;
                    for (control, event) in window_events {
                        if interface::handle_button_activation(
                            &mut self.interface.presses.window_control[control.index()],
                            event,
                        ) {
                            activated = Some(control);
                        }
                    }
                    if state == ElementState::Released && self.pressed_window_control().is_some() {
                        self.interface.presses.window_control = [false; WindowControl::ALL.len()];
                        self.request_redraw();
                    }
                    if let Some(control) = activated {
                        self.activate_window_control(control, event_loop);
                        return;
                    }
                }
                if button == MouseButton::Left && !self.world.camera.play_mode {
                    let mut activate = false;
                    for event in play_button_events {
                        if let GuiInputEvent::PointerButton {
                            button: MouseButton::Left,
                            state,
                        } = event
                        {
                            match state {
                                ElementState::Pressed => self.interface.presses.play = true,
                                ElementState::Released => {
                                    activate = self.interface.presses.play;
                                    self.interface.presses.play = false;
                                }
                            }
                        }
                    }
                    if state == ElementState::Released {
                        self.interface.presses.play = false;
                    }
                    if activate {
                        self.enter_play_mode();
                    }
                } else if button == MouseButton::Left && state == ElementState::Released {
                    self.interface.presses.play = false;
                }
                if button == MouseButton::Left && !self.world.camera.play_mode {
                    let mut toggles = [false; GuiMenu::ALL.len()];
                    for (menu_event, event) in menu_events {
                        match menu_event {
                            MenuEvent::Toggle(menu) => {
                                toggles[menu.index()] |= interface::handle_button_activation(
                                    &mut self.interface.presses.menu[menu.index()],
                                    event,
                                );
                            }
                            MenuEvent::Row { .. } => {}
                        }
                    }
                    if state == ElementState::Released {
                        self.interface.presses.menu = [false; GuiMenu::ALL.len()];
                    }
                    for menu in GuiMenu::ALL {
                        if !toggles[menu.index()] {
                            continue;
                        }
                        let open = self
                            .interface
                            .layer
                            .as_ref()
                            .is_some_and(|gui| !gui.menu_open(menu));
                        if let Some(gui) = &mut self.interface.layer {
                            gui.set_menu_open(menu, open);
                        }
                        if menu == GuiMenu::Camera {
                            self.persistence.state.interface.camera_settings_menu.open = open;
                            self.mark_gui_state_dirty(GuiStateSection::CameraSettingsMenu);
                        }
                        self.request_redraw();
                    }
                }
                if button == MouseButton::Left
                    && state == ElementState::Pressed
                    && !self.world.camera.play_mode
                    && let Some(gui) = &self.interface.layer
                    && gui.window_drag_area_at(gui.logical_position(position))
                {
                    self.window
                        .wait_for_drag(window::WindowDragPress::Move { start: position });
                }
                if gui_blocked {
                    if state == ElementState::Released
                        && self.world.camera.drag_button == Some(button)
                    {
                        self.world.camera.drag_button = None;
                        self.world.camera.drag_started = false;
                        self.update_drag_cursor();
                    }
                    self.request_redraw();
                    return;
                }
                if !self.world.camera.play_mode
                    && matches!(button, MouseButton::Right | MouseButton::Middle)
                {
                    if state == ElementState::Pressed {
                        self.world.camera.drag_button = Some(button);
                        self.world.camera.drag_started = false;
                        self.update_drag_cursor();
                    } else if self.world.camera.drag_button == Some(button) {
                        self.world.camera.drag_button = None;
                        self.world.camera.drag_started = false;
                        self.update_drag_cursor();
                    }
                }
                if !self.world.camera.play_mode
                    && button == MouseButton::Left
                    && state == ElementState::Pressed
                    && !self.press_gizmo_handle()
                {
                    self.select_at_cursor();
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                let previous = self.window.cursor.replace(position);
                let raster_hover = self.compute_raster_hover();
                let raster_changed = self.world.editor.hover != raster_hover;
                self.world.editor.hover = raster_hover;
                if self.world.camera.play_mode {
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
                if self.window.dragging() {
                    return;
                }
                if self.window.waiting_for_drag() {
                    self.update_window_drag([position.x, position.y]);
                    return;
                }
                self.update_drag_cursor();
                if self.update_sidebar_drag([position.x, position.y]) {
                    self.request_redraw();
                    return;
                }
                let camera_menu_was_open = self
                    .interface
                    .layer
                    .as_ref()
                    .is_some_and(|gui| gui.menu_open(GuiMenu::Camera));
                let (gui_blocked, gui_hover_changed) =
                    self.interface.layer.as_mut().map_or((false, false), |gui| {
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
                    let commands =
                        window::world_commands_from_window_event(&original_event, context);
                    if !self.world.camera.drag_started
                        && commands
                            .iter()
                            .any(|command| matches!(command, WorldCommand::PanCamera { .. }))
                    {
                        self.world.camera.drag_started = true;
                        self.update_drag_cursor();
                    }
                    self.forward_world_commands(commands);
                }
            }
            WindowEvent::CursorLeft { .. } => {
                self.window.cursor = None;
                self.world.editor.hover = world::RasterHover::default();
                if let Some(gui) = &mut self.interface.layer {
                    gui.clear_pointer();
                }
                self.update_drag_cursor();
                self.request_redraw();
            }
            WindowEvent::ModifiersChanged(modifiers) => self.window.modifiers = modifiers,
            WindowEvent::KeyboardInput { event, .. } => {
                profile::message(format!("key {:?} {:?}", event.physical_key, event.state));
                if let PhysicalKey::Code(key) = event.physical_key {
                    let routed = self.interface.layer.as_mut().is_some_and(|gui| {
                        gui.route_keyboard_event(key, event.state, self.window.modifiers.state())
                    });
                    if routed {
                        let mode = self
                            .interface
                            .layer
                            .as_mut()
                            .and_then(|gui| gui.take_edit_mode_events().last().copied());
                        if let Some(mode) = mode
                            && !self.world.camera.play_mode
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
                let commands = window::world_commands_from_window_event(&original_event, context);
                self.forward_world_commands(commands);
            }
            WindowEvent::Focused(false) => {
                self.interface.presses.play = false;
                self.interface.presses.menu = [false; GuiMenu::ALL.len()];
                self.interface.presses.window_control = [false; WindowControl::ALL.len()];
                if let Some(gui) = &mut self.interface.layer {
                    gui.cancel_interaction();
                }
                self.world.camera.drag_button = None;
                self.world.camera.drag_started = false;
                self.world.editor.gizmo = None;
                self.cancel_sidebar_drag();
                self.window.reset_drag();
                self.update_drag_cursor();
                let commands = window::world_commands_from_window_event(
                    &original_event,
                    self.world_input_context(None),
                );
                self.forward_world_commands(commands);
                if self.world.camera.play_mode {
                    self.release_play_mouse();
                    self.request_redraw();
                }
            }
            WindowEvent::Focused(true) => {
                if self.world.camera.play_mode {
                    self.capture_play_mouse();
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                profile::message(format!("wheel {delta:?} at {:?}", self.window.cursor));
                let (horizontal, vertical) = window::scroll_lines(&delta);
                let position = self
                    .window
                    .cursor
                    .map_or([-1.0, -1.0], |position| [position.x, position.y]);
                let camera_menu_was_open = self
                    .interface
                    .layer
                    .as_ref()
                    .is_some_and(|gui| gui.menu_open(GuiMenu::Camera));
                let (gui_blocked, menu_events) =
                    self.interface
                        .layer
                        .as_mut()
                        .map_or((false, Vec::new()), |gui| {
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
                let commands = window::world_commands_from_window_event(&original_event, context);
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
        self.adopt_chunk_model_result();
        let now = Instant::now();
        let mut wake_at: Option<Instant> = None;
        if let Some(retry_at) = self.surface.retry_at {
            if now >= retry_at {
                self.surface.retry_at = None;
                self.request_surface_frame();
            } else {
                wake_at = Some(retry_at);
            }
        }
        if let Some(changed_at) = self.persistence.changed_at() {
            let save_at = changed_at + persistence::GUI_STATE_SAVE_DELAY;
            if now >= save_at {
                if !self.save_gui_state(false) {
                    let retry_at = now + persistence::GUI_STATE_SAVE_DELAY;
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

/// 不创建窗口与 GPU 资源的应用实例，供各子模块的测试驱动状态转换。
#[cfg(test)]
fn test_app(gui: Option<GuiLayer>) -> App {
    let (world_commands, _world_command_receiver) = tokio::sync::mpsc::unbounded_channel();
    let mut world = world::WorldState::default();
    world.task.commands = Some(world_commands);
    App {
        surface: surface::SurfaceState::new(None, None),
        interface: interface::Interface {
            layer: gui,
            ..interface::Interface::default()
        },
        world,
        path_tracing: path_tracing::Controls::new(&crate::gui_state::PathTracingGuiState::default()),
        persistence: persistence::Persistence::default(),
        runtime: Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("测试 runtime"),
        window: window::WindowState::default(),
    }
}

#[cfg(test)]
fn move_cursor_to(app: &mut App, physical: [f64; 2]) {
    app.window.cursor = Some(winit::dpi::PhysicalPosition::new(physical[0], physical[1]));
}
