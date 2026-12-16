//! 世界视图与编辑：相机视图快照、场景快照、选中与把手交互、实体树、世界命令与后台任务。

use std::{
    collections::BTreeSet,
    sync::{Arc, Mutex, RwLock},
};

use cbl_path_tracer::{ChunkModelState, FrameCamera, GuideSegment, LatestFrame};
use tokio::{sync::mpsc::UnboundedSender, task::JoinHandle};
use winit::{
    event::{ElementState, KeyEvent, MouseButton},
    keyboard::{KeyCode, PhysicalKey},
};

use crate::{
    edit_mode::EditMode,
    gizmo::{self, GizmoDrag, GuideView},
    gui::{EntityTreeRow, GuiMenu},
    gui_state::{GpuBalanceState, GuiStateSection},
    renderer::{
        PresentedGpu, WorldRenderInputs,
        raster::{RasterFrame, RasterPass},
    },
    selection::{Selection, pick_entity},
    world::{
        EntityId, MeshModel, Model, NormalSource, Reflection, ReflectionSource, SceneSnapshot,
        SharedScene, SharedView, Surface, Transform, ViewState, WorldCommand,
    },
    world_axis,
};

use super::App;

/// 光栅层当前被指针悬停的把手轴：`None` 表示没有悬停。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct RasterHover {
    gizmo: Option<usize>,
    axis: Option<usize>,
}

/// 正在拖动的把手轴与它作用的实体。
#[derive(Clone, Copy, Debug)]
pub(super) struct GizmoDragState {
    entity: EntityId,
    drag: GizmoDrag,
}

/// 把手交互：按下后先等待指针位移，位移出现才进入拖动。
#[derive(Clone, Copy, Debug)]
pub(super) enum GizmoInteraction {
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

/// 等待父实体出现后再创建的子实体；`sent` 表示命令已发出、等待快照确认。
pub(super) struct PendingEntity {
    parent_name: &'static str,
    name: &'static str,
    model: MeshModel,
    transform: Transform,
    sent: bool,
}

/// 世界任务：命令通道与任务句柄。
#[derive(Default)]
pub(super) struct WorldTask {
    pub(super) commands: Option<UnboundedSender<WorldCommand>>,
    pub(super) handle: Option<JoinHandle<()>>,
}

/// 相机的指针拖动与播放模式。
#[derive(Default)]
pub(super) struct CameraMotion {
    pub(super) play_mode: bool,
    /// 正在按住以旋转或平移相机的鼠标键。
    pub(super) drag_button: Option<MouseButton>,
    pub(super) drag_started: bool,
}

/// 世界编辑状态：选中、编辑模式、把手交互与实体树。
#[derive(Default)]
pub(super) struct Editor {
    pub(super) selection: Selection,
    pub(super) mode: EditMode,
    /// 最近一次提交给世界的覆盖层线段，用于避免相机静止时重复发送。
    pub(super) sent_guides: Option<Vec<GuideSegment>>,
    /// 光栅层当前悬停的把手轴，用于只在悬停状态变化时重绘。
    pub(super) hover: RasterHover,
    /// 正在交互的把手；按下只记录起点，指针位移后才驱动世界实体。
    pub(super) gizmo: Option<GizmoInteraction>,
    /// 实体树里被折叠了子树的实体；后代行不再显示。
    pub(super) collapsed: BTreeSet<EntityId>,
    pub(super) pending: Vec<PendingEntity>,
}

/// 世界任务与业务层共享的全部运行期状态。
pub(super) struct WorldState {
    /// 世界任务写入、主线程读取的相机与视口尺寸。
    pub(super) view: SharedView,
    /// 世界发布给业务层的场景快照，用于拾取与生成引导线。
    pub(super) scene: SharedScene,
    /// 世界任务最近发布完成的一整帧。
    pub(super) frame: Arc<RwLock<Option<LatestFrame>>>,
    /// 世界 Render 控件管线每帧读取的画面输入。
    pub(super) render_inputs: Arc<RwLock<WorldRenderInputs>>,
    /// 世界视口控件创建后要交给世界任务的呈现 GPU 资源。
    pub(super) pending_gpu: Option<PresentedGpu>,
    pub(super) task: WorldTask,
    pub(super) camera: CameraMotion,
    pub(super) editor: Editor,
    /// 世界任务标定完成后写回的行分工，由持久化层收下。
    pub(super) balance_result: Arc<Mutex<Option<GpuBalanceState>>>,
    /// 世界任务持续学习后写回的分块模型参数，由持久化层收下。
    pub(super) chunk_model_result: Arc<Mutex<Option<ChunkModelState>>>,
}

impl Default for WorldState {
    fn default() -> Self {
        Self {
            view: Arc::new(RwLock::new(ViewState::default())),
            scene: Arc::new(RwLock::new(Arc::new(SceneSnapshot::default()))),
            frame: Arc::new(RwLock::new(None)),
            render_inputs: Arc::new(RwLock::new(WorldRenderInputs::default())),
            pending_gpu: None,
            task: WorldTask::default(),
            camera: CameraMotion::default(),
            editor: Editor::default(),
            balance_result: Arc::new(Mutex::new(None)),
            chunk_model_result: Arc::new(Mutex::new(None)),
        }
    }
}

/// 首启场景里的根实体；父子关系由 [`pending_entities`] 在父实体出现后补上。
pub(super) fn initial_world_commands() -> [WorldCommand; 2] {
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
pub(super) fn pending_entities() -> Vec<PendingEntity> {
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

impl App {
    pub(super) fn exit_play_mode(&mut self) {
        self.world.camera.play_mode = false;
        self.release_play_mouse();
        self.interface.presses.play = false;
        self.send_world_command(WorldCommand::SetPlayMode(false));
        self.send_world_command(WorldCommand::ClearMovement);
        if let Some(gui) = &mut self.interface.layer {
            gui.set_enabled(true);
        }
        self.refresh_guides();
        self.request_redraw();
    }

    pub(super) fn set_edit_mode(&mut self, mode: EditMode) {
        if self.world.editor.mode == mode {
            return;
        }
        self.world.editor.mode = mode;
        self.world.editor.gizmo = None;
        self.update_drag_cursor();
        self.refresh_guides();
        self.request_redraw();
    }

    pub(super) fn enter_play_mode(&mut self) {
        self.world.camera.play_mode = true;
        self.window.cursor = None;
        self.world.camera.drag_button = None;
        self.world.camera.drag_started = false;
        self.world.editor.gizmo = None;
        self.interface.presses.play = false;
        self.interface.presses.menu = [false; GuiMenu::ALL.len()];
        self.cancel_sidebar_drag();
        self.window.reset_drag();
        self.send_world_command(WorldCommand::SetPlayMode(true));
        if let Some(gui) = &mut self.interface.layer {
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

    pub(super) fn handle_keyboard_input(&mut self, event: KeyEvent) -> bool {
        if !self.world.camera.play_mode {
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

    /// 在指针位置准备拖动当前悬停的把手轴；没有可拖动的把手时返回 `false`。
    ///
    /// 按下只记录起点，不产生世界命令也不进入拖动样式；按键保持期间出现指针位移后
    /// 才由 [`App::advance_gizmo_interaction`] 转为拖动。
    pub(super) fn press_gizmo_handle(&mut self) -> bool {
        let Some(axis) = self.world.editor.hover.gizmo else {
            return false;
        };
        let Some(entity) = self.world.editor.selection.selected() else {
            return false;
        };
        let (Some(cursor), Some(gui)) = (self.window.cursor, self.interface.layer.as_ref()) else {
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
        let Some(handle) = gizmo::gizmo(self.world.editor.mode, transform, &view) else {
            return false;
        };
        let Some(drag) = gizmo::GizmoDrag::start(&handle, axis, &view, local) else {
            return false;
        };
        self.world.editor.gizmo = Some(GizmoInteraction::Pressed {
            state: GizmoDragState { entity, drag },
            cursor: [cursor.x as f32, cursor.y as f32],
        });
        true
    }

    /// 推进把手交互；按下后第一次指针位移才进入拖动并发送世界命令。
    ///
    /// 返回 `true` 表示这次指针移动已被把手消费，不再驱动相机或其它指针交互。
    pub(super) fn advance_gizmo_interaction(&mut self, cursor: [f32; 2]) -> bool {
        match self.world.editor.gizmo {
            None => false,
            Some(GizmoInteraction::Pressed {
                state,
                cursor: pressed,
            }) => {
                if pressed == cursor {
                    return false;
                }
                self.world.editor.gizmo = Some(GizmoInteraction::Dragging(state));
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
        let Some(mut state) = self.world.editor.gizmo.map(GizmoInteraction::state) else {
            return;
        };
        let Some(gui) = self.interface.layer.as_ref() else {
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
        self.world.editor.gizmo = Some(GizmoInteraction::Dragging(state));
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
    pub(super) fn select_at_cursor(&mut self) {
        let Some(position) = self.window.cursor else {
            return;
        };
        let Some(gui) = self.interface.layer.as_ref() else {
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
            let view = self.world.view.read().unwrap();
            view.camera.ray(uv, width as f32 / height as f32)
        };
        let scene = self.world.scene.read().unwrap().clone();
        let picked = pick_entity(&scene, ray.0, ray.1);
        self.world.editor.selection.click(picked);
        if let Some(id) = picked {
            self.reveal_entity(&scene, id);
        }
        self.refresh_guides();
        self.request_redraw();
    }

    /// 父实体出现在快照后为其待创建的子实体发送创建命令；子实体出现后移出队列。
    ///
    /// 同一子实体只发送一次命令，重复的帧不会造成重复创建。
    pub(super) fn spawn_pending_entities(&mut self, scene: &SceneSnapshot) {
        if self.world.editor.pending.is_empty() {
            return;
        }
        self.world
            .editor
            .pending
            .retain(|pending| !scene.nodes.iter().any(|node| node.name == pending.name));
        let mut commands = Vec::new();
        for pending in &mut self.world.editor.pending {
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
    pub(super) fn entity_tree_rows<'a>(&self, scene: &'a SceneSnapshot) -> Vec<EntityTreeRow<'a>> {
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
            let collapsed = has_children && self.world.editor.collapsed.contains(&node.id);
            rows.push(EntityTreeRow {
                id: node.id,
                name: &node.name,
                depth: node.depth,
                selected: self.world.editor.selection.is_selected(node.id),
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
    pub(super) fn select_tree_row(&mut self, row: usize) -> bool {
        let scene = self.world.scene.read().unwrap().clone();
        let rows = self.entity_tree_rows(&scene);
        let Some(row) = rows.get(row) else {
            return false;
        };
        let id = row.id;
        self.world.editor.selection.click(Some(id));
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
            self.world.editor.collapsed.remove(&node.id);
            if depth == 0 {
                break;
            }
        }
    }

    /// 折叠或展开实体树第 `row` 行实体的子树；返回 `false` 表示该行没有子树。
    pub(super) fn toggle_tree_row(&mut self, row: usize) -> bool {
        let scene = self.world.scene.read().unwrap().clone();
        let rows = self.entity_tree_rows(&scene);
        let Some(row) = rows.get(row) else {
            return false;
        };
        if !row.has_children {
            return false;
        }
        if !self.world.editor.collapsed.remove(&row.id) {
            self.world.editor.collapsed.insert(row.id);
        }
        true
    }

    /// 按当前编辑模式与选中实体重新生成覆盖层；内容未变时不重复发送。
    pub(super) fn refresh_guides(&mut self) {
        let scene = self.world.scene.read().unwrap().clone();
        let viewport = self
            .interface
            .layer
            .as_ref()
            .map_or([0, 0, 1, 1], |gui| gui.viewport_physical());
        let view = self.guide_view(viewport);
        let segments = self.world.editor.selection.displayed_guides(
            &scene,
            self.world.camera.play_mode,
            self.world.editor.mode,
            view,
        );
        if self.world.editor.sent_guides.as_deref() == Some(segments.as_slice()) {
            return;
        }
        self.world.editor.sent_guides = Some(segments.clone());
        self.send_world_command(WorldCommand::SetGuides { segments });
    }

    /// 用物理像素视口构建当前的视图参数。
    fn guide_view(&self, viewport: [u32; 4]) -> GuideView {
        let view = self.world.view.read().unwrap();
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
        let id = self.world.editor.selection.selected()?;
        let scene = self.world.scene.read().unwrap();
        scene.node(id).map(|node| node.world_transform)
    }

    /// 指针当前悬停的把手轴，使用最近发布的世界帧。
    pub(super) fn compute_raster_hover(&self) -> RasterHover {
        let latest = self.world.frame.read().unwrap();
        self.raster_hover_for(latest.as_ref())
    }

    /// 指针在世界帧上的悬停把手轴；Play 模式、指针不在视口内或没有可用世界帧时为 `None`。
    pub(super) fn raster_hover_for(&self, world_frame: Option<&LatestFrame>) -> RasterHover {
        let (Some(gui), Some(cursor)) = (self.interface.layer.as_ref(), self.window.cursor) else {
            return RasterHover::default();
        };
        if self.world.camera.play_mode {
            return RasterHover::default();
        }
        if let Some(interaction) = &self.world.editor.gizmo {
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
                let gizmo = gizmo::gizmo(self.world.editor.mode, transform, &view)?;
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
    pub(super) fn raster_frame(
        &self,
        world_frame: Option<&LatestFrame>,
        hover: RasterHover,
    ) -> RasterFrame {
        let mut raster = RasterFrame::default();
        let Some(gui) = self.interface.layer.as_ref() else {
            return raster;
        };
        if self.world.camera.play_mode {
            return raster;
        }
        let viewport = gui.viewport_physical();
        let Some((guide, camera_view)) =
            world_frame.and_then(|frame| frame_guide_view(frame, viewport))
        else {
            return raster;
        };
        if let Some(transform) = self.selected_transform()
            && let Some(gizmo) = gizmo::gizmo(self.world.editor.mode, transform, &guide)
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

    pub(super) fn send_world_command(&mut self, command: WorldCommand) {
        match &command {
            WorldCommand::AdjustVerticalFov { steps } if *steps != 0.0 => {
                self.mark_gui_state_dirty(GuiStateSection::CameraLens);
            }
            WorldCommand::AdjustBuildMoveDistance { steps } if *steps != 0.0 => {
                self.mark_gui_state_dirty(GuiStateSection::CameraBuild);
            }
            _ => {}
        }
        if let Some(sender) = &self.world.task.commands {
            let _ = sender.send(command);
        }
    }

    pub(super) fn send_world_commands(
        &mut self,
        commands: impl IntoIterator<Item = WorldCommand>,
    ) -> bool {
        let mut sent = false;
        for command in commands {
            self.send_world_command(command);
            sent = true;
        }
        sent
    }

    pub(super) fn forward_world_commands(&mut self, commands: Vec<WorldCommand>) {
        if commands.is_empty() {
            return;
        }
        let camera_menu_was_open = self
            .interface
            .layer
            .as_ref()
            .is_some_and(|gui| gui.menu_open(GuiMenu::Camera));
        if let Some(gui) = &mut self.interface.layer {
            gui.clear_focus();
        }
        self.sync_camera_menu_focus(camera_menu_was_open);
        self.send_world_commands(commands);
        self.request_redraw();
    }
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

#[cfg(test)]
mod tests;
