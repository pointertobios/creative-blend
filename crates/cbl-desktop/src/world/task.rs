//! 世界任务：命令翻译、相机推进、帧构建与后台主循环。

use std::{
    sync::{Arc, Mutex, RwLock},
    time::{Duration, Instant},
};

use cbl_path_tracer::{
    ChunkModelState, FrameCamera, LatestFrame, PathTracer, PathTracingSettings, PresentPacing,
    TraceFrame, TraceScene, TraceStep, TraceView,
};
use tokio::{runtime::Handle, sync::mpsc::UnboundedReceiver, task::JoinHandle};

use crate::{
    gui_state::GpuBalanceState,
    profile::{profile_scope, profile_span, register_task_row},
    renderer::{ComputeGpu, PresentedGpu},
};

use super::{EntityMesh, SceneNode, SharedScene, SharedView, World, WorldCommand};

/// 单个世界 tick 的最大时长，避免长时间停顿后相机一次走完剩余路程。
const MAX_WORLD_TICK: Duration = Duration::from_millis(50);
/// 尚无有效视口尺寸时世界循环的休眠间隔，避免空转。
const IDLE_SLEEP: Duration = Duration::from_millis(16);

/// 启动后台世界任务所需的共享资源与初始命令。
pub(crate) struct WorldTaskSetup {
    /// 呈现层建好的 GPU 资源；其余参与采样的 GPU 由世界任务自行枚举并创建设备。
    pub gpu: PresentedGpu,
    pub view: SharedView,
    /// 发布给业务层的场景快照。
    pub scene: SharedScene,
    pub settings: Arc<RwLock<PathTracingSettings>>,
    /// 与呈现层共享的呈现节奏；每取得一个呈现许可才提交下一个分块。
    pub present_pacing: Arc<PresentPacing>,
    pub latest_frame: Arc<RwLock<Option<LatestFrame>>>,
    pub initial_commands: Vec<WorldCommand>,
    /// 上次运行得到的多卡行分工；设备组合一致时作为本次调整的起点。
    pub remembered_balance: Option<GpuBalanceState>,
    /// 行分工调整后写回，由业务层持久化。
    pub balance_result: Arc<Mutex<Option<GpuBalanceState>>>,
    /// 上次运行保存的分块模型参数。
    pub remembered_chunk_model: Option<ChunkModelState>,
    /// 模型在线学习后的参数快照写回，由业务层持久化。
    pub chunk_model_result: Arc<Mutex<Option<ChunkModelState>>>,
    /// 色调映射的目标峰值，相对 SDR 白；每帧交给路径追踪逐样本映射。
    pub tone_map_peak: f32,
}

/// 在 tokio runtime 上启动世界主循环，返回其任务句柄。
pub(crate) fn spawn_world_task(
    handle: &Handle,
    setup: WorldTaskSetup,
    commands: UnboundedReceiver<WorldCommand>,
) -> JoinHandle<()> {
    handle.spawn(world_loop(setup, commands))
}

/// 只有设备组合完全一致时，上次运行得到的权重才有参考价值。
pub(super) fn remembered_weights_for(
    balance: Option<&GpuBalanceState>,
    devices: &[String],
) -> Option<Vec<f32>> {
    balance
        .filter(|balance| {
            balance.devices.as_slice() == devices && balance.weights.len() == devices.len()
        })
        .map(|balance| balance.weights.clone())
}

/// 世界主循环：每个 tick 在 `spawn_blocking` 里构建几何并提交路径追踪，等待期间处理相机与
/// 移动命令并推进相机；改世界的命令留到取回世界对象后再应用。追踪器还有块没提交完（等 GPU
/// 完成回调）时返回 `Busy`，循环短暂休眠后重试；提交完成由设备回调通知，不阻塞等待 GPU。
/// 呈现节奏由界面自己决定，这里只管发布完成的帧。
async fn world_loop(setup: WorldTaskSetup, mut commands: UnboundedReceiver<WorldCommand>) {
    let _task_row = register_task_row("world");
    let WorldTaskSetup {
        gpu,
        view,
        scene,
        settings,
        present_pacing,
        latest_frame,
        initial_commands,
        remembered_balance,
        balance_result,
        remembered_chunk_model,
        chunk_model_result,
        tone_map_peak,
    } = setup;
    let mut world = World::default();
    let mut play = PlayMovement::default();
    let mut play_mode = false;
    for command in initial_commands {
        if apply_command(&mut world, &view, &mut play, &mut play_mode, command) {
            return;
        }
    }
    let tracer_pacing = present_pacing.clone();
    let (tracer, device_names) = tokio::task::spawn_blocking(move || {
        profile_scope!("world.gpu_workers_init");
        let PresentedGpu {
            backend,
            info,
            device,
            queue,
            compute,
            ..
        } = gpu;
        let mut gpu_workers = vec![(info.name.clone(), device, queue, true)];
        for ComputeGpu {
            name,
            device,
            queue,
        } in compute.recv().unwrap_or_default()
        {
            gpu_workers.push((name, Arc::new(device), Arc::new(queue), false));
        }
        for (name, _, _, presenting) in &gpu_workers {
            crate::profile::message(format!("adapter {name} (presenting: {presenting})"));
        }
        let device_names: Vec<String> = gpu_workers.iter().map(|(name, ..)| name.clone()).collect();
        let remembered_weights = remembered_weights_for(remembered_balance.as_ref(), &device_names);
        if let Some(weights) = &remembered_weights {
            let shares = weights
                .iter()
                .map(|weight| format!("{weight:.2}"))
                .collect::<Vec<_>>()
                .join(", ");
            crate::profile::message(format!("gpu balance: reuse {shares}"));
        }
        let tracer = PathTracer::new(
            backend,
            gpu_workers,
            remembered_weights.as_deref(),
            Some(tracer_pacing),
            remembered_chunk_model.as_ref(),
        );
        (tracer, device_names)
    })
    .await
    .expect("路径追踪器初始化任务失败");
    let tracer = Arc::new(Mutex::new(tracer));
    let mut last_tick = Instant::now();

    'world: loop {
        let has_view = {
            let view = view.read().unwrap();
            view.width != 0 && view.height != 0
        };
        if !has_view {
            let mut stop = false;
            while let Ok(command) = commands.try_recv() {
                if apply_command(&mut world, &view, &mut play, &mut play_mode, command) {
                    stop = true;
                    break;
                }
            }
            profile_scope!("world.discard_pending_frames", {
                present_pacing.discard_pending_frames();
            });
            let now = Instant::now();
            let dt = now
                .duration_since(last_tick)
                .min(MAX_WORLD_TICK)
                .as_secs_f32();
            last_tick = now;
            advance_camera(&view, dt, play_mode, &play);
            if stop {
                break;
            }
            tokio::time::sleep(IDLE_SLEEP).await;
            continue;
        }

        // 等待下一个呈现许可；期间照常处理命令，避免界面交互被帧节奏挡住。
        let mut stop = false;
        loop {
            tokio::select! {
                _ = present_pacing.wait_for_frame() => break,
                command = commands.recv() => match command {
                    Some(command) => {
                        if profile_scope!("world.wait_frame_command", {
                            apply_command(&mut world, &view, &mut play, &mut play_mode, command)
                        }) {
                            stop = true;
                            break;
                        }
                    }
                    None => {
                        stop = true;
                        break;
                    }
                },
            }
        }
        if stop {
            break 'world;
        }

        let trace_settings = profile_scope!("world.settings_read", { *settings.read().unwrap() });
        let now = Instant::now();
        let dt = now
            .duration_since(last_tick)
            .min(MAX_WORLD_TICK)
            .as_secs_f32();
        last_tick = now;
        advance_camera(&view, dt, play_mode, &play);

        // 几何构建与路径追踪提交都在阻塞线程上完成；等待期间应用与它们无关的
        // 相机与移动命令，世界命令推迟到取回世界对象之后。
        let mut join = {
            let tracer = tracer.clone();
            let latest_frame = latest_frame.clone();
            let frame_view = view.clone();
            let frame_scene = scene.clone();
            tokio::task::spawn_blocking(move || {
                let mut world = world;
                let frame = profile_scope!("world.build_frame", {
                    build_trace_frame(
                        &mut world,
                        &frame_view,
                        &frame_scene,
                        trace_settings,
                        tone_map_peak,
                    )
                });
                let step = frame.map(|frame| {
                    profile_scope!("world.render_frame");
                    let mut tracer =
                        profile_scope!("world.tracer_lock", { tracer.lock().unwrap() });
                    tracer.render_frame(frame, &latest_frame)
                });
                (world, step)
            })
        };

        let mut pending = Vec::new();
        let join_result = loop {
            if stop {
                break join.await;
            }
            tokio::select! {
                result = &mut join => break result,
                command = commands.recv() => match command {
                    Some(command) => {
                        if needs_world(&command) {
                            pending.push(command);
                        } else if apply_view_command(&view, &mut play, &mut play_mode, command) {
                            stop = true;
                        }
                    }
                    None => stop = true,
                },
            }
        };
        let (restored_world, step) = match join_result {
            Ok(result) => result,
            Err(error) => {
                log::error!("世界帧任务失败：{error}");
                break;
            }
        };
        world = restored_world;
        if !stop {
            profile_scope!("world.apply_pending_commands", {
                for command in pending {
                    if apply_command(&mut world, &view, &mut play, &mut play_mode, command) {
                        stop = true;
                        break;
                    }
                }
            });
        }

        let keep_going = match step {
            Some(step) => {
                let mut tracer = profile_scope!("world.tracer_lock", { tracer.lock().unwrap() });
                profile_scope!("world.collect_results", {
                    if let Some(weights) = tracer.take_balance_result() {
                        *balance_result.lock().unwrap() = Some(GpuBalanceState {
                            devices: device_names.clone(),
                            weights,
                        });
                    }
                    if let Some(state) = tracer.take_chunk_model_state(false) {
                        *chunk_model_result.lock().unwrap() = Some(state);
                    }
                });
                !matches!(step, TraceStep::Failed)
            }
            None => true,
        };
        if !keep_going {
            stop = true;
        }
        if stop {
            break;
        }
    }
    profile_scope!("world.finalize_chunk_model", {
        if let Some(state) = tracer.lock().unwrap().take_chunk_model_state(true) {
            *chunk_model_result.lock().unwrap() = Some(state);
        }
    });
}

/// 命令是否要修改世界状态；这类命令必须在阻塞任务结束、世界对象取回后再应用。
pub(super) fn needs_world(command: &WorldCommand) -> bool {
    matches!(
        command,
        WorldCommand::CreateEntity { .. }
            | WorldCommand::TranslateEntity { .. }
            | WorldCommand::RotateEntity { .. }
            | WorldCommand::ScaleEntity { .. }
            | WorldCommand::SetGuides { .. }
    )
}

/// 应用一条世界命令；返回 `true` 表示收到停止请求。
pub(super) fn apply_command(
    world: &mut World,
    view: &SharedView,
    play: &mut PlayMovement,
    play_mode: &mut bool,
    command: WorldCommand,
) -> bool {
    apply_command_inner(Some(world), view, play, play_mode, command)
}

/// 应用只影响相机与移动状态的命令；阻塞任务运行期间使用。
pub(super) fn apply_view_command(
    view: &SharedView,
    play: &mut PlayMovement,
    play_mode: &mut bool,
    command: WorldCommand,
) -> bool {
    debug_assert!(!needs_world(&command), "世界命令必须有世界状态才能应用");
    apply_command_inner(None, view, play, play_mode, command)
}

/// 应用一条命令；`world` 为 `None` 时只接受相机与移动命令。
#[allow(
    clippy::let_unit_value,
    reason = "profile_span! 在未启用 profile 时展开为 ()"
)]
fn apply_command_inner(
    world: Option<&mut World>,
    view: &SharedView,
    play: &mut PlayMovement,
    play_mode: &mut bool,
    command: WorldCommand,
) -> bool {
    let _command_scope = match &command {
        WorldCommand::CreateEntity { .. } => profile_span!("cmd.CreateEntity"),
        WorldCommand::RotateCamera { .. } => profile_span!("cmd.RotateCamera"),
        WorldCommand::TranslateEntity { .. } => profile_span!("cmd.TranslateEntity"),
        WorldCommand::RotateEntity { .. } => profile_span!("cmd.RotateEntity"),
        WorldCommand::ScaleEntity { .. } => profile_span!("cmd.ScaleEntity"),
        WorldCommand::PanCamera { .. } => profile_span!("cmd.PanCamera"),
        WorldCommand::MoveCameraForward { .. } => profile_span!("cmd.MoveCameraForward"),
        WorldCommand::AdjustVerticalFov { .. } => profile_span!("cmd.AdjustVerticalFov"),
        WorldCommand::AdjustBuildMoveDistance { .. } => {
            profile_span!("cmd.AdjustBuildMoveDistance")
        }
        WorldCommand::SetMovement { .. } => profile_span!("cmd.SetMovement"),
        WorldCommand::SetPlayMode(_) => profile_span!("cmd.SetPlayMode"),
        WorldCommand::ClearMovement => profile_span!("cmd.ClearMovement"),
        WorldCommand::SetGuides { .. } => profile_span!("cmd.SetGuides"),
        WorldCommand::Stop => profile_span!("cmd.Stop"),
    };
    match command {
        WorldCommand::Stop => return true,
        WorldCommand::CreateEntity {
            parent,
            name,
            model,
            transform,
        } => {
            let Some(world) = world else {
                return false;
            };
            if let Err(parent) = world.add_named_entity(parent, name, model, transform) {
                log::error!("无法创建实体：父实体索引 {} 不存在", parent.0);
            }
        }
        WorldCommand::RotateCamera { delta: [dx, dy] } => {
            view.write().unwrap().camera.rotate(dx, dy);
        }
        WorldCommand::TranslateEntity { id, delta } => {
            let Some(world) = world else {
                return false;
            };
            world.translate_entity(id, delta);
        }
        WorldCommand::RotateEntity { id, axis, angle } => {
            let Some(world) = world else {
                return false;
            };
            world.rotate_entity(id, axis, angle);
        }
        WorldCommand::ScaleEntity { id, axis, factor } => {
            let Some(world) = world else {
                return false;
            };
            world.scale_entity(id, axis, factor);
        }
        WorldCommand::PanCamera {
            delta: [dx, dy],
            viewport_height,
        } => {
            view.write().unwrap().camera.pan(dx, dy, viewport_height);
        }
        WorldCommand::MoveCameraForward { steps } => {
            view.write().unwrap().camera.move_forward(steps);
        }
        WorldCommand::AdjustVerticalFov { steps } => {
            view.write().unwrap().camera.adjust_fov(steps);
        }
        WorldCommand::AdjustBuildMoveDistance { steps } => {
            view.write()
                .unwrap()
                .camera
                .adjust_build_move_distance(steps);
        }
        WorldCommand::SetMovement { direction, active } => play.set_direction(direction, active),
        WorldCommand::SetPlayMode(mode) => {
            *play_mode = mode;
            if mode {
                play.clear();
            }
        }
        WorldCommand::ClearMovement => {
            play.clear();
            view.write().unwrap().camera.stop_play_movement();
        }
        WorldCommand::SetGuides { segments } => {
            let Some(world) = world else {
                return false;
            };
            world.guides = Arc::from(segments);
        }
    }
    false
}

pub(super) fn advance_camera(view: &SharedView, dt: f32, play_mode: bool, play: &PlayMovement) {
    profile_scope!("world.camera_update", {
        let mut view = view.write().unwrap();
        view.camera.update(dt);
        if play_mode {
            let direction = play.direction(view.camera.direction());
            view.camera.update_play_movement(dt, direction);
        }
    });
}

pub(super) fn build_trace_frame(
    world: &mut World,
    view: &SharedView,
    scene: &SharedScene,
    settings: PathTracingSettings,
    tone_map_peak: f32,
) -> Option<TraceFrame> {
    let (
        width,
        height,
        view_projection,
        camera_view,
        camera_position,
        camera_forward,
        pixels_per_world,
    ) = {
        let view = profile_scope!("world.view_read", { view.read().unwrap() });
        if view.width == 0 || view.height == 0 {
            return None;
        }
        (
            view.width,
            view.height,
            view.camera
                .view_projection(view.width as f32 / view.height as f32),
            view.camera.view(),
            view.camera.position(),
            view.camera.direction(),
            view.camera.pixels_per_world(),
        )
    };
    let revision = world.revision;
    let light = world.light;
    let guides = world.guides.clone();
    let geometry = profile_scope!("world.geometry", { world.geometry() });
    profile_scope!("world.publish_scene", {
        publish_scene(
            scene,
            revision,
            &geometry.published.entities,
            &geometry.published.nodes,
        );
    });
    Some(TraceFrame {
        view: TraceView {
            width,
            height,
            camera: FrameCamera {
                view_projection,
                view: camera_view,
                position: camera_position,
                direction: camera_forward,
                pixels_per_world,
            },
        },
        scene: TraceScene {
            world_revision: revision,
            triangles: geometry.trace.triangles.clone(),
            materials: geometry.trace.materials.clone(),
            textures: geometry.trace.textures.clone(),
            bvh: geometry.trace.bvh.clone(),
            light,
        },
        settings,
        tone_map_peak,
        guides,
    })
}

/// 几何变化后把新的场景快照发布给业务层；修订号与实体几何都未变时不做任何事。
fn publish_scene(
    scene: &SharedScene,
    revision: u64,
    entities: &Arc<[EntityMesh]>,
    nodes: &Arc<[SceneNode]>,
) {
    let mut snapshot = scene.write().unwrap();
    if snapshot.revision != revision
        || !Arc::ptr_eq(&snapshot.entities, entities)
        || !Arc::ptr_eq(&snapshot.nodes, nodes)
    {
        *snapshot = Arc::new(super::SceneSnapshot {
            revision,
            entities: entities.clone(),
            nodes: nodes.clone(),
        });
    }
}

/// 播放模式的移动方向输入。
#[derive(Default)]
pub(super) struct PlayMovement {
    forward: bool,
    backward: bool,
    left: bool,
    right: bool,
    up: bool,
    down: bool,
}

impl PlayMovement {
    fn set_direction(&mut self, direction: super::MovementDirection, active: bool) {
        let state = match direction {
            super::MovementDirection::Forward => &mut self.forward,
            super::MovementDirection::Backward => &mut self.backward,
            super::MovementDirection::Left => &mut self.left,
            super::MovementDirection::Right => &mut self.right,
            super::MovementDirection::Up => &mut self.up,
            super::MovementDirection::Down => &mut self.down,
        };
        *state = active;
    }

    pub(super) fn direction(&self, camera_direction: glam::Vec3) -> glam::Vec3 {
        let forward =
            glam::Vec3::new(camera_direction.x, 0.0, camera_direction.z).normalize_or_zero();
        let right = forward.cross(glam::Vec3::Y).normalize_or_zero();
        let direction = forward * (self.forward as i8 - self.backward as i8) as f32
            + right * (self.right as i8 - self.left as i8) as f32
            + glam::Vec3::Y * (self.up as i8 - self.down as i8) as f32;
        direction.normalize_or_zero()
    }

    fn clear(&mut self) {
        *self = Self::default();
    }
}

#[cfg(test)]
mod tests;
