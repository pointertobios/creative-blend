//! 交给路径追踪的一帧快照，以及由它冻结出的 GPU 输入与帧序状态。

use std::sync::Arc;

use glam::Mat4;

use crate::{
    bvh::Sbvh,
    guides::{FrameCamera, GuideSegment},
    scene::{SceneTextures, SunLight, TraceMaterial, TraceTriangle},
};

use super::PathTracingSettings;

/// 一帧的渲染目标：分辨率与该帧的相机快照。
#[derive(Clone, Copy)]
pub struct TraceView {
    pub width: u32,
    pub height: u32,
    pub camera: FrameCamera,
}

/// 一帧的场景内容：几何、材质、贴图、空间索引与太阳。
#[derive(Clone)]
pub struct TraceScene {
    pub world_revision: u64,
    pub triangles: Arc<[TraceTriangle]>,
    pub materials: Arc<[TraceMaterial]>,
    pub textures: Arc<SceneTextures>,
    pub bvh: Arc<Sbvh>,
    pub light: SunLight,
}

/// 一个 tick 交给路径追踪的不可变场景快照。
pub struct TraceFrame {
    pub view: TraceView,
    pub scene: TraceScene,
    pub settings: PathTracingSettings,
    /// 色调映射的目标峰值，相对 SDR 白；每个样本先映射再累加。
    pub tone_map_peak: f32,
    /// 本帧要叠加的空间引导线；空切片表示不画覆盖层。不参与光学模拟与历史累积。
    pub guides: Arc<[GuideSegment]>,
}

/// 决定是否需要重建输入与历史累积的键：任一字段不同都要重建。
#[derive(Clone, Copy, PartialEq)]
pub(super) struct TraceKey {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) world_revision: u64,
    pub(super) view_projection: Mat4,
    pub(super) light: SunLight,
    pub(super) reflections: u32,
    pub(super) samples: u32,
    pub(super) history_cap: u32,
    pub(super) converge_blend_start: u32,
    pub(super) converge_blend_span: u32,
    pub(super) tone_map_peak: f32,
}

/// 决定历史累积能否复用的场景标识：只有分辨率、几何、太阳或反射次数变化时才重建。
#[derive(Clone, Copy, PartialEq)]
pub(super) struct SceneKey {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) world_revision: u64,
    pub(super) light: SunLight,
    pub(super) reflections: u32,
}

/// 已经在 GPU 侧冻结的帧输入：矩阵与相机参数按统一缓冲的布局存放。
#[derive(Clone)]
pub(super) struct TraceInput {
    pub(super) view: InputView,
    pub(super) scene: TraceScene,
    pub(super) settings: PathTracingSettings,
    pub(super) tone_map_peak: f32,
}

impl TraceInput {
    /// 决定历史累积能否复用的场景标识。
    pub(super) fn scene_key(&self) -> SceneKey {
        SceneKey {
            width: self.view.width,
            height: self.view.height,
            world_revision: self.scene.world_revision,
            light: self.scene.light,
            reflections: self.settings.reflections,
        }
    }
}

/// 输入里的相机参数：视投影与同一时刻的逆矩阵，以及相机位置与朝向。
#[derive(Clone, Copy)]
pub(super) struct InputView {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) view_projection: [[f32; 4]; 4],
    pub(super) inverse_view_projection: [[f32; 4]; 4],
    pub(super) camera_position: [f32; 4],
    pub(super) camera_forward: [f32; 4],
}

/// 一帧内所有 GPU 共享的相机与随机序列参数。
#[derive(Clone, Copy)]
pub(super) struct FrameParams {
    pub(super) frame_index: u32,
    pub(super) frame_seed: u32,
    pub(super) camera_moved: bool,
    pub(super) previous_view_projection: [[f32; 4]; 4],
    pub(super) read_index: usize,
}

/// 帧序与当前输入：决定历史累积能否复用、历史缓冲读写哪一组。
pub(super) struct Frames {
    pub(super) input: Option<TraceInput>,
    pub(super) index: u32,
    pub(super) seed: u32,
    pub(super) read_index: usize,
    pub(super) previous_view_projection: [[f32; 4]; 4],
    pub(super) last_key: Option<TraceKey>,
}

impl Frames {
    pub(super) fn new() -> Self {
        Self {
            input: None,
            index: 0,
            seed: random_frame_seed(),
            read_index: 0,
            previous_view_projection: Mat4::IDENTITY.to_cols_array_2d(),
            last_key: None,
        }
    }
}

fn random_frame_seed() -> u32 {
    use std::hash::{BuildHasher, Hasher};

    std::collections::hash_map::RandomState::new()
        .build_hasher()
        .finish() as u32
}
