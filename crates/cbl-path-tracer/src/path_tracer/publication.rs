//! 已发布帧：呈现缓冲、帧率平滑与引导线快照。

use std::{sync::Arc, time::Instant};

use glam::Mat4;
use wgpu::Buffer;

use crate::guides::{FrameCamera, GuideFrame};

use super::buffer::PublishBuffers;

/// 已发布的一帧：呈现缓冲与同帧的相机、引导线快照。
#[derive(Clone)]
pub struct LatestFrame {
    pub pixels: Arc<Buffer>,
    /// 与该帧画面同一相机的快照；光栅层用它放置三维把手与世界三向轴。
    pub camera: Option<Arc<FrameCamera>>,
    /// 与该帧画面同一相机的引导线快照；`None` 表示本帧不画覆盖层。
    pub guides: Option<Arc<GuideFrame>>,
    pub width: u32,
    pub height: u32,
    pub fps: f32,
}

/// 决定"画面开销是否可比"的最小特征：视投影与视口尺寸。标定用它判断两次发布之间有没有变化。
#[derive(Clone, Copy, PartialEq)]
pub(super) struct SceneSignature {
    pub(super) view_projection: [[f32; 4]; 4],
    pub(super) width: u32,
    pub(super) height: u32,
}

/// 按帧序号奇偶保存已提交帧的引导线快照，与 `display` 的双缓冲一一对应。
///
/// 发布帧 `N` 时取同一奇偶槽位；`N + 2` 在同一帧发布之后才提交，因此两个槽位足够。
#[derive(Default)]
pub(super) struct GuideFrames {
    slots: [Option<Arc<GuideFrame>>; 2],
}

impl GuideFrames {
    pub(super) fn submit(&mut self, frame_index: u32, frame: Arc<GuideFrame>) {
        self.slots[frame_index as usize % 2] = Some(frame);
    }

    pub(super) fn published(&self, frame_index: u32) -> Option<Arc<GuideFrame>> {
        self.slots[frame_index as usize % 2].clone()
    }

    pub(super) fn clear(&mut self) {
        self.slots = [None, None];
    }
}

/// 发布状态：整帧吞吐、呈现缓冲与最近发布时的画面特征。
pub(super) struct Publication {
    /// 上一次整帧发布完成的时刻，用于计算整帧吞吐。
    pub(super) last_publish_at: Option<Instant>,
    pub(super) smoothed_fps: f32,
    pub(super) buffers: Option<PublishBuffers>,
    /// 最近一次发布出去的帧序号，避免同一帧重复发布。
    pub(super) published_frame: Option<u32>,
    /// 已提交帧的引导线快照，按帧序号奇偶保存。
    pub(super) guide_frames: GuideFrames,
    /// 当前帧的画面特征（视投影与视口尺寸），用来判断两次发布之间画面有没有变。
    pub(super) current_scene: SceneSignature,
    /// 上一次发布时的画面特征。
    pub(super) published_scene: Option<SceneSignature>,
}

impl Publication {
    pub(super) fn new() -> Self {
        Self {
            last_publish_at: None,
            smoothed_fps: 0.0,
            buffers: None,
            published_frame: None,
            guide_frames: GuideFrames::default(),
            current_scene: SceneSignature {
                view_projection: Mat4::IDENTITY.to_cols_array_2d(),
                width: 0,
                height: 0,
            },
            published_scene: None,
        }
    }

    /// 记录本帧的画面特征，发布时用来判断两次发布之间画面有没有变。
    pub(super) fn observe_scene(&mut self, view_projection: Mat4, width: u32, height: u32) {
        self.current_scene = SceneSignature {
            view_projection: view_projection.to_cols_array_2d(),
            width,
            height,
        };
    }
}
