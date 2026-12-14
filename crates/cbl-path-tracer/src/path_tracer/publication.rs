//! 已发布帧：呈现缓冲、帧率平滑与引导线快照。

use std::{sync::Arc, time::Instant};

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

/// 发布状态：整帧吞吐与呈现缓冲。
pub(super) struct Publication {
    /// 上一次整帧发布完成的时刻，用于计算整帧吞吐。
    pub(super) last_publish_at: Option<Instant>,
    pub(super) smoothed_fps: f32,
    pub(super) buffers: Option<PublishBuffers>,
    /// 最近一次发布出去的帧序号，避免同一帧重复发布。
    pub(super) published_frame: Option<u32>,
    /// 已提交帧的引导线快照，按帧序号奇偶保存。
    pub(super) guide_frames: GuideFrames,
}

impl Publication {
    pub(super) fn new() -> Self {
        Self {
            last_publish_at: None,
            smoothed_fps: 0.0,
            buffers: None,
            published_frame: None,
            guide_frames: GuideFrames::default(),
        }
    }
}
