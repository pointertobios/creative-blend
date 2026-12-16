//! Render 控件的渲染管线接口：宿主任意实现 [`RenderPipeline`]，由控件树按位置与可见性调用。

use wgpu::{CommandEncoder, Device, Queue, TextureFormat, TextureView};

/// Render 控件的目标帧资源。
pub struct RenderFrame<'a> {
    pub device: &'a Device,
    pub queue: &'a Queue,
    pub encoder: &'a mut CommandEncoder,
    pub target: &'a TextureView,
    pub format: TextureFormat,
    /// 目标纹理的物理像素尺寸。
    pub size: [u32; 2],
}

/// Render 控件的自定义渲染管线。
///
/// Render 控件与普通控件在控件树中地位相同：[`Self::render`] 在控件树先序中该控件的位置
/// 每帧调用，之前的控件已经绘制，之后的控件尚未绘制。`region` 是控件在目标中的物理像素矩形
/// `[x, y, width, height]`，宽高至少为 1 且已收进目标范围。管线必须把绘制限制在 `region`
/// 内，例如用 `set_viewport` 与 `set_scissor_rect`；它不受 GUI 图元裁剪，也不会被框架二次裁剪。
pub trait RenderPipeline {
    /// 在 `region` 内绘制 Render 控件的内容。
    fn render(&mut self, frame: &mut RenderFrame<'_>, region: [u32; 4]);
}
