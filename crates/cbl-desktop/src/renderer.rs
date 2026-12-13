//! 呈现层的 wgpu 资源：把世界任务产出的最新帧绘制到窗口表面。
//!
//! 世界画面由三层叠加而成：底层是路径追踪结果，中间是空间引导线覆盖层，最上层是与路径追踪
//! 完全独立的光栅层（编辑把手与世界三向轴）。三层都取自同一个已发布世界帧的相机快照，
//! 相机移动时不会相对画面滑动。引导线与光栅层共用多重采样离屏缓冲，解析后按预乘 alpha 叠到
//! 一张线性 HDR 场景缓冲，再由输出管线编码成表面色彩空间要求的信号：HDR10（PQ）、scRGB 或
//! SDR，按硬件能力选择。
//!
//! GPU 预热与设备枚举在 [`gpu`]，表面与 HDR 目标的选择在 [`scene`]，逐层合成在 [`presenter`]。

mod gpu;
mod layers;
mod overlay;
mod presenter;
pub(crate) mod raster;
mod scene;

#[cfg(test)]
mod tests;

pub(crate) use gpu::{ComputeGpu, GpuPrewarm, PresentedGpu};
pub use presenter::Presenter;

use wgpu::{BlendState, CurrentSurfaceTexture};

/// 后台阻塞任务发回事件循环的用户事件。
pub(crate) enum UserEvent {
    /// 表面纹理的获取结果；取图可能阻塞到垂直同步，因此在阻塞任务里完成。
    SurfaceFrame(CurrentSurfaceTexture),
    /// 后台构建好的画笔；主线程用它建立 GUI 控件树。
    GuiReady(Box<cbl_uifw::Painter>),
}

/// 呈现阶段的 GPU 测量区间，名称即 Tracy 中的 GPU zone 名。
const GPU_REGIONS: &[&str] = &[
    "gpu.present",
    "gpu.overlay",
    "gpu.raster",
    "gpu.composite",
    "gpu.gui",
    "gpu.output",
];

/// 窗口中的一块物理像素矩形。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Viewport {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl Viewport {
    fn from_size(width: u32, height: u32) -> Self {
        Self {
            x: 0,
            y: 0,
            width: width.max(1),
            height: height.max(1),
        }
    }

    /// 收进 `width`×`height` 的窗口内，宽高至少为 1。
    fn clamp(self, width: u32, height: u32) -> Self {
        let x = self.x.min(width.saturating_sub(1));
        let y = self.y.min(height.saturating_sub(1));
        Self {
            x,
            y,
            width: self.width.clamp(1, width.saturating_sub(x).max(1)),
            height: self.height.clamp(1, height.saturating_sub(y).max(1)),
        }
    }

    fn from_array(rect: [u32; 4]) -> Self {
        Self {
            x: rect[0],
            y: rect[1],
            width: rect[2],
            height: rect[3],
        }
    }
}

/// 预乘 alpha 混合：源颜色已乘过覆盖率，目标颜色按剩余透明度衰减。
fn premultiplied_alpha_blend() -> BlendState {
    let component = wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::One,
        dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
        operation: wgpu::BlendOperation::Add,
    };
    BlendState {
        color: component,
        alpha: component,
    }
}

/// 解析并校验 WGSL，供各渲染模块的着色器测试复用。
#[cfg(test)]
pub(crate) fn validate_wgsl(source: &str) {
    let module = naga::front::wgsl::parse_str(source).expect("WGSL source should parse");
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .expect("WGSL module should validate");
}
