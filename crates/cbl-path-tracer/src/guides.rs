//! 叠加在已发布画面上的空间引导线快照。

use std::sync::Arc;

use glam::{Mat4, Vec3};

/// 一段空间线段：世界空间端点、线性空间颜色与物理像素线宽。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GuideSegment {
    pub start: Vec3,
    pub end: Vec3,
    pub color: [f32; 3],
    pub width: f32,
    /// 为 `true` 时不做隐藏线消除，始终叠加在画面最上层。
    pub always_on_top: bool,
}

/// 一帧对应的相机快照：路径追踪画面、引导线与光栅层都必须使用同一份。
///
/// 光栅层用它放置编辑把手与世界三向轴，因此实体与路径追踪画面不会因相机更新节奏不同而错位。
#[derive(Clone, Copy, Debug)]
pub struct FrameCamera {
    pub view_projection: Mat4,
    /// 摄像机旋转（世界法线到视空间法线）；平移部分不起作用。
    pub view: Mat4,
    pub position: Vec3,
    pub direction: Vec3,
    /// 摄像机前方单位深度处每世界单位的物理像素数。
    pub pixels_per_world: f32,
}

/// 已发布帧的引导线快照：线段属于世界空间，相机相关数据属于该帧。
///
/// 覆盖层与光栅层必须与已发布的画面对应，不能用当前相机重新投影，否则相机移动时线会相对画面滑动。
pub struct GuideFrame {
    pub segments: Arc<[GuideSegment]>,
    pub camera: FrameCamera,
}
