//! 多 GPU 路径追踪器。
//!
//! [`PathTracer`] 按 [`DeviceAllocation`] 把视口像素行分给各块计算设备，每块设备独立维护
//! 历史缓冲与「两帧在飞」的提交。负责呈现的设备把整帧结果发布到 [`LatestFrame`]，其余设备
//! 回读自己负责的行后上传到它的呈现缓冲。
//!
//! 场景通过 [`TraceFrame`] 一次性交给 [`PathTracer::render_frame`]：几何、材质与贴图分别由
//! [`TraceTriangle`]、[`TraceMaterial`] 与 [`SceneTextures`] 描述，空间索引是 [`Sbvh`]。
//! 叠加在画面上的空间线段通过 [`GuideSegment`] 随帧传入，并与该帧的 [`GuideFrame`] 快照
//! 一起发布。路径追踪参数由 [`PathTracingSettings`] 给出。
//!
//! 启用 `profile` feature 时，CPU 作用域与 GPU 阶段耗时通过 Tracy 呈现。

mod allocation;
mod bvh;
mod gpu_timer;
mod guides;
mod path_tracer;
mod profile;
mod scene;

pub use allocation::{DeviceAllocation, SamplingDevice, SamplingDeviceKind};
pub use bvh::{Aabb, Sbvh};
pub use gpu_timer::GpuProfiler;
pub use guides::{GuideFrame, GuideSegment};
pub use path_tracer::{
    DEFAULT_CONVERGE_BLEND_SPAN, DEFAULT_CONVERGE_BLEND_START, DEFAULT_HISTORY_CAP,
    DEFAULT_SAMPLES, LatestFrame, MAX_CONVERGE_BLEND, MAX_HISTORY_CAP, MAX_REFLECTIONS,
    MAX_SAMPLES, MIN_CONVERGE_BLEND, MIN_CONVERGE_BLEND_SPAN, MIN_HISTORY_CAP, MIN_REFLECTIONS,
    MIN_SAMPLES, PathTracer, PathTracingSettings, TraceFrame,
};
pub use scene::{
    DirectionalLight, NO_TEXTURE, NORMAL_MODE_FLAT, NORMAL_MODE_MAP, NORMAL_MODE_VERTEX_FLAT,
    NORMAL_MODE_VERTEX_SMOOTH, REFLECTION_MODE_DIFFUSE, REFLECTION_MODE_GAUSSIAN,
    REFLECTION_MODE_MAP, REFLECTION_MODE_SPECULAR, SceneTextures, TraceMaterial, TraceTextureInfo,
    TraceTriangle, gaussian_normalization,
};
