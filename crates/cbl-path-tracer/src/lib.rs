//! 多 GPU 路径追踪器。
//!
//! [`PathTracer`] 把视口像素行分给各块计算设备，每块设备独立维护历史缓冲与在飞提交。分工
//! 按各设备每帧实测的 GPU 耗时在运行中持续平滑调整：不同画面下耗时比例变了，份额会逐渐
//! 移向吞吐更高的设备；上次运行的份额作为起点。
//! 负责呈现的设备把整帧结果发布到 [`LatestFrame`]，其余设备回读自己负责的行后上传到它的
//! 呈现缓冲。
//!
//! 呈现设备负责的行按块提交：桌面端每呈现一帧都通过 [`PresentPacing`] 更新 EMA 帧间隔并
//! 释放一个许可，路径追踪器每取得一个许可就提交一个按实测 GPU 耗时预测出来的分块，使分块
//! 刚好填满预期帧间隔，界面自己的渲染 pass 因而总有时间执行，GPU 也不会长时间空转。每块
//! 活跃设备的量化分块行数由 CPU 小神经网络在线预测：网络根据全局场景特征、设备剩余行
//! 成本统计与同帧实测误差持续训练，参数可通过 [`ChunkModelState`] 保存到用户缓存并在
//! 下次运行继续学习。非呈现 GPU 使用明显短于帧间隔的分块，让可能与它共享的桌面合成器在
//! dispatch 之间取得 GPU 时间。传入 `None` 作为呈现节奏时不进行任何分块，整帧一次提交，
//! 也不调用模型。提交完成由 `Queue::on_submitted_work_done` 的回调标记，
//! [`PathTracer::render_frame`] 不阻塞等待 GPU。
//!
//! 场景通过 [`TraceFrame`] 一次性交给 [`PathTracer::render_frame`]：几何、材质与贴图分别由
//! [`TraceTriangle`]、[`TraceMaterial`] 与 [`SceneTextures`] 描述，空间索引是 [`Sbvh`]。
//! 叠加在画面上的空间线段通过 [`GuideSegment`] 随帧传入，并与该帧的 [`GuideFrame`] 快照
//! 一起发布；同一快照里的 [`FrameCamera`] 供覆盖层与光栅层使用，保证它们与该帧画面使用
//! 完全一致的相机。路径追踪参数由 [`PathTracingSettings`] 给出。
//!
//! 启用 `profile` feature 时，CPU 作用域与 GPU 阶段耗时通过 Tracy 呈现。

mod balance;
mod bvh;
mod gpu_timer;
mod guides;
mod path_tracer;
mod present_pacing;
mod profile;
mod scene;

pub use bvh::{Aabb, Sbvh};
pub use gpu_timer::{GpuFrameTiming, GpuProfiler, GpuRegion};
pub use guides::{FrameCamera, GuideFrame, GuideSegment};
pub use path_tracer::{
    ChunkModelState, DEFAULT_CONVERGE_BLEND_SPAN, DEFAULT_CONVERGE_BLEND_START,
    DEFAULT_HISTORY_CAP, DEFAULT_SAMPLES, LatestFrame, MAX_CONVERGE_BLEND, MAX_HISTORY_CAP,
    MAX_REFLECTIONS, MAX_SAMPLES, MIN_CONVERGE_BLEND, MIN_CONVERGE_BLEND_SPAN, MIN_HISTORY_CAP,
    MIN_REFLECTIONS, MIN_SAMPLES, PathTracer, PathTracingSettings, TraceFrame, TraceScene,
    TraceStep, TraceView,
};
pub use present_pacing::PresentPacing;
pub use scene::{
    NO_TEXTURE, NORMAL_MODE_FLAT, NORMAL_MODE_MAP, NORMAL_MODE_VERTEX_FLAT,
    NORMAL_MODE_VERTEX_SMOOTH, REFLECTION_MODE_DIFFUSE, REFLECTION_MODE_GAUSSIAN,
    REFLECTION_MODE_MAP, REFLECTION_MODE_SPECULAR, SceneTextures, SunLight, TraceMaterial,
    TraceTextureInfo, TraceTriangle, gaussian_normalization,
};
