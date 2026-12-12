//! CPU 性能分析作用域，由 Tracy 可视化。
//!
//! 启用 `profile` feature 时，[`profile_scope!`] 创建 tracing 作用域并由 [`init`] 安装的
//! Tracy 订阅者记录；未启用时 [`profile_scope!`]、[`init`] 与 [`frame_mark`] 都不产生运行时代价。
//!
//! ```sh
//! cargo run --features profile
//! ```
//!
//! 启动后让 Tracy Profiler 连接到该进程即可查看分层的 CPU 作用域、帧时间与 GPU 阶段耗时；
//! 不连接时客户端仍会运行，但不会记录任何数据。
//!
//! GPU 阶段耗时通过 GPU 时间戳查询采集，以 Tracy GPU zone 展示：`wgpu trace` 上下文中的
//! `gpu.trace`，以及 `wgpu present` 上下文中的 `gpu.present`、`gpu.gui`。

#[cfg(feature = "profile")]
macro_rules! profile_scope {
    ($name:literal) => {
        let _profile_span = ::tracing::info_span!($name).entered();
    };
    ($name:literal, $body:block) => {{
        let _profile_span = ::tracing::info_span!($name).entered();
        $body
    }};
    ($name:literal, $($field:tt)+) => {
        let _profile_span = ::tracing::info_span!($name, $($field)+).entered();
    };
}

#[cfg(not(feature = "profile"))]
macro_rules! profile_scope {
    ($name:literal) => {};
    ($name:literal, $body:block) => {
        $body
    };
    ($name:literal, $($field:tt)+) => {};
}

pub(crate) use profile_scope;

/// 创建并进入一个具名 Tracy 作用域，用于在匹配分支里给不同事件起不同名字。
///
/// 未启用 `profile` feature 时展开为 `()`，所以各分支可以统一写在 `let _ = match ...` 里。
#[cfg(feature = "profile")]
macro_rules! profile_span {
    ($name:literal) => {
        ::tracing::info_span!($name).entered()
    };
}

/// 创建并进入一个具名 Tracy 作用域，用于在匹配分支里给不同事件起不同名字。
#[cfg(not(feature = "profile"))]
macro_rules! profile_span {
    ($name:literal) => {
        ()
    };
}

pub(crate) use profile_span;

/// 向 Tracy 的时间线写入一条消息；未启用 `profile` feature 时为空操作。
#[cfg(feature = "profile")]
pub fn message(text: impl std::fmt::Display) {
    ::tracing::info!("{text}");
}

/// 向 Tracy 的时间线写入一条消息；未启用 `profile` feature 时为空操作。
#[cfg(not(feature = "profile"))]
pub fn message(_text: impl std::fmt::Display) {}

/// 安装全局 Tracy 订阅者。未启用 `profile` feature 时为空操作。
///
/// 若进程已存在其他全局 tracing 订阅者，Tracy 接收不到数据，此时仅记录警告。
#[cfg(feature = "profile")]
pub fn init() {
    use tracing_subscriber::layer::SubscriberExt;

    let subscriber = tracing_subscriber::registry().with(tracing_tracy::TracyLayer::default());
    if tracing::subscriber::set_global_default(subscriber).is_err() {
        log::warn!("全局 tracing 订阅者已存在，Tracy 无法收集 profile");
    }
}

#[cfg(not(feature = "profile"))]
pub fn init() {}

/// 标记一次呈现帧的结束，供 Tracy 统计帧时间。未启用 `profile` feature 时为空操作。
#[cfg(feature = "profile")]
pub fn frame_mark() {
    tracing::event!(tracing::Level::INFO, tracy.frame_mark = true);
}

#[cfg(not(feature = "profile"))]
pub fn frame_mark() {}
