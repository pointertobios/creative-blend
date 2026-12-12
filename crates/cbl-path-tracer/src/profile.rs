//! 路径追踪内部的 CPU 性能分析作用域，由 Tracy 可视化。
//!
//! 启用 `profile` feature 时 [`profile_scope!`] 创建 tracing 作用域，由调用方安装的 Tracy
//! 订阅者记录；未启用时不产生运行时代价。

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

/// 创建并进入一个具名 Tracy 作用域，用于在匹配分支里给不同分支起不同名字。
///
/// 未启用 `profile` feature 时展开为 `()`，所以各分支可以统一写在 `let _ = match ...` 里。
#[cfg(feature = "profile")]
macro_rules! profile_span {
    ($name:literal) => {
        ::tracing::info_span!($name).entered()
    };
}

/// 创建并进入一个具名 Tracy 作用域，用于在匹配分支里给不同分支起不同名字。
#[cfg(not(feature = "profile"))]
macro_rules! profile_span {
    ($name:literal) => {
        ()
    };
}

pub(crate) use profile_span;

/// 向 Tracy 的时间线写入一条消息；未启用 `profile` feature 时为空操作。
#[cfg(feature = "profile")]
pub(crate) fn message(text: impl std::fmt::Display) {
    ::tracing::info!("{text}");
}

/// 向 Tracy 的时间线写入一条消息；未启用 `profile` feature 时为空操作。
#[cfg(not(feature = "profile"))]
pub(crate) fn message(_text: impl std::fmt::Display) {}
