//! 路径追踪内部的 CPU 性能分析作用域，由 Tracy 可视化。
//!
//! 启用 `profile` feature 时 [`profile_scope!`] 直接通过 tracy-client 创建作用域，每个调用点
//! 使用静态源位置；未启用时不产生运行时代价。

#[cfg(feature = "profile")]
use tracy_client::{Client, Span, SpanLocation};

#[cfg(feature = "profile")]
macro_rules! profile_scope {
    ($name:literal) => {
        let _profile_span = $crate::profile::span(::tracy_client::span_location!($name));
    };
    ($name:literal, $body:block) => {{
        let _profile_span = $crate::profile::span(::tracy_client::span_location!($name));
        $body
    }};
}

#[cfg(not(feature = "profile"))]
macro_rules! profile_scope {
    ($name:literal) => {};
    ($name:literal, $body:block) => {
        $body
    };
}

pub(crate) use profile_scope;

/// 在给定的静态源位置开始一个 Tracy 作用域。
#[cfg(feature = "profile")]
pub(crate) fn span(location: &'static SpanLocation) -> Span {
    Client::running()
        .expect("Tracy 客户端必须处于运行状态")
        .span(location, 0)
}

/// 创建并进入一个具名 Tracy 作用域，用于在匹配分支里给不同分支起不同名字。
///
/// 未启用 `profile` feature 时展开为 `()`，所以各分支可以统一写在 `let _ = match ...` 里。
#[cfg(feature = "profile")]
macro_rules! profile_span {
    ($name:literal) => {
        $crate::profile::span(::tracy_client::span_location!($name))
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
    if let Some(client) = Client::running() {
        client.message(&text.to_string(), 0);
    }
}

/// 向 Tracy 的时间线写入一条消息；未启用 `profile` feature 时为空操作。
#[cfg(not(feature = "profile"))]
pub(crate) fn message(_text: impl std::fmt::Display) {}
