//! CPU 性能分析作用域。
//!
//! 启用 `profile` feature 时，[`profile_scope!`] 直接通过 tracy-client 创建作用域，每个调用点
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
