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
