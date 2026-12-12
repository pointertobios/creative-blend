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
//! 长任务可通过 [`register_task_row`] 注册为独立一行：注册后，该任务内进入的
//! [`profile_scope!`] 作用域都记录在任务行上，未注册的短任务仍留在当前线程行。
//!
//! 任务行借 Tracy fiber 实现，fiber 的进入与退出必须在同一线程成对出现，因此作用域内不要
//! 跨越 `await`；`tracing::span::Entered` 本身不是 `Send`，放进需要 `Send` 的任务里会直接
//! 编译失败。
//!
//! GPU 阶段耗时通过 GPU 时间戳查询采集，以 Tracy GPU zone 展示；每块适配器各有一个 GPU
//! 上下文，其中的 zone 覆盖路径追踪的 `gpu.trace.geometry`、`gpu.trace.paths`，以及呈现
//! 设备的 `gpu.present`、`gpu.overlay`、`gpu.gui`。

#[cfg(feature = "profile")]
use std::{
    cell::Cell,
    collections::HashMap,
    ffi::{CStr, CString},
    sync::{Mutex, OnceLock},
};
#[cfg(feature = "profile")]
use tracing_tracy::client::sys;

#[cfg(feature = "profile")]
macro_rules! profile_scope {
    ($name:literal) => {
        let _profile_task_row = $crate::profile::TaskRowScope::enter();
        let _profile_span = ::tracing::info_span!($name).entered();
    };
    ($name:literal, $body:block) => {{
        let _profile_task_row = $crate::profile::TaskRowScope::enter();
        let _profile_span = ::tracing::info_span!($name).entered();
        $body
    }};
    ($name:literal, $($field:tt)+) => {
        let _profile_task_row = $crate::profile::TaskRowScope::enter();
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

/// 长任务在 Tracy 中的独立行注册句柄；存活期间该任务的作用域都记录在任务行上。
///
/// 句柄随任务结束而释放。名称只在注册时读取一次，之后字符串会一直保留，Tracy 可能稍后
/// 按指针查询它。
#[must_use]
pub(crate) struct TaskRowRegistration {
    #[cfg(feature = "profile")]
    id: tokio::task::Id,
}

/// 把当前 tokio 任务注册为 Tracy 中的独立一行，返回在任务结束时注销的句柄。
///
/// 未启用 `profile` feature 时返回空句柄。
///
/// # Panics
///
/// 启用 `profile` feature 时必须在 tokio 任务内调用，且 `name` 不能包含 NUL 字节。
pub(crate) fn register_task_row(name: &str) -> TaskRowRegistration {
    #[cfg(feature = "profile")]
    {
        let id = tokio::task::try_id().expect("长任务必须在 tokio 任务内注册 Tracy 行");
        let name: &'static CStr = Box::leak(
            CString::new(name)
                .expect("任务名不能包含 NUL 字节")
                .into_boxed_c_str(),
        );
        task_rows().lock().unwrap().insert(id, name);
        TaskRowRegistration { id }
    }
    #[cfg(not(feature = "profile"))]
    {
        let _ = name;
        TaskRowRegistration {}
    }
}

#[cfg(feature = "profile")]
impl Drop for TaskRowRegistration {
    fn drop(&mut self) {
        task_rows().lock().unwrap().remove(&self.id);
    }
}

#[cfg(feature = "profile")]
fn task_rows() -> &'static Mutex<HashMap<tokio::task::Id, &'static CStr>> {
    static TASKS: OnceLock<Mutex<HashMap<tokio::task::Id, &'static CStr>>> = OnceLock::new();
    TASKS.get_or_init(Mutex::default)
}

#[cfg(feature = "profile")]
thread_local! {
    /// 当前线程上任务行作用的嵌套层数；为 0 时下一层作用域才进入 Tracy fiber。
    static TASK_ROW_DEPTH: Cell<u32> = const { Cell::new(0) };
}

/// 把当前作用域挂到已注册的任务行上；未注册时保持在线程行。
///
/// 同一线程上的嵌套作用域只在最外层进入 Tracy fiber，避免内层先退出而提前结束任务行。
#[cfg(feature = "profile")]
pub(crate) struct TaskRowScope {
    entered: bool,
}

#[cfg(feature = "profile")]
impl TaskRowScope {
    pub(crate) fn enter() -> Self {
        let Some(name) = current_task_row() else {
            return Self { entered: false };
        };
        let depth = TASK_ROW_DEPTH.with(Cell::get);
        if depth == 0 {
            // SAFETY: 名称在注册时泄漏为 'static，且 enter/leave 在同一线程成对调用。
            unsafe { sys::___tracy_fiber_enter(name.as_ptr()) };
        }
        TASK_ROW_DEPTH.with(|depth| depth.set(depth.get() + 1));
        Self { entered: true }
    }
}

#[cfg(feature = "profile")]
impl Drop for TaskRowScope {
    fn drop(&mut self) {
        if !self.entered {
            return;
        }
        let depth = TASK_ROW_DEPTH.with(Cell::get);
        let depth = depth
            .checked_sub(1)
            .expect("任务行作用域必须与进入调用成对退出");
        TASK_ROW_DEPTH.with(|cell| cell.set(depth));
        if depth == 0 {
            // SAFETY: 与上述 enter 在同一线程配对。
            unsafe { sys::___tracy_fiber_leave() };
        }
    }
}

#[cfg(feature = "profile")]
fn current_task_row() -> Option<&'static CStr> {
    let id = tokio::task::try_id()?;
    task_rows().lock().unwrap().get(&id).copied()
}

/// 创建并进入一个具名 Tracy 作用域，用于在匹配分支里给不同事件起不同名字。
///
/// 未启用 `profile` feature 时展开为 `()`，所以各分支可以统一写在 `let _ = match ...` 里。
/// 该宏不切换任务行；要记录到长任务行上，需要嵌在 [`profile_scope!`] 内。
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

#[cfg(all(test, feature = "profile"))]
mod tests {
    use super::*;

    fn depth() -> u32 {
        TASK_ROW_DEPTH.with(Cell::get)
    }

    #[tokio::test]
    async fn task_registration_is_visible_only_while_the_handle_lives() {
        tokio::spawn(async {
            assert!(current_task_row().is_none());
            let registration = register_task_row("test task");
            assert_eq!(current_task_row().unwrap().to_str().unwrap(), "test task");
            drop(registration);
            assert!(current_task_row().is_none());
        })
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn nested_scopes_leave_the_task_row_at_the_outermost_exit() {
        tokio::spawn(async {
            let _registration = register_task_row("nested");
            let outer = TaskRowScope::enter();
            assert_eq!(depth(), 1);
            let inner = TaskRowScope::enter();
            assert_eq!(depth(), 2);
            drop(inner);
            assert_eq!(depth(), 1);
            drop(outer);
            assert_eq!(depth(), 0);
        })
        .await
        .unwrap();
    }
}
