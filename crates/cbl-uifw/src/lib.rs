//! 通用屏幕空间 UI 框架。
//!
//! 框架不包含业务语义，提供：
//!
//! - [`tree`]：保留式控件树。控件类型分为普通控件与 Render 控件；Render 控件的内容由宿主
//!   实现的 [`RenderPipeline`] 直接绘制到目标。指针事件按命中结果在根与目标之间捕获、冒泡，
//!   键盘事件沿焦点路径传播；焦点、悬停与指针捕获都由控件树维护。
//! - [`paint`]：以控件左上角为原点的矩形、线段、三角形、圆盘与文字绘制，累积为 [`paint::Vertex`]。
//! - [`render`]：把顶点绘制并合成到窗口表面的 wgpu 渲染器，以及 Render 控件的渲染管线接口。
//! - [`shell`]：菜单栏、工具栏、状态栏、左右侧栏与视口的窗口外壳布局和绘制。
//! - [`menu`]：菜单栏与弹出参数面板。
//! - [`tree_view`]：带缩进、折叠箭头与选中高亮的树形列表。
//! - [`check`]：可切换的复选按钮与复选组，按钮内容可以是 SVG 图标、文字或两者。
//!
//! 典型流程：用 [`Ui`] 建立控件树与画笔，声明界面控件；把窗口指针/键盘输入交给
//! [`Ui::pointer_event`]、[`Ui::key_event`]；每帧调用 [`Ui::begin_frame`]，
//! 用 [`Ui::paint`] 为控件提交图元，最后把 [`Ui`] 交给 [`render::GuiRenderer::render`]
//! 按控件树先序绘制。
//!
//! ```
//! use cbl_uifw::{Event, Rect, Ui};
//! use winit::event::{ElementState, MouseButton};
//!
//! let mut ui = Ui::new(400, 300);
//! let button = ui.declare_region(Rect::new(10.0, 10.0, 80.0, 24.0), true);
//!
//! ui.begin_frame();
//! ui.paint(button, |painter| {
//!     painter.rect(Rect::from_size(80.0, 24.0), [0.2, 0.4, 0.6, 1.0]);
//! });
//! assert!(!ui.vertices().is_empty());
//!
//! let click = Event::PointerButton {
//!     button: MouseButton::Left,
//!     state: ElementState::Pressed,
//! };
//! assert!(ui.pointer_event([20.0, 20.0], click));
//! assert_eq!(ui.focused_path().last(), Some(&button));
//! assert_eq!(ui.take_events(button), [click]);
//! ```

pub mod check;
pub mod event;
pub mod geometry;
pub mod menu;
pub mod paint;
pub mod render;
pub mod shell;
pub mod tree;
pub mod tree_view;
pub mod ui;

mod font;
mod profile;

pub use check::{CheckButton, CheckButtonSpec, CheckEvent, CheckGroup};
pub use event::Event;
pub use geometry::Rect;
pub use menu::{MenuBar, MenuEvent, MenuSpec};
pub use paint::{Icon, Painter, Vertex};
pub use render::{RenderFrame, RenderPipeline};
pub use shell::{
    Shell, ShellLayout, SidebarSide, WINDOW_RESIZE_BORDER, WindowControl, WindowControlState,
};
pub use tree::{Action, ControlId, ControlType, Response, Tree};
pub use tree_view::{TreeRow, TreeView};
pub use ui::{DISABLED_OPACITY, Ui};

/// 界面文字的统一字号（逻辑像素）。
pub const TEXT_FONT_SIZE: f32 = 11.0;
