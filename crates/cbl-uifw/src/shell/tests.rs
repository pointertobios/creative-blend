use winit::event::{ElementState, MouseButton};

use super::*;
use crate::event::Event;
use crate::render::{RenderFrame, RenderPipeline};
use crate::tree::ControlType;
use crate::ui::Ui;

struct NoopPipeline;

impl RenderPipeline for NoopPipeline {
    fn render(&mut self, _frame: &mut RenderFrame<'_>, _region: [u32; 4]) {}
}

fn ui_with_shell(width: u32, height: u32) -> (Ui, Shell) {
    let mut ui = Ui::new(width, height);
    let shell = Shell::new(&mut ui, NoopPipeline);
    (ui, shell)
}

#[test]
fn viewport_is_a_render_control() {
    let (ui, shell) = ui_with_shell(800, 600);
    assert_eq!(
        ui.control_type(shell.viewport_control()),
        Some(ControlType::Render)
    );
    assert_eq!(
        ui.bounds(shell.viewport_control()),
        Some(shell.layout().viewport)
    );
}

fn click() -> Event {
    Event::PointerButton {
        button: MouseButton::Left,
        state: ElementState::Pressed,
    }
}

fn has_color(ui: &Ui, color: [f32; 4]) -> bool {
    ui.vertices().iter().any(|vertex| vertex.color == color)
}

#[test]
fn shell_stacks_bars_and_keeps_the_viewport_between_the_sidebars() {
    let shell = shell_layout(1280.0, 800.0, 240.0, 240.0, WINDOW_RESIZE_BORDER);

    assert_eq!(
        shell.content,
        Rect::new(
            WINDOW_RESIZE_BORDER,
            WINDOW_RESIZE_BORDER,
            1280.0 - 2.0 * WINDOW_RESIZE_BORDER,
            800.0 - 2.0 * WINDOW_RESIZE_BORDER
        )
    );
    assert_eq!(
        shell.menu_bar,
        Rect::new(
            WINDOW_RESIZE_BORDER,
            WINDOW_RESIZE_BORDER,
            1280.0 - 2.0 * WINDOW_RESIZE_BORDER,
            30.0
        )
    );
    assert_eq!(shell.toolbar.y, shell.menu_bar.y + shell.menu_bar.height);
    assert_eq!(shell.toolbar.height, 40.0);
    assert_eq!(
        shell.viewport.x,
        WINDOW_RESIZE_BORDER + 240.0 + SIDEBAR_HANDLE_WIDTH
    );
    assert_eq!(
        shell.viewport.width,
        1280.0 - 2.0 * WINDOW_RESIZE_BORDER - 2.0 * (240.0 + SIDEBAR_HANDLE_WIDTH)
    );
    assert_eq!(shell.viewport.y, shell.toolbar.y + shell.toolbar.height);
    assert_eq!(shell.viewport.y + shell.viewport.height, shell.status_bar.y);
    assert_eq!(
        shell.status_bar.y + shell.status_bar.height,
        800.0 - WINDOW_RESIZE_BORDER
    );
    assert_eq!(
        shell.left_handle.x,
        shell.left_sidebar.x + shell.left_sidebar.width
    );
    assert_eq!(
        shell.right_handle.x,
        shell.left_handle.x + shell.left_handle.width + shell.viewport.width
    );
    assert_eq!(
        shell.right_handle.x + shell.right_handle.width,
        shell.right_sidebar.x
    );
}

#[test]
fn narrow_windows_shrink_the_sidebars_to_keep_a_viewport() {
    let shell = shell_layout(400.0, 300.0, 240.0, 240.0, WINDOW_RESIZE_BORDER);

    assert!(shell.viewport.width >= MIN_VIEWPORT_WIDTH);
    assert!(shell.left_sidebar.width < 240.0);
    assert!((shell.left_sidebar.width - shell.right_sidebar.width).abs() < 1e-4);
    assert_eq!(
        shell.viewport.x,
        WINDOW_RESIZE_BORDER + shell.left_sidebar.width + SIDEBAR_HANDLE_WIDTH
    );
}

#[test]
fn tiny_windows_keep_every_region_inside_the_content() {
    for (width, height) in [(0.0, 0.0), (10.0, 300.0), (300.0, 10.0), (200.0, 60.0)] {
        let shell = shell_layout(width, height, 240.0, 240.0, WINDOW_RESIZE_BORDER);
        let content = shell.content;
        for rect in [
            shell.menu_bar,
            shell.toolbar,
            shell.status_bar,
            shell.left_sidebar,
            shell.right_sidebar,
            shell.left_handle,
            shell.right_handle,
            shell.viewport,
        ] {
            assert!(rect.x >= content.x - 1e-4, "{rect:?}");
            assert!(rect.y >= content.y - 1e-4, "{rect:?}");
            assert!(
                rect.x + rect.width <= content.x + content.width + 1e-4,
                "{rect:?}"
            );
            assert!(
                rect.y + rect.height <= content.y + content.height + 1e-4,
                "{rect:?}"
            );
        }
        assert!(shell.viewport.x >= content.x + shell.left_sidebar.width);
        assert!(
            shell.viewport.x + shell.viewport.width <= shell.right_sidebar.x + 1e-4,
            "{shell:?}"
        );
    }
}

#[test]
fn maximizing_removes_the_resize_border() {
    let shell = shell_layout(1280.0, 800.0, 240.0, 240.0, 0.0);

    assert_eq!(shell.content, Rect::new(0.0, 0.0, 1280.0, 800.0));
    assert_eq!(shell.menu_bar, Rect::new(0.0, 0.0, 1280.0, 30.0));
    assert_eq!(shell.status_bar.y + shell.status_bar.height, 800.0);
}

#[test]
fn sidebars_accept_different_widths_on_each_side() {
    let shell = shell_layout(1280.0, 800.0, 180.0, 320.0, WINDOW_RESIZE_BORDER);

    assert_eq!(shell.left_sidebar.width, 180.0);
    assert_eq!(shell.right_sidebar.width, 320.0);
    assert_eq!(shell.sidebar(SidebarSide::Left), shell.left_sidebar);
    assert_eq!(shell.handle(SidebarSide::Right), shell.right_handle);
}

#[test]
fn window_buttons_fill_the_right_end_of_the_menu_bar() {
    let shell = shell_layout(1280.0, 800.0, 240.0, 240.0, WINDOW_RESIZE_BORDER);
    let minimize = shell.window_button(WindowControl::Minimize);
    let maximize = shell.window_button(WindowControl::Maximize);
    let close = shell.window_button(WindowControl::Close);

    assert_eq!(close.x + close.width, 1280.0 - WINDOW_RESIZE_BORDER);
    assert_eq!(close.width, 46.0);
    assert_eq!(maximize.x + maximize.width, close.x);
    assert_eq!(minimize.x + minimize.width, maximize.x);
    for rect in [minimize, maximize, close] {
        assert_eq!(rect.y, shell.menu_bar.y);
        assert_eq!(rect.height, shell.menu_bar.height);
    }
}

#[test]
fn window_buttons_stay_inside_a_narrow_menu_bar() {
    let shell = shell_layout(90.0, 300.0, 0.0, 0.0, WINDOW_RESIZE_BORDER);
    let minimize = shell.window_button(WindowControl::Minimize);
    let close = shell.window_button(WindowControl::Close);

    assert!(close.width > 0.0);
    assert!(minimize.x >= WINDOW_RESIZE_BORDER);
    assert!(close.x + close.width <= 90.0 - WINDOW_RESIZE_BORDER);
}

#[test]
fn shell_regions_block_pointer_events_but_the_viewport_does_not() {
    let (mut ui, shell) = ui_with_shell(1280, 800);
    let layout = shell.layout();
    let handle = layout.handle(SidebarSide::Left);
    let handle_position = [
        (handle.x + handle.width * 0.5) as f64,
        (handle.y + 20.0) as f64,
    ];
    let viewport_position = [
        (layout.viewport.x + layout.viewport.width * 0.5) as f64,
        (layout.viewport.y + layout.viewport.height * 0.5) as f64,
    ];

    assert_eq!(
        shell.sidebar_handle_at(handle_position),
        Some(SidebarSide::Left)
    );
    assert!(ui.pointer_event(handle_position, click()));
    assert!(ui.pointer_event(
        [
            (layout.status_bar.x + 4.0) as f64,
            (layout.status_bar.y + 4.0) as f64
        ],
        click()
    ));
    assert!(!ui.pointer_event(viewport_position, click()));
    assert!(
        ui.pointer_event([3.0, 400.0], click()),
        "窗口调整区属于窗口框，指针事件不交给世界层"
    );
}

#[test]
fn sidebar_widths_move_the_viewport_and_stop_at_the_minimum() {
    let (mut ui, mut shell) = ui_with_shell(1280, 800);
    assert_eq!(
        shell.sidebar_width(SidebarSide::Left),
        SIDEBAR_DEFAULT_WIDTH
    );
    assert_eq!(
        shell.sidebar_width(SidebarSide::Right),
        SIDEBAR_DEFAULT_WIDTH
    );

    shell.set_sidebar_width(&mut ui, SidebarSide::Left, 320.0);
    let layout = shell.layout();
    assert_eq!(layout.left_sidebar.width, 320.0);
    assert_eq!(layout.right_sidebar.width, SIDEBAR_DEFAULT_WIDTH);
    assert_eq!(
        layout.viewport.x,
        WINDOW_RESIZE_BORDER + 320.0 + SIDEBAR_HANDLE_WIDTH
    );
    assert_eq!(ui.bounds(shell.viewport_control()), Some(layout.viewport));

    shell.set_sidebar_width(&mut ui, SidebarSide::Right, 300.0);
    assert_eq!(shell.sidebar_width(SidebarSide::Right), 300.0);
}

#[test]
fn sidebar_width_never_squeezes_the_viewport_below_the_minimum() {
    let (mut ui, mut shell) = ui_with_shell(1000, 600);
    shell.set_sidebar_width(&mut ui, SidebarSide::Right, 300.0);
    shell.set_sidebar_width(&mut ui, SidebarSide::Left, 1000.0);

    let layout = shell.layout();
    assert!(layout.viewport.width >= MIN_VIEWPORT_WIDTH - 1e-4);
    assert_eq!(layout.right_sidebar.width, 300.0);
    assert_eq!(
        layout.left_sidebar.width,
        1000.0
            - 2.0 * WINDOW_RESIZE_BORDER
            - 300.0
            - 2.0 * SIDEBAR_HANDLE_WIDTH
            - MIN_VIEWPORT_WIDTH
    );
}

#[test]
fn window_controls_receive_clicks() {
    let (mut ui, shell) = ui_with_shell(1280, 800);
    let close = shell.layout().window_button(WindowControl::Close);
    let close_position = [(close.x + 2.0) as f64, (close.y + 2.0) as f64];

    assert!(ui.pointer_event(close_position, click()));
    assert_eq!(
        ui.take_events(shell.window_button_control(WindowControl::Close)),
        [click()]
    );
}

#[test]
fn shell_dividers_only_border_the_toolbar_and_status_bar() {
    let (mut ui, shell) = ui_with_shell(1280, 800);
    ui.begin_frame();
    shell.draw_chrome(&mut ui);

    let layout = shell.layout();
    let divider_ys: Vec<f32> = ui
        .vertices()
        .iter()
        .filter(|vertex| vertex.color == COLOR_DIVIDER)
        .map(|vertex| vertex.position[1])
        .collect();
    assert!(!divider_ys.is_empty());
    let physical_y = |y: f32| 1.0 - 2.0 * y / 800.0;
    let menu_edge = physical_y(layout.menu_bar.y + layout.menu_bar.height - 1.0);
    let toolbar_edge = physical_y(layout.toolbar.y + layout.toolbar.height - 1.0);
    let toolbar_band_top = physical_y(layout.toolbar.y + layout.toolbar.height);
    let status_top = physical_y(layout.status_bar.y);
    let status_band_bottom = physical_y(layout.status_bar.y + 1.0);
    for y in divider_ys {
        assert!((y - menu_edge).abs() > 1e-5, "menu bar has a divider");
        assert!(
            (y >= toolbar_band_top - 1e-5 && y <= toolbar_edge + 1e-5)
                || (y >= status_band_bottom - 1e-5 && y <= status_top + 1e-5),
            "unexpected divider at {y}"
        );
    }
}

#[test]
fn window_buttons_highlight_on_hover_and_press() {
    let (mut ui, shell) = ui_with_shell(1280, 800);

    ui.begin_frame();
    shell.draw_window_controls(
        &mut ui,
        WindowControlState {
            maximized: false,
            hovered: None,
            pressed: None,
        },
    );
    assert!(!has_color(&ui, COLOR_CLOSE_HOVER));
    assert!(!has_color(&ui, COLOR_CLOSE_PRESSED));

    ui.begin_frame();
    shell.draw_window_controls(
        &mut ui,
        WindowControlState {
            maximized: false,
            hovered: Some(WindowControl::Close),
            pressed: None,
        },
    );
    assert!(has_color(&ui, COLOR_CLOSE_HOVER));

    ui.begin_frame();
    shell.draw_window_controls(
        &mut ui,
        WindowControlState {
            maximized: false,
            hovered: Some(WindowControl::Close),
            pressed: Some(WindowControl::Close),
        },
    );
    assert!(has_color(&ui, COLOR_CLOSE_PRESSED));
    assert!(!has_color(&ui, COLOR_CLOSE_HOVER));
}

#[test]
fn secondary_window_buttons_use_the_neutral_highlight_colors() {
    let (mut ui, shell) = ui_with_shell(1280, 800);
    let minimize = shell.layout().window_button(WindowControl::Minimize);
    assert_eq!(
        shell.window_control_at([(minimize.x + 2.0) as f64, (minimize.y + 2.0) as f64]),
        Some(WindowControl::Minimize)
    );

    ui.begin_frame();
    shell.draw_window_controls(
        &mut ui,
        WindowControlState {
            maximized: false,
            hovered: Some(WindowControl::Minimize),
            pressed: None,
        },
    );
    assert!(has_color(&ui, COLOR_WINDOW_BUTTON_HOVER));

    ui.begin_frame();
    shell.draw_window_controls(
        &mut ui,
        WindowControlState {
            maximized: false,
            hovered: Some(WindowControl::Minimize),
            pressed: Some(WindowControl::Minimize),
        },
    );
    assert!(has_color(&ui, COLOR_WINDOW_BUTTON_PRESSED));
}

#[test]
fn window_shadow_is_a_hard_plate_offset_down_and_right() {
    let (mut ui, shell) = ui_with_shell(400, 300);
    ui.begin_frame();
    shell.draw_chrome(&mut ui);

    let content = shell.layout().content;
    let shadow: Vec<([f32; 2], f32)> = ui
        .vertices()
        .iter()
        .filter(|vertex| vertex.color[3] < 1.0)
        .map(|vertex| {
            (
                [
                    (vertex.position[0] + 1.0) * 0.5 * 400.0,
                    (1.0 - vertex.position[1]) * 0.5 * 300.0,
                ],
                vertex.color[3],
            )
        })
        .collect();
    assert!(!shadow.is_empty(), "没有绘制窗口阴影");
    let span = |index: usize| {
        shadow
            .iter()
            .map(|(position, _)| position[index])
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(min, max), value| {
                (min.min(value), max.max(value))
            })
    };
    let (min_x, max_x) = span(0);
    let (min_y, max_y) = span(1);
    assert!((min_x - (content.x + SHADOW_OFFSET)).abs() < 1e-3);
    assert!((max_x - (content.x + content.width + SHADOW_OFFSET)).abs() < 1e-3);
    assert!((min_y - (content.y + SHADOW_OFFSET)).abs() < 1e-3);
    assert!((max_y - (content.y + content.height + SHADOW_OFFSET)).abs() < 1e-3);
    assert!(
        min_x > content.x && min_y > content.y,
        "左上调整区不应有阴影"
    );
    assert!(max_x < 400.0 && max_y < 300.0, "阴影不应贴到窗口边缘");
    assert!(
        shadow
            .iter()
            .any(|(_, alpha)| (alpha - SHADOW_ALPHA).abs() < 1e-6),
        "阴影主体应是不透明的硬阴影"
    );
}

#[test]
fn windows_without_a_resize_border_have_no_shadow() {
    let (mut ui, mut shell) = ui_with_shell(400, 300);
    shell.set_border(&mut ui, 0.0);
    assert_eq!(shell.border(), 0.0);
    assert_eq!(shell.layout().content, Rect::new(0.0, 0.0, 400.0, 300.0));
    assert_eq!(shell.layout().menu_bar, Rect::new(0.0, 0.0, 400.0, 30.0));

    ui.begin_frame();
    shell.draw_chrome(&mut ui);
    assert!(
        ui.vertices().iter().all(|vertex| vertex.color[3] == 1.0),
        "无调整区时不应绘制阴影"
    );
}
