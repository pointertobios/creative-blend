use super::*;
use crate::gui::layout::SIDEBAR_HANDLE_WIDTH;
use winit::event::{ElementState, MouseButton};

fn camera_panel(layer: &GuiLayer) -> GuiRegionId {
    layer.menus[GuiMenu::Camera.index()].panel
}

fn camera_scope(layer: &GuiLayer) -> GuiRegionId {
    layer.menus[GuiMenu::Camera.index()].scope
}

fn camera_button(layer: &GuiLayer) -> GuiRegionId {
    layer.menus[GuiMenu::Camera.index()].button
}

fn camera_first_row(layer: &GuiLayer) -> GuiRegionId {
    layer.menus[GuiMenu::Camera.index()].rows[0]
}

#[test]
fn world_render_fps_is_drawn_in_the_status_bar() {
    let mut layer = GuiLayer::new(400, 300);
    layer.begin_frame();
    layer.draw_world_render_fps(Some(12.5));

    let status_bar = layer.control_rect(layer.status_bar_region);
    assert_eq!(
        status_bar,
        GuiRect {
            x: 0.0,
            y: 278.0,
            width: 400.0,
            height: 22.0
        }
    );
    assert!(!layer.vertices().is_empty());
    let status_top_ndc = 1.0 - 2.0 * status_bar.y / 300.0;
    assert!(
        layer
            .vertices()
            .iter()
            .all(|vertex| vertex.position[1] <= status_top_ndc + 1e-6),
        "fps text must stay inside the status bar"
    );
}

#[test]
fn non_blocking_regions_pass_events_to_world_without_receiving_them() {
    let mut layer = GuiLayer::new(400, 300);
    let region = layer.declare_region(
        GuiRect {
            x: 20.0,
            y: 20.0,
            width: 100.0,
            height: 100.0,
        },
        false,
    );
    let event = GuiInputEvent::MouseInput {
        button: MouseButton::Right,
        state: ElementState::Pressed,
    };

    assert!(!layer.route_event([40.0, 40.0], event));
    assert!(layer.take_events(region).is_empty());
}

#[test]
fn blocking_regions_receive_events_and_stop_world_routing() {
    let mut layer = GuiLayer::new(400, 300);
    let region = layer.declare_region(
        GuiRect {
            x: 20.0,
            y: 20.0,
            width: 100.0,
            height: 100.0,
        },
        true,
    );
    let event = GuiInputEvent::MouseInput {
        button: MouseButton::Right,
        state: ElementState::Pressed,
    };

    assert!(layer.route_event([40.0, 40.0], event.clone()));
    assert_eq!(layer.take_events(region), [event]);
}

#[test]
fn an_unhandled_pointer_event_does_not_clear_focus() {
    let mut layer = GuiLayer::new(400, 300);
    let parent = layer.declare_region(
        GuiRect {
            x: 100.0,
            y: 100.0,
            width: 120.0,
            height: 100.0,
        },
        true,
    );
    let child = layer.declare_child_region(
        parent,
        GuiRect {
            x: 110.0,
            y: 110.0,
            width: 80.0,
            height: 40.0,
        },
        true,
    );
    let click = GuiInputEvent::MouseInput {
        button: MouseButton::Left,
        state: ElementState::Pressed,
    };

    assert!(layer.route_event([120.0, 120.0], click));
    assert_eq!(layer.focused_path(), [layer.ui.root(), parent, child]);
    assert!(!layer.route_event(
        [240.0, 250.0],
        GuiInputEvent::CursorMoved {
            position: [240.0, 250.0],
        },
    ));
    assert_eq!(layer.focused_path(), [layer.ui.root(), parent, child]);
    layer.clear_focus();
    assert!(layer.focused_path().is_empty());
}

#[test]
fn menu_rows_focus_their_ancestor_path_and_hide_when_closed() {
    let mut layer = GuiLayer::new(400, 300);
    layer.set_menu_open(GuiMenu::Camera, true);
    let row = layer.control_rect(camera_first_row(&layer));
    let position = [(row.x + 1.0) as f64, (row.y + 1.0) as f64];

    assert!(layer.route_event(position, GuiInputEvent::MouseWheel { delta: [0.0, 1.0] },));
    assert_eq!(
        layer.focused_path(),
        [
            layer.ui.root(),
            camera_scope(&layer),
            camera_panel(&layer),
            camera_first_row(&layer),
        ]
    );
    assert_eq!(
        layer.take_menu_events(),
        [(
            MenuEvent::Row {
                menu: GuiMenu::Camera,
                row: 0,
            },
            GuiInputEvent::MouseWheel { delta: [0.0, 1.0] },
        )]
    );

    layer.set_menu_open(GuiMenu::Camera, false);
    assert_eq!(
        layer.focused_path(),
        [layer.ui.root(), camera_scope(&layer), camera_button(&layer)]
    );
    let closed_position = [(row.x + 100.0) as f64, (row.y + 1.0) as f64];
    assert!(!layer.route_event(
        closed_position,
        GuiInputEvent::MouseWheel { delta: [0.0, 1.0] },
    ));
    assert!(layer.take_menu_events().is_empty());
}

#[test]
fn path_tracing_menu_first_row_emits_wheel_event() {
    let mut layer = GuiLayer::new(400, 300);
    layer.set_menu_open(GuiMenu::PathTracing, true);
    let row_region = layer.menus[GuiMenu::PathTracing.index()].rows[0];
    let row = layer.control_rect(row_region);
    let position = [(row.x + 1.0) as f64, (row.y + 1.0) as f64];

    assert!(layer.route_event(position, GuiInputEvent::MouseWheel { delta: [0.0, -1.0] },));
    assert_eq!(
        layer.take_menu_events(),
        [(
            MenuEvent::Row {
                menu: GuiMenu::PathTracing,
                row: 0,
            },
            GuiInputEvent::MouseWheel { delta: [0.0, -1.0] },
        )]
    );
    assert_eq!(
        layer.focused_path(),
        [
            layer.ui.root(),
            layer.menus[GuiMenu::PathTracing.index()].scope,
            layer.menus[GuiMenu::PathTracing.index()].panel,
            row_region,
        ]
    );
}

#[test]
fn menu_closes_on_focus_change_not_pointer_hover() {
    let mut layer = GuiLayer::new(400, 300);
    layer.set_menu_open(GuiMenu::Camera, true);
    layer.focus_region(camera_first_row(&layer));

    assert!(!layer.route_event(
        [240.0, 250.0],
        GuiInputEvent::CursorMoved {
            position: [240.0, 250.0],
        },
    ));
    assert!(layer.menu_open(GuiMenu::Camera));
    assert_eq!(
        layer.focused_path(),
        [
            layer.ui.root(),
            camera_scope(&layer),
            camera_panel(&layer),
            camera_first_row(&layer),
        ]
    );

    layer.set_menu_open(GuiMenu::Camera, true);
    layer.focus_region(camera_first_row(&layer));
    assert!(layer.route_event(
        [20.0, 10.0],
        GuiInputEvent::MouseInput {
            button: MouseButton::Left,
            state: ElementState::Pressed,
        },
    ));
    assert!(!layer.menu_open(GuiMenu::Camera));
    assert_eq!(
        layer.focused_path(),
        [layer.ui.root(), layer.menu_bar_region]
    );

    layer.set_menu_open(GuiMenu::Camera, true);
    layer.focus_region(camera_first_row(&layer));
    assert!(!layer.route_event(
        [200.0, 200.0],
        GuiInputEvent::CursorMoved {
            position: [200.0, 200.0],
        },
    ));
    assert!(layer.menu_open(GuiMenu::Camera));
    assert_eq!(
        layer.focused_path(),
        [
            layer.ui.root(),
            camera_scope(&layer),
            camera_panel(&layer),
            camera_first_row(&layer),
        ]
    );
    layer.clear_focus();
    assert!(!layer.menu_open(GuiMenu::Camera));
}

#[test]
fn shell_chrome_blocks_pointer_events_but_the_viewport_does_not() {
    let mut layer = GuiLayer::new(1280, 800);
    let shell = layer.shell();
    let handle = shell.handle(SidebarSide::Left);
    let handle_position = [
        (handle.x + handle.width * 0.5) as f64,
        (handle.y + 20.0) as f64,
    ];
    let viewport_position = [
        (shell.viewport.x + shell.viewport.width * 0.5) as f64,
        (shell.viewport.y + shell.viewport.height * 0.5) as f64,
    ];
    let click = GuiInputEvent::MouseInput {
        button: MouseButton::Left,
        state: ElementState::Pressed,
    };

    assert_eq!(
        layer.sidebar_handle_at(handle_position),
        Some(SidebarSide::Left)
    );
    assert!(layer.route_event(handle_position, click.clone()));
    assert!(layer.route_event(
        [
            (shell.status_bar.x + 4.0) as f64,
            (shell.status_bar.y + 4.0) as f64
        ],
        click.clone()
    ));
    assert!(!layer.route_event(viewport_position, click.clone()));
}

#[test]
fn sidebar_widths_move_the_viewport_and_stop_at_the_minimum() {
    let mut layer = GuiLayer::new(1280, 800);
    assert_eq!(layer.sidebar_width(SidebarSide::Left), 240.0);
    assert_eq!(layer.sidebar_width(SidebarSide::Right), 240.0);

    layer.set_sidebar_width(SidebarSide::Left, 320.0);
    let shell = layer.shell();
    assert_eq!(shell.left_sidebar.width, 320.0);
    assert_eq!(shell.right_sidebar.width, 240.0);
    assert_eq!(shell.viewport.x, 320.0 + SIDEBAR_HANDLE_WIDTH);
    assert_eq!(layer.viewport_rect(), shell.viewport);

    layer.set_sidebar_width(SidebarSide::Right, 300.0);
    assert_eq!(layer.sidebar_width(SidebarSide::Right), 300.0);
}

#[test]
fn sidebar_width_never_squeezes_the_viewport_below_the_minimum() {
    let mut layer = GuiLayer::new(1000, 600);
    layer.set_sidebar_width(SidebarSide::Right, 300.0);
    layer.set_sidebar_width(SidebarSide::Left, 1000.0);

    let shell = layer.shell();
    assert!(shell.viewport.width >= 160.0 - 1e-4);
    assert_eq!(shell.right_sidebar.width, 300.0);
    assert_eq!(
        shell.left_sidebar.width,
        1000.0 - 300.0 - 2.0 * SIDEBAR_HANDLE_WIDTH - 160.0
    );
}

#[test]
fn window_controls_block_clicks_but_the_rest_of_the_menu_bar_drags_the_window() {
    let mut layer = GuiLayer::new(1280, 800);
    let shell = layer.shell();
    let close = shell.window_button(WindowControl::Close);
    let close_position = [(close.x + 2.0) as f64, (close.y + 2.0) as f64];
    let click = GuiInputEvent::MouseInput {
        button: MouseButton::Left,
        state: ElementState::Pressed,
    };

    assert!(layer.window_drag_area_at([200.0, 10.0]));
    assert!(!layer.window_drag_area_at(close_position));
    assert!(!layer.window_drag_area_at([400.0, 300.0]));

    assert!(layer.route_event(close_position, click.clone()));
    assert_eq!(
        layer.take_window_control_events(),
        [(WindowControl::Close, click)]
    );
    assert!(layer.take_window_control_events().is_empty());
}

#[test]
fn shell_dividers_only_border_the_toolbar_and_status_bar() {
    let mut layer = GuiLayer::new(1280, 800);
    layer.begin_frame();
    layer.draw_shell();

    let shell = layer.shell();
    let divider_ys: Vec<f32> = layer
        .vertices()
        .iter()
        .filter(|vertex| vertex.color == shell::COLOR_DIVIDER)
        .map(|vertex| vertex.position[1])
        .collect();
    assert!(!divider_ys.is_empty());
    let physical_y = |y: f32| 1.0 - 2.0 * y / 800.0;
    let menu_edge = physical_y(shell.menu_bar.y + shell.menu_bar.height - 1.0);
    let toolbar_edge = physical_y(shell.toolbar.y + shell.toolbar.height - 1.0);
    let toolbar_band_top = physical_y(shell.toolbar.y + shell.toolbar.height);
    let status_top = physical_y(shell.status_bar.y);
    let status_band_bottom = physical_y(shell.status_bar.y + 1.0);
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
    let mut layer = GuiLayer::new(1280, 800);
    let close = layer.shell().window_button(WindowControl::Close);
    let center = [
        (close.x + close.width * 0.5) as f64,
        (close.y + close.height * 0.5) as f64,
    ];
    assert_eq!(layer.window_control_at(center), Some(WindowControl::Close));

    let has_color = |layer: &GuiLayer, color: [f32; 4]| {
        layer.vertices().iter().any(|vertex| vertex.color == color)
    };
    layer.begin_frame();
    layer.draw_window_controls(WindowControlState {
        maximized: false,
        hovered: None,
        pressed: None,
    });
    assert!(!has_color(&layer, shell::COLOR_CLOSE_HOVER));
    assert!(!has_color(&layer, shell::COLOR_CLOSE_PRESSED));

    layer.begin_frame();
    layer.draw_window_controls(WindowControlState {
        maximized: false,
        hovered: Some(WindowControl::Close),
        pressed: None,
    });
    assert!(has_color(&layer, shell::COLOR_CLOSE_HOVER));

    layer.begin_frame();
    layer.draw_window_controls(WindowControlState {
        maximized: false,
        hovered: Some(WindowControl::Close),
        pressed: Some(WindowControl::Close),
    });
    assert!(has_color(&layer, shell::COLOR_CLOSE_PRESSED));
    assert!(!has_color(&layer, shell::COLOR_CLOSE_HOVER));
}

#[test]
fn secondary_window_buttons_use_the_neutral_highlight_colors() {
    let mut layer = GuiLayer::new(1280, 800);
    let minimize = layer.shell().window_button(WindowControl::Minimize);
    assert_eq!(
        layer.window_control_at([(minimize.x + 2.0) as f64, (minimize.y + 2.0) as f64]),
        Some(WindowControl::Minimize)
    );

    layer.begin_frame();
    layer.draw_window_controls(WindowControlState {
        maximized: false,
        hovered: Some(WindowControl::Minimize),
        pressed: None,
    });
    assert!(
        layer
            .vertices()
            .iter()
            .any(|vertex| vertex.color == shell::COLOR_WINDOW_BUTTON_HOVER)
    );

    layer.begin_frame();
    layer.draw_window_controls(WindowControlState {
        maximized: false,
        hovered: Some(WindowControl::Minimize),
        pressed: Some(WindowControl::Minimize),
    });
    assert!(
        layer
            .vertices()
            .iter()
            .any(|vertex| vertex.color == shell::COLOR_WINDOW_BUTTON_PRESSED)
    );
}
