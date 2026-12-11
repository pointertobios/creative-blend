use super::*;

#[test]
fn shell_stacks_bars_and_keeps_the_viewport_between_the_sidebars() {
    let shell = shell_layout(1280.0, 800.0, 240.0, 240.0);

    assert_eq!(
        shell.menu_bar,
        GuiRect {
            x: 0.0,
            y: 0.0,
            width: 1280.0,
            height: 30.0
        }
    );
    assert_eq!(shell.toolbar.y, shell.menu_bar.height);
    assert_eq!(shell.toolbar.height, 40.0);
    assert_eq!(shell.viewport.x, 240.0 + SIDEBAR_HANDLE_WIDTH);
    assert_eq!(
        shell.viewport.width,
        1280.0 - 2.0 * (240.0 + SIDEBAR_HANDLE_WIDTH)
    );
    assert_eq!(shell.viewport.y, shell.toolbar.y + shell.toolbar.height);
    assert_eq!(shell.viewport.y + shell.viewport.height, shell.status_bar.y);
    assert_eq!(shell.status_bar.y + shell.status_bar.height, 800.0);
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
    let shell = shell_layout(400.0, 300.0, 240.0, 240.0);

    assert!(shell.viewport.width >= MIN_VIEWPORT_WIDTH);
    assert!(shell.left_sidebar.width < 240.0);
    assert!((shell.left_sidebar.width - shell.right_sidebar.width).abs() < 1e-4);
    assert_eq!(
        shell.viewport.x,
        shell.left_sidebar.width + SIDEBAR_HANDLE_WIDTH
    );
}

#[test]
fn tiny_windows_keep_every_region_inside_the_window() {
    for (width, height) in [(0.0, 0.0), (10.0, 300.0), (300.0, 10.0), (200.0, 60.0)] {
        let shell = shell_layout(width, height, 240.0, 240.0);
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
            assert!(rect.x >= -1e-4, "{rect:?}");
            assert!(rect.y >= -1e-4, "{rect:?}");
            assert!(rect.x + rect.width <= width + 1e-4, "{rect:?}");
            assert!(rect.y + rect.height <= height + 1e-4, "{rect:?}");
        }
        assert!(shell.viewport.x >= shell.left_sidebar.width);
        assert!(
            shell.viewport.x + shell.viewport.width <= shell.right_sidebar.x + 1e-4,
            "{shell:?}"
        );
    }
}

#[test]
fn sidebars_accept_different_widths_on_each_side() {
    let shell = shell_layout(1280.0, 800.0, 180.0, 320.0);

    assert_eq!(shell.left_sidebar.width, 180.0);
    assert_eq!(shell.right_sidebar.width, 320.0);
    assert_eq!(shell.sidebar(SidebarSide::Left), shell.left_sidebar);
    assert_eq!(shell.handle(SidebarSide::Right), shell.right_handle);
}

#[test]
fn window_buttons_fill_the_right_end_of_the_menu_bar() {
    let shell = shell_layout(1280.0, 800.0, 240.0, 240.0);
    let minimize = shell.window_button(WindowControl::Minimize);
    let maximize = shell.window_button(WindowControl::Maximize);
    let close = shell.window_button(WindowControl::Close);

    assert_eq!(close.x + close.width, 1280.0);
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
    let shell = shell_layout(90.0, 300.0, 0.0, 0.0);
    let minimize = shell.window_button(WindowControl::Minimize);
    let close = shell.window_button(WindowControl::Close);

    assert!(close.width > 0.0);
    assert!(minimize.x >= 0.0);
    assert!(close.x + close.width <= 90.0);
}
