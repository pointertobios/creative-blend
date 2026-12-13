use super::*;
use crate::{app::test_app, gui::WINDOW_RESIZE_BORDER};

fn sidebar_handle_center(app: &App, side: SidebarSide) -> [f64; 2] {
    let handle = app.interface.layer.as_ref().unwrap().shell().handle(side);
    [
        (handle.x + handle.width * 0.5) as f64,
        (handle.y + handle.height * 0.5) as f64,
    ]
}

#[test]
fn sidebar_resize_starts_only_after_the_pointer_moves_while_pressed() {
    let mut app = test_app(Some(GuiLayer::new(1280, 800)));
    let position = sidebar_handle_center(&app, SidebarSide::Left);
    let pressed_before = app
        .interface
        .layer
        .as_ref()
        .unwrap()
        .sidebar_width(SidebarSide::Left);

    assert!(app.handle_sidebar_mouse(MouseButton::Left, ElementState::Pressed, position));
    assert!(app.interface.sidebar.press.is_some());
    assert!(app.interface.sidebar.active.is_none());
    assert_eq!(
        app.interface
            .layer
            .as_ref()
            .unwrap()
            .sidebar_width(SidebarSide::Left),
        pressed_before
    );

    assert!(app.update_sidebar_drag(position));
    assert!(app.interface.sidebar.active.is_none());

    let moved = [position[0] + 40.0, position[1]];
    assert!(app.update_sidebar_drag(moved));
    assert_eq!(app.interface.sidebar.active, Some(SidebarSide::Left));
    assert_eq!(
        app.interface
            .layer
            .as_ref()
            .unwrap()
            .sidebar_width(SidebarSide::Left),
        280.0
    );
    assert_eq!(
        app.world.view.read().unwrap().width,
        1280 - 2 * WINDOW_RESIZE_BORDER as u32 - 280 - 240 - 16
    );
    let [_, _, width, height] = app.interface.layer.as_ref().unwrap().viewport_physical();
    assert_eq!(app.world.view.read().unwrap().width, width);
    assert_eq!(app.world.view.read().unwrap().height, height);

    assert!(app.handle_sidebar_mouse(MouseButton::Left, ElementState::Released, moved));
    assert!(app.interface.sidebar.press.is_none());
    assert!(app.interface.sidebar.active.is_none());
}

#[test]
fn right_sidebar_widens_when_dragged_toward_the_viewport() {
    let mut app = test_app(Some(GuiLayer::new(1280, 800)));
    let position = sidebar_handle_center(&app, SidebarSide::Right);

    assert!(app.handle_sidebar_mouse(MouseButton::Left, ElementState::Pressed, position));
    assert!(app.update_sidebar_drag([position[0] - 50.0, position[1]]));
    assert_eq!(
        app.interface
            .layer
            .as_ref()
            .unwrap()
            .sidebar_width(SidebarSide::Right),
        290.0
    );
    assert_eq!(
        app.interface
            .layer
            .as_ref()
            .unwrap()
            .sidebar_width(SidebarSide::Left),
        240.0
    );
}

#[test]
fn pressing_the_viewport_does_not_start_a_sidebar_drag() {
    let mut app = test_app(Some(GuiLayer::new(1280, 800)));
    let shell = app.interface.layer.as_ref().unwrap().shell();
    let position = [
        (shell.viewport.x + shell.viewport.width * 0.5) as f64,
        (shell.viewport.y + shell.viewport.height * 0.5) as f64,
    ];

    assert!(!app.handle_sidebar_mouse(MouseButton::Left, ElementState::Pressed, position));
    assert!(app.interface.sidebar.press.is_none());
}

#[test]
fn window_control_hover_and_press_state_follow_the_pointer_and_button() {
    let mut app = test_app(Some(GuiLayer::new(1280, 800)));
    let close = app
        .interface
        .layer
        .as_ref()
        .unwrap()
        .shell()
        .window_button(WindowControl::Close);
    crate::app::move_cursor_to(&mut app, [(close.x + 2.0) as f64, (close.y + 2.0) as f64]);
    assert_eq!(
        app.window_control_under_cursor(),
        Some(WindowControl::Close)
    );

    crate::app::move_cursor_to(&mut app, [400.0, 400.0]);
    assert_eq!(app.window_control_under_cursor(), None);
    assert_eq!(app.pressed_window_control(), None);

    app.interface.presses.window_control[WindowControl::Close.index()] = true;
    assert_eq!(app.pressed_window_control(), Some(WindowControl::Close));
}

#[test]
fn button_activation_requires_matching_left_release() {
    let mut pressed = false;
    assert!(!handle_button_activation(
        &mut pressed,
        GuiInputEvent::PointerButton {
            button: MouseButton::Right,
            state: ElementState::Pressed,
        },
    ));
    assert!(!handle_button_activation(
        &mut pressed,
        GuiInputEvent::PointerButton {
            button: MouseButton::Left,
            state: ElementState::Pressed,
        },
    ));
    assert!(handle_button_activation(
        &mut pressed,
        GuiInputEvent::PointerButton {
            button: MouseButton::Left,
            state: ElementState::Released,
        },
    ));
    assert!(!pressed);
}
