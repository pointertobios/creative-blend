use super::*;
use winit::event::{ElementState, MouseButton};

fn click() -> GuiInputEvent {
    GuiInputEvent::PointerButton {
        button: MouseButton::Left,
        state: ElementState::Pressed,
    }
}

fn release() -> GuiInputEvent {
    GuiInputEvent::PointerButton {
        button: MouseButton::Left,
        state: ElementState::Released,
    }
}

fn wheel(delta: f32) -> GuiInputEvent {
    GuiInputEvent::Wheel {
        delta: [0.0, delta],
    }
}

fn row(name: &str, depth: u32, selected: bool, has_children: bool) -> EntityTreeRow<'_> {
    EntityTreeRow {
        id: EntityId::from_index(0),
        name,
        depth,
        selected,
        has_children,
        collapsed: false,
    }
}

#[test]
fn world_render_fps_is_drawn_in_the_status_bar() {
    let mut layer = GuiLayer::new(400, 300);
    layer.begin_frame();
    layer.draw_world_render_fps(Some(12.5));

    let status_bar = layer.shell().status_bar;
    assert_eq!(
        status_bar,
        GuiRect {
            x: 8.0,
            y: 270.0,
            width: 384.0,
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
fn play_button_uses_flat_geometry_and_blocks_clicks() {
    let mut layer = GuiLayer::new(400, 300);
    layer.begin_frame();
    layer.draw_play_button();

    let play_button = layer.ui.bounds(layer.play_button_region).unwrap();
    let camera_button = layer
        .menus
        .button_rect(&layer.ui, GuiMenu::Camera.index())
        .unwrap();
    let menu_bar = layer.shell().menu_bar;
    assert_eq!(play_button.width, play_button.height);
    assert_eq!(camera_button.height, menu_bar.height);
    assert!(play_button.y > camera_button.y);
    assert!(camera_button.y >= menu_bar.y);
    assert!(camera_button.y + camera_button.height <= menu_bar.y + menu_bar.height);
    assert_eq!(
        layer
            .vertices()
            .iter()
            .filter(|vertex| vertex.color == toolbar::COLOR_ACCENT)
            .count(),
        3
    );
    assert!(layer.play_button_contains([
        (play_button.x + play_button.width * 0.5) as f64,
        (play_button.y + play_button.height * 0.5) as f64
    ]));
    assert!(!layer.play_button_contains([200.0, 40.0]));
    let min_x = layer
        .vertices()
        .iter()
        .map(|vertex| vertex.position[0])
        .fold(f32::INFINITY, f32::min);
    assert!((min_x - (2.0 * play_button.x / 400.0 - 1.0)).abs() < 1e-6);
    let play_button_center = [
        (play_button.x + play_button.width * 0.5) as f64,
        (play_button.y + play_button.height * 0.5) as f64,
    ];
    assert!(layer.route_event(play_button_center, click()));
}

#[test]
fn gui_layout_and_hit_testing_follow_the_window_scale_factor() {
    let mut layer = GuiLayer::with_scale_factor(800, 600, 2.0);
    let play_button = layer.ui.bounds(layer.play_button_region).unwrap();
    let axis = layer.world_axis_rect();
    let play_button_center = [
        2.0 * (play_button.x + play_button.width * 0.5) as f64,
        2.0 * (play_button.y + play_button.height * 0.5) as f64,
    ];

    assert_eq!(axis.x, 180.0);
    assert!(layer.play_button_contains(play_button_center));
    assert!(layer.route_event(play_button_center, click()));

    layer.begin_frame();
    layer.draw_play_button();
    let left = layer
        .vertices()
        .iter()
        .map(|vertex| vertex.position[0])
        .fold(f32::INFINITY, f32::min);
    assert!(play_button.width > 0.0);
    assert!((left - (2.0 * play_button.x / 400.0 - 1.0)).abs() < 1e-6);
}

#[test]
fn viewport_physical_matches_the_logical_viewport() {
    let layer = GuiLayer::with_scale_factor(800, 600, 2.0);
    let rect = layer.viewport_rect();
    assert_eq!(
        layer.viewport_physical(),
        [
            (rect.x * 2.0) as u32,
            (rect.y * 2.0) as u32,
            (rect.width * 2.0) as u32,
            (rect.height * 2.0) as u32
        ]
    );
}

#[test]
fn viewport_is_a_render_control_with_the_shell_viewport_bounds() {
    let layer = GuiLayer::new(1280, 800);
    let viewport = layer.shell.viewport_control();
    assert_eq!(
        layer.ui.control_type(viewport),
        Some(cbl_uifw::ControlType::Render)
    );
    assert_eq!(layer.viewport_rect(), layer.shell().viewport);
}

#[test]
fn content_physical_covers_the_logical_content_rect() {
    let layer = GuiLayer::with_scale_factor(801, 601, 2.0);
    let content = layer.shell().content;
    let [x, y, width, height] = layer.content_physical();

    assert!(x as f32 <= content.x * 2.0);
    assert!(y as f32 <= content.y * 2.0);
    assert!((x + width) as f32 >= (content.x + content.width) * 2.0);
    assert!((y + height) as f32 >= (content.y + content.height) * 2.0);
}

#[test]
fn camera_menu_uses_a_compact_two_row_panel() {
    let mut layer = GuiLayer::new(400, 300);
    layer.set_menu_open(GuiMenu::Camera, true);
    layer.begin_frame();
    layer.draw_menu_button(GuiMenu::Camera);
    layer.draw_parameter_menu(
        GuiMenu::Camera,
        "Camera / Parameters",
        &[("Move speed", "0.25"), ("Fovb", "70.00")],
    );

    let button = layer
        .menus
        .button_rect(&layer.ui, GuiMenu::Camera.index())
        .unwrap();
    let panel = layer
        .menus
        .panel_rect(&layer.ui, GuiMenu::Camera.index())
        .unwrap();
    let move_row = layer
        .menus
        .row_rect(&layer.ui, GuiMenu::Camera.index(), 0)
        .unwrap();
    let fov_row = layer
        .menus
        .row_rect(&layer.ui, GuiMenu::Camera.index(), 1)
        .unwrap();

    assert_eq!(button.height, layer.shell().menu_bar.height);
    assert!(button.width > 0.0);
    assert_eq!(layer.menus.row_count(GuiMenu::Camera.index()), 2);
    assert!(move_row.y >= panel.y);
    assert!(fov_row.y + fov_row.height <= panel.y + panel.height);
    assert!(layer.vertices().len() > 30);
}

#[test]
fn path_tracing_menu_is_placed_after_the_camera_menu() {
    let layer = GuiLayer::new(400, 300);
    let camera = layer
        .menus
        .button_rect(&layer.ui, GuiMenu::Camera.index())
        .unwrap();
    let path = layer
        .menus
        .button_rect(&layer.ui, GuiMenu::PathTracing.index())
        .unwrap();

    assert_eq!(camera.y, layer.shell().menu_bar.y);
    assert_eq!(path.y, camera.y);
    assert_eq!(path.x, camera.x + camera.width, "菜单项紧贴排列");
    assert_eq!(layer.menus.row_count(GuiMenu::PathTracing.index()), 5);
}

#[test]
fn menu_rows_report_business_menu_and_row_indices() {
    let mut layer = GuiLayer::new(400, 300);
    layer.set_menu_open(GuiMenu::PathTracing, true);
    let row = layer
        .menus
        .row_rect(&layer.ui, GuiMenu::PathTracing.index(), 0)
        .unwrap();
    let position = [(row.x + 1.0) as f64, (row.y + 1.0) as f64];

    assert!(layer.route_event(position, wheel(-1.0)));
    assert_eq!(
        layer.take_menu_events(),
        [(
            MenuEvent::Row {
                menu: GuiMenu::PathTracing,
                row: 0,
            },
            wheel(-1.0)
        )]
    );
    assert_eq!(
        layer.focused_path(),
        [
            layer.ui.root(),
            layer.menus.scope(GuiMenu::PathTracing.index()).unwrap(),
            layer.menus.panel(GuiMenu::PathTracing.index()).unwrap(),
            layer.menus.row(GuiMenu::PathTracing.index(), 0).unwrap(),
        ]
    );

    layer.set_menu_open(GuiMenu::PathTracing, false);
    assert!(
        layer.take_menu_events().is_empty(),
        "隐藏的菜单行不再接收输入"
    );
}

#[test]
fn menu_closes_on_focus_change_not_pointer_hover() {
    let mut layer = GuiLayer::new(400, 300);
    layer.set_menu_open(GuiMenu::Camera, true);
    let first_row = layer.menus.row(GuiMenu::Camera.index(), 0).unwrap();
    layer.focus_region(first_row);

    assert!(!layer.route_event([240.0, 250.0], GuiInputEvent::PointerMoved));
    assert!(layer.menu_open(GuiMenu::Camera));

    let maximize = layer.shell().window_button(WindowControl::Maximize);
    let maximize_position = [(maximize.x + 5.0) as f64, (maximize.y + 5.0) as f64];
    assert!(layer.route_event(maximize_position, click()));
    assert!(!layer.menu_open(GuiMenu::Camera));
    assert_eq!(
        layer.focused_path().last(),
        Some(&layer.shell.window_button_control(WindowControl::Maximize))
    );
}

#[test]
fn window_controls_block_clicks_but_the_rest_of_the_menu_bar_drags_the_window() {
    let layer = GuiLayer::new(1280, 800);
    let close = layer.shell().window_button(WindowControl::Close);
    let close_position = [(close.x + 2.0) as f64, (close.y + 2.0) as f64];

    assert!(layer.window_drag_area_at([400.0, 10.0]));
    assert!(!layer.window_drag_area_at(close_position));
    assert!(!layer.window_drag_area_at([400.0, 300.0]));
    let camera = layer
        .menus
        .button_rect(&layer.ui, GuiMenu::Camera.index())
        .unwrap();
    assert!(
        !layer.window_drag_area_at([(camera.x + 4.0) as f64, (camera.y + 4.0) as f64]),
        "菜单按钮不拖动窗口"
    );
}

#[test]
fn blocking_regions_receive_events_and_unhandled_pointer_input_keeps_focus() {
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

    assert!(layer.route_event([120.0, 120.0], click()));
    assert_eq!(layer.focused_path(), [layer.ui.root(), parent, child]);
    assert_eq!(layer.take_events(child), [click()]);
    assert!(!layer.route_event([240.0, 250.0], GuiInputEvent::PointerMoved));
    assert_eq!(layer.focused_path(), [layer.ui.root(), parent, child]);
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

    assert!(!layer.route_event([40.0, 40.0], click()));
    assert!(layer.take_events(region).is_empty());
}

#[test]
fn entity_tree_rows_report_their_index_and_hover() {
    let mut layer = GuiLayer::new(1280, 800);
    layer.begin_frame();
    layer.draw_entity_tree(&[row("Cube", 0, true, true), row("Sphere", 1, false, false)]);

    let second = layer.entity_tree.row(1).unwrap();
    let rect = layer.ui.bounds(second).unwrap();
    let position = [(rect.x + 4.0) as f64, (rect.y + 4.0) as f64];
    assert!(layer.route_event(position, click()));
    assert_eq!(layer.take_entity_tree_events(), [(1, click())]);
    assert_eq!(layer.hovered_entity_tree_row(), Some(1));

    let toggle = layer.entity_tree.toggle(0).unwrap();
    assert!(layer.ui.is_visible(toggle));
    assert!(!layer.ui.is_visible(layer.entity_tree.toggle(1).unwrap()));
}

#[test]
fn edit_mode_buttons_are_centered_in_the_toolbar() {
    let layer = GuiLayer::new(1280, 800);
    let toolbar = layer.shell().toolbar;
    let first = layer
        .ui
        .bounds(layer.edit_mode_button(EditMode::Normal))
        .unwrap();
    let last = layer
        .ui
        .bounds(layer.edit_mode_button(EditMode::Scale))
        .unwrap();
    let total = last.x + last.width - first.x;

    assert_eq!(first.height, edit_modes::BUTTON_SIZE);
    assert_eq!(first.y, toolbar.y + (toolbar.height - first.height) * 0.5);
    assert!((first.x - (toolbar.x + (toolbar.width - total) * 0.5)).abs() < 1e-6);
    assert_eq!(
        last.x,
        first.x + 4.0 * (edit_modes::BUTTON_SIZE + edit_modes::BUTTON_GAP)
    );
}

#[test]
fn clicking_an_edit_mode_button_reports_its_mode() {
    let mut layer = GuiLayer::new(1280, 800);
    let button = layer.edit_mode_button(EditMode::Rotation);
    let rect = layer.ui.bounds(button).unwrap();
    let position = [
        (rect.x + rect.width * 0.5) as f64,
        (rect.y + rect.height * 0.5) as f64,
    ];

    assert!(layer.route_event(position, click()));
    assert!(layer.take_edit_mode_events().is_empty());
    assert!(layer.route_event(position, release()));
    assert_eq!(
        layer.take_edit_mode_events(),
        [EditMode::Rotation],
        "拖动到按钮外再松开不会切换模式"
    );
    assert_eq!(
        layer.edit_modes.selected(),
        Some(EditMode::Rotation.index())
    );
}
