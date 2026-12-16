use winit::event::{ElementState, MouseButton};

use super::*;
use crate::render::{RenderFrame, RenderPipeline};
use crate::shell::{MENU_BAR_HEIGHT, Shell, WINDOW_RESIZE_BORDER};

struct NoopPipeline;

impl RenderPipeline for NoopPipeline {
    fn render(&mut self, _frame: &mut RenderFrame<'_>, _region: [u32; 4]) {}
}

fn setup() -> (Ui, MenuBar) {
    let mut ui = Ui::new(800, 600);
    let shell = Shell::new(&mut ui, NoopPipeline);
    let menus = MenuBar::new(
        &mut ui,
        [MenuSpec::new("Camera", 2), MenuSpec::new("Path Tracing", 6)],
        shell.layout().menu_bar,
    );
    (ui, menus)
}

fn click() -> crate::Event {
    crate::Event::PointerButton {
        button: MouseButton::Left,
        state: ElementState::Pressed,
    }
}

fn wheel(delta: f32) -> crate::Event {
    crate::Event::Wheel {
        delta: [0.0, delta],
    }
}

#[test]
fn menu_items_are_flat_until_hovered() {
    let (mut ui, menus) = setup();
    ui.begin_frame();
    menus.draw_button(&mut ui, 0);
    assert!(
        !ui.vertices()
            .iter()
            .any(|vertex| vertex.color == COLOR_CONTROL_FOCUSED),
        "平时只有标签文字，没有底色"
    );

    let button = ui.bounds(menus.button(0).unwrap()).unwrap();
    ui.pointer_event(
        [(button.x + 2.0) as f64, (button.y + 2.0) as f64],
        crate::Event::PointerMoved,
    );
    ui.begin_frame();
    menus.draw_button(&mut ui, 0);
    assert!(
        ui.vertices()
            .iter()
            .any(|vertex| vertex.color == COLOR_CONTROL_FOCUSED),
        "悬停时铺一层扁平高亮"
    );
}

#[test]
fn menu_item_widths_come_from_the_rendered_label() {
    let (mut ui, menus) = setup();
    let camera_text = ui.measure_text(menus.label(0).unwrap(), TEXT_FONT_SIZE);
    let path_text = ui.measure_text(menus.label(1).unwrap(), TEXT_FONT_SIZE);

    let camera = ui.bounds(menus.button(0).unwrap()).unwrap();
    let path = ui.bounds(menus.button(1).unwrap()).unwrap();
    assert_eq!(camera.width, (camera_text + MENU_ITEM_PADDING * 2.0).ceil());
    assert_eq!(path.width, (path_text + MENU_ITEM_PADDING * 2.0).ceil());
    assert!(path.width > camera.width, "更长的标签排版更宽");
}

#[test]
fn menu_uses_a_compact_panel_sized_by_its_rows() {
    let (mut ui, mut menus) = setup();
    menus.set_open(&mut ui, 0, true);
    ui.begin_frame();
    menus.draw_button(&mut ui, 0);
    menus.draw_panel(
        &mut ui,
        0,
        "Camera / Parameters",
        &[("Move speed", "0.25"), ("Fovb", "70.00")],
    );

    let button = ui.bounds(menus.button(0).unwrap()).unwrap();
    let panel = ui.bounds(menus.panel(0).unwrap()).unwrap();
    let move_row = ui.bounds(menus.row(0, 0).unwrap()).unwrap();
    let fov_row = ui.bounds(menus.row(0, 1).unwrap()).unwrap();

    assert_eq!(button.height, MENU_BAR_HEIGHT);
    assert!(button.width > 0.0);
    assert_eq!(panel.width, MENU_PANEL_WIDTH);
    assert_eq!(
        panel.height,
        2.0 * MENU_PANEL_PADDING + 2.0 * MENU_ROW_HEIGHT + MENU_ROW_GAP + MENU_HEADER_HEIGHT
    );
    assert!(move_row.y >= panel.y + MENU_HEADER_HEIGHT);
    assert!(fov_row.y + fov_row.height <= panel.y + panel.height);
    assert!(ui.vertices().len() > 30);
}

#[test]
fn menus_are_laid_out_side_by_side_after_the_left_padding() {
    let (ui, menus) = setup();
    let camera = ui.bounds(menus.button(0).unwrap()).unwrap();
    let path = ui.bounds(menus.button(1).unwrap()).unwrap();

    assert_eq!(camera.x, WINDOW_RESIZE_BORDER + MENU_ITEM_LEFT);
    assert_eq!(path.x, camera.x + camera.width, "菜单项紧贴排列");
    assert_eq!(menus.row_count(1), 6);
}

#[test]
fn menu_rows_focus_their_ancestor_path_and_hide_when_closed() {
    let (mut ui, mut menus) = setup();
    menus.set_open(&mut ui, 0, true);
    let row = ui.bounds(menus.row(0, 0).unwrap()).unwrap();
    let position = [(row.x + 1.0) as f64, (row.y + 1.0) as f64];

    assert!(ui.pointer_event(position, wheel(1.0)));
    assert_eq!(
        ui.focused_path(),
        [
            ui.root(),
            menus.scope(0).unwrap(),
            menus.panel(0).unwrap(),
            menus.row(0, 0).unwrap(),
        ]
    );
    assert_eq!(
        menus.take_events(&mut ui),
        [(MenuEvent::Row { menu: 0, row: 0 }, wheel(1.0))]
    );

    menus.set_open(&mut ui, 0, false);
    assert_eq!(
        ui.focused_path(),
        [ui.root(), menus.scope(0).unwrap(), menus.button(0).unwrap()]
    );
    let closed_position = [(row.x + 1.0) as f64, (row.y + 1.0) as f64];
    ui.pointer_event(closed_position, wheel(1.0));
    assert!(
        menus.take_events(&mut ui).is_empty(),
        "隐藏的菜单行不再接收输入"
    );
    assert!(!ui.pointer_event([400.0, 400.0], wheel(1.0)));
}

#[test]
fn menu_closes_when_focus_moves_elsewhere() {
    let (mut ui, mut menus) = setup();
    menus.set_open(&mut ui, 0, true);
    let row = menus.row(0, 0).unwrap();
    assert!(ui.focus(row));
    assert!(menus.is_open(&ui, 0));

    assert!(!ui.pointer_event([400.0, 400.0], crate::Event::PointerMoved));
    assert!(menus.is_open(&ui, 0));

    let outside = ui.declare_region(Rect::new(0.0, 300.0, 50.0, 50.0), true);
    assert!(ui.focus(outside));
    assert!(!menus.is_open(&ui, 0));
}

#[test]
fn menu_buttons_report_toggles_and_rows_report_indices() {
    let (mut ui, mut menus) = setup();
    let button = ui.bounds(menus.button(1).unwrap()).unwrap();
    let button_position = [(button.x + 1.0) as f64, (button.y + 1.0) as f64];
    assert!(ui.pointer_event(button_position, click()));
    assert_eq!(
        menus.take_events(&mut ui),
        [(MenuEvent::Toggle(1), click())]
    );

    menus.set_open(&mut ui, 1, true);
    let row = ui.bounds(menus.row(1, 3).unwrap()).unwrap();
    let row_position = [(row.x + 1.0) as f64, (row.y + 1.0) as f64];
    assert!(ui.pointer_event(row_position, wheel(-1.0)));
    assert_eq!(
        menus.take_events(&mut ui),
        [(MenuEvent::Row { menu: 1, row: 3 }, wheel(-1.0))]
    );
}

#[test]
fn only_the_hovered_menu_button_is_reported() {
    let (mut ui, menus) = setup();
    let second = ui.bounds(menus.button(1).unwrap()).unwrap();
    ui.pointer_event(
        [(second.x + 2.0) as f64, (second.y + 2.0) as f64],
        crate::Event::PointerMoved,
    );
    assert_eq!(menus.hovered(&ui), Some(1));
    ui.clear_pointer();
    assert_eq!(menus.hovered(&ui), None);
}
