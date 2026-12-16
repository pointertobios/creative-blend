use winit::event::{ElementState, MouseButton};

use super::*;
use crate::paint::Vertex;
use crate::render::{RenderFrame, RenderPipeline};
use crate::shell::{Shell, SidebarSide};

struct NoopPipeline;

impl RenderPipeline for NoopPipeline {
    fn render(&mut self, _frame: &mut RenderFrame<'_>, _region: [u32; 4]) {}
}

fn setup(width: u32, height: u32) -> (Ui, Shell, TreeView) {
    let mut ui = Ui::new(width, height);
    let shell = Shell::new(&mut ui, NoopPipeline);
    let panel = shell.sidebar_panel(SidebarSide::Left);
    let view = TreeView::new(&mut ui, panel, "Entities");
    (ui, shell, view)
}

fn rows<'a>(rows: &'a [(&'a str, u32, bool, bool, bool)]) -> Vec<TreeRow<'a>> {
    rows.iter()
        .map(
            |(label, depth, selected, has_children, collapsed)| TreeRow {
                label,
                depth: *depth,
                selected: *selected,
                has_children: *has_children,
                collapsed: *collapsed,
            },
        )
        .collect()
}

fn click() -> crate::Event {
    crate::Event::PointerButton {
        button: MouseButton::Left,
        state: ElementState::Pressed,
    }
}

#[test]
fn rows_start_below_the_header_and_stack_by_row_height() {
    let (ui, shell, view) = setup(1280, 800);
    let panel = shell.layout().sidebar(SidebarSide::Left);

    assert_eq!(TreeView::header_rect(panel).height, HEADER_HEIGHT);
    assert_eq!(
        view.row(0).and_then(|id| ui.bounds(id)).unwrap().y,
        panel.y + HEADER_HEIGHT
    );
    assert_eq!(
        view.row(1).and_then(|id| ui.bounds(id)).unwrap().y,
        panel.y + HEADER_HEIGHT + ROW_HEIGHT
    );
    assert_eq!(
        view.row(3).and_then(|id| ui.bounds(id)).unwrap().width,
        panel.width
    );
    assert_eq!(TreeView::capacity(panel), 30);
}

#[test]
fn tree_rows_block_clicks_and_report_their_row_index() {
    let (mut ui, _shell, mut view) = setup(1280, 800);
    let data = rows(&[
        ("Cube", 0, true, true, false),
        ("Sphere", 1, false, false, false),
    ]);
    ui.begin_frame();
    view.draw(&mut ui, &data);

    let second = ui.bounds(view.row(1).unwrap()).unwrap();
    let position = [(second.x + 4.0) as f64, (second.y + 4.0) as f64];
    assert!(ui.pointer_event(position, click()));
    assert_eq!(view.take_row_events(&mut ui), [(1, click())]);

    let unused = ui.bounds(view.row(2).unwrap()).unwrap();
    let unused_position = [(unused.x + 4.0) as f64, (unused.y + 4.0) as f64];
    assert!(
        ui.pointer_event(unused_position, click()),
        "未使用的行不显示，点击落到侧栏面板上"
    );
    assert!(view.take_row_events(&mut ui).is_empty());
}

#[test]
fn selected_rows_are_highlighted_while_others_draw_only_text() {
    let (mut ui, _shell, mut view) = setup(1280, 800);
    let data = rows(&[
        ("Cube", 0, true, true, false),
        ("Sphere", 1, false, false, false),
    ]);
    ui.begin_frame();
    view.draw(&mut ui, &data);

    assert!(
        ui.vertices()
            .iter()
            .any(|vertex| vertex.color == COLOR_ROW_SELECTED)
    );
    assert!(
        ui.vertices()
            .iter()
            .any(|vertex| vertex.color == COLOR_SELECTED_BAR)
    );
    let selected_vertices = ui.vertices().len();

    let (mut plain_ui, _shell, mut plain_view) = setup(1280, 800);
    plain_ui.begin_frame();
    let plain = rows(&[
        ("Cube", 0, false, true, false),
        ("Sphere", 1, false, false, false),
    ]);
    plain_view.draw(&mut plain_ui, &plain);
    assert!(
        !plain_ui
            .vertices()
            .iter()
            .any(|vertex| vertex.color == COLOR_ROW_SELECTED)
    );
    assert!(!plain_ui.vertices().is_empty());
    assert!(selected_vertices > plain_ui.vertices().len());
}

#[test]
fn a_shorter_tree_hides_the_rows_below_it() {
    let (mut ui, _shell, mut view) = setup(1280, 800);
    let data = rows(&[
        ("Cube", 0, false, true, false),
        ("Sphere", 1, false, false, false),
    ]);
    ui.begin_frame();
    view.draw(&mut ui, &data);
    assert!(ui.is_visible(view.row(1).unwrap()));

    view.set_row_count(&mut ui, 1);
    assert!(!ui.is_visible(view.row(1).unwrap()));
}

#[test]
fn shrinking_the_window_hides_rows_below_the_new_capacity() {
    let (mut ui, mut shell, mut view) = setup(1280, 800);
    let many: Vec<(&str, u32, bool, bool, bool)> =
        (0..40).map(|_| ("Cube", 0, false, false, false)).collect();
    let data = rows(&many);
    ui.begin_frame();
    view.draw(&mut ui, &data);
    let last = view.row(view.row_count() - 1).unwrap();
    assert!(ui.is_visible(last));

    ui.resize(1280, 200);
    shell.relayout(&mut ui);
    view.relayout(&mut ui, shell.layout().sidebar(SidebarSide::Left));
    ui.begin_frame();
    view.draw(&mut ui, &data);
    let capacity = TreeView::capacity(shell.layout().sidebar(SidebarSide::Left));
    assert!(capacity < view.row_count());
    assert!(!ui.is_visible(view.row(capacity).unwrap()));
}

#[test]
fn only_rows_with_children_show_a_toggle() {
    let (mut ui, _shell, mut view) = setup(1280, 800);
    let data = rows(&[
        ("Cube", 0, false, true, false),
        ("Sphere", 1, false, false, false),
    ]);
    ui.begin_frame();
    view.draw(&mut ui, &data);

    assert!(ui.is_visible(view.toggle(0).unwrap()));
    assert!(!ui.is_visible(view.toggle(1).unwrap()));

    let row = ui.bounds(view.row(0).unwrap()).unwrap();
    let toggle = ui.bounds(view.toggle(0).unwrap()).unwrap();
    assert_eq!(toggle.x, row.x + PADDING, "箭头落在行的缩进位置上");
    assert!(toggle.y >= row.y && toggle.y + toggle.height <= row.y + row.height);
}

#[test]
fn clicking_the_toggle_reports_a_toggle_without_selecting_the_row() {
    let (mut ui, _shell, mut view) = setup(1280, 800);
    let data = rows(&[
        ("Cube", 0, false, true, false),
        ("Sphere", 1, false, false, false),
    ]);
    ui.begin_frame();
    view.draw(&mut ui, &data);

    let toggle = ui.bounds(view.toggle(0).unwrap()).unwrap();
    let position = [
        (toggle.x + toggle.width * 0.5) as f64,
        (toggle.y + toggle.height * 0.5) as f64,
    ];
    assert!(ui.pointer_event(position, click()));
    assert_eq!(view.take_toggle_events(&mut ui), [(0, click())]);
    assert!(view.take_row_events(&mut ui).is_empty());
}

#[test]
fn hovering_a_row_draws_the_hover_background() {
    let (mut ui, _shell, mut view) = setup(1280, 800);
    let data = rows(&[
        ("Cube", 0, false, true, false),
        ("Sphere", 1, false, false, false),
    ]);
    let second = ui.bounds(view.row(1).unwrap()).unwrap();
    ui.begin_frame();
    view.draw(&mut ui, &data);
    let position = [(second.x + 40.0) as f64, (second.y + 6.0) as f64];
    ui.pointer_event(position, crate::Event::PointerMoved);
    ui.begin_frame();
    view.draw(&mut ui, &data);
    assert!(
        ui.vertices()
            .iter()
            .any(|vertex| vertex.color == COLOR_ROW_HOVER)
    );

    let outside = [second.x as f64 + 40.0, (second.y + ROW_HEIGHT * 6.0) as f64];
    ui.pointer_event(outside, crate::Event::PointerMoved);
    ui.begin_frame();
    view.draw(&mut ui, &data);
    assert!(
        !ui.vertices()
            .iter()
            .any(|vertex| vertex.color == COLOR_ROW_HOVER)
    );
}

#[test]
fn parent_rows_draw_a_chevron_pointing_down_when_open_and_right_when_folded() {
    let (mut ui, _shell, mut view) = setup(1280, 800);
    ui.begin_frame();
    view.draw(&mut ui, &rows(&[("Cube", 0, false, true, false)]));
    let open_width = chevron_width(ui.vertices(), COLOR_CHEVRON);

    let row = ui.bounds(view.row(0).unwrap()).unwrap();
    let toggle = ui.bounds(view.toggle(0).unwrap()).unwrap();
    for (x, y) in chevron_points(ui.vertices()) {
        assert!(
            x >= toggle.x - 0.01
                && x <= toggle.x + toggle.width + 0.01
                && y >= toggle.y - 0.01
                && y <= toggle.y + toggle.height + 0.01,
            "箭头画在行首箭头区域内（{x}, {y}），而不是行的左上角"
        );
    }
    assert!(toggle.x > row.x, "箭头区域按缩进位于行内，而不是行原点");

    let (mut folded_ui, _shell, mut folded_view) = setup(1280, 800);
    folded_ui.begin_frame();
    folded_view.draw(&mut folded_ui, &rows(&[("Cube", 0, false, true, true)]));
    let folded_width = chevron_width(folded_ui.vertices(), COLOR_CHEVRON);

    assert!(
        open_width > folded_width,
        "展开的箭头朝下，横向更宽（{open_width} > {folded_width}）"
    );
}

/// 把箭头的顶点换算成 1280×800 窗口下的逻辑坐标。
fn chevron_points(vertices: &[Vertex]) -> Vec<(f32, f32)> {
    vertices
        .iter()
        .filter(|vertex| vertex.color == COLOR_CHEVRON)
        .map(|vertex| {
            (
                (vertex.position[0] + 1.0) * 640.0,
                (1.0 - vertex.position[1]) * 400.0,
            )
        })
        .collect()
}

fn chevron_width(vertices: &[Vertex], color: [f32; 4]) -> f32 {
    let xs: Vec<f32> = vertices
        .iter()
        .filter(|vertex| vertex.color == color)
        .map(|vertex| vertex.position[0])
        .collect();
    match (
        xs.iter().copied().fold(f32::INFINITY, f32::min),
        xs.iter().copied().fold(f32::NEG_INFINITY, f32::max),
    ) {
        (min, max) if min.is_finite() && max.is_finite() => max - min,
        _ => 0.0,
    }
}
