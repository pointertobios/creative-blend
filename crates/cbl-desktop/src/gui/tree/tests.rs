use super::*;
use winit::event::{ElementState, MouseButton};

fn sidebar(layer: &GuiLayer) -> GuiRect {
    layer.shell().sidebar(SidebarSide::Left)
}

fn build_rows<'a>(names: &'a [(&'a str, u32, bool)]) -> Vec<EntityTreeRow<'a>> {
    names
        .iter()
        .map(|(name, depth, selected)| EntityTreeRow {
            name,
            depth: *depth,
            selected: *selected,
        })
        .collect()
}

#[test]
fn rows_start_below_the_header_and_stack_by_row_height() {
    let layer = GuiLayer::new(1280, 800);
    let sidebar = sidebar(&layer);

    assert_eq!(header_rect(sidebar).height, TREE_HEADER_HEIGHT);
    assert_eq!(row_rect(sidebar, 0).y, sidebar.y + TREE_HEADER_HEIGHT);
    assert_eq!(
        row_rect(sidebar, 1).y,
        sidebar.y + TREE_HEADER_HEIGHT + TREE_ROW_HEIGHT
    );
    assert_eq!(row_rect(sidebar, 3).width, sidebar.width);
    assert_eq!(visible_row_count(sidebar), 34);
}

#[test]
fn tree_rows_block_clicks_and_report_their_row_index() {
    let mut layer = GuiLayer::new(1280, 800);
    let rows = build_rows(&[("Cube", 0, true), ("Sphere", 1, false)]);
    layer.begin_frame();
    layer.draw_entity_tree(&rows);

    let second = layer.control_rect(layer.entity_tree_rows[1]);
    let position = [(second.x + 4.0) as f64, (second.y + 4.0) as f64];
    let click = GuiInputEvent::MouseInput {
        button: MouseButton::Left,
        state: ElementState::Pressed,
    };
    assert!(layer.route_event(position, click.clone()));
    assert_eq!(layer.take_entity_tree_events(), [(1, click.clone())]);

    let unused = layer.control_rect(layer.entity_tree_rows[2]);
    let unused_position = [(unused.x + 4.0) as f64, (unused.y + 4.0) as f64];
    assert!(
        layer.route_event(unused_position, click.clone()),
        "未使用的行不显示，点击落到侧栏面板上"
    );
    assert!(layer.take_entity_tree_events().is_empty());
}

#[test]
fn selected_rows_are_highlighted_while_others_draw_only_text() {
    let mut layer = GuiLayer::new(1280, 800);
    let rows = build_rows(&[("Cube", 0, true), ("Sphere", 1, false)]);
    layer.begin_frame();
    layer.draw_entity_tree(&rows);

    assert!(
        layer
            .vertices
            .iter()
            .any(|vertex| vertex.color == COLOR_ROW_SELECTED),
        "选中行画出选中底色"
    );
    assert!(
        layer
            .vertices
            .iter()
            .any(|vertex| vertex.color == COLOR_SELECTED_BAR),
        "选中行画出左侧强调条"
    );
    let selected_vertices = layer.vertices.len();

    let mut unselected = GuiLayer::new(1280, 800);
    unselected.begin_frame();
    let unselected_rows = build_rows(&[("Cube", 0, false), ("Sphere", 1, false)]);
    unselected.draw_entity_tree(&unselected_rows);
    assert!(
        !unselected
            .vertices
            .iter()
            .any(|vertex| vertex.color == COLOR_ROW_SELECTED)
    );
    assert!(!unselected.vertices.is_empty(), "未选中的行仍绘制名称文字");
    assert!(
        selected_vertices > unselected.vertices.len(),
        "选中行比未选中行多出底色与强调条"
    );
}

#[test]
fn a_shorter_tree_hides_the_rows_below_it() {
    let mut layer = GuiLayer::new(1280, 800);
    let rows = build_rows(&[("Cube", 0, false), ("Sphere", 1, false)]);
    layer.begin_frame();
    layer.draw_entity_tree(&rows);
    assert!(layer.ui.is_visible(layer.entity_tree_rows[1]));

    layer.set_entity_tree_rows(1);
    assert!(!layer.ui.is_visible(layer.entity_tree_rows[1]));
}

#[test]
fn shrinking_the_window_hides_rows_below_the_new_capacity() {
    let mut layer = GuiLayer::new(1280, 800);
    let many: Vec<(&str, u32, bool)> = (0..40).map(|_| ("Cube", 0, false)).collect();
    let rows = build_rows(&many);
    layer.begin_frame();
    layer.draw_entity_tree(&rows);
    let last = *layer.entity_tree_rows.last().unwrap();
    assert!(layer.ui.is_visible(last));

    layer.resize(1280, 200);
    layer.begin_frame();
    layer.draw_entity_tree(&rows);
    let capacity = visible_row_count(layer.shell().sidebar(SidebarSide::Left));
    assert!(capacity < layer.entity_tree_rows.len());
    let below = layer.entity_tree_rows[capacity];
    assert!(!layer.ui.is_visible(below));
}
