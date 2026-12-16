use winit::{
    event::{ElementState, MouseButton},
    keyboard::{KeyCode, ModifiersState},
};

use super::*;
use crate::render::{RenderFrame, RenderPipeline};

struct RecordingPipeline;

impl RenderPipeline for RecordingPipeline {
    fn render(&mut self, _frame: &mut RenderFrame<'_>, _region: [u32; 4]) {}
}

fn click() -> Event {
    Event::PointerButton {
        button: MouseButton::Left,
        state: ElementState::Pressed,
    }
}

#[test]
fn disabled_ui_ignores_input_and_clears_focus() {
    let mut ui = Ui::new(400, 300);
    let control = ui.declare_region(Rect::new(10.0, 10.0, 40.0, 40.0), true);
    assert!(ui.pointer_event([20.0, 20.0], click()));
    assert_eq!(ui.focused_path().last(), Some(&control));
    assert_eq!(ui.take_events(control), [click()]);

    assert!(ui.pointer_event([20.0, 20.0], click()));
    ui.set_enabled(false);
    assert!(!ui.is_enabled());
    assert!(ui.focused_path().is_empty());
    assert!(ui.take_events(control).is_empty());
    assert!(!ui.pointer_event([20.0, 20.0], click()));
    assert!(ui.take_events(control).is_empty());
    assert!(!ui.key_event(KeyCode::Tab, ElementState::Pressed, ModifiersState::empty()));

    ui.set_enabled(true);
    assert!(ui.is_enabled());
    assert!(ui.pointer_event([20.0, 20.0], click()));
    assert_eq!(ui.focused_path().last(), Some(&control));
}

#[test]
fn disabled_ui_keeps_drawing_with_reduced_alpha() {
    let mut ui = Ui::new(100, 100);
    let control = ui.declare_region(Rect::new(0.0, 0.0, 50.0, 50.0), false);
    let paint = |ui: &mut Ui| {
        ui.begin_frame();
        ui.paint(control, |painter| {
            painter.rect(Rect::from_size(50.0, 50.0), [1.0, 1.0, 1.0, 1.0]);
        });
    };

    paint(&mut ui);
    assert_eq!(ui.vertices()[0].color[3], 1.0);

    ui.set_enabled(false);
    paint(&mut ui);
    assert!(!ui.vertices().is_empty(), "禁用后仍然绘制，只改变外观");
    let fade = DISABLED_OPACITY.sqrt();
    assert!((ui.vertices()[0].color[0] - fade).abs() < 1e-6);
    assert!((ui.vertices()[0].color[3] - fade).abs() < 1e-6);

    ui.set_enabled(true);
    paint(&mut ui);
    assert_eq!(ui.vertices()[0].color[3], 1.0);
}

#[test]
fn painter_constructed_ui_adopts_the_painter_viewport_and_scale() {
    let ui = Ui::with_painter(Painter::new(640, 480, 1.5));

    assert_eq!([ui.width, ui.height], [640, 480]);
    assert_eq!(ui.scale_factor(), 1.5);
}

#[test]
fn painting_is_clipped_to_the_control_rect() {
    let mut ui = Ui::new(100, 100);
    let control = ui.declare_region(Rect::new(10.0, 20.0, 30.0, 40.0), false);

    ui.begin_frame();
    ui.paint(control, |painter| {
        painter.rect(Rect::new(-40.0, -40.0, 200.0, 200.0), [1.0; 4]);
    });

    let vertices = ui.vertices();
    assert_eq!(vertices.len(), 6, "裁剪后的矩形仍由两个三角形组成");
    let bounds = vertices.iter().fold(
        [
            f32::INFINITY,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
        ],
        |[left, top, right, bottom], vertex| {
            let x = (vertex.position[0] + 1.0) * 50.0;
            let y = (1.0 - vertex.position[1]) * 50.0;
            [left.min(x), top.min(y), right.max(x), bottom.max(y)]
        },
    );
    for (actual, expected) in bounds.into_iter().zip([10.0, 20.0, 40.0, 60.0]) {
        assert!(
            (actual - expected).abs() < 1.0e-3,
            "裁剪后边界 {bounds:?} 与控件矩形不符"
        );
    }
}

#[test]
fn partially_visible_triangles_are_clipped_to_the_control_rect() {
    let mut ui = Ui::new(100, 100);
    let control = ui.declare_region(Rect::new(0.0, 0.0, 10.0, 10.0), false);

    ui.begin_frame();
    ui.paint(control, |painter| {
        painter.triangle([-20.0, 5.0], [20.0, 5.0], [5.0, -20.0], [1.0; 4]);
    });

    assert!(!ui.vertices().is_empty());
    for vertex in ui.vertices() {
        let x = (vertex.position[0] + 1.0) * 50.0;
        let y = (1.0 - vertex.position[1]) * 50.0;
        assert!(
            (-1.0e-4..=10.0 + 1.0e-4).contains(&x),
            "顶点 x={x} 超出控件矩形"
        );
        assert!(
            (-1.0e-4..=10.0 + 1.0e-4).contains(&y),
            "顶点 y={y} 超出控件矩形"
        );
    }
}

#[test]
fn primitives_outside_the_control_rect_are_dropped() {
    let mut ui = Ui::new(100, 100);
    let control = ui.declare_region(Rect::new(50.0, 50.0, 10.0, 10.0), false);

    ui.begin_frame();
    ui.paint(control, |painter| {
        painter.rect(Rect::new(100.0, 100.0, 20.0, 20.0), [1.0; 4]);
        painter.triangle([-30.0, -30.0], [-10.0, -30.0], [-20.0, -10.0], [1.0; 4]);
        painter.line([-40.0, -40.0], [-20.0, -20.0], 2.0, [1.0; 4]);
    });

    assert!(ui.vertices().is_empty());
}

#[test]
fn render_controls_are_visited_in_tree_order_with_clipped_physical_regions() {
    let mut ui = Ui::with_scale_factor(200, 100, 2.0);
    let first =
        ui.declare_render_control(Rect::new(10.0, 5.0, 20.0, 10.0), false, RecordingPipeline);
    let parent = ui.declare_region(Rect::new(0.0, 0.0, 100.0, 50.0), false);
    let child = ui.declare_child_render_control(
        parent,
        Rect::new(5.0, 6.0, 10.0, 10.0),
        false,
        RecordingPipeline,
    );
    let hidden =
        ui.declare_render_control(Rect::new(40.0, 5.0, 20.0, 10.0), false, RecordingPipeline);
    let clipped =
        ui.declare_render_control(Rect::new(90.0, 40.0, 20.0, 20.0), false, RecordingPipeline);
    assert_eq!(ui.control_type(first), Some(ControlType::Render));
    assert_eq!(ui.control_type(child), Some(ControlType::Render));
    assert_eq!(ui.control_type(parent), Some(ControlType::Generic));
    assert_eq!(ui.control_type(hidden), Some(ControlType::Render));
    ui.set_visible(hidden, false);

    let draw_list = ui.build_draw_list();
    let slots: Vec<(ControlId, usize, [u32; 4])> = draw_list
        .render_slots
        .iter()
        .map(|slot| (slot.control, slot.vertex_end, slot.region))
        .collect();

    assert_eq!(
        slots,
        vec![
            (first, 0, [20, 10, 40, 20]),
            (child, 0, [10, 12, 20, 20]),
            (clipped, 0, [180, 80, 20, 20]),
        ],
        "只访问可见控件，先序访问父子，并按缩放因子裁剪到目标范围"
    );
}

#[test]
fn draw_list_follows_control_tree_order_instead_of_paint_call_order() {
    let mut ui = Ui::new(100, 100);
    let back = ui.declare_region(Rect::new(0.0, 0.0, 40.0, 40.0), false);
    let render =
        ui.declare_render_control(Rect::new(10.0, 10.0, 20.0, 20.0), false, RecordingPipeline);
    let front = ui.declare_region(Rect::new(20.0, 20.0, 40.0, 40.0), false);

    ui.begin_frame();
    ui.paint(front, |painter| {
        painter.rect(Rect::from_size(40.0, 40.0), [0.0, 0.0, 1.0, 1.0]);
    });
    ui.paint(back, |painter| {
        painter.rect(Rect::from_size(40.0, 40.0), [0.0, 1.0, 0.0, 1.0]);
    });

    let draw_list = ui.build_draw_list();
    assert_eq!(draw_list.vertices.len(), 12);
    assert_eq!(draw_list.vertices[0].color, [0.0, 1.0, 0.0, 1.0]);
    assert_eq!(draw_list.vertices[6].color, [0.0, 0.0, 1.0, 1.0]);
    assert_eq!(draw_list.render_slots.len(), 1);
    assert_eq!(draw_list.render_slots[0].control, render);
    assert_eq!(
        draw_list.render_slots[0].vertex_end, 6,
        "Render 控件位于先序中它之前的控件与之后控件之间"
    );
}

#[test]
fn hiding_a_parent_removes_its_render_descendant_from_the_draw_list() {
    let mut ui = Ui::new(100, 100);
    let parent = ui.declare_region(Rect::new(0.0, 0.0, 100.0, 100.0), false);
    let child = ui.declare_child_render_control(
        parent,
        Rect::new(10.0, 10.0, 20.0, 20.0),
        false,
        RecordingPipeline,
    );
    assert_eq!(ui.build_draw_list().render_slots.len(), 1);

    ui.set_visible(parent, false);
    assert!(
        ui.build_draw_list()
            .render_slots
            .iter()
            .all(|slot| slot.control != child)
    );
}
