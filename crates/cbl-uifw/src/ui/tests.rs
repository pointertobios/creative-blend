use winit::{
    event::{ElementState, MouseButton},
    keyboard::{KeyCode, ModifiersState},
};

use super::*;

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
