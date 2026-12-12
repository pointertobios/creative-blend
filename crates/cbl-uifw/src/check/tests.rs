use winit::{
    event::{ElementState, MouseButton},
    keyboard::{KeyCode, ModifiersState},
};

use super::*;

fn icon(size: u32) -> Icon {
    Icon::from_svg(format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{size}\" height=\"{size}\"><rect width=\"{size}\" height=\"{size}\" fill=\"#ffffff\"/></svg>"
    ))
}

fn specs() -> Vec<CheckButtonSpec> {
    vec![
        CheckButtonSpec::icon(icon(8)),
        CheckButtonSpec::label("B"),
        CheckButtonSpec::icon_and_label(icon(8), "C"),
    ]
}

fn group(ui: &mut Ui, exclusive: bool) -> (ControlId, CheckGroup) {
    let parent = ui.declare_region(Rect::new(0.0, 0.0, 200.0, 40.0), true);
    let mut group = CheckGroup::new(ui, parent, specs(), exclusive);
    group.layout_centered(ui, Rect::new(0.0, 0.0, 200.0, 40.0), 24.0, 24.0, 4.0);
    (parent, group)
}

fn press(ui: &mut Ui, position: [f64; 2]) {
    assert!(ui.pointer_event(
        position,
        Event::PointerButton {
            button: MouseButton::Left,
            state: ElementState::Pressed,
        }
    ));
}

fn release(ui: &mut Ui, position: [f64; 2]) {
    assert!(ui.pointer_event(
        position,
        Event::PointerButton {
            button: MouseButton::Left,
            state: ElementState::Released,
        }
    ));
}

fn center(ui: &Ui, control: ControlId) -> [f64; 2] {
    let rect = ui.bounds(control).unwrap();
    [
        (rect.x + rect.width * 0.5) as f64,
        (rect.y + rect.height * 0.5) as f64,
    ]
}

#[test]
fn centered_layout_places_buttons_in_a_row() {
    let mut ui = Ui::new(200, 40);
    let (_, group) = group(&mut ui, true);
    let first = ui.bounds(group.button(0).unwrap()).unwrap();
    let second = ui.bounds(group.button(1).unwrap()).unwrap();
    let third = ui.bounds(group.button(2).unwrap()).unwrap();

    assert_eq!(first, Rect::new(60.0, 8.0, 24.0, 24.0));
    assert_eq!(second.x, first.x + 28.0);
    assert_eq!(third.x, second.x + 28.0);
}

#[test]
fn clicking_a_button_toggles_it_on_release_inside() {
    let mut ui = Ui::new(200, 40);
    let (_, mut group) = group(&mut ui, true);
    group.select(Some(0));
    let button = group.button(1).unwrap();
    let position = center(&ui, button);

    press(&mut ui, position);
    assert!(group.take_events(&mut ui).is_empty());
    release(&mut ui, position);
    assert_eq!(
        group.take_events(&mut ui),
        [CheckEvent::Toggled {
            index: 1,
            checked: true
        }]
    );
    assert_eq!(group.selected(), Some(1));
    assert_eq!(
        group.take_events(&mut ui),
        [],
        "松开状态已经处理完，不会重复触发"
    );
}

#[test]
fn releasing_outside_does_not_activate_the_button() {
    let mut ui = Ui::new(200, 40);
    let (_, mut group) = group(&mut ui, true);
    let button = group.button(0).unwrap();
    let position = center(&ui, button);

    press(&mut ui, position);
    group.take_events(&mut ui);
    release(&mut ui, [1.0, 1.0]);
    assert!(group.take_events(&mut ui).is_empty());
    assert_eq!(group.selected(), None);
}

#[test]
fn exclusive_group_keeps_exactly_one_selection() {
    let mut ui = Ui::new(200, 40);
    let (_, mut group) = group(&mut ui, true);
    group.select(Some(0));

    let button = group.button(2).unwrap();
    let position = center(&ui, button);
    press(&mut ui, position);
    group.take_events(&mut ui);
    release(&mut ui, position);
    assert_eq!(
        group.take_events(&mut ui),
        [CheckEvent::Toggled {
            index: 2,
            checked: true
        }]
    );
    assert_eq!(group.selected(), Some(2));

    press(&mut ui, position);
    group.take_events(&mut ui);
    release(&mut ui, position);
    assert!(
        group.take_events(&mut ui).is_empty(),
        "已选中的按钮不会被取消选中"
    );
    assert_eq!(group.selected(), Some(2));
}

#[test]
fn keyboard_activation_toggles_without_key_repeat() {
    let mut ui = Ui::new(200, 40);
    let (_, mut group) = group(&mut ui, false);
    let button = group.button(0).unwrap();
    assert!(ui.focus(button));

    assert!(ui.key_event(
        KeyCode::Space,
        ElementState::Pressed,
        ModifiersState::empty()
    ));
    assert_eq!(
        group.take_events(&mut ui),
        [CheckEvent::Toggled {
            index: 0,
            checked: true
        }]
    );
    assert!(ui.key_event(
        KeyCode::Space,
        ElementState::Pressed,
        ModifiersState::empty()
    ));
    assert!(
        group.take_events(&mut ui).is_empty(),
        "按住不放产生的重复按下不再切换"
    );
    assert!(ui.key_event(
        KeyCode::Space,
        ElementState::Released,
        ModifiersState::empty()
    ));
    group.take_events(&mut ui);

    assert!(ui.key_event(
        KeyCode::Enter,
        ElementState::Pressed,
        ModifiersState::empty()
    ));
    assert_eq!(
        group.take_events(&mut ui),
        [CheckEvent::Toggled {
            index: 0,
            checked: false
        }]
    );
}

#[test]
fn non_exclusive_group_allows_multiple_selections() {
    let mut ui = Ui::new(200, 40);
    let (_, mut group) = group(&mut ui, false);
    for index in [0, 1] {
        let button = group.button(index).unwrap();
        let position = center(&ui, button);
        press(&mut ui, position);
        group.take_events(&mut ui);
        release(&mut ui, position);
        group.take_events(&mut ui);
    }
    assert!(group.buttons[0].checked());
    assert!(group.buttons[1].checked());
    assert!(!group.buttons[2].checked());
}

#[test]
fn icon_text_and_combined_contents_are_drawn() {
    let mut ui = Ui::new(200, 40);
    let (_, group) = group(&mut ui, false);
    for (index, button) in group.buttons.iter().enumerate() {
        ui.begin_frame();
        button.draw(&mut ui);
        assert!(!ui.vertices().is_empty(), "按钮 {index} 没有绘制内容");
    }

    let button = group.button(2).unwrap();
    let rect = ui.bounds(button).unwrap();
    ui.begin_frame();
    group.buttons[2].draw(&mut ui);
    let left = ui
        .vertices()
        .iter()
        .map(|vertex| vertex.position[0])
        .fold(f32::INFINITY, f32::min);
    let right = ui
        .vertices()
        .iter()
        .map(|vertex| vertex.position[0])
        .fold(f32::NEG_INFINITY, f32::max);
    let left_ndc = 2.0 * rect.x / 200.0 - 1.0;
    let right_ndc = 2.0 * (rect.x + rect.width) / 200.0 - 1.0;
    assert!(left >= left_ndc - 1e-6);
    assert!(right <= right_ndc + 1e-6);
}
