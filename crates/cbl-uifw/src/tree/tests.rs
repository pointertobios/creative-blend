use std::cell::{Cell, RefCell};
use std::rc::Rc;

use winit::event::MouseButton;

use super::*;

fn rect(x: f32, y: f32, width: f32, height: f32) -> Rect {
    Rect::new(x, y, width, height)
}

fn click() -> Event {
    Event::PointerButton {
        button: MouseButton::Left,
        state: ElementState::Pressed,
    }
}

#[test]
fn focus_uses_one_path_and_notifies_controls_leaving_it() {
    let mut tree = Tree::new();
    let scope = tree.add_control(tree.root(), None, false);
    let panel = tree.add_control(scope, None, false);
    let row = tree.add_control(panel, Some(rect(10.0, 10.0, 20.0, 20.0)), true);
    let outside = tree.add_control(tree.root(), Some(rect(50.0, 10.0, 20.0, 20.0)), true);
    let lost = Rc::new(Cell::new(false));
    let callback_lost = lost.clone();
    tree.on_focus_lose(scope, move |_| {
        callback_lost.set(true);
        Response::none()
    });

    assert!(tree.focus(row));
    assert_eq!(tree.focused_path(), [tree.root(), scope, panel, row]);
    assert!(tree.focus(outside));
    assert!(lost.get());
    assert_eq!(tree.focused_path(), [tree.root(), outside]);
}

#[test]
fn pressing_outside_a_focus_scope_dispatches_focus_loss_actions() {
    let mut tree = Tree::new();
    let scope = tree.add_control(tree.root(), None, false);
    let panel = tree.add_control(scope, Some(rect(0.0, 0.0, 20.0, 20.0)), true);
    let outside = tree.add_control(tree.root(), Some(rect(40.0, 0.0, 20.0, 20.0)), true);
    tree.set_visible(panel, false);
    tree.on_focus_lose(scope, move |_| {
        Response::actions([Action::SetVisible {
            control: panel,
            visible: false,
        }])
    });
    tree.set_visible(panel, true);
    assert!(tree.focus(panel));

    assert!(tree.dispatch_pointer([45.0, 5.0], click()));
    assert!(!tree.is_visible(panel));
    assert_eq!(tree.focused_path(), [tree.root(), outside]);
    assert_eq!(tree.take_events(outside), [click()]);
}

#[test]
fn handlers_see_capture_before_bubble_from_target_outwards() {
    let mut tree = Tree::new();
    let outer = tree.add_control(tree.root(), Some(rect(0.0, 0.0, 100.0, 100.0)), true);
    let inner = tree.add_control(outer, Some(rect(10.0, 10.0, 20.0, 20.0)), true);
    let order = Rc::new(RefCell::new(Vec::new()));

    // 先把指针移入控件，避免 PointerEnter 混入传播顺序断言。
    assert!(tree.dispatch_pointer([15.0, 15.0], Event::PointerMoved));

    let log = order.clone();
    tree.on_capture_event(outer, move |_, event| {
        if matches!(event, Event::PointerButton { .. }) {
            log.borrow_mut().push("outer capture");
        }
        Response::none()
    });
    let log = order.clone();
    tree.on_event(outer, move |_, event| {
        if matches!(event, Event::PointerButton { .. }) {
            log.borrow_mut().push("outer bubble");
        }
        Response::none()
    });
    let log = order.clone();
    tree.on_capture_event(inner, move |_, event| {
        if matches!(event, Event::PointerButton { .. }) {
            log.borrow_mut().push("inner capture");
        }
        Response::none()
    });
    let log = order.clone();
    tree.on_event(inner, move |_, event| {
        if matches!(event, Event::PointerButton { .. }) {
            log.borrow_mut().push("inner bubble");
        }
        Response::none()
    });

    assert!(tree.dispatch_pointer([15.0, 15.0], click()));
    assert_eq!(
        *order.borrow(),
        [
            "outer capture",
            "inner capture",
            "inner bubble",
            "outer bubble"
        ]
    );
}

#[test]
fn stopping_propagation_keeps_ancestors_from_receiving_the_event() {
    let mut tree = Tree::new();
    let outer = tree.add_control(tree.root(), Some(rect(0.0, 0.0, 100.0, 100.0)), true);
    let inner = tree.add_control(outer, Some(rect(10.0, 10.0, 20.0, 20.0)), true);
    let reached_outer = Rc::new(Cell::new(false));

    assert!(tree.dispatch_pointer([15.0, 15.0], Event::PointerMoved));
    tree.on_event(inner, move |_, event| {
        if matches!(event, Event::PointerButton { .. }) {
            Response::stop()
        } else {
            Response::none()
        }
    });
    let reached = reached_outer.clone();
    tree.on_event(outer, move |_, event| {
        if matches!(event, Event::PointerButton { .. }) {
            reached.set(true);
        }
        Response::none()
    });

    assert!(tree.dispatch_pointer([15.0, 15.0], click()));
    assert!(!reached_outer.get());
}

#[test]
fn captured_pointer_receives_events_outside_its_bounds_until_release() {
    let mut tree = Tree::new();
    let slider = tree.add_control(tree.root(), Some(rect(10.0, 10.0, 50.0, 20.0)), true);
    assert!(tree.capture_pointer(Some(slider)));

    let moved = Event::PointerMoved;
    assert!(tree.dispatch_pointer([500.0, 500.0], moved));
    assert_eq!(tree.take_events(slider), [moved]);
    assert!(tree.dispatch_pointer(
        [500.0, 500.0],
        Event::PointerButton {
            button: MouseButton::Left,
            state: ElementState::Released,
        },
    ));
    assert_eq!(tree.pointer_capture(), None);
    assert!(!tree.dispatch_pointer([500.0, 500.0], Event::PointerMoved));
}

#[test]
fn hover_enters_and_leaves_each_control_once() {
    let mut tree = Tree::new();
    let panel = tree.add_control(tree.root(), Some(rect(0.0, 0.0, 100.0, 100.0)), true);
    let row = tree.add_control(panel, Some(rect(10.0, 10.0, 20.0, 20.0)), true);
    let events = Rc::new(RefCell::new(Vec::new()));

    let log = events.clone();
    tree.on_event(row, move |_, event| {
        if matches!(event, Event::PointerEnter | Event::PointerLeave) {
            log.borrow_mut().push(*event);
        }
        Response::none()
    });

    assert!(tree.dispatch_pointer([15.0, 15.0], Event::PointerMoved));
    assert!(tree.dispatch_pointer([16.0, 16.0], Event::PointerMoved));
    assert!(tree.dispatch_pointer([80.0, 80.0], Event::PointerMoved));

    assert_eq!(*events.borrow(), [Event::PointerEnter, Event::PointerLeave]);
    assert!(tree.is_hovered(panel));
    assert!(!tree.is_hovered(row));
}

#[test]
fn tab_moves_focus_through_focusable_controls_and_wraps() {
    let mut tree = Tree::new();
    let first = tree.add_control(tree.root(), Some(rect(0.0, 0.0, 10.0, 10.0)), true);
    let hidden = tree.add_control(tree.root(), Some(rect(10.0, 0.0, 10.0, 10.0)), true);
    let disabled = tree.add_control(tree.root(), Some(rect(20.0, 0.0, 10.0, 10.0)), true);
    let last = tree.add_control(tree.root(), Some(rect(30.0, 0.0, 10.0, 10.0)), true);
    tree.set_visible(hidden, false);
    tree.set_enabled(disabled, false);

    assert!(tree.focus_next());
    assert_eq!(tree.focused(), Some(first));
    assert!(tree.focus_next());
    assert_eq!(tree.focused(), Some(last));
    assert!(tree.focus_next());
    assert_eq!(tree.focused(), Some(first));
    assert!(tree.focus_previous());
    assert_eq!(tree.focused(), Some(last));
}

#[test]
fn tab_and_shift_tab_are_dispatched_as_focus_navigation() {
    let mut tree = Tree::new();
    let first = tree.add_control(tree.root(), Some(rect(0.0, 0.0, 10.0, 10.0)), true);
    let second = tree.add_control(tree.root(), Some(rect(10.0, 0.0, 10.0, 10.0)), true);

    assert!(tree.dispatch_key(KeyCode::Tab, ElementState::Pressed, ModifiersState::empty()));
    assert_eq!(tree.focused(), Some(first));
    assert!(tree.dispatch_key(KeyCode::Tab, ElementState::Pressed, ModifiersState::empty()));
    assert_eq!(tree.focused(), Some(second));
    assert!(tree.dispatch_key(KeyCode::Tab, ElementState::Pressed, ModifiersState::SHIFT));
    assert_eq!(tree.focused(), Some(first));
}

#[test]
fn hidden_or_disabled_controls_drop_focus_and_pointer_capture() {
    let mut tree = Tree::new();
    let control = tree.add_control(tree.root(), Some(rect(0.0, 0.0, 10.0, 10.0)), true);
    assert!(tree.focus(control));
    assert!(tree.capture_pointer(Some(control)));
    tree.set_enabled(control, false);
    assert!(tree.focused_path().is_empty());
    assert_eq!(tree.pointer_capture(), None);

    tree.set_enabled(control, true);
    assert!(tree.focus(control));
    tree.set_visible(control, false);
    assert!(tree.focused_path().is_empty());
}

#[test]
fn removed_controls_stop_receiving_events_and_reuse_their_slot() {
    let mut tree = Tree::new();
    let parent = tree.add_control(tree.root(), Some(rect(0.0, 0.0, 100.0, 100.0)), true);
    let child = tree.add_control(parent, Some(rect(10.0, 10.0, 20.0, 20.0)), true);
    assert!(tree.focus(child));
    assert!(tree.remove_control(child));
    assert!(tree.focused_path().is_empty());
    assert!(tree.dispatch_pointer([15.0, 15.0], click()));
    assert!(tree.take_events(child).is_empty());
    assert_eq!(tree.children(parent), []);

    let reused = tree.add_control(parent, Some(rect(20.0, 20.0, 10.0, 10.0)), true);
    assert_eq!(reused.index(), child.index());
}

#[test]
fn non_blocking_controls_never_receive_pointer_events() {
    let mut tree = Tree::new();
    let control = tree.add_control(tree.root(), Some(rect(0.0, 0.0, 10.0, 10.0)), false);
    assert!(!tree.dispatch_pointer([5.0, 5.0], click()));
    assert!(tree.take_events(control).is_empty());
}

#[test]
fn pressing_a_non_blocking_area_clears_focus() {
    let mut tree = Tree::new();
    let row = tree.add_control(tree.root(), Some(rect(0.0, 0.0, 20.0, 20.0)), true);
    let viewport = tree.add_control(tree.root(), Some(rect(20.0, 0.0, 20.0, 20.0)), false);

    assert!(tree.focus(row));
    assert!(!tree.dispatch_pointer([25.0, 5.0], click()));
    assert!(tree.focused_path().is_empty());
    assert!(tree.take_events(viewport).is_empty());

    assert!(tree.focus(row));
    assert!(!tree.dispatch_pointer([200.0, 200.0], click()));
    assert!(tree.focused_path().is_empty());
}

#[test]
fn hiding_or_disabling_a_subtree_keeps_unrelated_hover() {
    let mut tree = Tree::new();
    let menu = tree.add_control(tree.root(), Some(rect(0.0, 0.0, 40.0, 20.0)), true);
    let panel = tree.add_control(tree.root(), Some(rect(0.0, 20.0, 40.0, 40.0)), true);
    let row = tree.add_control(panel, Some(rect(0.0, 20.0, 40.0, 10.0)), true);

    assert!(tree.dispatch_pointer([5.0, 5.0], Event::PointerMoved));
    assert!(tree.is_hovered(menu));

    assert!(tree.set_visible(row, false));
    assert!(tree.is_hovered(menu), "隐藏其他子树不应清除悬停");
    assert!(tree.set_enabled(panel, false));
    assert!(tree.is_hovered(menu), "禁用其他子树不应清除悬停");

    assert!(tree.set_visible(menu, false));
    assert!(!tree.is_hovered(menu));
}
