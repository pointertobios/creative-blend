//! Retained control trees, pointer dispatch, and path-based focus.

use std::mem;

use winit::{
    event::{ElementState, MouseButton},
    keyboard::KeyCode,
};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UiRect {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

impl UiRect {
    pub(crate) fn contains(self, point: [f64; 2]) -> bool {
        point[0] >= self.x as f64
            && point[0] < (self.x + self.width) as f64
            && point[1] >= self.y as f64
            && point[1] < (self.y + self.height) as f64
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ControlId(usize);

impl ControlId {
    pub const INVALID: Self = Self(usize::MAX);
}

#[derive(Clone, Debug, PartialEq)]
pub enum UiEvent {
    CursorMoved {
        position: [f64; 2],
    },
    MouseInput {
        button: MouseButton,
        state: ElementState,
    },
    MouseWheel {
        delta: [f32; 2],
    },
    KeyInput {
        key: KeyCode,
        state: ElementState,
    },
    FocusGained,
    FocusLost,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UiAction {
    SetVisible { control: ControlId, visible: bool },
}

type EventHandler = Box<dyn FnMut(ControlId, &UiEvent) -> Vec<UiAction>>;
type FocusHandler = Box<dyn FnMut(ControlId) -> Vec<UiAction>>;

struct Control {
    bounds: Option<UiRect>,
    parent: Option<ControlId>,
    children: Vec<ControlId>,
    visible: bool,
    blocks_events: bool,
    focusable: bool,
    events: Vec<UiEvent>,
    event_handlers: Vec<EventHandler>,
    focus_gained_handlers: Vec<FocusHandler>,
    focus_lost_handlers: Vec<FocusHandler>,
}

impl Control {
    fn new(
        bounds: Option<UiRect>,
        parent: Option<ControlId>,
        blocks_events: bool,
        focusable: bool,
    ) -> Self {
        Self {
            bounds,
            parent,
            children: Vec::new(),
            visible: true,
            blocks_events,
            focusable,
            events: Vec::new(),
            event_handlers: Vec::new(),
            focus_gained_handlers: Vec::new(),
            focus_lost_handlers: Vec::new(),
        }
    }
}

pub struct UiTree {
    controls: Vec<Control>,
    root: ControlId,
    focused_path: Vec<ControlId>,
}

impl Default for UiTree {
    fn default() -> Self {
        Self::new()
    }
}

impl UiTree {
    pub fn new() -> Self {
        let root = ControlId(0);
        Self {
            controls: vec![Control::new(None, None, false, false)],
            root,
            focused_path: Vec::new(),
        }
    }

    pub fn root(&self) -> ControlId {
        self.root
    }

    /// Adds a control beneath `parent`; an invalid parent panics.
    pub fn add_control(
        &mut self,
        parent: ControlId,
        bounds: Option<UiRect>,
        blocks_events: bool,
    ) -> ControlId {
        assert!(
            parent.0 < self.controls.len(),
            "parent control must already exist"
        );
        let id = ControlId(self.controls.len());
        self.controls.push(Control::new(
            bounds,
            Some(parent),
            blocks_events,
            blocks_events,
        ));
        self.controls[parent.0].children.push(id);
        id
    }

    pub fn bounds(&self, id: ControlId) -> Option<UiRect> {
        self.controls.get(id.0).and_then(|control| control.bounds)
    }

    pub fn blocks_events(&self, id: ControlId) -> Option<bool> {
        self.controls.get(id.0).map(|control| control.blocks_events)
    }

    pub fn set_bounds(&mut self, id: ControlId, bounds: Option<UiRect>) -> bool {
        let Some(control) = self.controls.get_mut(id.0) else {
            return false;
        };
        control.bounds = bounds;
        true
    }

    pub fn set_blocks_events(&mut self, id: ControlId, blocks_events: bool) -> bool {
        let Some(control) = self.controls.get_mut(id.0) else {
            return false;
        };
        control.blocks_events = blocks_events;
        if !blocks_events && self.focused_path.contains(&id) {
            self.clear_focus();
        }
        true
    }

    pub fn set_focusable(&mut self, id: ControlId, focusable: bool) -> bool {
        let Some(control) = self.controls.get_mut(id.0) else {
            return false;
        };
        control.focusable = focusable;
        if !focusable && self.focused_path.last() == Some(&id) {
            self.clear_focus();
        }
        true
    }

    pub fn is_visible(&self, id: ControlId) -> bool {
        let mut current = Some(id);
        while let Some(id) = current {
            let Some(control) = self.controls.get(id.0) else {
                return false;
            };
            if !control.visible {
                return false;
            }
            current = control.parent;
        }
        true
    }

    pub fn set_visible(&mut self, id: ControlId, visible: bool) -> bool {
        let Some(control) = self.controls.get_mut(id.0) else {
            return false;
        };
        control.visible = visible;
        if !visible && self.focused_path.contains(&id) {
            self.clear_focus();
        }
        true
    }

    pub fn on_event(
        &mut self,
        id: ControlId,
        handler: impl FnMut(ControlId, &UiEvent) -> Vec<UiAction> + 'static,
    ) -> bool {
        let Some(control) = self.controls.get_mut(id.0) else {
            return false;
        };
        control.event_handlers.push(Box::new(handler));
        true
    }

    pub fn on_focus_gain(
        &mut self,
        id: ControlId,
        handler: impl FnMut(ControlId) -> Vec<UiAction> + 'static,
    ) -> bool {
        let Some(control) = self.controls.get_mut(id.0) else {
            return false;
        };
        control.focus_gained_handlers.push(Box::new(handler));
        true
    }

    pub fn on_focus_lose(
        &mut self,
        id: ControlId,
        handler: impl FnMut(ControlId) -> Vec<UiAction> + 'static,
    ) -> bool {
        let Some(control) = self.controls.get_mut(id.0) else {
            return false;
        };
        control.focus_lost_handlers.push(Box::new(handler));
        true
    }

    pub fn dispatch_pointer(&mut self, position: [f64; 2], event: UiEvent) -> bool {
        let Some(target) = self.hit_test(position) else {
            return false;
        };
        if !self.controls[target.0].blocks_events {
            return false;
        }

        if matches!(
            &event,
            UiEvent::MouseInput {
                state: ElementState::Pressed,
                ..
            } | UiEvent::MouseWheel { .. }
        ) {
            self.focus(target);
        }

        self.controls[target.0].events.push(event.clone());
        let Some(path) = self.path_to(target) else {
            return true;
        };
        for id in path.into_iter().rev() {
            self.invoke_event_handlers(id, &event);
        }
        true
    }

    pub fn dispatch_focused(&mut self, event: UiEvent) -> bool {
        let Some(target) = self.focused_path.last().copied() else {
            return false;
        };
        self.controls[target.0].events.push(event.clone());
        let Some(path) = self.path_to(target) else {
            self.clear_focus();
            return false;
        };
        for id in path.into_iter().rev() {
            self.invoke_event_handlers(id, &event);
        }
        true
    }

    pub fn focus(&mut self, target: ControlId) -> bool {
        let mut current = target;
        loop {
            let Some(control) = self.controls.get(current.0) else {
                return false;
            };
            if control.focusable {
                break;
            }
            let Some(parent) = control.parent else {
                return false;
            };
            current = parent;
        }
        let Some(path) = self.path_to(current) else {
            return false;
        };
        self.change_focus(path);
        true
    }

    pub fn clear_focus(&mut self) {
        self.change_focus(Vec::new());
    }

    pub fn focused_path(&self) -> &[ControlId] {
        &self.focused_path
    }

    pub fn take_events(&mut self, id: ControlId) -> Vec<UiEvent> {
        self.controls
            .get_mut(id.0)
            .map(|control| mem::take(&mut control.events))
            .unwrap_or_default()
    }

    fn hit_test(&self, position: [f64; 2]) -> Option<ControlId> {
        self.hit_test_control(self.root, position)
    }

    fn hit_test_control(&self, id: ControlId, position: [f64; 2]) -> Option<ControlId> {
        let control = self.controls.get(id.0)?;
        if !control.visible {
            return None;
        }
        for child in control.children.iter().rev() {
            if let Some(target) = self.hit_test_control(*child, position) {
                return Some(target);
            }
        }
        control
            .bounds
            .filter(|bounds| bounds.contains(position))
            .map(|_| id)
    }

    fn path_to(&self, id: ControlId) -> Option<Vec<ControlId>> {
        if !self.is_visible(id) {
            return None;
        }
        let mut path = Vec::new();
        let mut current = Some(id);
        while let Some(id) = current {
            let control = self.controls.get(id.0)?;
            path.push(id);
            current = control.parent;
        }
        path.reverse();
        Some(path)
    }

    fn change_focus(&mut self, new_path: Vec<ControlId>) {
        if self.focused_path == new_path {
            return;
        }
        let old_path = mem::replace(&mut self.focused_path, new_path.clone());
        let shared = old_path
            .iter()
            .zip(&new_path)
            .take_while(|(old, new)| old == new)
            .count();

        for id in old_path[shared..].iter().rev().copied() {
            self.invoke_focus_handlers(id, false);
        }
        for id in new_path[shared..].iter().copied() {
            self.invoke_focus_handlers(id, true);
        }
    }

    fn invoke_event_handlers(&mut self, id: ControlId, event: &UiEvent) {
        let mut handlers = mem::take(&mut self.controls[id.0].event_handlers);
        let mut actions = Vec::new();
        for handler in &mut handlers {
            actions.extend(handler(id, event));
        }
        self.controls[id.0].event_handlers = handlers;
        self.apply_actions(actions);
    }

    fn invoke_focus_handlers(&mut self, id: ControlId, gained: bool) {
        let event = if gained {
            UiEvent::FocusGained
        } else {
            UiEvent::FocusLost
        };
        self.invoke_event_handlers(id, &event);

        let handlers = if gained {
            &mut self.controls[id.0].focus_gained_handlers
        } else {
            &mut self.controls[id.0].focus_lost_handlers
        };
        let mut handlers = mem::take(handlers);
        let mut actions = Vec::new();
        for handler in &mut handlers {
            actions.extend(handler(id));
        }
        if gained {
            self.controls[id.0].focus_gained_handlers = handlers;
        } else {
            self.controls[id.0].focus_lost_handlers = handlers;
        }
        self.apply_actions(actions);
    }

    fn apply_actions(&mut self, actions: Vec<UiAction>) {
        for action in actions {
            match action {
                UiAction::SetVisible { control, visible } => {
                    self.set_visible(control, visible);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{cell::Cell, rc::Rc};

    use super::*;

    #[test]
    fn focus_uses_one_path_and_notifies_controls_leaving_it() {
        let mut tree = UiTree::new();
        let scope = tree.add_control(tree.root(), None, false);
        let panel = tree.add_control(scope, None, false);
        let row = tree.add_control(
            panel,
            Some(UiRect {
                x: 10.0,
                y: 10.0,
                width: 20.0,
                height: 20.0,
            }),
            true,
        );
        let outside = tree.add_control(
            tree.root(),
            Some(UiRect {
                x: 50.0,
                y: 10.0,
                width: 20.0,
                height: 20.0,
            }),
            true,
        );
        let lost = Rc::new(Cell::new(false));
        let callback_lost = lost.clone();
        tree.on_focus_lose(scope, move |_| {
            callback_lost.set(true);
            Vec::new()
        });

        assert!(tree.focus(row));
        assert_eq!(tree.focused_path(), [tree.root(), scope, panel, row]);
        assert!(tree.focus(outside));
        assert!(lost.get());
        assert_eq!(tree.focused_path(), [tree.root(), outside]);
    }

    #[test]
    fn pressing_outside_a_focus_scope_dispatches_focus_loss_actions() {
        let mut tree = UiTree::new();
        let scope = tree.add_control(tree.root(), None, false);
        let panel = tree.add_control(
            scope,
            Some(UiRect {
                x: 0.0,
                y: 0.0,
                width: 20.0,
                height: 20.0,
            }),
            true,
        );
        let outside = tree.add_control(
            tree.root(),
            Some(UiRect {
                x: 40.0,
                y: 0.0,
                width: 20.0,
                height: 20.0,
            }),
            true,
        );
        tree.set_visible(panel, false);
        tree.on_focus_lose(scope, move |_| {
            vec![UiAction::SetVisible {
                control: panel,
                visible: false,
            }]
        });
        tree.set_visible(panel, true);
        assert!(tree.focus(panel));

        assert!(tree.dispatch_pointer(
            [45.0, 5.0],
            UiEvent::MouseInput {
                button: MouseButton::Left,
                state: ElementState::Pressed,
            },
        ));
        assert!(!tree.is_visible(panel));
        assert_eq!(tree.focused_path(), [tree.root(), outside]);
        assert_eq!(
            tree.take_events(outside),
            [UiEvent::MouseInput {
                button: MouseButton::Left,
                state: ElementState::Pressed,
            }]
        );
    }
}
