//! 保留式控件树：控件层级、事件传播、指针捕获与焦点。
//!
//! # 控件
//!
//! 每个控件有可选的矩形、可见与启用状态，以及是否阻断事件。阻断事件的控件会接收指针事件，
//! 并让调用方把同一次指针输入交给世界层；未阻断事件的控件只参与绘制。
//!
//! 控件类型分为普通控件与 Render 控件：Render 控件携带宿主提供的 [`RenderPipeline`]；
//! 两类控件地位相同，绘制顺序都由控件树先序决定，Render 管线在控件所在位置执行，
//! 传入控件矩形在目标上的物理像素区域。
//!
//! # 事件传播
//!
//! 指针事件命中指针下最上层的可见控件，然后沿根到目标的路径执行捕获阶段，
//! 再沿目标到根的路径执行冒泡阶段。处理器返回 [`Response::stop`] 可阻止事件继续传播。
//! 按下指针或滚动滚轮会把焦点移到命中控件最近的可用祖先；按下非阻隔控件或空白处
//! 会清除焦点，让菜单等依赖焦点的界面收起。
//!
//! 控件可以捕获指针：捕获期间指针事件不再做命中测试，全部交给被捕获控件，
//! 指针抬起后自动释放。指针进入、离开控件时，控件收到 [`Event::PointerEnter`] 与
//! [`Event::PointerLeave`]；这类事件只发给状态变化的控件本身。
//!
//! # 焦点
//!
//! 焦点始终是一条从根到控件的路径。焦点变化时，路径上失去焦点的控件自深向浅收到
//! [`Event::FocusLost`] 与失去焦点处理器，获得焦点的控件自浅向深收到 [`Event::FocusGained`]
//! 与获得焦点处理器。焦点控件被隐藏、禁用或删除时自动清除焦点。
//! Tab 与 Shift+Tab 在可见、启用且可聚焦的控件之间移动焦点。

use std::mem;

use winit::{
    event::ElementState,
    keyboard::{KeyCode, ModifiersState},
};

use crate::event::Event;
use crate::geometry::Rect;
use crate::render::RenderPipeline;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ControlId(usize);

impl ControlId {
    pub const INVALID: Self = Self(usize::MAX);

    pub fn index(self) -> usize {
        self.0
    }
}

/// 控件类型。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ControlType {
    /// 普通控件，内容由 GUI 图元绘制。
    Generic,
    /// Render 控件，内容由自定义 [`RenderPipeline`] 直接绘制到目标。
    Render,
}

/// 事件处理器请求控件树执行的操作。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    SetVisible { control: ControlId, visible: bool },
    SetFocus { control: ControlId },
    ClearFocus,
    FocusNext,
    FocusPrevious,
    CapturePointer { control: Option<ControlId> },
}

/// 事件处理器的返回值：要执行的操作，以及是否阻止事件继续传播。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Response {
    pub actions: Vec<Action>,
    pub stop: bool,
}

impl Response {
    pub fn none() -> Self {
        Self::default()
    }

    pub fn actions(actions: impl IntoIterator<Item = Action>) -> Self {
        Self {
            actions: actions.into_iter().collect(),
            stop: false,
        }
    }

    pub fn stop() -> Self {
        Self {
            actions: Vec::new(),
            stop: true,
        }
    }

    /// 阻止事件继续传播，同时执行给定的操作。
    pub fn stop_with(actions: impl IntoIterator<Item = Action>) -> Self {
        Self {
            actions: actions.into_iter().collect(),
            stop: true,
        }
    }
}

type EventHandler = Box<dyn FnMut(ControlId, &Event) -> Response>;
type FocusHandler = Box<dyn FnMut(ControlId) -> Response>;

/// 事件是否为按下指针。
fn is_pointer_press(event: &Event) -> bool {
    matches!(
        event,
        Event::PointerButton {
            state: ElementState::Pressed,
            ..
        }
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Capture,
    Bubble,
}

struct Control {
    parent: Option<ControlId>,
    children: Vec<ControlId>,
    bounds: Option<Rect>,
    visible: bool,
    enabled: bool,
    blocks_events: bool,
    focusable: bool,
    control_type: ControlType,
    render_pipeline: Option<Box<dyn RenderPipeline>>,
    events: Vec<Event>,
    capture_handlers: Vec<EventHandler>,
    bubble_handlers: Vec<EventHandler>,
    focus_gained_handlers: Vec<FocusHandler>,
    focus_lost_handlers: Vec<FocusHandler>,
}

impl Control {
    fn new(parent: Option<ControlId>, bounds: Option<Rect>, blocks_events: bool) -> Self {
        Self {
            parent,
            children: Vec::new(),
            bounds,
            visible: true,
            enabled: true,
            blocks_events,
            focusable: blocks_events,
            control_type: ControlType::Generic,
            render_pipeline: None,
            events: Vec::new(),
            capture_handlers: Vec::new(),
            bubble_handlers: Vec::new(),
            focus_gained_handlers: Vec::new(),
            focus_lost_handlers: Vec::new(),
        }
    }
}

pub struct Tree {
    controls: Vec<Option<Control>>,
    free: Vec<usize>,
    root: ControlId,
    focused_path: Vec<ControlId>,
    hovered_path: Vec<ControlId>,
    pointer_capture: Option<ControlId>,
}

impl Default for Tree {
    fn default() -> Self {
        Self::new()
    }
}

impl Tree {
    pub fn new() -> Self {
        let root = ControlId(0);
        Self {
            controls: vec![Some(Control::new(None, None, false))],
            free: Vec::new(),
            root,
            focused_path: Vec::new(),
            hovered_path: Vec::new(),
            pointer_capture: None,
        }
    }

    pub fn root(&self) -> ControlId {
        self.root
    }

    /// 在 `parent` 下新增普通控件；`parent` 不存在或已被删除时 panic。
    ///
    /// 阻断事件的控件默认可聚焦。
    pub fn add_control(
        &mut self,
        parent: ControlId,
        bounds: Option<Rect>,
        blocks_events: bool,
    ) -> ControlId {
        self.insert_control(parent, Control::new(Some(parent), bounds, blocks_events))
    }

    /// 在 `parent` 下新增 Render 控件；`parent` 不存在或已被删除时 panic。
    pub fn add_render_control(
        &mut self,
        parent: ControlId,
        bounds: Option<Rect>,
        blocks_events: bool,
        pipeline: Box<dyn RenderPipeline>,
    ) -> ControlId {
        let mut control = Control::new(Some(parent), bounds, blocks_events);
        control.control_type = ControlType::Render;
        control.render_pipeline = Some(pipeline);
        self.insert_control(parent, control)
    }

    fn insert_control(&mut self, parent: ControlId, control: Control) -> ControlId {
        assert!(self.control(parent).is_some(), "父控件必须已经存在");
        let id = match self.free.pop() {
            Some(index) => {
                self.controls[index] = Some(control);
                ControlId(index)
            }
            None => {
                self.controls.push(Some(control));
                ControlId(self.controls.len() - 1)
            }
        };
        self.control_mut(parent)
            .expect("父控件必须已经存在")
            .children
            .push(id);
        id
    }

    /// 删除控件及其全部后代。根控件不能删除。
    ///
    /// 删除后，落在被删子树上的焦点、悬停与指针捕获一并清除，不会触发焦点处理器。
    pub fn remove_control(&mut self, id: ControlId) -> bool {
        if id == self.root || self.control(id).is_none() {
            return false;
        }
        let mut subtree = Vec::new();
        self.collect_subtree(id, &mut subtree);
        if let Some(parent) = self.control(id).and_then(|control| control.parent)
            && let Some(parent) = self.control_mut(parent)
        {
            parent.children.retain(|child| *child != id);
        }
        for removed in &subtree {
            if let Some(control) = self.controls.get_mut(removed.index())
                && let Some(control) = control.take()
            {
                self.free.push(removed.index());
                drop(control);
            }
        }
        let removed = |id: &ControlId| subtree.contains(id);
        if self.focused_path.iter().any(removed) {
            self.focused_path.clear();
        }
        if self
            .pointer_capture
            .is_some_and(|capture| removed(&capture))
        {
            self.pointer_capture = None;
        }
        self.hovered_path.clear();
        true
    }

    fn collect_subtree(&self, id: ControlId, out: &mut Vec<ControlId>) {
        let Some(control) = self.control(id) else {
            return;
        };
        out.push(id);
        for child in &control.children {
            self.collect_subtree(*child, out);
        }
    }

    pub fn bounds(&self, id: ControlId) -> Option<Rect> {
        self.control(id).and_then(|control| control.bounds)
    }

    pub fn control_type(&self, id: ControlId) -> Option<ControlType> {
        self.control(id).map(|control| control.control_type)
    }

    pub fn set_bounds(&mut self, id: ControlId, bounds: Option<Rect>) -> bool {
        let Some(control) = self.control_mut(id) else {
            return false;
        };
        control.bounds = bounds;
        true
    }

    pub fn blocks_events(&self, id: ControlId) -> Option<bool> {
        self.control(id).map(|control| control.blocks_events)
    }

    pub fn set_blocks_events(&mut self, id: ControlId, blocks_events: bool) -> bool {
        let Some(control) = self.control_mut(id) else {
            return false;
        };
        control.blocks_events = blocks_events;
        if !blocks_events && self.focused_path.contains(&id) {
            self.clear_focus();
        }
        true
    }

    pub fn is_focusable(&self, id: ControlId) -> bool {
        self.control(id).is_some_and(|control| control.focusable)
    }

    pub fn set_focusable(&mut self, id: ControlId, focusable: bool) -> bool {
        let Some(control) = self.control_mut(id) else {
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
            let Some(control) = self.control(id) else {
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
        let Some(control) = self.control_mut(id) else {
            return false;
        };
        if control.visible == visible {
            return true;
        }
        control.visible = visible;
        if !visible {
            if self.focused_path.contains(&id) {
                self.clear_focus();
            }
            if self
                .pointer_capture
                .is_some_and(|capture| self.is_within(capture, id))
            {
                self.pointer_capture = None;
            }
            self.clear_hover_within(id);
        }
        true
    }

    pub fn is_enabled(&self, id: ControlId) -> bool {
        let mut current = Some(id);
        while let Some(id) = current {
            let Some(control) = self.control(id) else {
                return false;
            };
            if !control.enabled {
                return false;
            }
            current = control.parent;
        }
        true
    }

    pub fn set_enabled(&mut self, id: ControlId, enabled: bool) -> bool {
        let Some(control) = self.control_mut(id) else {
            return false;
        };
        if control.enabled == enabled {
            return true;
        }
        control.enabled = enabled;
        if !enabled {
            if self.focused_path.contains(&id) {
                self.clear_focus();
            }
            if self
                .pointer_capture
                .is_some_and(|capture| self.is_within(capture, id))
            {
                self.pointer_capture = None;
            }
            self.clear_hover_within(id);
        }
        true
    }

    pub(crate) fn render_pipeline_mut(
        &mut self,
        id: ControlId,
    ) -> Option<&mut (dyn RenderPipeline + 'static)> {
        let control = self.control_mut(id)?;
        control
            .render_pipeline
            .as_mut()
            .map(|pipeline| pipeline.as_mut())
    }

    pub fn parent(&self, id: ControlId) -> Option<ControlId> {
        self.control(id).and_then(|control| control.parent)
    }

    pub fn children(&self, id: ControlId) -> &[ControlId] {
        self.control(id)
            .map_or(&[], |control| control.children.as_slice())
    }

    /// 注册冒泡阶段的事件处理器。
    pub fn on_event(
        &mut self,
        id: ControlId,
        handler: impl FnMut(ControlId, &Event) -> Response + 'static,
    ) -> bool {
        let Some(control) = self.control_mut(id) else {
            return false;
        };
        control.bubble_handlers.push(Box::new(handler));
        true
    }

    /// 注册捕获阶段的事件处理器。
    pub fn on_capture_event(
        &mut self,
        id: ControlId,
        handler: impl FnMut(ControlId, &Event) -> Response + 'static,
    ) -> bool {
        let Some(control) = self.control_mut(id) else {
            return false;
        };
        control.capture_handlers.push(Box::new(handler));
        true
    }

    pub fn on_focus_gain(
        &mut self,
        id: ControlId,
        handler: impl FnMut(ControlId) -> Response + 'static,
    ) -> bool {
        let Some(control) = self.control_mut(id) else {
            return false;
        };
        control.focus_gained_handlers.push(Box::new(handler));
        true
    }

    pub fn on_focus_lose(
        &mut self,
        id: ControlId,
        handler: impl FnMut(ControlId) -> Response + 'static,
    ) -> bool {
        let Some(control) = self.control_mut(id) else {
            return false;
        };
        control.focus_lost_handlers.push(Box::new(handler));
        true
    }

    /// 把指针事件交给命中的阻隔控件；返回 `true` 表示调用方不得再把该事件交给世界层。
    ///
    /// 命中非阻隔控件或没有命中任何控件时返回 `false`，且不产生事件；按下指针会清除焦点，
    /// 因此点击世界视口等非阻隔区域同样会让菜单等依赖焦点的界面收起。
    /// 指针被捕获时，无论位置都在走捕获控件，返回 `true`。
    pub fn dispatch_pointer(&mut self, position: [f64; 2], event: Event) -> bool {
        self.update_hover(position);
        let target = match self.pointer_capture {
            Some(captured) if self.is_visible(captured) && self.is_enabled(captured) => {
                Some(captured)
            }
            Some(_) => {
                self.pointer_capture = None;
                self.hit_test(position)
            }
            None => self.hit_test(position),
        };
        let Some(target) = target else {
            if is_pointer_press(&event) {
                self.clear_focus();
            }
            return false;
        };
        let blocking = self.pointer_capture.is_some()
            || self
                .control(target)
                .is_some_and(|control| control.blocks_events);
        if !blocking {
            if is_pointer_press(&event) {
                self.clear_focus();
            }
            return false;
        }
        if matches!(
            event,
            Event::PointerButton {
                state: ElementState::Pressed,
                ..
            } | Event::Wheel { .. }
        ) {
            self.focus(target);
        }
        if let Some(control) = self.control_mut(target) {
            control.events.push(event);
        }
        self.dispatch_to(target, &event);
        if matches!(
            event,
            Event::PointerButton {
                state: ElementState::Released,
                ..
            }
        ) {
            self.pointer_capture = None;
        }
        true
    }

    /// 把键盘事件交给焦点控件；返回 `false` 表示没有控件接收事件。
    ///
    /// Tab 与 Shift+Tab 按树的先序在可聚焦控件之间移动焦点。没有可聚焦控件时返回 `false`。
    pub fn dispatch_key(
        &mut self,
        key: KeyCode,
        state: ElementState,
        modifiers: ModifiersState,
    ) -> bool {
        if key == KeyCode::Tab && state == ElementState::Pressed {
            return if modifiers.shift_key() {
                self.focus_previous()
            } else {
                self.focus_next()
            };
        }
        let Some(target) = self.focused_path.last().copied() else {
            return false;
        };
        let event = Event::Key {
            key,
            state,
            modifiers,
        };
        if let Some(control) = self.control_mut(target) {
            control.events.push(event);
        }
        self.dispatch_to(target, &event);
        true
    }

    pub fn focus(&mut self, target: ControlId) -> bool {
        let mut current = target;
        loop {
            let Some(control) = self.control(current) else {
                return false;
            };
            if control.focusable && control.enabled {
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

    pub fn focused(&self) -> Option<ControlId> {
        self.focused_path.last().copied()
    }

    /// 控件是否位于当前焦点路径上。
    pub fn is_focused(&self, id: ControlId) -> bool {
        self.focused_path.contains(&id)
    }

    /// 把焦点移到先序中的下一个可聚焦控件，末尾回绕。
    ///
    /// 没有可聚焦控件时返回 `false`，焦点不变。
    pub fn focus_next(&mut self) -> bool {
        self.focus_step(true)
    }

    /// 把焦点移到先序中的上一个可聚焦控件，开头回绕。
    pub fn focus_previous(&mut self) -> bool {
        self.focus_step(false)
    }

    fn focus_step(&mut self, forward: bool) -> bool {
        let order = self.focus_order();
        if order.is_empty() {
            return false;
        }
        let next = match self
            .focused_path
            .last()
            .and_then(|current| order.iter().position(|id| id == current))
        {
            Some(index) if forward => (index + 1) % order.len(),
            Some(0) if !forward => order.len() - 1,
            Some(index) => index - 1,
            None if forward => 0,
            None => order.len() - 1,
        };
        self.focus(order[next])
    }

    fn focus_order(&self) -> Vec<ControlId> {
        fn walk(tree: &Tree, id: ControlId, out: &mut Vec<ControlId>) {
            let Some(control) = tree.control(id) else {
                return;
            };
            if !control.visible || !control.enabled {
                return;
            }
            if control.focusable {
                out.push(id);
            }
            for child in &control.children {
                walk(tree, *child, out);
            }
        }
        let mut order = Vec::new();
        for child in self.children(self.root) {
            walk(self, *child, &mut order);
        }
        order
    }

    pub fn hovered_path(&self) -> &[ControlId] {
        &self.hovered_path
    }

    pub fn is_hovered(&self, id: ControlId) -> bool {
        self.hovered_path.contains(&id)
    }

    /// 窗口失去焦点或指针离开窗口时清除悬停状态，不派发离开事件。
    pub fn clear_hover(&mut self) {
        self.hovered_path.clear();
    }

    pub fn pointer_capture(&self) -> Option<ControlId> {
        self.pointer_capture
    }

    /// 捕获指针；`None` 释放捕获。捕获不存在或不可见的控件会失败并释放捕获。
    pub fn capture_pointer(&mut self, control: Option<ControlId>) -> bool {
        match control {
            Some(id) if self.is_visible(id) && self.is_enabled(id) => {
                self.pointer_capture = Some(id);
                true
            }
            Some(_) => {
                self.pointer_capture = None;
                false
            }
            None => {
                self.pointer_capture = None;
                true
            }
        }
    }

    pub fn take_events(&mut self, id: ControlId) -> Vec<Event> {
        self.control_mut(id)
            .map(|control| mem::take(&mut control.events))
            .unwrap_or_default()
    }

    /// 丢弃所有控件尚未取走的事件。
    pub fn clear_events(&mut self) {
        for control in self.controls.iter_mut().flatten() {
            control.events.clear();
        }
    }

    fn control(&self, id: ControlId) -> Option<&Control> {
        self.controls.get(id.index()).and_then(Option::as_ref)
    }

    fn control_mut(&mut self, id: ControlId) -> Option<&mut Control> {
        self.controls.get_mut(id.index()).and_then(Option::as_mut)
    }

    fn hit_test(&self, position: [f64; 2]) -> Option<ControlId> {
        self.hit_test_control(self.root, position)
    }

    fn hit_test_control(&self, id: ControlId, position: [f64; 2]) -> Option<ControlId> {
        let control = self.control(id)?;
        if !control.visible || !control.enabled {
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
        if !self.is_visible(id) || !self.is_enabled(id) {
            return None;
        }
        let mut path = Vec::new();
        let mut current = Some(id);
        while let Some(id) = current {
            let control = self.control(id)?;
            path.push(id);
            current = control.parent;
        }
        path.reverse();
        Some(path)
    }

    fn is_within(&self, id: ControlId, ancestor: ControlId) -> bool {
        let mut current = Some(id);
        while let Some(id) = current {
            if id == ancestor {
                return true;
            }
            current = self.control(id).and_then(|control| control.parent);
        }
        false
    }

    /// 只清除位于该子树内的悬停项；路径按根到最深控件排列，子树之外的部分保持不变。
    fn clear_hover_within(&mut self, id: ControlId) {
        if let Some(position) = self.hovered_path.iter().position(|control| *control == id) {
            self.hovered_path.truncate(position);
        }
    }

    fn update_hover(&mut self, position: [f64; 2]) {
        let new_path = self
            .hit_test(position)
            .and_then(|target| self.path_to(target))
            .unwrap_or_default();
        if new_path == self.hovered_path {
            return;
        }
        let old_path = mem::replace(&mut self.hovered_path, new_path.clone());
        let shared = old_path
            .iter()
            .zip(&new_path)
            .take_while(|(old, new)| old == new)
            .count();
        for id in old_path[shared..].iter().rev().copied() {
            if id != self.root {
                self.dispatch_hover(id, Event::PointerLeave);
            }
        }
        for id in new_path[shared..].iter().copied() {
            if id != self.root {
                self.dispatch_hover(id, Event::PointerEnter);
            }
        }
    }

    fn dispatch_hover(&mut self, id: ControlId, event: Event) {
        if self.control(id).is_none() {
            return;
        }
        let response = self.run_handlers(id, &event, Phase::Bubble);
        self.apply_actions(response.actions);
    }

    fn dispatch_to(&mut self, target: ControlId, event: &Event) {
        let Some(path) = self.path_to(target) else {
            return;
        };
        let mut steps = Vec::with_capacity(path.len() * 2);
        for id in &path[..path.len() - 1] {
            steps.push((*id, Phase::Capture));
        }
        steps.push((target, Phase::Capture));
        steps.push((target, Phase::Bubble));
        for id in path[..path.len() - 1].iter().rev() {
            steps.push((*id, Phase::Bubble));
        }
        for (id, phase) in steps {
            if self.control(id).is_none() {
                continue;
            }
            let response = self.run_handlers(id, event, phase);
            self.apply_actions(response.actions);
            if response.stop {
                break;
            }
        }
    }

    fn run_handlers(&mut self, id: ControlId, event: &Event, phase: Phase) -> Response {
        let Some(control) = self.control_mut(id) else {
            return Response::none();
        };
        let handlers = match phase {
            Phase::Capture => &mut control.capture_handlers,
            Phase::Bubble => &mut control.bubble_handlers,
        };
        let mut response = Response::none();
        for handler in handlers.iter_mut() {
            let result = handler(id, event);
            response.actions.extend(result.actions);
            response.stop |= result.stop;
        }
        response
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
            self.invoke_focus(id, false);
        }
        for id in new_path[shared..].iter().copied() {
            self.invoke_focus(id, true);
        }
    }

    fn invoke_focus(&mut self, id: ControlId, gained: bool) {
        if self.control(id).is_none() {
            return;
        }
        let event = if gained {
            Event::FocusGained
        } else {
            Event::FocusLost
        };
        let mut response = self.run_handlers(id, &event, Phase::Bubble);
        {
            let Some(control) = self.control_mut(id) else {
                return;
            };
            let handlers = if gained {
                &mut control.focus_gained_handlers
            } else {
                &mut control.focus_lost_handlers
            };
            for handler in handlers.iter_mut() {
                let result = handler(id);
                response.actions.extend(result.actions);
            }
        }
        self.apply_actions(response.actions);
    }

    fn apply_actions(&mut self, actions: Vec<Action>) {
        for action in actions {
            match action {
                Action::SetVisible { control, visible } => {
                    self.set_visible(control, visible);
                }
                Action::SetFocus { control } => {
                    self.focus(control);
                }
                Action::ClearFocus => self.clear_focus(),
                Action::FocusNext => {
                    self.focus_next();
                }
                Action::FocusPrevious => {
                    self.focus_previous();
                }
                Action::CapturePointer { control } => {
                    self.capture_pointer(control);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests;
