//! 控件树、画笔与窗口尺寸的组合入口。

use std::{collections::HashMap, ops::Range};

use winit::{
    event::ElementState,
    keyboard::{KeyCode, ModifiersState},
};

use crate::{
    event::Event,
    geometry::Rect,
    paint::{Painter, Vertex},
    render::RenderPipeline,
    tree::{ControlId, ControlType, Response, Tree},
};

/// 禁用状态下所有图元使用的不透明度。
pub const DISABLED_OPACITY: f32 = 0.35;

/// 一帧界面所需的全部通用状态：控件树、画笔与窗口尺寸。
///
/// 窗口尺寸以物理像素保存，布局与绘制使用逻辑像素；指针坐标由 [`Self::pointer_event`]
/// 按缩放因子换算。
///
/// [`Self::paint`] 提交的图元按控件记录，渲染时由控件树先序展开，与 Render 控件管线按树顺序
/// 交替绘制，而不是按 [`Self::paint`] 的调用顺序排列。
///
/// 禁用后不再路由指针与键盘事件，并清空焦点、悬停与指针捕获；绘制仍然进行，
/// 但所有图元统一按 [`DISABLED_OPACITY`] 降低不透明度。
pub struct Ui {
    width: u32,
    height: u32,
    scale_factor: f64,
    enabled: bool,
    tree: Tree,
    painter: Painter,
    /// 每个控件本帧的图元在画笔顶点缓冲中的区间，按绘制调用顺序保存。
    paint_records: HashMap<ControlId, Vec<Range<usize>>>,
}

/// 按控件树先序展开的一帧渲染内容。
pub(crate) struct DrawList {
    /// 按绘制顺序重新排列后的 GUI 图元。
    pub(crate) vertices: Vec<Vertex>,
    /// Render 控件管线在顶点序列中的插入点。
    pub(crate) render_slots: Vec<RenderSlot>,
}

/// 一个 Render 控件管线的绘制位置。
pub(crate) struct RenderSlot {
    pub(crate) control: ControlId,
    /// 绘制该控件之前在 [`DrawList::vertices`] 中应绘制到的位置。
    pub(crate) vertex_end: usize,
    pub(crate) region: [u32; 4],
}

impl Ui {
    pub fn new(width: u32, height: u32) -> Self {
        Self::with_scale_factor(width, height, 1.0)
    }

    pub fn with_scale_factor(width: u32, height: u32, scale_factor: f64) -> Self {
        Self::with_painter(Painter::new(width, height, scale_factor))
    }

    /// 用已构建的画笔创建界面；尺寸与缩放因子取自画笔。
    pub fn with_painter(painter: Painter) -> Self {
        let [width, height] = painter.physical_size();
        Self {
            width,
            height,
            scale_factor: painter.scale_factor(),
            enabled: true,
            tree: Tree::new(),
            painter,
            paint_records: HashMap::new(),
        }
    }

    pub fn tree(&self) -> &Tree {
        &self.tree
    }

    pub fn tree_mut(&mut self) -> &mut Tree {
        &mut self.tree
    }

    pub fn root(&self) -> ControlId {
        self.tree.root()
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        self.width = width;
        self.height = height;
        self.painter.set_viewport(width, height, self.scale_factor);
    }

    pub fn set_scale_factor(&mut self, scale_factor: f64) {
        assert!(
            scale_factor.is_finite() && scale_factor > 0.0,
            "缩放因子必须是正有限数"
        );
        self.scale_factor = scale_factor;
        self.painter
            .set_viewport(self.width, self.height, scale_factor);
    }

    pub fn scale_factor(&self) -> f64 {
        self.scale_factor
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// 启用或禁用整个 UI。
    ///
    /// 禁用会清空焦点、悬停与指针捕获，并让指针/键盘事件直接返回 `false`；
    /// 图元继续绘制，但统一降低不透明度，表示界面不可交互。
    pub fn set_enabled(&mut self, enabled: bool) {
        if self.enabled == enabled {
            return;
        }
        self.enabled = enabled;
        self.painter
            .set_opacity(if enabled { 1.0 } else { DISABLED_OPACITY });
        if !enabled {
            self.cancel_interaction();
        }
    }

    /// 逻辑尺寸（逻辑像素）。
    pub fn logical_size(&self) -> (f32, f32) {
        (
            (self.width as f64 / self.scale_factor) as f32,
            (self.height as f64 / self.scale_factor) as f32,
        )
    }

    pub fn logical_position(&self, position: [f64; 2]) -> [f64; 2] {
        [
            position[0] / self.scale_factor,
            position[1] / self.scale_factor,
        ]
    }

    /// 声明一个不属于任何已有控件的顶层区域。
    pub fn declare_region(&mut self, rect: Rect, blocks_events: bool) -> ControlId {
        self.tree
            .add_control(self.root(), Some(rect), blocks_events)
    }

    /// 声明一个由已存在父控件拥有的区域；`parent` 不存在时 panic。
    pub fn declare_child_region(
        &mut self,
        parent: ControlId,
        rect: Rect,
        blocks_events: bool,
    ) -> ControlId {
        self.tree.add_control(parent, Some(rect), blocks_events)
    }

    /// 声明一个顶层 Render 控件；内容由 `pipeline` 绘制到控件矩形。
    pub fn declare_render_control(
        &mut self,
        rect: Rect,
        blocks_events: bool,
        pipeline: impl RenderPipeline + 'static,
    ) -> ControlId {
        self.tree
            .add_render_control(self.root(), Some(rect), blocks_events, Box::new(pipeline))
    }

    /// 声明一个由已存在父控件拥有的 Render 控件；`parent` 不存在时 panic。
    pub fn declare_child_render_control(
        &mut self,
        parent: ControlId,
        rect: Rect,
        blocks_events: bool,
        pipeline: impl RenderPipeline + 'static,
    ) -> ControlId {
        self.tree
            .add_render_control(parent, Some(rect), blocks_events, Box::new(pipeline))
    }

    pub fn update_region(&mut self, id: ControlId, rect: Rect, blocks_events: bool) -> bool {
        self.tree.set_bounds(id, Some(rect)) && self.tree.set_blocks_events(id, blocks_events)
    }

    pub fn bounds(&self, id: ControlId) -> Option<Rect> {
        self.tree.bounds(id)
    }

    pub fn control_type(&self, id: ControlId) -> Option<ControlType> {
        self.tree.control_type(id)
    }

    pub fn is_visible(&self, id: ControlId) -> bool {
        self.tree.is_visible(id)
    }

    pub fn set_visible(&mut self, id: ControlId, visible: bool) -> bool {
        self.tree.set_visible(id, visible)
    }

    pub fn set_blocks_events(&mut self, id: ControlId, blocks_events: bool) -> bool {
        self.tree.set_blocks_events(id, blocks_events)
    }

    pub fn set_focusable(&mut self, id: ControlId, focusable: bool) -> bool {
        self.tree.set_focusable(id, focusable)
    }

    pub fn on_event(
        &mut self,
        id: ControlId,
        handler: impl FnMut(ControlId, &Event) -> Response + 'static,
    ) -> bool {
        self.tree.on_event(id, handler)
    }

    pub fn on_capture_event(
        &mut self,
        id: ControlId,
        handler: impl FnMut(ControlId, &Event) -> Response + 'static,
    ) -> bool {
        self.tree.on_capture_event(id, handler)
    }

    pub fn on_focus_gain(
        &mut self,
        id: ControlId,
        handler: impl FnMut(ControlId) -> Response + 'static,
    ) -> bool {
        self.tree.on_focus_gain(id, handler)
    }

    pub fn on_focus_lose(
        &mut self,
        id: ControlId,
        handler: impl FnMut(ControlId) -> Response + 'static,
    ) -> bool {
        self.tree.on_focus_lose(id, handler)
    }

    /// 把物理像素的指针位置与事件交给控件树；返回 `true` 表示世界层不得再处理该事件。
    ///
    /// UI 被禁用时直接返回 `false`，不改变悬停或焦点。
    pub fn pointer_event(&mut self, position: [f64; 2], event: Event) -> bool {
        if !self.enabled {
            return false;
        }
        let position = self.logical_position(position);
        self.tree.dispatch_pointer(position, event)
    }

    /// 把键盘事件交给焦点控件；UI 被禁用时直接返回 `false`。
    pub fn key_event(
        &mut self,
        key: KeyCode,
        state: ElementState,
        modifiers: ModifiersState,
    ) -> bool {
        self.enabled && self.tree.dispatch_key(key, state, modifiers)
    }

    pub fn focus(&mut self, control: ControlId) -> bool {
        self.enabled && self.tree.focus(control)
    }

    pub fn clear_focus(&mut self) {
        self.tree.clear_focus();
    }

    pub fn focused_path(&self) -> &[ControlId] {
        self.tree.focused_path()
    }

    pub fn is_focused(&self, control: ControlId) -> bool {
        self.tree.is_focused(control)
    }

    pub fn is_hovered(&self, control: ControlId) -> bool {
        self.tree.is_hovered(control)
    }

    pub fn clear_pointer(&mut self) {
        self.tree.clear_hover();
    }

    /// 窗口失焦或 UI 被禁用时取消焦点、悬停、指针捕获与尚未取走的输入。
    pub fn cancel_interaction(&mut self) {
        self.tree.clear_focus();
        self.tree.clear_hover();
        self.tree.capture_pointer(None);
        self.tree.clear_events();
    }

    pub fn take_events(&mut self, id: ControlId) -> Vec<Event> {
        self.tree.take_events(id)
    }

    pub fn measure_text(&mut self, text: &str, font_size: f32) -> f32 {
        self.painter.measure_text(text, font_size)
    }

    /// 在控件矩形内绘制；控件不可见或没有矩形时不执行。
    ///
    /// 绘制坐标以控件左上角为原点，裁剪到控件矩形；图元归属于该控件，渲染位置由控件树决定。
    pub fn paint(&mut self, control: ControlId, draw: impl FnOnce(&mut Painter)) {
        if !self.tree.is_visible(control) {
            return;
        }
        let Some(bounds) = self.tree.bounds(control) else {
            return;
        };
        let start = self.painter.vertices().len();
        self.painter.set_layer(
            [bounds.x, bounds.y],
            Rect::from_size(bounds.width, bounds.height),
        );
        draw(&mut self.painter);
        self.painter.clear_layer();
        let end = self.painter.vertices().len();
        if end > start {
            self.paint_records
                .entry(control)
                .or_default()
                .push(start..end);
        }
    }

    /// 物理像素尺寸。
    pub fn physical_size(&self) -> [u32; 2] {
        [self.width, self.height]
    }

    /// 按控件树先序展开本帧的图元与 Render 控件。
    pub(crate) fn build_draw_list(&self) -> DrawList {
        let mut builder = DrawListBuilder {
            tree: &self.tree,
            records: &self.paint_records,
            raw: self.painter.vertices(),
            vertices: Vec::with_capacity(self.painter.vertices().len()),
            render_slots: Vec::new(),
            scale_factor: self.scale_factor,
            size: [self.width, self.height],
        };
        builder.collect(self.tree.root());
        DrawList {
            vertices: builder.vertices,
            render_slots: builder.render_slots,
        }
    }

    pub(crate) fn render_pipeline_mut(
        &mut self,
        control: ControlId,
    ) -> Option<&mut (dyn RenderPipeline + 'static)> {
        self.tree.render_pipeline_mut(control)
    }

    pub fn begin_frame(&mut self) {
        self.painter.begin_frame();
        self.paint_records.clear();
    }

    pub fn vertices(&self) -> &[Vertex] {
        self.painter.vertices()
    }
}

struct DrawListBuilder<'a> {
    tree: &'a Tree,
    records: &'a HashMap<ControlId, Vec<Range<usize>>>,
    raw: &'a [Vertex],
    vertices: Vec<Vertex>,
    render_slots: Vec<RenderSlot>,
    scale_factor: f64,
    size: [u32; 2],
}

impl DrawListBuilder<'_> {
    fn collect(&mut self, id: ControlId) {
        if !self.tree.is_visible(id) {
            return;
        }
        if let Some(ranges) = self.records.get(&id) {
            for range in ranges {
                self.vertices.extend_from_slice(&self.raw[range.clone()]);
            }
        }
        if self.tree.control_type(id) == Some(ControlType::Render)
            && let Some(bounds) = self.tree.bounds(id)
            && let Some(region) = render_region(bounds, self.scale_factor, self.size)
        {
            self.render_slots.push(RenderSlot {
                control: id,
                vertex_end: self.vertices.len(),
                region,
            });
        }
        let children = self.tree.children(id).to_vec();
        for child in children {
            self.collect(child);
        }
    }
}

/// 逻辑矩形换算成物理像素区域 `[x, y, width, height]`；空矩形或完全在目标之外时为 `None`。
fn render_region(rect: Rect, scale_factor: f64, size: [u32; 2]) -> Option<[u32; 4]> {
    let scale = scale_factor as f32;
    let left = (rect.x * scale).round().max(0.0) as u32;
    let top = (rect.y * scale).round().max(0.0) as u32;
    let right = ((rect.x + rect.width) * scale).round().max(0.0) as u32;
    let bottom = ((rect.y + rect.height) * scale).round().max(0.0) as u32;
    let [width, height] = size;
    if left >= width || top >= height || right <= left || bottom <= top {
        return None;
    }
    let right = right.min(width);
    let bottom = bottom.min(height);
    Some([left, top, right - left, bottom - top])
}

#[cfg(test)]
mod tests;
