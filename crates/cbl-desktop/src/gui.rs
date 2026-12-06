//! 屏幕空间 GUI 层。
//!
//! UI 通过声明矩形区域和阻隔标记来路由指针输入，并可在区域内提交矩形、线段和三角形。
//! 非阻隔区域只绘制，不接收输入，事件继续交给世界层。

use bytemuck::{Pod, Zeroable};
use cosmic_text::{
    Attrs, Buffer, Color as TextColor, Family, FontSystem, Metrics, Shaping, SwashCache, Wrap,
};
use glam::Vec3;
use wgpu::vertex_attr_array;

use crate::ui::{ControlId, UiAction, UiTree};
pub use crate::ui::{UiEvent as GuiInputEvent, UiRect as GuiRect};

mod font;
mod orientation_axis;
mod style;
mod widgets;

pub type GuiRegionId = ControlId;

pub(crate) use widgets::CameraMenuControl;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct GuiVertex {
    position: [f32; 2],
    color: [f32; 4],
}

impl GuiVertex {
    pub const LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: size_of::<GuiVertex>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &vertex_attr_array![0 => Float32x2, 1 => Float32x4],
    };
}

pub struct GuiLayer {
    width: u32,
    height: u32,
    scale_factor: f64,
    ui: UiTree,
    axis_region: GuiRegionId,
    play_button_region: GuiRegionId,
    camera_menu_scope_region: GuiRegionId,
    camera_menu_button_region: GuiRegionId,
    camera_menu_panel_region: GuiRegionId,
    build_move_distance_region: GuiRegionId,
    fovb_region: GuiRegionId,
    vertices: Vec<GuiVertex>,
    font_system: FontSystem,
    swash_cache: SwashCache,
    system_font_family: Option<String>,
}

impl GuiLayer {
    pub fn new(width: u32, height: u32) -> Self {
        Self::with_scale_factor(width, height, 1.0)
    }

    pub(crate) fn with_scale_factor(width: u32, height: u32, scale_factor: f64) -> Self {
        assert!(
            scale_factor.is_finite() && scale_factor > 0.0,
            "GUI 缩放因子必须是正有限数"
        );
        let (logical_width, logical_height) = logical_size(width, height, scale_factor);
        let axis_rect = orientation_axis::axis_rect(logical_width, logical_height);
        let font_system = FontSystem::new();
        let system_font_family = font::system_font_family(&font_system);
        let mut ui = UiTree::new();
        let root = ui.root();
        let axis_region = ui.add_control(root, Some(axis_rect), false);
        let play_button_region = ui.add_control(
            root,
            Some(widgets::play_button_rect(logical_width, logical_height)),
            true,
        );
        let camera_menu_scope_region = ui.add_control(root, None, false);
        let camera_menu_button_region = ui.add_control(
            camera_menu_scope_region,
            Some(widgets::camera_menu_button_rect(
                logical_width,
                logical_height,
            )),
            true,
        );
        let camera_menu_panel_region = ui.add_control(
            camera_menu_scope_region,
            Some(widgets::camera_menu_panel_rect(
                logical_width,
                logical_height,
            )),
            true,
        );
        let build_move_distance_region = ui.add_control(
            camera_menu_panel_region,
            Some(widgets::camera_menu_row_rect(
                logical_width,
                logical_height,
                0,
            )),
            true,
        );
        let fovb_region = ui.add_control(
            camera_menu_panel_region,
            Some(widgets::camera_menu_row_rect(
                logical_width,
                logical_height,
                1,
            )),
            true,
        );
        ui.on_focus_lose(camera_menu_scope_region, move |_| {
            vec![UiAction::SetVisible {
                control: camera_menu_panel_region,
                visible: false,
            }]
        });
        ui.set_visible(camera_menu_panel_region, false);
        let mut layer = Self {
            width,
            height,
            scale_factor,
            ui,
            axis_region,
            play_button_region,
            camera_menu_scope_region,
            camera_menu_button_region,
            camera_menu_panel_region,
            build_move_distance_region,
            fovb_region,
            vertices: Vec::new(),
            font_system,
            swash_cache: SwashCache::new(),
            system_font_family,
        };
        layer.set_camera_menu_open(false);
        layer
    }

    /// 声明一个屏幕空间区域。阻隔区域会接收指针事件并阻止事件传递给世界层。
    pub fn declare_region(&mut self, rect: GuiRect, blocks_events: bool) -> GuiRegionId {
        let root = self.ui.root();
        self.ui.add_control(root, Some(rect), blocks_events)
    }

    /// 声明一个由已存在父区域拥有的控件区域。
    ///
    /// `parent` 不是此层级中的有效区域时会 panic。
    pub fn declare_child_region(
        &mut self,
        parent: GuiRegionId,
        rect: GuiRect,
        blocks_events: bool,
    ) -> GuiRegionId {
        self.ui.add_control(parent, Some(rect), blocks_events)
    }

    /// 更新已声明区域的位置、尺寸和事件阻隔行为。
    pub fn update_region(&mut self, id: GuiRegionId, rect: GuiRect, blocks_events: bool) -> bool {
        self.ui.set_bounds(id, Some(rect)) && self.ui.set_blocks_events(id, blocks_events)
    }

    /// 更新窗口尺寸和右上角三向轴区域的位置。
    pub fn resize(&mut self, width: u32, height: u32) {
        self.width = width;
        self.height = height;
        self.update_layout();
    }

    pub(crate) fn set_scale_factor(&mut self, scale_factor: f64) {
        assert!(
            scale_factor.is_finite() && scale_factor > 0.0,
            "GUI 缩放因子必须是正有限数"
        );
        self.scale_factor = scale_factor;
        self.update_layout();
    }

    fn update_layout(&mut self) {
        let (width, height) = logical_size(self.width, self.height, self.scale_factor);
        self.ui.set_bounds(
            self.axis_region,
            Some(orientation_axis::axis_rect(width, height)),
        );
        self.ui.set_bounds(
            self.play_button_region,
            Some(widgets::play_button_rect(width, height)),
        );
        self.ui.set_bounds(
            self.camera_menu_button_region,
            Some(widgets::camera_menu_button_rect(width, height)),
        );
        self.ui.set_bounds(
            self.camera_menu_panel_region,
            Some(widgets::camera_menu_panel_rect(width, height)),
        );
        self.ui.set_bounds(
            self.build_move_distance_region,
            Some(widgets::camera_menu_row_rect(width, height, 0)),
        );
        self.ui.set_bounds(
            self.fovb_region,
            Some(widgets::camera_menu_row_rect(width, height, 1)),
        );
    }

    fn logical_position(&self, position: [f64; 2]) -> [f64; 2] {
        [
            position[0] / self.scale_factor,
            position[1] / self.scale_factor,
        ]
    }

    /// 将指针事件交给最上层命中的阻隔区域；返回 `true` 表示世界层不得处理该事件。
    ///
    /// 命中非阻隔区域或没有命中区域时返回 `false`，由调用方决定是否交给世界层。
    pub fn route_event(&mut self, position: [f64; 2], event: GuiInputEvent) -> bool {
        let position = self.logical_position(position);
        let event = match event {
            GuiInputEvent::CursorMoved { .. } => GuiInputEvent::CursorMoved { position },
            event => event,
        };
        self.ui.dispatch_pointer(position, event)
    }

    pub fn route_keyboard_event(
        &mut self,
        key: winit::keyboard::KeyCode,
        state: winit::event::ElementState,
    ) -> bool {
        self.ui
            .dispatch_focused(GuiInputEvent::KeyInput { key, state })
    }

    pub(crate) fn play_button_contains(&self, position: [f64; 2]) -> bool {
        self.ui
            .bounds(self.play_button_region)
            .expect("play button has bounds")
            .contains(self.logical_position(position))
    }

    pub(crate) fn take_play_button_events(&mut self) -> Vec<GuiInputEvent> {
        self.take_events(self.play_button_region)
    }

    pub fn focus_region(&mut self, region: GuiRegionId) -> bool {
        self.ui.focus(region)
    }

    pub fn clear_focus(&mut self) {
        self.ui.clear_focus();
    }

    pub fn control_tree(&self) -> &UiTree {
        &self.ui
    }

    pub fn control_tree_mut(&mut self) -> &mut UiTree {
        &mut self.ui
    }

    /// 当前唯一获得焦点的控件路径，从最外层控件到具体控件。
    pub fn focused_path(&self) -> &[GuiRegionId] {
        self.ui.focused_path()
    }

    /// 显示或隐藏摄像机参数菜单；关闭时若焦点在菜单内，则将焦点留在菜单按钮。
    pub fn set_camera_menu_open(&mut self, open: bool) {
        if !open
            && self
                .ui
                .focused_path()
                .contains(&self.camera_menu_panel_region)
        {
            self.ui.focus(self.camera_menu_button_region);
        }
        self.ui.set_visible(self.camera_menu_panel_region, open);
        if open
            && !self
                .ui
                .focused_path()
                .contains(&self.camera_menu_scope_region)
        {
            self.ui.focus(self.camera_menu_button_region);
        }
    }

    pub(crate) fn camera_menu_open(&self) -> bool {
        self.ui.is_visible(self.camera_menu_panel_region)
    }

    pub(crate) fn take_camera_menu_events(&mut self) -> Vec<(CameraMenuControl, GuiInputEvent)> {
        [
            (CameraMenuControl::Toggle, self.camera_menu_button_region),
            (
                CameraMenuControl::BuildMoveDistance,
                self.build_move_distance_region,
            ),
            (CameraMenuControl::Fovb, self.fovb_region),
        ]
        .into_iter()
        .flat_map(|(control, region)| {
            self.take_events(region)
                .into_iter()
                .map(move |event| (control, event))
        })
        .collect()
    }

    /// 取出并清空指定区域收到的输入事件。
    pub fn take_events(&mut self, region: GuiRegionId) -> Vec<GuiInputEvent> {
        self.ui.take_events(region)
    }

    /// 清空当前帧的图元。
    pub fn begin_frame(&mut self) {
        self.vertices.clear();
    }

    fn control_rect(&self, control: GuiRegionId) -> GuiRect {
        self.ui.bounds(control).expect("GUI control has bounds")
    }

    /// 绘制一个填充矩形，坐标以区域左上角为原点。
    pub fn draw_rect(&mut self, region: GuiRegionId, rect: GuiRect, color: [f32; 4]) {
        let Some(region_rect) = self.ui.bounds(region) else {
            return;
        };
        let left = rect.x;
        let top = rect.y;
        let right = left + rect.width;
        let bottom = top + rect.height;
        self.push_triangle(
            region_rect,
            [left, top],
            [right, top],
            [right, bottom],
            color,
        );
        self.push_triangle(
            region_rect,
            [left, top],
            [right, bottom],
            [left, bottom],
            color,
        );
    }

    fn draw_rect_outline(&mut self, region: GuiRegionId, width: f32, height: f32, color: [f32; 4]) {
        self.draw_rect(
            region,
            GuiRect {
                x: 0.0,
                y: 0.0,
                width,
                height: 1.0,
            },
            color,
        );
        self.draw_rect(
            region,
            GuiRect {
                x: 0.0,
                y: (height - 1.0).max(0.0),
                width,
                height: 1.0,
            },
            color,
        );
        self.draw_rect(
            region,
            GuiRect {
                x: 0.0,
                y: 0.0,
                width: 1.0,
                height,
            },
            color,
        );
        self.draw_rect(
            region,
            GuiRect {
                x: (width - 1.0).max(0.0),
                y: 0.0,
                width: 1.0,
                height,
            },
            color,
        );
    }

    /// 绘制一个粗线段，坐标以区域左上角为原点。
    pub fn draw_line(
        &mut self,
        region: GuiRegionId,
        start: [f32; 2],
        end: [f32; 2],
        width: f32,
        color: [f32; 4],
    ) {
        let Some(region_rect) = self.ui.bounds(region) else {
            return;
        };
        let direction = Vec3::new(end[0] - start[0], end[1] - start[1], 0.0);
        let length = direction.length();
        if length == 0.0 || width <= 0.0 {
            return;
        }
        let normal = Vec3::new(-direction.y, direction.x, 0.0) * (width * 0.5 / length);
        let a = [start[0] + normal.x, start[1] + normal.y];
        let b = [start[0] - normal.x, start[1] - normal.y];
        let c = [end[0] + normal.x, end[1] + normal.y];
        let d = [end[0] - normal.x, end[1] - normal.y];
        self.push_triangle(region_rect, a, b, c, color);
        self.push_triangle(region_rect, c, b, d, color);
    }

    /// 绘制一个实心三角形，坐标以区域左上角为原点。
    pub fn draw_triangle(
        &mut self,
        region: GuiRegionId,
        a: [f32; 2],
        b: [f32; 2],
        c: [f32; 2],
        color: [f32; 4],
    ) {
        let Some(region_rect) = self.ui.bounds(region) else {
            return;
        };
        self.push_triangle(region_rect, a, b, c, color);
    }

    pub(crate) fn vertices(&self) -> &[GuiVertex] {
        &self.vertices
    }

    fn draw_disc(&mut self, region: GuiRegionId, center: [f32; 2], radius: f32, color: [f32; 4]) {
        let Some(region_rect) = self.ui.bounds(region) else {
            return;
        };
        for segment in 0..12 {
            let start = std::f32::consts::TAU * segment as f32 / 12.0;
            let end = std::f32::consts::TAU * (segment + 1) as f32 / 12.0;
            self.push_triangle(
                region_rect,
                center,
                [
                    center[0] + start.cos() * radius,
                    center[1] + start.sin() * radius,
                ],
                [
                    center[0] + end.cos() * radius,
                    center[1] + end.sin() * radius,
                ],
                color,
            );
        }
    }

    fn draw_text(
        &mut self,
        region: GuiRegionId,
        text: &str,
        origin: [f32; 2],
        font_size: f32,
        color: [f32; 4],
    ) {
        let Some(region_rect) = self.ui.bounds(region) else {
            return;
        };
        let buffer_width = (region_rect.width - origin[0]).max(0.0);
        let buffer_height = (region_rect.height - origin[1]).max(0.0);
        if text.is_empty() || buffer_width <= 0.0 || buffer_height <= 0.0 {
            return;
        }

        let scale = self.scale_factor as f32;
        let metrics = Metrics::new(font_size * scale, font_size * 1.3 * scale);
        let mut buffer = Buffer::new(&mut self.font_system, metrics);
        buffer.set_size(Some(buffer_width * scale), Some(buffer_height * scale));
        buffer.set_wrap(Wrap::None);
        let attrs = match self.system_font_family.as_deref() {
            Some(family) => Attrs::new().family(Family::Name(family)),
            None => Attrs::new().family(Family::SansSerif),
        };
        buffer.set_text(text, &attrs, Shaping::Advanced, None);

        let [red, green, blue, alpha] = color.map(|component| (component * 255.0) as u8);
        let mut pixels = Vec::new();
        buffer.draw(
            &mut self.font_system,
            &mut self.swash_cache,
            TextColor::rgba(red, green, blue, alpha),
            |x, y, width, height, glyph_color| {
                let [r, g, b, a] = glyph_color.as_rgba();
                pixels.push((
                    x,
                    y,
                    width,
                    height,
                    [
                        r as f32 / 255.0,
                        g as f32 / 255.0,
                        b as f32 / 255.0,
                        a as f32 / 255.0,
                    ],
                ));
            },
        );

        for (x, y, width, height, glyph_color) in pixels {
            let left = (origin[0] + x as f32 / scale).max(origin[0]);
            let top = (origin[1] + y as f32 / scale).max(origin[1]);
            let right = (origin[0] + (x as f32 + width as f32) / scale).min(region_rect.width);
            let bottom = (origin[1] + (y as f32 + height as f32) / scale).min(region_rect.height);
            if right > left && bottom > top {
                self.draw_rect(
                    region,
                    GuiRect {
                        x: left,
                        y: top,
                        width: right - left,
                        height: bottom - top,
                    },
                    glyph_color,
                );
            }
        }
    }

    fn push_triangle(
        &mut self,
        region: GuiRect,
        a: [f32; 2],
        b: [f32; 2],
        c: [f32; 2],
        color: [f32; 4],
    ) {
        self.push_vertex(region, a, color);
        self.push_vertex(region, b, color);
        self.push_vertex(region, c, color);
    }

    fn push_vertex(&mut self, region: GuiRect, local: [f32; 2], color: [f32; 4]) {
        if self.width == 0 || self.height == 0 {
            return;
        }
        let x = (region.x + local[0]) * self.scale_factor as f32;
        let y = (region.y + local[1]) * self.scale_factor as f32;
        self.vertices.push(GuiVertex {
            position: [
                2.0 * x / self.width as f32 - 1.0,
                1.0 - 2.0 * y / self.height as f32,
            ],
            color,
        });
    }
}

fn logical_size(width: u32, height: u32, scale_factor: f64) -> (f32, f32) {
    (
        (width as f64 / scale_factor) as f32,
        (height as f64 / scale_factor) as f32,
    )
}

#[cfg(test)]
mod tests;
