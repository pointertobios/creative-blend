//! 以控件左上角为原点的屏幕空间绘制。
//!
//! 图元先累积为 [`Vertex`]，再由 [`crate::render::GuiRenderer`] 绘制。
//! 图元坐标是逻辑像素，转换到裁剪空间时乘缩放因子。

use std::{
    collections::HashMap,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

use bytemuck::{Pod, Zeroable};
use cosmic_text::{
    Attrs, Buffer, Color as TextColor, Family, FontSystem, Metrics, Shaping, SwashCache, Wrap,
};
use wgpu::vertex_attr_array;

use crate::font::{
    desktop_font_family, new_font_system, system_font_family as candidate_font_family,
};
use crate::geometry::Rect;
use crate::profile::profile_scope;

static NEXT_ICON_ID: AtomicU64 = AtomicU64::new(1);

/// 三角形被四条边裁剪后最多有 7 个顶点。
const MAX_CLIPPED_VERTICES: usize = 7;

/// 裁剪矩形的一条边；边界上的点算在内部。
#[derive(Clone, Copy)]
enum ClipPlane {
    Left(f32),
    Right(f32),
    Top(f32),
    Bottom(f32),
}

impl ClipPlane {
    fn contains(self, point: [f32; 2]) -> bool {
        match self {
            Self::Left(value) => point[0] >= value,
            Self::Right(value) => point[0] <= value,
            Self::Top(value) => point[1] >= value,
            Self::Bottom(value) => point[1] <= value,
        }
    }

    /// 线段与该边的交点；只在两端分别位于边两侧时调用。
    fn crossing(self, from: [f32; 2], to: [f32; 2]) -> [f32; 2] {
        let (axis, value) = match self {
            Self::Left(value) | Self::Right(value) => (0, value),
            Self::Top(value) | Self::Bottom(value) => (1, value),
        };
        let t = (value - from[axis]) / (to[axis] - from[axis]);
        [
            from[0] + (to[0] - from[0]) * t,
            from[1] + (to[1] - from[1]) * t,
        ]
    }
}

/// 可多次绘制的 SVG 图标。
///
/// 图标按绘制时的物理像素尺寸光栅化并缓存；绘制只使用 SVG 的覆盖度，
/// 颜色由调用方提供，因此同一图标可以随控件状态换色。
#[derive(Clone)]
pub struct Icon {
    id: u64,
    svg: Arc<str>,
    width: f32,
    height: f32,
}

impl std::fmt::Debug for Icon {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Icon")
            .field("id", &self.id)
            .field("width", &self.width)
            .field("height", &self.height)
            .finish()
    }
}

impl Icon {
    /// 解析 SVG；`viewBox` 或 `width`/`height` 决定图标的逻辑尺寸。
    ///
    /// # Panics
    ///
    /// SVG 无法解析，或宽高不是正有限数时 panic。
    pub fn from_svg(svg: impl Into<Arc<str>>) -> Self {
        let svg = svg.into();
        let tree = parse_svg(&svg);
        let size = tree.size();
        assert!(
            size.width().is_finite()
                && size.height().is_finite()
                && size.width() > 0.0
                && size.height() > 0.0,
            "SVG 图标的宽高必须是正有限数"
        );
        Self {
            id: NEXT_ICON_ID.fetch_add(1, Ordering::Relaxed),
            svg,
            width: size.width(),
            height: size.height(),
        }
    }

    fn rasterize(&self, width: u32, height: u32) -> Option<RasterIcon> {
        let tree = parse_svg(&self.svg);
        let mut pixmap = resvg::tiny_skia::Pixmap::new(width, height)?;
        let scale = (width as f32 / self.width).min(height as f32 / self.height);
        let draw_width = self.width * scale;
        let draw_height = self.height * scale;
        let transform = resvg::tiny_skia::Transform::from_scale(scale, scale).post_translate(
            (width as f32 - draw_width) * 0.5,
            (height as f32 - draw_height) * 0.5,
        );
        resvg::render(&tree, transform, &mut pixmap.as_mut());
        Some(RasterIcon {
            alpha: pixmap.pixels().iter().map(|pixel| pixel.alpha()).collect(),
        })
    }
}

fn parse_svg(svg: &str) -> resvg::usvg::Tree {
    resvg::usvg::Tree::from_str(
        svg,
        &resvg::usvg::Options::default(),
        &resvg::usvg::Resolvers::default(),
    )
    .expect("SVG 图标必须可解析")
}

struct RasterIcon {
    alpha: Vec<u8>,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Vertex {
    pub position: [f32; 2],
    pub color: [f32; 4],
}

impl Vertex {
    pub const LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: size_of::<Vertex>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &vertex_attr_array![0 => Float32x2, 1 => Float32x4],
    };
}

/// 累积图元的画笔；每次 [`Self::set_layer`] 之后的坐标都相对该层左上角。
pub struct Painter {
    physical_size: [u32; 2],
    scale_factor: f64,
    origin: [f32; 2],
    clip: Rect,
    opacity: f32,
    vertices: Vec<Vertex>,
    icons: HashMap<(u64, u32, u32), Arc<RasterIcon>>,
    font_system: FontSystem,
    swash_cache: SwashCache,
    system_font_family: Option<String>,
}

impl Painter {
    pub fn new(width: u32, height: u32, scale_factor: f64) -> Self {
        assert!(
            scale_factor.is_finite() && scale_factor > 0.0,
            "缩放因子必须是正有限数"
        );
        let desktop_family = profile_scope!("painter.font_family", { desktop_font_family() });
        let font_system = profile_scope!("painter.font_system", {
            new_font_system(desktop_family.as_deref())
        });
        let system_font_family = desktop_family.or_else(|| candidate_font_family(&font_system));
        let mut painter = Self {
            physical_size: [width, height],
            scale_factor,
            origin: [0.0; 2],
            clip: Rect::ZERO,
            opacity: 1.0,
            vertices: Vec::new(),
            icons: HashMap::new(),
            font_system,
            swash_cache: SwashCache::new(),
            system_font_family,
        };
        painter.update_clip();
        painter
    }

    /// 物理像素尺寸。
    pub fn physical_size(&self) -> [u32; 2] {
        self.physical_size
    }

    /// 逻辑像素到物理像素的缩放因子。
    pub fn scale_factor(&self) -> f64 {
        self.scale_factor
    }

    pub fn set_viewport(&mut self, width: u32, height: u32, scale_factor: f64) {
        assert!(
            scale_factor.is_finite() && scale_factor > 0.0,
            "缩放因子必须是正有限数"
        );
        self.physical_size = [width, height];
        self.scale_factor = scale_factor;
        self.icons.clear();
        self.update_clip();
    }

    pub fn begin_frame(&mut self) {
        self.vertices.clear();
    }

    /// 设置全局不透明度。
    ///
    /// RGB 与 alpha 都乘以 `opacity` 的平方根：UI 绘制通道使用直通 alpha 混合，alpha 通道也按同样
    /// 权重混合，合成后的覆盖率是顶点 alpha 的平方，因此用平方根补偿。`0` 完全透明，`1` 不改变颜色。
    pub fn set_opacity(&mut self, opacity: f32) {
        assert!(opacity.is_finite(), "不透明度必须是有限数");
        self.opacity = opacity.clamp(0.0, 1.0);
    }

    pub fn vertices(&self) -> &[Vertex] {
        &self.vertices
    }

    /// 之后的绘制以 `origin` 为原点，并裁剪到 `clip`（相对原点的坐标）。
    pub fn set_layer(&mut self, origin: [f32; 2], clip: Rect) {
        self.origin = origin;
        self.clip = clip;
    }

    pub fn clear_layer(&mut self) {
        self.origin = [0.0; 2];
        self.update_clip();
    }

    fn update_clip(&mut self) {
        let (width, height) = (
            (self.physical_size[0] as f64 / self.scale_factor) as f32,
            (self.physical_size[1] as f64 / self.scale_factor) as f32,
        );
        self.clip = Rect::from_size(width, height);
    }

    /// 绘制填充矩形；超出当前层裁剪矩形的部分被裁掉。
    pub fn rect(&mut self, rect: Rect, color: [f32; 4]) {
        let Some(rect) = self.clipped(rect) else {
            return;
        };
        let left = rect.x;
        let top = rect.y;
        let right = left + rect.width;
        let bottom = top + rect.height;
        self.triangle([left, top], [right, top], [right, bottom], color);
        self.triangle([left, top], [right, bottom], [left, bottom], color);
    }

    /// 绘制矩形边框，线宽为 1。
    pub fn rect_outline(&mut self, width: f32, height: f32, color: [f32; 4]) {
        self.rect_outline_at(0.0, 0.0, width, height, color);
    }

    /// 在指定位置绘制矩形边框，线宽为 1。
    pub fn rect_outline_at(&mut self, x: f32, y: f32, width: f32, height: f32, color: [f32; 4]) {
        self.rect(Rect::new(x, y, width, 1.0), color);
        self.rect(Rect::new(x, y + (height - 1.0).max(0.0), width, 1.0), color);
        self.rect(Rect::new(x, y, 1.0, height), color);
        self.rect(Rect::new(x + (width - 1.0).max(0.0), y, 1.0, height), color);
    }

    /// 绘制粗线段；长度为 0 或宽度不为正时不绘制。
    pub fn line(&mut self, start: [f32; 2], end: [f32; 2], width: f32, color: [f32; 4]) {
        let dx = end[0] - start[0];
        let dy = end[1] - start[1];
        let length = (dx * dx + dy * dy).sqrt();
        if length == 0.0 || width <= 0.0 {
            return;
        }
        let normal = [-dy, dx];
        let offset = width * 0.5 / length;
        let normal = [normal[0] * offset, normal[1] * offset];
        let a = [start[0] + normal[0], start[1] + normal[1]];
        let b = [start[0] - normal[0], start[1] - normal[1]];
        let c = [end[0] + normal[0], end[1] + normal[1]];
        let d = [end[0] - normal[0], end[1] - normal[1]];
        self.triangle(a, b, c, color);
        self.triangle(c, b, d, color);
    }

    /// 绘制三角形；超出当前层裁剪矩形的部分被裁掉。
    pub fn triangle(&mut self, a: [f32; 2], b: [f32; 2], c: [f32; 2], color: [f32; 4]) {
        let (polygon, count) = self.clip_triangle([a, b, c]);
        for corner in 1..count.saturating_sub(1) {
            self.push_vertex(polygon[0], color);
            self.push_vertex(polygon[corner], color);
            self.push_vertex(polygon[corner + 1], color);
        }
    }

    /// 绘制用 12 个三角形近似的圆盘；`center` 与 `radius` 都是逻辑像素。
    pub fn disc(&mut self, center: [f32; 2], radius: f32, color: [f32; 4]) {
        for segment in 0..12 {
            let start = std::f32::consts::TAU * segment as f32 / 12.0;
            let end = std::f32::consts::TAU * (segment + 1) as f32 / 12.0;
            self.triangle(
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

    /// 在给定矩形内按比例居中绘制图标，使用图标的覆盖度与 `color` 着色。
    ///
    /// 光栅化结果按物理像素尺寸缓存；矩形宽或高不为正时不绘制。
    pub fn icon(&mut self, icon: &Icon, rect: Rect, color: [f32; 4]) {
        if rect.width <= 0.0 || rect.height <= 0.0 {
            return;
        }
        let fit = (rect.width / icon.width).min(rect.height / icon.height);
        let logical_width = icon.width * fit;
        let logical_height = icon.height * fit;
        if logical_width <= 0.0 || logical_height <= 0.0 {
            return;
        }
        let scale = self.scale_factor as f32;
        let pixel_width = (logical_width * scale).round().max(1.0) as u32;
        let pixel_height = (logical_height * scale).round().max(1.0) as u32;
        let key = (icon.id, pixel_width, pixel_height);
        let raster = match self.icons.get(&key) {
            Some(raster) => raster.clone(),
            None => {
                let Some(raster) = icon.rasterize(pixel_width, pixel_height) else {
                    return;
                };
                let raster = Arc::new(raster);
                self.icons.insert(key, raster.clone());
                raster
            }
        };

        let origin = [
            rect.x + (rect.width - logical_width) * 0.5,
            rect.y + (rect.height - logical_height) * 0.5,
        ];
        let pixel_size = 1.0 / scale;
        for (row_index, row) in raster.alpha.chunks_exact(pixel_width as usize).enumerate() {
            let mut column = 0;
            while column < row.len() {
                let alpha = row[column];
                if alpha == 0 {
                    column += 1;
                    continue;
                }
                let start = column;
                while column < row.len() && row[column] == alpha {
                    column += 1;
                }
                let coverage = alpha as f32 / 255.0;
                self.rect(
                    Rect::new(
                        origin[0] + start as f32 * pixel_size,
                        origin[1] + row_index as f32 * pixel_size,
                        (column - start) as f32 * pixel_size,
                        pixel_size,
                    ),
                    [color[0], color[1], color[2], color[3] * coverage],
                );
            }
        }
    }

    /// 单行文字在逻辑像素下的排版宽度；字体与字号与 [`Self::text`] 一致。
    pub fn measure_text(&mut self, text: &str, font_size: f32) -> f32 {
        let scale = self.scale_factor as f32;
        let metrics = Metrics::new(font_size * scale, font_size * 1.3 * scale);
        let mut buffer = Buffer::new(&mut self.font_system, metrics);
        buffer.set_size(None, None);
        buffer.set_wrap(Wrap::None);
        buffer.set_text(text, &self.attrs(), Shaping::Advanced, None);
        buffer.shape_until_scroll(&mut self.font_system, false);
        buffer
            .layout_runs()
            .map(|run| run.line_w)
            .fold(0.0_f32, f32::max)
            / scale
    }

    /// 绘制单行文字；超出当前层裁剪矩形的部分被裁掉。
    pub fn text(&mut self, text: &str, origin: [f32; 2], font_size: f32, color: [f32; 4]) {
        let buffer_width = (self.clip.width - origin[0]).max(0.0);
        let buffer_height = (self.clip.height - origin[1]).max(0.0);
        if text.is_empty() || buffer_width <= 0.0 || buffer_height <= 0.0 {
            return;
        }

        profile_scope!("gui.text");
        let scale = self.scale_factor as f32;
        let metrics = Metrics::new(font_size * scale, font_size * 1.3 * scale);
        let mut buffer = Buffer::new(&mut self.font_system, metrics);
        buffer.set_size(Some(buffer_width * scale), Some(buffer_height * scale));
        buffer.set_wrap(Wrap::None);
        buffer.set_text(text, &self.attrs(), Shaping::Advanced, None);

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
            let right = (origin[0] + (x as f32 + width as f32) / scale).min(self.clip.width);
            let bottom = (origin[1] + (y as f32 + height as f32) / scale).min(self.clip.height);
            if right > left && bottom > top {
                self.rect(
                    Rect::new(left, top, right - left, bottom - top),
                    glyph_color,
                );
            }
        }
    }

    fn attrs(&self) -> Attrs<'_> {
        match self.system_font_family.as_deref() {
            Some(family) => Attrs::new().family(Family::Name(family)),
            None => Attrs::new().family(Family::SansSerif),
        }
    }

    /// 与当前层裁剪矩形求交；没有重叠时返回 `None`。
    fn clipped(&self, rect: Rect) -> Option<Rect> {
        let left = rect.x.max(self.clip.x);
        let top = rect.y.max(self.clip.y);
        let right = rect.right().min(self.clip.right());
        let bottom = rect.bottom().min(self.clip.bottom());
        (right > left && bottom > top).then(|| Rect::new(left, top, right - left, bottom - top))
    }

    /// 把三角形裁剪成落在当前层裁剪矩形内的凸多边形；返回顶点与顶点数，完全在外时为 0。
    fn clip_triangle(&self, triangle: [[f32; 2]; 3]) -> ([[f32; 2]; MAX_CLIPPED_VERTICES], usize) {
        let mut current = [[0.0; 2]; MAX_CLIPPED_VERTICES];
        current[..3].copy_from_slice(&triangle);
        let mut count = 3;
        let mut next = [[0.0; 2]; MAX_CLIPPED_VERTICES];
        for plane in [
            ClipPlane::Left(self.clip.x),
            ClipPlane::Right(self.clip.right()),
            ClipPlane::Top(self.clip.y),
            ClipPlane::Bottom(self.clip.bottom()),
        ] {
            let mut next_count = 0;
            for index in 0..count {
                let from = current[index];
                let to = current[(index + 1) % count];
                if plane.contains(from) {
                    next[next_count] = from;
                    next_count += 1;
                }
                if plane.contains(from) != plane.contains(to) {
                    next[next_count] = plane.crossing(from, to);
                    next_count += 1;
                }
            }
            current = next;
            count = next_count;
            if count == 0 {
                break;
            }
        }
        (current, count)
    }

    fn push_vertex(&mut self, local: [f32; 2], color: [f32; 4]) {
        if self.physical_size[0] == 0 || self.physical_size[1] == 0 {
            return;
        }
        let scale = self.scale_factor as f32;
        let x = (self.origin[0] + local[0]) * scale;
        let y = (self.origin[1] + local[1]) * scale;
        let fade = self.opacity.sqrt();
        self.vertices.push(Vertex {
            position: [
                2.0 * x / self.physical_size[0] as f32 - 1.0,
                1.0 - 2.0 * y / self.physical_size[1] as f32,
            ],
            color: [
                color[0] * fade,
                color[1] * fade,
                color[2] * fade,
                color[3] * fade,
            ],
        });
    }
}
