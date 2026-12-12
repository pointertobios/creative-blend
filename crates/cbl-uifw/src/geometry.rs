//! 屏幕空间几何：以逻辑像素表示的矩形。

/// 左上角加宽高的矩形；坐标为逻辑像素。
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Rect {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

impl Rect {
    pub const ZERO: Self = Self {
        x: 0.0,
        y: 0.0,
        width: 0.0,
        height: 0.0,
    };

    pub const fn new(x: f32, y: f32, width: f32, height: f32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    pub const fn from_size(width: f32, height: f32) -> Self {
        Self::new(0.0, 0.0, width, height)
    }

    pub const fn right(self) -> f32 {
        self.x + self.width
    }

    pub const fn bottom(self) -> f32 {
        self.y + self.height
    }

    pub const fn center(self) -> [f32; 2] {
        [self.x + self.width * 0.5, self.y + self.height * 0.5]
    }

    /// 点是否落在左闭右开、上闭下开的范围内。
    pub fn contains(self, point: [f64; 2]) -> bool {
        point[0] >= self.x as f64
            && point[0] < (self.x + self.width) as f64
            && point[1] >= self.y as f64
            && point[1] < (self.y + self.height) as f64
    }
}
