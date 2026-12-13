//! 与视口尺寸绑定的像素缓冲，以及整帧发布用的呈现缓冲。

use std::sync::Arc;

use wgpu::{Buffer, BufferUsages, Device};

/// 与视口尺寸绑定的像素缓冲；容量只增不减，尺寸在容量内变化时整组复用。
pub(super) struct GpuPixels {
    pub(super) pixels: [Arc<Buffer>; 2],
    pub(super) positions: [Arc<Buffer>; 2],
    pub(super) guides: [Arc<Buffer>; 2],
    pub(super) exact: Arc<Buffer>,
    /// 按帧序号奇偶分开的合成目标：相邻两帧同时写同一块缓冲会撕裂，也无法整帧拷贝。
    pub(super) display: [Arc<Buffer>; 2],
    /// 每个像素缓冲的分配容量（字节）。
    capacity: u64,
}

impl GpuPixels {
    pub(super) fn new(device: &Device, width: u32, height: u32) -> Self {
        let capacity = pixel_capacity(pixel_bytes(width, height));
        let buffer = |label: &str, usage: BufferUsages| {
            Arc::new(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: capacity,
                usage,
                mapped_at_creation: false,
            }))
        };
        let history_usage = BufferUsages::STORAGE | BufferUsages::COPY_DST;
        let display_usage = history_usage | BufferUsages::COPY_SRC;
        Self {
            pixels: [
                buffer("path tracing history A", history_usage),
                buffer("path tracing history B", history_usage),
            ],
            positions: [
                buffer("path tracing positions A", history_usage),
                buffer("path tracing positions B", history_usage),
            ],
            guides: [
                buffer("path tracing guides A", history_usage),
                buffer("path tracing guides B", history_usage),
            ],
            exact: buffer("path tracing exact accumulation", history_usage),
            display: [
                buffer("path tracing display A", display_usage),
                buffer("path tracing display B", display_usage),
            ],
            capacity,
        }
    }

    /// 像素缓冲的分配容量（字节）。
    pub(super) fn capacity(&self) -> u64 {
        self.capacity
    }
}

/// 一整帧全部算完后拷贝到这里的呈现缓冲；呈现线程只读它，新一帧的写入不会与呈现交错。
pub(super) struct PublishBuffers {
    pub(super) display: Arc<Buffer>,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) capacity: u64,
}

impl PublishBuffers {
    pub(super) fn new(device: &Device, width: u32, height: u32) -> Self {
        let capacity = pixel_capacity(pixel_bytes(width, height));
        let display = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("path tracing published pixels"),
            size: capacity,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            display: Arc::new(display),
            width,
            height,
            capacity,
        }
    }
}

pub(super) fn pixel_bytes(width: u32, height: u32) -> u64 {
    let pixel_count = (width as usize)
        .checked_mul(height as usize)
        .expect("路径追踪像素数量溢出");
    u64::try_from(
        pixel_count
            .checked_mul(std::mem::size_of::<[f32; 4]>())
            .expect("路径追踪像素缓冲区大小溢出"),
    )
    .expect("路径追踪像素缓冲区大小溢出")
}

/// 在所需大小上留一点余量，窗口尺寸小幅变化时不必每次都重新分配整组缓冲。
fn pixel_capacity(bytes: u64) -> u64 {
    bytes.saturating_add(bytes / 8)
}
