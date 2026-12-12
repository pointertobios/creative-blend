//! 基于 timestamp query 的 GPU 阶段耗时测量，结果以 Tracy GPU zone 展示。
//!
//! 仅在启用 `profile` feature、Tracy 客户端已启动，且设备支持 `TIMESTAMP_QUERY` 与
//! `TIMESTAMP_QUERY_INSIDE_ENCODERS` 时生效；其余情况下所有方法都是空操作。
//!
//! 每个 [`GpuProfiler`] 持有一个 Tracy GPU 上下文。`begin_region`/`end_region` 在编码器上
//! 写入时间戳，`finish` 为本帧已记录的区间分配 GPU zone 并把时间戳解析、复制到回读缓冲，
//! 提交之后由 `submitted` 请求异步映射，`report` 再按提交顺序上传时间戳。回读缓冲按
//! [`READBACK_LAG`] 个槽位轮转，因此 `report` 不会阻塞渲染线程；顺序上传保证 Tracy 收到
//! 单调递增的时间戳。

use wgpu::{Backend, CommandEncoder, Device, Queue};

#[cfg(feature = "profile")]
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

#[cfg(feature = "profile")]
use tracing_tracy::client::{Client, GpuContext, GpuContextType, GpuSpan};
#[cfg(feature = "profile")]
use wgpu::{
    Buffer, BufferDescriptor, BufferUsages, Features, MapMode, PollType, QuerySet,
    QuerySetDescriptor, QueryType,
};

/// 回读槽位数量；同时在路上的 GPU 帧最多这么多。呈现设备按块提交时一帧会有十几个子帧，
/// 槽位要够多才不至于漏掉大部分块。
#[cfg(feature = "profile")]
const READBACK_LAG: usize = 8;

pub struct GpuProfiler {
    #[cfg(feature = "profile")]
    inner: Option<Inner>,
}

impl GpuProfiler {
    /// 空操作实例；用于后台线程还在创建真正的计时器、但绘制已经开始的阶段。
    pub fn disabled() -> Self {
        #[cfg(feature = "profile")]
        {
            Self { inner: None }
        }
        #[cfg(not(feature = "profile"))]
        {
            Self {}
        }
    }

    /// `labels` 是每个测量区间在 Tracy 中显示的 GPU zone 名称，区间数量超过 16 时不启用；
    /// `context_name` 是该 GPU 上下文在 Tracy 中的名称。
    ///
    /// 无 `profile` feature、Tracy 客户端未启动或设备不支持时间戳查询时返回空操作实例。
    pub fn new(
        _device: &Device,
        _queue: &Queue,
        _labels: &'static [&'static str],
        _backend: Backend,
        _context_name: &str,
    ) -> Self {
        #[cfg(feature = "profile")]
        {
            Self {
                inner: Inner::new(_device, _queue, _labels, _backend, _context_name),
            }
        }
        #[cfg(not(feature = "profile"))]
        {
            Self {}
        }
    }

    /// 是否真的在采集 GPU 耗时。
    pub fn is_enabled(&self) -> bool {
        #[cfg(feature = "profile")]
        {
            self.inner.is_some()
        }
        #[cfg(not(feature = "profile"))]
        {
            false
        }
    }

    /// 开始新一帧。回读槽位已满时本帧不采样。
    pub fn begin_frame(&mut self) {
        #[cfg(feature = "profile")]
        if let Some(inner) = &mut self.inner {
            inner.begin_frame();
        }
    }

    /// 标记 `region` 的起点。
    pub fn begin_region(&mut self, encoder: &mut CommandEncoder, region: usize) {
        #[cfg(feature = "profile")]
        if let Some(inner) = &mut self.inner {
            inner.write_timestamp(encoder, region, 0);
        }
        #[cfg(not(feature = "profile"))]
        {
            let _ = (encoder, region);
        }
    }

    /// 标记 `region` 的终点。
    pub fn end_region(&mut self, encoder: &mut CommandEncoder, region: usize) {
        #[cfg(feature = "profile")]
        if let Some(inner) = &mut self.inner {
            inner.write_timestamp(encoder, region, 1);
        }
        #[cfg(not(feature = "profile"))]
        {
            let _ = (encoder, region);
        }
    }

    /// 为本帧各区间分配 GPU zone、解析并复制时间戳；必须在提交编码器之前调用。
    ///
    /// 复制目标缓冲的映射请求由 [`Self::submitted`] 在提交之后发出，避免往仍处于映射状态的
    /// 缓冲写入。
    pub fn finish(&mut self, encoder: &mut CommandEncoder) {
        #[cfg(feature = "profile")]
        if let Some(inner) = &mut self.inner {
            inner.finish(encoder);
        }
        #[cfg(not(feature = "profile"))]
        {
            let _ = encoder;
        }
    }

    /// 提交包含本帧时间戳复制的编码器之后调用，请求回读缓冲映射。
    pub fn submitted(&mut self) {
        #[cfg(feature = "profile")]
        if let Some(inner) = &mut self.inner {
            inner.request_map();
        }
    }

    /// 按提交顺序读取已完成映射的槽位并上传 GPU 时间戳，不等待 GPU。
    pub fn report(&mut self) {
        #[cfg(feature = "profile")]
        if let Some(inner) = &mut self.inner {
            inner.report();
        }
    }
}

#[cfg(feature = "profile")]
struct Inner {
    query_set: QuerySet,
    labels: &'static [&'static str],
    context: GpuContext,
    query_count: u32,
    byte_size: u64,
    slots: [Slot; READBACK_LAG],
    head: usize,
    len: usize,
    /// 已编码但尚未请求映射的槽位；在提交之后才发起映射。
    pending_map: Option<usize>,
    active: bool,
    mask: u32,
    /// 当前 Tracy 连接代号；断开后重新连接时递增。
    connection: u64,
    connected: bool,
}

#[cfg(feature = "profile")]
struct Slot {
    resolve: Buffer,
    map: Buffer,
    mapped: Arc<AtomicBool>,
    /// 本帧已分配、等待上传时间戳的 `(区间, zone)`。
    spans: Vec<(usize, GpuSpan)>,
    /// 创建这些 zone 时的 Tracy 连接代号；0 表示本槽没有上传过 GPU zone。
    ///
    /// 只有连接代号仍然匹配的槽位才能上传时间戳：on-demand 模式下断开期间的
    /// `GpuZoneBegin` 会被丢弃，重连后若再上传这些时间戳会让 profiler 收到未知 query。
    epoch: u64,
}

#[cfg(feature = "profile")]
impl Slot {
    fn new(device: &Device, byte_size: u64) -> Self {
        Self {
            resolve: device.create_buffer(&BufferDescriptor {
                label: Some("gpu profiler resolve"),
                size: byte_size,
                usage: BufferUsages::QUERY_RESOLVE | BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            map: device.create_buffer(&BufferDescriptor {
                label: Some("gpu profiler readback"),
                size: byte_size,
                usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }),
            mapped: Arc::new(AtomicBool::new(false)),
            spans: Vec::new(),
            epoch: 0,
        }
    }
}

#[cfg(feature = "profile")]
impl Inner {
    fn new(
        device: &Device,
        queue: &Queue,
        labels: &'static [&'static str],
        backend: Backend,
        context_name: &str,
    ) -> Option<Self> {
        let required = Features::TIMESTAMP_QUERY | Features::TIMESTAMP_QUERY_INSIDE_ENCODERS;
        if !device.features().contains(required) || labels.is_empty() || labels.len() > 16 {
            return None;
        }
        let query_count = u32::try_from(labels.len() * 2).ok()?;
        let byte_size = u64::from(query_count) * 8;
        let query_set = device.create_query_set(&QuerySetDescriptor {
            label: Some("gpu profiler"),
            ty: QueryType::Timestamp,
            count: query_count,
        });
        let start_timestamp = read_timestamp(device, queue)?;
        let client = Client::running()?;
        let context = client
            .new_gpu_context(
                Some(context_name),
                context_type(backend),
                start_timestamp,
                queue.get_timestamp_period(),
            )
            .ok()?;
        Some(Self {
            query_set,
            labels,
            context,
            query_count,
            byte_size,
            slots: std::array::from_fn(|_| Slot::new(device, byte_size)),
            head: 0,
            len: 0,
            pending_map: None,
            active: false,
            mask: 0,
            connection: 0,
            connected: false,
        })
    }

    /// 刷新 Tracy 连接状态；每次从断开变为已连接时递增连接代号。
    ///
    /// 返回当前连接代号（未连接时为 `None`）。调用频率按帧计，足够捕获手动断开/重连。
    fn refresh_connection(&mut self) -> Option<u64> {
        let connected = Client::is_connected();
        if connected && !self.connected {
            self.connection = self.connection.wrapping_add(1);
        }
        self.connected = connected;
        connected.then_some(self.connection)
    }

    fn begin_frame(&mut self) {
        self.report();
        self.mask = 0;
        self.active = self.len < READBACK_LAG;
    }

    fn write_timestamp(&mut self, encoder: &mut CommandEncoder, region: usize, boundary: u32) {
        if !self.active || region >= self.labels.len() {
            return;
        }
        let index = u32::try_from(region).expect("区间数量不超过 16") * 2 + boundary;
        encoder.write_timestamp(&self.query_set, index);
        self.mask |= 1 << index;
    }

    fn finish(&mut self, encoder: &mut CommandEncoder) {
        if !self.active || self.len >= READBACK_LAG {
            return;
        }
        let connection = self.refresh_connection();
        let Self {
            query_set,
            labels,
            context,
            query_count,
            byte_size,
            slots,
            head,
            len,
            pending_map,
            mask,
            ..
        } = self;
        let index = (*head + *len) % READBACK_LAG;
        let slot = &mut slots[index];
        slot.spans.clear();
        slot.epoch = 0;
        if let Some(epoch) = connection {
            for (region, label) in labels.iter().enumerate() {
                if *mask & (0b11 << (region * 2)) != 0b11 << (region * 2) {
                    continue;
                }
                let Ok(mut span) = context.span_alloc(label, "gpu", file!(), line!()) else {
                    continue;
                };
                span.end_zone();
                slot.spans.push((region, span));
            }
            if !slot.spans.is_empty() {
                slot.epoch = epoch;
            }
        }
        encoder.resolve_query_set(query_set, 0..*query_count, &slot.resolve, 0);
        encoder.copy_buffer_to_buffer(&slot.resolve, 0, &slot.map, 0, *byte_size);
        slot.mapped.store(false, Ordering::Release);
        *pending_map = Some(index);
        *len += 1;
    }

    /// 提交之后才请求映射，避免 copy 的目标缓冲此刻仍处于映射状态。
    fn request_map(&mut self) {
        let Some(index) = self.pending_map.take() else {
            return;
        };
        let slot = &mut self.slots[index];
        let mapped = slot.mapped.clone();
        slot.map.map_async(MapMode::Read, .., move |result| {
            if result.is_ok() {
                mapped.store(true, Ordering::Release);
            }
        });
    }

    fn report(&mut self) {
        let connection = self.refresh_connection();
        let Self {
            slots, head, len, ..
        } = self;
        while *len > 0 {
            let slot = &mut slots[*head];
            if !slot.mapped.load(Ordering::Acquire) {
                break;
            }
            let Ok(mapped) = slot.map.slice(..).get_mapped_range() else {
                break;
            };
            let values = mapped
                .as_chunks::<8>()
                .0
                .iter()
                .map(|bytes| u64::from_ne_bytes(*bytes))
                .collect::<Vec<_>>();
            drop(mapped);
            slot.map.unmap();
            if slot.epoch != 0 && Some(slot.epoch) == connection {
                for (region, span) in &slot.spans {
                    let begin = values[region * 2];
                    let end = values[region * 2 + 1];
                    span.upload_timestamp_start(begin as i64);
                    span.upload_timestamp_end(end as i64);
                }
            }
            slot.spans.clear();
            slot.epoch = 0;
            *head = (*head + 1) % READBACK_LAG;
            *len -= 1;
        }
    }
}

/// 读取一次当前 GPU 时间戳，作为 Tracy GPU 上下文与 CPU 时间的对齐点。
///
/// 会阻塞直到这次提交完成。
#[cfg(feature = "profile")]
fn read_timestamp(device: &Device, queue: &Queue) -> Option<i64> {
    let query_set = device.create_query_set(&QuerySetDescriptor {
        label: Some("gpu profiler start timestamp"),
        ty: QueryType::Timestamp,
        count: 1,
    });
    let resolve = device.create_buffer(&BufferDescriptor {
        label: Some("gpu profiler start resolve"),
        size: 8,
        usage: BufferUsages::QUERY_RESOLVE | BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let map = device.create_buffer(&BufferDescriptor {
        label: Some("gpu profiler start readback"),
        size: 8,
        usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut timestamp_encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("gpu profiler start timestamp"),
    });
    timestamp_encoder.write_timestamp(&query_set, 0);
    timestamp_encoder.resolve_query_set(&query_set, 0..1, &resolve, 0);
    let mut copy_encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("gpu profiler start copy"),
    });
    copy_encoder.copy_buffer_to_buffer(&resolve, 0, &map, 0, 8);
    queue.submit([timestamp_encoder.finish(), copy_encoder.finish()]);

    let mapped = Arc::new(AtomicBool::new(false));
    let flag = mapped.clone();
    map.map_async(MapMode::Read, .., move |result| {
        if result.is_ok() {
            flag.store(true, Ordering::Release);
        }
    });
    device.poll(PollType::wait_indefinitely()).ok()?;
    if !mapped.load(Ordering::Acquire) {
        return None;
    }
    let timestamp = {
        let view = map.slice(..).get_mapped_range().ok()?;
        i64::from_le_bytes((*view).try_into().ok()?)
    };
    map.unmap();
    Some(timestamp)
}

#[cfg(feature = "profile")]
fn context_type(backend: Backend) -> GpuContextType {
    match backend {
        Backend::Vulkan => GpuContextType::Vulkan,
        Backend::Dx12 => GpuContextType::Direct3D12,
        Backend::Gl => GpuContextType::OpenGL,
        _ => GpuContextType::Invalid,
    }
}
