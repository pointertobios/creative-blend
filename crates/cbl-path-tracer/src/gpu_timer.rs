//! 基于 timestamp query 的 GPU 阶段耗时测量。
//!
//! 设备支持 `TIMESTAMP_QUERY` 与 `TIMESTAMP_QUERY_INSIDE_ENCODERS` 时，始终测量每个区间的
//! GPU 耗时并以 [`GpuFrameTiming`] 返回，供分块预测器记住真实单块耗时；启用 `profile`
//! feature 且 Tracy 客户端已连接时，同一批时间戳还会作为 GPU zone 上传到 Tracy。
//!
//! `begin_region`/`end_region` 在编码器上写入时间戳，`finish` 把时间戳解析、复制到回读
//! 缓冲，提交之后由 `submitted` 请求异步映射，`report` 按提交顺序读取耗时。回读缓冲按
//! [`READBACK_LAG`] 个槽位轮转，因此 `report` 不会阻塞渲染线程。

use std::{
    collections::VecDeque,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use wgpu::{
    Backend, Buffer, BufferDescriptor, BufferUsages, CommandEncoder, Device, Features, MapMode,
    QuerySet, QuerySetDescriptor, QueryType, Queue,
};

#[cfg(feature = "profile")]
use tracy_client::{Client, GpuContext, GpuContextType, GpuSpan};

use crate::profile::profile_scope;
#[cfg(feature = "profile")]
use wgpu::PollType;

/// GPU 测量区间，启用 `profile` feature 时在 Tracy 中显示为同名 GPU zone。
pub struct GpuRegion {
    #[cfg(feature = "profile")]
    pub location: &'static tracy_client::SpanLocation,
}

/// 定义一组 GPU 测量区间，返回 `&'static [GpuRegion]`。
///
/// 每个区间的 Tracy 源位置只在首次使用时初始化一次，之后每次采样都复用同一个静态位置。
#[cfg(feature = "profile")]
#[macro_export]
macro_rules! gpu_regions {
    ($($name:literal),+ $(,)?) => {{
        static REGIONS: ::std::sync::LazyLock<Vec<$crate::GpuRegion>> =
            ::std::sync::LazyLock::new(|| {
                vec![$(
                    $crate::GpuRegion { location: ::tracy_client::span_location!($name) }
                ),+]
            });
        &REGIONS[..]
    }};
}

/// 定义一组 GPU 测量区间，返回 `&'static [GpuRegion]`。
#[cfg(not(feature = "profile"))]
#[macro_export]
macro_rules! gpu_regions {
    ($($name:literal),+ $(,)?) => {{
        static REGIONS: ::std::sync::LazyLock<Vec<$crate::GpuRegion>> =
            ::std::sync::LazyLock::new(|| {
                vec![$({
                    let _ = $name;
                    $crate::GpuRegion {}
                }),+]
            });
        &REGIONS[..]
    }};
}

/// 回读槽位数量；同时在路上的 GPU 帧最多这么多。非呈现设备会一次排入多个分块，
/// 槽位要覆盖这些尚未读取的提交。
const READBACK_LAG: usize = 32;

/// 一次已完成的 GPU 计时采样：各区间耗时与整帧从首个区间开始到末个区间结束的总跨度。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GpuFrameTiming {
    pub regions: Vec<Option<Duration>>,
    pub span: Option<Duration>,
}

pub struct GpuProfiler {
    inner: Option<Inner>,
}

impl GpuProfiler {
    /// 空操作实例；用于后台线程还在创建真正的计时器、但绘制已经开始的阶段。
    pub fn disabled() -> Self {
        Self { inner: None }
    }

    /// `regions` 是每个测量区间；区间数量超过 16 或设备不支持时间戳查询时不启用；
    /// `context_name` 是该 GPU 在 Tracy 中的上下文名称。
    pub fn new(
        device: &Device,
        queue: &Queue,
        regions: &'static [GpuRegion],
        backend: Backend,
        context_name: &str,
    ) -> Self {
        Self {
            inner: Inner::new(device, queue, regions, backend, context_name),
        }
    }

    /// 是否正在采集 GPU 时钟戳耗时。
    pub fn is_timing(&self) -> bool {
        self.inner.is_some()
    }

    /// 开始新一帧并返回本帧是否会被采样；回读槽位已满时本帧不采样。
    ///
    /// 调用方据此决定是否把本帧的附加信息（如分块行数）排入待配对队列。
    pub fn begin_frame(&mut self) -> bool {
        let Some(inner) = &mut self.inner else {
            return false;
        };
        profile_scope!("gpu_profiler.begin_frame");
        inner.begin_frame();
        inner.active
    }

    /// 标记 `region` 的起点。
    pub fn begin_region(&mut self, encoder: &mut CommandEncoder, region: usize) {
        if let Some(inner) = &mut self.inner {
            inner.write_timestamp(encoder, region, 0);
        }
    }

    /// 标记 `region` 的终点。
    pub fn end_region(&mut self, encoder: &mut CommandEncoder, region: usize) {
        if let Some(inner) = &mut self.inner {
            inner.write_timestamp(encoder, region, 1);
        }
    }

    /// 解析并复制本帧时间戳；必须在提交编码器之前调用。
    ///
    /// 复制目标缓冲的映射请求由 [`Self::submitted`] 在提交之后发出，避免往仍处于映射状态的
    /// 缓冲写入。
    pub fn finish(&mut self, encoder: &mut CommandEncoder) {
        if let Some(inner) = &mut self.inner {
            profile_scope!("gpu_profiler.finish");
            inner.finish(encoder);
        }
    }

    /// 提交包含本帧时间戳复制的编码器之后调用，请求回读缓冲映射。
    pub fn submitted(&mut self) {
        if let Some(inner) = &mut self.inner {
            profile_scope!("gpu_profiler.submitted");
            inner.request_map();
        }
    }

    /// 按提交顺序读取已完成映射的槽位并记录耗时，不等待 GPU。
    pub fn report(&mut self) {
        if let Some(inner) = &mut self.inner {
            profile_scope!("gpu_profiler.report");
            inner.report();
        }
    }

    /// 取出所有已就绪的计时采样；内部会先尝试读取一次映射。
    pub fn take_timings(&mut self) -> Vec<GpuFrameTiming> {
        let Some(inner) = &mut self.inner else {
            return Vec::new();
        };
        profile_scope!("gpu_profiler.take_timings");
        inner.report();
        inner.completed.drain(..).collect()
    }
}

struct Inner {
    query_set: QuerySet,
    regions: &'static [GpuRegion],
    query_count: u32,
    byte_size: u64,
    period_ns: f64,
    slots: [Slot; READBACK_LAG],
    head: usize,
    len: usize,
    /// 已编码但尚未请求映射的槽位；在提交之后才发起映射。
    pending_map: Option<usize>,
    active: bool,
    mask: u32,
    completed: VecDeque<GpuFrameTiming>,
    #[cfg(feature = "profile")]
    context: Option<GpuContext>,
    /// 当前 Tracy 连接代号；断开后重新连接时递增。
    #[cfg(feature = "profile")]
    connection: u64,
    #[cfg(feature = "profile")]
    connected: bool,
}

struct Slot {
    resolve: Buffer,
    map: Buffer,
    mapped: Arc<AtomicBool>,
    mask: u32,
    /// 本帧已分配、等待上传时间戳的 `(区间, zone)`。
    #[cfg(feature = "profile")]
    spans: Vec<(usize, GpuSpan)>,
    /// 创建这些 zone 时的 Tracy 连接代号；0 表示本槽没有上传过 GPU zone。
    ///
    /// 只有连接代号仍然匹配的槽位才能上传时间戳：on-demand 模式下断开期间的
    /// `GpuZoneBegin` 会被丢弃，重连后若再上传这些时间戳会让 profiler 收到未知 query。
    #[cfg(feature = "profile")]
    epoch: u64,
}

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
            mask: 0,
            #[cfg(feature = "profile")]
            spans: Vec::new(),
            #[cfg(feature = "profile")]
            epoch: 0,
        }
    }
}

impl Inner {
    fn new(
        device: &Device,
        queue: &Queue,
        regions: &'static [GpuRegion],
        backend: Backend,
        context_name: &str,
    ) -> Option<Self> {
        let required = Features::TIMESTAMP_QUERY | Features::TIMESTAMP_QUERY_INSIDE_ENCODERS;
        if !device.features().contains(required) || regions.is_empty() || regions.len() > 16 {
            return None;
        }
        let period_ns = f64::from(queue.get_timestamp_period());
        if !(period_ns > 0.0) {
            return None;
        }
        let query_count = u32::try_from(regions.len() * 2).ok()?;
        let byte_size = u64::from(query_count) * 8;
        let query_set = device.create_query_set(&QuerySetDescriptor {
            label: Some("gpu profiler"),
            ty: QueryType::Timestamp,
            count: query_count,
        });
        #[cfg(feature = "profile")]
        let context = Client::running().and_then(|client| {
            let start_timestamp = read_timestamp(device, queue)?;
            client
                .new_gpu_context(
                    Some(context_name),
                    context_type(backend),
                    start_timestamp,
                    queue.get_timestamp_period(),
                )
                .ok()
        });
        #[cfg(not(feature = "profile"))]
        let _ = (backend, context_name);
        Some(Self {
            query_set,
            regions,
            query_count,
            byte_size,
            period_ns,
            slots: std::array::from_fn(|_| Slot::new(device, byte_size)),
            head: 0,
            len: 0,
            pending_map: None,
            active: false,
            mask: 0,
            completed: VecDeque::new(),
            #[cfg(feature = "profile")]
            context,
            #[cfg(feature = "profile")]
            connection: 0,
            #[cfg(feature = "profile")]
            connected: false,
        })
    }

    /// 刷新 Tracy 连接状态；每次从断开变为已连接时递增连接代号。
    ///
    /// 只有存在 Tracy GPU 上下文时才返回连接代号；调用频率按帧计，足够捕获手动断开/重连。
    #[cfg(feature = "profile")]
    fn refresh_connection(&mut self) -> Option<u64> {
        if self.context.is_none() {
            return None;
        }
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
        if !self.active || region >= self.regions.len() {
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
        #[cfg(feature = "profile")]
        let connection = self.refresh_connection();
        let Self {
            query_set,
            regions,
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
        slot.mask = *mask;
        #[cfg(not(feature = "profile"))]
        let _ = regions;
        #[cfg(feature = "profile")]
        {
            slot.spans.clear();
            slot.epoch = 0;
            if let (Some(epoch), Some(context)) = (connection, self.context.as_ref()) {
                for (region, descriptor) in regions.iter().enumerate() {
                    if *mask & (0b11 << (region * 2)) != 0b11 << (region * 2) {
                        continue;
                    }
                    let Ok(mut span) = context.span(descriptor.location) else {
                        continue;
                    };
                    span.end_zone();
                    slot.spans.push((region, span));
                }
                if !slot.spans.is_empty() {
                    slot.epoch = epoch;
                }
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
        #[cfg(feature = "profile")]
        let connection = self.refresh_connection();
        while self.len > 0 {
            let slot = &mut self.slots[self.head];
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
            let timing = timing_from_values(&values, self.regions.len(), self.period_ns, slot.mask);
            #[cfg(feature = "profile")]
            if slot.epoch != 0 && Some(slot.epoch) == connection {
                for (region, span) in &slot.spans {
                    let begin = values[region * 2];
                    let end = values[region * 2 + 1];
                    span.upload_timestamp_start(begin as i64);
                    span.upload_timestamp_end(end as i64);
                }
            }
            #[cfg(feature = "profile")]
            {
                slot.spans.clear();
                slot.epoch = 0;
            }
            self.completed.push_back(timing);
            self.head = (self.head + 1) % READBACK_LAG;
            self.len -= 1;
        }
    }
}

fn timing_from_values(values: &[u64], regions: usize, period_ns: f64, mask: u32) -> GpuFrameTiming {
    let mut durations = vec![None; regions];
    let mut earliest: Option<u64> = None;
    let mut latest: Option<u64> = None;
    for region in 0..regions.min(values.len() / 2) {
        let pair = 0b11 << (region * 2);
        if mask & pair != pair {
            continue;
        }
        let begin = values[region * 2];
        let end = values[region * 2 + 1];
        if end >= begin {
            durations[region] = Some(nanoseconds_to_duration(end - begin, period_ns));
        }
        earliest = Some(earliest.map_or(begin, |value| value.min(begin)));
        latest = Some(latest.map_or(end, |value| value.max(end)));
    }
    let span = match (earliest, latest) {
        (Some(begin), Some(end)) if end >= begin => {
            Some(nanoseconds_to_duration(end - begin, period_ns))
        }
        _ => None,
    };
    GpuFrameTiming {
        regions: durations,
        span,
    }
}

fn nanoseconds_to_duration(ticks: u64, period_ns: f64) -> Duration {
    Duration::from_secs_f64(ticks as f64 * period_ns / 1_000_000_000.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timing_skips_unwritten_regions_and_computes_the_span() {
        let mask = 0b11 | (0b11 << 4);
        let values = [100_u64, 300, 0, 0, 400, 1000];
        let timing = timing_from_values(&values, 3, 10.0, mask);
        assert_eq!(timing.regions[0], Some(Duration::from_nanos(2000)));
        assert_eq!(timing.regions[1], None);
        assert_eq!(timing.regions[2], Some(Duration::from_nanos(6000)));
        assert_eq!(timing.span, Some(Duration::from_nanos(9000)));
    }

    #[test]
    fn invalid_timestamp_pairs_are_ignored() {
        let timing = timing_from_values(&[200, 100], 1, 1.0, 0b11);
        assert_eq!(timing.regions[0], None);
        assert_eq!(timing.span, None);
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
