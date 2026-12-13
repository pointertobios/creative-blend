//! 呈现 GPU 的预热、设备创建与参与计算的其它 GPU 枚举。

use std::sync::Arc;

use tokio::runtime::Handle;
use wgpu::{
    Backend, Backends, Device, DeviceDescriptor, Features, Instance, PowerPreference, Queue,
    RequestAdapterOptions,
};

use crate::profile::profile_scope;

/// 呈现层初始化后交给世界任务的 GPU 资源。
pub(crate) struct PresentedGpu {
    pub backend: Backend,
    pub info: wgpu::AdapterInfo,
    pub device: Arc<Device>,
    pub queue: Arc<Queue>,
    /// 其余 GPU 的计算设备；后台线程创建完成后一次性发来。
    pub compute: std::sync::mpsc::Receiver<Vec<ComputeGpu>>,
    /// 色调映射的目标峰值，相对 SDR 白；路径追踪按它逐样本映射。
    pub tone_map_peak: f32,
}

/// 一块参与采样的非呈现 GPU 及其计算设备。
pub(crate) struct ComputeGpu {
    pub name: String,
    pub device: Device,
    pub queue: Queue,
}

/// 窗口就绪前在后台线程创建好的呈现资源；不含表面与交换链。
///
/// [`Presenter::new`](crate::renderer::Presenter::new) 用它跳过实例、适配器与设备的等待；
/// 创建失败或与表面不兼容时退回完整初始化。
pub(crate) struct GpuPrewarm {
    pub(super) instance: Instance,
    pub(super) adapter: wgpu::Adapter,
    pub(super) device: Device,
    pub(super) queue: Queue,
    pub(super) compute: std::sync::mpsc::Receiver<Vec<ComputeGpu>>,
}

impl GpuPrewarm {
    /// 创建呈现 GPU 的实例、适配器与设备；任何一步失败都返回 `None`。
    ///
    /// 选定呈现适配器后立即并行准备其余 GPU 的计算设备。不接触窗口，因此可以在事件循环
    /// 启动前于阻塞线程运行；`handle` 只用于驱动 wgpu 的异步初始化。
    pub(crate) fn create(handle: &Handle) -> Option<Self> {
        let instance = profile_scope!("gpu_prewarm.instance", { Instance::default() });
        let adapter = profile_scope!("gpu_prewarm.adapter", {
            handle
                .block_on(instance.request_adapter(&RequestAdapterOptions {
                    power_preference: PowerPreference::HighPerformance,
                    compatible_surface: None,
                    force_fallback_adapter: false,
                    ..Default::default()
                }))
                .ok()?
        });
        let info = adapter.get_info();
        // GL 的实例与其表面上下文有线程亲和性，仍留在事件循环线程完整初始化。
        if info.backend == Backend::Gl {
            return None;
        }
        let compute = spawn_compute_devices(handle, instance.clone(), info);
        let (device, queue) = profile_scope!("gpu_prewarm.device", {
            handle
                .block_on(adapter.request_device(&presentation_device_descriptor(&adapter)))
                .ok()?
        });
        Some(Self {
            instance,
            adapter,
            device,
            queue,
            compute,
        })
    }
}

/// 启用 `profile` 且适配器支持时请求 GPU 计时特性，否则不请求。
fn timestamp_features(adapter: &wgpu::Adapter) -> Features {
    if !cfg!(feature = "profile") {
        return Features::empty();
    }
    let timestamp_queries = Features::TIMESTAMP_QUERY | Features::TIMESTAMP_QUERY_INSIDE_ENCODERS;
    if adapter.features().contains(timestamp_queries) {
        timestamp_queries
    } else {
        Features::empty()
    }
}

/// 后端优劣排序：同一物理设备有多个后端时优先选择可做计算、成熟度更高的后端。
pub(super) fn backend_rank(backend: Backend) -> u8 {
    match backend {
        Backend::Vulkan => 4,
        Backend::Dx12 => 3,
        Backend::Metal => 2,
        Backend::Gl => 1,
        _ => 0,
    }
}

/// 呈现设备的创建参数：路径追踪一次绑定 12 个存储缓冲，超过 WebGPU 默认的 8 个。
pub(super) fn presentation_device_descriptor(adapter: &wgpu::Adapter) -> DeviceDescriptor<'_> {
    let mut limits = wgpu::Limits::default();
    limits.max_storage_buffers_per_shader_stage = adapter
        .limits()
        .max_storage_buffers_per_shader_stage
        .max(12);
    DeviceDescriptor {
        label: Some("cbl"),
        required_features: timestamp_features(adapter),
        required_limits: limits,
        ..Default::default()
    }
}

/// 在阻塞线程上枚举其余 GPU 并创建计算设备；结果通过返回的接收端交给世界任务。
pub(super) fn spawn_compute_devices(
    handle: &Handle,
    instance: Instance,
    presenting: wgpu::AdapterInfo,
) -> std::sync::mpsc::Receiver<Vec<ComputeGpu>> {
    let (sender, receiver) = std::sync::mpsc::channel();
    let task_handle = handle.clone();
    handle.spawn_blocking(move || {
        let devices = profile_scope!("gpu_prewarm.compute", {
            let mut devices = Vec::new();
            for (name, adapter) in profile_scope!("gpu_prewarm.compute.enumerate", {
                compute_adapters(&instance, &presenting, &task_handle)
            }) {
                match create_worker_device(&adapter, &task_handle) {
                    Some((device, queue)) => devices.push(ComputeGpu {
                        name,
                        device,
                        queue,
                    }),
                    None => log::warn!("适配器 {name} 不满足路径追踪限制，暂不参与计算"),
                }
            }
            devices
        });
        let _ = sender.send(devices);
    });
    receiver
}

/// 枚举呈现设备之外可用于路径追踪的 GPU。
///
/// 会在阻塞线程上枚举所有适配器，因此只应由世界任务在初始化时调用。
fn compute_adapters(
    instance: &Instance,
    presenting: &wgpu::AdapterInfo,
    handle: &Handle,
) -> Vec<(String, wgpu::Adapter)> {
    let enumerated = handle.block_on(instance.enumerate_adapters(Backends::all()));
    let infos: Vec<wgpu::AdapterInfo> = enumerated
        .iter()
        .map(|adapter| adapter.get_info())
        .collect();
    let selected = select_compute_adapters(&infos, presenting);
    let mut adapters: Vec<Option<wgpu::Adapter>> = enumerated.into_iter().map(Some).collect();
    selected
        .into_iter()
        .filter_map(|index| {
            adapters[index]
                .take()
                .map(|adapter| (infos[index].name.clone(), adapter))
        })
        .collect()
}

/// 从枚举出的适配器里挑出参与路径追踪的索引。
///
/// 同一物理设备可能被多个后端枚举（如 Vulkan 与 DX12），因此按 `(vendor, device)` 分组，
/// 每组只保留后端最优的那一份枚举；同一后端会为组内每一块物理卡各列一项，所以选中后端的
/// 成员全部保留，只排除呈现设备本身。`same_adapter` 优先用 PCI 总线地址识别呈现设备，
/// 因此同型号的另一块卡不会被误删。
pub(super) fn select_compute_adapters(
    adapters: &[wgpu::AdapterInfo],
    presenting: &wgpu::AdapterInfo,
) -> Vec<usize> {
    let mut groups: Vec<((u32, u32), Vec<usize>)> = Vec::new();
    for (index, info) in adapters.iter().enumerate() {
        let key = (info.vendor, info.device);
        match groups.iter_mut().find(|(group_key, _)| *group_key == key) {
            Some((_, members)) => members.push(index),
            None => groups.push((key, vec![index])),
        }
    }

    let mut selected = Vec::new();
    for (_, members) in groups {
        let Some(backend) = members
            .iter()
            .map(|&index| adapters[index].backend)
            .filter(|backend| matches!(backend, Backend::Vulkan | Backend::Metal | Backend::Dx12))
            .max_by_key(|backend| backend_rank(*backend))
        else {
            log::warn!(
                "适配器 {} 后端不支持计算，暂不参与计算",
                adapters[members[0]].name
            );
            continue;
        };
        // 拿不到 PCI 地址时同型号多卡无法互相区分，最多只跳过其中一份呈现副本。
        let mut skipped_presenting = false;
        for index in members {
            let info = &adapters[index];
            if info.backend != backend {
                continue;
            }
            if !skipped_presenting && same_adapter(info, presenting) {
                skipped_presenting = true;
                continue;
            }
            selected.push(index);
        }
    }
    selected.sort_unstable();
    selected
}

/// 两个适配器信息是否描述同一块物理 GPU。
///
/// 优先比较 PCI 总线地址，因此同一块卡的不同后端副本也算同一设备；拿不到总线地址时
/// 退回 `backend + device + name`。
pub(super) fn same_adapter(left: &wgpu::AdapterInfo, right: &wgpu::AdapterInfo) -> bool {
    if !left.device_pci_bus_id.is_empty() && !right.device_pci_bus_id.is_empty() {
        return left.device_pci_bus_id == right.device_pci_bus_id;
    }
    left.backend == right.backend && left.device == right.device && left.name == right.name
}

/// 为一块参与采样的显卡创建计算设备；不满足路径追踪资源限制时返回 `None`。
fn create_worker_device(adapter: &wgpu::Adapter, handle: &Handle) -> Option<(Device, Queue)> {
    let adapter_limits = adapter.limits();
    if adapter_limits.max_storage_buffers_per_shader_stage < 12 {
        return None;
    }
    let limits = wgpu::Limits {
        max_storage_buffers_per_shader_stage: adapter_limits.max_storage_buffers_per_shader_stage,
        max_storage_buffer_binding_size: adapter_limits.max_storage_buffer_binding_size,
        max_buffer_size: adapter_limits.max_buffer_size,
        ..Default::default()
    };
    handle
        .block_on(adapter.request_device(&DeviceDescriptor {
            label: Some("cbl worker"),
            required_features: timestamp_features(adapter),
            required_limits: limits,
            ..Default::default()
        }))
        .ok()
}
