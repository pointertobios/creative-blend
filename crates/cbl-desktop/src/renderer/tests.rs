use super::{
    gpu::{backend_rank, same_adapter, select_compute_adapters},
    scene::{presentation_target, scene_buffer_format, tone_map_peak},
    validate_wgsl,
};
use wgpu::{
    Backend, CompositeAlphaMode, DisplayHdrInfo, DisplayHeadroom, PresentMode, SurfaceCapabilities,
    SurfaceColorSpace, SurfaceColorSpaces, SurfaceFormatCapabilities, TextureFormat,
    TextureFormatFeatureFlags, TextureFormatFeatures, TextureUsages,
};

#[test]
fn path_tracing_presentation_shader_is_valid() {
    validate_wgsl(include_str!("present.wgsl"));
}

#[test]
fn backdrop_shader_is_valid() {
    validate_wgsl(include_str!("backdrop.wgsl"));
}

#[test]
fn output_shader_is_valid() {
    validate_wgsl(include_str!("output.wgsl"));
}

#[test]
fn tone_map_peak_prefers_display_headroom() {
    let display = DisplayHdrInfo {
        headroom: Some(DisplayHeadroom {
            current: Some(2.5),
            ..Default::default()
        }),
        ..Default::default()
    };
    assert_eq!(tone_map_peak(SurfaceColorSpace::Bt2100Pq, &display), 2.5);
    assert_eq!(
        tone_map_peak(SurfaceColorSpace::Bt2100Pq, &DisplayHdrInfo::default()),
        4.0
    );
    assert_eq!(
        tone_map_peak(SurfaceColorSpace::Srgb, &DisplayHdrInfo::default()),
        1.0
    );
}

#[test]
fn backend_rank_prefers_compute_capable_backends() {
    assert!(backend_rank(Backend::Vulkan) > backend_rank(Backend::Dx12));
    assert!(backend_rank(Backend::Dx12) > backend_rank(Backend::Metal));
    assert!(backend_rank(Backend::Metal) > backend_rank(Backend::Gl));
}

fn adapter_info(name: &str, backend: Backend, bus_id: &str) -> wgpu::AdapterInfo {
    let mut info = wgpu::AdapterInfo::new(wgpu::DeviceType::DiscreteGpu, backend);
    info.name = name.to_owned();
    info.vendor = 0x10de;
    info.device = 0x2684;
    info.device_pci_bus_id = bus_id.to_owned();
    info
}

#[test]
fn identical_gpus_with_distinct_pci_addresses_are_both_used() {
    let presenting = adapter_info("GeForce RTX 4090", Backend::Vulkan, "0000:01:00.0");
    let other = adapter_info("GeForce RTX 4090", Backend::Vulkan, "0000:02:00.0");
    let adapters = [presenting.clone(), other];

    assert!(!same_adapter(&adapters[0], &adapters[1]));
    assert_eq!(
        select_compute_adapters(&adapters, &presenting),
        [1],
        "呈现设备之外的同一型号显卡必须参与计算"
    );
}

#[test]
fn one_gpu_exposed_by_two_backends_is_not_used_for_compute() {
    let presenting = adapter_info("GeForce RTX 4090", Backend::Vulkan, "0000:01:00.0");
    let dx12 = adapter_info("GeForce RTX 4090", Backend::Dx12, "0000:01:00.0");
    let adapters = [presenting.clone(), dx12];

    assert!(same_adapter(&adapters[0], &adapters[1]));
    assert!(
        select_compute_adapters(&adapters, &presenting).is_empty(),
        "同一块卡的另一后端副本不应重复参与计算"
    );
}

#[test]
fn adapters_without_pci_addresses_skip_only_one_presenting_copy() {
    let presenting = adapter_info("GeForce RTX 4090", Backend::Dx12, "");
    let other = adapter_info("GeForce RTX 4090", Backend::Dx12, "");
    let adapters = [presenting.clone(), other];

    assert_eq!(
        select_compute_adapters(&adapters, &presenting),
        [1],
        "无法区分同型号多卡时不能把整组都丢掉"
    );
}

#[test]
fn adapters_without_pci_addresses_fall_back_to_backend_and_name() {
    let first = adapter_info("Adapter", Backend::Vulkan, "");
    let second = adapter_info("Adapter", Backend::Vulkan, "");
    let other = adapter_info("Other", Backend::Vulkan, "");

    assert!(same_adapter(&first, &second));
    assert!(!same_adapter(&first, &other));
}

fn capabilities(entries: &[(TextureFormat, SurfaceColorSpaces)]) -> SurfaceCapabilities {
    SurfaceCapabilities {
        formats: entries.iter().map(|(format, _)| *format).collect(),
        format_capabilities: entries
            .iter()
            .map(|&(format, color_spaces)| SurfaceFormatCapabilities {
                format,
                color_spaces,
            })
            .collect(),
        present_modes: vec![PresentMode::Fifo],
        alpha_modes: vec![CompositeAlphaMode::Opaque],
        usages: TextureUsages::RENDER_ATTACHMENT,
    }
}

#[test]
fn presentation_target_prefers_hdr10() {
    let caps = capabilities(&[
        (
            TextureFormat::Rgba16Float,
            SurfaceColorSpaces::EXTENDED_SRGB_LINEAR,
        ),
        (
            TextureFormat::Rgb10a2Unorm,
            SurfaceColorSpaces::SRGB | SurfaceColorSpaces::BT2100_PQ,
        ),
    ]);

    assert_eq!(
        presentation_target(&caps, true),
        Some((TextureFormat::Rgb10a2Unorm, SurfaceColorSpace::Bt2100Pq))
    );
}

#[test]
fn presentation_target_uses_scrgb_without_pq() {
    let caps = capabilities(&[
        (
            TextureFormat::Rgba16Float,
            SurfaceColorSpaces::EXTENDED_SRGB_LINEAR,
        ),
        (TextureFormat::Bgra8UnormSrgb, SurfaceColorSpaces::SRGB),
    ]);

    assert_eq!(
        presentation_target(&caps, true),
        Some((
            TextureFormat::Rgba16Float,
            SurfaceColorSpace::ExtendedSrgbLinear
        ))
    );
}

#[test]
fn presentation_target_falls_back_to_srgb_surface() {
    let caps = capabilities(&[
        (TextureFormat::Bgra8Unorm, SurfaceColorSpaces::SRGB),
        (TextureFormat::Bgra8UnormSrgb, SurfaceColorSpaces::SRGB),
    ]);

    assert_eq!(
        presentation_target(&caps, true),
        Some((TextureFormat::Bgra8UnormSrgb, SurfaceColorSpace::Auto))
    );
    assert_eq!(presentation_target(&capabilities(&[]), true), None);
}

#[test]
fn presentation_target_stays_sdr_without_hdr_scene_range() {
    let caps = capabilities(&[(
        TextureFormat::Rgb10a2Unorm,
        SurfaceColorSpaces::SRGB | SurfaceColorSpaces::BT2100_PQ,
    )]);

    assert_eq!(
        presentation_target(&caps, false),
        Some((TextureFormat::Rgb10a2Unorm, SurfaceColorSpace::Auto))
    );
}

#[test]
fn scene_buffer_keeps_hdr_range_only_when_blendable() {
    let supported = TextureFormatFeatures {
        allowed_usages: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
        flags: TextureFormatFeatureFlags::BLENDABLE,
    };
    assert_eq!(scene_buffer_format(supported), TextureFormat::Rgba16Float);

    let unblendable = TextureFormatFeatures {
        allowed_usages: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
        flags: TextureFormatFeatureFlags::empty(),
    };
    assert_eq!(scene_buffer_format(unblendable), TextureFormat::Rgba8Unorm);
}
