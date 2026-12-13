//! 呈现目标：线性 HDR 场景缓冲、表面色彩空间与色调映射峰值的选择。

use wgpu::{
    BindGroup, BindGroupLayout, BindingResource, DisplayHdrInfo, Extent3d, SurfaceCapabilities,
    SurfaceColorSpace, SurfaceColorSpaces, Texture, TextureDescriptor, TextureDimension,
    TextureFormat, TextureFormatFeatureFlags, TextureFormatFeatures, TextureUsages, TextureView,
    TextureViewDescriptor,
};

/// 呈现前的线性 HDR 画面缓冲。
///
/// 路径追踪、覆盖层与界面都画到这张缓冲上，混合发生在保留完整范围的线性空间；最后由输出
/// 管线一次性编码成表面色彩空间要求的信号，各管线不再各自做色彩空间转换。
pub(super) struct SceneTarget {
    _texture: Texture,
    pub(super) view: TextureView,
    pub(super) bind_group: BindGroup,
}

impl SceneTarget {
    pub(super) fn new(
        device: &wgpu::Device,
        layout: &BindGroupLayout,
        format: TextureFormat,
        width: u32,
        height: u32,
    ) -> Self {
        let texture = device.create_texture(&TextureDescriptor {
            label: Some("linear HDR scene"),
            size: Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = texture.create_view(&TextureViewDescriptor::default());
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("linear HDR scene"),
            layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: BindingResource::TextureView(&view),
            }],
        });
        Self {
            _texture: texture,
            view,
            bind_group,
        }
    }
}

/// 场景缓冲的格式：优先保留完整动态范围的 16 位浮点，不能作为混合目标时退回 8 位。
pub(super) fn scene_buffer_format(rgba16f: TextureFormatFeatures) -> TextureFormat {
    let usages = TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING;
    if rgba16f.allowed_usages.contains(usages)
        && rgba16f.flags.contains(TextureFormatFeatureFlags::BLENDABLE)
    {
        TextureFormat::Rgba16Float
    } else {
        TextureFormat::Rgba8Unorm
    }
}

/// 表面呈现用的纹理格式与色彩空间，按画面质量从高到低选择。
///
/// 首选 HDR10：`Rgb10a2Unorm` + `Bt2100Pq`，10 位、BT.2020 色域、PQ 绝对亮度。其次 scRGB：
/// `Rgba16Float` + `ExtendedSrgbLinear`，sRGB 基色的线性扩展范围。都不支持时退回 sRGB 格式的
/// SDR 输出。`hdr_range` 为 `false`（场景缓冲存不下超过 `1.0` 的值）时 HDR 色彩空间没有意义，
/// 直接走 SDR。表面与适配器不兼容（没有任何可用格式）时返回 `None`。
pub(super) fn presentation_target(
    caps: &SurfaceCapabilities,
    hdr_range: bool,
) -> Option<(TextureFormat, SurfaceColorSpace)> {
    if hdr_range && let Some(format) = pq_format(caps) {
        return Some((format, SurfaceColorSpace::Bt2100Pq));
    }
    if hdr_range
        && caps
            .color_spaces(TextureFormat::Rgba16Float)
            .contains(SurfaceColorSpaces::EXTENDED_SRGB_LINEAR)
    {
        return Some((
            TextureFormat::Rgba16Float,
            SurfaceColorSpace::ExtendedSrgbLinear,
        ));
    }
    caps.formats
        .iter()
        .find(|format| format.has_srgb_suffix())
        .or_else(|| caps.formats.first())
        .map(|&format| (format, SurfaceColorSpace::Auto))
}

/// 能承载 PQ 的表面格式：10 位整型是标准载体，优先选它，其余按驱动报告的顺序。
fn pq_format(caps: &SurfaceCapabilities) -> Option<TextureFormat> {
    let pq = SurfaceColorSpaces::BT2100_PQ;
    if caps.color_spaces(TextureFormat::Rgb10a2Unorm).contains(pq) {
        return Some(TextureFormat::Rgb10a2Unorm);
    }
    caps.format_capabilities
        .iter()
        .find(|format| format.color_spaces.contains(pq))
        .map(|format| format.format)
}

/// 输出着色器里把线性场景缓冲编码成目标色彩空间的入口。
pub(super) fn output_entry_point(color_space: SurfaceColorSpace) -> &'static str {
    match color_space {
        SurfaceColorSpace::Bt2100Pq => "fs_pq",
        _ => "fs_linear",
    }
}

/// BT.2408 的图形参考白亮度，nits；线性辐射 `1.0` 按它换算成绝对亮度。
pub(super) const SDR_WHITE_NITS: f32 = 203.0;

/// 拿不到显示余量时，HDR 输出按 4 倍 SDR 白的目标峰值做色调映射。
const DEFAULT_HDR_PEAK: f32 = 4.0;
/// 色调映射峰值的上限，避免异常余量把画面压得过暗。
const MAX_TONE_MAP_PEAK: f32 = 16.0;

/// 色调映射的目标峰值，相对 SDR 白。
///
/// 优先用系统报告的显示余量；拿不到时 SDR 输出按 `1.0`，HDR 输出按 [`DEFAULT_HDR_PEAK`]，
/// 否则 HDR 信号只能压到 SDR 白。峰值在初始化时确定，之后不随系统 HDR 开关变化。
pub(super) fn tone_map_peak(color_space: SurfaceColorSpace, display: &DisplayHdrInfo) -> f32 {
    let fallback = if color_space.is_hdr() {
        DEFAULT_HDR_PEAK
    } else {
        1.0
    };
    display
        .tone_map_headroom()
        .unwrap_or(fallback)
        .clamp(1.0, MAX_TONE_MAP_PEAK)
}
