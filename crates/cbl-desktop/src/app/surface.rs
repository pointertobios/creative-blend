//! 呈现层与表面取图：后台取图任务、表面尺寸重建与刷新节奏估计。

use std::{
    sync::{Arc, RwLock},
    time::{Duration, Instant},
};

use wgpu::CurrentSurfaceTexture;
use winit::{event_loop::EventLoopProxy, window::Window};

use crate::{
    profile::{self, profile_scope},
    renderer::{GpuPrewarm, Presenter, UserEvent},
};

use super::App;

/// 拿不到显示器刷新率时按 60 Hz 计算刷新周期。
const DEFAULT_PRESENT_INTERVAL: Duration = Duration::from_micros(16_667);
/// 交换链节奏估计接受的间隔范围：低于下限的多半是同一帧里的连续取图，
/// 高于上限的多半是被卡顿或最小化拖慢的间隔。
const MIN_SWAPCHAIN_INTERVAL: Duration = Duration::from_millis(4);
const MAX_SWAPCHAIN_INTERVAL: Duration = Duration::from_millis(40);
/// 取图超时或被遮挡后的重试间隔。
pub(super) const SURFACE_RETRY_DELAY: Duration = Duration::from_millis(100);

/// 呈现层与表面取图状态。
pub(super) struct SurfaceState {
    pub(super) presenter: Option<Presenter>,
    /// 显示刷新周期；世界任务按它算路径追踪的排队上限。
    pub(super) interval: Arc<RwLock<Duration>>,
    /// 供后台取图任务把结果送回事件循环；单元测试不创建窗口时为 `None`。
    pub(super) proxy: Option<EventLoopProxy<UserEvent>>,
    /// 后台取图任务是否正在进行。
    pub(super) acquiring: bool,
    /// 已取到、等待下次重绘呈现的表面纹理。
    pub(super) acquired: Option<CurrentSurfaceTexture>,
    /// 有取图任务或纹理尚未处理时推迟应用的窗口尺寸。
    pub(super) pending_resize: Option<(u32, u32)>,
    /// 取图超时或被遮挡后的重试时刻。
    pub(super) retry_at: Option<Instant>,
    /// 窗口就绪前在后台线程预热的呈现资源；`resumed` 里取出等待。
    prewarm: Option<std::sync::mpsc::Receiver<Option<GpuPrewarm>>>,
    /// 实测的交换链节奏（相邻两次取图的间隔），优先于平台报告的刷新率。
    swapchain_interval: Option<Duration>,
    /// 上一次取到表面纹理的时刻，用于测量交换链节奏。
    last_acquire_at: Option<Instant>,
}

impl SurfaceState {
    pub(super) fn new(
        proxy: Option<EventLoopProxy<UserEvent>>,
        prewarm: Option<std::sync::mpsc::Receiver<Option<GpuPrewarm>>>,
    ) -> Self {
        Self {
            presenter: None,
            interval: Arc::new(RwLock::new(DEFAULT_PRESENT_INTERVAL)),
            proxy,
            acquiring: false,
            acquired: None,
            pending_resize: None,
            retry_at: None,
            prewarm,
            swapchain_interval: None,
            last_acquire_at: None,
        }
    }

    /// 等预热完成并取出呈现资源。
    pub(super) fn take_prewarm(&mut self) -> Option<GpuPrewarm> {
        self.prewarm
            .take()
            .and_then(|receiver| receiver.recv().ok().flatten())
    }
}

impl App {
    /// 在阻塞任务里取下一张表面纹理；等待垂直同步不占用事件循环线程。
    ///
    /// 同一时刻只允许一次取图：已有任务在飞或已有纹理等待呈现时直接返回，避免同一表面
    /// 同时持有两张纹理。
    pub(super) fn request_surface_frame(&mut self) {
        profile_scope!("app.request_surface_frame");
        if self.surface.acquiring || self.surface.acquired.is_some() {
            return;
        }
        let Some(proxy) = self.surface.proxy.clone() else {
            return;
        };
        let Some(presenter) = self.surface.presenter.as_ref() else {
            return;
        };
        let surface = presenter.surface();
        self.surface.acquiring = true;
        self.runtime.spawn_blocking(move || {
            profile_scope!("surface.acquire");
            let frame = surface.get_current_texture();
            let _ = proxy.send_event(UserEvent::SurfaceFrame(frame));
        });
    }

    /// 重建表面；有取图任务或已取到的纹理时推迟到下一帧，避免配置时纹理仍存活。
    pub(super) fn resize_surface(&mut self, width: u32, height: u32) {
        profile_scope!("app.resize_surface");
        if self.surface.acquiring || self.surface.acquired.is_some() {
            profile::message(format!(
                "surface: resize deferred to {width}x{height} (acquiring={}, acquired={})",
                self.surface.acquiring,
                self.surface.acquired.is_some()
            ));
            self.surface.pending_resize = Some((width, height));
            return;
        }
        profile::message(format!("surface: resize to {width}x{height}"));
        if let Some(presenter) = &mut self.surface.presenter {
            presenter.resize(width, height);
        }
        self.apply_viewport();
        self.request_surface_frame();
    }

    /// 重新确定呈现节奏：优先用实测的交换链节奏，其次才用平台报告的刷新率。
    ///
    /// 变了才记录消息，避免每帧刷屏。
    pub(super) fn update_present_interval(&mut self) {
        let Some(window) = self.window.handle.as_ref() else {
            return;
        };
        let interval = self
            .surface
            .swapchain_interval
            .unwrap_or_else(|| present_interval(window));
        let mut stored = self.surface.interval.write().unwrap();
        if *stored != interval {
            profile::message(format!(
                "display: {:.1} Hz",
                1.0 / interval.as_secs_f64().max(f64::EPSILON)
            ));
            *stored = interval;
        }
    }

    /// 用相邻两次取图的间隔更新交换链节奏估计。
    ///
    /// 平台报告的刷新率常常高于合成器实际的呈现节奏（高刷屏按 60 Hz 合成），真正决定
    /// "界面最多等多久"的是这个间隔。
    pub(super) fn observe_swapchain_frame(&mut self) {
        let now = Instant::now();
        let previous = self.surface.last_acquire_at.replace(now);
        let Some(previous) = previous else {
            return;
        };
        let interval = now.saturating_duration_since(previous);
        if !(MIN_SWAPCHAIN_INTERVAL..=MAX_SWAPCHAIN_INTERVAL).contains(&interval) {
            return;
        }
        let interval = interval.as_secs_f32();
        self.surface.swapchain_interval = Some(match self.surface.swapchain_interval {
            Some(estimated) => {
                Duration::from_secs_f32(estimated.as_secs_f32() * 0.8 + interval * 0.2)
            }
            None => Duration::from_secs_f32(interval),
        });
        self.update_present_interval();
    }
}

/// 显示器刷新周期；平台未报告刷新率时按 60 Hz 计算。
///
/// 世界任务按它决定路径追踪的排队上限，界面才不会排在整帧之后错过垂直同步。
fn present_interval(window: &Window) -> Duration {
    window
        .current_monitor()
        .and_then(|monitor| monitor.refresh_rate_millihertz())
        .filter(|milli| *milli > 0)
        .map_or(DEFAULT_PRESENT_INTERVAL, |milli| {
            Duration::from_millis(1000) / milli
        })
}
