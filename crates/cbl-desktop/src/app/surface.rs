//! 呈现层与表面取图：后台取图任务、表面尺寸重建与呈现节奏。

use std::{
    sync::Arc,
    time::{Duration, Instant},
};

use cbl_path_tracer::PresentPacing;
use wgpu::CurrentSurfaceTexture;
use winit::{event_loop::EventLoopProxy, window::Window};

use crate::{
    profile::{self, profile_scope},
    renderer::{GpuPrewarm, Presenter, UserEvent},
};

use super::App;

/// 拿不到显示器刷新率时按 60 Hz 计算刷新周期。
const DEFAULT_PRESENT_INTERVAL: Duration = Duration::from_micros(16_667);
/// 取图超时或被遮挡后的重试间隔。
pub(super) const SURFACE_RETRY_DELAY: Duration = Duration::from_millis(100);

/// 呈现层与表面取图状态。
pub(super) struct SurfaceState {
    pub(super) presenter: Option<Presenter>,
    /// 与呈现层及世界任务共享的呈现节奏：每次呈现更新 EMA 帧间隔并释放分块许可。
    pub(super) pacing: Arc<PresentPacing>,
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
}

impl SurfaceState {
    pub(super) fn new(
        proxy: Option<EventLoopProxy<UserEvent>>,
        prewarm: Option<std::sync::mpsc::Receiver<Option<GpuPrewarm>>>,
    ) -> Self {
        Self {
            presenter: None,
            pacing: Arc::new(PresentPacing::new(DEFAULT_PRESENT_INTERVAL)),
            proxy,
            acquiring: false,
            acquired: None,
            pending_resize: None,
            retry_at: None,
            prewarm,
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

}

/// 显示器刷新周期；平台未报告刷新率时按 60 Hz 计算。
///
/// 第一次呈现之前用它作为呈现节奏的初始 EMA 帧间隔。
pub(super) fn present_interval(window: &Window) -> Duration {
    window
        .current_monitor()
        .and_then(|monitor| monitor.refresh_rate_millihertz())
        .filter(|milli| *milli > 0)
        .map_or(DEFAULT_PRESENT_INTERVAL, |milli| {
            Duration::from_millis(1000) / milli
        })
}
