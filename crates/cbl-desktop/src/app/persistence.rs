//! 持久化的界面状态：后台写入器、脏分区收集、保存与恢复。

use std::{
    collections::BTreeSet,
    time::{Duration, Instant},
};

use tokio::{sync::mpsc::UnboundedSender, task::JoinHandle};

use crate::{
    gui::GuiMenu,
    gui_state::{GuiState, GuiStateSection, GuiStateStore},
    profile::profile_scope,
};

use super::App;

/// 界面状态保存的防抖时长。
pub(super) const GUI_STATE_SAVE_DELAY: Duration = Duration::from_millis(500);

/// 持久化状态：当前快照、存储、后台写入器与待写入分区。
#[derive(Default)]
pub(super) struct Persistence {
    pub(super) state: GuiState,
    pub(super) store: Option<GuiStateStore>,
    pub(super) writer: Option<GuiStateWriter>,
    dirty: BTreeSet<GuiStateSection>,
    changed_at: Option<Instant>,
}

impl Persistence {
    /// 打开默认状态目录并读取上次保存的状态；失败时使用默认值且不持久化。
    pub(super) fn load() -> Self {
        let (store, state) = match GuiStateStore::open_default() {
            Ok(store) => {
                let state = match store.load() {
                    Ok(state) => state,
                    Err(error) => {
                        log::error!("无法加载 GUI 状态，使用默认值：{error}");
                        GuiState::default()
                    }
                };
                (Some(store), state)
            }
            Err(error) => {
                log::error!("无法打开 GUI 状态目录，状态不会持久化：{error}");
                (None, GuiState::default())
            }
        };
        Self {
            state,
            store,
            writer: None,
            dirty: BTreeSet::new(),
            changed_at: None,
        }
    }

    /// 最近一次变脏或保存失败的时刻；事件循环按它安排延迟保存。
    pub(super) fn changed_at(&self) -> Option<Instant> {
        self.changed_at
    }
}

/// GUI 状态的后台写入器：事件循环只投递快照，`fsync` 在阻塞任务里按投递顺序完成。
pub(super) struct GuiStateWriter {
    requests: UnboundedSender<(GuiState, Vec<GuiStateSection>)>,
    task: JoinHandle<()>,
}

impl GuiStateWriter {
    pub(super) fn spawn(handle: &tokio::runtime::Handle, store: GuiStateStore) -> Self {
        let (requests, mut receiver) =
            tokio::sync::mpsc::unbounded_channel::<(GuiState, Vec<GuiStateSection>)>();
        let task = handle.spawn(async move {
            while let Some((state, sections)) = receiver.recv().await {
                let store = store.clone();
                let record = move || store.save_sections(&state, &sections);
                match tokio::task::spawn_blocking(record).await {
                    Ok(Ok(())) => {}
                    Ok(Err(error)) => log::error!("无法保存 GUI 状态：{error}"),
                    Err(error) => log::error!("GUI 状态保存任务失败：{error}"),
                }
            }
        });
        Self { requests, task }
    }

    /// 等已投递的写入全部完成；调用前必须先丢弃 `Self::requests`。
    pub(super) fn finish(self, handle: &tokio::runtime::Handle) {
        let Self { requests, task } = self;
        drop(requests);
        let _ = handle.block_on(task);
    }
}

impl App {
    pub(super) fn mark_gui_state_dirty(&mut self, section: GuiStateSection) {
        if self.persistence.store.is_none() {
            return;
        }
        self.persistence.dirty.insert(section);
        self.persistence.changed_at = Some(Instant::now());
    }

    /// 收下世界任务标定出的行分工；只有结果变化时才标记分区待保存。
    pub(super) fn adopt_gpu_balance_result(&mut self) {
        let Some(result) = self.world.balance_result.lock().unwrap().take() else {
            return;
        };
        if self.persistence.state.gpu_balance.as_ref() == Some(&result) {
            return;
        }
        self.persistence.state.gpu_balance = Some(result);
        self.mark_gui_state_dirty(GuiStateSection::GpuBalance);
    }

    /// 收下世界任务持续学习得到的分块模型参数；只有参数变化时才标记分区待保存。
    pub(super) fn adopt_chunk_model_result(&mut self) {
        profile_scope!("app.adopt_chunk_model");
        let Some(result) = self.world.chunk_model_result.lock().unwrap().take() else {
            return;
        };
        if self.persistence.state.chunk_model.as_ref() == Some(&result) {
            return;
        }
        self.persistence.state.chunk_model = Some(result);
        self.mark_gui_state_dirty(GuiStateSection::ChunkModel);
    }

    /// 按保存的设置恢复摄像机 FOV 与滚轮步长；要在视口尺寸确定之后调用。
    pub(super) fn restore_view_settings(&mut self) {
        profile_scope!("app.restore_view");
        let mut view = self.world.view.write().unwrap();
        if let Err(error) = view
            .camera
            .restore_gui_settings(&self.persistence.state.camera)
        {
            log::error!("无法恢复摄像机设置，使用默认值：{error}");
            self.persistence.state.camera = Default::default();
        }
    }

    /// 把需要保存的分区交给后台写入器；返回 `false` 表示没投递出去，调用方稍后重试。
    ///
    /// 事件循环只做快照与投递，落盘（含 `fsync`）在写入器的阻塞任务里按顺序完成。
    pub(super) fn save_gui_state(&mut self, force: bool) -> bool {
        profile_scope!("app.save_gui_state");
        self.adopt_gpu_balance_result();
        self.adopt_chunk_model_result();
        let sections: Vec<GuiStateSection> = if force {
            vec![
                GuiStateSection::Window,
                GuiStateSection::CameraLens,
                GuiStateSection::CameraBuild,
                GuiStateSection::CameraSettingsMenu,
                GuiStateSection::PathTracing,
                GuiStateSection::GpuBalance,
                GuiStateSection::ChunkModel,
            ]
        } else {
            self.persistence.dirty.iter().copied().collect()
        };
        if sections.is_empty() {
            return true;
        }
        let Some(store) = self.persistence.store.clone() else {
            return true;
        };

        if let Some(geometry) = self.window_geometry() {
            self.persistence.state.window = Some(geometry);
        }
        self.persistence.state.camera = self.world.view.read().unwrap().camera.gui_settings();
        self.persistence.state.path_tracing = self.path_tracing.saved();
        if let Some(gui) = &self.interface.layer {
            self.persistence.state.interface.camera_settings_menu.open =
                gui.menu_open(GuiMenu::Camera);
        }
        let state = self.persistence.state.clone();
        // 写入包含 `fsync`，几十毫秒起；有后台写入器时只投递快照。
        let saved = match self.persistence.writer.as_ref() {
            Some(writer) => writer.requests.send((state, sections)).is_ok(),
            None => match store.save_sections(&state, &sections) {
                Ok(()) => true,
                Err(error) => {
                    log::error!("无法保存 GUI 状态：{error}");
                    false
                }
            },
        };
        if saved {
            self.persistence.dirty.clear();
            self.persistence.changed_at = None;
        } else {
            self.persistence.changed_at = Some(Instant::now());
        }
        saved
    }
}

#[cfg(test)]
mod tests;
