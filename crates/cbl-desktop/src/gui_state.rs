//! 持久化的应用状态及其按语义分区的文件存储。

use std::{
    env, fs,
    fs::OpenOptions,
    io::{self, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

use serde::{Deserialize, Serialize, de::DeserializeOwned};

use cbl_path_tracer::{
    DEFAULT_CONVERGE_BLEND_SPAN, DEFAULT_CONVERGE_BLEND_START, DEFAULT_HISTORY_CAP,
    DEFAULT_SAMPLES, MIN_REFLECTIONS,
};

const SECTION_SCHEMA_VERSION: u32 = 1;
static TEMP_FILE_SEQUENCE: AtomicU64 = AtomicU64::new(0);

/// 持久化应用状态的层级根节点；运行期焦点、输入状态和摄像机位姿不持久化。
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GuiState {
    pub window: Option<WindowGeometry>,
    pub camera: CameraGuiState,
    pub interface: InterfaceGuiState,
    pub path_tracing: PathTracingGuiState,
    /// 上次启动标定出的多卡行分工，不属于用户设置。
    pub gpu_balance: Option<GpuBalanceState>,
}

/// 窗口的位置与大小（物理像素）；位置是窗口左上角在桌面坐标系中的坐标。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WindowGeometry {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

/// 相机 UI 设置，不包含运行期摄像机位置和朝向。
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CameraGuiState {
    pub lens: CameraLensState,
    pub build: BuildCameraState,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CameraLensState {
    pub vertical_fov_radians: f32,
}

impl Default for CameraLensState {
    fn default() -> Self {
        Self {
            vertical_fov_radians: 45.0_f32.to_radians(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct BuildCameraState {
    pub wheel_distance: f32,
}

impl Default for BuildCameraState {
    fn default() -> Self {
        Self {
            wheel_distance: 0.1,
        }
    }
}

/// 路径追踪菜单的持久化参数。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PathTracingGuiState {
    pub reflections: u32,
    pub samples: u32,
    pub history_cap: u32,
    pub converge_blend_start: u32,
    pub converge_blend_span: u32,
}

impl Default for PathTracingGuiState {
    fn default() -> Self {
        Self {
            reflections: MIN_REFLECTIONS,
            samples: DEFAULT_SAMPLES,
            history_cap: DEFAULT_HISTORY_CAP,
            converge_blend_start: DEFAULT_CONVERGE_BLEND_START,
            converge_blend_span: DEFAULT_CONVERGE_BLEND_SPAN,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct InterfaceGuiState {
    pub camera_settings_menu: CameraSettingsMenuState,
}

/// 上次启动标定出的多卡行分工。
///
/// 设备名用来判断记忆值是否仍适用于当前设备组合；顺序与份额对应，呈现设备排在最前。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GpuBalanceState {
    pub devices: Vec<String>,
    /// 第一台设备承担的行份额。
    pub share: f32,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CameraSettingsMenuState {
    pub open: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum GuiStateSection {
    Window,
    CameraLens,
    CameraBuild,
    CameraSettingsMenu,
    PathTracing,
    GpuBalance,
}

#[derive(Clone)]
pub struct GuiStateStore {
    root: PathBuf,
}

impl GuiStateStore {
    /// 打开 `~/.creative-blend/gui_state` 下的状态目录。
    pub fn open_default() -> StateResult<Self> {
        let home = env::var_os("HOME")
            .or_else(|| env::var_os("USERPROFILE"))
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::NotFound,
                    "无法确定用户主目录，未能打开 GUI 状态目录",
                )
            })?;
        Self::open(
            PathBuf::from(home)
                .join(".creative-blend")
                .join("gui_state"),
        )
    }

    /// 打开状态目录；目录不存在时创建。
    pub fn open(root: impl AsRef<Path>) -> StateResult<Self> {
        let root = root.as_ref().to_path_buf();
        fs::create_dir_all(&root)?;
        Ok(Self { root })
    }

    /// 按语义分区加载状态；缺少分区文件时使用该分区的默认值。
    pub fn load(&self) -> StateResult<GuiState> {
        Ok(GuiState {
            window: self.load_section(GuiStateSection::Window)?,
            camera: CameraGuiState {
                lens: self.load_section(GuiStateSection::CameraLens)?,
                build: self.load_section(GuiStateSection::CameraBuild)?,
            },
            interface: InterfaceGuiState {
                camera_settings_menu: self.load_section(GuiStateSection::CameraSettingsMenu)?,
            },
            path_tracing: self.load_section(GuiStateSection::PathTracing)?,
            gpu_balance: self.load_section(GuiStateSection::GpuBalance)?,
        })
    }

    /// 仅原子替换指定的状态分区，未列出的分区保持不变。
    ///
    /// 每个分区独立写入；多个分区之间不构成单一事务。每个分区包含一次 `fsync`，
    /// 因此会阻塞调用线程几十毫秒，不应在事件循环线程上调用。
    pub fn save_sections(&self, state: &GuiState, sections: &[GuiStateSection]) -> StateResult<()> {
        for section in sections {
            match section {
                GuiStateSection::Window => {
                    self.save_section(*section, &state.window)?;
                }
                GuiStateSection::CameraLens => {
                    self.save_section(*section, &state.camera.lens)?;
                }
                GuiStateSection::CameraBuild => {
                    self.save_section(*section, &state.camera.build)?;
                }
                GuiStateSection::CameraSettingsMenu => {
                    self.save_section(*section, &state.interface.camera_settings_menu)?;
                }
                GuiStateSection::PathTracing => {
                    self.save_section(*section, &state.path_tracing)?;
                }
                GuiStateSection::GpuBalance => {
                    self.save_section(*section, &state.gpu_balance)?;
                }
            }
        }
        Ok(())
    }

    /// 仅加载指定分区；缺少文件时返回类型默认值。
    ///
    /// 文件无法读取、JSON 无效或 schema 版本不匹配时返回错误。
    pub fn load_section<T: DeserializeOwned + Default>(
        &self,
        section: GuiStateSection,
    ) -> StateResult<T> {
        let path = self.section_path(section);
        let contents = match fs::read_to_string(&path) {
            Ok(contents) => contents,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(T::default()),
            Err(error) => return Err(error.into()),
        };
        let stored: StoredSection<T> = serde_json::from_str(&contents)?;
        if stored.schema_version != SECTION_SCHEMA_VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "GUI 状态分区 {} 的 schema 版本 {} 不受支持",
                    path.display(),
                    stored.schema_version
                ),
            )
            .into());
        }
        Ok(stored.data)
    }

    fn save_section<T: Serialize>(&self, section: GuiStateSection, data: &T) -> StateResult<()> {
        let path = self.section_path(section);
        let bytes = serde_json::to_vec_pretty(&StoredSection {
            schema_version: SECTION_SCHEMA_VERSION,
            data,
        })?;
        atomic_write(&path, &bytes)
    }

    fn section_path(&self, section: GuiStateSection) -> PathBuf {
        let relative = match section {
            GuiStateSection::Window => Path::new("window/geometry.json"),
            GuiStateSection::CameraLens => Path::new("camera/lens.json"),
            GuiStateSection::CameraBuild => Path::new("camera/build.json"),
            GuiStateSection::CameraSettingsMenu => Path::new("interface/camera_settings_menu.json"),
            GuiStateSection::PathTracing => Path::new("path_tracing/settings.json"),
            GuiStateSection::GpuBalance => Path::new("path_tracing/gpu_balance.json"),
        };
        self.root.join(relative)
    }
}

#[derive(Serialize, Deserialize)]
struct StoredSection<T> {
    schema_version: u32,
    data: T,
}

pub type StateResult<T> = Result<T, Box<dyn std::error::Error + Send + Sync>>;

fn atomic_write(path: &Path, contents: &[u8]) -> StateResult<()> {
    let parent = path
        .parent()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "GUI 状态文件缺少父目录"))?;
    fs::create_dir_all(parent)?;

    let sequence = TEMP_FILE_SEQUENCE.fetch_add(1, Ordering::Relaxed);
    let file_name = path
        .file_name()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "GUI 状态文件名无效"))?;
    let temporary_path = parent.join(format!(
        ".{}.{}.{}.tmp",
        file_name.to_string_lossy(),
        std::process::id(),
        sequence
    ));

    let result = (|| {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary_path)?;
        file.write_all(contents)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&temporary_path, path)?;
        Ok(())
    })();

    if result.is_err() {
        let _ = fs::remove_file(&temporary_path);
    }
    result
}

#[cfg(test)]
mod tests {
    use std::{fs, time::SystemTime};

    use super::*;

    #[test]
    fn state_sections_round_trip_independently() {
        let root = std::env::temp_dir().join(format!(
            "creative-blend-gui-state-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let store = GuiStateStore::open(&root).unwrap();
        let mut state = GuiState {
            window: Some(WindowGeometry {
                x: -40,
                y: 60,
                width: 1440,
                height: 900,
            }),
            ..GuiState::default()
        };
        state.camera.lens.vertical_fov_radians = 0.8;
        state.camera.build.wheel_distance = 0.35;
        state.interface.camera_settings_menu.open = true;
        state.path_tracing.reflections = 4;
        state.path_tracing.samples = 64;
        state.path_tracing.history_cap = 512;
        state.path_tracing.converge_blend_start = 640;
        state.path_tracing.converge_blend_span = 128;
        state.gpu_balance = Some(GpuBalanceState {
            devices: vec!["Present".to_owned(), "Compute".to_owned()],
            share: 0.62,
        });

        store
            .save_sections(&state, &[GuiStateSection::CameraBuild])
            .unwrap();
        let loaded = store.load().unwrap();
        assert_eq!(loaded.camera.build.wheel_distance, 0.35);
        assert_eq!(
            store
                .load_section::<BuildCameraState>(GuiStateSection::CameraBuild)
                .unwrap(),
            state.camera.build
        );
        assert_eq!(
            loaded.camera.lens.vertical_fov_radians,
            CameraLensState::default().vertical_fov_radians
        );
        assert!(!loaded.interface.camera_settings_menu.open);
        assert_eq!(loaded.path_tracing, PathTracingGuiState::default());
        assert_eq!(loaded.gpu_balance, None, "行分工分区尚未保存");
        assert_eq!(loaded.window, None, "窗口几何分区尚未保存");

        store
            .save_sections(
                &state,
                &[
                    GuiStateSection::Window,
                    GuiStateSection::CameraLens,
                    GuiStateSection::CameraSettingsMenu,
                    GuiStateSection::PathTracing,
                    GuiStateSection::GpuBalance,
                ],
            )
            .unwrap();
        assert_eq!(store.load().unwrap(), state);
        assert_eq!(
            store
                .load_section::<Option<WindowGeometry>>(GuiStateSection::Window)
                .unwrap(),
            state.window
        );
        assert_eq!(
            store
                .load_section::<PathTracingGuiState>(GuiStateSection::PathTracing)
                .unwrap(),
            state.path_tracing
        );
        assert_eq!(
            store
                .load_section::<Option<GpuBalanceState>>(GuiStateSection::GpuBalance)
                .unwrap(),
            state.gpu_balance
        );
        drop(store);
        fs::remove_dir_all(root).unwrap();
    }
}
