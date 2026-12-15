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
        weights: vec![0.62, 0.38],
    });
    state.chunk_model = Some(ChunkModelState {
        version: 1,
        input_dim: 34,
        hidden1: 32,
        hidden2: 24,
        weights: vec![0.25, -0.5],
        trained_chunks: 42,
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
    assert_eq!(loaded.chunk_model, None, "模型参数分区尚未保存");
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
                GuiStateSection::ChunkModel,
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
    assert_eq!(
        store
            .load_section::<Option<ChunkModelState>>(GuiStateSection::ChunkModel)
            .unwrap(),
        state.chunk_model
    );
    drop(store);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn unreadable_section_falls_back_without_discarding_other_sections() {
    let root = std::env::temp_dir().join(format!(
        "creative-blend-gui-state-corrupt-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let store = GuiStateStore::open(&root).unwrap();
    let mut state = GuiState::default();
    state.path_tracing.samples = 17;
    state.gpu_balance = Some(GpuBalanceState {
        devices: vec!["Present".to_owned(), "Compute".to_owned()],
        weights: vec![0.6, 0.4],
    });
    store
        .save_sections(
            &state,
            &[GuiStateSection::PathTracing, GuiStateSection::GpuBalance],
        )
        .unwrap();
    fs::write(
        store.section_path(GuiStateSection::GpuBalance),
        r#"{"schema_version":1,"data":{"devices":["Present","Compute"],"share":0.6}}"#,
    )
    .unwrap();

    let loaded = store.load().unwrap();
    assert_eq!(loaded.path_tracing.samples, 17);
    assert_eq!(loaded.gpu_balance, None);
    drop(store);
    fs::remove_dir_all(root).unwrap();
}
