use super::*;
use crate::{
    app::test_app,
    gui_state::{GpuBalanceState, PathTracingGuiState},
};

/// 后台写入器按投递顺序落盘，并且 `finish` 会把已投递的快照全部写完。
#[test]
fn gui_state_writer_flushes_every_queued_snapshot() {
    let root = std::env::temp_dir().join(format!(
        "cbl-gui-state-writer-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    let store = GuiStateStore::open(&root).expect("临时状态目录");
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .expect("测试 runtime");
    let writer = GuiStateWriter::spawn(runtime.handle(), store.clone());
    let mut state = GuiState::default();
    state.path_tracing.samples = 7;
    writer
        .requests
        .send((state.clone(), vec![GuiStateSection::PathTracing]))
        .expect("投递第一次保存");
    state.path_tracing.samples = 9;
    writer
        .requests
        .send((state, vec![GuiStateSection::PathTracing]))
        .expect("投递第二次保存");
    writer.finish(runtime.handle());

    let stored: PathTracingGuiState = store
        .load_section(GuiStateSection::PathTracing)
        .expect("读回状态分区");
    assert_eq!(stored.samples, 9, "最后一次投递必须最后落盘");
    std::fs::remove_dir_all(&root).ok();
}

/// 平衡结果只收一次，并立即进入待持久化状态。
#[test]
fn balance_result_is_remembered_once() {
    let mut app = test_app(None);
    let result = GpuBalanceState {
        devices: vec!["present".to_owned(), "compute".to_owned()],
        weights: vec![0.62, 0.38],
    };
    *app.world.balance_result.lock().unwrap() = Some(result.clone());

    app.adopt_gpu_balance_result();
    assert_eq!(app.persistence.state.gpu_balance, Some(result));
    assert!(app.world.balance_result.lock().unwrap().is_none());

    app.adopt_gpu_balance_result();
    assert_eq!(
        app.persistence.state.gpu_balance.as_ref().unwrap().weights,
        vec![0.62, 0.38]
    );
}
