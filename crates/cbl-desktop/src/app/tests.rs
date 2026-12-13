use tokio::runtime::Builder;

/// 阻塞任务可以借 runtime 句柄驱动 future；GPU 预热依赖这一点。
#[test]
fn blocking_tasks_can_drive_futures_with_the_runtime_handle() {
    let runtime = Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build()
        .expect("测试 runtime");
    let handle = runtime.handle().clone();
    let value = runtime.block_on(runtime.spawn_blocking(move || handle.block_on(async { 7 })));
    assert_eq!(value.expect("阻塞任务"), 7);
}
