use super::*;

fn depth() -> u32 {
    TASK_ROW_DEPTH.with(Cell::get)
}

#[tokio::test]
async fn task_registration_is_visible_only_while_the_handle_lives() {
    tokio::spawn(async {
        assert!(current_task_row().is_none());
        let registration = register_task_row("test task");
        assert_eq!(current_task_row().unwrap().to_str().unwrap(), "test task");
        drop(registration);
        assert!(current_task_row().is_none());
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn nested_scopes_leave_the_task_row_at_the_outermost_exit() {
    tokio::spawn(async {
        let _registration = register_task_row("nested");
        let outer = TaskRowScope::enter();
        assert_eq!(depth(), 1);
        let inner = TaskRowScope::enter();
        assert_eq!(depth(), 2);
        drop(inner);
        assert_eq!(depth(), 1);
        drop(outer);
        assert_eq!(depth(), 0);
    })
    .await
    .unwrap();
}
