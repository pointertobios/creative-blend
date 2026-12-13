//! cbl 桌面端入口。

mod app;
mod camera;
mod edit_mode;
mod gizmo;
pub mod gui;
pub mod gui_state;
mod profile;
mod renderer;
mod selection;
mod world;
mod world_axis;

use std::error::Error;

use winit::event_loop::{ControlFlow, EventLoop};

fn main() -> Result<(), Box<dyn Error>> {
    env_logger::init();
    profile::init();
    let (runtime, gpu_prewarm) = app::start_runtime_and_prewarm();
    let event_loop = EventLoop::<renderer::UserEvent>::with_user_event().build()?;
    event_loop.set_control_flow(ControlFlow::Wait);
    let mut app = app::App::new(event_loop.create_proxy(), runtime, gpu_prewarm);
    event_loop.run_app(&mut app)?;
    Ok(())
}
