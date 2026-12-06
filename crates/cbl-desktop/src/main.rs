//! cbl 桌面端入口。

mod app;
mod camera;
pub mod gui;
pub mod gui_state;
mod renderer;
pub mod ui;
mod world;

use std::error::Error;

use winit::event_loop::{ControlFlow, EventLoop};

fn main() -> Result<(), Box<dyn Error>> {
    env_logger::init();
    let event_loop = EventLoop::new()?;
    event_loop.set_control_flow(ControlFlow::Wait);
    event_loop.run_app(&mut app::App::default())?;
    Ok(())
}
