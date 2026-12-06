//! Semantic world commands, camera state, and rendering.

use std::{
    sync::mpsc::{self, Receiver, Sender},
    time::Duration,
};

use winit::window::Window;

use crate::{camera::Camera, gui::GuiLayer, renderer::Renderer};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MovementDirection {
    Forward,
    Backward,
    Left,
    Right,
    Up,
    Down,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum WorldCommand {
    RotateCamera {
        delta: [f32; 2],
    },
    PanCamera {
        delta: [f32; 2],
        viewport_height: f32,
    },
    MoveCameraForward {
        steps: f32,
    },
    AdjustVerticalFov {
        steps: f32,
    },
    AdjustBuildMoveDistance {
        steps: f32,
    },
    SetMovement {
        direction: MovementDirection,
        active: bool,
    },
    SetPlayMode(bool),
    ClearMovement,
}

#[derive(Default)]
pub(crate) struct WorldEffects {
    pub camera_lens_changed: bool,
    pub camera_build_changed: bool,
}

pub(crate) struct WorldLayer {
    camera: Camera,
    renderer: Option<Renderer>,
    command_receiver: Receiver<WorldCommand>,
    play_movement: PlayMovement,
    play_mode: bool,
}

impl WorldLayer {
    /// Creates the world layer and the sender used by the window application.
    pub fn new() -> (Self, Sender<WorldCommand>) {
        let (command_sender, command_receiver) = mpsc::channel();
        (
            Self {
                camera: Camera::default(),
                renderer: None,
                command_receiver,
                play_movement: PlayMovement::default(),
                play_mode: false,
            },
            command_sender,
        )
    }

    pub fn camera(&self) -> &Camera {
        &self.camera
    }

    pub fn camera_mut(&mut self) -> &mut Camera {
        &mut self.camera
    }

    pub fn initialize_renderer(&mut self, window: std::sync::Arc<Window>) {
        self.renderer = Some(Renderer::new(window));
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        self.camera.resize(width, height);
        if let Some(renderer) = &mut self.renderer {
            renderer.resize(width, height);
        }
    }

    pub fn render(&mut self, gui: Option<&GuiLayer>) {
        if let Some(renderer) = &mut self.renderer {
            renderer.render(&self.camera, gui);
        }
    }

    pub fn is_animating(&self) -> bool {
        self.camera.is_animating()
    }

    pub fn has_movement_input(&self) -> bool {
        self.play_movement.has_input()
    }

    /// Applies all commands currently waiting in the world command channel.
    pub fn process_commands(&mut self) -> WorldEffects {
        let mut effects = WorldEffects::default();
        while let Ok(command) = self.command_receiver.try_recv() {
            match command {
                WorldCommand::RotateCamera { delta: [dx, dy] } => {
                    self.camera.rotate(dx, dy);
                }
                WorldCommand::PanCamera {
                    delta: [dx, dy],
                    viewport_height,
                } => self.camera.pan(dx, dy, viewport_height),
                WorldCommand::MoveCameraForward { steps } => self.camera.move_forward(steps),
                WorldCommand::AdjustVerticalFov { steps } => {
                    self.camera.adjust_fov(steps);
                    effects.camera_lens_changed |= steps != 0.0;
                }
                WorldCommand::AdjustBuildMoveDistance { steps } => {
                    self.camera.adjust_build_move_distance(steps);
                    effects.camera_build_changed |= steps != 0.0;
                }
                WorldCommand::SetMovement { direction, active } => {
                    self.play_movement.set_direction(direction, active);
                }
                WorldCommand::SetPlayMode(play_mode) => {
                    self.play_mode = play_mode;
                    if play_mode {
                        self.play_movement.clear();
                    }
                }
                WorldCommand::ClearMovement => {
                    self.play_movement.clear();
                    self.camera.stop_play_movement();
                }
            }
        }
        effects
    }

    pub fn update(&mut self, elapsed: Duration) {
        let dt = elapsed.as_secs_f32();
        self.camera.update(dt);
        if self.play_mode {
            let direction = self.play_movement.direction(self.camera.direction());
            self.camera.update_play_movement(dt, direction);
        }
    }
}

#[derive(Default)]
struct PlayMovement {
    forward: bool,
    backward: bool,
    left: bool,
    right: bool,
    up: bool,
    down: bool,
}

impl PlayMovement {
    fn set_direction(&mut self, direction: MovementDirection, active: bool) {
        let state = match direction {
            MovementDirection::Forward => &mut self.forward,
            MovementDirection::Backward => &mut self.backward,
            MovementDirection::Left => &mut self.left,
            MovementDirection::Right => &mut self.right,
            MovementDirection::Up => &mut self.up,
            MovementDirection::Down => &mut self.down,
        };
        *state = active;
    }

    fn direction(&self, camera_direction: glam::Vec3) -> glam::Vec3 {
        let forward =
            glam::Vec3::new(camera_direction.x, 0.0, camera_direction.z).normalize_or_zero();
        let right = forward.cross(glam::Vec3::Y).normalize_or_zero();
        let direction = forward * (self.forward as i8 - self.backward as i8) as f32
            + right * (self.right as i8 - self.left as i8) as f32
            + glam::Vec3::Y * (self.up as i8 - self.down as i8) as f32;
        direction.normalize_or_zero()
    }

    fn has_input(&self) -> bool {
        self.forward || self.backward || self.left || self.right || self.up || self.down
    }

    fn clear(&mut self) {
        *self = Self::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn camera_motion_commands_apply_semantic_operations() {
        let (mut world, sender) = WorldLayer::new();
        let initial_view = world.camera().view();

        sender
            .send(WorldCommand::RotateCamera { delta: [3.0, 2.0] })
            .unwrap();
        sender
            .send(WorldCommand::PanCamera {
                delta: [4.0, 2.0],
                viewport_height: 800.0,
            })
            .unwrap();
        sender
            .send(WorldCommand::MoveCameraForward { steps: 1.0 })
            .unwrap();
        world.process_commands();
        world.update(Duration::from_millis(100));

        assert_ne!(world.camera().view(), initial_view);
    }

    #[test]
    fn lens_and_build_commands_report_persistable_changes() {
        let (mut world, sender) = WorldLayer::new();
        let initial_distance = world.camera().build_move_distance();
        let initial_fovb = world.camera().fovb();
        sender
            .send(WorldCommand::AdjustBuildMoveDistance { steps: 1.0 })
            .unwrap();
        sender
            .send(WorldCommand::AdjustVerticalFov { steps: 1.0 })
            .unwrap();

        let effects = world.process_commands();

        assert!(effects.camera_build_changed);
        assert!(effects.camera_lens_changed);
        assert!((world.camera().build_move_distance() - initial_distance - 0.01).abs() < 1e-6);
        assert_eq!(world.camera().fovb(), initial_fovb);
        world.update(Duration::from_secs(1));
        assert!(world.camera().fovb() > initial_fovb);
    }

    #[test]
    fn play_movement_is_camera_relative_and_diagonals_are_normalized() {
        let (mut world, sender) = WorldLayer::new();
        sender.send(WorldCommand::SetPlayMode(true)).unwrap();
        sender
            .send(WorldCommand::SetMovement {
                direction: MovementDirection::Forward,
                active: true,
            })
            .unwrap();
        sender
            .send(WorldCommand::SetMovement {
                direction: MovementDirection::Right,
                active: true,
            })
            .unwrap();
        world.process_commands();

        let direction = world.play_movement.direction(glam::Vec3::NEG_Z);
        assert!((direction.length() - 1.0).abs() < 1e-6);
        assert!(direction.x > 0.0);
        assert!(direction.z < 0.0);

        sender.send(WorldCommand::ClearMovement).unwrap();
        world.process_commands();
        assert!(!world.has_movement_input());
    }
}
