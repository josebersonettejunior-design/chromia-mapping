//! Window, keyboard and real-time loop.

use std::collections::HashSet;
use std::error::Error;
use std::num::NonZeroU32;
use std::rc::Rc;
use std::time::Instant;

use chromia::{ChromeMode, Source, Vec3};
use softbuffer::{Context, Surface};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

use crate::Demo;

struct App {
    demo: Demo,
    screen: Option<Screen>,
    keys: HashSet<KeyCode>,
    paused: bool,
    last_frame: Instant,
    title_since: Instant,
    title_frames: u32,
    error: Option<Box<dyn Error>>,
}

struct Screen {
    window: Rc<Window>,
    surface: Surface<Rc<Window>, Rc<Window>>,
}

pub fn run(demo: Demo) -> Result<(), Box<dyn Error>> {
    let events = EventLoop::new()?;
    events.set_control_flow(ControlFlow::Poll);
    let now = Instant::now();
    let mut app = App {
        demo,
        screen: None,
        keys: HashSet::new(),
        paused: false,
        last_frame: now,
        title_since: now,
        title_frames: 0,
        error: None,
    };
    events.run_app(&mut app)?;
    app.error.map_or(Ok(()), Err)
}

impl ApplicationHandler for App {
    fn resumed(&mut self, events: &ActiveEventLoop) {
        if self.screen.is_some() {
            return;
        }
        match self.open(events) {
            Ok(screen) => self.screen = Some(screen),
            Err(error) => self.fail(events, error),
        }
    }

    fn window_event(&mut self, events: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => events.exit(),
            WindowEvent::Focused(false) => self.keys.clear(),
            WindowEvent::KeyboardInput { event, .. } => {
                let PhysicalKey::Code(key) = event.physical_key else { return };
                if event.state == ElementState::Released {
                    self.keys.remove(&key);
                } else if self.keys.insert(key) {
                    self.press(events, key);
                }
            }
            WindowEvent::RedrawRequested => {
                if let Err(error) = self.draw() {
                    self.fail(events, error);
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _: &ActiveEventLoop) {
        if let Some(screen) = &self.screen {
            screen.window.request_redraw();
        }
    }
}

impl App {
    fn open(&self, events: &ActiveEventLoop) -> Result<Screen, Box<dyn Error>> {
        let renderer = &self.demo.renderer;
        let size = LogicalSize::new(renderer.width as f64 * 1.5, renderer.height as f64 * 1.5);
        let attributes = Window::default_attributes().with_title("Chromia").with_inner_size(size);
        let window = Rc::new(events.create_window(attributes)?);
        let context = Context::new(window.clone())?;
        let surface = Surface::new(&context, window.clone())?;
        Ok(Screen { window, surface })
    }

    fn fail(&mut self, events: &ActiveEventLoop, error: Box<dyn Error>) {
        self.error = Some(error);
        events.exit();
    }

    fn press(&mut self, events: &ActiveEventLoop, key: KeyCode) {
        let demo = &mut self.demo;
        match key {
            KeyCode::Escape => events.exit(),
            KeyCode::Space => self.paused = !self.paused,
            KeyCode::Digit1 => demo.mode = ChromeMode::Ps2,
            KeyCode::Digit2 => demo.mode = ChromeMode::Voxel,
            KeyCode::Digit3 => demo.mode = ChromeMode::Hybrid,
            KeyCode::KeyC => demo.next_preset(),
            KeyCode::KeyV => {
                demo.volume.source = match demo.volume.source {
                    Source::Hybrid => Source::ClipmapOnly,
                    Source::ClipmapOnly => Source::OctreeOnly,
                    Source::OctreeOnly => Source::Hybrid,
                }
            }
            _ => {}
        }
    }

    /// 1, -1 or 0 depending on which of the two keys is held.
    fn axis(&self, plus: KeyCode, minus: KeyCode) -> f32 {
        let held = |key| f32::from(self.keys.contains(&key));
        held(plus) - held(minus)
    }

    fn draw(&mut self) -> Result<(), Box<dyn Error>> {
        let dt = self.last_frame.elapsed().as_secs_f32().min(0.1);
        self.last_frame = Instant::now();

        let turn = self.axis(KeyCode::ArrowRight, KeyCode::ArrowLeft);
        let tilt = self.axis(KeyCode::ArrowUp, KeyCode::ArrowDown);
        let walk = self.axis(KeyCode::KeyW, KeyCode::KeyS);
        let strafe = self.axis(KeyCode::KeyD, KeyCode::KeyA);
        let rise = self.axis(KeyCode::KeyE, KeyCode::KeyQ);
        let camera = &mut self.demo.camera;
        camera.yaw += turn * dt * 1.5;
        camera.pitch = (camera.pitch + tilt * dt * 1.2).clamp(-1.4, 1.4);
        let view = camera.view();
        let motion = view.forward * walk + view.right * strafe + Vec3::UP * rise;
        camera.position += motion * (dt * 3.0);

        self.demo.advance(if self.paused { 0.0 } else { dt });
        self.demo.render();

        let Some(screen) = &mut self.screen else { return Ok(()) };
        let size = screen.window.inner_size();
        let (Some(w), Some(h)) = (NonZeroU32::new(size.width), NonZeroU32::new(size.height)) else {
            return Ok(()); // minimized
        };
        screen.surface.resize(w, h)?;
        let mut buffer = screen.surface.buffer_mut()?;
        let renderer = &self.demo.renderer;
        let (w, h) = (size.width as usize, size.height as usize);
        let columns: Vec<usize> = (0..w).map(|x| x * renderer.width / w).collect();
        for (y, row) in buffer.chunks_mut(w).enumerate() {
            let source = &renderer.pixels[y * renderer.height / h * renderer.width..];
            for (out, &x) in row.iter_mut().zip(&columns) {
                let [r, g, b] = source[x];
                *out = u32::from_be_bytes([0, r, g, b]);
            }
        }
        buffer.present()?;

        self.title_frames += 1;
        let seconds = self.title_since.elapsed().as_secs_f32();
        if seconds >= 0.5 {
            let fps = self.title_frames as f32 / seconds;
            let demo = &self.demo;
            screen.window.set_title(&format!(
                "Chromia | {fps:.0} fps | chrome: {:?} (1/2/3) | light: {:?} (V) | preset: {} (C)",
                demo.mode,
                demo.volume.source,
                demo.preset.name(),
            ));
            self.title_since = Instant::now();
            self.title_frames = 0;
        }
        Ok(())
    }
}
