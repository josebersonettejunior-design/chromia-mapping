//! Software renderer: traces the scene and lights it with Chromia.

use chromia::{
    parallel_chunks, shade_chrome, vec3, ChromeMap, ChromeMode, HybridVolume, Scene, Vec3, View,
};

use crate::scene::{Hit, World};

#[derive(Clone, Copy)]
pub struct Camera {
    pub position: Vec3,
    /// Turn to the left or right, in radians. Zero looks toward -Z.
    pub yaw: f32,
    pub pitch: f32,
}

impl Camera {
    pub fn view(&self) -> View {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        let forward = vec3(sy * cp, sp, -cy * cp);
        let right = vec3(cy, 0.0, sy);
        View { right, up: right.cross(forward), forward }
    }

    /// Where the detailed grids are most useful: a little ahead of the camera.
    pub fn focus(&self) -> Vec3 {
        self.position + self.view().forward * 4.0
    }
}

/// Indirect light is soft, so one sample for every block of 4x4 pixels is enough.
const BLOCK: usize = 4;

#[derive(Clone, Copy, Default)]
struct Indirect {
    light: Vec3,
    normal: Vec3,
    depth: f32,
}

impl Indirect {
    /// Whether this sample was taken on the surface that `hit` found.
    fn matches(&self, hit: &Hit, tolerance: f32) -> bool {
        self.normal.dot(hit.surface.normal) > 0.9 && (self.depth - hit.t).abs() < hit.t * tolerance
    }
}

pub struct Renderer {
    pub width: usize,
    pub height: usize,
    pub pixels: Vec<[u8; 3]>,
    indirect: Vec<Indirect>,
    frame: usize,
    tone_map: ToneMap,
}

pub struct Frame<'a> {
    pub world: &'a World,
    pub volume: &'a HybridVolume,
    pub map: &'a ChromeMap,
    pub mode: ChromeMode,
    pub camera: Camera,
}

impl Renderer {
    pub fn new(width: usize, height: usize) -> Renderer {
        Renderer {
            width,
            height,
            pixels: vec![[0; 3]; width * height],
            indirect: vec![Indirect::default(); width.div_ceil(BLOCK) * height.div_ceil(BLOCK)],
            frame: 0,
            tone_map: ToneMap::new(),
        }
    }

    pub fn render(&mut self, frame: &Frame) {
        let (width, height) = (self.width, self.height);
        let view = frame.camera.view();
        let origin = frame.camera.position;
        let ray = |x: f32, y: f32| {
            let scale = 1.1 / height as f32;
            let sx = (x - width as f32 * 0.5) * scale;
            let sy = (height as f32 * 0.5 - y) * scale;
            (view.forward + view.right * sx + view.up * sy).normalized()
        };

        let columns = width.div_ceil(BLOCK);
        self.frame += 1;
        let turn = self.frame;
        parallel_chunks(&mut self.indirect, columns, |y, row| {
            for (x, out) in row.iter_mut().enumerate() {
                let middle = |i: usize| (i as f32 + 0.5) * BLOCK as f32;
                let Some(hit) = frame.world.trace(origin, ray(middle(x), middle(y))) else {
                    *out = Indirect::default();
                    continue;
                };
                let s = &hit.surface;
                // Half of the blocks, like the squares of a chessboard, keep the light
                // of the previous frame if they still show the same surface.
                let skip = (x + y + turn) % 2 == 0 && out.matches(&hit, 0.02);
                if !skip && !hit.chrome {
                    out.light = frame.volume.irradiance(s.position, s.normal);
                }
                (out.normal, out.depth) = (s.normal, hit.t);
            }
        });

        let (indirect, tone_map) = (&self.indirect, &self.tone_map);
        parallel_chunks(&mut self.pixels, width, |y, row| {
            for (x, pixel) in row.iter_mut().enumerate() {
                let dir = ray(x as f32 + 0.5, y as f32 + 0.5);
                let color = match frame.world.trace(origin, dir) {
                    None => Vec3::ZERO,
                    Some(hit) if hit.chrome => {
                        let s = &hit.surface;
                        let (map, volume) = (frame.map, frame.volume);
                        shade_chrome(map, volume, frame.mode, &view, s.position, s.normal, dir)
                    }
                    Some(hit) => {
                        let s = &hit.surface;
                        let bounced = upsample(indirect, columns, x, y, &hit)
                            .unwrap_or_else(|| frame.volume.irradiance(s.position, s.normal));
                        let direct = frame.world.direct_light(s.position, s.normal);
                        s.emission + s.albedo * (direct + bounced)
                    }
                };
                *pixel = tone_map.apply(color);
            }
        });
    }

    pub fn bytes(&self) -> Vec<u8> {
        self.pixels.concat()
    }
}

/// Blends the four closest indirect samples that lie on the same surface.
fn upsample(indirect: &[Indirect], columns: usize, x: usize, y: usize, hit: &Hit) -> Option<Vec3> {
    let rows = indirect.len() / columns;
    let grid = |i: usize| ((i as f32 + 0.5) / BLOCK as f32 - 0.5).max(0.0);
    let (gx, gy) = (grid(x), grid(y));
    let (x0, y0) = (gx as usize, gy as usize);
    let (fx, fy) = (gx - x0 as f32, gy - y0 as f32);
    let (mut sum, mut total) = (Vec3::ZERO, 0.0);
    for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
        let s = &indirect[(y0 + dy).min(rows - 1) * columns + (x0 + dx).min(columns - 1)];
        if !s.matches(hit, 0.1) {
            continue;
        }
        let wx = if dx == 0 { 1.0 - fx } else { fx };
        let wy = if dy == 0 { 1.0 - fy } else { fy };
        sum += s.light * (wx * wy);
        total += wx * wy;
    }
    (total > 0.05).then(|| sum * (1.0 / total))
}

/// Final color curve. The gamma comes from a table because `powf` is slow.
struct ToneMap {
    /// Indexed by the square root of the color, which spreads the dark tones.
    gamma: [u8; 1024],
}

impl ToneMap {
    fn new() -> ToneMap {
        let gamma = std::array::from_fn(|i| {
            let root = i as f32 / 1023.0;
            (root.powf(2.0 / 2.2) * 255.0 + 0.5) as u8
        });
        ToneMap { gamma }
    }

    /// ACES-like curve (Narkowicz), so bright lights do not clip harshly.
    fn apply(&self, c: Vec3) -> [u8; 3] {
        [c.x, c.y, c.z].map(|v| {
            let v = v * 0.9;
            let v = (v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14);
            self.gamma[(v.clamp(0.0, 1.0).sqrt() * 1023.0 + 0.5) as usize]
        })
    }
}
