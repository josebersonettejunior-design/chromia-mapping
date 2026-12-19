//! # Chromia: Global Chrome Mapping
//!
//! PS2-style chrome (a small pre-rendered sphere map) that reacts to the real
//! lighting of the scene, computed every frame by a hybrid of two voxel
//! global-illumination techniques:
//!
//! * [`Clipmap`] (VXGI style): dense nested 3D grids that follow the camera.
//!   They are rebuilt all the time, so moving objects show up in them.
//! * [`Octree`] (SVOGI style): a sparse voxel octree covering the whole static
//!   world. Its shape is built once; only its lighting is refreshed.
//!
//! [`HybridVolume`] cone-traces through both, and [`shade_chrome`] combines the
//! result with a procedural [`ChromeMap`].
//!
//! This file is the whole technique. It is safe Rust, runs on the CPU and has no
//! dependencies, so it can be used as a crate or copied into a project.
//!
//! The chrome map works on its own too:
//!
//! ```
//! use chromia::{ChromeMap, Preset};
//!
//! let mut params = Preset::Y2k.params();
//! params.seed = 42;
//! let map = ChromeMap::generate(&params, 256);
//! let pixels = map.to_rgb8(); // 256 x 256 RGB, ready for a texture
//! # assert_eq!(pixels.len(), 256 * 256 * 3);
//! ```

#![forbid(unsafe_code)]

use std::io::{self, Write};
use std::ops::{Add, AddAssign, Mul, Neg, Range, Sub};
use std::str::FromStr;
use std::sync::Mutex;

// ---------------------------------------------------------------------------
// Math
// ---------------------------------------------------------------------------

/// Three `f32`s: a position, a direction or a linear RGB color.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

/// `f32::max` without the NaN handling, which is a single CPU instruction.
fn max(a: f32, b: f32) -> f32 {
    if a > b {
        a
    } else {
        b
    }
}

fn min(a: f32, b: f32) -> f32 {
    if a < b {
        a
    } else {
        b
    }
}

/// Shorthand for building a [`Vec3`].
pub const fn vec3(x: f32, y: f32, z: f32) -> Vec3 {
    Vec3 { x, y, z }
}

impl Vec3 {
    pub const ZERO: Vec3 = vec3(0.0, 0.0, 0.0);
    pub const ONE: Vec3 = vec3(1.0, 1.0, 1.0);
    pub const UP: Vec3 = vec3(0.0, 1.0, 0.0);

    pub const fn splat(v: f32) -> Vec3 {
        vec3(v, v, v)
    }

    pub fn dot(self, o: Vec3) -> f32 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }

    pub fn cross(self, o: Vec3) -> Vec3 {
        vec3(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )
    }

    pub fn length(self) -> f32 {
        self.dot(self).sqrt()
    }

    /// Unit vector, or zero when the input has no length.
    pub fn normalized(self) -> Vec3 {
        let len = self.length();
        if len > 1e-12 {
            self * (1.0 / len)
        } else {
            Vec3::ZERO
        }
    }

    pub fn lerp(self, o: Vec3, t: f32) -> Vec3 {
        self + (o - self) * t
    }

    /// Mirrors an incoming direction around the normal `n`.
    pub fn reflect(self, n: Vec3) -> Vec3 {
        self - n * (2.0 * self.dot(n))
    }

    pub fn abs(self) -> Vec3 {
        vec3(self.x.abs(), self.y.abs(), self.z.abs())
    }

    pub fn max(self, o: Vec3) -> Vec3 {
        vec3(max(self.x, o.x), max(self.y, o.y), max(self.z, o.z))
    }

    pub fn max_component(self) -> f32 {
        max(max(self.x, self.y), self.z)
    }

    pub fn min_component(self) -> f32 {
        min(min(self.x, self.y), self.z)
    }

    /// Perceived brightness of a linear RGB color (Rec. 709).
    pub fn luminance(self) -> f32 {
        self.dot(vec3(0.2126, 0.7152, 0.0722))
    }
}

impl Add for Vec3 {
    type Output = Vec3;
    fn add(self, o: Vec3) -> Vec3 {
        vec3(self.x + o.x, self.y + o.y, self.z + o.z)
    }
}

impl AddAssign for Vec3 {
    fn add_assign(&mut self, o: Vec3) {
        *self = *self + o;
    }
}

impl Sub for Vec3 {
    type Output = Vec3;
    fn sub(self, o: Vec3) -> Vec3 {
        vec3(self.x - o.x, self.y - o.y, self.z - o.z)
    }
}

impl Mul<f32> for Vec3 {
    type Output = Vec3;
    fn mul(self, s: f32) -> Vec3 {
        vec3(self.x * s, self.y * s, self.z * s)
    }
}

impl Mul for Vec3 {
    type Output = Vec3;
    fn mul(self, o: Vec3) -> Vec3 {
        vec3(self.x * o.x, self.y * o.y, self.z * o.z)
    }
}

impl Neg for Vec3 {
    type Output = Vec3;
    fn neg(self) -> Vec3 {
        vec3(-self.x, -self.y, -self.z)
    }
}

/// Smooth 0 to 1 transition while `x` goes from `a` to `b`.
pub fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Runs `f` for every job, spread over all the cores. Starting the threads has a
/// cost, so one call with many jobs is better than many calls.
pub fn parallel_for<I, F>(jobs: I, f: F)
where
    I: Iterator + Send,
    I::Item: Send,
    F: Fn(I::Item) + Sync,
{
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    let threads = jobs.size_hint().1.map_or(cores, |jobs| jobs.min(cores));
    let queue = Mutex::new(jobs);
    let work = || loop {
        let job = queue.lock().unwrap().next();
        match job {
            Some(job) => f(job),
            None => break,
        }
    };
    std::thread::scope(|scope| {
        for _ in 1..threads {
            scope.spawn(work);
        }
        work();
    });
}

/// Splits `data` into chunks and processes them on all the cores. `f` receives
/// the chunk index and the chunk.
pub fn parallel_chunks<T, F>(data: &mut [T], chunk: usize, f: F)
where
    T: Send,
    F: Fn(usize, &mut [T]) + Sync,
{
    parallel_for(data.chunks_mut(chunk.max(1)).enumerate(), |(i, part)| f(i, part));
}

// ---------------------------------------------------------------------------
// Procedural chrome map (the PS2 part)
// ---------------------------------------------------------------------------

/// Recipe for a procedural chrome reflection. Colors are linear RGB.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChromeParams {
    /// Color straight up.
    pub zenith: Vec3,
    /// Sky color touching the horizon line.
    pub sky: Vec3,
    /// Ground color touching the horizon line.
    pub ground: Vec3,
    /// Color straight down.
    pub nadir: Vec3,
    /// Height of the horizon line, from -1 to 1.
    pub horizon: f32,
    /// Softness of the horizon line. Small values look like polished metal.
    pub softness: f32,
    /// How much noise bends the reflection.
    pub warp: f32,
    /// Size of the noise. Bigger values mean smaller ripples.
    pub warp_scale: f32,
    /// Strength of the dark and bright bands.
    pub bands: f32,
    /// How many bands there are.
    pub band_count: f32,
    /// Number of studio lights.
    pub lights: u32,
    /// Brightness of the studio lights.
    pub light_intensity: f32,
    /// The same seed always gives the same image.
    pub seed: u32,
}

/// Ready-made chrome looks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Preset {
    Classic,
    Gold,
    Liquid,
    Y2k,
}

impl Preset {
    pub const ALL: [Preset; 4] = [Preset::Classic, Preset::Gold, Preset::Liquid, Preset::Y2k];

    pub fn name(self) -> &'static str {
        match self {
            Preset::Classic => "classic",
            Preset::Gold => "gold",
            Preset::Liquid => "liquid",
            Preset::Y2k => "y2k",
        }
    }

    pub fn params(self) -> ChromeParams {
        let classic = ChromeParams {
            zenith: vec3(0.10, 0.16, 0.30),
            sky: vec3(1.00, 1.05, 1.10),
            ground: vec3(0.03, 0.03, 0.04),
            nadir: vec3(0.62, 0.60, 0.58),
            horizon: 0.0,
            softness: 0.025,
            warp: 0.10,
            warp_scale: 2.2,
            bands: 0.0,
            band_count: 2.0,
            lights: 3,
            light_intensity: 1.6,
            seed: 7,
        };
        match self {
            Preset::Classic => classic,
            Preset::Gold => ChromeParams {
                zenith: vec3(0.36, 0.17, 0.03),
                sky: vec3(1.25, 0.88, 0.36),
                ground: vec3(0.10, 0.035, 0.005),
                nadir: vec3(0.85, 0.48, 0.12),
                ..classic
            },
            Preset::Liquid => ChromeParams {
                zenith: vec3(0.22, 0.23, 0.26),
                nadir: vec3(0.50, 0.50, 0.53),
                softness: 0.06,
                warp: 0.55,
                warp_scale: 1.7,
                bands: 0.55,
                band_count: 1.6,
                ..classic
            },
            Preset::Y2k => ChromeParams {
                zenith: vec3(0.10, 0.06, 0.42),
                sky: vec3(0.75, 1.05, 1.30),
                ground: vec3(0.16, 0.02, 0.22),
                nadir: vec3(0.95, 0.45, 0.85),
                warp: 0.22,
                bands: 0.25,
                band_count: 2.4,
                lights: 4,
                ..classic
            },
        }
    }
}

impl FromStr for Preset {
    type Err = String;
    fn from_str(s: &str) -> Result<Preset, String> {
        Preset::ALL
            .into_iter()
            .find(|p| p.name() == s)
            .ok_or_else(|| format!("unknown preset '{s}' (try classic, gold, liquid or y2k)"))
    }
}

/// A pre-rendered sphere map, the same kind of texture PS2 games used for metal.
#[derive(Clone, Debug)]
pub struct ChromeMap {
    size: usize,
    texels: Vec<Vec3>,
    mean: f32,
}

impl ChromeMap {
    /// Renders the map. Do this once, at load time.
    pub fn generate(params: &ChromeParams, size: usize) -> ChromeMap {
        let size = size.max(2);
        let mut texels = vec![Vec3::ZERO; size * size];
        let lights = studio_lights(params);
        parallel_chunks(&mut texels, size, |y, row| {
            for (x, out) in row.iter_mut().enumerate() {
                // 2x2 supersampling keeps the horizon line clean.
                for (ox, oy) in [(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)] {
                    let u = (x as f32 + ox) / size as f32;
                    let v = (y as f32 + oy) / size as f32;
                    *out += chrome_color(params, &lights, sphere_map_direction(u, v)) * 0.25;
                }
            }
        });
        // Only the disc is ever sampled, so only the disc counts for the average.
        let (mut sum, mut count) = (0.0f64, 0u32);
        for (i, c) in texels.iter().enumerate() {
            let u = ((i % size) as f32 + 0.5) / size as f32 * 2.0 - 1.0;
            let v = ((i / size) as f32 + 0.5) / size as f32 * 2.0 - 1.0;
            if u * u + v * v <= 1.0 {
                sum += f64::from(c.luminance());
                count += 1;
            }
        }
        let mean = (sum / f64::from(count.max(1))) as f32;
        ChromeMap { size, texels, mean: mean.max(1e-4) }
    }

    pub fn size(&self) -> usize {
        self.size
    }

    /// Average brightness, used to turn the map into a detail layer.
    pub fn mean_luminance(&self) -> f32 {
        self.mean
    }

    /// Bilinear lookup, with `u` and `v` from 0 to 1.
    pub fn sample(&self, u: f32, v: f32) -> Vec3 {
        let last = (self.size - 1) as f32;
        let x = (u * self.size as f32 - 0.5).clamp(0.0, last);
        let y = (v * self.size as f32 - 0.5).clamp(0.0, last);
        let (x0, y0) = (x as usize, y as usize);
        let (x1, y1) = ((x0 + 1).min(self.size - 1), (y0 + 1).min(self.size - 1));
        let (fx, fy) = (x - x0 as f32, y - y0 as f32);
        let at = |x: usize, y: usize| self.texels[y * self.size + x];
        at(x0, y0)
            .lerp(at(x1, y0), fx)
            .lerp(at(x0, y1).lerp(at(x1, y1), fx), fy)
    }

    /// 8-bit sRGB pixels, ready for [`write_png`].
    pub fn to_rgb8(&self) -> Vec<u8> {
        self.texels.iter().flat_map(|&c| to_srgb8(c)).collect()
    }
}

/// Texture coordinate for a reflection vector in eye space (+X right, +Y up,
/// +Z toward the viewer). Same formula as OpenGL's `GL_SPHERE_MAP`.
pub fn sphere_map_uv(r: Vec3) -> (f32, f32) {
    let m = 2.0 * (r.x * r.x + r.y * r.y + (r.z + 1.0) * (r.z + 1.0)).sqrt();
    if m < 1e-6 {
        return (0.5, 0.0);
    }
    (0.5 + r.x / m, 0.5 - r.y / m)
}

/// Inverse of [`sphere_map_uv`]. Points outside the disc clamp to its edge.
pub fn sphere_map_direction(u: f32, v: f32) -> Vec3 {
    let (mut x, mut y) = (u * 2.0 - 1.0, 1.0 - v * 2.0);
    let len = (x * x + y * y).sqrt();
    if len > 1.0 {
        x /= len;
        y /= len;
    }
    let z = (1.0 - x * x - y * y).max(0.0).sqrt();
    vec3(2.0 * z * x, 2.0 * z * y, 2.0 * z * z - 1.0)
}

fn chrome_color(p: &ChromeParams, lights: &[Vec3], dir: Vec3) -> Vec3 {
    let noise = fbm(dir * p.warp_scale, p.seed) * 2.0 - 1.0;
    let height = dir.y + p.warp * noise - p.horizon;
    let up = height.clamp(0.0, 1.0).powf(0.65);
    let down = (-height).clamp(0.0, 1.0).powf(0.65);
    let sky = p.sky.lerp(p.zenith, up);
    let ground = p.ground.lerp(p.nadir, down);
    let softness = p.softness.max(1e-3);
    let mut color = ground.lerp(sky, smoothstep(-softness, softness, height));
    let wave = (height * p.band_count * std::f32::consts::TAU + noise * 3.0).sin();
    color = color * (1.0 + p.bands * wave).max(0.0);
    for &light in lights {
        // A long softbox: narrow from side to side, tall from bottom to top.
        let side = light.cross(Vec3::UP).normalized();
        let across = smoothstep(0.11, 0.07, dir.dot(side).abs());
        let along = smoothstep(0.50, 0.42, dir.dot(side.cross(light)).abs());
        if dir.dot(light) > 0.0 {
            color += Vec3::splat(p.light_intensity * across * along);
        }
    }
    color
}

fn studio_lights(p: &ChromeParams) -> Vec<Vec3> {
    (0..p.lights as i32)
        .map(|i| {
            let angle = hash(i, 11, 3, p.seed) * std::f32::consts::TAU;
            let height = 0.35 + 0.5 * hash(i, 5, 17, p.seed);
            let flat = (1.0 - height * height).sqrt();
            vec3(angle.cos() * flat, height, angle.sin() * flat)
        })
        .collect()
}

/// Hash of a lattice point, from 0 to 1.
fn hash(x: i32, y: i32, z: i32, seed: u32) -> f32 {
    let mut h = seed.wrapping_mul(0x9E37_79B9)
        ^ (x as u32).wrapping_mul(0x85EB_CA6B)
        ^ (y as u32).wrapping_mul(0xC2B2_AE35)
        ^ (z as u32).wrapping_mul(0x27D4_EB2F);
    h = (h ^ (h >> 15)).wrapping_mul(0x2C1B_3C6D);
    h = (h ^ (h >> 12)).wrapping_mul(0x297A_2D39);
    (h ^ (h >> 15)) as f32 / u32::MAX as f32
}

fn value_noise(p: Vec3, seed: u32) -> f32 {
    let (x, y, z) = (p.x.floor(), p.y.floor(), p.z.floor());
    let fade = |t: f32| t * t * (3.0 - 2.0 * t);
    let (fx, fy, fz) = (fade(p.x - x), fade(p.y - y), fade(p.z - z));
    let (x, y, z) = (x as i32, y as i32, z as i32);
    let mix = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let row = |y: i32, z: i32| mix(hash(x, y, z, seed), hash(x + 1, y, z, seed), fx);
    let slice = |z: i32| mix(row(y, z), row(y + 1, z), fy);
    mix(slice(z), slice(z + 1), fz)
}

fn fbm(p: Vec3, seed: u32) -> f32 {
    let (mut sum, mut amplitude, mut scale) = (0.0, 0.5, 1.0);
    for octave in 0..3 {
        sum += value_noise(p * scale, seed.wrapping_add(octave)) * amplitude;
        amplitude *= 0.5;
        scale *= 2.0;
    }
    sum / 0.875
}

// ---------------------------------------------------------------------------
// What the voxelizer needs to know about a scene
// ---------------------------------------------------------------------------

/// Which objects a query should consider.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layer {
    /// Only what never moves. This is what goes into the octree.
    Static,
    /// Everything. This is what goes into the clipmap.
    All,
}

/// A point on the surface of an object.
#[derive(Clone, Copy, Debug, Default)]
pub struct Surface {
    pub position: Vec3,
    pub normal: Vec3,
    pub albedo: Vec3,
    pub emission: Vec3,
}

/// Implement this to light your own world with Chromia.
pub trait Scene: Sync {
    /// Signed distance from `p` to the closest surface.
    fn distance(&self, p: Vec3, layer: Layer) -> f32;

    /// The surface closest to `p`.
    fn surface(&self, p: Vec3, layer: Layer) -> Surface;

    /// Direct light arriving at a surface point, shadows included.
    fn direct_light(&self, p: Vec3, n: Vec3) -> Vec3;
}

/// Light stored in a voxel: color already multiplied by the opacity `a`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct Radiance {
    pub rgb: Vec3,
    pub a: f32,
}

impl Radiance {
    pub const EMPTY: Radiance = Radiance { rgb: Vec3::ZERO, a: 0.0 };

    fn lerp(self, o: Radiance, t: f32) -> Radiance {
        Radiance { rgb: self.rgb.lerp(o.rgb, t), a: self.a + (o.a - self.a) * t }
    }
}

/// A voxel is solid when its center is this close to a surface, in voxels.
/// Just above half, so a wall that falls exactly between two voxels survives.
/// Thicker shells make small objects cast too much light.
const SHELL: f32 = 0.51;

fn light_surface<S: Scene + ?Sized>(scene: &S, s: &Surface) -> Radiance {
    Radiance {
        rgb: s.emission + s.albedo * scene.direct_light(s.position, s.normal),
        a: 1.0,
    }
}

/// A piece of the lighting work of one frame.
enum Job<'a> {
    /// One slice of a clipmap grid.
    Slice { origin: Vec3, voxel: f32, z: usize, cells: &'a mut [Radiance] },
    /// A few octree leaves and their surfaces.
    Leaves { nodes: &'a mut [Node], surfaces: &'a [Surface] },
}

impl Job<'_> {
    fn run<S: Scene + ?Sized>(self, scene: &S) {
        match self {
            Job::Slice { origin, voxel, z, cells } => {
                for (i, cell) in cells.iter_mut().enumerate() {
                    let index = vec3((i % GRID) as f32, (i / GRID) as f32, z as f32);
                    let p = origin + (index + Vec3::splat(0.5)) * voxel;
                    *cell = if scene.distance(p, Layer::All).abs() < voxel * SHELL {
                        light_surface(scene, &scene.surface(p, Layer::All))
                    } else {
                        Radiance::EMPTY
                    };
                }
            }
            Job::Leaves { nodes, surfaces } => {
                for (node, surface) in nodes.iter_mut().zip(surfaces) {
                    node.light = light_surface(scene, surface);
                }
            }
        }
    }
}

fn trilinear(c: [Radiance; 8], fx: f32, fy: f32, fz: f32) -> Radiance {
    let (gx, gy, gz) = (1.0 - fx, 1.0 - fy, 1.0 - fz);
    let weights = [
        gx * gy * gz,
        fx * gy * gz,
        gx * fy * gz,
        fx * fy * gz,
        gx * gy * fz,
        fx * gy * fz,
        gx * fy * fz,
        fx * fy * fz,
    ];
    // Plain arrays let the compiler use SIMD here.
    let mut sum = [0.0f32; 4];
    for (c, w) in c.iter().zip(weights) {
        let c = [c.rgb.x, c.rgb.y, c.rgb.z, c.a];
        for (s, c) in sum.iter_mut().zip(c) {
            *s += c * w;
        }
    }
    Radiance { rgb: vec3(sum[0], sum[1], sum[2]), a: sum[3] }
}

// ---------------------------------------------------------------------------
// Clipmap (VXGI style)
// ---------------------------------------------------------------------------

const GRID: usize = 32;

struct Cascade {
    voxel: f32,
    origin: Vec3,
    cells: Vec<Radiance>,
}

impl Cascade {
    /// Moves the grid to `center` and returns the work needed to refill it.
    fn jobs(&mut self, center: Vec3) -> impl Iterator<Item = Job<'_>> {
        // Move in steps of two voxels so the grid does not shimmer.
        let step = self.voxel * 2.0;
        let snap = |v: f32| (v / step).floor() * step - self.voxel * (GRID / 2) as f32;
        self.origin = vec3(snap(center.x), snap(center.y), snap(center.z));
        let (origin, voxel) = (self.origin, self.voxel);
        let slices = self.cells.chunks_mut(GRID * GRID).enumerate();
        slices.map(move |(z, cells)| Job::Slice { origin, voxel, z, cells })
    }

    /// Voxels between `p` and the border of the grid. Negative means outside.
    fn border(&self, p: Vec3) -> f32 {
        let g = (p - self.origin) * (1.0 / self.voxel) - Vec3::splat(0.5);
        min(g.min_component(), (GRID - 1) as f32 - g.max_component())
    }

    /// Trilinear lookup. `p` must be inside the grid.
    fn sample(&self, p: Vec3) -> Radiance {
        let g = (p - self.origin) * (1.0 / self.voxel) - Vec3::splat(0.5);
        let cell = |v: f32| (max(v, 0.0) as usize).min(GRID - 2);
        let (x, y, z) = (cell(g.x), cell(g.y), cell(g.z));
        let i = (z * GRID + y) * GRID + x;
        let near = &self.cells[i..i + GRID + 2];
        let far = &self.cells[i + GRID * GRID..i + GRID * GRID + GRID + 2];
        trilinear(
            [near[0], near[1], near[GRID], near[GRID + 1], far[0], far[1], far[GRID], far[GRID + 1]],
            g.x - x as f32,
            g.y - y as f32,
            g.z - z as f32,
        )
    }
}

/// Nested voxel grids centered on the camera. Each one is twice as big and half
/// as detailed as the previous one.
pub struct Clipmap {
    cascades: Vec<Cascade>,
}

impl Clipmap {
    fn new(voxel: f32, levels: usize) -> Clipmap {
        let cascades = (0..levels.max(1))
            .map(|i| Cascade {
                voxel: voxel * (1 << i) as f32,
                origin: Vec3::ZERO,
                cells: vec![Radiance::EMPTY; GRID * GRID * GRID],
            })
            .collect();
        Clipmap { cascades }
    }

    /// The finest grid is rebuilt every frame, the next one every 2, then every 4...
    fn jobs(&mut self, center: Vec3, frame: u32) -> impl Iterator<Item = Job<'_>> {
        let grids = self.cascades.iter_mut().enumerate();
        grids
            .filter(move |(i, _)| frame.is_multiple_of(1 << i))
            .flat_map(move |(_, cascade)| cascade.jobs(center))
    }

    /// Number of voxels that hold a surface right now.
    pub fn solid_voxels(&self) -> usize {
        self.cascades.iter().flat_map(|c| &c.cells).filter(|c| c.a > 0.0).count()
    }
}

// ---------------------------------------------------------------------------
// Sparse voxel octree (SVOGI style)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Default)]
struct Node {
    /// Index of the first existing child. Children are stored side by side.
    first_child: u32,
    /// One bit for each child that exists.
    mask: u8,
    light: Radiance,
}

/// Sparse voxel octree with the static part of the world.
pub struct Octree {
    origin: Vec3,
    size: f32,
    depth: u32,
    /// Breadth first, so parents always come before their children.
    nodes: Vec<Node>,
    /// Surfaces of the deepest nodes, in the same order as those nodes.
    leaves: Vec<Surface>,
    first_leaf: usize,
    cursor: usize,
}

impl Octree {
    fn build<S: Scene + ?Sized>(scene: &S, center: Vec3, size: f32, depth: u32) -> Octree {
        let depth = depth.clamp(1, 12);
        let mut nodes = vec![Node::default()];
        let mut level = vec![(0usize, center)];
        let mut first_leaf = 0;
        let mut leaves = Vec::new();
        for l in 1..=depth {
            let child_size = size / (1u32 << l) as f32;
            // Inner nodes use the full half diagonal so no surface is missed.
            let reach = child_size * if l == depth { SHELL } else { 0.87 };
            first_leaf = nodes.len();
            let mut next = Vec::new();
            for &(parent, parent_center) in &level {
                nodes[parent].first_child = nodes.len() as u32;
                for child in 0..8u8 {
                    let side = |bit: u8| if child & bit != 0 { 0.5 } else { -0.5 };
                    let c = parent_center + vec3(side(1), side(2), side(4)) * child_size;
                    if scene.distance(c, Layer::Static).abs() < reach {
                        nodes[parent].mask |= 1 << child;
                        next.push((nodes.len(), c));
                        nodes.push(Node::default());
                    }
                }
            }
            if l == depth {
                leaves = next.iter().map(|&(_, c)| scene.surface(c, Layer::Static)).collect();
            }
            level = next;
        }
        let origin = center - Vec3::splat(size * 0.5);
        Octree { origin, size, depth, nodes, leaves, first_leaf, cursor: 0 }
    }

    /// Work needed to recompute the light of the next `budget` leaves.
    fn jobs(&mut self, budget: usize) -> impl Iterator<Item = Job<'_>> {
        const CHUNK: usize = 256;
        let start = self.cursor;
        let end = (start + budget).min(self.leaves.len());
        self.cursor = if end == self.leaves.len() { 0 } else { end };
        let nodes = self.nodes[self.first_leaf + start..self.first_leaf + end].chunks_mut(CHUNK);
        let surfaces = self.leaves[start..end].chunks(CHUNK);
        nodes.zip(surfaces).map(|(nodes, surfaces)| Job::Leaves { nodes, surfaces })
    }

    /// Once all the leaves have new light, passes it on to the coarser levels.
    fn finish_jobs(&mut self) {
        if self.cursor == 0 && !self.leaves.is_empty() {
            for i in (0..self.first_leaf).rev() {
                self.nodes[i].light = self.combine_children(self.nodes[i]);
            }
        }
    }

    /// Merges the eight children as seen along each axis. A plain average would
    /// make walls fade away in the coarse levels.
    fn combine_children(&self, node: Node) -> Radiance {
        let mut c = [Radiance::EMPTY; 8];
        let mut next = node.first_child as usize;
        for (i, slot) in c.iter_mut().enumerate() {
            if node.mask & (1 << i) != 0 {
                *slot = self.nodes[next].light;
                next += 1;
            }
        }
        let mut sum = Radiance::EMPTY;
        for axis in [1usize, 2, 4] {
            for i in (0..8).filter(|i| i & axis == 0) {
                let (a, b) = (c[i], c[i | axis]);
                sum.a += 1.0 - (1.0 - a.a) * (1.0 - b.a);
                sum.rgb += a.rgb * (1.0 - b.a * 0.5) + b.rgb * (1.0 - a.a * 0.5);
            }
        }
        Radiance { rgb: sum.rgb * (1.0 / 12.0), a: sum.a / 12.0 }
    }

    /// Walks down from `node`, following the given bits of the coordinates.
    fn descend(&self, mut node: Node, bits: Range<u32>, x: i32, y: i32, z: i32) -> Option<Node> {
        for bit in bits.rev() {
            let child = (x >> bit & 1) | (y >> bit & 1) << 1 | (z >> bit & 1) << 2;
            if node.mask & (1 << child) == 0 {
                return None;
            }
            let before = (node.mask & ((1u8 << child) - 1)).count_ones();
            node = self.nodes[(node.first_child + before) as usize];
        }
        Some(node)
    }

    /// Trilinear lookup in the level whose voxels match `diameter`.
    fn sample(&self, p: Vec3, diameter: f32) -> Radiance {
        // Rounded log2, read straight from the float's exponent.
        let ratio = self.size / diameter * std::f32::consts::SQRT_2;
        let level = ((ratio.to_bits() >> 23) as i32 - 127).clamp(1, self.depth as i32) as u32;
        let side = 1i32 << level;
        let g = (p - self.origin) * (side as f32 / self.size) - Vec3::splat(0.5);
        if g.min_component() <= -1.0 || g.max_component() >= side as f32 {
            return Radiance::EMPTY;
        }
        // Adding one first makes the cast round down for the whole range.
        let cell = |v: f32| (v + 1.0) as i32 - 1;
        let (x, y, z) = (cell(g.x), cell(g.y), cell(g.z));

        // The eight corners usually share most of the path from the root, and an
        // empty shared node means that all of them are empty.
        let differ = (x ^ (x + 1)) | (y ^ (y + 1)) | (z ^ (z + 1));
        let own_bits = (32 - differ.leading_zeros()).min(level);
        let Some(shared) = self.descend(self.nodes[0], own_bits..level, x, y, z) else {
            return Radiance::EMPTY;
        };
        let inside = |v: i32| (0..side).contains(&v);
        let corners = std::array::from_fn(|i| {
            let i = i as i32;
            let (x, y, z) = (x + (i & 1), y + (i >> 1 & 1), z + (i >> 2));
            if !(inside(x) && inside(y) && inside(z)) {
                return Radiance::EMPTY;
            }
            self.descend(shared, 0..own_bits, x, y, z).map_or(Radiance::EMPTY, |n| n.light)
        });
        trilinear(corners, g.x - x as f32, g.y - y as f32, g.z - z as f32)
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    pub fn leaf_count(&self) -> usize {
        self.leaves.len()
    }
}

// ---------------------------------------------------------------------------
// Hybrid volume
// ---------------------------------------------------------------------------

/// Which structure answers the light queries. Useful to compare them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    /// Clipmap near the camera, octree far away.
    Hybrid,
    /// Only the clipmap: the distant world disappears.
    ClipmapOnly,
    /// Only the octree: moving objects disappear.
    OctreeOnly,
}

/// Size and detail of the voxel structures, in world units.
#[derive(Clone, Copy, Debug)]
pub struct VolumeConfig {
    /// Voxel size of the finest clipmap grid.
    pub voxel: f32,
    /// Number of nested grids.
    pub cascades: usize,
    /// Center of the cube covered by the octree.
    pub world_center: Vec3,
    /// Side of the cube covered by the octree.
    pub world_size: f32,
    /// Octree levels. The smallest voxel is `world_size / 2^depth`.
    pub octree_depth: u32,
    /// The octree light is fully refreshed once every this many frames.
    pub relight_frames: usize,
    /// Light that comes from outside the world.
    pub ambient: Vec3,
}

impl Default for VolumeConfig {
    fn default() -> VolumeConfig {
        VolumeConfig {
            voxel: 0.125,
            cascades: 3,
            world_center: Vec3::ZERO,
            world_size: 64.0,
            octree_depth: 7,
            relight_frames: 4,
            ambient: Vec3::ZERO,
        }
    }
}

/// Voxels over which the last grid fades into the octree.
const FADE: f32 = 4.0;

/// Cosine and sine of five directions evenly spread around a circle.
const RING: [(f32, f32); 5] = [
    (1.0, 0.0),
    (0.309_017, 0.951_057),
    (-0.809_017, 0.587_785),
    (-0.809_017, -0.587_785),
    (0.309_017, -0.951_057),
];

/// Clipmap and octree working as a single light volume.
pub struct HybridVolume {
    pub source: Source,
    config: VolumeConfig,
    clipmap: Clipmap,
    octree: Octree,
    frame: u32,
}

impl HybridVolume {
    /// Voxelizes and lights everything. `focus` is usually the camera.
    pub fn new<S: Scene + ?Sized>(scene: &S, config: VolumeConfig, focus: Vec3) -> HybridVolume {
        let clipmap = Clipmap::new(config.voxel, config.cascades);
        let octree =
            Octree::build(scene, config.world_center, config.world_size, config.octree_depth);
        let leaves = octree.leaf_count();
        let mut volume =
            HybridVolume { source: Source::Hybrid, config, clipmap, octree, frame: 0 };
        volume.light(scene, focus, leaves);
        volume
    }

    /// Call once per frame. The cost is spread over several frames.
    pub fn update<S: Scene + ?Sized>(&mut self, scene: &S, focus: Vec3) {
        self.frame = self.frame.wrapping_add(1);
        let budget = self.octree.leaf_count().div_ceil(self.config.relight_frames.max(1));
        self.light(scene, focus, budget);
    }

    fn light<S: Scene + ?Sized>(&mut self, scene: &S, focus: Vec3, budget: usize) {
        let grids = self.clipmap.jobs(focus, self.frame);
        parallel_for(grids.chain(self.octree.jobs(budget)), |job| job.run(scene));
        self.octree.finish_jobs();
    }

    pub fn clipmap(&self) -> &Clipmap {
        &self.clipmap
    }

    pub fn octree(&self) -> &Octree {
        &self.octree
    }

    /// Light around `p`, averaged over a region of the given diameter.
    pub fn sample(&self, p: Vec3, diameter: f32) -> Radiance {
        if self.source == Source::OctreeOnly {
            return self.octree.sample(p, diameter);
        }
        let far = |p: Vec3| match self.source {
            Source::ClipmapOnly => Radiance::EMPTY,
            _ => self.octree.sample(p, diameter),
        };
        let cascades = &self.clipmap.cascades;
        for (i, cascade) in cascades.iter().enumerate() {
            let next = cascades.get(i + 1);
            // Too wide for this grid: use a coarser one, or the octree levels.
            let too_wide = diameter > cascade.voxel * 1.5;
            if too_wide && (next.is_some() || self.source == Source::Hybrid) {
                continue;
            }
            let border = cascade.border(p);
            if border <= 0.0 {
                continue;
            }
            let here = cascade.sample(p);
            if border >= FADE {
                return here;
            }
            let outside = match next {
                Some(n) if n.border(p) > 0.0 => n.sample(p),
                _ => far(p),
            };
            return outside.lerp(here, border / FADE);
        }
        far(p)
    }

    /// Size of the smallest voxels available around `p`. It grows smoothly with
    /// the distance to the camera, so no seam shows up between the grids.
    fn voxel_at(&self, p: Vec3) -> f32 {
        let leaf = self.octree.size / (1u32 << self.octree.depth) as f32;
        if self.source == Source::OctreeOnly {
            return leaf;
        }
        let finest = &self.clipmap.cascades[0];
        let reach = finest.voxel * (GRID / 2) as f32;
        let distance = (p - finest.origin - Vec3::splat(reach)).abs().max_component();
        let coarsest = self.clipmap.cascades[self.clipmap.cascades.len() - 1].voxel;
        (finest.voxel * distance / reach).clamp(finest.voxel, max(coarsest, leaf))
    }

    /// Follows a cone and returns the light it gathers, ambient included.
    /// `spread` is the tangent of half the cone angle: 0.05 is a blurry mirror,
    /// 0.6 is a quarter of the hemisphere.
    pub fn trace_cone(&self, origin: Vec3, dir: Vec3, spread: f32, max_distance: f32) -> Vec3 {
        let mut light = Radiance::EMPTY;
        let voxel = self.voxel_at(origin);
        let mut t = voxel;
        while t < max_distance && light.a < 0.96 {
            let diameter = max(2.0 * spread * t, voxel);
            let s = self.sample(origin + dir * t, diameter);
            if s.a > 1e-4 {
                // Steps are 3/4 of a voxel long: opacity becomes 1 - (1 - a)^0.75.
                let half = (1.0 - min(s.a, 1.0)).sqrt();
                let a = 1.0 - half * half.sqrt();
                let weight = (1.0 - light.a) * a / s.a;
                light.rgb += s.rgb * weight;
                light.a += s.a * weight;
            }
            t += diameter * 0.75;
        }
        light.rgb + self.config.ambient * (1.0 - light.a).max(0.0)
    }

    /// Start point that keeps a cone from hitting the surface it comes from.
    fn lift(&self, p: Vec3, n: Vec3) -> Vec3 {
        p + n * (self.voxel_at(p) * 1.5)
    }

    /// Indirect diffuse light at a surface point, from six wide cones.
    pub fn irradiance(&self, p: Vec3, n: Vec3) -> Vec3 {
        let helper = if n.y.abs() > 0.9 { vec3(1.0, 0.0, 0.0) } else { Vec3::UP };
        let side = n.cross(helper).normalized();
        let front = n.cross(side);
        let origin = self.lift(p, n);
        let mut sum = self.trace_cone(origin, n, 0.577, self.config.world_size) * 0.25;
        for (cos, sin) in RING {
            let around = side * cos + front * sin;
            let dir = n * 0.5 + around * 0.866;
            sum += self.trace_cone(origin, dir, 0.577, self.config.world_size) * 0.15;
        }
        sum
    }
}

// ---------------------------------------------------------------------------
// Global chrome mapping
// ---------------------------------------------------------------------------

/// How chrome surfaces are shaded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChromeMode {
    /// Only the sphere map, like on the PS2. Looks the same everywhere.
    Ps2,
    /// Only the voxel reflection. Correct colors, but blurry.
    Voxel,
    /// Sharp shapes from the sphere map, light and colors from the voxels.
    Hybrid,
}

/// Orientation of the camera, needed because sphere maps live in eye space.
#[derive(Clone, Copy, Debug)]
pub struct View {
    pub right: Vec3,
    pub up: Vec3,
    pub forward: Vec3,
}

/// Spread of the cone used for reflections.
const MIRROR: f32 = 0.06;

/// Color of a chrome surface. `incoming` is the unit direction from the camera
/// to the point `p`.
pub fn shade_chrome(
    map: &ChromeMap,
    volume: &HybridVolume,
    mode: ChromeMode,
    view: &View,
    p: Vec3,
    n: Vec3,
    incoming: Vec3,
) -> Vec3 {
    let r = incoming.reflect(n);
    let eye = vec3(r.dot(view.right), r.dot(view.up), -r.dot(view.forward));
    let (u, v) = sphere_map_uv(eye);
    let chrome = map.sample(u, v);
    if mode == ChromeMode::Ps2 {
        return chrome;
    }
    let origin = volume.lift(p, n);
    let mirror = volume.trace_cone(origin, r, MIRROR, volume.config.world_size);
    if mode == ChromeMode::Voxel {
        return mirror;
    }
    // The map becomes a detail layer with an average of 1, so it redraws the
    // light that is really there instead of adding light of its own.
    let detail = chrome * (1.0 / map.mean_luminance());
    let glow = volume.trace_cone(origin, r, 0.577, volume.config.world_size);
    mirror * Vec3::ONE.lerp(detail, 0.5) * 0.8 + glow * detail * 0.6
}

// ---------------------------------------------------------------------------
// Output
// ---------------------------------------------------------------------------

/// Linear color to 8-bit sRGB (gamma 2.2), clamping what is too bright.
pub fn to_srgb8(c: Vec3) -> [u8; 3] {
    let channel = |v: f32| (v.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0 + 0.5) as u8;
    [channel(c.x), channel(c.y), channel(c.z)]
}

/// Writes an uncompressed 8-bit RGB PNG.
pub fn write_png<W: Write>(mut out: W, width: usize, height: usize, rgb: &[u8]) -> io::Result<()> {
    if width == 0 || height == 0 || rgb.len() != width * height * 3 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "pixel data does not match the image size",
        ));
    }
    let mut raw = Vec::with_capacity(rgb.len() + height);
    for row in rgb.chunks(width * 3) {
        raw.push(0); // no filter
        raw.extend_from_slice(row);
    }
    let mut zlib = vec![0x78, 0x01];
    let mut blocks = raw.chunks(0xFFFF).peekable();
    while let Some(block) = blocks.next() {
        let len = block.len() as u16;
        zlib.push(u8::from(blocks.peek().is_none()));
        zlib.extend_from_slice(&len.to_le_bytes());
        zlib.extend_from_slice(&(!len).to_le_bytes());
        zlib.extend_from_slice(block);
    }
    zlib.extend_from_slice(&adler32(&raw).to_be_bytes());

    let mut header = Vec::with_capacity(13);
    header.extend_from_slice(&(width as u32).to_be_bytes());
    header.extend_from_slice(&(height as u32).to_be_bytes());
    header.extend_from_slice(&[8, 2, 0, 0, 0]); // 8 bits, RGB
    out.write_all(b"\x89PNG\r\n\x1a\n")?;
    for (kind, data) in [(b"IHDR", &header), (b"IDAT", &zlib), (b"IEND", &Vec::new())] {
        out.write_all(&(data.len() as u32).to_be_bytes())?;
        out.write_all(kind)?;
        out.write_all(data)?;
        out.write_all(&crc32(&[kind, data]).to_be_bytes())?;
    }
    out.flush()
}

fn crc32(parts: &[&[u8]]) -> u32 {
    let mut crc = u32::MAX;
    for &byte in parts.iter().copied().flatten() {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xEDB8_8320 & (crc & 1).wrapping_neg());
        }
    }
    !crc
}

fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for &byte in data {
        a = (a + u32::from(byte)) % 65_521;
        b = (b + a) % 65_521;
    }
    b << 16 | a
}
