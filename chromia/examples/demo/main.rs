//! Chromia demo. Run `cargo demo --help` to see the options.

mod render;
mod scene;
mod window;

use std::error::Error;
use std::fs::File;
use std::io::BufWriter;
use std::time::Instant;

use chromia::{
    vec3, write_png, ChromeMap, ChromeMode, HybridVolume, Preset, Source, VolumeConfig,
};
use render::{Camera, Frame, Renderer};
use scene::World;

const HELP: &str = "\
Chromia demo: PS2-style chrome lit by hybrid voxel global illumination

USAGE: cargo demo [OPTIONS]

With no output option, opens a window.

  --shot FILE        save one frame as PNG and exit
  --map FILE         save only the chrome map as PNG and exit
  --bench FRAMES     measure the speed without a window and exit

  --mode MODE        ps2, voxel or hybrid (default: hybrid)
  --light SOURCE     hybrid, clipmap or octree (default: hybrid)
  --preset NAME      classic, gold, liquid or y2k (default: classic)
  --seed NUMBER      change the procedural chrome
  --size WxH         resolution (default: 448x336)
  --map-size PIXELS  chrome map resolution (default: 256)
  --time SECONDS     starting point of the animation (default: 0)

KEYS
  1 2 3      PS2 only, voxels only, hybrid
  V          light source: hybrid, clipmap, octree
  C          next chrome preset
  W A S D    move          Q E    down and up
  Arrows     look          Space  pause          Esc  quit
";

struct Options {
    shot: Option<String>,
    map: Option<String>,
    bench: Option<u32>,
    mode: ChromeMode,
    light: Source,
    preset: Preset,
    seed: Option<u32>,
    size: (usize, usize),
    map_size: usize,
    time: f32,
}

pub struct Demo {
    world: World,
    volume: HybridVolume,
    map: ChromeMap,
    map_size: usize,
    preset: Preset,
    seed: Option<u32>,
    mode: ChromeMode,
    camera: Camera,
    renderer: Renderer,
    time: f32,
}

impl Demo {
    fn new(options: &Options) -> Demo {
        let mut world = World::new();
        world.animate(options.time);
        let camera = Camera { position: vec3(0.0, 1.9, 5.6), yaw: 0.0, pitch: -0.07 };
        let config = VolumeConfig { ambient: vec3(0.02, 0.025, 0.04), ..Default::default() };
        let mut volume = HybridVolume::new(&world, config, camera.focus());
        volume.source = options.light;
        Demo {
            world,
            volume,
            map: chrome_map(options.preset, options.seed, options.map_size),
            map_size: options.map_size,
            preset: options.preset,
            seed: options.seed,
            mode: options.mode,
            camera,
            renderer: Renderer::new(options.size.0, options.size.1),
            time: options.time,
        }
    }

    /// Moves the world forward and refreshes the light.
    fn advance(&mut self, dt: f32) {
        self.time += dt;
        self.world.animate(self.time);
        self.volume.update(&self.world, self.camera.focus());
    }

    fn render(&mut self) {
        self.renderer.render(&Frame {
            world: &self.world,
            volume: &self.volume,
            map: &self.map,
            mode: self.mode,
            camera: self.camera,
        });
    }

    fn next_preset(&mut self) {
        let now = Preset::ALL.iter().position(|&p| p == self.preset).unwrap_or(0);
        self.preset = Preset::ALL[(now + 1) % Preset::ALL.len()];
        self.map = chrome_map(self.preset, self.seed, self.map_size);
    }
}

fn chrome_map(preset: Preset, seed: Option<u32>, size: usize) -> ChromeMap {
    let mut params = preset.params();
    params.seed = seed.unwrap_or(params.seed);
    ChromeMap::generate(&params, size)
}

fn save(path: &str, width: usize, height: usize, rgb: &[u8]) -> Result<(), Box<dyn Error>> {
    let file = File::create(path).map_err(|e| format!("cannot create {path}: {e}"))?;
    write_png(BufWriter::new(file), width, height, rgb)?;
    println!("saved {path}");
    Ok(())
}

fn bench(mut demo: Demo, frames: u32) {
    println!(
        "{}x{}, {} octree nodes, {} octree leaves, {} solid clipmap voxels",
        demo.renderer.width,
        demo.renderer.height,
        demo.volume.octree().node_count(),
        demo.volume.octree().leaf_count(),
        demo.volume.clipmap().solid_voxels(),
    );
    let (mut light, mut draw) = (0.0, 0.0);
    for _ in 0..frames {
        let start = Instant::now();
        demo.advance(1.0 / 60.0);
        let lit = Instant::now();
        demo.render();
        light += (lit - start).as_secs_f64() * 1000.0;
        draw += lit.elapsed().as_secs_f64() * 1000.0;
    }
    let (light, draw) = (light / f64::from(frames), draw / f64::from(frames));
    let total = light + draw;
    let fps = 1000.0 / total;
    println!("light {light:.2} ms + image {draw:.2} ms = {total:.2} ms ({fps:.0} fps)");
}

/// Returns `None` when the user asked for help.
fn parse(mut args: impl Iterator<Item = String>) -> Result<Option<Options>, String> {
    let mut o = Options {
        shot: None,
        map: None,
        bench: None,
        mode: ChromeMode::Hybrid,
        light: Source::Hybrid,
        preset: Preset::Classic,
        seed: None,
        size: (448, 336),
        map_size: 256,
        time: 0.0,
    };
    while let Some(flag) = args.next() {
        if flag == "--help" || flag == "-h" {
            return Ok(None);
        }
        let value = args.next().ok_or_else(|| format!("missing value after '{flag}'"))?;
        let bad = || format!("invalid value '{value}' for '{flag}'");
        let pixels = |s: &str| s.parse().ok().filter(|n| (2..=8192).contains(n)).ok_or_else(bad);
        match flag.as_str() {
            "--shot" => o.shot = Some(value),
            "--map" => o.map = Some(value),
            "--bench" => o.bench = Some(value.parse().ok().filter(|&n| n > 0).ok_or_else(bad)?),
            "--mode" => {
                o.mode = match value.as_str() {
                    "ps2" => ChromeMode::Ps2,
                    "voxel" => ChromeMode::Voxel,
                    "hybrid" => ChromeMode::Hybrid,
                    _ => return Err(bad()),
                }
            }
            "--light" => {
                o.light = match value.as_str() {
                    "hybrid" => Source::Hybrid,
                    "clipmap" => Source::ClipmapOnly,
                    "octree" => Source::OctreeOnly,
                    _ => return Err(bad()),
                }
            }
            "--preset" => o.preset = value.parse()?,
            "--seed" => o.seed = Some(value.parse().map_err(|_| bad())?),
            "--size" => {
                let (w, h) = value.split_once('x').ok_or_else(bad)?;
                o.size = (pixels(w)?, pixels(h)?);
            }
            "--map-size" => o.map_size = pixels(&value)?,
            "--time" => {
                o.time = value.parse().ok().filter(|t: &f32| t.is_finite()).ok_or_else(bad)?
            }
            _ => return Err(format!("unknown option '{flag}'")),
        }
    }
    Ok(Some(o))
}

fn main() -> Result<(), Box<dyn Error>> {
    let options = match parse(std::env::args().skip(1)) {
        Ok(Some(options)) => options,
        Ok(None) => {
            print!("{HELP}");
            return Ok(());
        }
        Err(message) => {
            eprintln!("error: {message}\n\n{HELP}");
            std::process::exit(2);
        }
    };
    if let Some(path) = &options.map {
        let map = chrome_map(options.preset, options.seed, options.map_size);
        return save(path, map.size(), map.size(), &map.to_rgb8());
    }
    let mut demo = Demo::new(&options);
    if let Some(path) = &options.shot {
        demo.render();
        let renderer = &demo.renderer;
        return save(path, renderer.width, renderer.height, &renderer.bytes());
    }
    if let Some(frames) = options.bench {
        bench(demo, frames);
        return Ok(());
    }
    window::run(demo)
}
