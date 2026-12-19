//! Checks the promises made in the README.

use chromia::{
    shade_chrome, sphere_map_direction, sphere_map_uv, vec3, write_png, ChromeMap, ChromeMode,
    HybridVolume, Layer, Preset, Scene, Source, Surface, Vec3, View, VolumeConfig,
};

/// A glowing or lit ball. Enough to build every test scene.
#[derive(Clone, Copy)]
struct Ball {
    center: Vec3,
    radius: f32,
    emission: Vec3,
    moves: bool,
}

struct Balls(Vec<Ball>);

impl Balls {
    fn closest(&self, p: Vec3, layer: Layer) -> Option<(f32, &Ball)> {
        self.0
            .iter()
            .filter(|b| layer == Layer::All || !b.moves)
            .map(|b| ((p - b.center).length() - b.radius, b))
            .min_by(|a, b| a.0.total_cmp(&b.0))
    }
}

impl Scene for Balls {
    fn distance(&self, p: Vec3, layer: Layer) -> f32 {
        self.closest(p, layer).map_or(f32::INFINITY, |(d, _)| d)
    }

    fn surface(&self, p: Vec3, layer: Layer) -> Surface {
        let (d, ball) = self.closest(p, layer).unwrap();
        let normal = (p - ball.center).normalized();
        Surface {
            position: p - normal * d,
            normal,
            albedo: Vec3::ZERO,
            emission: ball.emission,
        }
    }

    fn direct_light(&self, _: Vec3, _: Vec3) -> Vec3 {
        Vec3::ZERO
    }
}

const RED: Vec3 = vec3(2.0, 0.0, 0.0);
const BLUE: Vec3 = vec3(0.0, 0.0, 2.0);
const FORWARD: Vec3 = vec3(0.0, 0.0, -1.0);

fn ball(center: Vec3, radius: f32, emission: Vec3, moves: bool) -> Ball {
    Ball { center, radius, emission, moves }
}

fn volume(scene: &Balls) -> HybridVolume {
    HybridVolume::new(scene, VolumeConfig::default(), Vec3::ZERO)
}

fn look(volume: &mut HybridVolume, source: Source, dir: Vec3) -> Vec3 {
    volume.source = source;
    volume.trace_cone(Vec3::ZERO, dir, 0.06, 64.0)
}

#[test]
fn same_seed_gives_the_same_map() {
    for preset in Preset::ALL {
        let params = preset.params();
        let map = ChromeMap::generate(&params, 64).to_rgb8();
        assert_eq!(map, ChromeMap::generate(&params, 64).to_rgb8());
        let mut other = params;
        other.seed += 1;
        assert_ne!(map, ChromeMap::generate(&other, 64).to_rgb8(), "{}", preset.name());
        assert_eq!(preset.name().parse(), Ok(preset));
    }
    assert!("silver".parse::<Preset>().is_err());
}

#[test]
fn sphere_map_coordinates_round_trip() {
    // Reflecting straight back at the viewer hits the middle of the texture.
    assert_eq!(sphere_map_uv(vec3(0.0, 0.0, 1.0)), (0.5, 0.5));
    for (u, v) in [(0.5, 0.2), (0.3, 0.6), (0.75, 0.4), (0.5, 0.9)] {
        let (u2, v2) = sphere_map_uv(sphere_map_direction(u, v));
        assert!((u - u2).abs() < 1e-3 && (v - v2).abs() < 1e-3, "({u}, {v}) -> ({u2}, {v2})");
    }
}

#[test]
fn distant_static_light_needs_the_octree() {
    let scene = Balls(vec![ball(vec3(0.0, 0.0, -24.0), 4.0, RED, false)]);
    let mut volume = volume(&scene);
    assert!(look(&mut volume, Source::Hybrid, FORWARD).x > 1.0);
    assert!(look(&mut volume, Source::OctreeOnly, FORWARD).x > 1.0);
    assert_eq!(look(&mut volume, Source::ClipmapOnly, FORWARD), Vec3::ZERO);
}

#[test]
fn moving_light_needs_the_clipmap() {
    let scene = Balls(vec![ball(vec3(0.0, 0.0, -1.2), 0.5, BLUE, true)]);
    let mut volume = volume(&scene);
    assert!(look(&mut volume, Source::Hybrid, FORWARD).z > 1.0);
    assert!(look(&mut volume, Source::ClipmapOnly, FORWARD).z > 1.0);
    assert_eq!(look(&mut volume, Source::OctreeOnly, FORWARD), Vec3::ZERO);
}

#[test]
fn near_objects_hide_far_ones() {
    let scene = Balls(vec![
        ball(vec3(0.0, 0.0, -1.5), 0.6, BLUE, true),
        ball(vec3(0.0, 0.0, -24.0), 4.0, RED, false),
    ]);
    let seen = look(&mut volume(&scene), Source::Hybrid, FORWARD);
    assert!(seen.z > 1.0 && seen.x < 0.2, "{seen:?}");
}

#[test]
fn light_follows_the_scene() {
    let mut scene = Balls(vec![
        ball(vec3(0.0, 0.0, -1.2), 0.5, BLUE, true),
        ball(vec3(0.0, 0.0, 24.0), 4.0, RED, false),
    ]);
    let mut volume = volume(&scene);
    scene.0[0].center = vec3(1.2, 0.0, 0.0);
    scene.0[1].emission = vec3(0.0, 2.0, 0.0);
    // The octree surfaces are stored when it is built, so only the moving ball
    // changes place and color here.
    for _ in 0..4 {
        volume.update(&scene, Vec3::ZERO);
    }
    assert_eq!(look(&mut volume, Source::Hybrid, FORWARD), Vec3::ZERO);
    assert!(look(&mut volume, Source::Hybrid, vec3(1.0, 0.0, 0.0)).z > 1.0);
}

#[test]
fn indirect_light_is_close_to_the_exact_answer() {
    // A ball of radius r and brightness L at distance d gives L * (r / d)^2.
    for (d, r) in [(6.0, 3.0), (12.0, 4.0), (12.0, 8.0)] {
        let scene = Balls(vec![ball(vec3(0.0, d, 0.0), r, RED, false)]);
        let volume = volume(&scene);
        let exact = RED.x * (r / d) * (r / d);
        let front = volume.irradiance(Vec3::ZERO, Vec3::UP).x;
        let back = volume.irradiance(Vec3::ZERO, -Vec3::UP).x;
        // Cone tracing is an approximation: it blurs, and it leaks a little.
        assert!((0.6..1.7).contains(&(front / exact)), "d={d} r={r}: {front} vs {exact}");
        assert!(back < front * 0.15, "d={d} r={r}: {back} leaked from {front}");
    }
}

#[test]
fn walls_on_the_grid_lines_do_not_vanish() {
    // A huge ball is almost a flat floor. Its top sits exactly on a grid line.
    let scene = Balls(vec![ball(vec3(0.0, -101.0, 0.0), 100.0, RED, false)]);
    let mut volume = volume(&scene);
    for source in [Source::Hybrid, Source::ClipmapOnly, Source::OctreeOnly] {
        let down = look(&mut volume, source, -Vec3::UP);
        assert!(down.x > 1.8, "{source:?}: {down:?}");
    }
}

/// The point of the whole project.
#[test]
fn only_global_chrome_reacts_to_the_place() {
    let view = View { right: vec3(1.0, 0.0, 0.0), up: Vec3::UP, forward: FORWARD };
    let map = ChromeMap::generate(&Preset::Classic.params(), 128);
    let shade = |emission: Vec3, mode: ChromeMode| {
        // The chrome faces the camera, so it reflects what is behind it.
        let scene = Balls(vec![ball(vec3(0.0, 0.0, 12.0), 8.0, emission, false)]);
        let n = vec3(0.0, 0.0, 1.0);
        shade_chrome(&map, &volume(&scene), mode, &view, Vec3::ZERO, n, FORWARD)
    };
    assert_eq!(shade(RED, ChromeMode::Ps2), shade(BLUE, ChromeMode::Ps2));

    let (red, blue) = (shade(RED, ChromeMode::Hybrid), shade(BLUE, ChromeMode::Hybrid));
    assert!(red.x > 0.1 && red.z == 0.0, "{red:?}");
    assert!(blue.z > 0.1 && blue.x == 0.0, "{blue:?}");

    // PS2 chrome glows in the dark. Global chrome does not.
    assert!(shade(Vec3::ZERO, ChromeMode::Ps2).luminance() > 0.05);
    assert_eq!(shade(Vec3::ZERO, ChromeMode::Hybrid), Vec3::ZERO);
}

#[test]
fn an_empty_world_is_fine() {
    let scene = Balls(Vec::new());
    let config = VolumeConfig { ambient: vec3(0.1, 0.2, 0.3), ..Default::default() };
    let mut volume = HybridVolume::new(&scene, config, Vec3::ZERO);
    volume.update(&scene, vec3(1000.0, 0.0, 0.0));
    assert_eq!(volume.trace_cone(Vec3::ZERO, FORWARD, 0.5, 64.0), config.ambient);
}

#[test]
fn png_is_well_formed() {
    let mut png = Vec::new();
    write_png(&mut png, 2, 1, &[255, 0, 0, 0, 0, 255]).unwrap();
    assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));
    // Checksum of an empty IEND chunk, the same in every valid PNG.
    assert!(png.ends_with(b"\0\0\0\0IEND\xAE\x42\x60\x82"));
    assert!(write_png(Vec::new(), 2, 2, &[0; 3]).is_err());
    assert!(write_png(Vec::new(), 0, 0, &[]).is_err());
}
