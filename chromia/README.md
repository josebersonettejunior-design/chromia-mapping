# Chromia

**Global Chrome Mapping**: PS2-style chrome that reacts to the real light of the
scene. Pure Rust, real time, on the CPU.

*[Leia em português](README.pt-BR.md)*

| PS2 chrome | Chromia |
| --- | --- |
| ![The same sky on every object](docs/ps2.png) | ![Chrome that picks up the room](docs/hybrid.png) |

PS2 games faked metal with a small pre-rendered texture. It is sharp and almost
free, but it looks the same in every room. Chromia keeps the sharp texture and
lights it with global illumination computed every frame, so the chrome picks up
the red wall, the green wall, the other objects and the orange panel 20 meters
behind the camera.

> **Status: prototype.** The technique works and is tested. The API will change.

## Try it

You need [Rust](https://rustup.rs) 1.87 or newer.

```sh
cargo demo
```

| Key | Action |
| --- | --- |
| `1` `2` `3` | PS2 only, voxels only, hybrid |
| `V` | Light source: hybrid, clipmap only, octree only |
| `C` | Next chrome preset |
| `W` `A` `S` `D`, `Q` `E`, arrows | Move and look |
| `Space`, `Esc` | Pause, quit |

It also works without a window:

```sh
cargo demo --shot frame.png --size 640x480   # save one frame
cargo demo --map chrome.png --preset y2k     # save only the chrome texture
cargo demo --bench 300                       # measure the speed
```

## How it works

```
moving objects ──> clipmap (VXGI style), near the camera ─┐
                                                          ├─> cone tracing ─┐
static world ────> sparse octree (SVOGI style), far away ─┘                 ├─> chrome
                                                                            │
procedural sphere map (PS2 style), rendered once ───────────────────────────┘
```

1. **Chrome map.** A formula draws the horizon, the ripples and the studio lights
   into a small sphere map, once. The same seed always gives the same image.
2. **Clipmap.** Three nested 32³ grids follow the camera. They are refilled all the
   time, so they can see moving objects.
3. **Octree.** It covers the whole static world. Its shape is built once, and its
   light is refreshed every four frames.
4. **Cone tracing.** Cones read the clipmap nearby and fade into the octree farther
   away. The chrome map then redraws that light with sharp shapes.

Each half covers what the other one misses:

| Clipmap only | Octree only |
| --- | --- |
| ![The orange panel is gone](docs/light-clipmap.png) | ![The ring is gone from the sphere](docs/light-octree.png) |
| The distant orange panel is gone | The moving ring is gone from the sphere |

## Presets

![Classic, gold, liquid and Y2K](docs/presets.png)

`classic`, `gold`, `liquid` and `y2k`. Every value can be changed in `ChromeParams`.

## Speed

Average of 300 frames of the demo on an Intel Core i7-8700 (6 cores, 2017), without
a window:

| Resolution | Light | Image | Total |
| --- | --- | --- | --- |
| 320x224 | 1.8 ms | 10.0 ms | 85 fps |
| 448x336 (default) | 1.8 ms | 18.0 ms | 51 fps |
| 512x448 | 1.8 ms | 27.4 ms | 34 fps |
| 640x448 | 1.8 ms | 31.6 ms | 30 fps |

Building with `RUSTFLAGS="-C target-cpu=native"` made it about 10% faster here.

## Use it in your project

The whole technique is in [`src/lib.rs`](src/lib.rs), with no dependencies and no
`unsafe`. Add the repository as a Git dependency or copy that one file.

Implement the `Scene` trait (distance to the closest surface, its material, and the
direct light), then:

```rust
let map = ChromeMap::generate(&Preset::Classic.params(), 256);
let mut volume = HybridVolume::new(&scene, VolumeConfig::default(), camera);

// every frame
volume.update(&scene, camera);
let bounced = volume.irradiance(point, normal);
let chrome = shade_chrome(&map, &volume, ChromeMode::Hybrid, &view, point, normal, ray);
```

[`examples/demo`](examples/demo) is a complete example.

## Limits

- Reflections of real objects are blurry. The sharp lines come from the chrome map.
- Light can leak through walls thinner than a voxel (12.5 cm near the camera).
- Small, close objects give off too much indirect light, up to about twice as much.
- Light bounces only once.
- It runs on the CPU. A GPU version would be needed for high resolutions.

## References

- Crassin et al., *Interactive Indirect Illumination Using Voxel Cone Tracing* (2011),
  the base of SVOGI.
- NVIDIA VXGI, which replaced the octree with a clipmap.

Chromia is an independent implementation and has no relation to the Chromia
blockchain, NVIDIA or Sony.

## License

[MIT](LICENSE)
