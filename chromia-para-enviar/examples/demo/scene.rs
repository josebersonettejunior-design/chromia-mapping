//! The demo world: a small room with a red and a green wall, open on both ends
//! to a long gallery with light panels far away.

use chromia::{vec3, Layer, Scene, Surface, Vec3};

#[derive(Clone, Copy)]
enum Shape {
    Box {
        half: Vec3,
    },
    Sphere {
        radius: f32,
    },
    /// `axis` is the unit vector through the hole.
    Torus {
        axis: Vec3,
        ring: f32,
        tube: f32,
    },
}

#[derive(Clone, Copy)]
struct Object {
    shape: Shape,
    center: Vec3,
    albedo: Vec3,
    emission: Vec3,
    chrome: bool,
    checker: bool,
}

struct Ray {
    origin: Vec3,
    dir: Vec3,
    /// 1 / `dir`, shared by all the box tests.
    inverse: Vec3,
}

impl Ray {
    fn new(origin: Vec3, dir: Vec3) -> Ray {
        // Never exactly zero, so the box tests have no infinities to deal with.
        let invert = |v: f32| 1.0 / if v.abs() < 1e-12 { 1e-12 } else { v };
        Ray { origin, dir, inverse: vec3(invert(dir.x), invert(dir.y), invert(dir.z)) }
    }

    fn at(&self, t: f32) -> Vec3 {
        self.origin + self.dir * t
    }
}

const LANES: usize = 8;

/// Eight boxes stored side by side. The loops below have a fixed size and no
/// branches, so the compiler tests all eight at the same time with SIMD.
struct BoxGroup {
    center: [[f32; LANES]; 3],
    half: [[f32; LANES]; 3],
}

impl BoxGroup {
    fn new(objects: &[Object]) -> BoxGroup {
        // A box with a negative size is never hit, so it can fill empty lanes.
        let mut group = BoxGroup { center: [[1e9; LANES]; 3], half: [[-1.0; LANES]; 3] };
        for (i, object) in objects.iter().enumerate() {
            let Shape::Box { half } = object.shape else {
                panic!("only boxes can be static");
            };
            for (axis, (c, h)) in split(object.center).into_iter().zip(split(half)).enumerate() {
                group.center[axis][i] = c;
                group.half[axis][i] = h;
            }
        }
        group
    }

    /// Distance along the ray to each box. Infinity means no hit.
    fn intersect(&self, ray: &Ray) -> [f32; LANES] {
        let (origin, inverse) = (split(ray.origin), split(ray.inverse));
        let mut enter = [0.0f32; LANES];
        let mut exit = [f32::INFINITY; LANES];
        for axis in 0..3 {
            let (origin, inverse) = (origin[axis], inverse[axis]);
            let reach = inverse.abs();
            for i in 0..LANES {
                let middle = (self.center[axis][i] - origin) * inverse;
                let near = middle - self.half[axis][i] * reach;
                let far = middle + self.half[axis][i] * reach;
                enter[i] = if near > enter[i] { near } else { enter[i] };
                exit[i] = if far < exit[i] { far } else { exit[i] };
            }
        }
        for i in 0..LANES {
            let hit = (enter[i] > 0.0) & (enter[i] <= exit[i]);
            enter[i] = if hit { enter[i] } else { f32::INFINITY };
        }
        enter
    }

    /// Signed distance from a point to each box.
    fn distance(&self, p: Vec3) -> [f32; LANES] {
        let p = split(p);
        let mut outside = [0.0f32; LANES];
        let mut deepest = [f32::NEG_INFINITY; LANES];
        for axis in 0..3 {
            for i in 0..LANES {
                let q = (p[axis] - self.center[axis][i]).abs() - self.half[axis][i];
                deepest[i] = if q > deepest[i] { q } else { deepest[i] };
                let q = if q > 0.0 { q } else { 0.0 };
                outside[i] += q * q;
            }
        }
        for i in 0..LANES {
            let inside = if deepest[i] < 0.0 { deepest[i] } else { 0.0 };
            outside[i] = outside[i].sqrt() + inside;
        }
        outside
    }
}

fn split(v: Vec3) -> [f32; 3] {
    [v.x, v.y, v.z]
}

fn smallest(values: &[f32; LANES]) -> f32 {
    values.iter().fold(f32::INFINITY, |a, &b| if b < a { b } else { a })
}

/// What a ray found.
/// What a ray found.
pub struct Hit {
    pub t: f32,
    pub surface: Surface,
    pub chrome: bool,
}

pub struct World {
    /// Static objects first, then the moving ones.
    objects: Vec<Object>,
    statics: usize,
    /// Fast copy of the static objects, in the same order.
    boxes: Vec<BoxGroup>,
    light: Vec3,
    light_color: Vec3,
}

const WHITE: Vec3 = vec3(0.72, 0.70, 0.66);

fn solid(center: Vec3, half: Vec3, albedo: Vec3) -> Object {
    Object {
        shape: Shape::Box { half },
        center,
        albedo,
        emission: Vec3::ZERO,
        chrome: false,
        checker: false,
    }
}

fn panel(center: Vec3, half: Vec3, emission: Vec3) -> Object {
    Object { emission, ..solid(center, half, Vec3::splat(0.1)) }
}

fn chrome(shape: Shape) -> Object {
    // To everything else in the scene, chrome looks like a light gray object.
    Object { shape, chrome: true, ..solid(Vec3::ZERO, Vec3::ZERO, Vec3::splat(0.5)) }
}

impl World {
    pub fn new() -> World {
        let red = vec3(0.80, 0.06, 0.05);
        let green = vec3(0.07, 0.62, 0.10);
        let floor = solid(vec3(0.0, -0.5, 0.0), vec3(8.0, 0.5, 30.0), WHITE);
        let mut objects = vec![
            Object { checker: true, ..floor },
            solid(vec3(-4.5, 2.5, 0.0), vec3(0.5, 2.5, 4.0), red),
            solid(vec3(4.5, 2.5, 0.0), vec3(0.5, 2.5, 4.0), green),
            solid(vec3(0.0, 5.5, 0.0), vec3(5.0, 0.5, 4.0), WHITE),
            // Far ends of the gallery, well outside the clipmap.
            panel(vec3(0.0, 3.5, -27.0), vec3(5.0, 3.0, 0.5), vec3(0.12, 0.75, 2.2)),
            panel(vec3(0.0, 3.5, 27.0), vec3(5.0, 3.0, 0.5), vec3(6.0, 2.7, 0.7)),
        ];
        for i in 0..3 {
            let z = 8.0 + 6.0 * i as f32;
            for (x, z) in [(-4.0, -z), (4.0, -z), (-4.0, z), (4.0, z)] {
                objects.push(solid(vec3(x, 3.0, z), vec3(0.5, 3.0, 0.5), WHITE));
            }
        }
        let statics = objects.len();
        let boxes = objects.chunks(LANES).map(BoxGroup::new).collect();
        objects.push(chrome(Shape::Sphere { radius: 0.95 }));
        objects.push(chrome(Shape::Torus { axis: Vec3::UP, ring: 0.8, tube: 0.27 }));
        let light_color = vec3(1.0, 0.93, 0.82) * 11.0;
        let mut world = World { objects, statics, boxes, light: Vec3::ZERO, light_color };
        world.animate(0.0);
        world
    }

    /// Moves the light and the chrome objects to their place at `time` seconds.
    pub fn animate(&mut self, time: f32) {
        let a = time * 0.7;
        self.light = vec3(a.sin() * 2.6, 3.9, a.cos() * 1.8 + 0.4);
        let sphere = &mut self.objects[self.statics];
        sphere.center = vec3(-1.35 + (time * 0.5).sin() * 1.2, 1.15, -0.6);
        let torus = &mut self.objects[self.statics + 1];
        torus.center = vec3(1.75, 1.5 + (time * 0.9).sin() * 0.2, 0.2);
        if let Shape::Torus { axis, .. } = &mut torus.shape {
            *axis = vec3((time * 0.8).sin() * 0.8, 0.45, (time * 0.8).cos() * 0.8).normalized();
        }
    }

    /// Closest surface along a ray.
    pub fn trace(&self, origin: Vec3, dir: Vec3) -> Option<Hit> {
        let ray = Ray::new(origin, dir);
        let (index, t) = self.closest(Layer::All, |b| b.intersect(&ray), |o| o.intersect(&ray));
        (t < f32::INFINITY).then(|| {
            let object = &self.objects[index];
            let p = ray.at(t);
            Hit { t, surface: object.surface(p, object.normal(p)), chrome: object.chrome }
        })
    }

    fn moving(&self, layer: Layer) -> &[Object] {
        match layer {
            Layer::Static => &[],
            Layer::All => &self.objects[self.statics..],
        }
    }

    /// Index and value of the object with the smallest value.
    fn closest(
        &self,
        layer: Layer,
        boxes: impl Fn(&BoxGroup) -> [f32; LANES],
        moving: impl Fn(&Object) -> f32,
    ) -> (usize, f32) {
        let mut best = (0, f32::INFINITY);
        for (g, group) in self.boxes.iter().enumerate() {
            let values = boxes(group);
            let value = smallest(&values);
            if value < best.1 {
                let lane = values.iter().position(|&v| v == value).unwrap_or(0);
                best = (g * LANES + lane, value);
            }
        }
        for (i, object) in self.moving(layer).iter().enumerate() {
            let value = moving(object);
            if value < best.1 {
                best = (self.statics + i, value);
            }
        }
        best
    }
}

impl Scene for World {
    fn distance(&self, p: Vec3, layer: Layer) -> f32 {
        let boxes = self.boxes.iter().map(|b| smallest(&b.distance(p)));
        let moving = self.moving(layer).iter().map(|o| o.distance(p));
        boxes.chain(moving).fold(f32::INFINITY, |a, b| if b < a { b } else { a })
    }

    fn surface(&self, p: Vec3, layer: Layer) -> Surface {
        let (index, distance) = self.closest(layer, |b| b.distance(p), |o| o.distance(p));
        let object = &self.objects[index];
        let normal = object.normal(p);
        object.surface(p - normal * distance, normal)
    }

    fn direct_light(&self, p: Vec3, n: Vec3) -> Vec3 {
        let to_light = self.light - p;
        let distance = to_light.length();
        let dir = to_light * (1.0 / distance.max(1e-4));
        let facing = n.dot(dir);
        if facing <= 0.0 {
            return Vec3::ZERO;
        }
        let ray = Ray::new(p + n * 0.01, dir);
        let moving = self.moving(Layer::All).iter().any(|o| o.intersect(&ray) < distance);
        if moving || self.boxes.iter().any(|b| smallest(&b.intersect(&ray)) < distance) {
            return Vec3::ZERO;
        }
        self.light_color * (facing / (1.0 + distance * distance))
    }
}

impl Object {
    fn surface(&self, position: Vec3, normal: Vec3) -> Surface {
        let mut albedo = self.albedo;
        if self.checker && (position.x.floor() + position.z.floor()).rem_euclid(2.0) < 0.5 {
            albedo = albedo * 0.35;
        }
        Surface { position, normal, albedo, emission: self.emission }
    }

    fn distance(&self, p: Vec3) -> f32 {
        let p = p - self.center;
        match self.shape {
            Shape::Box { half } => {
                let q = p.abs() - half;
                q.max(Vec3::ZERO).length() + q.max_component().min(0.0)
            }
            Shape::Sphere { radius } => p.length() - radius,
            Shape::Torus { axis, ring, tube } => {
                let height = p.dot(axis);
                let flat = (p - axis * height).length() - ring;
                (flat * flat + height * height).sqrt() - tube
            }
        }
    }

    fn normal(&self, p: Vec3) -> Vec3 {
        let p = p - self.center;
        match self.shape {
            Shape::Box { half } => {
                let q = p.abs() - half;
                let deepest = q.max_component();
                let keep = |q: f32, p: f32| {
                    let size = if deepest > 0.0 { q.max(0.0) } else { f32::from(q == deepest) };
                    size * p.signum()
                };
                vec3(keep(q.x, p.x), keep(q.y, p.y), keep(q.z, p.z)).normalized()
            }
            Shape::Sphere { .. } => p.normalized(),
            Shape::Torus { axis, ring, .. } => {
                let flat = p - axis * p.dot(axis);
                (p - flat.normalized() * ring).normalized()
            }
        }
    }

    /// Distance along the ray to the first hit. Infinity means no hit.
    fn intersect(&self, ray: &Ray) -> f32 {
        let (radius, hollow) = match self.shape {
            Shape::Box { .. } => unreachable!("boxes are tested in groups"),
            Shape::Sphere { radius } => (radius, false),
            Shape::Torus { ring, tube, .. } => (ring + tube, true),
        };
        let Some((enter, exit)) = sphere_span(ray.origin - self.center, ray.dir, radius) else {
            return f32::INFINITY;
        };
        if !hollow {
            return if enter > 0.0 { enter } else { f32::INFINITY };
        }
        // The torus is found by walking inside the sphere that surrounds it.
        let mut t = enter.max(0.0);
        for _ in 0..64 {
            if t > exit {
                break;
            }
            let d = self.distance(ray.at(t));
            if d < 0.001 {
                return t;
            }
            t += d;
        }
        f32::INFINITY
    }
}

/// Where a ray enters and leaves a sphere centered at zero.
fn sphere_span(o: Vec3, dir: Vec3, radius: f32) -> Option<(f32, f32)> {
    let b = o.dot(dir);
    let h = b * b - o.dot(o) + radius * radius;
    if h < 0.0 {
        return None;
    }
    let h = h.sqrt();
    (-b + h > 0.0).then_some((-b - h, -b + h))
}
