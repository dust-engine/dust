//! How long a console script takes to read the world, in a loop V8 has
//! optimized.
//!
//! An iteration is one console line, which calls a function that reads
//! 100,000 times ([`READS`]), as a line takes far longer than a read: so a
//! read takes the iteration's ns/iter divided by 100,000, such as 22 ns for
//! 2,200,000 ns/iter. That includes the loop's own time, which `empty_loop`
//! measures alone.
//!
//! `cargo bench -p dust_js`, or `bazel run -c opt //crates/js:world_bench --
//! --bench`. Without `--bench`, as in `bazel test`, each runs once, as a test.

#![feature(test)]

extern crate test;

use bevy::prelude::*;
use dust_js::{JsPlugin, eval_console_command, with_console};
use test::Bencher;

/// Reads in an iteration.
const READS: u32 = 100_000;
/// Entities in the world. `entityCount` takes longer the more there are, as
/// Bevy counts them.
const ENTITIES: u32 = 100;
/// Iterations before timing, for V8 to optimize the loop.
const WARMUPS: u32 = 5;

/// The resource the resource benchmarks read.
#[derive(Resource, Reflect)]
struct Sample {
    x: f32,
}

/// The component the component benchmarks read, of the entity `m`.
#[derive(Component, Reflect)]
#[reflect(Component)]
struct Moving {
    speed: f32,
    position: Point,
}

#[derive(Reflect)]
struct Point {
    x: f32,
    y: f32,
}

/// The resource the enum benchmarks read.
#[derive(Resource, Reflect)]
struct Shaped {
    shape: Shape,
}

#[derive(Reflect)]
enum Shape {
    Dot,
    Circle { radius: f32 },
    Ring { radius: f32, width: f32 },
}

/// Times `expression`, read `READS` times an iteration, in a console of its
/// own, whose world has `ENTITIES` entities, a `Sample`, a `Shaped`, and `m`,
/// an entity with a `Moving`, whose class is `Moving`, after the line `setup`
/// runs.
fn bench(b: &mut Bencher, setup: &str, expression: &str) {
    let mut app = App::new();
    app.add_plugins(JsPlugin)
        .register_type::<Sample>()
        .register_type::<Moving>()
        .register_type::<Shaped>();
    let world = app.world_mut();
    world.insert_resource(Sample { x: 1.5 });
    world.insert_resource(Shaped {
        shape: Shape::Ring {
            radius: 1.0,
            width: 0.5,
        },
    });
    let moving = world
        .spawn(Moving {
            speed: 2.0,
            position: Point { x: 1.0, y: 0.0 },
        })
        .id();
    let existing = world.query::<Entity>().iter(world).count() as u32;
    for _ in existing..ENTITIES {
        world.spawn_empty();
    }
    with_console(world, |runtime, _| runtime.attach_console());
    let moving = format!(
        "var m = {}n; var Moving = world.component('Moving')",
        moving.to_bits()
    );
    eval_console_command(world, &moving).unwrap();
    eval_console_command(world, setup).unwrap();
    let define = format!(
        "globalThis.read = function () {{ let sum = 0; \
         for (let i = 0; i < {READS}; i++) sum += {expression}; return sum; }}"
    );
    eval_console_command(world, &define).unwrap();
    for _ in 0..WARMUPS {
        eval_console_command(world, "read()").unwrap();
    }
    b.iter(|| eval_console_command(world, "read()").unwrap());
}

/// The line that makes `e`, an entity, for the benchmarks that read one.
const ENTITY: &str = "var e = world.spawn()";

#[bench]
fn empty_loop(b: &mut Bencher) {
    bench(b, "", "i");
}

#[bench]
fn entity_count(b: &mut Bencher) {
    bench(b, "", "world.entityCount");
}

#[bench]
fn contains(b: &mut Bencher) {
    bench(b, ENTITY, "world.contains(e)");
}

/// Despawning an entity that isn't there: the call, and Bevy's lookup.
#[bench]
fn despawn_missing(b: &mut Bencher) {
    bench(
        b,
        "var e = world.spawn(); world.despawn(e)",
        "world.despawn(e)",
    );
}

/// Spawning an entity, which makes its object, and despawning it.
#[bench]
fn spawn_despawn(b: &mut Bencher) {
    bench(b, "", "world.despawn(world.spawn())");
}

/// A typed field of a resource's handle, which reads the resource from the
/// world each time.
#[bench]
fn resource_field(b: &mut Bencher) {
    bench(b, "var r = world.resource('Sample')", "r.x");
}

/// A typed setter of a resource's handle, which changes the resource in the
/// world each time.
#[bench]
fn resource_set(b: &mut Bencher) {
    bench(b, "var r = world.resource('Sample')", "(r.x = i)");
}

/// Looking a resource up by its type's name, and reading a field.
#[bench]
fn resource_lookup(b: &mut Bencher) {
    bench(b, "", "world.resource('Sample').x");
}

/// The line that makes `c`, `m`'s `Moving`, for the benchmarks that read it.
const COMPONENT: &str = "var c = world.get(m, Moving)";

/// A typed field of a component's live value.
#[bench]
fn component_field(b: &mut Bencher) {
    bench(b, COMPONENT, "c.speed");
}

/// A typed setter of a component's live value.
#[bench]
fn component_set(b: &mut Bencher) {
    bench(b, COMPONENT, "(c.speed = i)");
}

/// Getting a component's live value, and reading a field.
#[bench]
fn component_get(b: &mut Bencher) {
    bench(b, "", "world.get(m, Moving).speed");
}

/// A field of a struct field: a nested value of the struct each read.
#[bench]
fn nested_field(b: &mut Bencher) {
    bench(b, COMPONENT, "c.position.x");
}

/// A field of a kept nested value of a struct field.
#[bench]
fn kept_nested_field(b: &mut Bencher) {
    bench(b, "var p = world.get(m, Moving).position", "p.x");
}

/// A write to a field of a struct field.
#[bench]
fn nested_set(b: &mut Bencher) {
    bench(b, COMPONENT, "(c.position.x = i)");
}

/// The line that makes `s`, the `Shaped`, for the enum benchmarks.
const SHAPED: &str = "var s = world.resource('Shaped')";

/// A field of the variant of an enum field, which only one variant has.
#[bench]
fn variant_field(b: &mut Bencher) {
    bench(b, SHAPED, "s.shape.width");
}

/// A field of the variant of an enum field, which other variants have too,
/// so the read asks which variant the enum has.
#[bench]
fn shared_variant_field(b: &mut Bencher) {
    bench(b, SHAPED, "s.shape.radius");
}

/// Assigning an enum field an object of its variant, which writes its fields.
#[bench]
fn variant_assign(b: &mut Bencher) {
    bench(
        b,
        SHAPED,
        "(s.shape = { variant: 'Ring', radius: i, width: 1 }, 0)",
    );
}

/// Assigning an enum field an object of another variant, which Rust makes.
#[bench]
fn variant_switch(b: &mut Bencher) {
    bench(
        b,
        SHAPED,
        "(s.shape = i & 1 ? { variant: 'Ring', radius: 1, width: 1 } \
         : { variant: 'Circle', radius: 1 }, 0)",
    );
}

/// Assigning a struct field an object.
#[bench]
fn struct_assign(b: &mut Bencher) {
    bench(b, COMPONENT, "(c.position = { x: i, y: 0 }, 0)");
}
