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

/// Times `expression`, read `READS` times an iteration, in a console of its
/// own, whose world has `ENTITIES` entities and a `Sample`, after the line
/// `setup` runs.
fn bench(b: &mut Bencher, setup: &str, expression: &str) {
    let mut app = App::new();
    app.add_plugins(JsPlugin).register_type::<Sample>();
    let world = app.world_mut();
    world.insert_resource(Sample { x: 1.5 });
    let existing = world.query::<Entity>().iter(world).count() as u32;
    for _ in existing..ENTITIES {
        world.spawn_empty();
    }
    with_console(world, |runtime, _| runtime.attach_console());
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

#[bench]
fn equals(b: &mut Bencher) {
    bench(b, ENTITY, "e.equals(e)");
}

#[bench]
fn to_string(b: &mut Bencher) {
    bench(b, ENTITY, "e.toString().length");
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
