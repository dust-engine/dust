//! How long a script takes to read a host object, by each kind of member and
//! interceptor, in a loop V8 has optimized.
//!
//! An iteration is one call of a script's function that reads 100,000 times
//! ([`READS`]), as calling into a script from Rust takes far longer than a
//! read: so a read takes the iteration's ns/iter divided by 100,000, such as
//! 1.3 ns for 130,000 ns/iter. That includes the loop's own time, which
//! `empty_loop` measures alone.
//!
//! `cargo bench -p dust_v8`, or `bazel run -c opt //crates/v8:members_bench --
//! --bench`. Without `--bench`, as in `bazel test`, each runs once, as a test.

#![feature(test)]

extern crate test;

use std::cell::Cell;

use dust_v8::{Access, Context, Exception, HostInterceptor, Key, Members, Runtime, Scope, Value};
use test::Bencher;

/// Reads in an iteration.
const READS: u32 = 100_000;
/// Iterations before timing, for V8 to optimize the loop.
const WARMUPS: u32 = 5;

/// A point, with a member of each kind.
struct Point {
    x: Cell<f64>,
}

impl Point {
    fn members(members: &mut Members<Point>) {
        members.getter("x", |point: &Point| point.x.get());
        members.setter("x", |point: &Point, x: f64| point.x.set(x));
        members.getter("index", |_: &Point| 7u32);
        members.method("dot", |point: &Point, x: f64, y: f64| point.x.get() * x + y);
        members.js_getter("slowX", |point, cx| Ok(cx.number(point.x.get())));
        members.js_method("slowDot", |point, cx, mut args| {
            let x = args.next().and_then(|x| x.as_number()).unwrap_or(f64::NAN);
            Ok(cx.number(point.x.get() * x))
        });
    }
}

/// An object whose properties its interceptors return.
struct Intercepted;

impl HostInterceptor for Intercepted {
    const INTERCEPT_NAMED_GET: bool = true;
    const INTERCEPT_INDEXED_GET: bool = true;

    fn get<'s>(
        &self,
        cx: &mut Scope<'s, '_>,
        key: Key<'_>,
    ) -> Result<Option<Value<'s>>, Exception<'s>> {
        Ok(match key {
            Key::Name("x") => Some(cx.number(3.0)),
            Key::Index(0) => Some(cx.number(3.0)),
            _ => None,
        })
    }
}

/// Times `expression`, read `READS` times an iteration, in a runtime of its
/// own whose globals are `p`, a `Point`; `o`, an `Intercepted`; and `plain`,
/// an ordinary object.
fn bench(b: &mut Bencher, expression: &str) {
    let mut runtime = Runtime::new();
    let context = runtime.new_context();
    let define = format!(
        "globalThis.plain = {{ x: 3 }}; globalThis.read = function () {{ let sum = 0; \
         for (let i = 0; i < {READS}; i++) sum += {expression}; return sum; }}"
    );
    runtime
        .enter(&context, |cx| {
            let class = cx.class("Point", Point::members);
            let point = cx.instance(&class, Point { x: Cell::new(3.0) });
            cx.set_global("p", point, Access::Writable)?;
            let class = cx.class_with_interceptors::<Intercepted>("Intercepted", |_| {});
            let intercepted = cx.instance(&class, Intercepted);
            cx.set_global("o", intercepted, Access::Writable)?;
            cx.eval(&define)
        })
        .unwrap();
    let read = |runtime: &mut Runtime, context: &Context| {
        runtime.enter(context, |cx| cx.eval("read()")).unwrap()
    };
    for _ in 0..WARMUPS {
        read(&mut runtime, &context);
    }
    b.iter(|| read(&mut runtime, &context));
}

#[bench]
fn empty_loop(b: &mut Bencher) {
    bench(b, "i");
}

#[bench]
fn plain_object_property(b: &mut Bencher) {
    bench(b, "plain.x");
}

#[bench]
fn getter_f64(b: &mut Bencher) {
    bench(b, "p.x");
}

#[bench]
fn getter_u32(b: &mut Bencher) {
    bench(b, "p.index");
}

#[bench]
fn setter_f64(b: &mut Bencher) {
    bench(b, "(p.x = 3)");
}

#[bench]
fn method_f64_f64(b: &mut Bencher) {
    bench(b, "p.dot(i, 1)");
}

#[bench]
fn js_getter(b: &mut Bencher) {
    bench(b, "p.slowX");
}

#[bench]
fn js_method(b: &mut Bencher) {
    bench(b, "p.slowDot(i)");
}

#[bench]
fn named_interceptor(b: &mut Bencher) {
    bench(b, "o.x");
}

#[bench]
fn indexed_interceptor(b: &mut Bencher) {
    bench(b, "o[0]");
}
