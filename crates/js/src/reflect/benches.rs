//! How long a script takes to read a reflected value's fields, as the values
//! [`to_js`] converts them to, in a loop V8 has optimized: an iteration is one
//! call of a function that reads 100,000 times ([`READS`]), so a read takes
//! ns/iter divided by 100,000, the loop's own time (`empty_loop`) included.
//! The fields of the entity and of the struct make an object each read.
//!
//! `cargo bench -p dust_js`, or `bazel run -c opt //crates/js:dust_js_test --
//! --bench`. Without `--bench`, each runs once, as a test.

use std::rc::Rc;

use dust_v8::{Access, Runtime};
use test::Bencher;

use super::Classes;
use super::convert::to_js;
use super::tests::sample;

/// Reads in an iteration.
const READS: u32 = 100_000;
/// Iterations before timing, for V8 to optimize the loop.
const WARMUPS: u32 = 5;

/// Times `expression`, read `READS` times an iteration, in a runtime of its
/// own whose globals are `v`, a `Sample`, converted, and `inner`, its
/// `inner`.
fn bench(b: &mut Bencher, expression: &str) {
    let mut runtime = Runtime::new();
    let context = runtime.new_context();
    let classes = Rc::new(Classes::default());
    let define = format!(
        "globalThis.inner = v.inner; globalThis.read = function () {{ let sum = 0; \
         for (let i = 0; i < {READS}; i++) sum += {expression}; return sum; }}"
    );
    runtime
        .enter(&context, |cx| {
            let Ok(value) = to_js(cx, &classes, &sample()) else {
                panic!("converting the sample threw");
            };
            cx.set_global("v", value, Access::Writable)?;
            cx.eval(&define)
        })
        .unwrap();
    for _ in 0..WARMUPS {
        runtime.enter(&context, |cx| cx.eval("read()")).unwrap();
    }
    b.iter(|| runtime.enter(&context, |cx| cx.eval("read()")).unwrap());
}

#[bench]
fn empty_loop(b: &mut Bencher) {
    bench(b, "i");
}

/// A typed getter's.
#[bench]
fn f32_field(b: &mut Bencher) {
    bench(b, "v.x");
}

#[bench]
fn usize_field(b: &mut Bencher) {
    bench(b, "v.count");
}

/// A BigInt.
#[bench]
fn u64_field(b: &mut Bencher) {
    bench(b, "(v.big ? 1 : 0)");
}

#[bench]
fn string_field(b: &mut Bencher) {
    bench(b, "inner.label.length");
}

/// An `Entity` object each read.
#[bench]
fn entity_field(b: &mut Bencher) {
    bench(b, "(v.entity ? 1 : 0)");
}

/// An `Inner` object each read.
#[bench]
fn struct_field(b: &mut Bencher) {
    bench(b, "(v.inner ? 1 : 0)");
}

/// A method that takes another reflected value.
#[bench]
fn equals(b: &mut Bencher) {
    bench(b, "(inner.equals(inner) ? 1 : 0)");
}
