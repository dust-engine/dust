//! How long a script takes to read a nested field, `c.position.x`, by how the
//! objects in the chain are made: as host objects, one made for each read of
//! `position`; or as instances of JavaScript classes that hold where the
//! value is (`#root`, `#offset`) and read primitives through fast API calls,
//! which TurboFan can inline and leave unallocated.
//!
//! An iteration is one call of a function that reads 100,000 times
//! ([`READS`]); `empty_loop` times the loop alone. `cargo bench -p dust_v8
//! --bench nesting`.

#![feature(test)]

extern crate test;

use std::cell::Cell;
use std::rc::Rc;

use dust_v8::{Access, Class, Context, Error, Members, Runtime};
use test::Bencher;

/// Reads in an iteration.
const READS: u32 = 100_000;
/// Iterations before timing, for V8 to optimize the loop.
const WARMUPS: u32 = 5;

/// The value the chains read, laid out as `f64`s: `speed`, then `position`, a
/// `{ x, y }`, then `body`, whose `position` is another.
struct Root {
    fields: [Cell<f64>; 5],
}

impl Root {
    /// The `f64` at the byte `offset`, checked as Rust would check an offset
    /// a script passes before reading it.
    fn f64(&self, offset: u32) -> Result<f64, Error> {
        if offset % 8 == 0
            && let Some(field) = self.fields.get(offset as usize / 8)
        {
            return Ok(field.get());
        }
        Err(Error::TypeError("no f64 there".into()))
    }
}

/// The natives the JavaScript classes read through, with the root, a host
/// object of an `Rc<Root>`.
struct Natives;

fn natives(members: &mut Members<Natives>) {
    members.method("f64", |_: &Natives, root: &Rc<Root>, offset: u32| {
        root.f64(offset)
    });
    members.method("unchecked", |_: &Natives, root: &Rc<Root>, offset: u32| {
        root.fields[(offset as usize / 8) % 5].get()
    });
    members.method("nothing", |_: &Natives, offset: u32| offset as f64);
    members.js_method("slow", |_: &Natives, cx, _| Ok(cx.number(1.0)));
}

/// A host object of a struct in a [`Root`], at `offset`, as dust_js makes for
/// a live value today.
struct Host {
    root: Rc<Root>,
    offset: u32,
}

/// A host class whose `f64` fields are `fields` (name, offset), and whose
/// fields of the class `point` are `structs`, each read a new host object.
fn host(
    fields: &'static [(&'static str, u32)],
    structs: &'static [(&'static str, u32)],
    point: Option<Rc<Class>>,
) -> impl FnOnce(&mut Members<Host>) {
    move |members| {
        for &(name, offset) in fields {
            members.getter(name, move |this: &Host| this.root.f64(this.offset + offset));
        }
        for &(name, offset) in structs {
            let point = point.clone().expect("a class for struct fields");
            members.js_getter(name, move |this: &Host, cx| {
                let host = Host {
                    root: this.root.clone(),
                    offset: this.offset + offset,
                };
                Ok(cx.instance(&point, host))
            });
        }
    }
}

/// The JavaScript classes, made in a closure over the natives, which scripts
/// then can't reach, and `c`, a `Moving` at offset 0 of the root.
const CLASSES: &str = "
(() => {
    const natives = globalThis.__natives;
    const root = globalThis.__root;
    delete globalThis.__natives;
    delete globalThis.__root;
    class Point {
        #root; #offset;
        constructor(root, offset) { this.#root = root; this.#offset = offset; }
        get x() { return natives.f64(this.#root, this.#offset); }
        get y() { return natives.f64(this.#root, this.#offset + 8); }
    }
    class Body {
        #root; #offset;
        constructor(root, offset) { this.#root = root; this.#offset = offset; }
        get position() { return new Point(this.#root, this.#offset); }
    }
    class Moving {
        #root; #offset;
        constructor(root, offset) { this.#root = root; this.#offset = offset; }
        get speed() { return natives.f64(this.#root, this.#offset); }
        get position() { return new Point(this.#root, this.#offset + 8); }
        get body() { return new Body(this.#root, this.#offset + 24); }
    }
    globalThis.c = new Moving(root, 0);
    // Variants, to find what keeps escape analysis from removing objects.
    class PubPoint {
        constructor(root, offset) { this.root = root; this.offset = offset; }
        get x() { return natives.f64(this.root, this.offset); }
    }
    class PubMoving {
        constructor(root, offset) { this.root = root; this.offset = offset; }
        get position() { return new PubPoint(this.root, this.offset + 8); }
    }
    globalThis.pub = new PubMoving(root, 0);
    class PurePoint {
        #offset;
        constructor(offset) { this.#offset = offset; }
        get x() { return this.#offset; }
    }
    class PureMoving {
        #offset;
        constructor(offset) { this.#offset = offset; }
        get position() { return new PurePoint(this.#offset + 8); }
    }
    globalThis.pure = new PureMoving(0);
    class PubPurePoint {
        constructor(offset) { this.offset = offset; }
        get x() { return this.offset; }
    }
    globalThis.pubPure = { get position() { return new PubPurePoint(8); } };
    // The root from the closure, not the object.
    class ConstPoint {
        #offset;
        constructor(offset) { this.#offset = offset; }
        get x() { return natives.f64(root, this.#offset); }
    }
    globalThis.constRoot = { get position() { return new ConstPoint(8); } };
    class ConstMoving {
        #offset;
        constructor(offset) { this.#offset = offset; }
        get position() { return new ConstPoint(this.#offset + 8); }
    }
    globalThis.constMoving = new ConstMoving(0);
    // A native call whose arguments don't come from the object.
    class SidePoint {
        #offset;
        constructor(offset) { this.#offset = offset; }
        get x() { return natives.f64(root, 8) + this.#offset; }
    }
    class SideMoving {
        #offset;
        constructor(offset) { this.#offset = offset; }
        get position() { return new SidePoint(this.#offset + 8); }
    }
    globalThis.side = new SideMoving(0);
    function variant(call) {
        class P {
            #offset;
            constructor(offset) { this.#offset = offset; }
            get x() { return call(this.#offset); }
        }
        class M {
            #offset;
            constructor(offset) { this.#offset = offset; }
            get position() { return new P(this.#offset + 8); }
        }
        return new M(0);
    }
    globalThis.withSin = variant((o) => Math.sin(o));
    globalThis.withNative = variant((o) => natives.f64(root, o));
    globalThis.withSlow = variant((o) => natives.slow(o));
    let sink = 0;
    function big(o) {
        sink = (sink * 31 + o) | 0; sink = (sink * 31 + o) | 0; sink = (sink * 31 + o) | 0;
        sink = (sink * 31 + o) | 0; sink = (sink * 31 + o) | 0; sink = (sink * 31 + o) | 0;
        sink = (sink * 31 + o) | 0; sink = (sink * 31 + o) | 0; sink = (sink * 31 + o) | 0;
        sink = (sink * 31 + o) | 0; sink = (sink * 31 + o) | 0; sink = (sink * 31 + o) | 0;
        sink = (sink * 31 + o) | 0; sink = (sink * 31 + o) | 0; sink = (sink * 31 + o) | 0;
        sink = (sink * 31 + o) | 0; sink = (sink * 31 + o) | 0; sink = (sink * 31 + o) | 0;
        sink = (sink * 31 + o) | 0; sink = (sink * 31 + o) | 0; sink = (sink * 31 + o) | 0;
        sink = (sink * 31 + o) | 0; sink = (sink * 31 + o) | 0; sink = (sink * 31 + o) | 0;
        sink = (sink * 31 + o) | 0; sink = (sink * 31 + o) | 0; sink = (sink * 31 + o) | 0;
        sink = (sink * 31 + o) | 0; sink = (sink * 31 + o) | 0; sink = (sink * 31 + o) | 0;
        sink = (sink * 31 + o) | 0; sink = (sink * 31 + o) | 0; sink = (sink * 31 + o) | 0;
        sink = (sink * 31 + o) | 0; sink = (sink * 31 + o) | 0; sink = (sink * 31 + o) | 0;
        sink = (sink * 31 + o) | 0; sink = (sink * 31 + o) | 0; sink = (sink * 31 + o) | 0;
        sink = (sink * 31 + o) | 0; sink = (sink * 31 + o) | 0; sink = (sink * 31 + o) | 0;
        sink = (sink * 31 + o) | 0; sink = (sink * 31 + o) | 0; sink = (sink * 31 + o) | 0;
        sink = (sink * 31 + o) | 0; sink = (sink * 31 + o) | 0; sink = (sink * 31 + o) | 0;
        return sink & 1;
    }
    globalThis.withBig = variant(big);
    function methods(call) {
        class P {
            #offset;
            constructor(offset) { this.#offset = offset; }
            x() { return call(this.#offset); }
        }
        class M {
            #offset;
            constructor(offset) { this.#offset = offset; }
            position() { return new P(this.#offset + 8); }
        }
        return new M(0);
    }
    globalThis.mNative = methods((o) => natives.f64(root, o));
    globalThis.mBig = methods(big);
    globalThis.mUnchecked = methods((o) => natives.unchecked(root, o));
    globalThis.mNothing = methods((o) => natives.nothing(o));
    globalThis.callNative = (p) => natives.f64(p.root, p.offset);
})();
";

/// Times `expression`, read `READS` times an iteration. Its globals are `c`,
/// a `Moving` of the JavaScript classes; `h`, one of host objects, whose
/// `position` is a new host object each read; `p` and `hp`, their
/// `position`s; and `last`, for a read to keep what it makes.
fn bench(b: &mut Bencher, expression: &str) {
    let mut runtime = Runtime::new();
    let context = runtime.new_context();
    let define = format!(
        "globalThis.p = c.position; globalThis.hp = h.position; globalThis.last = null; \
         globalThis.read = function () {{ let sum = 0; \
         for (let i = 0; i < {READS}; i++) sum += {expression}; return sum; }}"
    );
    runtime
        .enter(&context, |cx| {
            let root = Rc::new(Root {
                fields: [1.0, 2.0, 3.0, 4.0, 5.0].map(Cell::new),
            });
            let natives_class = cx.class("Natives", natives);
            let value = cx.instance(&natives_class, Natives);
            cx.set_global("__natives", value, Access::Writable)?;
            let root_class = cx.class("Root", |_: &mut Members<Rc<Root>>| {});
            let value = cx.instance(&root_class, root.clone());
            cx.set_global("__root", value, Access::Writable)?;
            cx.eval(CLASSES)?;

            let point = Rc::new(cx.class("Point", host(&[("x", 0), ("y", 8)], &[], None)));
            let moving = cx.class(
                "Moving",
                host(&[("speed", 0)], &[("position", 8)], Some(point)),
            );
            let value = cx.instance(&moving, Host { root, offset: 0 });
            cx.set_global("h", value, Access::Writable)?;
            cx.eval(&define)
        })
        .unwrap();
    let read = |runtime: &mut Runtime, context: &Context| {
        runtime.enter(context, |cx| cx.eval("read()")).unwrap()
    };
    for _ in 0..WARMUPS {
        read(&mut runtime, &context);
    }
    if std::env::var_os("NESTING_FIXED").is_some() {
        for _ in 0..200 {
            read(&mut runtime, &context);
        }
        return;
    }
    b.iter(|| read(&mut runtime, &context));
}

#[bench]
fn empty_loop(b: &mut Bencher) {
    bench(b, "i");
}

/// A typed getter of a host object.
#[bench]
fn host_field(b: &mut Bencher) {
    bench(b, "h.speed");
}

/// A new host object each read, then its typed getter.
#[bench]
fn host_nested(b: &mut Bencher) {
    bench(b, "h.position.x");
}

/// A JavaScript getter that calls a native.
#[bench]
fn js_field(b: &mut Bencher) {
    bench(b, "c.speed");
}

/// A JavaScript object each read, which escape analysis can leave unmade.
#[bench]
fn js_nested(b: &mut Bencher) {
    bench(b, "c.position.x");
}

/// Two levels of them.
#[bench]
fn js_deep(b: &mut Bencher) {
    bench(b, "c.body.position.x");
}

/// One made outside the loop.
#[bench]
fn js_nested_kept(b: &mut Bencher) {
    bench(b, "p.x");
}

/// A JavaScript object each read, kept, so made.
#[bench]
fn js_object_kept(b: &mut Bencher) {
    bench(b, "((last = c.position), 1)");
}

/// A host object each read, kept.
#[bench]
fn host_object_kept(b: &mut Bencher) {
    bench(b, "((last = h.position), 1)");
}

#[bench]
fn v_pub(b: &mut Bencher) {
    bench(b, "pub.position.x");
}
#[bench]
fn v_pure(b: &mut Bencher) {
    bench(b, "pure.position.x");
}
#[bench]
fn v_pub_pure(b: &mut Bencher) {
    bench(b, "pubPure.position.x");
}

#[bench]
fn v_const_root(b: &mut Bencher) {
    bench(b, "constMoving.position.x");
}
#[bench]
fn v_side(b: &mut Bencher) {
    bench(b, "side.position.x");
}

#[bench]
fn v_sin(b: &mut Bencher) {
    bench(b, "withSin.position.x");
}
#[bench]
fn v_native(b: &mut Bencher) {
    bench(b, "withNative.position.x");
}
#[bench]
fn v_slow(b: &mut Bencher) {
    bench(b, "withSlow.position.x");
}
#[bench]
fn v_big(b: &mut Bencher) {
    bench(b, "withBig.position.x");
}

#[bench]
fn m_native(b: &mut Bencher) {
    bench(b, "mNative.position().x()");
}
#[bench]
fn m_big(b: &mut Bencher) {
    bench(b, "mBig.position().x()");
}

#[bench]
fn m_unchecked(b: &mut Bencher) {
    bench(b, "mUnchecked.position().x()");
}
#[bench]
fn m_nothing(b: &mut Bencher) {
    bench(b, "mNothing.position().x()");
}
