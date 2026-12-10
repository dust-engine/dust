//! Classes of host objects: their members, of both kinds, and their
//! interceptors.

use std::cell::Cell;
use std::rc::Rc;

use dust_v8::{
    Access, Class, Context, Error, Exception, HostInterceptor, Key, Members, Runtime, Scope, Value,
};

/// A point, whose members take and return primitives, but for its name.
struct Point {
    x: Cell<f64>,
    y: Cell<f64>,
    name: String,
    /// Its class, which `plus` makes the sum an object of.
    class: Rc<Class>,
}

impl Point {
    fn new(x: f64, y: f64, name: &str, class: Rc<Class>) -> Point {
        Point {
            x: Cell::new(x),
            y: Cell::new(y),
            name: name.to_owned(),
            class,
        }
    }

    /// Declares a point's members.
    fn members(members: &mut Members<Point>) {
        members.getter("x", |point: &Point| point.x.get());
        members.setter("x", |point: &Point, x: f64| point.x.set(x));
        members.getter("y", |point: &Point| point.y.get());
        members.js_getter("name", |point, cx| cx.string(&point.name));
        members.method("scale", |point: &Point, factor: f64| {
            point.x.set(point.x.get() * factor);
            point.y.set(point.y.get() * factor);
        });
        members.method("dot", |point: &Point, x: f64, y: f64| {
            point.x.get() * x + point.y.get() * y
        });
        members.method("isOrigin", |point: &Point| {
            point.x.get() == 0.0 && point.y.get() == 0.0
        });
        members.method("sqrtX", |point: &Point| {
            let x = point.x.get();
            if x < 0.0 {
                return Err(Error::RangeError("x is negative".into()));
            }
            Ok(x.sqrt())
        });
        members.method("fail", |_: &Point, fail: bool| -> f64 {
            if fail {
                panic!("asked to");
            }
            1.0
        });
        members.method("int", |_: &Point, value: i32| value);
        members.method("uint", |_: &Point, value: u32| value);
        members.method("float", |_: &Point, value: f32| value);
        members.method("bool", |_: &Point, value: bool| value);
        members.method("bits", |point: &Point| point.x.get().to_bits());
        members.method("shifted", |_: &Point, value: i32| i64::from(value) << 40);
        members.method("i64", |_: &Point, value: i64| value);
        members.method("u64", |_: &Point, value: u64| value);
        members.method("distanceTo", |point: &Point, other: &Point| {
            (point.x.get() - other.x.get()).hypot(point.y.get() - other.y.get())
        });
        members.method("scaledDot", |point: &Point, other: &Point, factor: f64| {
            (point.x.get() * other.x.get() + point.y.get() * other.y.get()) * factor
        });
        members.js_method("plus", |point, cx, mut args| {
            let Some(other) = args.next().and_then(|other| other.as_host::<Point>(cx)) else {
                return Err(cx.type_error("not a point"));
            };
            let sum = Point::new(
                point.x.get() + other.x.get(),
                point.y.get() + other.y.get(),
                "sum",
                point.class.clone(),
            );
            Ok(cx.instance(&point.class, sum))
        });
    }
}

/// A runtime with a context whose `p` is a `Point` at (3, 4).
fn runtime() -> (Runtime, Context) {
    let mut runtime = Runtime::new();
    let context = runtime.new_context();
    runtime
        .enter(&context, |cx| {
            let class = Rc::new(cx.class("Point", Point::members));
            let point = cx.instance(&class, Point::new(3.0, 4.0, "p", class.clone()));
            cx.set_global("p", point, Access::Writable)
        })
        .unwrap();
    (runtime, context)
}

fn eval(runtime: &mut Runtime, context: &Context, source: &str) -> Result<String, String> {
    runtime.enter(context, |cx| cx.eval(source))
}

/// `expression`'s value, once on its own and once after it ran 100,000
/// times, enough for V8 to optimize the loop and call members through their
/// fast callbacks.
fn cold_and_hot(runtime: &mut Runtime, context: &Context, expression: &str) -> [String; 2] {
    let cold = eval(runtime, context, expression).unwrap_or_else(|error| error);
    let hot = format!(
        "(function () {{ let last; for (let i = 0; i < 100000; i++) last = {expression}; return last; }})()"
    );
    let hot = eval(runtime, context, &hot).unwrap_or_else(|error| error);
    [cold, hot]
}

/// Getters, setters and methods with fast callbacks take and return Rust's
/// numbers and booleans, the same whether V8 has optimized the code that
/// calls them.
#[test]
fn calls_members_with_primitives() {
    let (mut runtime, context) = runtime();
    let rt = &mut runtime;
    assert_eq!(cold_and_hot(rt, &context, "p.x"), ["3", "3"]);
    assert_eq!(cold_and_hot(rt, &context, "p.dot(1, 2)"), ["11", "11"]);
    assert_eq!(
        cold_and_hot(rt, &context, "p.isOrigin()"),
        ["false", "false"]
    );
    assert_eq!(
        cold_and_hot(rt, &context, "p.sqrtX()"),
        ["1.7320508075688772", "1.7320508075688772"]
    );
    assert_eq!(cold_and_hot(rt, &context, "(p.x = 3, p.x)"), ["3", "3"]);
    assert_eq!(
        cold_and_hot(rt, &context, "p.scale(1)"),
        ["undefined", "undefined"]
    );
    assert_eq!(
        eval(rt, &context, "p.scale(2); p.x + ',' + p.y").unwrap(),
        "6,8"
    );
}

/// Members with fast callbacks return 64-bit integers as BigInts, whatever
/// their value.
#[test]
fn returns_64_bit_integers_as_bigints() {
    let (mut runtime, context) = runtime();
    let rt = &mut runtime;
    let bits = 3f64.to_bits().to_string();
    assert_eq!(cold_and_hot(rt, &context, "p.bits()"), [bits.clone(), bits]);
    assert_eq!(
        cold_and_hot(rt, &context, "p.shifted(-3)"),
        ["-3298534883328", "-3298534883328"]
    );
    for expression in ["typeof p.bits()", "typeof p.shifted(0)"] {
        assert_eq!(
            cold_and_hot(rt, &context, expression),
            ["bigint", "bigint"],
            "{expression}"
        );
    }
}

/// The arguments of a member with a fast callback are converted as JavaScript converts values to
/// booleans and numbers, which can throw, and a missing one as `undefined`.
#[test]
fn converts_arguments() {
    let (mut runtime, context) = runtime();
    let rt = &mut runtime;
    for (expression, value) in [
        ("p.int(1.9)", "1"),
        ("p.int(-1.9)", "-1"),
        ("p.int('7')", "7"),
        ("p.int(2 ** 32 + 5)", "5"),
        ("p.int()", "0"),
        ("p.uint(-1)", "4294967295"),
        ("p.float(0.1)", "0.10000000149011612"),
        ("p.bool('')", "false"),
        ("p.bool({})", "true"),
        ("p.dot('2', null)", "6"),
        ("p.dot()", "NaN"),
    ] {
        assert_eq!(
            cold_and_hot(rt, &context, expression),
            [value, value],
            "{expression}"
        );
    }
    assert_eq!(
        eval(
            rt,
            &context,
            "p.dot({ valueOf() { throw new Error('no') } }, 1)"
        )
        .unwrap_err(),
        "Error: no"
    );
}

/// A member with a fast callback throws the exception it returns, and an `Error` if it
/// panics, the same whether V8 has optimized the code that calls it.
#[test]
fn throws_from_members_with_primitives() {
    let (mut runtime, context) = runtime();
    let rt = &mut runtime;
    eval(rt, &context, "p.x = -1").unwrap();
    assert_eq!(
        cold_and_hot(rt, &context, "p.sqrtX()"),
        ["RangeError: x is negative", "RangeError: x is negative"]
    );
    assert_eq!(
        eval(
            rt,
            &context,
            "p.x = 4; (function () { let sum = 0; for (let i = 0; i < 100000; i++) { \
             if (i == 99999) p.x = -1; sum += p.sqrtX(); } return sum; })()"
        )
        .unwrap_err(),
        "RangeError: x is negative"
    );
    assert_eq!(cold_and_hot(rt, &context, "p.fail(false)"), ["1", "1"]);
    assert_eq!(
        eval(
            rt,
            &context,
            "(function () { let sum = 0; for (let i = 0; i < 100000; i++) \
             sum += p.fail(i == 99999); return sum; })()"
        )
        .unwrap_err(),
        "Error: panicked: asked to"
    );
}

/// Methods with fast callbacks take other host objects' values, among
/// primitives, and throw a `TypeError` for any other value, the same whether
/// V8 has optimized the code that calls them.
#[test]
fn calls_methods_with_host_objects() {
    let (mut runtime, context) = runtime();
    runtime
        .enter(&context, |cx| {
            let class = cx.class_with_interceptors::<Mixed>("Mixed", |_| {});
            let mixed = cx.instance(&class, Mixed);
            cx.set_global("m", mixed, Access::Writable)?;
            cx.eval("var q = p.plus(p)").map(drop)
        })
        .unwrap();
    let rt = &mut runtime;
    assert_eq!(cold_and_hot(rt, &context, "p.distanceTo(p)"), ["0", "0"]);
    assert_eq!(cold_and_hot(rt, &context, "p.distanceTo(q)"), ["5", "5"]);
    assert_eq!(
        cold_and_hot(rt, &context, "p.scaledDot(q, 0.5)"),
        ["25", "25"]
    );
    let wrong = "TypeError: argument 1 isn't an object of the type the method takes";
    for expression in [
        "p.distanceTo({})",
        "p.distanceTo(1)",
        "p.distanceTo()",
        "p.distanceTo(m)",
        "p.scaledDot(m, 1)",
    ] {
        assert_eq!(
            cold_and_hot(rt, &context, expression),
            [wrong, wrong],
            "{expression}"
        );
    }
    // From optimized code, which has called it with points until then.
    assert_eq!(
        eval(
            rt,
            &context,
            "(function () { let sum = 0; for (let i = 0; i < 100000; i++) \
             sum += p.distanceTo(i == 99999 ? m : q); return sum; })()"
        )
        .unwrap_err(),
        wrong
    );
}

/// Members declared with `js_getter`, `js_setter` and `js_method` take a
/// scope and JavaScript values: they create values, such as strings and other
/// host objects, and throw any.
#[test]
fn calls_members_with_values() {
    let (mut runtime, context) = runtime();
    let rt = &mut runtime;
    assert_eq!(eval(rt, &context, "p.name").unwrap(), "p");
    assert_eq!(
        eval(
            rt,
            &context,
            "let sum = p.plus(p); sum.name + ' ' + sum.x + ',' + sum.y"
        )
        .unwrap(),
        "sum 6,8"
    );
    assert_eq!(
        eval(rt, &context, "p.plus({})").unwrap_err(),
        "TypeError: not a point"
    );
}

/// Members are called only on objects of their class, and aren't
/// constructors.
#[test]
fn checks_receivers() {
    let (mut runtime, context) = runtime();
    let rt = &mut runtime;
    let illegal = "TypeError: Illegal invocation";
    for expression in [
        "Object.getOwnPropertyDescriptor(Object.getPrototypeOf(p), 'x').get.call({})",
        "Object.getOwnPropertyDescriptor(Object.getPrototypeOf(p), 'name').get.call({})",
        "p.scale.call({}, 2)",
        "p.plus.call(1, p)",
        "Object.getOwnPropertyDescriptor(Object.getPrototypeOf(p), 'x').get.call(p.plus(p).constructor)",
    ] {
        assert_eq!(
            cold_and_hot(rt, &context, expression),
            [illegal, illegal],
            "{expression}"
        );
    }
    assert_eq!(
        eval(rt, &context, "new p.scale(2)").unwrap_err(),
        "TypeError: p.scale is not a constructor"
    );
    assert_eq!(
        eval(rt, &context, "new p.constructor()").unwrap_err(),
        "TypeError: Illegal constructor"
    );
}

/// Accessors and methods are the prototype's properties, as the web's
/// classes' are, so an object has no own properties to list; its accessors
/// are enumerable, and methods aren't.
#[test]
fn lists_accessors() {
    let (mut runtime, context) = runtime();
    let rt = &mut runtime;
    assert_eq!(
        eval(rt, &context, "JSON.stringify(Object.keys(p))").unwrap(),
        "[]"
    );
    assert_eq!(eval(rt, &context, "JSON.stringify(p)").unwrap(), "{}");
    assert_eq!(
        eval(
            rt,
            &context,
            "const keys = []; for (const key in p) keys.push(key); keys.join()"
        )
        .unwrap(),
        "x,y,name"
    );
    assert_eq!(eval(rt, &context, "delete p.x; p.x").unwrap(), "3");
    assert_eq!(
        eval(
            rt,
            &context,
            "'x' in p && 'dot' in p && !Object.hasOwn(p, 'x')"
        )
        .unwrap(),
        "true"
    );
    assert_eq!(eval(rt, &context, "p").unwrap(), "#<Point>");
    assert_eq!(
        eval(rt, &context, "Object.prototype.toString.call(p)").unwrap(),
        "[object Point]"
    );
}

/// Counts its drops.
struct Guard(Rc<Cell<usize>>);

impl Drop for Guard {
    fn drop(&mut self) {
        self.0.set(self.0.get() + 1);
    }
}

/// A record of numbers, whose classes, made at runtime, name its fields, and
/// whose elements it returns by index.
struct Record(Vec<f64>);

impl HostInterceptor for Record {
    const INTERCEPT_INDEXED_GET: bool = true;
    const INTERCEPT_INDEXED_KEYS: bool = true;

    fn get<'s>(
        &self,
        cx: &mut Scope<'s, '_>,
        key: Key<'_>,
    ) -> Result<Option<Value<'s>>, Exception<'s>> {
        Ok(match key {
            Key::Index(index) => self.0.get(index as usize).map(|&value| cx.number(value)),
            Key::Name(_) => None,
        })
    }

    fn keys<'s>(&self, _: &mut Scope<'s, '_>) -> Result<Vec<String>, Exception<'s>> {
        Ok((0..self.0.len()).map(|index| index.to_string()).collect())
    }
}

/// A class made at runtime has the members it was given, whose closures can
/// capture values, which the runtime drops with it; and its objects are
/// recognized as their type's.
#[test]
fn makes_classes_at_runtime() {
    let dropped = Rc::new(Cell::new(0));
    let mut runtime = Runtime::new();
    let context = runtime.new_context();
    let class = runtime.enter(&context, |cx| {
        let guard = Guard(dropped.clone());
        let class = cx.class_with_interceptors::<Record>("Vec3", |members| {
            for (index, name) in ["x", "y", "z"].into_iter().enumerate() {
                members.getter(name, move |record: &Record| record.0[index]);
            }
            members.method("guarded", move |_: &Record| guard.0.get() as f64);
        });
        let vector = cx.instance(&class, Record(vec![1.0, 2.0, 3.0]));
        cx.set_global("v", vector, Access::Writable).unwrap();
        class
    });
    let rt = &mut runtime;
    assert_eq!(
        cold_and_hot(rt, &context, "v.x + v.y * 10 + v.z * 100"),
        ["321", "321"]
    );
    assert_eq!(cold_and_hot(rt, &context, "v[2]"), ["3", "3"]);
    assert_eq!(cold_and_hot(rt, &context, "v.guarded()"), ["0", "0"]);
    assert_eq!(eval(rt, &context, "v").unwrap(), "#<Vec3>");
    assert_eq!(
        eval(rt, &context, "JSON.stringify(Object.keys(v))").unwrap(),
        r#"["0","1","2"]"#
    );
    let recognized = runtime.enter(&context, |cx| {
        let other = cx.instance(&class, Record(vec![4.0]));
        other.as_host::<Record>(cx).map(|record| record.0.clone())
    });
    assert_eq!(recognized, Some(vec![4.0]));
    assert_eq!(dropped.get(), 0);
    drop(runtime);
    assert_eq!(dropped.get(), 1);
    drop(class);
}

/// A class can have a named property interceptor too: declared members still
/// work, and the interceptor passes the other properties to `get`.
struct Mixed;

impl HostInterceptor for Mixed {
    const INTERCEPT_NAMED_GET: bool = true;

    fn get<'s>(
        &self,
        cx: &mut Scope<'s, '_>,
        key: Key<'_>,
    ) -> Result<Option<Value<'s>>, Exception<'s>> {
        Ok(match key {
            Key::Name("dynamic") => Some(cx.number(2.0)),
            _ => None,
        })
    }
}

#[test]
fn mixes_members_and_named_properties() {
    let mut runtime = Runtime::new();
    let context = runtime.new_context();
    runtime
        .enter(&context, |cx| {
            let class = cx.class_with_interceptors::<Mixed>("Mixed", |members| {
                members.getter("declared", |_: &Mixed| 1.0);
            });
            let mixed = cx.instance(&class, Mixed);
            cx.set_global("m", mixed, Access::Writable)
        })
        .unwrap();
    let rt = &mut runtime;
    assert_eq!(
        cold_and_hot(rt, &context, "m.declared + m.dynamic"),
        ["3", "3"]
    );
    assert_eq!(
        cold_and_hot(rt, &context, "m[0]"),
        ["undefined", "undefined"]
    );
}

/// An object of a class is only of the type the class was made for.
#[test]
#[should_panic(expected = "made for a type other than")]
fn checks_instance_types() {
    let mut runtime = Runtime::new();
    let context = runtime.new_context();
    runtime.enter(&context, |cx| {
        let class = cx.class::<Mixed>("Mixed", |_| {});
        cx.instance(&class, Record(vec![]));
    });
}

/// Methods take 64-bit integers as BigInts, wrapped to 64 bits, the same
/// whether V8 has optimized the code that calls them; and throw a `TypeError`
/// for any other value.
#[test]
fn takes_bigints() {
    let (mut runtime, context) = runtime();
    let rt = &mut runtime;
    assert_eq!(cold_and_hot(rt, &context, "p.u64(5n)"), ["5", "5"]);
    assert_eq!(
        cold_and_hot(rt, &context, "p.u64(-1n)"),
        ["18446744073709551615", "18446744073709551615"]
    );
    assert_eq!(
        cold_and_hot(rt, &context, "p.u64(2n ** 64n + 5n)"),
        ["5", "5"]
    );
    assert_eq!(
        cold_and_hot(rt, &context, "p.i64(2n ** 63n)"),
        ["-9223372036854775808", "-9223372036854775808"]
    );
    let thrown = "TypeError: argument 1 isn't a BigInt";
    assert_eq!(cold_and_hot(rt, &context, "p.u64(5)"), [thrown, thrown]);
    assert_eq!(cold_and_hot(rt, &context, "p.i64('5')"), [thrown, thrown]);
    // From a loop V8 optimized for BigInts.
    let source = "(function () { let n = 5n; for (let i = 0; i < 100000; i++) p.u64(n); \
                  n = 5; return p.u64(n); })()";
    assert_eq!(eval(rt, &context, source).unwrap_err(), thrown);
}

/// What `Tagged`'s constructor carries.
struct Tag(&'static str);

/// What `Marked`'s constructor carries, which takes no memory.
struct Mark;

/// A class's constructor is a function named for it, the same each time,
/// whose objects are its instances, which scripts can't construct, and which
/// carries the class's data to Rust.
#[test]
fn constructors_carry_data() {
    let mut runtime = Runtime::new();
    let context = runtime.new_context();
    let results = runtime.enter(&context, |cx| {
        let tagged = cx.class::<()>("Tagged", |members| members.class_data(Tag("tag")));
        let marked = cx.class::<()>("Marked", |members| members.class_data(Mark));
        let plain = cx.class::<()>("Plain", |_| {});
        for (name, class) in [("Tagged", &tagged), ("Marked", &marked), ("Plain", &plain)] {
            let constructor = class.constructor(cx);
            cx.set_global(name, constructor, Access::Writable).unwrap();
        }
        let again = tagged.constructor(cx);
        cx.set_global("again", again, Access::Writable).unwrap();
        let instance = cx.instance(&tagged, ());
        cx.set_global("t", instance, Access::Writable).unwrap();
        let read = cx.function(|cx, mut args| {
            let value = args.next().unwrap_or_else(|| cx.undefined());
            let text = if let Some(tag) = value.as_class_data::<Tag>(cx) {
                tag.0
            } else if value.as_class_data::<Mark>(cx).is_some() {
                "mark"
            } else {
                "none"
            };
            cx.string(text)
        });
        cx.set_global("read", read, Access::Writable).unwrap();
        [
            "typeof Tagged + ' ' + Tagged.name",
            "Tagged === again",
            "[t instanceof Tagged, t instanceof Plain, ({}) instanceof Tagged].join()",
            "new Tagged()",
            "Tagged()",
            "[read(Tagged), read(Marked), read(Plain), read(t), read(() => 1), read(1)].join()",
        ]
        .map(|source| cx.eval(source))
    });
    assert_eq!(
        results,
        [
            Ok("function Tagged".to_owned()),
            Ok("true".to_owned()),
            Ok("true,false,false".to_owned()),
            Err("TypeError: Illegal constructor".to_owned()),
            Err("TypeError: Illegal constructor".to_owned()),
            Ok("tag,mark,none,none,none,none".to_owned()),
        ]
    );
}

/// Members named by a symbol are on the class's prototype under it, which
/// only the scripts given it can name.
#[test]
fn names_members_with_symbols() {
    struct Hidden(f64);
    let mut runtime = Runtime::new();
    let context = runtime.new_context();
    runtime.enter(&context, |cx| {
        let read = cx.symbol("read");
        let doubled = cx.symbol("doubled");
        let class = cx.class("Hidden", |members: &mut Members<Hidden>| {
            members.method(&read, |this: &Hidden, by: f64| this.0 * by);
            members.getter(&doubled, |this: &Hidden| this.0 * 2.0);
            members.getter("plain", |this: &Hidden| this.0);
        });
        let object = cx.instance(&class, Hidden(3.0));
        cx.set_global("h", object, Access::Writable).unwrap();
        let read = read.value(cx);
        cx.set_global("read", read, Access::Writable).unwrap();
        let doubled = doubled.value(cx);
        cx.set_global("doubled", doubled, Access::Writable).unwrap();
        assert_eq!(cx.eval("h[read](5) + h[doubled] + h.plain").unwrap(), "24");
        assert_eq!(cx.eval("String(read)").unwrap(), "Symbol(read)");
        assert_eq!(
            cx.eval("Object.getOwnPropertyNames(Object.getPrototypeOf(h)).join()")
                .unwrap(),
            "plain,constructor"
        );
    });
}
