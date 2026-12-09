//! Rust reading the objects and arrays scripts pass it.

use dust_v8::{Access, Arguments, Context, Exception, HostInterceptor, Key, Runtime, Scope, Value};

/// `value`, as Rust reads it: arrays and objects field by field.
fn describe<'s>(cx: &mut Scope<'s, '_>, value: Value<'s>) -> Result<String, Exception<'s>> {
    if let Some(array) = value.as_array() {
        let mut items = Vec::new();
        for index in 0..array.len() {
            let item = array.get(cx, index)?;
            items.push(describe(cx, item)?);
        }
        return Ok(format!("[{}]", items.join(", ")));
    }
    if let Some(object) = value.as_object() {
        let mut fields = Vec::new();
        for key in object.keys(cx)? {
            let field = object.get(cx, &key)?;
            fields.push(format!("{key}: {}", describe(cx, field)?));
        }
        return Ok(format!("{{{}}}", fields.join(", ")));
    }
    Ok(if value.is_undefined() {
        "undefined".to_owned()
    } else if value.is_null() {
        "null".to_owned()
    } else if let Some(value) = value.as_bool() {
        value.to_string()
    } else if let Some(value) = value.as_number() {
        value.to_string()
    } else if let Some(value) = value.as_string(cx) {
        format!("{value:?}")
    } else {
        "?".to_owned()
    })
}

/// The next argument, or `undefined`.
fn argument<'s>(cx: &mut Scope<'s, '_>, args: &mut Arguments<'s>) -> Value<'s> {
    args.next().unwrap_or_else(|| cx.undefined())
}

/// Returns `answer`, which it lists.
struct Answers;

impl HostInterceptor for Answers {
    const INTERCEPT_NAMED_GET: bool = true;
    const INTERCEPT_NAMED_KEYS: bool = true;

    fn get<'s>(
        &self,
        cx: &mut Scope<'s, '_>,
        key: Key<'_>,
    ) -> Result<Option<Value<'s>>, Exception<'s>> {
        Ok((key == Key::Name("answer")).then(|| cx.number(42.0)))
    }

    fn keys<'s>(&self, _: &mut Scope<'s, '_>) -> Result<Vec<String>, Exception<'s>> {
        Ok(vec!["answer".to_owned()])
    }
}

/// A runtime whose context has functions that read what a script passes
/// them, and a host object.
fn runtime() -> (Runtime, Context) {
    let mut runtime = Runtime::new();
    let context = runtime.new_context();
    runtime
        .enter(&context, |cx| {
            let describe = cx.function(|cx, mut args| {
                let value = argument(cx, &mut args);
                let text = describe(cx, value)?;
                cx.string(&text)
            });
            cx.set_global("describe", describe, Access::Writable)?;
            let get = cx.function(|cx, mut args| {
                let object = argument(cx, &mut args)
                    .as_object()
                    .ok_or_else(|| cx.type_error("not an object"))?;
                let key = argument(cx, &mut args)
                    .as_string(cx)
                    .ok_or_else(|| cx.type_error("not a key"))?;
                object.get(cx, &key)
            });
            cx.set_global("get", get, Access::Writable)?;
            let at = cx.function(|cx, mut args| {
                let array = argument(cx, &mut args)
                    .as_array()
                    .ok_or_else(|| cx.type_error("not an array"))?;
                let index = argument(cx, &mut args)
                    .as_number()
                    .ok_or_else(|| cx.type_error("not an index"))?;
                array.get(cx, index as u32)
            });
            cx.set_global("at", at, Access::Writable)?;
            // Reads `a`, and ignores what reading it throws.
            let get_or = cx.function(|cx, mut args| {
                let object = argument(cx, &mut args)
                    .as_object()
                    .ok_or_else(|| cx.type_error("not an object"))?;
                match object.get(cx, "a") {
                    Ok(value) => Ok(value),
                    Err(_) => cx.string("fallback"),
                }
            });
            cx.set_global("getOr", get_or, Access::Writable)?;
            let kind = cx.function(|cx, mut args| {
                let value = argument(cx, &mut args);
                let kind = if value.as_array().is_some() {
                    "array"
                } else if value.as_object().is_some() {
                    "object"
                } else {
                    "other"
                };
                cx.string(kind)
            });
            cx.set_global("kind", kind, Access::Writable)?;
            let class = cx.class_with_interceptors::<Answers>("Answers", |_| {});
            let host = cx.instance(&class, Answers);
            cx.set_global("host", host, Access::Writable)
        })
        .unwrap();
    (runtime, context)
}

/// Rust reads nested objects and arrays, field by field.
#[test]
fn reads_objects_and_arrays() {
    let (mut runtime, context) = runtime();
    let mut eval = |source| runtime.enter(&context, |cx| cx.eval(source)).unwrap();
    assert_eq!(
        eval("describe({ a: 1, b: [true, null, 'x'], c: { d: undefined } })"),
        r#"{a: 1, b: [true, null, "x"], c: {d: undefined}}"#
    );
    assert_eq!(eval("describe([])"), "[]");
    assert_eq!(eval("describe([1, , 3])"), "[1, undefined, 3]");
    assert_eq!(eval("at([1], 5)"), "undefined");
    assert_eq!(eval("get({ a: 1 }, 'b')"), "undefined");
    assert_eq!(
        eval("get(Object.create({ inherited: 2 }), 'inherited')"),
        "2"
    );
}

/// `keys` lists an object's own enumerable keys, indices first, without
/// symbols or what it inherits.
#[test]
fn lists_keys() {
    let (mut runtime, context) = runtime();
    let mut eval = |source| runtime.enter(&context, |cx| cx.eval(source)).unwrap();
    assert_eq!(
        eval("describe({ b: 1, 1: 2, a: 3, 0: 4 })"),
        "{0: 4, 1: 2, b: 1, a: 3}"
    );
    assert_eq!(
        eval("describe(Object.defineProperty({ [Symbol('s')]: 1, a: 1 }, 'hidden', { value: 2 }))"),
        "{a: 1}"
    );
    assert_eq!(eval("describe(Object.create({ inherited: 2 }))"), "{}");
}

/// Only objects are objects, and only arrays arrays; a function is an
/// object.
#[test]
fn tells_objects_from_others() {
    let (mut runtime, context) = runtime();
    let mut eval = |source| runtime.enter(&context, |cx| cx.eval(source)).unwrap();
    assert_eq!(eval("kind([])"), "array");
    assert_eq!(eval("kind({})"), "object");
    assert_eq!(eval("kind(kind)"), "object");
    assert_eq!(eval("kind(host)"), "object");
    assert_eq!(eval("kind('s')"), "other");
    assert_eq!(eval("kind(1)"), "other");
    assert_eq!(eval("kind(null)"), "other");
}

/// Reading runs getters and proxies' traps, and what they throw is returned
/// to Rust, which can throw it on to the script as it was, or ignore it.
#[test]
fn runs_the_scripts_code() {
    let (mut runtime, context) = runtime();
    let mut eval = |source| runtime.enter(&context, |cx| cx.eval(source));
    assert_eq!(
        eval("describe({ get a() { return 42 } })").unwrap(),
        "{a: 42}"
    );
    assert_eq!(
        eval(
            "const thrown = new Error('boom'); \
             try { describe({ get a() { throw thrown } }) } catch (error) { error === thrown }"
        )
        .unwrap(),
        "true"
    );
    assert_eq!(
        eval("getOr({ get a() { throw new Error('ignored') } })").unwrap(),
        "fallback"
    );
    assert_eq!(
        eval(
            "describe(new Proxy({}, { \
               ownKeys: () => ['p'], \
               getOwnPropertyDescriptor: () => ({ value: 1, enumerable: true, configurable: true }), \
               get: () => 9 \
             }))"
        )
        .unwrap(),
        "{p: 9}"
    );
    assert_eq!(
        eval("describe(new Proxy({}, { ownKeys() { throw new TypeError('no keys') } }))")
            .unwrap_err(),
        "TypeError: no keys"
    );
}

/// Reading a host object as an object runs its interceptors.
#[test]
fn reads_host_objects() {
    let (mut runtime, context) = runtime();
    let mut eval = |source| runtime.enter(&context, |cx| cx.eval(source)).unwrap();
    assert_eq!(eval("get(host, 'answer')"), "42");
    assert_eq!(eval("describe(host)"), "{answer: 42}");
}

/// `Scope::array` makes an array of the values it's given.
#[test]
fn makes_arrays() {
    let mut runtime = Runtime::new();
    let context = runtime.new_context();
    runtime.enter(&context, |cx| {
        let Ok(two) = cx.string("two") else {
            panic!("a short string");
        };
        let values = [cx.number(1.0), two];
        let array = cx.array(&values);
        cx.set_global("array", array, Access::Writable).unwrap();
    });
    assert_eq!(
        runtime.enter(&context, |cx| cx.eval("JSON.stringify(array)")),
        Ok(r#"[1,"two"]"#.to_owned())
    );
}

/// Rust makes BigInts of 64-bit integers, which a number can't hold exactly
/// past 2^53.
#[test]
fn makes_bigints() {
    let mut runtime = Runtime::new();
    let context = runtime.new_context();
    let typed = runtime.enter(&context, |cx| {
        let min = cx.bigint_i64(i64::MIN);
        cx.set_global("min", min, Access::Writable)?;
        let max = cx.bigint_u64(u64::MAX);
        cx.set_global("max", max, Access::Writable)?;
        cx.eval("typeof min + ' ' + min + ' ' + max")
    });
    assert_eq!(
        typed.unwrap(),
        "bigint -9223372036854775808 18446744073709551615"
    );
}

/// Rust reads the BigInts scripts pass it as 64-bit integers, those that hold
/// them.
#[test]
fn reads_bigints() {
    let mut runtime = Runtime::new();
    let context = runtime.new_context();
    let read = runtime.enter(&context, |cx| {
        let read = cx.function(|cx, mut args| {
            let value = argument(cx, &mut args);
            let text = match value.as_bigint() {
                Some(bigint) => format!("{:?} {:?}", bigint.to_i64(), bigint.to_u64()),
                None => "not a BigInt".to_owned(),
            };
            cx.string(&text)
        });
        cx.set_global("read", read, Access::Writable)?;
        cx.eval("[read(-1n), read(2n ** 63n), read(2n ** 64n), read(1)].join('; ')")
    });
    assert_eq!(
        read.unwrap(),
        "Some(-1) None; None Some(9223372036854775808); None None; not a BigInt"
    );
}
