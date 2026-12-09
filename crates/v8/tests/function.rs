//! JavaScript functions made of Rust closures.

use std::cell::Cell;
use std::rc::Rc;

use dust_v8::{Access, Exception, HostInterceptor, Key, Runtime, Scope, Value};

/// Counts its drops: a closure that holds one counts the closure's.
struct Guard(Rc<Cell<usize>>);

impl Drop for Guard {
    fn drop(&mut self) {
        self.0.set(self.0.get() + 1);
    }
}

/// Makes a new function each time a script reads one of its properties.
#[derive(Default)]
struct Functions {
    /// How many times scripts have called `tick`s.
    ticks: Rc<Cell<usize>>,
    /// How many `tracked`s have been dropped.
    dropped: Rc<Cell<usize>>,
}

impl HostInterceptor for Functions {
    const INTERCEPT_NAMED_GET: bool = true;

    fn get<'s>(
        &self,
        cx: &mut Scope<'s, '_>,
        key: Key<'_>,
    ) -> Result<Option<Value<'s>>, Exception<'s>> {
        Ok(Some(match key {
            Key::Name("double") => cx.function(|cx, mut args| {
                let number = args
                    .next()
                    .and_then(|value| value.as_number())
                    .ok_or_else(|| cx.type_error("not a number"))?;
                Ok(cx.number(number * 2.0))
            }),
            Key::Name("count") => cx.function(|cx, args| Ok(cx.number(args.len() as f64))),
            Key::Name("last") => cx.function(|cx, args| Ok(args.last().unwrap_or(cx.undefined()))),
            Key::Name("panic") => cx.function(|_, _| panic!("no function")),
            Key::Name("tick") => {
                let ticks = self.ticks.clone();
                cx.function(move |cx, _| {
                    ticks.set(ticks.get() + 1);
                    Ok(cx.undefined())
                })
            }
            Key::Name("tracked") => {
                let guard = Guard(self.dropped.clone());
                cx.function(move |cx, _| {
                    let _ = &guard;
                    Ok(cx.undefined())
                })
            }
            _ => return Ok(None),
        }))
    }
}

/// `functions`, as a host object.
fn functions<'s>(cx: &mut Scope<'s, '_>, functions: Functions) -> Value<'s> {
    let class = cx.class_with_interceptors::<Functions>("Functions", |_| {});
    cx.instance(&class, functions)
}

/// A script calls a function with arguments, and gets what it returns; it's
/// an ordinary JavaScript function otherwise.
#[test]
fn calls_with_arguments() {
    let mut runtime = Runtime::new();
    let context = runtime.new_context();
    runtime
        .enter(&context, |cx| {
            let fns = functions(cx, Functions::default());
            cx.set_global("fns", fns, Access::Writable)
        })
        .unwrap();
    let mut eval = |source| runtime.enter(&context, |cx| cx.eval(source)).unwrap();
    assert_eq!(eval("fns.double(21)"), "42");
    assert_eq!(eval("fns.count()"), "0");
    assert_eq!(eval("fns.count(1, 'a', null)"), "3");
    // More arguments than a call keeps without allocating.
    assert_eq!(eval("fns.count(1, 2, 3, 4, 5, 6, 7, 8)"), "8");
    assert_eq!(eval("fns.count(1, 2, 3, 4, 5, 6, 7, 8, 9)"), "9");
    assert_eq!(eval("fns.last(1, 2, 3, 4, 5, 6, 7, 8)"), "8");
    assert_eq!(
        eval("fns.last(...Array.from({ length: 20 }, (_, i) => i))"),
        "19"
    );
    assert_eq!(eval("typeof fns.double"), "function");
    assert_eq!(eval("fns.double.call(null, 4)"), "8");
    assert_eq!(eval("[1, 2].map(n => fns.double(n)).join()"), "2,4");
}

/// What a function throws is thrown to the script, as is a panic, as an
/// `Error`; a function isn't a constructor.
#[test]
fn throws_to_scripts() {
    let mut runtime = Runtime::new();
    let context = runtime.new_context();
    runtime
        .enter(&context, |cx| {
            let fns = functions(cx, Functions::default());
            cx.set_global("fns", fns, Access::Writable)
        })
        .unwrap();
    let mut eval = |source| runtime.enter(&context, |cx| cx.eval(source));
    assert_eq!(
        eval("fns.double('x')").unwrap_err(),
        "TypeError: not a number"
    );
    assert_eq!(
        eval("try { fns.double() } catch (error) { error instanceof TypeError }").unwrap(),
        "true"
    );
    assert_eq!(
        eval("fns.panic()").unwrap_err(),
        "Error: panicked: no function"
    );
    let error = eval("new (fns.count)()").unwrap_err();
    assert!(error.starts_with("TypeError: "), "{error}");
    assert_eq!(eval("fns.double(1)").unwrap(), "2");
}

/// A function's closure keeps its state between calls.
#[test]
fn keeps_state() {
    let mut runtime = Runtime::new();
    let context = runtime.new_context();
    let functions = Functions::default();
    let ticks = functions.ticks.clone();
    runtime
        .enter(&context, |cx| {
            let fns = self::functions(cx, functions);
            cx.set_global("fns", fns, Access::Writable)
        })
        .unwrap();
    runtime
        .enter(&context, |cx| {
            cx.eval("const tick = fns.tick; tick(); tick(); fns.tick()")
        })
        .unwrap();
    assert_eq!(ticks.get(), 3);
}

/// A function's closure is dropped once scripts can't reach the function,
/// and those left are dropped with the runtime.
#[test]
fn drops_closures() {
    let mut runtime = Runtime::new();
    let context = runtime.new_context();
    let functions = Functions::default();
    let dropped = functions.dropped.clone();
    runtime
        .enter(&context, |cx| {
            let fns = self::functions(cx, functions);
            cx.set_global("fns", fns, Access::Writable)
        })
        .unwrap();
    runtime
        .enter(&context, |cx| {
            cx.eval("for (let i = 0; i < 100; i++) fns.tracked; globalThis.kept = fns.tracked; 0")
        })
        .unwrap();
    assert_eq!(dropped.get(), 0);
    runtime.collect_garbage();
    assert_eq!(dropped.get(), 100);
    drop(runtime);
    assert_eq!(dropped.get(), 101);
    drop(context);
}

/// A function can be a global, and set globals itself.
#[test]
fn sets_global_functions() {
    let mut runtime = Runtime::new();
    let context = runtime.new_context();
    let ticks = Rc::new(Cell::new(0));
    let counted = ticks.clone();
    runtime
        .enter(&context, move |cx| {
            let tick = cx.function(move |cx, _| {
                counted.set(counted.get() + 1);
                Ok(cx.undefined())
            });
            cx.set_global("tick", tick, Access::Writable)?;
            let define = cx.function(|cx, mut args| {
                let name = args
                    .next()
                    .and_then(|name| name.as_string(cx))
                    .ok_or_else(|| cx.type_error("not a name"))?;
                let value = args.next().unwrap_or_else(|| cx.undefined());
                cx.set_global(&name, value, Access::Writable)
                    .map_err(|error| cx.error(&error))?;
                Ok(cx.undefined())
            });
            cx.set_global("define", define, Access::Writable)
        })
        .unwrap();
    let mut eval = |source| runtime.enter(&context, |cx| cx.eval(source));
    assert_eq!(eval("tick(); tick(); typeof tick").unwrap(), "function");
    assert_eq!(ticks.get(), 2);
    assert_eq!(eval("define('defined', 7); defined").unwrap(), "7");
    assert_eq!(
        eval("var fixed; define('fixed', 1)").unwrap_err(),
        "Error: globalThis.fixed can't be replaced"
    );
}
