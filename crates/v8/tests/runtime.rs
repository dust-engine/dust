//! Runtimes and their contexts, in which scripts run.

use dust_v8::{Access, Runtime};

/// The runtime reports V8's version.
#[test]
fn reports_the_engine_version() {
    let version = Runtime::version();
    assert!(
        version.starts_with(|c: char| c.is_ascii_digit()),
        "{version}"
    );
}

/// A script's value is shown as V8 describes it for debugging, without running
/// the script's code.
#[test]
fn shows_values() {
    let mut runtime = Runtime::new();
    let context = runtime.new_context();
    let mut eval = |source| runtime.enter(&context, |cx| cx.eval(source)).unwrap();
    assert_eq!(eval("1 + 1"), "2");
    assert_eq!(eval("'a\"b'"), r#"a"b"#);
    assert_eq!(eval("undefined"), "undefined");
    assert_eq!(eval("10n"), "10");
    assert_eq!(eval("Symbol('s')"), "Symbol(s)");
    assert_eq!(eval("new Error('x')"), "Error: x");
    assert_eq!(eval("({ a: [1, null] })"), "#<Object>");
    assert_eq!(eval("Object.create(null)"), "[object Object]");
    let shown = "var calls = 0; ({ toString() { calls++ }, toJSON() { calls++ } })";
    assert_eq!(eval(shown), "[object Object]");
    assert_eq!(eval("calls"), "0");
}

/// A context's scripts share its globals, as a console's lines do, and
/// another context's scripts don't see them.
#[test]
fn keeps_globals_per_context() {
    let mut runtime = Runtime::new();
    let console = runtime.new_context();
    let plugin = runtime.new_context();
    runtime
        .enter(&console, |cx| cx.eval("let x = 20; var y = 22"))
        .unwrap();
    assert_eq!(
        runtime.enter(&console, |cx| cx.eval("x + y")).unwrap(),
        "42"
    );
    assert_eq!(
        runtime
            .enter(&plugin, |cx| cx.eval("typeof x + typeof y"))
            .unwrap(),
        "undefinedundefined"
    );
}

/// What a script throws comes back as the error, described as values are,
/// without running the script's code.
#[test]
fn returns_what_is_thrown() {
    let mut runtime = Runtime::new();
    let context = runtime.new_context();
    let mut eval = |source| runtime.enter(&context, |cx| cx.eval(source));
    assert_eq!(
        eval("throw new TypeError('nope')").unwrap_err(),
        "TypeError: nope"
    );
    assert_eq!(eval("throw 7").unwrap_err(), "7");
    let error = eval("let = ;").unwrap_err();
    assert!(error.starts_with("SyntaxError: "), "{error}");
    let thrown = "var calls = 0; throw { get stack() { calls++ }, toString() { calls++ } }";
    assert_eq!(eval(thrown).unwrap_err(), "[object Object]");
    // The context is still usable.
    assert_eq!(eval("calls").unwrap(), "0");
}

/// The promise jobs a script queues run before `eval` returns.
#[test]
fn runs_promise_jobs() {
    let mut runtime = Runtime::new();
    let context = runtime.new_context();
    runtime
        .enter(&context, |cx| {
            cx.eval("var done = false; Promise.resolve().then(() => done = true)")
        })
        .unwrap();
    assert_eq!(
        runtime.enter(&context, |cx| cx.eval("done")).unwrap(),
        "true"
    );
}

/// A context can be dropped after the runtime that made it.
#[test]
fn drops_a_context_after_its_runtime() {
    let mut runtime = Runtime::new();
    let context = runtime.new_context();
    drop(runtime);
    drop(context);
}

/// A context can't run in a runtime that didn't make it.
#[test]
#[should_panic(expected = "not its host")]
fn refuses_another_runtimes_context() {
    let mut runtime = Runtime::new();
    let mut other = Runtime::new();
    let context = other.new_context();
    let _ = runtime.enter(&context, |cx| cx.eval("1"));
}

/// Rust runs in a context with `enter`, which returns what it returns, puts
/// values on the context's globals, and runs scripts there.
#[test]
fn enters_contexts() {
    let mut runtime = Runtime::new();
    let context = runtime.new_context();
    assert_eq!(
        runtime.enter(&context, |cx| cx.number(1.5).as_number()),
        Some(1.5)
    );
    assert_eq!(
        runtime.enter(&context, |cx| cx.eval("var inside = 6 * 7; inside")),
        Ok("42".to_owned())
    );
    assert_eq!(
        runtime.enter(&context, |cx| cx.eval("inside")).unwrap(),
        "42"
    );
    runtime
        .enter(&context, |cx| {
            let answer = cx.number(42.0);
            cx.set_global("answer", answer, Access::Writable)
        })
        .unwrap();
    assert_eq!(
        runtime.enter(&context, |cx| cx.eval("answer")).unwrap(),
        "42"
    );
}

/// A read-only global stays as it is: scripts can't assign it, delete it,
/// redefine it or hide it with declarations of their own, and Rust can't
/// replace it.
#[test]
fn sets_read_only_globals() {
    let mut runtime = Runtime::new();
    let context = runtime.new_context();
    let mut set = |value: f64, access: Access| {
        runtime.enter(&context, |cx| {
            let value = cx.number(value);
            cx.set_global("answer", value, access)
        })
    };
    set(42.0, Access::ReadOnly).unwrap();
    for access in [Access::ReadOnly, Access::Writable] {
        assert_eq!(
            set(43.0, access).unwrap_err(),
            "globalThis.answer can't be replaced"
        );
    }
    let mut eval = |source| runtime.enter(&context, |cx| cx.eval(source));
    assert_eq!(eval("answer = 1; answer").unwrap(), "42");
    assert_eq!(eval("delete answer").unwrap(), "false");
    for source in [
        "'use strict'; answer = 1",
        "Object.defineProperty(globalThis, 'answer', { value: 1 })",
    ] {
        let thrown = eval(source).unwrap_err();
        assert!(thrown.starts_with("TypeError: "), "{source}: {thrown}");
    }
    // V8 throws a redeclaration's `SyntaxError` for `function` too.
    for source in [
        "let answer = 1",
        "const answer = 1",
        "class answer {}",
        "function answer() {}",
    ] {
        let thrown = eval(source).unwrap_err();
        assert!(thrown.starts_with("SyntaxError: "), "{source}: {thrown}");
    }
    assert_eq!(eval("var answer = 1; answer").unwrap(), "42");
    assert_eq!(
        eval("Object.keys(globalThis).includes('answer')").unwrap(),
        "false"
    );
}

/// `compile_function` makes a function, which Rust can call, or throws what
/// compiling it throws.
#[test]
fn compiles_and_calls_functions() {
    let mut runtime = Runtime::new();
    let context = runtime.new_context();
    runtime.enter(&context, |cx| {
        let add = cx
            .compile_function(&["a", "b"], "return this.base + a + b + globalThis.extra;")
            .ok()
            .unwrap();
        cx.eval("globalThis.extra = 1000").unwrap();
        let make = cx
            .compile_function(&[], "return { base: 100 };")
            .ok()
            .unwrap();
        let undefined = cx.undefined();
        let this = make.call(cx, undefined, &[]).ok().unwrap();
        let (one, two) = (cx.number(1.0), cx.number(2.0));
        let sum = add.call(cx, this, &[one, two]).ok().unwrap();
        assert_eq!(sum.as_number(), Some(1103.0));

        let thrower = cx
            .compile_function(&[], "throw new RangeError('no');")
            .ok()
            .unwrap();
        let Err(thrown) = thrower.call(cx, undefined, &[]) else {
            panic!("the call didn't throw");
        };
        let thrown = thrown.value();
        cx.set_global("thrown", thrown, Access::Writable).unwrap();
        assert_eq!(cx.eval("String(thrown)").unwrap(), "RangeError: no");

        let Err(thrown) = cx.compile_function(&[], "syntax error") else {
            panic!("compiling a syntax error didn't throw");
        };
        let thrown = thrown.value();
        cx.set_global("thrown", thrown, Access::Writable).unwrap();
        assert!(cx.eval("thrown instanceof SyntaxError").unwrap() == "true");

        let Err(thrown) = one.call(cx, undefined, &[]) else {
            panic!("calling a number didn't throw");
        };
        let thrown = thrown.value();
        cx.set_global("thrown", thrown, Access::Writable).unwrap();
        assert_eq!(
            cx.eval("String(thrown)").unwrap(),
            "TypeError: not a function"
        );
    });
}

/// Each context holds its own values for Rust, which scripts can't see.
#[test]
fn holds_values_per_context() {
    let mut runtime = Runtime::new();
    let first = runtime.new_context();
    let key = runtime.enter(&first, |cx| cx.context_key("test"));
    let second = runtime.new_context();
    runtime.enter(&first, |cx| {
        assert!(cx.context_value(&key).is_none());
        let make = cx
            .compile_function(&[], "return { answer: 42 };")
            .ok()
            .unwrap();
        let undefined = cx.undefined();
        let value = make.call(cx, undefined, &[]).ok().unwrap();
        cx.set_context_value(&key, value);
    });
    runtime.enter(&second, |cx| {
        assert!(cx.context_value(&key).is_none());
    });
    runtime.enter(&first, |cx| {
        let value = cx.context_value(&key).unwrap();
        cx.set_global("held", value, Access::Writable).unwrap();
        assert_eq!(cx.eval("held.answer").unwrap(), "42");
        assert_eq!(
            cx.eval("Object.getOwnPropertySymbols(globalThis).length")
                .unwrap(),
            "0"
        );
    });
}
