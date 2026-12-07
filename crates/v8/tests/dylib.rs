//! dust_v8 as other crates use it: through its dylib.

use dust_v8::Runtime;

/// A function of dust_v8's reaches V8 inside the dylib.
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
    let mut eval = |source| runtime.eval(&context, source).unwrap();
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
    runtime.eval(&console, "let x = 20; var y = 22").unwrap();
    assert_eq!(runtime.eval(&console, "x + y").unwrap(), "42");
    assert_eq!(
        runtime.eval(&plugin, "typeof x + typeof y").unwrap(),
        "undefinedundefined"
    );
}

/// What a script throws comes back as the error, described as values are,
/// without running the script's code.
#[test]
fn returns_what_is_thrown() {
    let mut runtime = Runtime::new();
    let context = runtime.new_context();
    let mut eval = |source| runtime.eval(&context, source);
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
        .eval(
            &context,
            "var done = false; Promise.resolve().then(() => done = true)",
        )
        .unwrap();
    assert_eq!(runtime.eval(&context, "done").unwrap(), "true");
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
    let _ = runtime.eval(&context, "1");
}

/// Rust runs in a context with `enter`, which returns what it returns, and
/// puts values on the context's globals.
#[test]
fn enters_contexts() {
    let mut runtime = Runtime::new();
    let context = runtime.new_context();
    assert_eq!(
        runtime.enter(&context, |cx| cx.number(1.5).as_number()),
        Some(1.5)
    );
    runtime
        .enter(&context, |cx| {
            let answer = cx.number(42.0);
            cx.set_global("answer", answer)
        })
        .unwrap();
    assert_eq!(runtime.eval(&context, "answer").unwrap(), "42");
}
