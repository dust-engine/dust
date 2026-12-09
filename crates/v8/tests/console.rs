//! The runtime's inspector: `console`'s calls, as its console handler
//! receives them, and a console's lines and the values they show.

use std::cell::RefCell;
use std::rc::Rc;

use dust_v8::{ConsoleKind, ConsoleMessage, Context, Part, Runtime};

/// The messages of the calls `source` makes to `console`.
fn messages(source: &str) -> Vec<ConsoleMessage> {
    let mut runtime = Runtime::new();
    let messages = Rc::new(RefCell::new(Vec::new()));
    let sink = messages.clone();
    runtime
        .inspector()
        .set_console_handler(move |message| sink.borrow_mut().push(message));
    let context = runtime.new_context();
    runtime.inspector().inspect(&context);
    runtime.inspector().attach();
    runtime.enter(&context, |cx| cx.eval(source)).unwrap();
    messages.take()
}

/// The kind and text of each message.
fn texts(source: &str) -> Vec<(ConsoleKind, String)> {
    messages(source)
        .into_iter()
        .map(|message| (message.kind, message.text))
        .collect()
}

#[test]
fn formats_arguments() {
    let log = |text: &str| (ConsoleKind::Log, text.to_owned());
    assert_eq!(
        texts(
            "console.log('a', 1, true, null, undefined, 2n, 'b');
             console.log({x: 1, s: 'q'}, [1, 2], new Map([['k', 1]]));
             console.log('%s is %d%%, %f', 'it', 4.7, 1.5, 'extra', '%c');
             console.log('%s', {x: 1}, '%o');
             console.log(function f(a) { return a; }, Symbol('s'));
             class Point { constructor() { this.x = 1; } }
             console.log(new Point())"
        ),
        [
            log("a 1 true null undefined 2n b"),
            log("{x: 1, s: 'q'} (2) [1, 2] Map(1) {'k' => 1}"),
            log("it is 4%, 1.5 extra %c"),
            // V8 substitutes `%s`, `%d`, `%i` and `%f` itself, as the
            // Console Standard does, with `String(value)` for `%s`.
            log("[object Object] %o"),
            log("ƒ f(a) { return a; } Symbol(s)"),
            log("Point {x: 1}"),
        ]
    );
}

#[test]
fn reports_each_method() {
    let messages = texts(
        "console.info('i'); console.debug('d'); console.warn('w'); console.error('e');
         console.count(); console.count('x'); console.count();
         console.assert(true, 'not shown'); console.assert(false, 'shown');
         console.group('g'); console.groupCollapsed('c'); console.groupEnd();
         console.dir({a: 1}); console.clear();",
    );
    assert_eq!(
        messages,
        [
            (ConsoleKind::Info, "i".to_owned()),
            (ConsoleKind::Debug, "d".to_owned()),
            (ConsoleKind::Warning, "w".to_owned()),
            (ConsoleKind::Error, "e".to_owned()),
            (ConsoleKind::Count, "default: 1".to_owned()),
            (ConsoleKind::Count, "x: 1".to_owned()),
            (ConsoleKind::Count, "default: 2".to_owned()),
            (ConsoleKind::Assert, "shown".to_owned()),
            (ConsoleKind::StartGroup, "g".to_owned()),
            (ConsoleKind::StartGroupCollapsed, "c".to_owned()),
            (ConsoleKind::EndGroup, String::new()),
            (ConsoleKind::Dir, "{a: 1}".to_owned()),
            (ConsoleKind::Clear, String::new()),
        ]
    );
}

#[test]
fn tables() {
    assert_eq!(
        texts("console.table([{a: 1, b: 'x'}, {a: 2}, 3])"),
        [(
            ConsoleKind::Table,
            "(3) [{a: 1, b: 'x'}, {a: 2}, 3]
+---------+---+-----+-------+
| (index) | a | b   | Value |
+---------+---+-----+-------+
| 0       | 1 | 'x' |       |
| 1       | 2 |     |       |
| 2       |   |     | 3     |
+---------+---+-----+-------+"
                .to_owned()
        )]
    );
}

/// A message has the stack of its call: the location of the call first.
#[test]
fn has_its_stack() {
    let messages = messages("function f() {\n  console.trace('here');\n}\nf();");
    let [message] = &messages[..] else {
        panic!("{messages:?}");
    };
    assert_eq!(message.kind, ConsoleKind::Trace);
    let frames: Vec<_> = message
        .stack
        .iter()
        .map(|frame| (frame.function.as_str(), frame.line, frame.column))
        .collect();
    assert_eq!(frames, [("f", 2, 11), ("", 4, 1)]);
}

/// `console` reports nothing in a context the inspector doesn't inspect, nor
/// without a handler, nor while no console is attached.
#[test]
fn reports_only_inspected_contexts() {
    let mut runtime = Runtime::new();
    let logged = Rc::new(RefCell::new(0));
    let sink = logged.clone();
    let uninspected = runtime.new_context();
    let source = "console.log({}); typeof console.table";
    let run = |runtime: &mut Runtime, context| runtime.enter(context, |cx| cx.eval(source));
    assert_eq!(run(&mut runtime, &uninspected).unwrap(), "function");

    let inspected = runtime.new_context();
    runtime.inspector().inspect(&inspected);
    runtime.inspector().attach();
    run(&mut runtime, &inspected).unwrap();
    runtime
        .inspector()
        .set_console_handler(move |_| *sink.borrow_mut() += 1);
    run(&mut runtime, &uninspected).unwrap();
    assert_eq!(*logged.borrow(), 0);
    run(&mut runtime, &inspected).unwrap();
    assert_eq!(*logged.borrow(), 1);
    runtime.inspector().detach();
    run(&mut runtime, &inspected).unwrap();
    assert_eq!(*logged.borrow(), 1);
}

/// A runtime with a handler and an inspected context, `logged` receiving its
/// messages.
fn inspected() -> (Runtime, Context, Rc<RefCell<Vec<ConsoleMessage>>>) {
    let mut runtime = Runtime::new();
    let logged = Rc::new(RefCell::new(Vec::new()));
    let sink = logged.clone();
    runtime
        .inspector()
        .set_console_handler(move |message| sink.borrow_mut().push(message));
    let context = runtime.new_context();
    runtime.inspector().inspect(&context);
    (runtime, context, logged)
}

/// Whether `ref`, a `WeakRef`, still has its value after a full collection.
fn alive(runtime: &mut Runtime, context: &Context, reference: &str) -> bool {
    runtime.collect_garbage();
    let source = format!("{reference}.deref() !== undefined");
    runtime.enter(context, |cx| cx.eval(&source)).unwrap() == "true"
}

/// Logs a new object, and keeps only a `WeakRef` to it, `ref`.
const LOG_OBJECT: &str =
    "var ref; { const logged = {a: 1}; console.log(logged); ref = new WeakRef(logged) }";

/// While a console is attached, the values given to `console` stay alive until
/// it's cleared.
#[test]
fn keeps_values_until_cleared() {
    let (mut runtime, context, logged) = inspected();
    runtime.inspector().attach();
    runtime.enter(&context, |cx| cx.eval(LOG_OBJECT)).unwrap();
    assert!(alive(&mut runtime, &context, "ref"));
    let Some(Part::Value(value)) = logged.borrow()[0].parts.first().cloned() else {
        panic!("logged no value");
    };
    let id = value.object_id.unwrap();
    assert!(runtime.inspector().properties(&id).is_ok());

    runtime.inspector().clear();
    assert!(!alive(&mut runtime, &context, "ref"));
    assert!(runtime.inspector().properties(&id).is_err());
}

/// V8 keeps the calls made while no console is attached, and reports them,
/// with their values, to the console that attaches next.
#[test]
fn replays_calls_to_a_console_attaching() {
    let (mut runtime, context, logged) = inspected();
    runtime.enter(&context, |cx| cx.eval(LOG_OBJECT)).unwrap();
    assert!(logged.borrow().is_empty());
    assert!(alive(&mut runtime, &context, "ref"));

    runtime.inspector().attach();
    let replayed = logged.take();
    let [message] = &replayed[..] else {
        panic!("{replayed:?}");
    };
    assert!(message.replayed);
    assert_eq!(message.text, "{a: 1}");
    let Some(Part::Value(value)) = message.parts.first() else {
        panic!("replayed no value");
    };
    let id = value.object_id.clone().unwrap();
    assert!(runtime.inspector().properties(&id).is_ok());
    runtime
        .enter(&context, |cx| cx.eval("console.log('now')"))
        .unwrap();
    assert!(!logged.borrow()[0].replayed);

    // Detaching lets go of what the console kept, but V8 keeps the calls.
    runtime.inspector().detach();
    assert!(runtime.inspector().properties(&id).is_err());
    assert!(alive(&mut runtime, &context, "ref"));
}

/// While no console is attached, V8 keeps only the last 1000 calls, and lets
/// go of the values of those before.
#[test]
fn keeps_the_last_calls_while_detached() {
    let (mut runtime, context, _) = inspected();
    let source = "var refs = []; for (let i = 0; i < 1100; i++) { \
                  const logged = {i}; console.log(logged); refs.push(new WeakRef(logged)) }";
    runtime.enter(&context, |cx| cx.eval(source)).unwrap();
    assert!(!alive(&mut runtime, &context, "refs[0]"));
    assert!(alive(&mut runtime, &context, "refs[1099]"));
}

/// A line runs as in a browser's console, in REPL mode.
#[test]
fn evaluates_lines() {
    let mut runtime = Runtime::new();
    let context = runtime.new_context();
    let mut inspector = runtime.inspector();
    let context = inspector.inspect(&context);
    inspector.attach();
    let mut evaluate = |source: &str| {
        let evaluation = inspector.evaluate(&context, source).unwrap();
        (evaluation.text(), evaluation.thrown)
    };
    assert_eq!(evaluate("let a = 1; a"), ("1".to_owned(), false));
    assert_eq!(evaluate("let a = 2; a"), ("2".to_owned(), false));
    assert_eq!(
        evaluate("await Promise.resolve('done')"),
        ("done".to_owned(), false)
    );
    assert_eq!(
        evaluate("({x: [1, 2]})"),
        ("{x: Array(2)}".to_owned(), false)
    );
    assert_eq!(evaluate("$_.x.length"), ("2".to_owned(), false));
    let (thrown, threw) = evaluate("null.x");
    assert!(threw);
    assert!(
        thrown.starts_with("TypeError: Cannot read properties of null"),
        "{thrown}"
    );
    assert!(
        inspector
            .evaluate(&context, "await new Promise(() => {})")
            .is_err()
    );
}

/// An object's properties: its own, those it inherits accessors of, its
/// internal ones, and its private ones; a getter, called.
#[test]
fn explores_objects() {
    let mut runtime = Runtime::new();
    let context = runtime.new_context();
    let mut inspector = runtime.inspector();
    let context = inspector.inspect(&context);
    inspector.attach();
    let object = inspector
        .evaluate(
            &context,
            "class Point { #secret = 3; constructor() { this.x = 1; } get length() { return 5; } }
             new Point()",
        )
        .unwrap()
        .value;
    assert_eq!(object.preview(true).text(), "Point {#secret: 3, x: 1}");
    let id = object.object_id.unwrap();
    let properties = inspector.properties(&id).unwrap();
    let names: Vec<_> = properties
        .properties
        .iter()
        .map(|property| (property.name.as_str(), property.is_own))
        .collect();
    assert_eq!(names, [("x", true), ("length", false)]);
    let internal: Vec<_> = properties
        .internal
        .iter()
        .map(|p| p.name.as_str())
        .collect();
    assert_eq!(internal, ["[[Prototype]]"]);
    let private: Vec<_> = properties.private.iter().map(|p| p.name.as_str()).collect();
    assert_eq!(private, ["#secret"]);

    let getter = properties.properties[1].get.as_ref().unwrap();
    let length = inspector
        .invoke_getter(&id, getter.object_id.as_ref().unwrap())
        .unwrap();
    assert_eq!((length.text(), length.thrown), ("5".to_owned(), false));

    let map = inspector
        .evaluate(&context, "new Map([['k', {deep: true}]])")
        .unwrap()
        .value;
    assert_eq!(map.preview(true).text(), "Map(1) {'k' => {deep: true}}");
    let internal = inspector
        .properties(map.object_id.as_ref().unwrap())
        .unwrap()
        .internal;
    assert!(
        internal
            .iter()
            .any(|property| property.name == "[[Entries]]")
    );
}
