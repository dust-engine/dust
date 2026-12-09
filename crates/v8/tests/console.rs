//! `console`'s calls, as the runtime's console handler receives them.

use std::cell::RefCell;
use std::rc::Rc;

use dust_v8::{ConsoleKind, ConsoleMessage, Runtime};

/// The messages of the calls `source` makes to `console`.
fn messages(source: &str) -> Vec<ConsoleMessage> {
    let mut runtime = Runtime::new();
    let messages = Rc::new(RefCell::new(Vec::new()));
    let sink = messages.clone();
    runtime.set_console_handler(move |message| sink.borrow_mut().push(message));
    let context = runtime.new_context();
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

/// Without a handler, `console` does nothing; the runtime keeps no values
/// given to it once its tasks run.
#[test]
fn works_without_a_handler() {
    let mut runtime = Runtime::new();
    let context = runtime.new_context();
    assert_eq!(
        runtime
            .enter(&context, |cx| cx
                .eval("console.log({}); typeof console.table"))
            .unwrap(),
        "function"
    );
    runtime.run_tasks();
}

/// The runtime doesn't keep the values given to `console` alive.
#[test]
fn lets_go_of_values() {
    let mut runtime = Runtime::new();
    runtime.set_console_handler(|_| {});
    let context = runtime.new_context();
    runtime
        .enter(&context, |cx| {
            cx.eval(
                "var ref; { const logged = {}; console.log(logged); ref = new WeakRef(logged) }",
            )
        })
        .unwrap();
    runtime.collect_garbage();
    assert_eq!(
        runtime
            .enter(&context, |cx| cx.eval("ref.deref()"))
            .unwrap(),
        "undefined"
    );
}
