//! Scripts' calls to `console`, logged through `tracing` with the target
//! [`TARGET`] while a console is attached, so that they show in the console
//! and in the game's log.
//!
//! - Each event has the script's location in the fields `source.file` and
//!   `source.line`.
//! - `console.clear()` logs an event with the field `console.clear`, on
//!   which DevTools' console clears its rows.
//! - The calls V8 kept from before the console attached, which it reports as
//!   the console attaches, are logged with the target [`REPLAY_TARGET`],
//!   which the game's log leaves out, as it showed them already. They're
//!   preceded by an event with the field `console.replay`, on which DevTools'
//!   console drops its script rows, as the replay shows them again.
//!
//! An event's message is the call's text. Its parts, including the values a
//! console can explore, go out of band to the `tracing` layer that wants
//! them: [`take_logged_parts`] returns them while the event is being logged,
//! which layers do on the thread that logs it.

use std::cell::RefCell;

use dust_v8::{ConsoleKind, ConsoleMessage, Part};
use tracing::{Level, event};

/// The `tracing` target of scripts' calls to `console`.
pub const TARGET: &str = "js";

/// The `tracing` target of the calls to `console` that a console attaching
/// replays.
pub const REPLAY_TARGET: &str = "js::replay";

thread_local! {
    /// The parts of the console message being logged on this thread.
    static LOGGED: RefCell<Option<Vec<Part>>> = const { RefCell::new(None) };
}

/// The parts of the console message being logged on this thread, as a
/// `tracing` layer handles its event ([`TARGET`] or [`REPLAY_TARGET`]): its
/// text and the values a console can explore, indented as the text is in
/// groups. `None` for any other event, and once taken.
pub fn take_logged_parts() -> Option<Vec<Part>> {
    LOGGED.with(|logged| logged.borrow_mut().take())
}

/// Logs a runtime's console messages.
#[derive(Default)]
pub(crate) struct Logger {
    /// How many groups (`console.group`) the messages are in, which indents
    /// them.
    depth: usize,
    /// Whether the messages logged last were replayed.
    replaying: bool,
}

/// Logs an event with the target [`TARGET`], or [`REPLAY_TARGET`] if
/// `$replayed`.
macro_rules! log {
    ($replayed:expr, $level:expr, $($rest:tt)*) => {
        if $replayed {
            event!(target: REPLAY_TARGET, $level, $($rest)*)
        } else {
            event!(target: TARGET, $level, $($rest)*)
        }
    };
}

impl Logger {
    pub(crate) fn log(&mut self, message: ConsoleMessage) {
        let replayed = message.replayed;
        if replayed && !self.replaying {
            self.depth = 0;
            event!(target: REPLAY_TARGET, Level::INFO, console.replay = true, "Replaying the console");
        }
        self.replaying = replayed;
        let mut text = message.text;
        let mut parts = message.parts;
        match message.kind {
            ConsoleKind::EndGroup => {
                self.depth = self.depth.saturating_sub(1);
                return;
            }
            ConsoleKind::Clear => {
                self.depth = 0;
                log!(
                    replayed,
                    Level::INFO,
                    console.clear = true,
                    "Console was cleared"
                );
                return;
            }
            ConsoleKind::Trace => {
                if text.is_empty() {
                    text.push_str("console.trace");
                    parts.push(Part::Text(text.clone()));
                }
                let mut stack = String::new();
                for frame in &message.stack {
                    let function = match frame.function.as_str() {
                        "" => "<anonymous>",
                        function => function,
                    };
                    stack.push_str(&format!(
                        "\n    at {function} ({}:{}:{})",
                        url(&frame.url),
                        frame.line,
                        frame.column
                    ));
                }
                text.push_str(&stack);
                parts.push(Part::Text(stack));
            }
            _ => {}
        }
        if self.depth > 0 {
            let indent = "  ".repeat(self.depth);
            text = text
                .lines()
                .map(|line| format!("{indent}{line}"))
                .collect::<Vec<_>>()
                .join("\n");
            parts.insert(0, Part::Text(indent));
        }
        if matches!(
            message.kind,
            ConsoleKind::StartGroup | ConsoleKind::StartGroupCollapsed
        ) {
            self.depth += 1;
        }
        let (file, line) = match message.stack.first() {
            Some(frame) => (url(&frame.url), frame.line),
            None => ("<anonymous>", 0),
        };
        LOGGED.with(|logged| *logged.borrow_mut() = Some(parts));
        match message.kind {
            ConsoleKind::Error | ConsoleKind::Assert => {
                log!(
                    replayed,
                    Level::ERROR,
                    source.file = file,
                    source.line = line,
                    "{text}"
                )
            }
            ConsoleKind::Warning => {
                log!(
                    replayed,
                    Level::WARN,
                    source.file = file,
                    source.line = line,
                    "{text}"
                )
            }
            ConsoleKind::Debug | ConsoleKind::Profile | ConsoleKind::ProfileEnd => {
                log!(
                    replayed,
                    Level::DEBUG,
                    source.file = file,
                    source.line = line,
                    "{text}"
                )
            }
            _ => {
                log!(
                    replayed,
                    Level::INFO,
                    source.file = file,
                    source.line = line,
                    "{text}"
                )
            }
        }
        // Unless a layer took them, as none does when the event is filtered
        // out.
        take_logged_parts();
    }
}

/// A script's name, as V8 names one without a name in a stack trace.
fn url(url: &str) -> &str {
    if url.is_empty() { "<anonymous>" } else { url }
}

#[cfg(test)]
mod tests {
    use std::fmt;
    use std::sync::{Arc, Mutex};

    use tracing::field::{Field, Visit};
    use tracing::span::{Attributes, Id, Record};
    use tracing::{Event, Level, Metadata, Subscriber};

    use crate::{Part, Runtime};

    /// Keeps the level, target and fields of each event, as `name=value`, its
    /// message first.
    #[derive(Clone, Default)]
    struct Events(Arc<Mutex<Vec<Logged>>>);

    type Logged = (Level, &'static str, String);

    impl Subscriber for Events {
        fn enabled(&self, _: &Metadata<'_>) -> bool {
            true
        }
        fn new_span(&self, _: &Attributes<'_>) -> Id {
            Id::from_u64(1)
        }
        fn record(&self, _: &Id, _: &Record<'_>) {}
        fn record_follows_from(&self, _: &Id, _: &Id) {}
        fn event(&self, event: &Event<'_>) {
            struct Fields(Vec<String>);
            impl Visit for Fields {
                fn record_debug(&mut self, field: &Field, value: &dyn fmt::Debug) {
                    self.0.push(match field.name() {
                        "message" => format!("{value:?}"),
                        name => format!("{name}={value:?}"),
                    });
                }
            }
            let mut fields = Fields(Vec::new());
            event.record(&mut fields);
            let values = crate::take_logged_parts()
                .unwrap_or_default()
                .iter()
                .filter(|part| matches!(part, Part::Value(_)))
                .count();
            if values > 0 {
                fields.0.push(format!("values={values}"));
            }
            let metadata = event.metadata();
            let event = (*metadata.level(), metadata.target(), fields.0.join(" "));
            self.0.lock().unwrap().push(event);
        }
        fn enter(&self, _: &Id) {}
        fn exit(&self, _: &Id) {}
    }

    /// Scripts' calls to `console` log at their levels, with their
    /// locations, indented in groups, while a console is attached.
    #[test]
    fn logs_through_tracing() {
        let events = Events::default();
        tracing::subscriber::with_default(events.clone(), || {
            let mut runtime = Runtime::new();
            let context = runtime.new_context();
            runtime.attach_console();
            let script = "console.log('aaa', {x: 1});\n\
                          console.group('g'); console.warn('in'); console.groupEnd();\n\
                          console.error('out'); console.clear()";
            runtime.enter(&context, |cx| cx.eval(script)).unwrap();
        });
        let at = |line| format!("source.file=\"<anonymous>\" source.line={line}");
        assert_eq!(
            *events.0.lock().unwrap(),
            [
                (
                    Level::INFO,
                    "js",
                    format!("aaa {{x: 1}} {} values=1", at(1))
                ),
                (Level::INFO, "js", format!("g {}", at(2))),
                (Level::WARN, "js", format!("  in {}", at(2))),
                (Level::ERROR, "js", format!("out {}", at(3))),
                (
                    Level::INFO,
                    "js",
                    "Console was cleared console.clear=true".to_owned()
                ),
            ]
        );
    }

    /// Calls made while no console is attached log nothing until one
    /// attaches, which replays them, after an event announcing the replay;
    /// then calls log as they're made, until the last console detaches.
    #[test]
    fn replays_to_a_console_attaching() {
        let events = Events::default();
        tracing::subscriber::with_default(events.clone(), || {
            let mut runtime = Runtime::new();
            let context = runtime.new_context();
            let log = |runtime: &mut Runtime, text: &str| {
                let source = format!("console.log('{text}')");
                runtime.enter(&context, |cx| cx.eval(&source)).unwrap();
            };
            log(&mut runtime, "before");
            runtime.attach_console();
            log(&mut runtime, "attached");
            runtime.attach_console();
            runtime.detach_console();
            log(&mut runtime, "still attached");
            runtime.detach_console();
            log(&mut runtime, "detached");
        });
        let logged: Vec<_> = events
            .0
            .lock()
            .unwrap()
            .iter()
            .map(|(_, target, fields)| {
                (*target, fields.split(" source").next().unwrap().to_owned())
            })
            .collect();
        assert_eq!(
            logged,
            [
                (
                    "js::replay",
                    "Replaying the console console.replay=true".to_owned()
                ),
                ("js::replay", "before".to_owned()),
                ("js", "attached".to_owned()),
                ("js", "still attached".to_owned()),
            ]
        );
    }
}
