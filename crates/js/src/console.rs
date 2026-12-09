//! Scripts' calls to `console`, logged through `tracing` with the target
//! `js`, so that they show in the game's log and its DevTools console.
//!
//! Each event has the script's location as the fields `source.file` and
//! `source.line`, and `console.clear()` logs an event with the field
//! `console.clear`, which DevTools' console takes to clear its rows.

use dust_v8::{ConsoleKind, ConsoleMessage};
use tracing::{Level, event};

/// Logs a runtime's console messages.
#[derive(Default)]
pub(crate) struct Logger {
    /// How many groups (`console.group`) the messages are in, which indents
    /// them.
    depth: usize,
}

impl Logger {
    pub(crate) fn into_handler(mut self) -> impl FnMut(ConsoleMessage) + 'static {
        move |message| self.log(message)
    }

    fn log(&mut self, message: ConsoleMessage) {
        let mut text = message.text;
        match message.kind {
            ConsoleKind::EndGroup => {
                self.depth = self.depth.saturating_sub(1);
                return;
            }
            ConsoleKind::Clear => {
                self.depth = 0;
                event!(target: "js", Level::INFO, console.clear = true, "Console was cleared");
                return;
            }
            ConsoleKind::Trace => {
                if text.is_empty() {
                    text.push_str("console.trace");
                }
                for frame in &message.stack {
                    let function = match frame.function.as_str() {
                        "" => "<anonymous>",
                        function => function,
                    };
                    text.push_str(&format!(
                        "\n    at {function} ({}:{}:{})",
                        url(&frame.url),
                        frame.line,
                        frame.column
                    ));
                }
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
        match message.kind {
            ConsoleKind::Error | ConsoleKind::Assert => {
                event!(target: "js", Level::ERROR, source.file = file, source.line = line, "{text}")
            }
            ConsoleKind::Warning => {
                event!(target: "js", Level::WARN, source.file = file, source.line = line, "{text}")
            }
            ConsoleKind::Debug | ConsoleKind::Profile | ConsoleKind::ProfileEnd => {
                event!(target: "js", Level::DEBUG, source.file = file, source.line = line, "{text}")
            }
            _ => {
                event!(target: "js", Level::INFO, source.file = file, source.line = line, "{text}")
            }
        }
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

    use crate::Runtime;

    /// Keeps the level and fields of each event, as `name=value`, its
    /// message first.
    #[derive(Clone, Default)]
    struct Events(Arc<Mutex<Vec<(Level, String)>>>);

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
            assert_eq!(event.metadata().target(), "js");
            let mut fields = Fields(Vec::new());
            event.record(&mut fields);
            let level = *event.metadata().level();
            self.0.lock().unwrap().push((level, fields.0.join(" ")));
        }
        fn enter(&self, _: &Id) {}
        fn exit(&self, _: &Id) {}
    }

    /// Scripts' calls to `console` log at their levels, with their
    /// locations, indented in groups.
    #[test]
    fn logs_through_tracing() {
        let events = Events::default();
        tracing::subscriber::with_default(events.clone(), || {
            let mut runtime = Runtime::new();
            let context = runtime.new_context();
            let script = "console.log('aaa', {x: 1});\n\
                          console.group('g'); console.warn('in'); console.groupEnd();\n\
                          console.error('out'); console.clear()";
            runtime.enter(&context, |cx| cx.eval(script)).unwrap();
        });
        let at = |line| format!("source.file=\"<anonymous>\" source.line={line}");
        assert_eq!(
            *events.0.lock().unwrap(),
            [
                (Level::INFO, format!("aaa {{x: 1}} {}", at(1))),
                (Level::INFO, format!("g {}", at(2))),
                (Level::WARN, format!("  in {}", at(2))),
                (Level::ERROR, format!("out {}", at(3))),
                (
                    Level::INFO,
                    "Console was cleared console.clear=true".to_owned()
                ),
            ]
        );
    }
}
