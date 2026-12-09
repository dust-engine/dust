//! The "Console" DevTools tab, modeled on Safari's: the messages logged through
//! `tracing` and `log`, a scope bar filtering them by severity, and a prompt
//! that runs JavaScript; and the console's socket, which runs the lines sent
//! to it.
//!
//! The [`ConsoleLayer`] broadcasts each message from whichever thread logged
//! it, to whoever listens then: the [`Console`], from when DevTools is made,
//! and the connections to the console's socket. The console keeps the last
//! [`MAX_ROWS`] rows; the game's own log on stderr has them all.
//!
//! The rest is in four parts:
//! - [`Console`]: the console's rows and the prompt's history, kept for as
//!   long as the app runs, whether or not the console's tab is shown.
//! - [`command`]: running a line, the same for the prompt and the socket: the
//!   UI thread awaits the Bevy thread, which runs it as JavaScript in dust_js's
//!   console context.
//! - [`ui`]: the view of the console, which exists only while its tab is
//!   shown: the list of rows, the filter and scope bar, and the prompt.
//! - [`remote`]: the socket and its connections, from when the app starts if
//!   `DUST_CONSOLE_SOCKET` is set, whether or not the view is shown.

mod command;
mod format;
mod inspect;
mod layer;
mod remote;
#[cfg(test)]
mod tests;
mod tree;
mod ui;

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::Arc;
use std::task::Poll;
use std::time::Duration;

use async_broadcast::{InactiveReceiver, Receiver, TryRecvError};
use bevy::platform::time::Instant;
use dust_js::{ObjectId, Part};
use dust_ui::BevyChannel;
use futures_util::StreamExt as _;
use gpui::{Context, EventEmitter, Task};
use tracing::Level;

pub use layer::ConsoleLayer;
pub use remote::serve_console_socket;
pub(crate) use ui::{ClearConsole, ConsoleView};

use inspect::{Inspection, Loadable, NodeKey};

/// Makes the `tracing` layer that copies log messages into the DevTools
/// console, and the [`ConsoleLog`] to listen to it with. Add the layer to the
/// global subscriber before anything logs, and pass the log to
/// [`overlay`](crate::overlay) and [`serve_console_socket`]:
///
/// ```ignore
/// let (console_layer, console_log) = dust_devtools::console_layer();
/// tracing_subscriber::registry()
///     .with(EnvFilter::new("info"))
///     .with(tracing_subscriber::fmt::layer())
///     .with(console_layer)
///     .init();
/// ```
///
/// The console gets the messages that pass the subscriber's filter: `tracing`
/// events, and `log` records, which the subscriber's `init` has turned into
/// `tracing` events.
pub fn console_layer() -> (ConsoleLayer, ConsoleLog) {
    let (mut sender, messages) = async_broadcast::broadcast(MAX_ROWS);
    // A receiver that falls behind, such as a connection to the socket that
    // stopped reading, loses the oldest messages, rather than the layer
    // waiting for it on whichever thread logged. The console keeps no more
    // than this anyway.
    sender.set_overflow(true);
    let startup = Instant::now();
    let layer = ConsoleLayer {
        messages: sender,
        startup,
    };
    let log = ConsoleLog {
        messages: messages.deactivate(),
        startup,
    };
    (layer, log)
}

/// What listens to the [`ConsoleLayer`]'s messages starts from this: the
/// [`Console`], and each connection to the console's socket. A message goes to
/// only the receivers active when it's logged.
#[derive(Clone)]
pub struct ConsoleLog {
    /// Inactive, so that it keeps no messages itself.
    messages: InactiveReceiver<ConsoleMessage>,
    /// When logging started; message times count from it.
    startup: Instant,
}

/// The most rows the console keeps, the oldest dropped first, and the most
/// messages a receiver falls behind by before it loses the oldest.
const MAX_ROWS: usize = 10_000;

/// `path` as the user meant it, made absolute: a relative path is from the
/// [`working_directory`].
fn user_path(path: PathBuf) -> PathBuf {
    let path = match working_directory() {
        Some(directory) => directory.join(path),
        None => path,
    };
    std::path::absolute(&path).unwrap_or(path)
}

/// The directory a relative path the user types is from: the one the game was
/// started from, or under `bazel run`, which runs the game in its runfiles, the
/// one `bazel run` was started in.
fn working_directory() -> Option<PathBuf> {
    match std::env::var_os("BUILD_WORKING_DIRECTORY") {
        Some(directory) => Some(directory.into()),
        None => std::env::current_dir().ok(),
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum MessageKind {
    /// A `tracing` event, or a `log` record, which the subscriber turns into
    /// one.
    Log(Level),
    /// A line submitted at the prompt.
    Command,
    /// A line's value.
    Output,
    /// What a line threw, or why it couldn't run.
    CommandError,
    /// A console attached, which replays the scripts' calls to `console`, as
    /// rows that replace the scripts' rows the console shows (`console.replay`
    /// field). Not shown itself.
    Replay,
    /// A log message that clears the rows before it (`console.clear`
    /// field).
    Clear,
}

#[derive(Clone)]
pub(crate) struct ConsoleMessage {
    kind: MessageKind,
    /// The formatted message, the submitted line, or the command's output.
    text: String,
    /// The event's fields other than `message`, in the order they were
    /// recorded.
    fields: Vec<Field>,
    /// The spans the event was logged in, outermost first.
    spans: Vec<SpanContext>,
    /// Where a log message was logged; `None` for commands and their output.
    source: Option<Source>,
    /// A script's message's text and values, which the console shows to be
    /// explored; or a line's value, or what it threw.
    values: Option<Arc<Vec<Part>>>,
    /// When the message arrived, since logging started.
    time: Duration,
}

/// A field of an event or span, such as `count = 3` in
/// `info!(count = 3, "…")`.
#[derive(Clone, PartialEq)]
struct Field {
    name: &'static str,
    /// The value as text. Strings are kept without quotes.
    value: String,
    kind: ValueKind,
}

/// The type a field's value was recorded as, which picks its color.
#[derive(Clone, Copy, PartialEq, Debug)]
enum ValueKind {
    Str,
    Number,
    Bool,
    /// An error, followed by its sources.
    Error,
    /// Any other value, formatted with `Debug`.
    Debug,
}

#[derive(Clone, PartialEq)]
struct SpanContext {
    name: &'static str,
    fields: Vec<Field>,
}

/// Where a log message was logged.
#[derive(Clone)]
struct Source {
    target: String,
    module_path: Option<String>,
    file: Option<String>,
    line: Option<u32>,
    /// Name of the thread that logged the message.
    thread: Option<String>,
}

impl ConsoleMessage {
    /// A command line, or what it printed. `startup` is when logging started.
    fn evaluation(kind: MessageKind, text: String, startup: Instant) -> Self {
        Self {
            kind,
            text,
            fields: Vec::new(),
            spans: Vec::new(),
            source: None,
            values: None,
            time: startup.elapsed(),
        }
    }

    /// Whether it's a script's call to `console`.
    fn is_script(&self) -> bool {
        self.source.as_ref().is_some_and(|source| {
            matches!(
                source.target.as_str(),
                dust_js::TARGET | dust_js::REPLAY_TARGET
            )
        })
    }

    /// Whether `self` repeats `previous`: the same content, logged from the
    /// same place. A repeat only increments the previous row's count, as in
    /// Safari.
    fn repeats(&self, previous: &Self) -> bool {
        let same_place = match (&self.source, &previous.source) {
            (Some(a), Some(b)) => a.target == b.target && a.file == b.file && a.line == b.line,
            (None, None) => true,
            _ => false,
        };
        same_place
            && self.kind == previous.kind
            && self.text == previous.text
            && self.fields == previous.fields
            && self.spans == previous.spans
            // Values are each explored on their own.
            && self.values == previous.values
    }

    /// Whether the text, a field value or the target contains `needle`,
    /// ignoring ASCII case.
    fn contains(&self, needle: &str) -> bool {
        let contains = |haystack: &str| {
            haystack
                .as_bytes()
                .windows(needle.len())
                .any(|window| window.eq_ignore_ascii_case(needle.as_bytes()))
        };
        contains(&self.text)
            || self.fields.iter().any(|field| contains(&field.value))
            || self
                .source
                .as_ref()
                .is_some_and(|source| contains(&source.target))
    }
}

/// A button of the scope bar. Picking scopes shows only their rows.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Scope {
    Evaluations,
    Errors,
    Warnings,
    Infos,
    Debugs,
    Traces,
}

impl Scope {
    const ALL: [Scope; 6] = [
        Scope::Evaluations,
        Scope::Errors,
        Scope::Warnings,
        Scope::Infos,
        Scope::Debugs,
        Scope::Traces,
    ];

    fn of(kind: MessageKind) -> Self {
        match kind {
            MessageKind::Log(Level::ERROR) => Scope::Errors,
            MessageKind::Log(Level::WARN) => Scope::Warnings,
            MessageKind::Log(Level::INFO) => Scope::Infos,
            MessageKind::Log(Level::DEBUG) => Scope::Debugs,
            MessageKind::Log(_) => Scope::Traces,
            MessageKind::Clear | MessageKind::Replay => Scope::Infos,
            MessageKind::Command | MessageKind::Output | MessageKind::CommandError => {
                Scope::Evaluations
            }
        }
    }

    /// The level of the log messages in the scope; `None` for evaluations.
    fn level(self) -> Option<Level> {
        match self {
            Scope::Evaluations => None,
            Scope::Errors => Some(Level::ERROR),
            Scope::Warnings => Some(Level::WARN),
            Scope::Infos => Some(Level::INFO),
            Scope::Debugs => Some(Level::DEBUG),
            Scope::Traces => Some(Level::TRACE),
        }
    }

    fn label(self) -> &'static str {
        match self {
            Scope::Evaluations => "Evaluations",
            Scope::Errors => "Errors",
            Scope::Warnings => "Warnings",
            Scope::Infos => "Infos",
            Scope::Debugs => "Debugs",
            Scope::Traces => "Traces",
        }
    }
}

/// A console attached to the game's scripts for as long as it's kept
/// (`dust_js::Runtime::attach_console`): the Console tab while it's shown, and each
/// connection to the console's socket.
pub(crate) struct Attachment(BevyChannel);

impl Attachment {
    /// `None` without a game, as in tests.
    pub(crate) fn new(cx: &mut gpui::App) -> Option<Attachment> {
        let bevy = cx.try_global::<BevyChannel>()?.clone();
        bevy.update(|world| dust_js::with_console(world, |runtime, _| runtime.attach_console()));
        Some(Attachment(bevy))
    }
}

impl Drop for Attachment {
    fn drop(&mut self) {
        self.0
            .update(|world| world.non_send_mut::<dust_js::Runtime>().detach_console());
    }
}

/// Emitted when a row's values show more or less of their trees, which
/// changes the row's height.
pub(crate) struct RowChanged(pub u64);

/// What the console has received, for as long as the app runs: the rows of
/// the messages logged and the lines run at the prompt, and the prompt's
/// history. Made with DevTools, it receives messages whether or not its tab
/// is shown. A [`ConsoleView`] shows it while the tab is, and observes it:
/// the console notifies when its rows change.
pub(crate) struct Console {
    transcript: Transcript,
    /// The log messages broadcast to the console. The console keeps its
    /// receiver, rather than the task, so that it can take the ones sent
    /// before a line it shows.
    messages: Receiver<ConsoleMessage>,
    /// When logging started.
    startup: Instant,
    /// Shows the messages logged as they arrive.
    _receive: Task<()>,
}

impl Console {
    /// A console of the messages logged to `log` from now on.
    pub(crate) fn new(log: &ConsoleLog, cx: &mut Context<Self>) -> Self {
        let messages = log.messages.activate_cloned();
        // Polls the console's receiver, which then wakes the task when more
        // messages arrive.
        let receive = cx.spawn(async move |console, cx| {
            std::future::poll_fn(|task| {
                let polled = console.update(cx, |console, cx| {
                    let mut changed = false;
                    let poll = loop {
                        // Skips past messages dropped while it was behind.
                        match console.messages.poll_next_unpin(task) {
                            Poll::Ready(Some(message)) => {
                                console.transcript.push(message);
                                changed = true;
                            }
                            Poll::Ready(None) => break Poll::Ready(()),
                            Poll::Pending => break Poll::Pending,
                        }
                    };
                    if changed {
                        cx.notify();
                    }
                    poll
                });
                // The console is gone.
                polled.unwrap_or(Poll::Ready(()))
            })
            .await
        });
        Console {
            transcript: Transcript::default(),
            messages,
            startup: log.startup,
            _receive: receive,
        }
    }

    /// Runs `line`, submitted at the prompt: adds it to the history, and shows
    /// it and its value, or what it threw. The result shows even if the view is
    /// gone by the time the line finishes.
    fn run(&mut self, line: String, cx: &mut Context<Self>) {
        self.transcript.remember(&line);
        let submitted =
            ConsoleMessage::evaluation(MessageKind::Command, line.clone(), self.startup);
        self.show(submitted, cx);
        cx.spawn(async move |console, cx| {
            let result = command::run(&line, cx).await;
            console
                .update(cx, |console, cx| {
                    let message = match result {
                        Ok(evaluation) => {
                            let kind = match evaluation.thrown {
                                true => MessageKind::CommandError,
                                false => MessageKind::Output,
                            };
                            let text = evaluation.text();
                            let mut message =
                                ConsoleMessage::evaluation(kind, text, console.startup);
                            message.values =
                                Some(Arc::new(vec![Part::Value(Box::new(evaluation.value))]));
                            message
                        }
                        Err(error) => ConsoleMessage::evaluation(
                            MessageKind::CommandError,
                            error,
                            console.startup,
                        ),
                    };
                    console.show(message, cx);
                })
                .ok();
        })
        .detach();
    }

    /// Shows `message`, after the log messages sent to the console before,
    /// such as those of the line before, so that rows keep the order things
    /// happened in.
    fn show(&mut self, message: ConsoleMessage, cx: &mut Context<Self>) {
        loop {
            match self.messages.try_recv() {
                Ok(message) => self.transcript.push(message),
                // Some were dropped while the console was behind; the rest
                // follow.
                Err(TryRecvError::Overflowed(_)) => {}
                Err(TryRecvError::Empty | TryRecvError::Closed) => break,
            }
        }
        self.transcript.push(message);
        cx.notify();
    }

    /// Clears the rows, and has the game let go of the values they showed.
    fn clear(&mut self, cx: &mut Context<Self>) {
        self.transcript.clear();
        if let Some(bevy) = cx.try_global::<BevyChannel>() {
            bevy.update(|world| world.non_send_mut::<dust_js::Runtime>().inspector().clear());
        }
        cx.notify();
    }

    /// Expands the node `key`, or collapses it if it's expanded. Expanding an
    /// object for the first time has the game list its children.
    fn toggle_node(&mut self, key: NodeKey, object: Option<ObjectId>, cx: &mut Context<Self>) {
        let inspection = &mut self.transcript.inspection;
        let serial = key.serial;
        if !inspection.expanded.remove(&key) {
            inspection.expanded.insert(key);
            if let Some(object) = object
                && !inspection.children.contains_key(&object)
            {
                inspection
                    .children
                    .insert(object.clone(), Loadable::Loading);
                let id = object.clone();
                self.load(
                    serial,
                    move |world| {
                        dust_js::with_console(world, |runtime, _| {
                            runtime.inspector().properties(&id)
                        })
                    },
                    move |console, result| {
                        let children = result
                            .map(|properties| Arc::new(inspect::children(&object, properties)));
                        console
                            .transcript
                            .inspection
                            .children
                            .insert(object, loaded(children));
                    },
                    cx,
                );
            }
        }
        cx.emit(RowChanged(serial));
        cx.notify();
    }

    /// Calls the getter of `owner`'s property `name`, as clicking its
    /// `(...)` does.
    fn invoke_getter(
        &mut self,
        serial: u64,
        owner: ObjectId,
        getter: ObjectId,
        name: String,
        cx: &mut Context<Self>,
    ) {
        let key = (owner.clone(), name);
        let getters = &mut self.transcript.inspection.getters;
        if getters.contains_key(&key) {
            return;
        }
        getters.insert(key.clone(), Loadable::Loading);
        self.load(
            serial,
            move |world| {
                dust_js::with_console(world, |runtime, _| {
                    runtime.inspector().invoke_getter(&owner, &getter)
                })
            },
            move |console, result| {
                console
                    .transcript
                    .inspection
                    .getters
                    .insert(key, loaded(result));
            },
            cx,
        );
        cx.emit(RowChanged(serial));
        cx.notify();
    }

    /// Runs `call` on the Bevy thread, then `done` with what it returned, if
    /// the console hasn't been cleared since, and has the row `serial` show
    /// it.
    fn load<T: Send + 'static>(
        &mut self,
        serial: u64,
        call: impl FnOnce(&mut bevy::ecs::world::World) -> Result<T, String> + Send + 'static,
        done: impl FnOnce(&mut Console, Result<T, String>) + 'static,
        cx: &mut Context<Self>,
    ) {
        let Some(bevy) = cx.try_global::<BevyChannel>().cloned() else {
            return;
        };
        let clears = self.transcript.clears;
        cx.spawn(async move |console, cx| {
            let result = bevy
                .run(call)
                .await
                .unwrap_or_else(|| Err("the game has exited".to_owned()));
            console
                .update(cx, |console, cx| {
                    if console.transcript.clears == clears {
                        done(console, result);
                        cx.emit(RowChanged(serial));
                        cx.notify();
                    }
                })
                .ok();
        })
        .detach();
    }
}

impl EventEmitter<RowChanged> for Console {}

fn loaded<T>(result: Result<T, String>) -> Loadable<T> {
    match result {
        Ok(value) => Loadable::Loaded(value),
        Err(error) => Loadable::Failed(error),
    }
}

/// The console's rows, and the prompt's history.
#[derive(Default)]
struct Transcript {
    /// Oldest first, which is also in the order of their `serial`s.
    rows: VecDeque<Row>,
    /// How many messages have been pushed, repeats included, which numbers
    /// the rows.
    pushed: u64,
    /// The scopes a message has arrived in, indexed by `Scope as usize`; kept
    /// when the console is cleared.
    received: [bool; Scope::ALL.len()],
    /// The lines submitted at the prompt, oldest first.
    history: Vec<String>,
    /// What the rows' values show of their trees.
    inspection: Inspection,
    /// How many times the console has been cleared, after which what the game
    /// returns for the values before is dropped.
    clears: u64,
}

struct Row {
    message: ConsoleMessage,
    /// How many times in a row the message arrived.
    count: u32,
    /// The number of the row's first message, counting from 1. Unique among
    /// rows, even those cleared: the view tracks the rows its list shows by
    /// it, and keys their elements with it.
    serial: u64,
}

impl Transcript {
    fn push(&mut self, message: ConsoleMessage) {
        match message.kind {
            // `console.clear()`, which has the game let go of the values
            // itself.
            MessageKind::Clear => self.clear(),
            MessageKind::Replay => {
                self.rows.retain(|row| !row.message.is_script());
                self.forget_values();
                return;
            }
            _ => {}
        }
        self.received[Scope::of(message.kind) as usize] = true;
        self.pushed += 1;
        if let Some(last) = self.rows.back_mut()
            && message.repeats(&last.message)
        {
            last.count += 1;
            return;
        }
        if self.rows.len() == MAX_ROWS {
            self.rows.pop_front();
        }
        self.rows.push_back(Row {
            message,
            count: 1,
            serial: self.pushed,
        });
    }

    /// Removes the rows, and forgets what their values showed.
    fn clear(&mut self) {
        self.rows.clear();
        self.forget_values();
    }

    /// Forgets what the rows' values showed, which the game has let go of,
    /// and drops what it returns for them from now on.
    fn forget_values(&mut self) {
        self.inspection = Inspection::default();
        self.clears += 1;
    }

    /// The row numbered `serial`, if the console still has it.
    fn row(&self, serial: u64) -> Option<&Row> {
        let index = self
            .rows
            .binary_search_by_key(&serial, |row| row.serial)
            .ok()?;
        Some(&self.rows[index])
    }

    /// Adds `line`, submitted at the prompt, to the history, unless it
    /// repeats the last line there.
    fn remember(&mut self, line: &str) {
        if self.history.last().map(String::as_str) != Some(line) {
            self.history.push(line.to_owned());
        }
    }
}

/// Whether the scope bar and the filter field let `message` through. `scopes`
/// are the scopes picked in the bar, indexed by `Scope as usize`, with none
/// picked letting every scope through ("All"); `filter` is the field's text,
/// trimmed.
fn shows(scopes: &[bool; Scope::ALL.len()], filter: &str, message: &ConsoleMessage) -> bool {
    let picked = !scopes.contains(&true) || scopes[Scope::of(message.kind) as usize];
    picked && (filter.is_empty() || message.contains(filter))
}

/// Recalling the prompt's earlier lines with ↑ and ↓, as in a shell.
#[derive(Default)]
struct Recall {
    /// While ↑ and ↓ browse the history: the index of the entry shown, and
    /// the line that was being typed before browsing started.
    browsing: Option<(usize, String)>,
}

impl Recall {
    /// The line to show at the prompt in place of `line`: the entry of
    /// `history` before (`older`) or after the one shown. Going past the
    /// newest entry brings back the line typed before browsing.
    fn browse(&mut self, history: &[String], line: String, older: bool) -> String {
        let shown = self
            .browsing
            .as_ref()
            .map_or(history.len(), |(index, _)| *index);
        let next = if older {
            shown.checked_sub(1)
        } else {
            Some(shown + 1)
        };
        match next {
            Some(next) if next < history.len() => {
                let typed = match self.browsing.take() {
                    Some((_, typed)) => typed,
                    None => line,
                };
                self.browsing = Some((next, typed));
                history[next].clone()
            }
            // Past the newest entry.
            Some(_) => self.browsing.take().map_or(line, |(_, typed)| typed),
            // Before the oldest.
            None => line,
        }
    }
}

/// Whether the subscriber's filter lets through messages at `level` from the
/// targets it has no directive for. The empty target matches only the
/// filter's default directive, such as the `debug` of `RUST_LOG=debug`.
///
/// Not the filter's maximum level (`LevelFilter::current()`): that includes
/// directives for single targets, such as `RUST_LOG=dust_pbr=debug`.
fn filter_default_allows(level: Level) -> bool {
    // `enabled!` needs the level as a constant.
    match level {
        Level::ERROR => tracing::enabled!(target: "", Level::ERROR),
        Level::WARN => tracing::enabled!(target: "", Level::WARN),
        Level::INFO => tracing::enabled!(target: "", Level::INFO),
        Level::DEBUG => tracing::enabled!(target: "", Level::DEBUG),
        _ => tracing::enabled!(target: "", Level::TRACE),
    }
}
