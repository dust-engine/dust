//! A runtime's [`Inspector`]: V8's inspector of the runtime's contexts.
//!
//! While a console is attached, as when a browser's DevTools are open, the
//! inspector holds a DevTools protocol session. Through it, V8 reports the
//! calls to its own `console`, and the console evaluates lines and explores
//! the values they show.
//!
//! As in a browser, V8 keeps the last 1000 calls to `console` in the contexts
//! it inspects, with their values, whether or not a console is attached. The
//! session reports those first, then each new call, as a [`ConsoleMessage`] to
//! the inspector's console handler, with its values as [`RemoteObject`]s. The
//! session keeps alive the values it reports, and those of the lines the
//! console evaluates, until the console is cleared ([`Inspector::clear`]) or
//! detached.

mod format;
mod protocol;

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use serde::de::DeserializeOwned;
use serde_json::{Value as Json, json};
use v8::inspector::{
    Channel, ChannelImpl, StringBuffer, StringView, V8Inspector, V8InspectorClient,
    V8InspectorClientImpl, V8InspectorClientTrustLevel, V8InspectorSession,
};

use crate::Context;
pub use format::{Part, Style, Styled};
pub use protocol::{
    EntryPreview, InternalProperty, ObjectId, ObjectPreview, PrivateProperty, Properties,
    PropertyDescriptor, PropertyPreview, RemoteObject, ValueType,
};

/// A call to one of `console`'s methods.
#[derive(Clone, Debug, PartialEq)]
pub struct ConsoleMessage {
    pub kind: ConsoleKind,
    /// The arguments, as a browser's console shows them
    /// ([`Part`]s). A table's data, then its grid. V8 makes the text of
    /// `count`, `timeEnd`, `timeLog` and `assert`, such as `default: 2`.
    /// Empty for `clear` and `groupEnd`.
    pub parts: Vec<Part>,
    /// The parts as text, each value as its preview.
    pub text: String,
    /// The calls the call was made in, innermost first: its location first.
    pub stack: Vec<StackFrame>,
    /// Whether it was made before the console attached, which V8 kept, and
    /// reports as the console attaches.
    pub replayed: bool,
}

/// Which method of `console` was called, as the DevTools protocol tells them
/// apart; the methods it doesn't, such as `timeLog`, are [`Log`].
///
/// [`Log`]: ConsoleKind::Log
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConsoleKind {
    Log,
    Debug,
    Info,
    Error,
    Warning,
    Dir,
    DirXml,
    Table,
    Trace,
    Clear,
    StartGroup,
    StartGroupCollapsed,
    EndGroup,
    Assert,
    Profile,
    ProfileEnd,
    Count,
    TimeEnd,
}

/// A call on the stack of a [`ConsoleMessage`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StackFrame {
    /// Empty for code outside any function.
    pub function: String,
    /// The script's name; empty for a script run without one, as a console's
    /// lines are.
    pub url: String,
    /// From 1.
    pub line: u32,
    /// From 1.
    pub column: u32,
}

/// What a line a console evaluates finished with ([`Inspector::evaluate`]),
/// or a getter it calls ([`Inspector::invoke_getter`]).
#[derive(Clone, Debug, PartialEq)]
pub struct Evaluation {
    /// Its value, or what it threw.
    pub value: RemoteObject,
    pub thrown: bool,
}

impl Evaluation {
    /// The value as text: a string as itself, an object as its preview; or
    /// what was thrown, an error with its stack.
    pub fn text(&self) -> String {
        self.value.preview(false).text()
    }
}

/// A runtime's inspector ([`Runtime::inspector`](crate::Runtime::inspector)).
/// While a console is attached, it reports the calls to `console` in the
/// contexts it inspects to its console handler, and evaluates the console's
/// lines and explores the values they show.
pub struct Inspector<'r> {
    pub(crate) state: &'r mut InspectorState,
    pub(crate) isolate: &'r mut v8::OwnedIsolate,
}

/// A context an [`Inspector`] inspects, by which a console evaluates lines in
/// it.
pub struct InspectedContext {
    /// The name the inspector knows it by, unique in the runtime.
    name: String,
}

impl Inspector<'_> {
    /// Has `handler` receive the calls to `console`'s methods in the contexts
    /// the inspector inspects, from now on, while a console is attached. It
    /// replaces the handler before; with none, as at first, they go nowhere.
    ///
    /// `handler` can't use the runtime: a call that it makes to `console`
    /// doesn't reach it.
    pub fn set_console_handler(&mut self, handler: impl FnMut(ConsoleMessage) + 'static) {
        *self.state.shared.handler.borrow_mut() = Some(Box::new(handler));
    }

    /// Inspects `context`, so that V8 keeps its calls to `console` and
    /// reports them to an attached console, which can evaluate lines in it.
    /// Inspect a context once.
    ///
    /// Panics if another runtime made `context`.
    pub fn inspect(&mut self, context: &Context) -> InspectedContext {
        v8::scope!(let scope, &mut *self.isolate);
        let context = v8::Local::new(scope, &context.context);
        self.state.next_context += 1;
        let name = self.state.next_context.to_string();
        self.state.inspector.context_created(
            context,
            CONTEXT_GROUP,
            StringView::from(name.as_bytes()),
            StringView::empty(),
        );
        InspectedContext { name }
    }

    /// Attaches a console, as opening a browser's DevTools does, unless one is
    /// attached already. Reports to the handler the calls to `console` that V8
    /// kept (the last 1000 since the console was last cleared) as `replayed`,
    /// then each call as it's made, until the console detaches. The values
    /// reported, and those of the lines the console evaluates, stay alive
    /// until the console is cleared or detaches.
    pub fn attach(&mut self) {
        if self.state.session.is_some() {
            return;
        }
        let shared = self.state.shared.clone();
        self.state.session = Some(self.state.inspector.connect(
            CONTEXT_GROUP,
            Channel::new(Box::new(Frontend { shared })),
            StringView::empty(),
            V8InspectorClientTrustLevel::FullyTrusted,
        ));
        // V8 reports the contexts, then the calls it kept, before it
        // responds, the calls without previews of their values.
        *self.state.shared.replayed.borrow_mut() = Some(Vec::new());
        let enabled = self.send::<Json>("Runtime.enable", json!({}));
        let replayed = self.state.shared.replayed.take().unwrap_or_default();
        enabled.expect("Runtime.enable doesn't fail");
        for mut call in replayed {
            for arg in &mut call.args {
                let Some(id) = arg.object_id.clone().filter(|_| arg.preview.is_none()) else {
                    continue;
                };
                let params = json!({
                    "objectId": id.0,
                    "functionDeclaration": "function () { return this; }",
                    "objectGroup": OBJECT_GROUP,
                    "generatePreview": true,
                });
                if let Ok(previewed) =
                    self.send::<protocol::Evaluated>("Runtime.callFunctionOn", params)
                {
                    *arg = previewed.result;
                }
            }
            self.state.shared.report(console_message(call, true));
        }
    }

    /// Detaches the console, if one is attached, releasing the values it kept
    /// alive. V8 keeps the calls to `console` for the next console.
    pub fn detach(&mut self) {
        self.state.session = None;
        self.state.shared.contexts.borrow_mut().clear();
        self.state.shared.responses.borrow_mut().clear();
    }

    /// Runs `source` in `context` as a browser's console runs a line: it can
    /// declare again what a line before declared with `let`, `const` or
    /// `class`, and `await` promises; the inspector's functions, such as
    /// `$_`, the value before, and `keys(object)`, are available to it. The
    /// promise jobs it queues run before this returns.
    ///
    /// Its value, or what it threw, is kept alive until the console is
    /// cleared, for the console to explore. Fails if no console is attached,
    /// or if the line awaits a promise that doesn't settle while the jobs run.
    pub fn evaluate(
        &mut self,
        context: &InspectedContext,
        source: &str,
    ) -> Result<Evaluation, String> {
        let contexts = self.state.shared.contexts.borrow();
        let Some(context) = contexts.get(&context.name).cloned() else {
            return Err("no console is attached, or the context is gone".to_owned());
        };
        drop(contexts);
        let params = json!({
            "expression": source,
            "uniqueContextId": context,
            // As Chrome's console: a line can declare again what one before
            // declared with `let` or `const`, and `await`.
            "replMode": true,
            "includeCommandLineAPI": true,
            "objectGroup": OBJECT_GROUP,
            "generatePreview": true,
        });
        let evaluated: protocol::Evaluated = self.send("Runtime.evaluate", params)?;
        Ok(evaluation(evaluated))
    }

    /// The properties of the object `object` identifies, as a console shows
    /// it expanded: its own, the accessors it inherits, which it doesn't
    /// call, and its internal and private ones. Reading them may run host
    /// objects' accessors and interceptors. Their values are kept alive until
    /// the console is cleared.
    ///
    /// Fails if the console has been cleared or detached since the object was
    /// shown.
    pub fn properties(&mut self, object: &ObjectId) -> Result<Properties, String> {
        let own: protocol::GetProperties = self.send(
            "Runtime.getProperties",
            json!({"objectId": object.0, "ownProperties": true, "generatePreview": true}),
        )?;
        // As Chrome, also the accessors it inherits, which a host object's
        // properties are.
        let inherited: protocol::GetProperties = self.send(
            "Runtime.getProperties",
            json!({
                "objectId": object.0,
                "ownProperties": false,
                "accessorPropertiesOnly": true,
                "generatePreview": true,
            }),
        )?;
        let mut properties = own.result;
        for property in inherited.result {
            if !property.is_own
                && property.name != "__proto__"
                && !properties.iter().any(|own| own.name == property.name)
            {
                properties.push(property);
            }
        }
        Ok(Properties {
            properties,
            internal: own.internal_properties,
            private: own.private_properties,
        })
    }

    /// Calls `getter`, an accessor's getter that [`Inspector::properties`]
    /// listed, on `object`, as a console does when its `(...)` is clicked.
    /// Its value is kept alive until the console is cleared.
    pub fn invoke_getter(
        &mut self,
        object: &ObjectId,
        getter: &ObjectId,
    ) -> Result<Evaluation, String> {
        let params = json!({
            "objectId": object.0,
            "functionDeclaration": "function (getter) { return Reflect.apply(getter, this, []); }",
            "arguments": [{"objectId": getter.0}],
            "objectGroup": OBJECT_GROUP,
            "generatePreview": true,
        });
        let evaluated: protocol::Evaluated = self.send("Runtime.callFunctionOn", params)?;
        Ok(evaluation(evaluated))
    }

    /// Releases the values kept alive for the console, as clearing a
    /// browser's console does: those given to `console`, and those of the
    /// lines it evaluated and the properties it explored. Also resets
    /// `console.count`'s counts and drops the calls V8 kept, as
    /// `console.clear()` does. Does nothing if no console is attached.
    pub fn clear(&mut self) {
        if self.state.session.is_some() {
            self.send::<Json>("Runtime.discardConsoleEntries", json!({}))
                .expect("Runtime.discardConsoleEntries doesn't fail");
        }
    }

    /// Makes the protocol's call `method` with `params`, and returns its
    /// result, or the error the inspector responds with.
    ///
    /// Runs the queued microtasks before reading the response, as an
    /// evaluation in REPL mode awaits its value and responds only once they've
    /// run. A call that hasn't responded by then, such as a line awaiting a
    /// promise that never settles, fails.
    fn send<T: DeserializeOwned>(&mut self, method: &str, params: Json) -> Result<T, String> {
        let Some(session) = &self.state.session else {
            return Err("no console is attached".to_owned());
        };
        self.state.next_id += 1;
        let id = self.state.next_id;
        let message = json!({"id": id, "method": method, "params": params}).to_string();
        session.dispatch_protocol_message(StringView::from(message.as_bytes()));
        self.isolate.perform_microtask_checkpoint();
        let Some(response) = self.state.shared.responses.borrow_mut().remove(&id) else {
            return Err(format!(
                "{method} didn't finish, as it awaits a promise that hasn't settled"
            ));
        };
        let mut response: Json =
            serde_json::from_str(&response).map_err(|error| error.to_string())?;
        if let Some(error) = response.get("error") {
            return Err(error["message"]
                .as_str()
                .unwrap_or("the call failed")
                .to_owned());
        }
        serde_json::from_value(response["result"].take()).map_err(|error| error.to_string())
    }
}

/// A runtime's [`Inspector`], which [`Runtime`](crate::Runtime) keeps: V8's
/// inspector of its contexts, and its session while a console is attached.
pub(crate) struct InspectorState {
    // Dropped before the inspector that made it.
    session: Option<V8InspectorSession>,
    inspector: V8Inspector,
    shared: Rc<Shared>,
    /// The id of the protocol's next call.
    next_id: i32,
    /// The number the next context inspected is named by.
    next_context: u64,
}

impl InspectorState {
    pub(crate) fn new(isolate: &mut v8::Isolate) -> InspectorState {
        InspectorState {
            session: None,
            inspector: V8Inspector::create(isolate, V8InspectorClient::new(Box::new(Client))),
            shared: Rc::default(),
            next_id: 0,
            next_context: 0,
        }
    }
}

/// What the session reports console calls to.
type Handler = Box<dyn FnMut(ConsoleMessage)>;

/// What the inspector and the session's channel share: the handler, and what
/// the session sent that the protocol's calls use.
#[derive(Default)]
struct Shared {
    handler: RefCell<Option<Handler>>,
    /// The responses to the calls, by their ids, until the calls take them.
    responses: RefCell<HashMap<i32, String>>,
    /// The `uniqueId`s of the contexts the session reported, by their names,
    /// by which the protocol evaluates lines in them.
    contexts: RefCell<HashMap<String, String>>,
    /// While the console attaches, the calls V8 kept from before, which it
    /// reports without previews of their values.
    replayed: RefCell<Option<Vec<protocol::ConsoleApiCalled>>>,
}

impl Shared {
    fn report(&self, message: ConsoleMessage) {
        // A handler that logs to a console that runs a script, which logs,
        // doesn't get its own messages.
        if let Ok(mut handler) = self.handler.try_borrow_mut()
            && let Some(handler) = handler.as_mut()
        {
            handler(message);
        }
    }
}

/// The context group of all a runtime's contexts.
const CONTEXT_GROUP: i32 = 1;

/// The object group the inspector keeps the console's values in.
const OBJECT_GROUP: &str = "console";

fn evaluation(evaluated: protocol::Evaluated) -> Evaluation {
    match evaluated.exception_details {
        Some(details) => Evaluation {
            value: details.exception.unwrap_or(evaluated.result),
            thrown: true,
        },
        None => Evaluation {
            value: evaluated.result,
            thrown: false,
        },
    }
}

/// The inspector's client, which needs nothing more than V8's defaults.
struct Client;

impl V8InspectorClientImpl for Client {}

/// The session's channel, which V8 sends the protocol's messages to.
struct Frontend {
    shared: Rc<Shared>,
}

impl ChannelImpl for Frontend {
    fn send_response(&self, id: i32, message: v8::UniquePtr<StringBuffer>) {
        if let Some(message) = message.as_ref() {
            let message = string(message.string());
            self.shared.responses.borrow_mut().insert(id, message);
        }
    }

    fn send_notification(&self, message: v8::UniquePtr<StringBuffer>) {
        let Some(message) = message.as_ref() else {
            return;
        };
        #[derive(serde::Deserialize)]
        struct Notification {
            method: String,
            params: Json,
        }
        let Ok(notification) = serde_json::from_str::<Notification>(&string(message.string()))
        else {
            return;
        };
        match notification.method.as_str() {
            "Runtime.consoleAPICalled" => {
                let Ok(params) = serde_json::from_value(notification.params) else {
                    return;
                };
                match self.shared.replayed.borrow_mut().as_mut() {
                    Some(replayed) => replayed.push(params),
                    None => self.shared.report(console_message(params, false)),
                }
            }
            "Runtime.executionContextCreated" => {
                if let Ok(created) =
                    serde_json::from_value::<protocol::ExecutionContextCreated>(notification.params)
                {
                    let context = created.context;
                    (self.shared.contexts.borrow_mut()).insert(context.name, context.unique_id);
                }
            }
            _ => {}
        }
    }

    fn flush_protocol_notifications(&self) {}
}

fn string(view: StringView) -> String {
    match (view.characters8(), view.characters16()) {
        // Latin-1.
        (Some(bytes), _) => bytes.iter().map(|&byte| char::from(byte)).collect(),
        (_, Some(units)) => String::from_utf16_lossy(units),
        _ => String::new(),
    }
}

fn console_message(params: protocol::ConsoleApiCalled, replayed: bool) -> ConsoleMessage {
    let kind = match params.ty.as_str() {
        "debug" => ConsoleKind::Debug,
        "info" => ConsoleKind::Info,
        "error" => ConsoleKind::Error,
        "warning" => ConsoleKind::Warning,
        "dir" => ConsoleKind::Dir,
        "dirxml" => ConsoleKind::DirXml,
        "table" => ConsoleKind::Table,
        "trace" => ConsoleKind::Trace,
        "clear" => ConsoleKind::Clear,
        "startGroup" => ConsoleKind::StartGroup,
        "startGroupCollapsed" => ConsoleKind::StartGroupCollapsed,
        "endGroup" => ConsoleKind::EndGroup,
        "assert" => ConsoleKind::Assert,
        "profile" => ConsoleKind::Profile,
        "profileEnd" => ConsoleKind::ProfileEnd,
        "count" => ConsoleKind::Count,
        "timeEnd" => ConsoleKind::TimeEnd,
        _ => ConsoleKind::Log,
    };
    let parts = match kind {
        // V8 passes the name of the method, as Chrome doesn't show it.
        ConsoleKind::Clear | ConsoleKind::EndGroup => Vec::new(),
        ConsoleKind::Table => match params.args.first().and_then(format::table) {
            Some(grid) => vec![
                Part::Value(Box::new(params.args[0].clone())),
                Part::Text(format!("\n{grid}")),
            ],
            None => format::parts(&params.args),
        },
        _ => format::parts(&params.args),
    };
    let text = parts.iter().map(Part::text).collect();
    let stack = params
        .stack_trace
        .map(|stack| stack.call_frames)
        .unwrap_or_default()
        .into_iter()
        .map(|frame| StackFrame {
            function: frame.function_name,
            url: frame.url,
            line: frame.line_number + 1,
            column: frame.column_number + 1,
        })
        .collect();
    ConsoleMessage {
        kind,
        parts,
        text,
        stack,
        replayed,
    }
}
