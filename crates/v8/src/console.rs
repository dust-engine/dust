//! `console`: V8's own, as in a browser, whose calls V8's inspector reports
//! to a session of the DevTools protocol, as `Runtime.consoleAPICalled`
//! events. The session turns each into a [`ConsoleMessage`], formatted as a
//! browser's console shows it, for the runtime's console handler
//! ([`Runtime::set_console_handler`](crate::Runtime::set_console_handler)).

use std::cell::RefCell;
use std::fmt::Write as _;
use std::rc::Rc;

use serde_json::Value as Json;
use v8::inspector::{
    Channel, ChannelImpl, StringBuffer, StringView, V8Inspector, V8InspectorClient,
    V8InspectorClientImpl, V8InspectorClientTrustLevel, V8InspectorSession,
};

/// A call to one of `console`'s methods.
#[derive(Clone, Debug, PartialEq)]
pub struct ConsoleMessage {
    pub kind: ConsoleKind,
    /// The arguments as a browser's console shows them: strings as
    /// themselves, other values as previews, such as `{x: 1, y: 2}`, after
    /// the substitutions (`%s`, `%d`, `%i`, `%f`, `%o`, `%O`, `%c`) of a
    /// first argument that's a string. A table's rows, after a line of its
    /// own. V8 makes the text of `count`, `timeEnd`, `timeLog` and `assert`,
    /// such as `default: 2`.
    pub text: String,
    /// The calls the call was made in, innermost first: its location first.
    pub stack: Vec<StackFrame>,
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
    /// The script's name; empty for a script run without one, as
    /// [`Scope::eval`](crate::Scope::eval) runs them.
    pub url: String,
    /// From 1.
    pub line: u32,
    /// From 1.
    pub column: u32,
}

/// Receives the runtime's console messages.
pub(crate) type Handler = Rc<RefCell<Option<Box<dyn FnMut(ConsoleMessage)>>>>;

/// The inspector of a runtime's contexts, and its session, which reports
/// their console calls to the runtime's handler.
pub(crate) struct Inspector {
    // Dropped before the inspector that made it.
    session: V8InspectorSession,
    inspector: V8Inspector,
}

/// The context group of all a runtime's contexts.
const CONTEXT_GROUP: i32 = 1;

impl Inspector {
    pub(crate) fn new(isolate: &mut v8::Isolate, handler: Handler) -> Inspector {
        let inspector = V8Inspector::create(isolate, V8InspectorClient::new(Box::new(Client)));
        let session = inspector.connect(
            CONTEXT_GROUP,
            Channel::new(Box::new(Session { handler })),
            StringView::empty(),
            V8InspectorClientTrustLevel::FullyTrusted,
        );
        session.dispatch_protocol_message(StringView::from(
            br#"{"id":1,"method":"Runtime.enable"}"#.as_slice(),
        ));
        Inspector { session, inspector }
    }

    /// Has `console` in `context` report its calls.
    pub(crate) fn context_created(&self, context: v8::Local<v8::Context>) {
        self.inspector.context_created(
            context,
            CONTEXT_GROUP,
            StringView::empty(),
            StringView::empty(),
        );
    }

    /// Lets go of the values of the console calls reported so far, which the
    /// inspector otherwise keeps, up to its 1000 latest calls': those the
    /// calls were given, kept for the session to inspect, and the calls
    /// themselves, kept for a session that connects later.
    pub(crate) fn discard_messages(&self) {
        self.session
            .release_object_group(StringView::from(b"console".as_slice()));
        self.session.dispatch_protocol_message(StringView::from(
            br#"{"id":2,"method":"Runtime.discardConsoleEntries"}"#.as_slice(),
        ));
    }
}

/// The inspector's client, which needs nothing more than V8's defaults.
struct Client;

impl V8InspectorClientImpl for Client {}

/// The session's channel, which V8 sends the protocol's messages to.
struct Session {
    handler: Handler,
}

impl ChannelImpl for Session {
    fn send_response(&self, _: i32, _: v8::UniquePtr<StringBuffer>) {}

    fn send_notification(&self, message: v8::UniquePtr<StringBuffer>) {
        let Some(message) = message.as_ref() else {
            return;
        };
        let message = string(message.string());
        let Ok(notification) = serde_json::from_str::<Json>(&message) else {
            return;
        };
        if notification["method"] != "Runtime.consoleAPICalled" {
            return;
        }
        let message = console_message(&notification["params"]);
        // A handler that logs to a console that runs a script, which logs,
        // doesn't get its own messages.
        if let Ok(mut handler) = self.handler.try_borrow_mut()
            && let Some(handler) = handler.as_mut()
        {
            handler(message);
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

/// The message of a `Runtime.consoleAPICalled` event's `params`.
fn console_message(params: &Json) -> ConsoleMessage {
    let kind = match params["type"].as_str().unwrap_or_default() {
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
    let args = params["args"].as_array().map_or(&[][..], Vec::as_slice);
    let text = match kind {
        // V8 passes the name of the method, as Chrome doesn't show it.
        ConsoleKind::Clear | ConsoleKind::EndGroup => String::new(),
        ConsoleKind::Table => table(args),
        _ => format_args(args),
    };
    let stack = params["stackTrace"]["callFrames"]
        .as_array()
        .map_or(&[][..], Vec::as_slice)
        .iter()
        .map(|frame| StackFrame {
            function: frame["functionName"]
                .as_str()
                .unwrap_or_default()
                .to_owned(),
            url: frame["url"].as_str().unwrap_or_default().to_owned(),
            line: number(&frame["lineNumber"]) + 1,
            column: number(&frame["columnNumber"]) + 1,
        })
        .collect();
    ConsoleMessage { kind, text, stack }
}

fn number(value: &Json) -> u32 {
    value
        .as_u64()
        .unwrap_or_default()
        .try_into()
        .unwrap_or(u32::MAX)
}

/// The arguments of a call, separated by spaces, after the substitutions of a
/// first argument that's a string, as a browser's console formats them.
fn format_args(args: &[Json]) -> String {
    let mut pieces = Vec::new();
    let mut rest = args;
    if let Some((first, after)) = args.split_first()
        && let Some(format) = first["value"]
            .as_str()
            .filter(|_| first["type"] == "string")
    {
        rest = after;
        let mut text = String::new();
        let mut chars = format.chars().peekable();
        while let Some(char) = chars.next() {
            if char != '%' {
                text.push(char);
                continue;
            }
            let Some(&specifier) = chars.peek() else {
                text.push('%');
                break;
            };
            if specifier == '%' {
                chars.next();
                text.push('%');
                continue;
            }
            if !"sdifoOc".contains(specifier) {
                text.push('%');
                continue;
            }
            chars.next();
            // A specifier without its argument stays as it is.
            let Some((arg, after)) = rest.split_first() else {
                text.push('%');
                text.push(specifier);
                continue;
            };
            rest = after;
            match specifier {
                's' if arg["type"] == "string" => text.push_str(arg["value"].as_str().unwrap()),
                'd' | 'i' => text.push_str(&integer(arg)),
                'f' => text.push_str(&float(arg)),
                // Styles, which the console doesn't show.
                'c' => {}
                _ => text.push_str(&value(arg)),
            }
        }
        pieces.push(text);
    }
    for arg in rest {
        pieces.push(
            match arg["value"].as_str().filter(|_| arg["type"] == "string") {
                Some(string) => string.to_owned(),
                None => value(arg),
            },
        );
    }
    pieces.join(" ")
}

/// `%d` and `%i`: a number's integer part, `NaN` for other values.
fn integer(arg: &Json) -> String {
    match arg["value"].as_f64().filter(|_| arg["type"] == "number") {
        Some(number) => format!("{}", number.trunc()),
        None if arg["type"] == "bigint" => arg["description"].as_str().unwrap_or("NaN").to_owned(),
        None => "NaN".to_owned(),
    }
}

/// `%f`: a number, `NaN` for other values.
fn float(arg: &Json) -> String {
    if arg["type"] == "number" {
        value(arg)
    } else {
        "NaN".to_owned()
    }
}

/// A `Runtime.RemoteObject` as a browser's console shows it, inline: a string
/// in quotes, an object as its preview.
fn value(object: &Json) -> String {
    let description = object["description"].as_str();
    match object["type"].as_str().unwrap_or_default() {
        "undefined" => "undefined".to_owned(),
        "string" => quoted(object["value"].as_str().unwrap_or_default()),
        "number" | "boolean" | "bigint" | "symbol" => description
            .map(str::to_owned)
            .or_else(|| object["unserializableValue"].as_str().map(str::to_owned))
            .unwrap_or_else(|| object["value"].to_string()),
        "function" => function(description.unwrap_or_default()),
        _ if object["subtype"] == "null" => "null".to_owned(),
        // With its stack.
        _ if object["subtype"] == "error" => description.unwrap_or("Error").to_owned(),
        _ => match object.get("preview") {
            Some(preview) => preview_text(preview),
            None => description.unwrap_or("Object").to_owned(),
        },
    }
}

/// A function as Chrome shows it inline: `ƒ` and the first line of its
/// source.
fn function(source: &str) -> String {
    let line = source.lines().next().unwrap_or_default();
    let line = line.strip_prefix("function").unwrap_or(line).trim();
    format!("ƒ {line}")
}

fn quoted(string: &str) -> String {
    format!("'{}'", string.replace('\\', "\\\\").replace('\'', "\\'"))
}

/// An `ObjectPreview`: `{x: 1}`, `(2) [1, 2]`, `Point {x: 1}`,
/// `Map(1) {'a' => 1}`.
fn preview_text(preview: &Json) -> String {
    let description = preview["description"].as_str().unwrap_or("Object");
    let overflow = preview["overflow"].as_bool().unwrap_or(false);
    let mut items = Vec::new();
    if let Some(entries) = preview["entries"].as_array() {
        for entry in entries {
            let value = preview_text(&entry["value"]);
            items.push(match entry.get("key") {
                Some(key) => format!("{} => {value}", preview_text(key)),
                None => value,
            });
        }
    }
    // A preview of a primitive, as an entry's key or value is.
    if preview["type"] != "object" && preview["type"] != "function" {
        return match (preview["type"].as_str(), description) {
            (Some("string"), string) => quoted(string),
            (_, description) => description.to_owned(),
        };
    }
    let array = preview["subtype"] == "array" || preview["subtype"] == "typedarray";
    // A map's or set's preview has its `size` among its properties, which
    // its description shows already.
    let properties = match preview.get("entries") {
        Some(_) => &[][..],
        None => preview["properties"]
            .as_array()
            .map_or(&[][..], Vec::as_slice),
    };
    for property in properties {
        let value = property_value(property);
        let name = property["name"].as_str().unwrap_or_default();
        items.push(if array && name.parse::<u32>().is_ok() {
            value
        } else {
            format!("{name}: {value}")
        });
    }
    if overflow {
        items.push("…".to_owned());
    }
    let items = items.join(", ");
    if array {
        // `Array(2)` as `(2)`, as Chrome shows it.
        let length = description.strip_prefix("Array").unwrap_or(description);
        format!("{length} [{items}]")
    } else if preview["subtype"] == "error" || preview["subtype"] == "null" {
        description.to_owned()
    } else if description == "Object" {
        format!("{{{items}}}")
    } else {
        format!("{description} {{{items}}}")
    }
}

/// A `PropertyPreview`'s value, nested in a preview.
fn property_value(property: &Json) -> String {
    if let Some(preview) = property.get("valuePreview") {
        return preview_text(preview);
    }
    let value = property["value"].as_str().unwrap_or_default();
    match property["type"].as_str() {
        Some("string") => quoted(value),
        Some("function") => "ƒ".to_owned(),
        Some("accessor") => "(...)".to_owned(),
        _ => value.to_owned(),
    }
}

/// `console.table(data)`: the description of the data, and a row for each of
/// its properties, with a column for each of their own properties, and one,
/// `Value`, for those that aren't objects, as text. Other arguments, such as
/// the columns to show, are left out.
fn table(args: &[Json]) -> String {
    let Some(data) = args.first() else {
        return String::new();
    };
    let Some(preview) = data.get("preview").filter(|_| data["type"] == "object") else {
        return format_args(args);
    };
    let properties = preview["properties"]
        .as_array()
        .map_or(&[][..], Vec::as_slice);
    let mut columns: Vec<&str> = Vec::new();
    let mut values = false;
    for property in properties {
        match property["valuePreview"]["properties"].as_array() {
            Some(cells) => {
                for cell in cells {
                    let name = cell["name"].as_str().unwrap_or_default();
                    if !columns.contains(&name) {
                        columns.push(name);
                    }
                }
            }
            None => values = true,
        }
    }
    let mut header = vec!["(index)".to_owned()];
    header.extend(columns.iter().map(|&column| column.to_owned()));
    if values {
        header.push("Value".to_owned());
    }
    let mut rows = vec![header];
    for property in properties {
        let mut row = vec![property["name"].as_str().unwrap_or_default().to_owned()];
        let cells = property["valuePreview"]["properties"].as_array();
        for column in &columns {
            let cell = cells
                .and_then(|cells| cells.iter().find(|cell| cell["name"] == *column))
                .map(property_value);
            row.push(cell.unwrap_or_default());
        }
        if values {
            row.push(match cells {
                Some(_) => String::new(),
                None => property_value(property),
            });
        }
        rows.push(row);
    }
    let widths: Vec<usize> = (0..rows[0].len())
        .map(|column| {
            rows.iter()
                .map(|row| row[column].chars().count())
                .max()
                .unwrap()
        })
        .collect();
    let mut text = preview_text(preview);
    let rule = |text: &mut String| {
        text.push('\n');
        for width in &widths {
            text.push('+');
            text.push_str(&"-".repeat(width + 2));
        }
        text.push('+');
    };
    for (index, row) in rows.iter().enumerate() {
        if index <= 1 {
            rule(&mut text);
        }
        text.push('\n');
        for (cell, width) in row.iter().zip(&widths) {
            let _ = write!(text, "| {cell:width$} ");
        }
        text.push('|');
    }
    rule(&mut text);
    text
}
