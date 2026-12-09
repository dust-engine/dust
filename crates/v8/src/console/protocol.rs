//! The DevTools protocol's descriptions of JavaScript values (its `Runtime`
//! domain's types), as V8's inspector sends them.

use serde::Deserialize;
use serde_json::Value as Json;

/// The inspector's id of an object it keeps alive for the console, by which
/// [`Inspector::properties`](super::Inspector::properties) and the like find it,
/// until [`Inspector::clear`](super::Inspector::clear) lets go of
/// it.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Deserialize)]
#[serde(transparent)]
pub struct ObjectId(pub String);

/// A JavaScript value, as the inspector describes it (`Runtime.RemoteObject`):
/// a primitive by its value, an object by its class and a preview of its
/// properties, and an id to inspect it by.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RemoteObject {
    #[serde(rename = "type")]
    pub ty: ValueType,
    /// What kind of object it is, such as `array`, `null`, `error`, `map` or
    /// `promise`.
    pub subtype: Option<String>,
    pub class_name: Option<String>,
    /// A primitive's value, if JSON can hold it.
    pub value: Option<Json>,
    /// A primitive's value that JSON can't hold, such as `NaN`, `-0` or a
    /// BigInt's.
    pub unserializable_value: Option<String>,
    pub description: Option<String>,
    /// An object's id; `None` for primitives.
    pub object_id: Option<ObjectId>,
    pub preview: Option<ObjectPreview>,
}

/// The type of a value, as `typeof` has it, and `accessor` for a property of
/// a preview with a getter or setter, which the preview doesn't call.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ValueType {
    Object,
    Function,
    Undefined,
    String,
    Number,
    Boolean,
    Symbol,
    Bigint,
    Accessor,
}

/// A few of an object's properties, or of a map's or set's entries
/// (`Runtime.ObjectPreview`).
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ObjectPreview {
    #[serde(rename = "type")]
    pub ty: ValueType,
    pub subtype: Option<String>,
    pub description: Option<String>,
    /// Whether it has more properties or entries than the preview shows.
    #[serde(default)]
    pub overflow: bool,
    #[serde(default)]
    pub properties: Vec<PropertyPreview>,
    #[serde(default)]
    pub entries: Vec<EntryPreview>,
}

/// A property in an [`ObjectPreview`] (`Runtime.PropertyPreview`).
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PropertyPreview {
    pub name: String,
    #[serde(rename = "type")]
    pub ty: ValueType,
    /// A primitive's value, or an object's description, as text.
    pub value: Option<String>,
    /// A preview of an object's own properties, one level deep.
    pub value_preview: Option<Box<ObjectPreview>>,
    pub subtype: Option<String>,
}

/// An entry in a map's or set's [`ObjectPreview`] (`Runtime.EntryPreview`).
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct EntryPreview {
    /// `None` in a set's.
    pub key: Option<ObjectPreview>,
    pub value: ObjectPreview,
}

/// An object's properties, as an inspector shows them when the object is
/// expanded.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Properties {
    /// Its own properties, then the accessors it inherits.
    pub properties: Vec<PropertyDescriptor>,
    /// What JavaScript can't read as properties, such as `[[Prototype]]`, a
    /// map's `[[Entries]]`, a promise's `[[PromiseState]]` or a function's
    /// `[[Scopes]]`.
    pub internal: Vec<InternalProperty>,
    /// Private fields and methods, such as `#count`.
    pub private: Vec<PrivateProperty>,
}

/// A property (`Runtime.PropertyDescriptor`).
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PropertyDescriptor {
    /// A symbol's description, such as `Symbol(name)`, for a symbol's.
    pub name: String,
    /// A data property's value.
    pub value: Option<RemoteObject>,
    /// An accessor's getter, which the inspector doesn't call
    /// ([`Inspector::invoke_getter`](super::Inspector::invoke_getter) does).
    pub get: Option<RemoteObject>,
    pub set: Option<RemoteObject>,
    #[serde(default)]
    pub enumerable: bool,
    /// Whether it's the object's own, rather than inherited.
    #[serde(default)]
    pub is_own: bool,
    /// Whether reading it threw, as `value`.
    #[serde(default)]
    pub was_thrown: bool,
}

/// What [`Properties::internal`] holds
/// (`Runtime.InternalPropertyDescriptor`).
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct InternalProperty {
    pub name: String,
    pub value: Option<RemoteObject>,
}

/// What [`Properties::private`] holds (`Runtime.PrivatePropertyDescriptor`).
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct PrivateProperty {
    pub name: String,
    pub value: Option<RemoteObject>,
    pub get: Option<RemoteObject>,
    pub set: Option<RemoteObject>,
}

impl RemoteObject {
    /// Whether it has properties to show: an object other than `null`, or a
    /// function.
    pub fn is_expandable(&self) -> bool {
        self.object_id.is_some()
            && matches!(self.ty, ValueType::Object | ValueType::Function)
            && self.subtype.as_deref() != Some("null")
    }
}

/// `Runtime.getProperties`' result.
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct GetProperties {
    pub result: Vec<PropertyDescriptor>,
    #[serde(default)]
    pub internal_properties: Vec<InternalProperty>,
    #[serde(default)]
    pub private_properties: Vec<PrivateProperty>,
}

/// `Runtime.evaluate`'s and `Runtime.callFunctionOn`'s result.
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct Evaluated {
    pub result: RemoteObject,
    pub exception_details: Option<ExceptionDetails>,
}

#[derive(Deserialize)]
pub(super) struct ExceptionDetails {
    /// The value thrown; V8 sends it in `result` too.
    pub exception: Option<RemoteObject>,
}

/// `Runtime.consoleAPICalled`'s parameters.
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct ConsoleApiCalled {
    #[serde(rename = "type")]
    pub ty: String,
    pub args: Vec<RemoteObject>,
    pub stack_trace: Option<StackTrace>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct StackTrace {
    pub call_frames: Vec<CallFrame>,
}

/// From 0, where [`StackFrame`](super::StackFrame) counts from 1.
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct CallFrame {
    pub function_name: String,
    pub url: String,
    pub line_number: u32,
    pub column_number: u32,
}

/// `Runtime.executionContextCreated`'s parameters.
#[derive(Deserialize)]
pub(super) struct ExecutionContextCreated {
    pub context: ExecutionContext,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct ExecutionContext {
    pub name: String,
    pub unique_id: String,
}
