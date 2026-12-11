//! The game's JavaScript: V8, behind an API at the level of the game, which
//! takes and returns Rust types, not V8's. JavaScriptCore is to implement the
//! same API on macOS.
//!
//! V8 is rusty_v8's prebuilt static library, which each binary that uses the
//! crate links.
//!
//! Scripts call Rust through host objects: objects whose properties are
//! implemented in Rust, by the crates that use this one; and through
//! functions made from Rust closures ([`Scope::function`]). The garbage
//! collector drops both with their JavaScript objects.
//!
//! A host object is an object of a [`Class`], which Rust makes at runtime
//! ([`Scope::class`]) with the members it declares ([`Members`]): accessors
//! and methods, which V8 calls directly. Those whose arguments and results
//! are Rust booleans and numbers, V8 calls directly from optimized code, as
//! fast API calls, many times faster than the others. A class can also have
//! interceptors, which call its type's [`HostInterceptor`] methods for the
//! other properties ([`Scope::class_with_interceptors`]). Scripts see a class
//! as its constructor ([`Class::constructor`]), which can carry Rust data
//! that Rust reads when a script passes the class back
//! ([`Members::class_data`]).
//!
//! Rust reads the values scripts pass it, objects and arrays among them
//! ([`Object`], [`Array`]), without converting them.
//!
//! Each context has V8's own `console`, with all a browser's methods. In the
//! contexts the runtime's [`Inspector`] inspects, V8 keeps its calls, and
//! reports them to the inspector's console handler while a console is
//! attached, which evaluates lines as a browser's does, and explores the
//! values they show.

mod console;
mod host;

use std::rc::Rc;
use std::sync::Once;

pub use console::{
    ConsoleKind, ConsoleMessage, EntryPreview, Evaluation, InspectedContext, Inspector,
    InternalProperty, ObjectId, ObjectPreview, Part, PrivateProperty, Properties,
    PropertyDescriptor, PropertyPreview, RemoteObject, StackFrame, Style, Styled, ValueType,
};
use host::RuntimeHandles;
pub use host::{
    Arguments, Class, Error, HostInterceptor, Key, Members, Method, Name, Primitive, Returns,
    Symbol,
};

/// A JavaScript runtime, a V8 isolate: a heap, and the scripts that run in
/// it, on the thread that made it. Its scripts run in [`Context`]s, which it
/// makes.
pub struct Runtime {
    // Dropped before the isolate it inspects.
    inspector: Option<console::InspectorState>,
    isolate: v8::OwnedIsolate,
}

/// A V8 context: a global scope in a [`Runtime`], with global variables of
/// its own, such as the console's, or a plugin's. Scripts in it see only its
/// globals. It can be used only in the runtime that made it, while that
/// runtime exists, but it can be dropped after it.
pub struct Context {
    // Dropping a handle to a context whose isolate is gone does nothing.
    context: v8::Global<v8::Context>,
}

impl Runtime {
    pub fn version() -> &'static str {
        v8::V8::get_version()
    }
    pub fn new() -> Runtime {
        static INITIALIZE: Once = Once::new();
        INITIALIZE.call_once(|| {
            v8::V8::initialize_platform(v8::new_default_platform(0, false).make_shared());
            v8::V8::initialize();
        });
        let mut isolate = v8::Isolate::new(v8::CreateParams::default());
        isolate.set_microtasks_policy(v8::MicrotasksPolicy::Explicit);
        isolate.set_slot(RuntimeHandles::default());
        Runtime {
            inspector: None,
            isolate,
        }
    }

    /// Makes a context, with only JavaScript's own globals. Its `console`
    /// does nothing unless the runtime's [`Inspector`] inspects it.
    pub fn new_context(&mut self) -> Context {
        v8::scope!(let scope, &mut self.isolate);
        let context = v8::Context::new(scope, Default::default());
        Context {
            context: v8::Global::new(scope, context),
        }
    }

    /// The runtime's inspector, made the first time it's asked for.
    pub fn inspector(&mut self) -> Inspector<'_> {
        let isolate = &mut self.isolate;
        let state = self
            .inspector
            .get_or_insert_with(|| console::InspectorState::new(isolate));
        Inspector { state, isolate }
    }

    /// Runs `f` in `context`, with a [`Scope`] to make and read values in it,
    /// such as to put them on its globals ([`Scope::set_global`]), and
    /// returns what `f` returns.
    ///
    /// Panics if another runtime, or one that's been dropped, made `context`.
    pub fn enter<F, R>(&mut self, context: &Context, f: F) -> R
    where
        F: for<'s> FnOnce(&mut Scope<'s, '_>) -> R,
    {
        v8::scope!(let scope, &mut self.isolate);
        let context = v8::Local::new(scope, &context.context);
        let scope = &mut v8::ContextScope::new(scope, context);
        f(Scope::wrap(scope))
    }

    /// Runs the tasks V8 has queued for the runtime's thread, which run only
    /// here. Among them is garbage collection work, such as the sweeping that
    /// drops the host objects a collection has freed; V8 queues tasks
    /// whenever it runs, so call this regularly, such as once a frame.
    pub fn run_tasks(&mut self) {
        let platform = v8::V8::get_current_platform();
        while v8::Platform::pump_message_loop(&platform, &self.isolate, false) {}
    }

    /// Has the garbage collector free all it can, now, as when the game is
    /// short of memory. It drops the host objects it frees before this
    /// returns.
    ///
    /// It doesn't free what the inspector keeps alive for a console
    /// ([`Inspector::clear`]).
    pub fn collect_garbage(&mut self) {
        self.isolate.low_memory_notification();
    }
}

impl Default for Runtime {
    fn default() -> Runtime {
        Runtime::new()
    }
}

/// Whether scripts can assign a global that Rust puts on a context
/// ([`Scope::set_global`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Access {
    /// Scripts can assign it, as they can JavaScript's own globals.
    Writable,
    /// It stays as it is, as JavaScript's `undefined` does. Scripts can't
    /// assign it: an assignment does nothing, or throws a `TypeError` in
    /// strict mode code. Nor can they delete it, redefine it
    /// (`Object.defineProperty`), or declare another of its name with `let`,
    /// `const`, `class` or `function`, which would hide it from the scripts
    /// after them. Nor can Rust replace it.
    ReadOnly,
}

/// A key of the values contexts hold for Rust ([`Scope::set_context_value`]),
/// which Rust makes once ([`Scope::context_key`]) and keeps: a private
/// property of each context's global object, which scripts can't see, and
/// which lives as long as the context. It can be used in any context of the
/// runtime that made it.
pub struct ContextKey(v8::Global<v8::Private>);

/// A JavaScript value, for as long as the [`Scope`] it came from.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub struct Value<'s>(v8::Local<'s, v8::Value>);

/// A JavaScript exception: the value thrown, by a script, or by Rust code
/// for the script that called it, for as long as the [`Scope`] it came from.
pub struct Exception<'s>(v8::Local<'s, v8::Value>);

/// A JavaScript object, which may be an array, a function or a host object,
/// for as long as the [`Scope`] it came from.
#[derive(Clone, Copy)]
pub struct Object<'s>(v8::Local<'s, v8::Object>);

/// A JavaScript array, for as long as the [`Scope`] it came from.
#[derive(Clone, Copy)]
pub struct Array<'s>(v8::Local<'s, v8::Array>);

/// A JavaScript BigInt, for as long as the [`Scope`] it came from.
#[derive(Clone, Copy)]
pub struct BigInt<'s>(v8::Local<'s, v8::BigInt>);

impl BigInt<'_> {
    /// The BigInt as an `i64`, if one holds it.
    pub fn to_i64(self) -> Option<i64> {
        let (value, lossless) = self.0.i64_value();
        lossless.then_some(value)
    }

    /// The BigInt as a `u64`, if one holds it.
    pub fn to_u64(self) -> Option<u64> {
        let (value, lossless) = self.0.u64_value();
        lossless.then_some(value)
    }

    /// The BigInt wrapped to 64 bits, as `BigInt.asIntN(64, value)`: what a
    /// typed `i64` argument takes it as.
    pub fn wrapping_i64(self) -> i64 {
        self.0.i64_value().0
    }

    /// The BigInt wrapped to 64 bits, as `BigInt.asUintN(64, value)`: what a
    /// typed `u64` argument takes it as.
    pub fn wrapping_u64(self) -> u64 {
        self.0.u64_value().0
    }
}

impl<'s> Value<'s> {
    pub fn is_undefined(self) -> bool {
        self.0.is_undefined()
    }

    pub fn is_null(self) -> bool {
        self.0.is_null()
    }

    /// The value if it's a boolean, without converting it.
    pub fn as_bool(self) -> Option<bool> {
        self.0.is_boolean().then(|| self.0.is_true())
    }

    /// The value if it's a number, without converting it.
    pub fn as_number(self) -> Option<f64> {
        v8::Local::<v8::Number>::try_from(self.0)
            .ok()
            .map(|number| number.value())
    }

    /// The value if it's an object, which may be an array, a function or a
    /// host object, without converting it.
    pub fn as_object(self) -> Option<Object<'s>> {
        v8::Local::<v8::Object>::try_from(self.0).ok().map(Object)
    }

    /// The value if it's an array, without converting it.
    pub fn as_array(self) -> Option<Array<'s>> {
        v8::Local::<v8::Array>::try_from(self.0).ok().map(Array)
    }

    /// The value if it's a BigInt, without converting it.
    pub fn as_bigint(self) -> Option<BigInt<'s>> {
        v8::Local::<v8::BigInt>::try_from(self.0).ok().map(BigInt)
    }

    /// Calls the value, a function, with `this` and `args`, and returns what
    /// it returns, or what it throws: a `TypeError` if it isn't a function.
    pub fn call(
        self,
        cx: &mut Scope<'s, '_>,
        this: Value<'s>,
        args: &[Value<'s>],
    ) -> Result<Value<'s>, Exception<'s>> {
        let Ok(function) = v8::Local::<v8::Function>::try_from(self.0) else {
            return Err(cx.type_error("not a function"));
        };
        // SAFETY: `Value` is a transparent wrapper of `Local<Value>`.
        let args = unsafe { &*(args as *const [Value<'s>] as *const [v8::Local<'s, v8::Value>]) };
        v8::tc_scope!(let scope, &mut cx.0);
        match function.call(scope, this.0, args) {
            Some(value) => Ok(Value(value)),
            None => Err(Exception(scope.exception().unwrap())),
        }
    }

    /// The value if it's a string, without converting it. A lone surrogate
    /// becomes U+FFFD.
    pub fn as_string(self, cx: &mut Scope<'s, '_>) -> Option<String> {
        v8::Local::<v8::String>::try_from(self.0)
            .ok()
            .map(|string| string.to_rust_string_lossy(&cx.0))
    }
}

// Reading an object can run code, a script's (a getter, or a proxy's trap) or
// Rust's (a host object's interceptor), which can throw. Each read runs in a
// `TryCatch`, so what it throws becomes the `Exception` it returns, which Rust
// can throw on or ignore: an exception left pending in V8 would be thrown to
// the script even if Rust ignored it. V8 fails a read only by throwing, as
// nothing terminates scripts.

impl<'s> Object<'s> {
    /// `object[key]`, which is `undefined` if it has no such property, or
    /// what reading it throws.
    pub fn get(self, cx: &mut Scope<'s, '_>, key: &str) -> Result<Value<'s>, Exception<'s>> {
        let key = cx.string(key)?;
        v8::tc_scope!(let scope, &mut cx.0);
        match self.0.get(scope, key.0) {
            Some(value) => Ok(Value(value)),
            None => Err(Exception(scope.exception().unwrap())),
        }
    }

    /// `Object.keys(object)`: its own enumerable keys that aren't symbols, an
    /// index as its digits, or what listing them throws, as a proxy's
    /// `ownKeys` trap can.
    pub fn keys(self, cx: &mut Scope<'s, '_>) -> Result<Vec<String>, Exception<'s>> {
        v8::tc_scope!(let scope, &mut cx.0);
        let args = v8::GetPropertyNamesArgs {
            mode: v8::KeyCollectionMode::OwnOnly,
            property_filter: v8::PropertyFilter::ONLY_ENUMERABLE | v8::PropertyFilter::SKIP_SYMBOLS,
            index_filter: v8::IndexFilter::IncludeIndices,
            key_conversion: v8::KeyConversionMode::ConvertToString,
        };
        let Some(keys) = self.0.get_own_property_names(scope, args) else {
            return Err(Exception(scope.exception().unwrap()));
        };
        // A new array of strings, which reading runs no code for.
        Ok((0..keys.length())
            .map(|index| {
                keys.get_index(scope, index)
                    .unwrap()
                    .to_rust_string_lossy(scope)
            })
            .collect())
    }
}

impl<'s> Array<'s> {
    pub fn len(self) -> u32 {
        self.0.length()
    }

    pub fn is_empty(self) -> bool {
        self.len() == 0
    }

    /// `array[index]`, which is `undefined` past its end or at a hole, or what
    /// reading it throws.
    pub fn get(self, cx: &mut Scope<'s, '_>, index: u32) -> Result<Value<'s>, Exception<'s>> {
        v8::tc_scope!(let scope, &mut cx.0);
        match self.0.get_index(scope, index) {
            Some(value) => Ok(Value(value)),
            None => Err(Exception(scope.exception().unwrap())),
        }
    }

    pub fn as_object(self) -> Object<'s> {
        Object(self.0.into())
    }
}

impl<'s> Exception<'s> {
    /// An exception whose value is `value`, which Rust code throws by
    /// returning it as an `Err`.
    pub fn new(value: Value<'s>) -> Exception<'s> {
        Exception(value.0)
    }

    /// The value thrown.
    pub fn value(&self) -> Value<'s> {
        Value(self.0)
    }
}

/// A V8 handle scope in a context, in which Rust code runs: a host object's
/// members and [`HostInterceptor`] methods, a function's closure
/// ([`Scope::function`]), or [`Runtime::enter`]'s. It makes and reads the values they take and return,
/// which live as long as it.
#[repr(transparent)]
pub struct Scope<'s, 'i>(v8::PinScope<'s, 'i>);

impl<'s, 'i> Scope<'s, 'i> {
    pub(crate) fn wrap<'a>(scope: &'a mut v8::PinScope<'s, 'i>) -> &'a mut Scope<'s, 'i> {
        // SAFETY: `Scope` is a transparent wrapper of `PinScope`.
        unsafe { &mut *(scope as *mut v8::PinScope<'s, 'i> as *mut Scope<'s, 'i>) }
    }

    pub fn undefined(&mut self) -> Value<'s> {
        Value(v8::undefined(&self.0).into())
    }

    pub fn null(&mut self) -> Value<'s> {
        Value(v8::null(&self.0).into())
    }

    pub fn boolean(&mut self, value: bool) -> Value<'s> {
        Value(v8::Boolean::new(&self.0, value).into())
    }

    pub fn number(&mut self, value: f64) -> Value<'s> {
        Value(v8::Number::new(&self.0, value).into())
    }

    /// A BigInt.
    pub fn bigint_i64(&mut self, value: i64) -> Value<'s> {
        Value(v8::BigInt::new_from_i64(&self.0, value).into())
    }

    /// A BigInt.
    pub fn bigint_u64(&mut self, value: u64) -> Value<'s> {
        Value(v8::BigInt::new_from_u64(&self.0, value).into())
    }

    /// Throws a `RangeError` if `value` is too long for a JavaScript string.
    pub fn string(&mut self, value: &str) -> Result<Value<'s>, Exception<'s>> {
        match v8::String::new(&self.0, value) {
            Some(string) => Ok(Value(string.into())),
            None => Err(self.range_error("the string is too long")),
        }
    }

    /// A new array of `values`.
    pub fn array(&mut self, values: &[Value<'s>]) -> Value<'s> {
        // SAFETY: `Value` is a transparent wrapper of `Local<Value>`.
        let values =
            unsafe { &*(values as *const [Value<'s>] as *const [v8::Local<'s, v8::Value>]) };
        Value(v8::Array::new_with_elements(&self.0, values).into())
    }

    /// An `Error` to throw, with `message`.
    pub fn error(&mut self, message: &str) -> Exception<'s> {
        let message =
            v8::String::new(&self.0, message).unwrap_or_else(|| v8::String::empty(&self.0));
        Exception(v8::Exception::error(&self.0, message))
    }

    /// A `TypeError` to throw, with `message`.
    pub fn type_error(&mut self, message: &str) -> Exception<'s> {
        let message =
            v8::String::new(&self.0, message).unwrap_or_else(|| v8::String::empty(&self.0));
        Exception(v8::Exception::type_error(&self.0, message))
    }

    /// A `RangeError` to throw, with `message`.
    pub fn range_error(&mut self, message: &str) -> Exception<'s> {
        let message =
            v8::String::new(&self.0, message).unwrap_or_else(|| v8::String::empty(&self.0));
        Exception(v8::Exception::range_error(&self.0, message))
    }

    /// Runs `source` as a script in the scope's context, as a console runs a
    /// line typed at its prompt: what it declares stays in the context for
    /// the scripts after it, and the promise jobs it queues run before this
    /// returns. Returns its value as V8 describes it for debugging, which runs
    /// none of the script's code (such as `#<Object>` for an object), or, if
    /// it throws, what it threw, described the same way (such as `TypeError:
    /// nope` for an error).
    pub fn eval(&mut self, source: &str) -> Result<String, String> {
        let scope = &mut self.0;
        let result = {
            v8::tc_scope!(let scope, scope);
            let text = v8::String::new(scope, source)
                .and_then(|source| v8::Script::compile(scope, source, None))
                .and_then(|script| script.run(scope))
                .and_then(|value| value.to_detail_string(scope));
            match text {
                Some(text) => Ok(text.to_rust_string_lossy(scope)),
                // Nothing is thrown if the script can't start, such as when
                // it's too long for a V8 string.
                None => Err(scope
                    .exception()
                    .and_then(|exception| exception.to_detail_string(scope))
                    .map_or_else(
                        || "the script failed without throwing".to_owned(),
                        |text| text.to_rust_string_lossy(scope),
                    )),
            }
        };
        scope.perform_microtask_checkpoint();
        result
    }

    /// Puts `value` on the context's globals as `name`, as JavaScript's own
    /// globals are, left out of `Object.keys(globalThis)`; and writable or
    /// read-only, as `access` says. It replaces what's there, unless that's
    /// impossible, as it is for a read-only global, or one a script declared
    /// with `var`, and then returns what went wrong.
    ///
    /// Panics if `name` is too long for a JavaScript string.
    pub fn set_global(
        &mut self,
        name: &str,
        value: Value<'s>,
        access: Access,
    ) -> Result<(), String> {
        let scope = &self.0;
        let key =
            v8::String::new(scope, name).expect("the name is too long for a JavaScript string");
        let attributes = match access {
            Access::Writable => v8::PropertyAttribute::DONT_ENUM,
            // Not configurable either, as a global a script declares with
            // `let` would hide a configurable one.
            Access::ReadOnly => {
                v8::PropertyAttribute::DONT_ENUM
                    | v8::PropertyAttribute::READ_ONLY
                    | v8::PropertyAttribute::DONT_DELETE
            }
        };
        // The global object isn't a proxy, so defining a property of it runs no
        // script, and V8 defines it without throwing (`kDontThrow`): it returns
        // `false` if it can't.
        let defined = scope
            .get_current_context()
            .global(scope)
            .define_own_property(scope, key.into(), value.0, attributes)
            .unwrap();
        if defined {
            Ok(())
        } else {
            Err(format!("globalThis.{name} can't be replaced"))
        }
    }

    /// A function of the scope's context whose parameters are `params` and
    /// whose code is `body`, as `new Function(...params, body)` makes, or what
    /// compiling it throws, such as a `SyntaxError`. Its code sees only its
    /// parameters and the context's globals.
    pub fn compile_function(
        &mut self,
        params: &[&str],
        body: &str,
    ) -> Result<Value<'s>, Exception<'s>> {
        let Some(body) = v8::String::new(&self.0, body) else {
            return Err(self.range_error("the function is too long"));
        };
        let mut names = Vec::with_capacity(params.len());
        for param in params {
            match v8::String::new(&self.0, param) {
                Some(name) => names.push(name),
                None => return Err(self.range_error("the parameter's name is too long")),
            }
        }
        let mut source = v8::script_compiler::Source::new(body, None);
        v8::tc_scope!(let scope, &mut self.0);
        let function = v8::script_compiler::compile_function(
            scope,
            &mut source,
            &names,
            &[],
            v8::script_compiler::CompileOptions::NoCompileOptions,
            v8::script_compiler::NoCacheReason::NoReason,
        );
        match function {
            Some(function) => Ok(Value(function.into())),
            None => Err(Exception(scope.exception().unwrap())),
        }
    }

    /// A new key of values that contexts hold for Rust
    /// ([`Scope::set_context_value`]), unique, whose description is
    /// `description`.
    ///
    /// Panics if `description` is too long for a JavaScript string.
    pub fn context_key(&mut self, description: &str) -> ContextKey {
        let scope = &mut self.0;
        let description = v8::String::new(scope, description)
            .expect("the description is too long for a JavaScript string");
        let key = v8::Private::new(scope, Some(description));
        ContextKey(v8::Global::new(scope, key))
    }

    /// The value the scope's context holds for `key`
    /// ([`Scope::set_context_value`]), if any.
    pub fn context_value(&mut self, key: &ContextKey) -> Option<Value<'s>> {
        let key = v8::Local::new(&self.0, &key.0);
        let global = self.0.get_current_context().global(&self.0);
        let value = global.get_private(&self.0, key)?;
        (!value.is_undefined()).then_some(Value(value))
    }

    /// Has the scope's context hold `value` for `key`, in place of what it
    /// holds for it, for as long as the context exists. Only Rust can read
    /// it, with the key ([`Scope::context_value`]).
    pub fn set_context_value(&mut self, key: &ContextKey, value: Value<'s>) {
        let key = v8::Local::new(&self.0, &key.0);
        let global = self.0.get_current_context().global(&self.0);
        // Setting a private property of an ordinary object runs no script.
        global.set_private(&self.0, key, value.0);
    }

    /// The scope's context's `T`, made the first time it's asked for, and
    /// dropped with the context. For Rust state of each context; a JavaScript
    /// value it holds would keep the context alive, so those go in
    /// [`Scope::set_context_value`] instead.
    pub fn context_state<T: Default + 'static>(&mut self) -> Rc<T> {
        let context = self.0.get_current_context();
        if let Some(state) = context.get_slot::<T>() {
            return state;
        }
        let state = Rc::new(T::default());
        context.set_slot(state.clone());
        state
    }
}
