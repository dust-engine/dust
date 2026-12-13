//! The game's JavaScript: V8 behind an API that takes and returns Rust types
//! rather than V8's. JavaScriptCore is to implement the same API on macOS.
//!
//! The crate is a Rust dylib with V8 inside, so that the game and each test
//! link V8 once, dynamically, rather than each carrying its own copy. V8 is
//! rusty_v8's prebuilt static library, as a fork builds it with V8's C
//! interface visible, so that the dylib can export it (see build.rs) to the
//! code compiled in the crates that use this one, such as the `v8` crate's
//! generic code.
//!
//! - A [`Runtime`] is a V8 isolate, whose scripts run in [`Context`]s. Rust
//!   code runs in a context with a [`Scope`], which makes and reads
//!   [`Value`]s.
//! - Scripts call Rust through host objects (`host`): objects of
//!   [`Class`]es that Rust makes at runtime, whose properties call Rust
//!   closures; and through functions made from Rust closures
//!   ([`Scope::function`]).
//! - Each context has V8's own `console`. The runtime's [`Inspector`] reports
//!   its calls while a console is attached, and evaluates lines and explores
//!   values as a browser's DevTools console does (`console`).

mod console;
mod host;
mod scope;
mod value;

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
pub use scope::Scope;
pub use value::{Array, BigInt, Exception, Object, Value};

/// A JavaScript runtime, a V8 isolate: a heap, and the scripts that run in
/// it, on the thread that made it.
pub struct Runtime {
    // Dropped before the isolate it inspects.
    inspector: Option<console::InspectorState>,
    isolate: v8::OwnedIsolate,
}

/// A V8 context: a global scope in a [`Runtime`], such as the console's or a
/// plugin's. Scripts in it see only its globals. It can be used only in the
/// runtime that made it, while that runtime exists, but can be dropped after
/// it.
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
    /// and returns what `f` returns.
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
    /// here. They include garbage collection work, such as the sweeping that
    /// drops the host objects a collection freed. V8 queues tasks whenever it
    /// runs, so call this regularly, such as once a frame.
    pub fn run_tasks(&mut self) {
        let platform = v8::V8::get_current_platform();
        while v8::Platform::pump_message_loop(&platform, &self.isolate, false) {}
    }

    /// Has the garbage collector free all it can, now, as when the game is
    /// short of memory. The host objects it frees are dropped before this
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
    /// It stays as it is, as JavaScript's `undefined` does. An assignment does
    /// nothing, or throws a `TypeError` in strict mode code. Scripts can't
    /// delete it, redefine it (`Object.defineProperty`), or hide it from
    /// later scripts by declaring the same name with `let`, `const`, `class`
    /// or `function`. Rust can't replace it either.
    ReadOnly,
}

/// A key under which contexts hold values for Rust
/// ([`Scope::set_context_value`]). Make it once ([`Scope::context_key`]) and
/// use it in any context of the runtime that made it. It's a private property
/// of each context's global object, which scripts can't see.
pub struct ContextKey(pub(crate) v8::Global<v8::Private>);
