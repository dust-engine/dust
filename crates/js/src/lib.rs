//! The game's JavaScript: V8, behind an API at the level of the game, which
//! takes and returns Rust types, not V8's. JavaScriptCore is to implement the
//! same API on macOS.
//!
//! The crate is a Rust dylib with V8 inside, so code compiled into the crates
//! that use it can't call V8: V8's own functions are hidden inside the dylib,
//! and the `v8` crate's Rust and C++ halves call each other there. A function
//! that calls V8 must therefore be compiled here, not where it's called: it
//! can't be generic or `#[inline]`, and no V8 type can be in the API. A type
//! that holds V8 handles drops them in its own `Drop`, since the drop code of
//! its fields would be compiled where it's dropped. A function that breaks
//! this fails to link in the crate that calls it.

use std::mem::ManuallyDrop;
use std::sync::Once;
/// A JavaScript runtime: a heap, and the scripts that run in it, on the
/// thread that made it. Its scripts run in [`Context`]s, which it makes.
pub struct Runtime {
    // Dropped in `Drop`.
    isolate: ManuallyDrop<v8::OwnedIsolate>,
}

/// A global scope in a [`Runtime`], with globals of its own, such as the
/// console's, or a plugin's. Scripts in it see only its globals. It runs only
/// in the runtime that made it, while that runtime lasts, but it can be
/// dropped after it.
pub struct Context {
    // Dropped in `Drop`.
    context: ManuallyDrop<v8::Global<v8::Context>>,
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
        Runtime {
            isolate: ManuallyDrop::new(isolate),
        }
    }

    /// Makes a context, with only JavaScript's own globals.
    pub fn new_context(&mut self) -> Context {
        v8::scope!(let scope, &mut *self.isolate);
        let context = v8::Context::new(scope, Default::default());
        Context {
            context: ManuallyDrop::new(v8::Global::new(scope, context)),
        }
    }

    /// Runs `source` as a script in `context`, as a console runs a line typed
    /// at its prompt: what it declares stays in the context for the scripts
    /// after it, and the promise jobs it queues run before this returns.
    /// Returns its value as V8 describes it for debugging, which runs none of
    /// the script's code (such as `#<Object>` for an object), or, if it
    /// throws, what it threw, described the same way (such as `TypeError:
    /// nope` for an error).
    ///
    /// Panics if another runtime, or one that's been dropped, made `context`.
    pub fn eval(&mut self, context: &Context, source: &str) -> Result<String, String> {
        v8::scope!(let scope, &mut *self.isolate);
        let context = v8::Local::new(scope, &*context.context);
        let scope = &mut v8::ContextScope::new(scope, context);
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
}

impl Default for Runtime {
    fn default() -> Runtime {
        Runtime::new()
    }
}

// `Runtime` and `Context` drop their V8 handles by hand, so that the code that
// destroys them is compiled here, in the dust_js dylib, not in whichever crate
// drops them.

impl Drop for Runtime {
    fn drop(&mut self) {
        // SAFETY: it's not used again.
        unsafe { ManuallyDrop::drop(&mut self.isolate) };
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: it's not used again. A handle to a context whose isolate is
        // gone drops as nothing.
        unsafe { ManuallyDrop::drop(&mut self.context) };
    }
}
