//! The game's JavaScript engine, behind an API of its own so that the engine
//! can differ by platform. The API follows what V8 can do. For now it is V8
//! on every platform; JavaScriptCore is to back it on macOS.
//!
//! The crate is a Rust dylib with V8 inside, so code compiled into the crates
//! that use it can't call V8: V8's own functions are hidden inside the dylib,
//! and the `v8` crate's Rust and C++ halves call each other there. A function
//! that calls V8 must therefore be compiled here, not where it's called: it
//! can't be generic or `#[inline]`, and no V8 type can be in the API. A
//! function that breaks this fails to link in the crate that calls it.

/// The JavaScript engine's version, such as V8's `14.5.201.2`.
pub fn engine_version() -> &'static str {
    v8::V8::get_version()
}

#[cfg(test)]
mod tests {
    use std::sync::Once;

    /// Sets up V8 for this process, once, before a test makes an isolate.
    fn initialize_v8() {
        static INIT: Once = Once::new();
        INIT.call_once(|| {
            let platform = v8::new_default_platform(0, false).make_shared();
            v8::V8::initialize_platform(platform);
            v8::V8::initialize();
        });
    }

    /// V8 is linked and runs a script.
    #[test]
    fn evaluates_a_script() {
        initialize_v8();
        let isolate = &mut v8::Isolate::new(v8::CreateParams::default());
        v8::scope!(let scope, isolate);
        let context = v8::Context::new(scope, Default::default());
        let scope = &v8::ContextScope::new(scope, context);
        let source = v8::String::new(scope, "1 + 1").unwrap();
        let script = v8::Script::compile(scope, source, None).unwrap();
        let result = script.run(scope).unwrap();
        assert_eq!(result.int32_value(scope), Some(2));
    }
}
