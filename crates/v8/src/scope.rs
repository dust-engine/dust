//! [`Scope`]: where Rust code makes and reads JavaScript values.

use std::rc::Rc;

use crate::value::{as_locals, caught};
use crate::{Access, ContextKey, Exception, Value};

/// A V8 handle scope in a context, in which Rust code runs: a host object's
/// members and [`HostInterceptor`](crate::HostInterceptor) methods, a
/// function's closure ([`Scope::function`]), or the closure given to
/// [`Runtime::enter`](crate::Runtime::enter). The values it makes and reads
/// live as long as it does.
#[repr(transparent)]
pub struct Scope<'s, 'i>(pub(crate) v8::PinScope<'s, 'i>);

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
        Value(v8::Array::new_with_elements(&self.0, as_locals(values)).into())
    }

    /// An `Error` to throw.
    pub fn error(&mut self, message: &str) -> Exception<'s> {
        let message = self.message(message);
        Exception(v8::Exception::error(&self.0, message))
    }

    /// A `TypeError` to throw.
    pub fn type_error(&mut self, message: &str) -> Exception<'s> {
        let message = self.message(message);
        Exception(v8::Exception::type_error(&self.0, message))
    }

    /// A `RangeError` to throw.
    pub fn range_error(&mut self, message: &str) -> Exception<'s> {
        let message = self.message(message);
        Exception(v8::Exception::range_error(&self.0, message))
    }

    /// An error's message, empty if it's too long for a JavaScript string.
    fn message(&mut self, message: &str) -> v8::Local<'s, v8::String> {
        v8::String::new(&self.0, message).unwrap_or_else(|| v8::String::empty(&self.0))
    }

    /// Runs `source` as a script in the scope's context, as a console runs a
    /// line typed at its prompt: what it declares stays in the context for
    /// later scripts, and the promise jobs it queues run before this returns.
    ///
    /// Returns its value, or what it threw, as V8 describes values for
    /// debugging, without running the script's code: `#<Object>` for an
    /// object, `TypeError: nope` for an error.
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
                // Nothing is thrown if the script can't start, as when it's
                // too long for a V8 string.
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

    /// Puts `value` on the context's global object as `name`, left out of
    /// `Object.keys(globalThis)` as JavaScript's own globals are, and writable
    /// or read-only, as `access` says. It replaces what's there, unless that
    /// can't be replaced, such as a read-only global or one a script declared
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
            // Not configurable either: a script's `let` of the same name would
            // hide a configurable global.
            Access::ReadOnly => {
                v8::PropertyAttribute::DONT_ENUM
                    | v8::PropertyAttribute::READ_ONLY
                    | v8::PropertyAttribute::DONT_DELETE
            }
        };
        // The global object isn't a proxy, so defining a property on it runs
        // no script, and V8 returns `false` rather than throwing if it can't.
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

    /// A function of the scope's context, as `new Function(...params, body)`
    /// makes, or what compiling it throws, such as a `SyntaxError`. Its code
    /// sees only its parameters and the context's globals.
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
            None => Err(caught!(scope)),
        }
    }

    /// A new, unique key for values that contexts hold for Rust
    /// ([`Scope::set_context_value`]).
    ///
    /// Panics if `description` is too long for a JavaScript string.
    pub fn context_key(&mut self, description: &str) -> ContextKey {
        let scope = &mut self.0;
        let description = v8::String::new(scope, description)
            .expect("the description is too long for a JavaScript string");
        let key = v8::Private::new(scope, Some(description));
        ContextKey(v8::Global::new(scope, key))
    }

    /// The value the scope's context holds for `key`, if any.
    pub fn context_value(&mut self, key: &ContextKey) -> Option<Value<'s>> {
        let key = v8::Local::new(&self.0, &key.0);
        let global = self.0.get_current_context().global(&self.0);
        let value = global.get_private(&self.0, key)?;
        (!value.is_undefined()).then_some(Value(value))
    }

    /// Has the scope's context hold `value` for `key`, replacing what it held,
    /// for as long as the context exists. Only Rust can read it, with the key
    /// ([`Scope::context_value`]).
    pub fn set_context_value(&mut self, key: &ContextKey, value: Value<'s>) {
        let key = v8::Local::new(&self.0, &key.0);
        let global = self.0.get_current_context().global(&self.0);
        // Setting a private property of an ordinary object runs no script.
        global.set_private(&self.0, key, value.0);
    }

    /// The scope's context's `T`, made the first time it's asked for, and
    /// dropped with the context. For Rust state of each context: a `T` that
    /// held a JavaScript value would keep the context alive, so such values go
    /// in [`Scope::set_context_value`] instead.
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
