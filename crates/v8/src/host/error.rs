use std::any::Any;
use std::borrow::Cow;
use std::pin::pin;

use v8::fast_api::FastApiCallbackOptions;

use crate::{Exception, Scope};

/// An error that a typed member throws: one of JavaScript's error types, with
/// its message. Unlike an [`Exception`], it needs no [`Scope`], which a fast
/// API call doesn't have.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    Error(Cow<'static, str>),
    TypeError(Cow<'static, str>),
    RangeError(Cow<'static, str>),
}

impl Error {
    /// The JavaScript error object to throw.
    pub fn to_exception<'s>(&self, cx: &mut Scope<'s, '_>) -> Exception<'s> {
        match self {
            Error::Error(message) => cx.error(message),
            Error::TypeError(message) => cx.type_error(message),
            Error::RangeError(message) => cx.range_error(message),
        }
    }

    /// The `Error` thrown for Rust code that panicked with `panic`.
    pub(super) fn from_panic(panic: Box<dyn Any + Send>) -> Error {
        let message = if let Some(message) = panic.downcast_ref::<&str>() {
            format!("panicked: {message}")
        } else if let Some(message) = panic.downcast_ref::<String>() {
            format!("panicked: {message}")
        } else {
            "panicked".to_owned()
        };
        Error::Error(message.into())
    }

    /// What a method throws for its argument `index` (from 0) that isn't a
    /// host object of the type it takes.
    pub(super) fn wrong_argument(index: usize) -> Error {
        let message = format!(
            "argument {} isn't an object of the type the method takes",
            index + 1
        );
        Error::TypeError(message.into())
    }

    /// What a member throws for its argument `index` (from 0) that isn't a
    /// BigInt, which it takes as an `i64` or `u64`.
    pub(super) fn not_a_bigint(index: usize) -> Error {
        Error::TypeError(format!("argument {} isn't a BigInt", index + 1).into())
    }

    /// Throws the error from the callback whose scope is `cx`.
    pub(super) fn throw(&self, cx: &mut Scope) {
        let exception = self.to_exception(cx);
        cx.0.throw_exception(exception.0);
    }

    /// Throws the error from a fast API call, which opens a scope of its own
    /// to throw from.
    ///
    /// # Safety
    ///
    /// `options` must be what V8 passed the running fast API call.
    pub(super) unsafe fn throw_fast(&self, options: *mut FastApiCallbackOptions) {
        // SAFETY: the caller's.
        let storage = pin!(unsafe { v8::CallbackScope::new(&*options) });
        let scope = &mut storage.init();
        self.throw(Scope::wrap(scope));
    }
}
