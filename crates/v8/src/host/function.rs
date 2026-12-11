//! JavaScript functions made from Rust closures, and their [`Arguments`].

use std::iter::FusedIterator;
use std::ops::Range;

use super::wrap::JSWrappedObject;
use crate::{Exception, Scope, Value};

impl<'s> Scope<'s, '_> {
    /// A JavaScript function that calls `f` with its arguments, and returns
    /// what `f` returns or throws, or throws an `Error` if `f` panics. It
    /// isn't a constructor: `new` throws.
    ///
    /// `f` is dropped once the function is unreachable and the garbage
    /// collector frees it, as a host object is, or with the runtime. It's
    /// `Fn`: a script can call the function again while it runs, so state
    /// that changes goes in a `Cell` or `RefCell`.
    pub fn function<F>(&mut self, f: F) -> Value<'s>
    where
        F: for<'a> Fn(&mut Scope<'a, '_>, Arguments<'a>) -> Result<Value<'a>, Exception<'a>>
            + 'static,
    {
        fn call<'s, F>(
            scope: &mut v8::PinScope<'s, '_>,
            args: v8::FunctionCallbackArguments<'s>,
            mut rv: v8::ReturnValue<'s, v8::Value>,
        ) where
            F: for<'a> Fn(&mut Scope<'a, '_>, Arguments<'a>) -> Result<Value<'a>, Exception<'a>>
                + 'static,
        {
            let cx = Scope::wrap(scope);
            // SAFETY: V8 calls it only for a function made below, whose data
            // wraps an `F` if it needs storage, and keeps it alive while it
            // runs.
            let f = unsafe { JSWrappedObject::<F>::closure(&mut cx.0, args.data()) };
            cx.callback(|cx| {
                rv.set(f(cx, Arguments::new(args))?.0);
                Ok(())
            });
        }

        let scope = &mut self.0;
        let mut builder =
            v8::Function::builder(call::<F>).constructor_behavior(v8::ConstructorBehavior::Throw);
        // V8 lets only objects of templates wrap, not functions, so an object
        // made to be the function's data wraps its closure. A function keeps
        // its data alive.
        if let Some(data) = JSWrappedObject::data(scope, f) {
            builder = builder.data(data.into());
        }
        // Making a function without a prototype or properties only allocates,
        // which doesn't fail: V8 aborts when it runs out of memory.
        Value(builder.build(scope).unwrap().into())
    }
}

/// The arguments a function or method is called with ([`Scope::function`],
/// [`Members::js_method`](crate::Members::js_method)), in order. A script can
/// pass fewer arguments than the function reads; read a missing one as
/// `undefined`, with `next().unwrap_or_else(|| cx.undefined())`.
pub struct Arguments<'s> {
    args: v8::FunctionCallbackArguments<'s>,
    /// The indices of the arguments not yet taken.
    indices: Range<i32>,
}

impl<'s> Arguments<'s> {
    pub(super) fn new(args: v8::FunctionCallbackArguments<'s>) -> Self {
        let indices = 0..args.length();
        Self { args, indices }
    }
}

impl<'s> Iterator for Arguments<'s> {
    type Item = Value<'s>;

    fn next(&mut self) -> Option<Value<'s>> {
        self.indices.next().map(|i| Value(self.args.get(i)))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.indices.size_hint()
    }

    fn nth(&mut self, n: usize) -> Option<Value<'s>> {
        self.indices.nth(n).map(|i| Value(self.args.get(i)))
    }

    fn last(mut self) -> Option<Value<'s>> {
        self.next_back()
    }

    fn count(self) -> usize {
        self.len()
    }
}

impl<'s> DoubleEndedIterator for Arguments<'s> {
    fn next_back(&mut self) -> Option<Value<'s>> {
        self.indices.next_back().map(|i| Value(self.args.get(i)))
    }

    fn nth_back(&mut self, n: usize) -> Option<Value<'s>> {
        self.indices.nth_back(n).map(|i| Value(self.args.get(i)))
    }
}

impl ExactSizeIterator for Arguments<'_> {}

impl FusedIterator for Arguments<'_> {}
