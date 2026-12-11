//! [`Members`]: the accessors and methods a class of host objects declares.

use std::borrow::Cow;
use std::marker::PhantomData;

use v8::MapFnTo;
use v8::fast_api::CFunction;

use super::fast::{Method, Primitive, Returns, sealed};
use super::function::Arguments;
use super::wrap::JSWrappedObject;
use crate::{Exception, Scope, Value};

/// The members of a class of host objects whose Rust values are `T`s,
/// declared by the closure given to [`Scope::class`] or
/// [`Scope::class_with_interceptors`].
///
/// Members come in two kinds:
///
/// - Typed members, declared with [`getter`](Self::getter),
///   [`setter`](Self::setter) and [`method`](Self::method), take
///   [`Primitive`] arguments (a method also takes other host objects' values)
///   and return a [`Returns`]. V8 calls them directly from optimized code, as
///   fast API calls, which is many times faster than a call through V8's
///   slow callback.
/// - JavaScript members, declared with [`js_getter`](Self::js_getter),
///   [`js_setter`](Self::js_setter) and [`js_method`](Self::js_method), take a
///   [`Scope`] and JavaScript [`Value`]s, and can make and return any value,
///   and throw. V8 always calls them through the slow callback.
///
/// A member's closure may capture values, which the class keeps alive as long
/// as its runtime. A member that panics throws an `Error`.
pub struct Members<T> {
    pub(super) list: MemberList,
    _type: PhantomData<fn(&T)>,
}

/// A class's members, as [`Members`] collects them, and its constructor's
/// data.
#[derive(Default)]
pub(super) struct MemberList {
    pub(super) members: Vec<Member>,
    pub(super) class_data: Option<Box<dyn ClassData>>,
}

/// A member of a class, until the class is made.
pub struct Member {
    pub(super) name: Name,
    pub(super) kind: MemberKind,
    /// The slow callback, which V8 calls from code it hasn't optimized.
    pub(super) call: v8::FunctionCallback,
    /// The fast callbacks, which V8 calls from optimized code, if any.
    pub(super) fast: &'static [CFunction],
    /// The number of arguments it takes.
    pub(super) length: i32,
    /// The closure, unless it [needs no storage](JSWrappedObject::needs_no_storage).
    pub(super) closure: Option<Box<dyn Closure>>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum MemberKind {
    Getter,
    Setter,
    Method,
}

impl<T: 'static> Members<T> {
    pub(super) fn new() -> Members<T> {
        Members {
            list: MemberList::default(),
            _type: PhantomData,
        }
    }

    /// A typed accessor named `name` that reads as what `get` returns.
    pub fn getter<F, R>(&mut self, name: impl Into<Name>, get: F)
    where
        F: Fn(&T) -> R + 'static,
        R: Returns,
    {
        let member = sealed::Method::<T, (R, ())>::member(get, name.into(), MemberKind::Getter);
        self.list.members.push(member);
    }

    /// A typed accessor named `name` whose setter calls `set` with the value
    /// assigned. What `set` returns is ignored, as JavaScript ignores what a
    /// setter returns, unless it's an error to throw.
    pub fn setter<F, A, R>(&mut self, name: impl Into<Name>, set: F)
    where
        F: Fn(&T, A) -> R + 'static,
        A: Primitive,
        R: Returns,
    {
        let member = sealed::Method::<T, (R, (A,))>::member(set, name.into(), MemberKind::Setter);
        self.list.members.push(member);
    }

    /// A typed method named `name`: a closure that takes the object and up to
    /// six arguments, with their types annotated, each a [`Primitive`] or the
    /// value of another host object as a `&U`, such as
    /// `|point: &Point, factor: f64| point.scale(factor)` or
    /// `|point: &Point, other: &Point| point.distance(other)`. The method
    /// throws a `TypeError` for an argument that isn't a host object whose
    /// Rust value is a `U`.
    pub fn method<A>(&mut self, name: impl Into<Name>, method: impl Method<T, A>) {
        let member = method.member(name.into(), MemberKind::Method);
        self.list.members.push(member);
    }

    /// An accessor named `name` that reads as what `get` returns, or throws
    /// what it throws.
    pub fn js_getter<F>(&mut self, name: impl Into<Name>, get: F)
    where
        F: for<'s> Fn(&T, &mut Scope<'s, '_>) -> Result<Value<'s>, Exception<'s>> + 'static,
    {
        fn call<'s, T: 'static, F>(
            scope: &mut v8::PinScope<'s, '_>,
            args: v8::FunctionCallbackArguments<'s>,
            mut rv: v8::ReturnValue<'s, v8::Value>,
        ) where
            F: for<'a> Fn(&T, &mut Scope<'a, '_>) -> Result<Value<'a>, Exception<'a>> + 'static,
        {
            let cx = Scope::wrap(scope);
            // SAFETY: V8 calls it only as the getter of an object of `T`'s
            // class, whose data wraps `F` if it needs storage.
            let (this, f) =
                unsafe { receiver_and_closure::<T, F>(&mut cx.0, args.this(), args.data()) };
            cx.callback(|cx| {
                rv.set(f(this, cx)?.0);
                Ok(())
            });
        }

        let call = call::<T, F>.map_fn_to();
        let member = Member::new(name.into(), MemberKind::Getter, call, &[], 0, get);
        self.list.members.push(member);
    }

    /// An accessor named `name` whose setter calls `set` with the value
    /// assigned, and throws what it throws.
    pub fn js_setter<F>(&mut self, name: impl Into<Name>, set: F)
    where
        F: for<'s> Fn(&T, &mut Scope<'s, '_>, Value<'s>) -> Result<(), Exception<'s>> + 'static,
    {
        fn call<'s, T: 'static, F>(
            scope: &mut v8::PinScope<'s, '_>,
            args: v8::FunctionCallbackArguments<'s>,
            _: v8::ReturnValue<'s, v8::Value>,
        ) where
            F: for<'a> Fn(&T, &mut Scope<'a, '_>, Value<'a>) -> Result<(), Exception<'a>> + 'static,
        {
            let cx = Scope::wrap(scope);
            // SAFETY: V8 calls it only as the setter of an object of `T`'s
            // class, whose data wraps `F` if it needs storage.
            let (this, f) =
                unsafe { receiver_and_closure::<T, F>(&mut cx.0, args.this(), args.data()) };
            // `undefined` if it's called without one.
            let value = Value(args.get(0));
            cx.callback(|cx| f(this, cx, value));
        }

        let call = call::<T, F>.map_fn_to();
        let member = Member::new(name.into(), MemberKind::Setter, call, &[], 1, set);
        self.list.members.push(member);
    }

    /// A method named `name`, which calls `method` with its arguments, and
    /// returns what it returns or throws what it throws.
    pub fn js_method<F>(&mut self, name: impl Into<Name>, method: F)
    where
        F: for<'s> Fn(&T, &mut Scope<'s, '_>, Arguments<'s>) -> Result<Value<'s>, Exception<'s>>
            + 'static,
    {
        fn call<'s, T: 'static, F>(
            scope: &mut v8::PinScope<'s, '_>,
            args: v8::FunctionCallbackArguments<'s>,
            mut rv: v8::ReturnValue<'s, v8::Value>,
        ) where
            F: for<'a> Fn(
                    &T,
                    &mut Scope<'a, '_>,
                    Arguments<'a>,
                ) -> Result<Value<'a>, Exception<'a>>
                + 'static,
        {
            let cx = Scope::wrap(scope);
            // SAFETY: V8 calls it only as a method of an object of `T`'s
            // class, whose data wraps `F` if it needs storage.
            let (this, f) =
                unsafe { receiver_and_closure::<T, F>(&mut cx.0, args.this(), args.data()) };
            cx.callback(|cx| {
                rv.set(f(this, cx, Arguments::new(args))?.0);
                Ok(())
            });
        }

        let call = call::<T, F>.map_fn_to();
        let member = Member::new(name.into(), MemberKind::Method, call, &[], 0, method);
        self.list.members.push(member);
    }

    /// Has the class's constructor ([`Class::constructor`](crate::Class::constructor))
    /// carry `data`, which [`Value::as_class_data`] reads back when a script
    /// passes the class to Rust. The class keeps it alive as long as its
    /// runtime.
    pub fn class_data<D: 'static>(&mut self, data: D) {
        self.list.class_data = Some(Box::new(data));
    }
}

impl Member {
    pub(super) fn new<F: 'static>(
        name: Name,
        kind: MemberKind,
        call: v8::FunctionCallback,
        fast: &'static [CFunction],
        length: i32,
        closure: F,
    ) -> Member {
        let closure = (!JSWrappedObject::<F>::needs_no_storage())
            .then(|| Box::new(closure) as Box<dyn Closure>);
        Member {
            name,
            kind,
            call,
            fast,
            length,
            closure,
        }
    }
}

/// A member's receiver, a `T`, and its closure, an `F`, given the call's
/// receiver and data.
///
/// # Safety
///
/// `this` must be the receiver of a call to a member of `T`'s class, whose
/// signature has V8 check that it's an object of the class, and `data` the
/// member's data, which wraps its closure if `F` needs storage. Both must
/// live for `'a`.
pub(super) unsafe fn receiver_and_closure<'a, T: 'static, F: 'static>(
    isolate: &mut v8::Isolate,
    this: v8::Local<v8::Object>,
    data: v8::Local<v8::Value>,
) -> (&'a T, &'a F) {
    // SAFETY: the caller's.
    unsafe {
        (
            JSWrappedObject::unwrap(isolate, this),
            JSWrappedObject::closure(isolate, data),
        )
    }
}

/// A member's closure, until its class is made, which makes an object to
/// wrap it as the member's data.
pub(super) trait Closure {
    fn into_data<'s>(
        self: Box<Self>,
        scope: &mut v8::PinScope<'s, '_>,
    ) -> v8::Local<'s, v8::Object>;
}

impl<F: 'static> Closure for F {
    fn into_data<'s>(
        self: Box<Self>,
        scope: &mut v8::PinScope<'s, '_>,
    ) -> v8::Local<'s, v8::Object> {
        // `Member::new` keeps only closures that need storage.
        JSWrappedObject::data(scope, *self).unwrap()
    }
}

/// A class's data ([`Members::class_data`]), until the class is made, which
/// makes an object to wrap it.
pub(super) trait ClassData {
    fn into_object<'s>(
        self: Box<Self>,
        scope: &mut v8::PinScope<'s, '_>,
    ) -> v8::Local<'s, v8::Object>;
}

impl<D: 'static> ClassData for D {
    fn into_object<'s>(
        self: Box<Self>,
        scope: &mut v8::PinScope<'s, '_>,
    ) -> v8::Local<'s, v8::Object> {
        JSWrappedObject::object(scope, *self)
    }
}

/// A member's name ([`Members`]): a string, from a `&'static str` or a
/// `String`; or a [`Symbol`], from a `&Symbol`, which only scripts given the
/// symbol can name.
#[derive(Clone, PartialEq)]
pub struct Name(NameKind);

#[derive(Clone, PartialEq)]
enum NameKind {
    String(Cow<'static, str>),
    Symbol(v8::Global<v8::Symbol>),
}

impl Name {
    /// The name as a property key.
    pub(super) fn key<'s>(&self, scope: &mut v8::PinScope<'s, '_>) -> v8::Local<'s, v8::Name> {
        match &self.0 {
            // V8 reads an ASCII `&'static str` in place, rather than copying
            // it.
            NameKind::String(Cow::Borrowed(name)) if name.is_ascii() => {
                v8::String::new_external_onebyte_static(scope, name.as_bytes())
                    .unwrap()
                    .into()
            }
            NameKind::String(name) => v8::String::new(scope, name).unwrap().into(),
            NameKind::Symbol(symbol) => v8::Local::new(scope, symbol).into(),
        }
    }
}

impl From<&'static str> for Name {
    fn from(name: &'static str) -> Name {
        Name(NameKind::String(Cow::Borrowed(name)))
    }
}

impl From<String> for Name {
    fn from(name: String) -> Name {
        Name(NameKind::String(Cow::Owned(name)))
    }
}

impl From<Cow<'static, str>> for Name {
    fn from(name: Cow<'static, str>) -> Name {
        Name(NameKind::String(name))
    }
}

impl From<&Symbol> for Name {
    fn from(symbol: &Symbol) -> Name {
        Name(NameKind::Symbol(symbol.0.clone()))
    }
}

/// A JavaScript symbol that Rust holds ([`Scope::symbol`]), valid as long as
/// the runtime that made it. Name class members with one to make them
/// reachable only by the scripts given the symbol ([`Symbol::value`]).
#[derive(Clone)]
pub struct Symbol(v8::Global<v8::Symbol>);

impl Symbol {
    /// The symbol, for scripts in any context of its runtime.
    pub fn value<'s>(&self, cx: &mut Scope<'s, '_>) -> Value<'s> {
        Value(v8::Local::new(&cx.0, &self.0).into())
    }
}

impl<'s> Scope<'s, '_> {
    /// A new, unique symbol.
    ///
    /// Panics if `description` is too long for a JavaScript string.
    pub fn symbol(&mut self, description: &str) -> Symbol {
        let scope = &mut self.0;
        let description = v8::String::new(scope, description)
            .expect("the description is too long for a JavaScript string");
        let symbol = v8::Symbol::new(scope, Some(description));
        Symbol(v8::Global::new(scope, symbol))
    }
}
