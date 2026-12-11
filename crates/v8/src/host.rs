//! Host objects: JavaScript objects whose properties are implemented in Rust;
//! and JavaScript functions made from Rust closures.
//!
//! Host objects are objects of classes Rust makes at runtime ([`Scope::class`]),
//! each for one type of Rust value, with the members it's given ([`Members`]):
//! accessors and methods, which V8 calls without going through the object's
//! interceptors; and, for a type that implements [`HostInterceptor`], the
//! interceptors it asks for ([`Scope::class_with_interceptors`]), through
//! which V8 calls its methods for the other properties.
//!
//! V8 calls each member, interceptor and function through a callback generic
//! over the type or closure it calls, which rusty_v8 wraps (`v8::MapFnTo`):
//! the wrapper opens the callback's scope, and the callback reads V8's
//! arguments, calls the Rust code, and sets the return value.
//!
//! A member whose arguments and result are primitives (booleans and numbers)
//! also has a fast callback, which V8 calls directly from optimized code, as a
//! fast API call: with the arguments unconverted, and the receiver, which the
//! member's signature has V8 check is an object of the member's class. Its
//! slow callback runs the same closure from code V8 hasn't optimized.
//!
//! A function made from a closure works as a member does, with one callback,
//! generic over the closure's type.
//!
//! A host object's Rust value lives in a [`JSWrappedObject`]: a garbage-collected
//! object in V8's C++ heap (cppgc), which the JavaScript object, its wrapper,
//! wraps (`v8::Object::wrap`). The garbage collector keeps the wrappable alive
//! while the wrapper is alive, and destroys it, and so drops the value, when
//! it sweeps them. A function's or a member's closure lives in a wrappable
//! the same way, wrapped by an object made to be the function's data; except
//! a closure that needs no storage ([`JSWrappedObject::needs_no_storage`]), which
//! isn't stored at all.

use std::any::{Any, TypeId};
use std::borrow::Cow;
use std::ffi::{CStr, c_void};
use std::iter::FusedIterator;
use std::marker::PhantomData;
use std::mem::{self, ManuallyDrop, MaybeUninit};
use std::ops::Range;
use std::panic::{self, AssertUnwindSafe};
use std::pin::pin;
use std::ptr::NonNull;

use v8::MapFnTo;
use v8::fast_api::{
    CFunction, CFunctionInfo, CTypeInfo, FastApiCallbackOptions, Int64Representation, Type,
};

use crate::{Exception, Scope, Value};

/// The tag of the pointer to a wrappable in its wrapper.
const WRAPPABLE_TAG: u16 = 1;

/// The longest property name, in bytes of UTF-8, that an interceptor reads
/// without allocating.
const NAME_BUFFER: usize = 128;

/// The Rust value of host objects whose properties, besides their class's
/// members, are implemented in Rust: a script that reads, writes or lists
/// them calls [`get`](Self::get), [`set`](Self::set) and [`keys`](Self::keys),
/// through the interceptors of a class made with
/// [`Scope::class_with_interceptors`]. Each of those can decline a property,
/// which V8 then looks up as it would on an ordinary object: among the
/// object's own properties, then its prototype's, such as `toString`.
///
/// The class has only the interceptors the type asks for with its constants,
/// which are all `false` unless it sets them: implementing a method doesn't
/// install the interceptor that calls it.
///
/// The methods take `&self`: a script can call them again on the same object
/// while one of them runs, so state that changes lives in a `Cell` or
/// `RefCell`.
pub trait HostInterceptor: 'static {
    /// Whether the class has a getter interceptor for the properties whose
    /// keys aren't array indices, which calls [`get`](Self::get). V8 then
    /// calls it first for every such property, members included, and calls
    /// no member through its fast callback.
    const INTERCEPT_NAMED_GET: bool = false;
    /// Whether the class has a setter interceptor for the properties whose
    /// keys aren't array indices, which calls [`set`](Self::set).
    const INTERCEPT_NAMED_SET: bool = false;
    /// Whether the class has a getter interceptor for the properties whose
    /// keys are array indices, such as a list's elements, which calls
    /// [`get`](Self::get). It doesn't slow down the members.
    const INTERCEPT_INDEXED_GET: bool = false;
    /// Whether the class has a setter interceptor for the properties whose
    /// keys are array indices, which calls [`set`](Self::set).
    const INTERCEPT_INDEXED_SET: bool = false;
    /// Whether listing the object's keys, as `Object.keys` does, lists those
    /// [`keys`](Self::keys) returns that aren't array indices.
    const INTERCEPT_NAMED_KEYS: bool = false;
    /// Whether listing the object's keys lists those [`keys`](Self::keys)
    /// returns that are array indices.
    const INTERCEPT_INDEXED_KEYS: bool = false;

    /// The value of the property `key`, or `None` to decline it, so that V8
    /// looks it up as on an ordinary object.
    fn get<'s>(
        &self,
        cx: &mut Scope<'s, '_>,
        key: Key<'_>,
    ) -> Result<Option<Value<'s>>, Exception<'s>> {
        let _ = (cx, key);
        Ok(None)
    }

    /// Sets the property `key` to `value`, and returns `true`, or returns
    /// `false` to decline it, so that V8 sets it as an ordinary property of
    /// the object.
    fn set<'s>(
        &self,
        cx: &mut Scope<'s, '_>,
        key: Key<'_>,
        value: Value<'s>,
    ) -> Result<bool, Exception<'s>> {
        let _ = (cx, key, value);
        Ok(false)
    }

    /// The keys of the properties [`get`](Self::get) returns, as
    /// `Object.keys` lists them: an index as its decimal digits, such as `"0"`.
    /// One listing may ask for them more than once.
    fn keys<'s>(&self, cx: &mut Scope<'s, '_>) -> Result<Vec<String>, Exception<'s>> {
        let _ = cx;
        Ok(Vec::new())
    }
}

/// The key of a property a script reads or writes. A key that's an array
/// index, such as `"0"` in `object[0]` or `object["0"]`, is an `Index`;
/// any other string is a `Name`. Interceptors don't see properties keyed by
/// symbols: those are always ordinary properties.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Key<'a> {
    Name(&'a str),
    Index(u32),
}

/// The members of a class of host objects whose Rust values are `T`s, which
/// the closure given to [`Scope::class`] or
/// [`Scope::class_with_interceptors`] declares.
///
/// A member declared with [`getter`](Self::getter),
/// [`setter`](Self::setter) or [`method`](Self::method) may take
/// [`Primitive`] arguments, and a method other host objects' values too, and
/// returns an instance of [`Returns`]. This allows V8 to call it directly
/// from optimized code as a fast API call, which is many times faster than
/// a call through its slow callback.
///
/// A member declared with [`js_getter`](Self::js_getter),
/// [`js_setter`](Self::js_setter) or
/// [`js_method`](Self::js_method) takes the object, a [`Scope`] and a list of
/// JavaScript [`Value`]s, and may create and return any value and throw;
/// V8 calls it only through its slow callback.
///
/// A member's closure may capture values, which the class keeps alive for as
/// long as its runtime. A member that panics throws an `Error`.
pub struct Members<T> {
    list: MemberList,
    _type: PhantomData<fn(&T)>,
}

impl<T: 'static> Members<T> {
    fn new() -> Members<T> {
        Members {
            list: MemberList::default(),
            _type: PhantomData,
        }
    }

    /// An accessor named `name` that reads as what `get` returns.
    pub fn getter<F, R>(&mut self, name: impl Into<Name>, get: F)
    where
        F: Fn(&T) -> R + 'static,
        R: Returns,
    {
        let member = sealed::Method::<T, (R, ())>::member(get, name.into(), MemberKind::Getter);
        self.list.members.push(member);
    }

    /// An accessor named `name` whose setter calls `set` with the value
    /// assigned. What `set` returns is ignored, as JavaScript ignores what a
    /// setter returns.
    pub fn setter<F, A, R>(&mut self, name: impl Into<Name>, set: F)
    where
        F: Fn(&T, A) -> R + 'static,
        A: Primitive,
        R: Returns,
    {
        let member = sealed::Method::<T, (R, (A,))>::member(set, name.into(), MemberKind::Setter);
        self.list.members.push(member);
    }

    /// A method named `name`: a closure that takes the object and up to six
    /// arguments, with their types annotated, each a [`Primitive`] or the
    /// value of another host object, as a `&U`, such as `|point: &Point,
    /// factor: f64| point.scale(factor)` or `|point: &Point, other: &Point|
    /// point.distance(other)`. A host object argument is a host object whose
    /// Rust value is a `U`; the method throws a `TypeError` for any other.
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
            let (this, f) = unsafe { member::<T, F>(&mut cx.0, args.this(), args.data()) };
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
            let (this, f) = unsafe { member::<T, F>(&mut cx.0, args.this(), args.data()) };
            // `undefined` if it's called without one.
            let value = Value(args.get(0));
            cx.callback(|cx| f(this, cx, value));
        }

        let call = call::<T, F>.map_fn_to();
        let member = Member::new(name.into(), MemberKind::Setter, call, &[], 1, set);
        self.list.members.push(member);
    }

    /// Has the class's constructor ([`Class::constructor`]) carry `data`,
    /// which [`Value::as_class_data`] reads from it, as when a script passes
    /// the class to Rust. The class keeps it alive for as long as its runtime.
    pub fn class_data<D: 'static>(&mut self, data: D) {
        self.list.class_data = Some(Box::new(data));
    }

    /// A method named `name`, which calls `method` with the arguments it's
    /// called with, and returns what it returns, or throws what it throws.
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
            let (this, f) = unsafe { member::<T, F>(&mut cx.0, args.this(), args.data()) };
            cx.callback(|cx| {
                rv.set(f(this, cx, Arguments::new(args))?.0);
                Ok(())
            });
        }

        let call = call::<T, F>.map_fn_to();
        let member = Member::new(name.into(), MemberKind::Method, call, &[], 0, method);
        self.list.members.push(member);
    }
}

/// A method of `T`'s objects with a fast callback ([`Members::method`]): a
/// closure that takes a `&T` and up to six arguments, each a [`Primitive`] or
/// a reference to a host object's value, and returns what [`Returns`] allows.
/// `A` distinguishes the implementations for each signature.
pub trait Method<T, A>: sealed::Method<T, A> {}

impl<T, A, F: sealed::Method<T, A>> Method<T, A> for F {}

/// An argument type of a member with a fast callback: `bool`, `i32`, `u32`,
/// `f32` or `f64`, to which a script's argument is converted by JavaScript's
/// `ToBoolean`, `ToInt32` (as `x | 0` does), `ToUint32` (as `x >>> 0` does)
/// or `ToNumber`, which can run the script's code, such as its `valueOf`; or
/// `i64` or `u64`, which take a BigInt, wrapped to 64 bits as
/// `BigInt.asIntN(64, x)` and `BigInt.asUintN(64, x)` do, and throw a
/// `TypeError` for any other value.
pub trait Primitive: sealed::Primitive {}

/// The result type of a member with a fast callback: a [`Primitive`]; `i64`
/// or `u64`, which it returns as a BigInt, whatever its value; or `()`; or
/// any of them in a `Result` with an [`Error`] to throw.
pub trait Returns: sealed::Returns {}

impl<R: sealed::Returns> Returns for R {}

/// An error that a member with a fast callback throws: one of JavaScript's
/// error types, with its message. Unlike an [`Exception`], it needs no
/// [`Scope`], which a fast callback doesn't have.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    Error(Cow<'static, str>),
    TypeError(Cow<'static, str>),
    RangeError(Cow<'static, str>),
}

impl Error {
    /// The JavaScript `Error` thrown for Rust code that panicked with
    /// `panic`.
    fn from_panic(panic: Box<dyn Any + Send>) -> Error {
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
    fn wrong_argument(index: usize) -> Error {
        let message = format!(
            "argument {} isn't an object of the type the method takes",
            index + 1
        );
        Error::TypeError(message.into())
    }

    /// What a member throws for its argument `index` (from 0) that isn't a
    /// BigInt, which it takes as an `i64` or `u64`.
    fn not_a_bigint(index: usize) -> Error {
        Error::TypeError(format!("argument {} isn't a BigInt", index + 1).into())
    }

    /// The JavaScript error object to throw.
    pub fn to_exception<'s>(&self, cx: &mut Scope<'s, '_>) -> Exception<'s> {
        match self {
            Error::Error(message) => cx.error(message),
            Error::TypeError(message) => cx.type_error(message),
            Error::RangeError(message) => cx.range_error(message),
        }
    }

    /// Throws the error from the callback `cx` is the scope of.
    fn throw(&self, cx: &mut Scope) {
        let exception = self.to_exception(cx);
        cx.0.throw_exception(exception.0);
    }

    /// Throws the error from a fast callback, which opens a scope of its own
    /// to throw from.
    ///
    /// # Safety
    ///
    /// `options` must be what V8 passed the fast call that's running.
    unsafe fn throw_fast(&self, options: *mut FastApiCallbackOptions) {
        // SAFETY: the caller's.
        let storage = pin!(unsafe { v8::CallbackScope::new(&*options) });
        let scope = &mut storage.init();
        self.throw(Scope::wrap(scope));
    }
}

/// The traits behind [`Primitive`], [`Returns`] and [`Method`], which only
/// this crate implements, as their methods use V8's types.
mod sealed {
    use super::*;

    /// A return type of a fast callback: a [`Primitive`], or `()`.
    pub trait Output: Default + Copy + 'static {
        /// Its type, as V8 describes a fast callback's types.
        const TYPE: CTypeInfo;

        /// Sets it as a slow callback's return value.
        fn set(self, cx: &mut Scope, rv: &mut v8::ReturnValue<v8::Value>);
    }

    /// An [`Argument`] that is its own parameter type.
    pub trait Primitive: Output + for<'a> Argument<Param<'a> = Self> {}

    /// An argument type of a method with a fast callback: a [`Primitive`],
    /// or a host object's value, a `&U`.
    pub trait Argument {
        /// The closure's parameter, for a call whose arguments live for `'a`.
        type Param<'a>;

        /// The fast callback's parameter.
        type Fast<'a>;

        /// The fast callback parameter's type, as V8 describes a fast
        /// callback's types.
        const TYPE: CTypeInfo;

        /// A slow call's argument `value`, the `index`th (from 0), or `None`
        /// after throwing: converted as V8 converts a fast call's argument,
        /// or, for a `&U`, a `TypeError` if it isn't a host object whose Rust
        /// value is a `U`.
        fn from_slow<'s>(
            cx: &mut Scope<'s, '_>,
            value: v8::Local<'s, v8::Value>,
            index: usize,
        ) -> Option<Self::Param<'s>>;

        /// A fast call's argument, or `None` if it isn't a host object of the
        /// type, which the fast callback throws for.
        ///
        /// # Safety
        ///
        /// `options` must be what V8 passed the fast call that's running, and
        /// `value` its argument, which it keeps alive for `'a`.
        unsafe fn from_fast<'a>(
            options: &mut FastApiCallbackOptions<'a>,
            value: Self::Fast<'a>,
        ) -> Option<Self::Param<'a>>;
    }

    pub trait Returns: 'static {
        type Ok: Output;
        fn into_result(self) -> Result<Self::Ok, Error>;
    }

    pub trait Method<T, A> {
        /// The member, named `name`, of the kind `kind`.
        fn member(self, name: Name, kind: MemberKind) -> Member;
    }

    /// A member of a class.
    pub struct Member {
        pub(super) name: Name,
        pub(super) kind: MemberKind,
        /// The slow callback, which V8 calls from code it hasn't optimized.
        pub(super) call: v8::FunctionCallback,
        /// The fast callbacks, which V8 calls from optimized code, if any.
        pub(super) fast: &'static [CFunction],
        /// The number of arguments it takes.
        pub(super) length: i32,
        /// The closure, unless it needs no storage, until the class is made,
        /// which makes the member's data to wrap it.
        pub(super) closure: Option<Box<dyn Closure>>,
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    pub enum MemberKind {
        Getter,
        Setter,
        Method,
    }
}

use sealed::{Argument, Member, MemberKind};

impl sealed::Output for () {
    const TYPE: CTypeInfo = Type::Void.as_info();

    #[inline]
    fn set(self, _: &mut Scope, _: &mut v8::ReturnValue<v8::Value>) {}
}

/// Implements [`Output`](sealed::Output) for 64-bit integers, which a member
/// returns as a BigInt, whatever their value, as a number can't hold them
/// all exactly.
macro_rules! bigint {
    ($($type:ty: $kind:ident, $bigint:ident;)*) => {$(
        impl sealed::Output for $type {
            const TYPE: CTypeInfo = Type::$kind.as_info();

            #[inline]
            fn set(self, cx: &mut Scope, rv: &mut v8::ReturnValue<v8::Value>) {
                rv.set(cx.$bigint(self).0);
            }
        }
    )*};
}

bigint! {
    i64: Int64, bigint_i64;
    u64: Uint64, bigint_u64;
}

/// Implements [`Primitive`] for 64-bit integers, given the `v8::BigInt` method
/// that reads one, wrapped to 64 bits, as V8 converts a fast call's argument.
macro_rules! bigint_argument {
    ($($type:ty: $read:ident;)*) => {$(
        impl Primitive for $type {}

        impl sealed::Primitive for $type {}

        impl Argument for $type {
            type Param<'a> = $type;
            type Fast<'a> = $type;
            const TYPE: CTypeInfo = <$type as sealed::Output>::TYPE;

            fn from_slow<'s>(
                cx: &mut Scope<'s, '_>,
                value: v8::Local<'s, v8::Value>,
                index: usize,
            ) -> Option<$type> {
                match v8::Local::<v8::BigInt>::try_from(value) {
                    Ok(bigint) => Some(bigint.$read().0),
                    Err(_) => {
                        Error::not_a_bigint(index).throw(cx);
                        None
                    }
                }
            }

            #[inline]
            unsafe fn from_fast(_: &mut FastApiCallbackOptions, value: $type) -> Option<$type> {
                Some(value)
            }
        }
    )*};
}

bigint_argument! {
    i64: i64_value;
    u64: u64_value;
}

/// Implements [`Primitive`] for each type, given its name in V8's fast call
/// types, the `ReturnValue` method a slow callback returns it with, and how
/// V8 converts a fast call's argument to it.
macro_rules! primitive {
    ($($type:ty: $kind:ident, $set:ident, |$cx:ident, $value:ident| $convert:expr;)*) => {$(
        impl Primitive for $type {}

        impl sealed::Output for $type {
            const TYPE: CTypeInfo = Type::$kind.as_info();

            #[inline]
            fn set(self, _: &mut Scope, rv: &mut v8::ReturnValue<v8::Value>) {
                rv.$set(self.into());
            }
        }

        impl sealed::Primitive for $type {}

        impl Argument for $type {
            type Param<'a> = $type;
            type Fast<'a> = $type;
            const TYPE: CTypeInfo = <$type as sealed::Output>::TYPE;

            #[inline]
            fn from_slow<'s>(
                $cx: &mut Scope<'s, '_>,
                $value: v8::Local<'s, v8::Value>,
                _: usize,
            ) -> Option<$type> {
                $convert
            }

            #[inline]
            unsafe fn from_fast(_: &mut FastApiCallbackOptions, value: $type) -> Option<$type> {
                Some(value)
            }
        }
    )*};
}

impl<U: 'static> Argument for &U {
    type Param<'a> = &'a U;
    type Fast<'a> = v8::Local<'a, v8::Value>;
    const TYPE: CTypeInfo = Type::V8Value.as_info();

    fn from_slow<'s>(
        cx: &mut Scope<'s, '_>,
        value: v8::Local<'s, v8::Value>,
        index: usize,
    ) -> Option<&'s U> {
        // SAFETY: the scope keeps the call's arguments alive.
        let host = unsafe { host_ref(&mut cx.0, value) };
        if host.is_none() {
            Error::wrong_argument(index).throw(cx);
        }
        host
    }

    #[inline]
    unsafe fn from_fast<'a>(
        options: &mut FastApiCallbackOptions<'a>,
        value: v8::Local<'a, v8::Value>,
    ) -> Option<&'a U> {
        // SAFETY: the caller's.
        unsafe { host_ref(options.isolate_unchecked_mut(), value) }
    }
}

primitive! {
    bool: Bool, set_bool, |cx, value| Some(value.boolean_value(&cx.0));
    i32: Int32, set_int32, |cx, value| value.int32_value(&cx.0);
    u32: Uint32, set_uint32, |cx, value| value.uint32_value(&cx.0);
    f32: Float32, set_double, |cx, value| value.number_value(&cx.0).map(|value| value as f32);
    f64: Float64, set_double, |cx, value| value.number_value(&cx.0);
}

impl<R: sealed::Output> sealed::Returns for R {
    type Ok = R;

    fn into_result(self) -> Result<R, Error> {
        Ok(self)
    }
}

impl<R: sealed::Output> sealed::Returns for Result<R, Error> {
    type Ok = R;

    fn into_result(self) -> Result<R, Error> {
        self
    }
}

/// Implements [`Method`] for the closures that take a `&T` and these
/// arguments, each an [`Argument`]: with a fast and a slow callback, and the
/// fast callback's type information.
///
/// The callbacks call the closure with arguments that live only for the call,
/// so it has to take them for any lifetime: `for<'a> Fn(&T, A::Param<'a>)`.
/// That bound can't tell the compiler what `A` is, as it doesn't infer a type
/// from an associated type of it; `Fn(&T, A)` does, from the closure's
/// parameters, with some lifetime for a `&U`, which no callback calls it with.
macro_rules! method {
    ($($arg:ident: $type:ident),*) => {
        impl<T: 'static, F, R, $($type),*> sealed::Method<T, (R, ($($type,)*))> for F
        where
            F: Fn(&T, $($type),*) -> R
                + for<'a> Fn(&T, $(<$type as Argument>::Param<'a>),*) -> R
                + 'static,
            R: Returns,
            $($type: Argument,)*
        {
            fn member(self, name: Name, kind: MemberKind) -> Member {
                #[allow(unused_mut, unused_variables, unused_assignments)]
                fn slow<'s, T: 'static, F, R, $($type),*>(
                    scope: &mut v8::PinScope<'s, '_>,
                    args: v8::FunctionCallbackArguments<'s>,
                    mut rv: v8::ReturnValue<'s, v8::Value>,
                ) where
                    F: for<'a> Fn(&T, $(<$type as Argument>::Param<'a>),*) -> R + 'static,
                    R: Returns,
                    $($type: Argument,)*
                {
                    let cx = Scope::wrap(scope);
                    // SAFETY: V8 calls it only as a member of `T`'s class,
                    // whose data wraps `F` if it needs storage.
                    let (this, f) = unsafe { member::<T, F>(&mut cx.0, args.this(), args.data()) };
                    let mut index = 0;
                    $(
                        // `from_slow` has thrown if it's `None`.
                        let Some($arg) = $type::from_slow(cx, args.get(index as i32), index) else {
                            return;
                        };
                        index += 1;
                    )*
                    cx.callback(|cx| match sealed::Returns::into_result(f(this, $($arg),*)) {
                        Ok(value) => {
                            sealed::Output::set(value, cx, &mut rv);
                            Ok(())
                        }
                        Err(error) => Err(error.to_exception(cx)),
                    });
                }

                /// # Safety
                ///
                /// V8 calls it only as a member of `T`'s class, whose data
                /// wraps `F` if it needs storage, with these arguments.
                #[allow(unused_mut, unused_variables, unused_assignments)]
                unsafe extern "C" fn fast<'a, T: 'static, F, R, $($type),*>(
                    receiver: v8::Local<'a, v8::Object>,
                    $($arg: <$type as Argument>::Fast<'a>,)*
                    options: *mut FastApiCallbackOptions<'a>,
                ) -> <R as sealed::Returns>::Ok
                where
                    F: for<'b> Fn(&T, $(<$type as Argument>::Param<'b>),*) -> R + 'static,
                    R: Returns,
                    $($type: Argument,)*
                {
                    // SAFETY: the caller's.
                    let (this, f) = unsafe {
                        let options = &mut *options;
                        let data = options.data;
                        member::<T, F>(options.isolate_unchecked_mut(), receiver, data)
                    };
                    let mut index = 0;
                    $(
                        // SAFETY: the caller's.
                        let Some($arg) = (unsafe { $type::from_fast(&mut *options, $arg) }) else {
                            // SAFETY: the caller's.
                            unsafe { Error::wrong_argument(index).throw_fast(options) };
                            return Default::default();
                        };
                        index += 1;
                    )*
                    // SAFETY: the caller's.
                    unsafe { return_fast(options, || f(this, $($arg),*)) }
                }

                /// The fast callback and its type information, which V8
                /// keeps for as long as the class exists: `'static`, as
                /// references in constants are.
                struct Callbacks<T, F, R, $($type),*>(PhantomData<fn(&T, F, R, $($type),*)>);

                impl<T: 'static, F, R, $($type),*> Callbacks<T, F, R, $($type),*>
                where
                    F: for<'a> Fn(&T, $(<$type as Argument>::Param<'a>),*) -> R + 'static,
                    R: Returns,
                    $($type: Argument,)*
                {
                    const INFO: CFunctionInfo = CFunctionInfo::new(
                        <<R as sealed::Returns>::Ok as sealed::Output>::TYPE,
                        &[
                            Type::V8Value.as_info(),
                            $(<$type as Argument>::TYPE,)*
                            Type::CallbackOptions.as_info(),
                        ],
                        Int64Representation::BigInt,
                    );
                    const FUNCTIONS: &'static [CFunction] = &[CFunction::new(
                        fast::<T, F, R, $($type),*> as *const c_void,
                        &Self::INFO,
                    )];
                }

                let length = <[&str]>::len(&[$(stringify!($arg)),*]) as i32;
                let call = slow::<T, F, R, $($type),*>.map_fn_to();
                let fast = Callbacks::<T, F, R, $($type),*>::FUNCTIONS;
                Member::new(name, kind, call, fast, length, self)
            }
        }
    };
}

method!();
method!(a0: A0);
method!(a0: A0, a1: A1);
method!(a0: A0, a1: A1, a2: A2);
method!(a0: A0, a1: A1, a2: A2, a3: A3);
method!(a0: A0, a1: A1, a2: A2, a3: A3, a4: A4);
method!(a0: A0, a1: A1, a2: A2, a3: A3, a4: A4, a5: A5);

/// The return value of a fast callback: what its closure returns; or, after
/// throwing the error it returns, or a JavaScript `Error` if it panics, a
/// default value, which V8 ignores.
///
/// # Safety
///
/// `options` must be what V8 passed the fast call that's running.
unsafe fn return_fast<R: Returns>(
    options: *mut FastApiCallbackOptions,
    f: impl FnOnce() -> R,
) -> R::Ok {
    let error = match panic::catch_unwind(AssertUnwindSafe(f)) {
        Ok(result) => match result.into_result() {
            Ok(value) => return value,
            Err(error) => error,
        },
        Err(panic) => Error::from_panic(panic),
    };
    // SAFETY: the caller's.
    unsafe { error.throw_fast(options) };
    R::Ok::default()
}

/// A member's receiver, a `T`, and closure, an `F`, given the call's
/// receiver and data.
///
/// # Safety
///
/// `this` must be the receiver of a call to a member of `T`'s class, whose
/// signature has V8 check that it's an object of the class, and `data` the
/// member's data, which wraps its closure if `F` needs storage; both must
/// live for `'a`.
unsafe fn member<'a, T: 'static, F: 'static>(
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

/// The arguments a function or method ([`Scope::function`],
/// [`Members::js_method`]) is called with, in order. A script can pass fewer
/// arguments than the function reads: its own code reads the missing ones as
/// `undefined`, as `next().unwrap_or_else(|| cx.undefined())` does.
pub struct Arguments<'s> {
    args: v8::FunctionCallbackArguments<'s>,
    /// The indices of the arguments not yet taken.
    indices: Range<i32>,
}

impl<'s> Arguments<'s> {
    fn new(args: v8::FunctionCallbackArguments<'s>) -> Self {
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

/// A member's closure, until its class is made, which makes an object to
/// wrap it, as the member's data.
trait Closure {
    /// An object made to wrap the closure, as its member's data.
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

/// A class's members, as [`Members`] collects them, and the data of its
/// constructor.
#[derive(Default)]
struct MemberList {
    members: Vec<Member>,
    class_data: Option<Box<dyn ClassData>>,
}

/// A class's data ([`Members::class_data`]), until the class is made, which
/// makes an object to wrap it.
trait ClassData {
    /// An object made to wrap the data.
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

impl Member {
    fn new<F: 'static>(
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

/// A class of host objects, whose Rust values are of the type it was made
/// for, with the members it was given ([`Scope::class`]) and, if that type is
/// a [`HostInterceptor`], the interceptors it asks for
/// ([`Scope::class_with_interceptors`]). [`Scope::instance`] makes its
/// objects, which work without it once made. It can be used only in the
/// runtime that made it, while that runtime exists, but it can be dropped
/// after it.
///
/// A host object is dropped once it's unreachable and the garbage collector
/// frees it, or with its runtime. The collector frees host objects only in
/// major collections, which V8 runs as the heap grows, and in
/// [`Runtime::collect_garbage`](crate::Runtime::collect_garbage); and drops
/// them as it sweeps, which can happen during any call to this crate that
/// has V8 allocate, so their `Drop` can run while other Rust code is in the
/// middle of a call.
///
/// Its members take `&T`: a script can call them again on the same object
/// while one of them runs, so state that changes lives in a `Cell` or
/// `RefCell`.
pub struct Class {
    template: v8::Global<v8::FunctionTemplate>,
    /// The type of its objects' Rust values, which its members and
    /// interceptors take.
    type_id: TypeId,
    /// The object that wraps its constructor's data, if it has any.
    data: Option<v8::Global<v8::Object>>,
}

impl Class {
    /// The class's constructor in the scope's context: the function that
    /// scripts see as the class, named for it, whose `prototype` its objects
    /// inherit, so that `instanceof` tells them; the same function each time.
    /// Calling it throws a `TypeError`, as scripts can't make host objects.
    ///
    /// Panics if another runtime, or one that's been dropped, made the class.
    pub fn constructor<'s>(&self, cx: &mut Scope<'s, '_>) -> Value<'s> {
        let scope = &mut cx.0;
        let template = v8::Local::new(scope, &self.template);
        // Making the context's function, the first time, only allocates,
        // which doesn't fail: V8 aborts when it runs out of memory.
        let function = template.get_function(scope).unwrap();
        if let Some(data) = &self.data {
            let key = RuntimeHandles::class_data_key(scope);
            let data = v8::Local::new(scope, data);
            function.set_private(scope, key, data.into());
        }
        Value(function.into())
    }
}

impl<'s> Scope<'s, '_> {
    /// A class named `name` of host objects whose Rust values are `T`s, as
    /// [`class`](Self::class) makes, with the interceptors `T` asks for
    /// ([`HostInterceptor`]), which call its methods for the properties that
    /// aren't members.
    pub fn class_with_interceptors<T: HostInterceptor>(
        &mut self,
        name: &str,
        declare: impl FnOnce(&mut Members<T>),
    ) -> Class {
        // The interceptors, each of which calls one of `T`'s methods, for
        // `T`'s classes' objects, which are their holders.

        fn named_get<'s, T: HostInterceptor>(
            scope: &mut v8::PinScope<'s, '_>,
            key: v8::Local<'s, v8::Name>,
            args: v8::PropertyCallbackArguments<'s>,
            rv: v8::ReturnValue<v8::Value>,
        ) -> v8::Intercepted {
            let mut buffer = [MaybeUninit::uninit(); NAME_BUFFER];
            let cx = Scope::wrap(scope);
            match property_name(cx, key, &mut buffer) {
                Some(name) => get::<T>(cx, &args, Key::Name(&name), rv),
                None => v8::Intercepted::kNo,
            }
        }

        fn indexed_get<'s, T: HostInterceptor>(
            scope: &mut v8::PinScope<'s, '_>,
            index: u32,
            args: v8::PropertyCallbackArguments<'s>,
            rv: v8::ReturnValue<v8::Value>,
        ) -> v8::Intercepted {
            get::<T>(Scope::wrap(scope), &args, Key::Index(index), rv)
        }

        /// Calls [`HostInterceptor::get`] for `key`, and sets the call's
        /// return value to what it gets, or throws what it throws, or an
        /// `Error` if it panics.
        fn get<'s, T: HostInterceptor>(
            cx: &mut Scope<'s, '_>,
            args: &v8::PropertyCallbackArguments<'s>,
            key: Key,
            mut rv: v8::ReturnValue<v8::Value>,
        ) -> v8::Intercepted {
            // SAFETY: V8 calls the interceptors only for objects of `T`'s
            // classes.
            let holder = unsafe { holder::<T>(cx, args) };
            match cx.catch(|cx| holder.get(cx, key)) {
                Ok(Some(value)) => {
                    rv.set(value.0);
                    v8::Intercepted::kYes
                }
                Ok(None) => v8::Intercepted::kNo,
                Err(exception) => {
                    cx.0.throw_exception(exception.0);
                    v8::Intercepted::kYes
                }
            }
        }

        fn named_set<'s, T: HostInterceptor>(
            scope: &mut v8::PinScope<'s, '_>,
            key: v8::Local<'s, v8::Name>,
            value: v8::Local<'s, v8::Value>,
            args: v8::PropertyCallbackArguments<'s>,
            rv: v8::ReturnValue<v8::Boolean>,
        ) -> v8::Intercepted {
            let mut buffer = [MaybeUninit::uninit(); NAME_BUFFER];
            let cx = Scope::wrap(scope);
            match property_name(cx, key, &mut buffer) {
                Some(name) => set::<T>(cx, &args, Key::Name(&name), Value(value), rv),
                None => v8::Intercepted::kNo,
            }
        }

        fn indexed_set<'s, T: HostInterceptor>(
            scope: &mut v8::PinScope<'s, '_>,
            index: u32,
            value: v8::Local<'s, v8::Value>,
            args: v8::PropertyCallbackArguments<'s>,
            rv: v8::ReturnValue<v8::Boolean>,
        ) -> v8::Intercepted {
            let cx = Scope::wrap(scope);
            set::<T>(cx, &args, Key::Index(index), Value(value), rv)
        }

        /// Calls [`HostInterceptor::set`] for `key` and `value`, and tells V8
        /// whether it set the property, or throws what it throws, or an
        /// `Error` if it panics.
        fn set<'s, T: HostInterceptor>(
            cx: &mut Scope<'s, '_>,
            args: &v8::PropertyCallbackArguments<'s>,
            key: Key,
            value: Value<'s>,
            mut rv: v8::ReturnValue<v8::Boolean>,
        ) -> v8::Intercepted {
            // SAFETY: as in `get`.
            let holder = unsafe { holder::<T>(cx, args) };
            match cx.catch(|cx| holder.set(cx, key, value)) {
                Ok(true) => {
                    rv.set_bool(true);
                    v8::Intercepted::kYes
                }
                Ok(false) => v8::Intercepted::kNo,
                Err(exception) => {
                    cx.0.throw_exception(exception.0);
                    v8::Intercepted::kYes
                }
            }
        }

        fn named_keys<'s, T: HostInterceptor>(
            scope: &mut v8::PinScope<'s, '_>,
            args: v8::PropertyCallbackArguments<'s>,
            rv: v8::ReturnValue<v8::Array>,
        ) {
            keys::<T>(Scope::wrap(scope), &args, false, rv);
        }

        fn indexed_keys<'s, T: HostInterceptor>(
            scope: &mut v8::PinScope<'s, '_>,
            args: v8::PropertyCallbackArguments<'s>,
            rv: v8::ReturnValue<v8::Array>,
        ) {
            keys::<T>(Scope::wrap(scope), &args, true, rv);
        }

        /// Calls [`HostInterceptor::keys`], and sets the call's return value
        /// to the keys it lists that are array indices if `indices`, else to
        /// the others; or throws what it throws, or an `Error` if it panics.
        fn keys<'s, T: HostInterceptor>(
            cx: &mut Scope<'s, '_>,
            args: &v8::PropertyCallbackArguments<'s>,
            indices: bool,
            mut rv: v8::ReturnValue<v8::Array>,
        ) {
            /// The index `key` is, if it's an array index, which V8 passes to
            /// the indexed interceptors, rather than the named ones.
            fn array_index(key: &str) -> Option<u32> {
                let index: u32 = key.parse().ok()?;
                (index != u32::MAX && index.to_string() == key).then_some(index)
            }

            // SAFETY: as in `get`.
            let holder = unsafe { holder::<T>(cx, args) };
            let keys = match cx.catch(|cx| holder.keys(cx)) {
                Ok(keys) => keys,
                Err(exception) => {
                    cx.0.throw_exception(exception.0);
                    return;
                }
            };
            let scope = &cx.0;
            let keys: Vec<v8::Local<v8::Value>> = keys
                .iter()
                .filter_map(|key| match (indices, array_index(key)) {
                    (true, Some(index)) => {
                        Some(v8::Integer::new_from_unsigned(scope, index).into())
                    }
                    (false, None) => v8::String::new(scope, key).map(Into::into),
                    _ => None,
                })
                .collect();
            rv.set(v8::Array::new_with_elements(scope, &keys));
        }

        /// The `T` of the host object an interceptor was called for.
        ///
        /// # Safety
        ///
        /// `args` must be those of a call to an interceptor of a class of
        /// `T`s.
        unsafe fn holder<'a, T: 'static>(
            cx: &mut Scope,
            args: &v8::PropertyCallbackArguments,
        ) -> &'a T {
            // SAFETY: the holder, an object of the class, wraps a `T`, and
            // stays alive while the interceptor runs.
            unsafe { JSWrappedObject::unwrap(&mut cx.0, args.holder()) }
        }

        /// The name of the property an interceptor was called for, if it's a
        /// string: in `buffer` if it fits, as most do, or else allocated.
        /// Symbols aren't intercepted (`ONLY_INTERCEPT_STRINGS`).
        fn property_name<'a>(
            cx: &mut Scope,
            key: v8::Local<v8::Name>,
            buffer: &'a mut [MaybeUninit<u8>; NAME_BUFFER],
        ) -> Option<Cow<'a, str>> {
            let key = v8::Local::<v8::String>::try_from(key).ok()?;
            Some(key.to_rust_cow_lossy(&mut cx.0, buffer))
        }

        let mut members = Members::new();
        declare(&mut members);
        let data = self.class_data(&mut members.list);
        let class = self.template(name, members.list);
        let scope = &mut self.0;
        let instance = class.instance_template(scope);
        if T::INTERCEPT_NAMED_GET || T::INTERCEPT_NAMED_SET || T::INTERCEPT_NAMED_KEYS {
            let mut config = v8::NamedPropertyHandlerConfiguration::new()
                .flags(v8::PropertyHandlerFlags::ONLY_INTERCEPT_STRINGS);
            if T::INTERCEPT_NAMED_GET {
                config = config.getter(named_get::<T>);
            }
            if T::INTERCEPT_NAMED_SET {
                config = config.setter(named_set::<T>);
            }
            if T::INTERCEPT_NAMED_KEYS {
                config = config.enumerator(named_keys::<T>);
            }
            instance.set_named_property_handler(config);
        }
        if T::INTERCEPT_INDEXED_GET || T::INTERCEPT_INDEXED_SET || T::INTERCEPT_INDEXED_KEYS {
            let mut config = v8::IndexedPropertyHandlerConfiguration::new();
            if T::INTERCEPT_INDEXED_GET {
                config = config.getter(indexed_get::<T>);
            }
            if T::INTERCEPT_INDEXED_SET {
                config = config.setter(indexed_set::<T>);
            }
            if T::INTERCEPT_INDEXED_KEYS {
                config = config.enumerator(indexed_keys::<T>);
            }
            instance.set_indexed_property_handler(config);
        }
        Class {
            template: v8::Global::new(scope, class),
            type_id: TypeId::of::<T>(),
            data,
        }
    }

    /// A class named `name` of host objects whose Rust values are `T`s, with
    /// the members `declare` declares, and no interceptors.
    pub fn class<T: 'static>(
        &mut self,
        name: &str,
        declare: impl FnOnce(&mut Members<T>),
    ) -> Class {
        let mut members = Members::new();
        declare(&mut members);
        let data = self.class_data(&mut members.list);
        let class = self.template(name, members.list);
        Class {
            template: v8::Global::new(&self.0, class),
            type_id: TypeId::of::<T>(),
            data,
        }
    }

    /// The object that wraps the data of the class `members` declares, if it
    /// has any.
    fn class_data(&mut self, members: &mut MemberList) -> Option<v8::Global<v8::Object>> {
        let scope = &mut self.0;
        let object = members.class_data.take()?.into_object(scope);
        Some(v8::Global::new(scope, object))
    }

    /// A class's template, named `name`, with `members`: its accessors, with
    /// one function each for getting and setting, and its methods, on its
    /// prototype template; and its name as its prototype's
    /// `Symbol.toStringTag`.
    fn template(&mut self, name: &str, members: MemberList) -> v8::Local<'s, v8::FunctionTemplate> {
        let scope = &mut self.0;
        let class = v8::FunctionTemplate::builder(illegal_constructor).build(scope);
        let name = v8::String::new(scope, name).unwrap();
        class.set_class_name(name);
        // Has V8 check, for each call to a member, that the receiver is an object
        // of the class, which the callbacks rely on.
        let signature = v8::Signature::new(scope, class);
        let prototype = class.prototype_template(scope);
        // `Object.prototype.toString` names the class, as for the web's
        // classes: `[object Point]`. So does V8's description of an object
        // whose class has a `toString` of its own, which it doesn't call.
        prototype.set_with_attr(
            v8::Symbol::get_to_string_tag(scope).into(),
            name.into(),
            v8::PropertyAttribute::READ_ONLY | v8::PropertyAttribute::DONT_ENUM,
        );
        let mut accessors: Vec<(Name, [Option<v8::Local<v8::FunctionTemplate>>; 2])> = Vec::new();
        for member in members.members {
            let mut builder = v8::FunctionTemplate::builder_raw(member.call)
                .signature(signature)
                .length(member.length)
                .constructor_behavior(v8::ConstructorBehavior::Throw);
            if let Some(closure) = member.closure {
                builder = builder.data(closure.into_data(scope).into());
            }
            let function = if member.fast.is_empty() {
                builder.build(scope)
            } else {
                builder.build_fast(scope, member.fast)
            };
            let side = match member.kind {
                MemberKind::Getter => 0,
                MemberKind::Setter => 1,
                MemberKind::Method => {
                    let key = member.name.key(scope);
                    prototype.set_with_attr(key, function.into(), v8::PropertyAttribute::DONT_ENUM);
                    continue;
                }
            };
            match accessors.iter_mut().find(|(name, _)| *name == member.name) {
                Some((_, sides)) => sides[side] = Some(function),
                None => {
                    let mut sides = [None, None];
                    sides[side] = Some(function);
                    accessors.push((member.name, sides));
                }
            }
        }
        for (name, [getter, setter]) in accessors {
            let key = name.key(scope);
            prototype.set_accessor_property(key, getter, setter, v8::PropertyAttribute::NONE);
        }
        class
    }

    /// A host object of the class `class`, whose Rust value is `object`.
    ///
    /// Panics if `class` was made for another type than `T`, or if another
    /// runtime, or one that's been dropped, made it.
    pub fn instance<T: 'static>(&mut self, class: &Class, object: T) -> Value<'s> {
        assert!(
            class.type_id == TypeId::of::<T>(),
            "`class` was made for a type other than {}",
            std::any::type_name::<T>(),
        );
        let scope = &mut self.0;
        let template = v8::Local::new(scope, &class.template).instance_template(scope);
        // A class's objects have only accessors, so making one only
        // allocates, as making its constructor does, which doesn't fail: V8
        // aborts when it runs out of memory.
        let wrapper = template.new_instance(scope).unwrap();
        // The wrapper wraps a `T`, the type of the class's members, as checked
        // above.
        JSWrappedObject::wrap(scope, wrapper, object);
        Value(wrapper.into())
    }

    /// A JavaScript function that calls `f` with the arguments it's called
    /// with, and returns what `f` returns, or throws what it throws, or an
    /// `Error` if it panics. It isn't a constructor: `new` throws. `f` is
    /// dropped once the function is unreachable and the garbage collector
    /// frees it, as a host object is, or with the runtime.
    ///
    /// `f` is `Fn`: a script can call the function again while it runs, so
    /// state that changes lives in a `Cell` or `RefCell`.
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
            // wraps an `F`, if it needs storage, which it keeps alive while
            // it runs.
            let f = unsafe { JSWrappedObject::<F>::closure(&mut cx.0, args.data()) };
            cx.callback(|cx| {
                rv.set(f(cx, Arguments::new(args))?.0);
                Ok(())
            });
        }

        let scope = &mut self.0;
        let mut builder =
            v8::Function::builder(call::<F>).constructor_behavior(v8::ConstructorBehavior::Throw);
        // V8 wraps only objects of templates, not functions, so an object
        // made to be the function's data wraps its closure, if it needs
        // storage: a function keeps its data alive.
        if let Some(data) = JSWrappedObject::data(scope, f) {
            builder = builder.data(data.into());
        }
        // Making a function without a prototype or properties only
        // allocates, which doesn't fail: V8 aborts when it runs out of memory.
        Value(builder.build(scope).unwrap().into())
    }
}

impl<'s> Value<'s> {
    /// The value if it's a host object of the type `T`, which stays alive
    /// for as long as the scope.
    pub fn as_host<T: 'static>(self, cx: &mut Scope<'s, '_>) -> Option<&'s T> {
        // SAFETY: the scope keeps the value alive.
        unsafe { host_ref(&mut cx.0, self.0) }
    }

    /// The data of the class whose constructor ([`Class::constructor`]) the
    /// value is, if it's a `D` ([`Members::class_data`]), which stays alive
    /// for as long as the scope.
    pub fn as_class_data<D: 'static>(self, cx: &mut Scope<'s, '_>) -> Option<&'s D> {
        let function = v8::Local::<v8::Function>::try_from(self.0).ok()?;
        let scope = &mut cx.0;
        let key = RuntimeHandles::class_data_key(scope);
        let data = function.get_private(scope, key)?;
        // SAFETY: the function, which the scope keeps alive, keeps its data
        // alive, as scripts can't change a private property.
        unsafe { host_ref(scope, data) }
    }
}

/// `value`'s Rust value, if it's a host object whose Rust value is a `T`.
///
/// # Safety
///
/// `value` must stay alive for `'a`, as a scope keeps its values alive.
unsafe fn host_ref<'a, T: 'static>(
    isolate: &mut v8::Isolate,
    value: v8::Local<v8::Value>,
) -> Option<&'a T> {
    let object = v8::Local::<v8::Object>::try_from(value).ok()?;
    if !object.is_api_wrapper() {
        return None;
    }
    // SAFETY: `object` is an API wrapper, which keeps what it wraps alive
    // while it's alive, for `'a`.
    unsafe { JSWrappedObject::try_unwrap(isolate, object) }
}

/// The C++ object a host object or a function's data wraps, as V8 calls it: a
/// garbage-collected object in V8's C++ heap (cppgc), which holds the Rust
/// value, and drops it when the garbage collector sweeps it.
///
/// It holds no pointers the garbage collector traces: a Rust value can't hold
/// JavaScript values, as none of V8's types are in this crate's API.
///
/// The collector frees wrappables only in major collections: minor
/// (young-generation) collections free their wrappers, but not the
/// wrappables. It sweeps them at the end of a collection, in a task
/// ([`Runtime::run_tasks`](crate::Runtime::run_tasks)), or when V8
/// allocates, which can be during a call to this crate, with other Rust code
/// on the stack; but always on the runtime's thread, as cppgc runs
/// destructors on the heap's own thread.
///
/// Every wrappable is aligned to 16 bytes, the most cppgc allows, so that its
/// first field, its value's type, is at the same place in its allocation
/// whatever the value's type: rusty_v8 puts it after a header of its own, at
/// the offset its alignment gives. That lets
/// [`try_unwrap`](JSWrappedObject::try_unwrap) read it from any wrappable.
#[repr(C, align(16))]
struct JSWrappedObject<T> {
    /// The value's type.
    type_id: TypeId,
    // Dropped in `Drop`.
    value: ManuallyDrop<T>,
}

impl<T: 'static> JSWrappedObject<T> {
    /// Has `wrapper`, an object of a template, wrap `value`, which the garbage
    /// collector then keeps alive for as long as `wrapper`.
    fn wrap(scope: &mut v8::PinScope, wrapper: v8::Local<v8::Object>, value: T) {
        const {
            assert!(
                mem::align_of::<Self>() == 16,
                "a host object's or a closure's alignment is at most 16 bytes",
            )
        };
        // Only objects of templates' classes, which V8 calls API wrappers, can
        // wrap a wrappable: V8 would accept another object, but not keep the
        // wrappable alive.
        debug_assert!(wrapper.is_api_wrapper());
        let wrappable = JSWrappedObject {
            type_id: TypeId::of::<T>(),
            value: ManuallyDrop::new(value),
        };
        // V8 gives each isolate a C++ heap of its own.
        let heap = scope.get_cpp_heap().unwrap();
        // SAFETY: the wrappable's pointer stays on the stack, which the
        // collector scans, until `wrapper` wraps it.
        let wrappable = unsafe { v8::cppgc::make_garbage_collected(heap, wrappable) };
        // SAFETY: only `JSWrappedObject`s are wrapped with this tag.
        unsafe { v8::Object::wrap::<WRAPPABLE_TAG, Self>(scope, wrapper, &wrappable) };
    }

    /// The value `object` wraps.
    ///
    /// # Safety
    ///
    /// `object` must wrap a `JSWrappedObject<T>`, which it keeps alive for
    /// `'a`.
    unsafe fn unwrap<'a>(isolate: &mut v8::Isolate, object: v8::Local<v8::Object>) -> &'a T {
        // SAFETY: the caller's.
        let wrappable = unsafe { v8::Object::unwrap::<WRAPPABLE_TAG, Self>(isolate, object) };
        let wrappable = wrappable.expect("a host object or a data object wraps a wrappable");
        // SAFETY: the caller's.
        unsafe { &(*(wrappable.as_ref() as *const Self)).value }
    }

    /// The value `object` wraps, if it wraps a `T`.
    ///
    /// # Safety
    ///
    /// `object` must be an API wrapper (`v8::Object::is_api_wrapper`), as V8
    /// reads the wrappable's slot of any object as if it were one, and keep
    /// what it wraps alive for `'a`.
    unsafe fn try_unwrap<'a>(
        isolate: &mut v8::Isolate,
        object: v8::Local<v8::Object>,
    ) -> Option<&'a T> {
        // SAFETY: the caller's; and any wrappable can be read as a
        // `JSWrappedObject<()>` for its type, which it begins with, at the
        // same offset whatever the value's type.
        let wrappable =
            unsafe { v8::Object::unwrap::<WRAPPABLE_TAG, JSWrappedObject<()>>(isolate, object)? };
        // SAFETY: as above.
        let wrappable = unsafe { wrappable.as_ref() } as *const JSWrappedObject<()>;
        // SAFETY: as above.
        if unsafe { (*wrappable).type_id } != TypeId::of::<T>() {
            return None;
        }
        // SAFETY: it's a `JSWrappedObject<T>`, which the caller keeps alive.
        Some(unsafe { &(*(wrappable as *const Self)).value })
    }

    /// Whether a function's or a member's closure of the type `T` needs no
    /// storage: it captures nothing (zero-sized) and has nothing to drop. Such a
    /// closure isn't stored: its callbacks make a `&T` from a dangling pointer,
    /// which is valid because `T` is zero-sized, instead of reading it from a
    /// wrappable, and its function has no data.
    const fn needs_no_storage() -> bool {
        mem::size_of::<T>() == 0 && !mem::needs_drop::<T>()
    }

    /// An object made to wrap `closure`, as a function's or a member's data,
    /// unless it needs no storage ([`needs_no_storage`](Self::needs_no_storage)).
    fn data<'s>(scope: &mut v8::PinScope<'s, '_>, closure: T) -> Option<v8::Local<'s, v8::Object>> {
        if Self::needs_no_storage() {
            return None;
        }
        Some(Self::object(scope, closure))
    }

    /// An object made to wrap `value`.
    fn object<'s>(scope: &mut v8::PinScope<'s, '_>, value: T) -> v8::Local<'s, v8::Object> {
        let templates = scope.get_slot::<RuntimeHandles>().unwrap();
        let template = match &templates.data {
            Some(template) => v8::Local::new(scope, template),
            None => {
                // Of a class, as only objects of templates' classes can be
                // wrappers.
                let class = v8::FunctionTemplate::builder(illegal_constructor).build(scope);
                let template = class.instance_template(scope);
                let global = v8::Global::new(scope, template);
                scope.get_slot_mut::<RuntimeHandles>().unwrap().data = Some(global);
                template
            }
        };
        // Making an object of a template without properties only allocates,
        // which doesn't fail: V8 aborts when it runs out of memory.
        let object = template.new_instance(scope).unwrap();
        Self::wrap(scope, object, value);
        object
    }

    /// A function's or a member's closure, from its data: made from a
    /// dangling pointer if it needs no storage
    /// ([`needs_no_storage`](Self::needs_no_storage)), or else read from the
    /// wrappable the data wraps.
    ///
    /// # Safety
    ///
    /// Unless `T` needs no storage, `data` must wrap a `JSWrappedObject<T>`,
    /// which it keeps alive for `'a`.
    unsafe fn closure<'a>(isolate: &mut v8::Isolate, data: v8::Local<v8::Value>) -> &'a T {
        if Self::needs_no_storage() {
            // SAFETY: a `T` takes no memory, and there are no others.
            return unsafe { NonNull::<T>::dangling().as_ref() };
        }
        let data = v8::Local::<v8::Object>::try_from(data).expect("the data is an object");
        // SAFETY: the caller's.
        unsafe { Self::unwrap(isolate, data) }
    }
}

impl<T> Drop for JSWrappedObject<T> {
    fn drop(&mut self) {
        // The value's `Drop` runs during garbage collection, which calls this
        // from C++, where a panic can't unwind.
        let _ = panic::catch_unwind(AssertUnwindSafe(|| {
            // SAFETY: a wrappable is dropped once, and nothing uses its value
            // after: its wrapper is gone.
            unsafe { ManuallyDrop::drop(&mut self.value) }
        }));
    }
}

// SAFETY: a wrappable holds no pointers the collector traces.
unsafe impl<T> v8::cppgc::GarbageCollected for JSWrappedObject<T> {
    fn trace(&self, _: &mut v8::cppgc::Visitor) {}

    fn get_name(&self) -> &'static CStr {
        c"dust_v8::JSWrappedObject"
    }
}

impl<'s> Scope<'s, '_> {
    /// Runs `f`, a call to a host object or a function, and returns what it
    /// returns, or an `Error` if it panics.
    fn catch<R>(
        &mut self,
        f: impl FnOnce(&mut Self) -> Result<R, Exception<'s>>,
    ) -> Result<R, Exception<'s>> {
        match panic::catch_unwind(AssertUnwindSafe(|| f(&mut *self))) {
            Ok(result) => result,
            Err(panic) => Err(Error::from_panic(panic).to_exception(self)),
        }
    }

    /// Runs `f`, a callback's call to Rust code, and throws what it returns as
    /// an error, or an `Error` if it panics.
    fn callback(&mut self, f: impl FnOnce(&mut Self) -> Result<(), Exception<'s>>) {
        if let Err(exception) = self.catch(f) {
            self.0.throw_exception(exception.0);
        }
    }
}

/// The handles a runtime makes once and keeps, in a slot of its isolate,
/// each made the first time it's needed.
#[derive(Default)]
pub(crate) struct RuntimeHandles {
    /// The template of functions', members' and classes' data, objects that
    /// only wrap their wrappables.
    data: Option<v8::Global<v8::ObjectTemplate>>,
    /// The key of the private property of a class's constructor that holds
    /// its data ([`RuntimeHandles::class_data_key`]).
    class_data_key: Option<v8::Global<v8::Private>>,
}

impl RuntimeHandles {
    /// The private key under which a class's constructor holds the object
    /// that wraps its data, which scripts can't read or change.
    fn class_data_key<'s>(scope: &mut v8::PinScope<'s, '_>) -> v8::Local<'s, v8::Private> {
        if let Some(key) = &scope.get_slot::<RuntimeHandles>().unwrap().class_data_key {
            return v8::Local::new(scope, key);
        }
        let name = v8::String::new(scope, "dust_v8::class_data").unwrap();
        let key = v8::Private::new(scope, Some(name));
        let global = v8::Global::new(scope, key);
        scope
            .get_slot_mut::<RuntimeHandles>()
            .unwrap()
            .class_data_key = Some(global);
        key
    }
}

/// Stops scripts from constructing this host object directly.
/// In JavaScript, you can do this:
/// ```js
/// const anotherInstance = new literallyAnyObject.constructor();
/// ```
/// This will use the constructor of that object to create a new, empty instance.
/// Clearly we wouldn't want this for host objects that are meant to be created only by Rust.
fn illegal_constructor<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    _: v8::FunctionCallbackArguments<'s>,
    _: v8::ReturnValue<'s, v8::Value>,
) {
    let error = Scope::wrap(scope).type_error("Illegal constructor");
    scope.throw_exception(error.0);
}

/// A member's name ([`Members`]): a string, as `&'static str` and `String`
/// convert to, or a [`Symbol`], as `&Symbol` does, which scripts name only if
/// they're given it.
#[derive(Clone, PartialEq)]
pub struct Name(NameKind);

#[derive(Clone, PartialEq)]
enum NameKind {
    String(Cow<'static, str>),
    Symbol(v8::Global<v8::Symbol>),
}

impl Name {
    /// The name as a property key.
    fn key<'s>(&self, scope: &mut v8::PinScope<'s, '_>) -> v8::Local<'s, v8::Name> {
        match &self.0 {
            // An ASCII `&'static str` is a string V8 reads where it is,
            // rather than copying it.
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

/// A JavaScript symbol that Rust keeps, for as long as the runtime that made it
/// ([`Scope::symbol`]), and gives scripts as a value in any of its contexts
/// ([`Symbol::value`]). Rust names class members with one that only the
/// scripts it gives it to can name.
#[derive(Clone)]
pub struct Symbol(v8::Global<v8::Symbol>);

impl Symbol {
    /// The symbol, for scripts.
    pub fn value<'s>(&self, cx: &mut Scope<'s, '_>) -> Value<'s> {
        Value(v8::Local::new(&cx.0, &self.0).into())
    }
}

impl<'s> Scope<'s, '_> {
    /// A new symbol, unique, whose description is `description`.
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
