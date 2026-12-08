//! Host objects: JavaScript objects whose properties are implemented in Rust;
//! and JavaScript functions made from Rust closures.
//!
//! Each type of host object has a class of its own, made with its first
//! object from the members the type declares ([`HostObject::members`]):
//! accessors and methods, which V8 calls without going through the object's
//! interceptors; and interceptors, through which V8 calls the type's
//! [`HostObject`] methods for the other properties. A class can also be made
//! at runtime, from members known only then ([`Scope::class`]).
//!
//! V8 calls generic functions here, monomorphized for the type: the
//! interceptors, and each member's callbacks, generic over its closure's type.
//! Being generic, they're compiled in the crate that uses the type, so they
//! call V8 only through functions compiled here; and as each such call goes
//! through a stub and can't be inlined, each callback makes one: to
//! one function here for its kind of callback ([`slow_member`],
//! [`slow_typed`], `slow_function`, and the interceptors' `intercept_get`,
//! `intercept_set` and `intercept_keys`, in [`HostType::of`]), which opens the callback's scope, reads V8's
//! arguments, calls back into the generic code once, through a `dyn FnMut`,
//! and sets the return value.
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
use std::collections::HashMap;
use std::ffi::{CStr, c_void};
use std::marker::PhantomData;
use std::mem::{self, ManuallyDrop, MaybeUninit};
use std::panic::{self, AssertUnwindSafe};
use std::pin::{Pin, pin};
use std::ptr::NonNull;

use smallvec::SmallVec;
use v8::fast_api::{
    CFunction, CFunctionInfo, CTypeInfo, FastApiCallbackOptions, Int64Representation, Type,
};

use crate::{Exception, Scope, Value};

/// The tag of the pointer to a wrappable in its wrapper.
const WRAPPABLE_TAG: u16 = 1;

/// The longest property name, in bytes of UTF-8, that an interceptor reads
/// without allocating.
const NAME_BUFFER: usize = 128;

/// A JavaScript object whose properties are implemented in Rust.
///
/// Its class has the members the type declares ([`members`](Self::members)),
/// which V8 calls directly; for the other properties, if the class has
/// interceptors, a script that reads, writes or lists them calls
/// [`get`](Self::get), [`set`](Self::set) and [`keys`](Self::keys). Each of
/// those can decline a property, which V8 then looks up as it would on an
/// ordinary object: among the object's own properties, then its prototype's,
/// such as `toString`.
///
/// The object is made with [`Scope::object`], and dropped once it's
/// unreachable and the garbage collector frees it, or with its runtime. The
/// collector frees host objects only in major collections, which V8 runs as
/// the heap grows, and in
/// [`Runtime::collect_garbage`](crate::Runtime::collect_garbage); and drops
/// them as it sweeps, which can happen during any call to this crate that
/// has V8 allocate, so their `Drop` can run while other Rust code is in the
/// middle of a call.
///
/// The methods and members take `&self`: a script can call them again on the
/// same object while one of them runs, so state that changes lives in a
/// `Cell` or `RefCell`.
pub trait HostObject: 'static {
    /// Declares the members of the type's class, once per runtime, with its
    /// first object. The default declares none, and has interceptors call
    /// [`get`](Self::get), [`set`](Self::set) and [`keys`](Self::keys) for
    /// every property ([`Members::named`], [`Members::indexed`]).
    fn members(members: &mut Members<Self>)
    where
        Self: Sized,
    {
        members.enable_named_property_interceptor();
        members.enable_indexed_property_interceptor();
    }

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

/// The members of a class of host objects of the type `T`, as declared in
/// [`HostType::members`].
///
/// A member declared with [`getter`](Self::getter),
/// [`setter`](Self::setter) or [`method`](Self::method) may take
/// [`Primitive`] arguments, and returns an instance of [`Returns`].
/// This allows V8 to call it directly from optimized code as a fast API
/// call, which is many times faster than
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
    pub fn getter<F, R>(&mut self, name: &str, get: F)
    where
        F: Fn(&T) -> R + 'static,
        R: Returns,
    {
        let member = sealed::Method::<T, (R, ())>::member(get, name, MemberKind::Getter);
        self.list.members.push(member);
    }

    /// An accessor named `name` whose setter calls `set` with the value
    /// assigned. What `set` returns is ignored, as JavaScript ignores what a
    /// setter returns.
    pub fn setter<F, A, R>(&mut self, name: &str, set: F)
    where
        F: Fn(&T, A) -> R + 'static,
        A: Primitive,
        R: Returns,
    {
        let member = sealed::Method::<T, (R, (A,))>::member(set, name, MemberKind::Setter);
        self.list.members.push(member);
    }

    /// A method named `name`: a closure that takes the object and up to six
    /// [`Primitive`]s, with its parameter types annotated, such as
    /// `|point: &Point, factor: f64| point.scale(factor)`.
    pub fn method<A>(&mut self, name: &str, method: impl Method<T, A>) {
        let member = method.member(name, MemberKind::Method);
        self.list.members.push(member);
    }

    /// An accessor named `name` that reads as what `get` returns, or throws
    /// what it throws.
    pub fn js_getter<F>(&mut self, name: &str, get: F)
    where
        F: for<'s> Fn(&T, &mut Scope<'s, '_>) -> Result<Value<'s>, Exception<'s>> + 'static,
    {
        unsafe extern "C" fn call<T: 'static, F>(info: *const v8::FunctionCallbackInfo)
        where
            F: for<'s> Fn(&T, &mut Scope<'s, '_>) -> Result<Value<'s>, Exception<'s>> + 'static,
        {
            let data = !JSWrappedObject::needs_no_storage::<F>();
            // SAFETY: V8 calls it only as the getter of an object of `T`'s
            // class, whose data wraps `F` if it needs storage.
            unsafe {
                slow_member(info, data, &mut |cx, this, data, _| {
                    let (this, f) = member::<T, F>(this, data);
                    f(this, cx).into()
                })
            }
        }

        let member = Member::new(name, MemberKind::Getter, call::<T, F>, &[], 0, get);
        self.list.members.push(member);
    }

    /// An accessor named `name` whose setter calls `set` with the value
    /// assigned, and throws what it throws.
    pub fn js_setter<F>(&mut self, name: &str, set: F)
    where
        F: for<'s> Fn(&T, &mut Scope<'s, '_>, Value<'s>) -> Result<(), Exception<'s>> + 'static,
    {
        unsafe extern "C" fn call<T: 'static, F>(info: *const v8::FunctionCallbackInfo)
        where
            F: for<'s> Fn(&T, &mut Scope<'s, '_>, Value<'s>) -> Result<(), Exception<'s>> + 'static,
        {
            let data = !JSWrappedObject::needs_no_storage::<F>();
            // SAFETY: V8 calls it only as the setter of an object of `T`'s
            // class, whose data wraps `F` if it needs storage.
            unsafe {
                slow_member(info, data, &mut |cx, this, data, args| {
                    let (this, f) = member::<T, F>(this, data);
                    let value = match args.first() {
                        Some(&value) => value,
                        None => cx.undefined(),
                    };
                    match f(this, cx, value) {
                        Ok(()) => Returned::Nothing,
                        Err(exception) => Returned::Exception(exception),
                    }
                })
            }
        }

        let member = Member::new(name, MemberKind::Setter, call::<T, F>, &[], 1, set);
        self.list.members.push(member);
    }

    /// A method named `name`, which calls `method` with the arguments it's
    /// called with, and returns what it returns, or throws what it throws.
    pub fn js_method<F>(&mut self, name: &str, method: F)
    where
        F: for<'s> Fn(&T, &mut Scope<'s, '_>, &[Value<'s>]) -> Result<Value<'s>, Exception<'s>>
            + 'static,
    {
        unsafe extern "C" fn call<T: 'static, F>(info: *const v8::FunctionCallbackInfo)
        where
            F: for<'s> Fn(&T, &mut Scope<'s, '_>, &[Value<'s>]) -> Result<Value<'s>, Exception<'s>>
                + 'static,
        {
            let data = !JSWrappedObject::needs_no_storage::<F>();
            // SAFETY: V8 calls it only as a method of an object of `T`'s
            // class, whose data wraps `F` if it needs storage.
            unsafe {
                slow_member(info, data, &mut |cx, this, data, args| {
                    let (this, f) = member::<T, F>(this, data);
                    f(this, cx, args).into()
                })
            }
        }

        let member = Member::new(name, MemberKind::Method, call::<T, F>, &[], 0, method);
        self.list.members.push(member);
    }
}

impl<T: HostObject> Members<T> {
    /// Adds a named property interceptor, which calls the type's
    /// [`HostObject`] methods for the properties whose keys aren't array
    /// indices. V8 then calls it first for every such property, members
    /// included, and calls no member through its fast callback.
    pub fn enable_named_property_interceptor(&mut self) {
        self.list.named_property_interceptor_enabled = true;
    }

    /// Adds an indexed property interceptor, which calls the type's
    /// [`HostObject`] methods for the properties whose keys are array
    /// indices, such as a list's elements. It doesn't slow down the members.
    pub fn enable_indexed_property_interceptor(&mut self) {
        self.list.indexed_property_interceptor_enabled = true;
    }
}

/// A method of `T`'s objects whose arguments and result are primitives
/// ([`Members::method`]): a closure that takes a `&T` and up to six
/// [`Primitive`]s, and returns what [`Returns`] allows. `A` distinguishes the
/// implementations for each signature.
pub trait Method<T, A>: sealed::Method<T, A> {}

impl<T, A, F: sealed::Method<T, A>> Method<T, A> for F {}

/// An argument type of a member with a fast callback: `bool`, `i32`, `u32`,
/// `f32` or `f64`. A script's argument is converted to it by JavaScript's
/// `ToBoolean`, `ToInt32` (as `x | 0` does), `ToUint32` (as `x >>> 0` does)
/// or `ToNumber`, which can run the script's code, such as its `valueOf`.
pub trait Primitive: sealed::Primitive {}

/// The result type of a member with a fast callback: a [`Primitive`], or
/// `()`, or either in a `Result` with an [`Error`] to throw.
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

    /// The JavaScript error object to throw.
    fn to_exception<'s>(&self, cx: &mut Scope<'s, '_>) -> Exception<'s> {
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

        /// It, as a slow callback returns it.
        fn returned<'s>(self) -> Returned<'s>;
    }

    pub trait Primitive: Output {
        /// Its type, which [`slow_typed`] converts an argument to.
        const KIND: Kind;

        /// It, from the argument [`slow_typed`] converted to it.
        fn from_converted(converted: Converted) -> Self;
    }

    pub trait Returns: 'static {
        type Ok: Output;
        fn into_result(self) -> Result<Self::Ok, Error>;
    }

    pub trait Method<T, A> {
        /// The member, named `name`, of the kind `kind`.
        fn member(self, name: &str, kind: MemberKind) -> Member;
    }

    /// A member of a class.
    pub struct Member {
        pub(super) name: String,
        pub(super) kind: MemberKind,
        /// The slow callback, which V8 calls from code it hasn't optimized.
        pub(super) call: v8::FunctionCallback,
        /// The fast callbacks, which V8 calls from optimized code, if any.
        pub(super) fast: &'static [CFunction],
        /// The number of arguments it takes.
        pub(super) length: i32,
        /// The closure, unless it needs no storage: its function's data.
        pub(super) closure: Option<JSWrappedObject>,
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    pub enum MemberKind {
        Getter,
        Setter,
        Method,
    }

    /// The type of a [`Primitive`], which [`slow_typed`] converts an argument
    /// to.
    #[derive(Clone, Copy)]
    pub enum Kind {
        Bool,
        Int32,
        Uint32,
        Float32,
        Float64,
    }

    /// An argument [`slow_typed`] converted to a [`Primitive`].
    #[derive(Clone, Copy)]
    pub enum Converted {
        Bool(bool),
        Int32(i32),
        Uint32(u32),
        Float32(f32),
        Float64(f64),
    }

    /// What a slow callback's closure returns, for [`finish`] to set as the
    /// call's return value, or to throw.
    pub enum Returned<'s> {
        Value(Value<'s>),
        Bool(bool),
        Int32(i32),
        Uint32(u32),
        Number(f64),
        /// `undefined`.
        Nothing,
        Exception(Exception<'s>),
        Error(Error),
    }
}

use sealed::{Converted, Kind, Member, MemberKind, Returned};

impl<'s> From<Result<Value<'s>, Exception<'s>>> for Returned<'s> {
    #[inline]
    fn from(result: Result<Value<'s>, Exception<'s>>) -> Returned<'s> {
        match result {
            Ok(value) => Returned::Value(value),
            Err(exception) => Returned::Exception(exception),
        }
    }
}

impl Kind {
    /// `value`, converted as V8 converts it for a fast call, or `None` if
    /// converting it threw.
    fn convert<'s>(self, cx: &mut Scope<'s, '_>, value: Value<'s>) -> Option<Converted> {
        let (value, scope) = (value.0, &cx.0);
        Some(match self {
            Kind::Bool => Converted::Bool(value.boolean_value(scope)),
            Kind::Int32 => Converted::Int32(value.int32_value(scope)?),
            Kind::Uint32 => Converted::Uint32(value.uint32_value(scope)?),
            Kind::Float32 => Converted::Float32(value.number_value(scope)? as f32),
            Kind::Float64 => Converted::Float64(value.number_value(scope)?),
        })
    }
}

impl sealed::Output for () {
    const TYPE: CTypeInfo = Type::Void.as_info();

    #[inline]
    fn returned<'s>(self) -> Returned<'s> {
        Returned::Nothing
    }
}

/// Implements [`Primitive`] for each type, given its name in V8's fast call
/// types, [`Kind`] and [`Converted`], and in [`Returned`]. Their methods are
/// `#[inline]`, as they don't call V8, so that the generic callbacks that call
/// them don't call into this crate to.
macro_rules! primitive {
    ($($type:ty: $kind:ident, $returned:ident;)*) => {$(
        impl Primitive for $type {}

        impl sealed::Output for $type {
            const TYPE: CTypeInfo = Type::$kind.as_info();

            #[inline]
            fn returned<'s>(self) -> Returned<'s> {
                Returned::$returned(self.into())
            }
        }

        impl sealed::Primitive for $type {
            const KIND: Kind = Kind::$kind;

            #[inline]
            fn from_converted(converted: Converted) -> Self {
                match converted {
                    Converted::$kind(value) => value,
                    _ => unreachable!("converted to its kind"),
                }
            }
        }
    )*};
}

primitive! {
    bool: Bool, Bool;
    i32: Int32, Int32;
    u32: Uint32, Uint32;
    f32: Float32, Number;
    f64: Float64, Number;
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
/// arguments: their fast and slow callbacks, and the fast callback's type
/// information.
macro_rules! method {
    ($($arg:ident: $type:ident),*) => {
        impl<T: 'static, F, R, $($type),*> sealed::Method<T, (R, ($($type,)*))> for F
        where
            F: Fn(&T, $($type),*) -> R + 'static,
            R: Returns,
            $($type: Primitive,)*
        {
            fn member(self, name: &str, kind: MemberKind) -> Member {
                // SAFETY (both): V8 calls them only as members of `T`'s
                // class, whose data wraps `F` if it needs storage, with these
                // arguments.
                unsafe extern "C" fn slow<T: 'static, F, R, $($type),*>(
                    info: *const v8::FunctionCallbackInfo,
                ) where
                    F: Fn(&T, $($type),*) -> R + 'static,
                    R: Returns,
                    $($type: Primitive,)*
                {
                    let data = !JSWrappedObject::needs_no_storage::<F>();
                    let kinds = Callbacks::<T, F, R, $($type),*>::KINDS;
                    unsafe {
                        slow_typed(info, data, kinds, &mut |this, data, converted| {
                            let (this, f) = member::<T, F>(this, data);
                            #[allow(unused_mut, unused_variables)]
                            let mut converted = converted.iter().copied();
                            $(
                                let $arg = <$type as sealed::Primitive>::from_converted(
                                    converted.next().unwrap(),
                                );
                            )*
                            match sealed::Returns::into_result(f(this, $($arg),*)) {
                                Ok(value) => sealed::Output::returned(value),
                                Err(error) => Returned::Error(error),
                            }
                        })
                    }
                }

                unsafe extern "C" fn fast<T: 'static, F, R, $($type),*>(
                    receiver: v8::Local<v8::Object>,
                    $($arg: $type,)*
                    options: *mut FastApiCallbackOptions,
                ) -> <R as sealed::Returns>::Ok
                where
                    F: Fn(&T, $($type),*) -> R + 'static,
                    R: Returns,
                    $($type: Primitive,)*
                {
                    let needs_data = !JSWrappedObject::needs_no_storage::<F>();
                    let (this, data) = unsafe { fast_values(receiver, options, needs_data) };
                    let (this, f) = unsafe {
                        (this.cast::<T>().as_ref(), JSWrappedObject::closure::<F>(|| data))
                    };
                    unsafe { return_fast(options, || f(this, $($arg),*)) }
                }

                /// The types the slow callback converts the arguments to, and
                /// the fast callback and its type information, which V8 keeps
                /// for as long as the class exists: `'static`, as references
                /// in constants are.
                struct Callbacks<T, F, R, $($type),*>(PhantomData<fn(&T, F, R, $($type),*)>);

                impl<T: 'static, F, R, $($type),*> Callbacks<T, F, R, $($type),*>
                where
                    F: Fn(&T, $($type),*) -> R + 'static,
                    R: Returns,
                    $($type: Primitive,)*
                {
                    const KINDS: &'static [Kind] = &[$(<$type as sealed::Primitive>::KIND),*];
                    const INFO: CFunctionInfo = CFunctionInfo::new(
                        <<R as sealed::Returns>::Ok as sealed::Output>::TYPE,
                        &[
                            Type::V8Value.as_info(),
                            $(<$type as sealed::Output>::TYPE,)*
                            Type::CallbackOptions.as_info(),
                        ],
                        Int64Representation::Number,
                    );
                    const FUNCTIONS: &'static [CFunction] = &[CFunction::new(
                        fast::<T, F, R, $($type),*> as *const c_void,
                        &Self::INFO,
                    )];
                }

                let length = <[&str]>::len(&[$(stringify!($arg)),*]) as i32;
                let fast = Callbacks::<T, F, R, $($type),*>::FUNCTIONS;
                Member::new(name, kind, slow::<T, F, R, $($type),*>, fast, length, self)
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

/// The Rust values in the wrappables of a fast call's receiver and, if
/// `data`, of its data, else a dangling pointer: from one call into this
/// crate.
///
/// # Safety
///
/// `options` must be what V8 passed the fast call that's running, of a
/// member, whose signature has V8 check that `receiver` is an object of the
/// member's class: a wrapper, which stays alive while the call runs; and
/// whose data, if `data`, is an object that wraps its closure's wrappable,
/// which lives as long as the member.
unsafe fn fast_values(
    receiver: v8::Local<v8::Object>,
    options: *mut FastApiCallbackOptions,
    data: bool,
) -> (NonNull<()>, NonNull<()>) {
    // SAFETY: the caller's.
    let options = unsafe { &mut *options };
    let data = data.then(|| v8::Local::<v8::Object>::try_from(options.data).unwrap());
    // SAFETY: the caller's.
    let isolate = unsafe { options.isolate_unchecked_mut() };
    // SAFETY: the caller's.
    let receiver = unsafe { JSWrappedObject::unwrapping(isolate, receiver) };
    let receiver = receiver
        .expect("a member's receiver wraps a wrappable")
        .value;
    let data = data.map_or(NonNull::dangling(), |data| {
        // SAFETY: the caller's.
        let data = unsafe { JSWrappedObject::unwrapping(isolate, data) };
        data.expect("a member's data wraps a wrappable").value
    });
    (receiver, data)
}

/// A class's members, as declared in [`HostType::members`]
#[derive(Default)]
struct MemberList {
    members: Vec<Member>,
    /// Whether the class has a named property interceptor.
    named_property_interceptor_enabled: bool,
    /// Whether the class has an indexed property interceptor.
    indexed_property_interceptor_enabled: bool,
}

impl Member {
    fn new<F: 'static>(
        name: &str,
        kind: MemberKind,
        call: v8::FunctionCallback,
        fast: &'static [CFunction],
        length: i32,
        closure: F,
    ) -> Member {
        let closure = JSWrappedObject::store(closure);
        Member {
            name: name.to_owned(),
            kind,
            call,
            fast,
            length,
            closure,
        }
    }
}

/// A class of host objects of the type `T`, made at runtime with the members
/// it was given ([`Scope::class`]), whose objects [`Scope::instance`] makes.
/// It can be used only in the runtime that made it, while that runtime
/// exists, but it can be dropped after it.
pub struct Class<T> {
    // Dropped in `Drop`.
    template: ManuallyDrop<v8::Global<v8::FunctionTemplate>>,
    _type: PhantomData<fn(T)>,
}

impl<T> Drop for Class<T> {
    fn drop(&mut self) {
        // SAFETY: it's not used again.
        unsafe { drop_class(&mut self.template) };
    }
}

/// Drops a class's template, in this crate, as `v8::Global`'s `Drop` calls
/// V8. Dropping a handle whose isolate is gone does nothing.
///
/// # Safety
///
/// `template` mustn't be used again.
unsafe fn drop_class(template: &mut ManuallyDrop<v8::Global<v8::FunctionTemplate>>) {
    // SAFETY: the caller's.
    unsafe { ManuallyDrop::drop(template) };
}

impl<'s> Scope<'s, '_> {
    /// A host object of the type's class ([`HostObject::members`]), whose
    /// Rust value is `object`.
    pub fn object<T: HostObject>(&mut self, object: T) -> Value<'s> {
        let class = HostType::of::<T>().template(&mut self.0);
        // SAFETY: the wrappable holds a `T`, the type of the class's members.
        unsafe { self.instantiate(class, JSWrappedObject::new(object)) }
    }

    /// A class of host objects of the type `T`, named `name`, whose members
    /// `declare` declares, rather than [`HostObject::members`]: for a type
    /// whose objects' members are known only at runtime, such as a reflected
    /// type's fields. Its interceptors, if `declare` adds them, call `T`'s
    /// [`HostObject`] methods.
    pub fn class<T: HostObject>(
        &mut self,
        name: &str,
        declare: impl FnOnce(&mut Members<T>),
    ) -> Class<T> {
        let mut members = Members::new();
        declare(&mut members);
        Class {
            template: self.class_erased(name, HostType::of::<T>(), members.list),
            _type: PhantomData,
        }
    }

    /// A class named `name` of host objects of the type `ty`, with `members`,
    /// in a handle that its `Class` drops; type-erased, as `class` is generic
    /// and this calls V8.
    fn class_erased(
        &mut self,
        name: &str,
        ty: &HostType,
        members: MemberList,
    ) -> ManuallyDrop<v8::Global<v8::FunctionTemplate>> {
        let template = ty.class(&mut self.0, name, members);
        ManuallyDrop::new(v8::Global::new(&self.0, template))
    }

    /// A host object of the class `class`, whose Rust value is `object`.
    ///
    /// Panics if another runtime, or one that's been dropped, made `class`.
    pub fn instance<T: HostObject>(&mut self, class: &Class<T>, object: T) -> Value<'s> {
        let class = self.local_class(&class.template);
        // SAFETY: the wrappable holds a `T`, the type of the class's members.
        unsafe { self.instantiate(class, JSWrappedObject::new(object)) }
    }

    /// A local handle to `class`'s template, made in this crate, as
    /// `v8::Local::new` calls V8, which `instance`, being generic, can't.
    fn local_class(
        &mut self,
        class: &v8::Global<v8::FunctionTemplate>,
    ) -> v8::Local<'s, v8::FunctionTemplate> {
        v8::Local::new(&self.0, class)
    }

    /// An object of `class`, which wraps `wrappable`.
    ///
    /// # Safety
    ///
    /// `wrappable` must hold a value of the type `class`'s members take.
    unsafe fn instantiate(
        &mut self,
        class: v8::Local<v8::FunctionTemplate>,
        wrappable: JSWrappedObject,
    ) -> Value<'s> {
        let scope = &mut self.0;
        let template = class.instance_template(scope);
        // A class's objects have only accessors, so making one only
        // allocates, as making its constructor does, which doesn't fail: V8
        // aborts when it runs out of memory.
        let wrapper = template.new_instance(scope).unwrap();
        wrappable.place_inside(scope, wrapper);
        Value(wrapper.into())
    }

    /// A JavaScript function that calls `f` with the arguments it's called
    /// with, and returns what `f` returns, or throws what it throws, or an
    /// `Error` if it panics. It isn't a constructor: `new` throws. `f` is
    /// dropped once the function is unreachable and the garbage collector
    /// frees it, as a [`HostObject`] is, or with the runtime.
    ///
    /// `f` is `Fn`: a script can call the function again while it runs, so
    /// state that changes lives in a `Cell` or `RefCell`.
    pub fn function<F>(&mut self, f: F) -> Value<'s>
    where
        F: for<'a> Fn(&mut Scope<'a, '_>, &[Value<'a>]) -> Result<Value<'a>, Exception<'a>>
            + 'static,
    {
        /// The function's callback. V8 calls it with its arguments, which it
        /// reads, and its return value, which it sets, through a
        /// [`CallbackScope`] and [`Scope`].
        ///
        /// # Safety
        ///
        /// V8 calls it only for a function made by `function_erased`, whose
        /// data, unless `F` needs no storage, wraps a wrappable of an `F`.
        unsafe extern "C" fn call<F>(info: *const v8::FunctionCallbackInfo)
        where
            F: for<'a> Fn(&mut Scope<'a, '_>, &[Value<'a>]) -> Result<Value<'a>, Exception<'a>>
                + 'static,
        {
            let data = !JSWrappedObject::needs_no_storage::<F>();
            // SAFETY: the caller's.
            unsafe {
                slow_function(info, data, &mut |cx, data, args| {
                    // SAFETY: the function's data wraps an `F`, if it needs
                    // storage, which it keeps alive while it runs.
                    let f = JSWrappedObject::closure::<F>(|| data);
                    f(cx, args).into()
                })
            }
        }

        /// A function's call, as `slow_function` makes it: given the Rust
        /// value of the data, and the arguments.
        type FunctionCall<'a> =
            dyn for<'s> FnMut(&mut Scope<'s, '_>, NonNull<()>, &[Value<'s>]) -> Returned<'s> + 'a;

        /// Runs a call V8 made to a function's callback: opens its scope, and
        /// returns, as [`finish`] does, what `f` returns, given the Rust value
        /// of the function's data if `data`, else a dangling pointer, and the
        /// arguments. As [`slow_member`] is for members, it's the one call
        /// into this crate of a function's callback.
        ///
        /// # Safety
        ///
        /// `info` must be what V8 passed the call that's running, of a
        /// function whose data, if `data`, wraps a wrappable.
        unsafe fn slow_function(
            info: *const v8::FunctionCallbackInfo,
            data: bool,
            f: &mut FunctionCall<'_>,
        ) {
            let mut callback = pin!(unsafe { CallbackScope::function(info) });
            let cx = callback.as_mut().scope();
            // SAFETY: the caller's.
            let args =
                v8::FunctionCallbackArguments::from_function_callback_info(unsafe { &*info });
            // SAFETY: the caller's.
            let data = unsafe { data_of(cx, &args, data) };
            let values = values_of(&args);
            unsafe { finish(cx, info, |cx| f(cx, data, &values)) }
        }

        // SAFETY: the wrappable, if any, holds an `F`, which `call::<F>`
        // reads it as.
        unsafe { self.function_erased(call::<F>, JSWrappedObject::store(f)) }
    }

    /// A JavaScript function whose callback is `call`, and whose closure is
    /// in `wrappable`, if it needs storage, which an object made to be its
    /// data wraps: V8 wraps only objects of templates, not functions, but a
    /// function keeps its data alive.
    ///
    /// # Safety
    ///
    /// `wrappable` must hold what `call` reads it as.
    unsafe fn function_erased(
        &mut self,
        call: v8::FunctionCallback,
        wrappable: Option<JSWrappedObject>,
    ) -> Value<'s> {
        let scope = &mut self.0;
        let mut builder =
            v8::Function::builder_raw(call).constructor_behavior(v8::ConstructorBehavior::Throw);
        if let Some(wrappable) = wrappable {
            builder = builder.data(wrappable.into_data(scope).into());
        }
        // Making a function without a prototype or properties only
        // allocates, which doesn't fail: V8 aborts when it runs out of memory.
        let function = builder.build(scope).unwrap();
        Value(function.into())
    }
}

/// A JavaScript member's call, as [`slow_member`] makes it: given the Rust
/// values of the receiver and of the data, and the arguments.
type MemberCall<'a> = dyn for<'s> FnMut(&mut Scope<'s, '_>, NonNull<()>, NonNull<()>, &[Value<'s>]) -> Returned<'s>
    + 'a;

/// A typed member's call, as [`slow_typed`] makes it: given the Rust values
/// of the receiver and of the data, and the arguments, converted.
type TypedCall<'a> = dyn FnMut(NonNull<()>, NonNull<()>, &[Converted]) -> Returned<'static> + 'a;

/// Runs a call V8 made to a JavaScript member's slow callback: opens its
/// scope, and returns, as [`finish`] does, what `f` returns, given the Rust
/// values of the receiver and, if `data`, of the data, else a dangling
/// pointer, and the arguments.
///
/// Each kind of slow callback has a function like this, which reads what its
/// callbacks need from the call, and calls back into them once: being
/// generic, they're compiled in the crates that use this one, and each of
/// their calls into this one goes through a stub and can't be inlined.
///
/// # Safety
///
/// `info` must be what V8 passed the call that's running, of a member, whose
/// signature had V8 check that the receiver is an object of its class, and
/// whose data, if `data`, wraps a wrappable.
unsafe fn slow_member(info: *const v8::FunctionCallbackInfo, data: bool, f: &mut MemberCall<'_>) {
    let mut callback = pin!(unsafe { CallbackScope::function(info) });
    let cx = callback.as_mut().scope();
    // SAFETY: the caller's.
    let args = v8::FunctionCallbackArguments::from_function_callback_info(unsafe { &*info });
    // SAFETY: the caller's.
    let (this, data) = unsafe { (wrapped(cx, args.this()), data_of(cx, &args, data)) };
    let values = values_of(&args);
    unsafe { finish(cx, info, |cx| f(cx, this, data, &values)) }
}

/// Runs a call V8 made to a typed member's slow callback, as [`slow_member`]
/// does, but with the arguments converted to the primitives `kinds` lists.
///
/// # Safety
///
/// As for [`slow_member`].
unsafe fn slow_typed(
    info: *const v8::FunctionCallbackInfo,
    data: bool,
    kinds: &[Kind],
    f: &mut TypedCall<'_>,
) {
    let mut callback = pin!(unsafe { CallbackScope::function(info) });
    let cx = callback.as_mut().scope();
    // SAFETY: the caller's.
    let args = v8::FunctionCallbackArguments::from_function_callback_info(unsafe { &*info });
    // SAFETY: the caller's.
    let (this, data) = unsafe { (wrapped(cx, args.this()), data_of(cx, &args, data)) };
    let mut converted = [Converted::Bool(false); 6];
    for (index, kind) in kinds.iter().enumerate() {
        // V8 has thrown if converting the argument threw.
        let Some(argument) = kind.convert(cx, Value(args.get(index as i32))) else {
            return;
        };
        converted[index] = argument;
    }
    unsafe { finish(cx, info, |_| f(this, data, &converted[..kinds.len()])) }
}

/// A member's receiver, a `T`, and closure, an `F`, from their Rust values.
///
/// # Safety
///
/// `this` must be a `T` and `data` an `F`, if `F` needs storage, which stay
/// alive for `'a`.
#[inline]
unsafe fn member<'a, T, F>(this: NonNull<()>, data: NonNull<()>) -> (&'a T, &'a F) {
    // SAFETY: the caller's.
    unsafe { (this.cast::<T>().as_ref(), JSWrappedObject::closure::<F>(|| data)) }
}

/// The Rust value in the wrappable `object` wraps.
///
/// # Safety
///
/// `object` must be an API wrapper of a wrappable, which stays alive while
/// the call `cx` is for runs.
unsafe fn wrapped(cx: &mut Scope, object: v8::Local<v8::Object>) -> NonNull<()> {
    // SAFETY: the caller's.
    let wrappable = unsafe { JSWrappedObject::unwrapping(&mut cx.0, object) };
    wrappable
        .expect("a receiver or data wraps a wrappable")
        .value
}

/// The Rust value of a function's or a member's data if `data`, else a
/// dangling pointer, which a closure that needs no storage gets.
///
/// # Safety
///
/// As for [`wrapped`], for the data, if `data`.
unsafe fn data_of(cx: &mut Scope, args: &v8::FunctionCallbackArguments, data: bool) -> NonNull<()> {
    if !data {
        return NonNull::dangling();
    }
    let object = v8::Local::<v8::Object>::try_from(args.data()).unwrap();
    // SAFETY: the caller's.
    unsafe { wrapped(cx, object) }
}

/// A call's arguments, the first few inline, so that most calls don't
/// allocate.
fn values_of<'s>(args: &v8::FunctionCallbackArguments<'s>) -> SmallVec<[Value<'s>; 8]> {
    (0..args.length()).map(|i| Value(args.get(i))).collect()
}

/// Sets the return value of the call V8 made with `info` to what `call`
/// returns, or throws it, or a JavaScript `Error` if `call` panics.
///
/// # Safety
///
/// `info` must be what V8 passed the call `cx` is for.
unsafe fn finish<'s>(
    cx: &mut Scope<'s, '_>,
    info: *const v8::FunctionCallbackInfo,
    call: impl FnOnce(&mut Scope<'s, '_>) -> Returned<'s>,
) {
    let returned = panic::catch_unwind(AssertUnwindSafe(|| call(&mut *cx)))
        .unwrap_or_else(|panic| Returned::Error(Error::from_panic(panic)));
    // SAFETY: the caller's.
    let mut return_value = v8::ReturnValue::from_function_callback_info(unsafe { &*info });
    match returned {
        Returned::Value(value) => return_value.set(value.0),
        Returned::Bool(value) => return_value.set_bool(value),
        Returned::Int32(value) => return_value.set_int32(value),
        Returned::Uint32(value) => return_value.set_uint32(value),
        Returned::Number(value) => return_value.set_double(value),
        Returned::Nothing => {}
        Returned::Exception(exception) => {
            cx.0.throw_exception(exception.0);
        }
        Returned::Error(error) => error.throw(cx),
    }
}

impl<'s> Value<'s> {
    /// The value if it's a host object of the type `T`, which stays alive
    /// for as long as the scope.
    pub fn as_host<T: HostObject>(self, cx: &mut Scope<'s, '_>) -> Option<&'s T> {
        /// The Rust value in `value`'s wrappable, if it's a host object of the
        /// type `type_id`, which its wrappable records.
        fn host_value(
            cx: &mut Scope,
            value: v8::Local<v8::Value>,
            type_id: TypeId,
        ) -> Option<NonNull<()>> {
            let object = v8::Local::<v8::Object>::try_from(value).ok()?;
            if !object.is_api_wrapper() {
                return None;
            }
            // SAFETY: `object` is an API wrapper, and the wrappable is only read
            // here, while `object` is in the scope.
            let wrappable = unsafe { JSWrappedObject::unwrapping(&mut cx.0, object) }?;
            (wrappable.type_id == type_id).then_some(wrappable.value)
        }

        let value = host_value(cx, self.0, TypeId::of::<T>())?;
        // SAFETY: `value` is a `T`, in the wrappable of the object `self` is,
        // which the scope keeps alive.
        Some(unsafe { value.cast::<T>().as_ref() })
    }
}

/// The C++ object a host object or a function's data wraps, as V8 calls it: a
/// garbage-collected object in V8's C++ heap (cppgc), which holds the Rust
/// value, boxed, and drops it when the garbage collector sweeps it.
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
struct JSWrappedObject {
    value: NonNull<()>,
    /// The value's type.
    type_id: TypeId,
    /// Drops the value, and frees its box.
    drop: unsafe fn(*mut ()),
}

impl JSWrappedObject {
    fn new<T: 'static>(value: T) -> JSWrappedObject {
        /// # Safety
        ///
        /// `value` must be the box of a `T` a `JSWrappedObject` made, which nothing
        /// uses again.
        unsafe fn drop_box<T>(value: *mut ()) {
            // SAFETY: the caller's.
            mem::drop(unsafe { Box::from_raw(value.cast::<T>()) });
        }

        JSWrappedObject {
            value: NonNull::from(Box::leak(Box::new(value))).cast(),
            type_id: TypeId::of::<T>(),
            drop: drop_box::<T>,
        }
    }

    /// A function's or a member's `closure` in a wrappable, unless it needs
    /// no storage ([`needs_no_storage`](Self::needs_no_storage)).
    fn store<F: 'static>(closure: F) -> Option<JSWrappedObject> {
        if Self::needs_no_storage::<F>() {
            mem::forget(closure);
            None
        } else {
            Some(JSWrappedObject::new(closure))
        }
    }

    /// Whether a function's or a member's closure of the type `F` needs no
    /// storage: it captures nothing (zero-sized) and has nothing to drop. Such a
    /// closure isn't stored: its callbacks make a `&F` from a dangling pointer,
    /// which is valid because `F` is zero-sized, instead of reading it from a
    /// wrappable, and its function has no data.
    const fn needs_no_storage<F>() -> bool {
        mem::size_of::<F>() == 0 && !mem::needs_drop::<F>()
    }

    /// A function's or a member's closure: made from a dangling pointer if it
    /// needs no storage ([`needs_no_storage`](Self::needs_no_storage)), or
    /// else read from the wrappable `data` gives.
    ///
    /// # Safety
    ///
    /// `data` must give the value of a wrappable of an `F`, if it's called, which
    /// lives for `'a`.
    unsafe fn closure<'a, F>(data: impl FnOnce() -> NonNull<()>) -> &'a F {
        if Self::needs_no_storage::<F>() {
            // SAFETY: an `F` takes no memory, and there are no others.
            unsafe { NonNull::<F>::dangling().as_ref() }
        } else {
            // SAFETY: the caller's.
            unsafe { data().cast::<F>().as_ref() }
        }
    }

    /// An object that only wraps the wrappable, as a function's or a member's
    /// data.
    fn into_data<'s>(self, scope: &mut v8::PinScope<'s, '_>) -> v8::Local<'s, v8::Object> {
        let templates = scope.get_slot::<HostTemplates>().unwrap();
        let template = match &templates.data {
            Some(template) => v8::Local::new(scope, template),
            None => {
                // Of a class, as only objects of templates' classes can be
                // wrappers.
                let class = v8::FunctionTemplate::builder(illegal_constructor).build(scope);
                let template = class.instance_template(scope);
                let global = v8::Global::new(scope, template);
                scope.get_slot_mut::<HostTemplates>().unwrap().data = Some(global);
                template
            }
        };
        // Making an object of a template without properties only allocates,
        // which doesn't fail: V8 aborts when it runs out of memory.
        let data = template.new_instance(scope).unwrap();
        self.place_inside(scope, data);
        data
    }

    /// Has `wrapper`, an object of a template, wrap `self`, which the garbage
    /// collector then keeps alive for as long as `wrapper`.
    fn place_inside(self, scope: &mut v8::PinScope, wrapper: v8::Local<v8::Object>) {
        // Only objects of templates' classes, which V8 calls API wrappers, can
        // wrap a wrappable: V8 would accept another object, but not keep the
        // wrappable alive.
        debug_assert!(wrapper.is_api_wrapper());
        // V8 gives each isolate a C++ heap of its own.
        let heap = scope.get_cpp_heap().unwrap();
        // SAFETY: the wrappable's pointer stays on the stack, which the
        // collector scans, until `wrapper` wraps it.
        let wrappable = unsafe { v8::cppgc::make_garbage_collected(heap, self) };
        // SAFETY: only `JSWrappedObject`s are wrapped with this tag.
        unsafe { v8::Object::wrap::<WRAPPABLE_TAG, JSWrappedObject>(scope, wrapper, &wrappable) };
    }

    /// The wrappable `object` wraps, if it's a host object, or a function's or
    /// a member's data.
    ///
    /// # Safety
    ///
    /// `object` must be an API wrapper (`v8::Object::is_api_wrapper`), as V8
    /// reads the wrappable's slot of any object as if it were one. The
    /// collector owns the wrappable: `object`, which keeps it alive, must
    /// outlive the reference.
    unsafe fn unwrapping<'a>(
        isolate: &mut v8::Isolate,
        object: v8::Local<v8::Object>,
    ) -> Option<&'a Self> {
        // SAFETY: only `JSWrappedObject`s are wrapped with this tag.
        let wrappable = unsafe { v8::Object::unwrap::<WRAPPABLE_TAG, JSWrappedObject>(isolate, object) }?;
        // SAFETY: the caller's.
        Some(unsafe { &*(wrappable.as_ref() as *const JSWrappedObject) })
    }
}

impl Drop for JSWrappedObject {
    fn drop(&mut self) {
        // The value's `Drop` runs during garbage collection, which calls this
        // from C++, where a panic can't unwind.
        let _ = panic::catch_unwind(AssertUnwindSafe(|| {
            // SAFETY: a wrappable is dropped once, and nothing uses its value
            // after: its wrapper is gone.
            unsafe { (self.drop)(self.value.as_ptr()) }
        }));
    }
}

// SAFETY: a wrappable holds no pointers the collector traces.
unsafe impl v8::cppgc::GarbageCollected for JSWrappedObject {
    fn trace(&self, _: &mut v8::cppgc::Visitor) {}

    fn get_name(&self) -> &'static CStr {
        c"dust_v8::JSWrappedObject"
    }
}

/// rusty_v8's `v8::CallbackScope` for a call V8 makes to an interceptor or a
/// function, which a generic callback opens and closes through this, as it
/// can't call V8 itself.
struct CallbackScope {
    // Dropped in `Drop`.
    storage: ManuallyDrop<v8::ScopeStorage<v8::CallbackScope<'static>>>,
    /// The scope, once open: a pointer into `storage`, which is pinned.
    scope: Option<v8::PinnedRef<'static, v8::CallbackScope<'static>>>,
}

impl CallbackScope {
    /// # Safety
    ///
    /// `info` must be what V8 passed the interceptor that's running,
    /// and the scope must be dropped before it returns.
    unsafe fn interceptor(info: *const v8::PropertyCallbackInfo<()>) -> CallbackScope {
        // SAFETY: the caller's. The `'static` the scope takes from
        // `info` is the lifetime of its handles, which `scope` shortens
        // to the borrow of `self`.
        let storage = unsafe { v8::CallbackScope::new(&*info) };
        CallbackScope {
            storage: ManuallyDrop::new(storage),
            scope: None,
        }
    }

    /// # Safety
    ///
    /// As for [`CallbackScope::interceptor`], for the function that's running.
    unsafe fn function(info: *const v8::FunctionCallbackInfo) -> CallbackScope {
        // SAFETY: as in `CallbackScope::interceptor`.
        let storage = unsafe { v8::CallbackScope::new(&*info) };
        CallbackScope {
            storage: ManuallyDrop::new(storage),
            scope: None,
        }
    }

    /// The callback's scope, opened the first time.
    fn scope<'a>(self: Pin<&'a mut CallbackScope>) -> &'a mut Scope<'a, 'a> {
        // SAFETY: neither field is moved out of the pinned scope.
        let this = unsafe { self.get_unchecked_mut() };
        let scope = this.scope.get_or_insert_with(|| {
            // SAFETY: `storage` is pinned with `self`.
            let storage = unsafe { Pin::new_unchecked(&mut *this.storage) };
            // SAFETY: the scope points into the pinned `self`, and the
            // references to it this returns live no longer than it.
            unsafe { mem::transmute(storage.init()) }
        });
        let scope = Scope::wrap(scope);
        // SAFETY: shortens the lifetimes of the scope and its handles
        // to the borrow of `self`.
        unsafe { mem::transmute::<&mut Scope<'static, 'static>, &'a mut Scope<'a, 'a>>(scope) }
    }
}

impl Drop for CallbackScope {
    fn drop(&mut self) {
        self.scope = None;
        // SAFETY: it's not used again.
        unsafe { ManuallyDrop::drop(&mut self.storage) };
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
}

/// A runtime's templates, in a slot of its isolate, where [`Scope::object`]
/// and [`Scope::function`] find them, each made the first time.
#[derive(Default)]
pub(crate) struct HostTemplates {
    /// Host objects' classes, by their types.
    types: HashMap<TypeId, v8::Global<v8::FunctionTemplate>>,
    /// The template of functions' and members' data, objects that only wrap
    /// their wrappables.
    data: Option<v8::Global<v8::ObjectTemplate>>,
}

impl HostType {
    /// The class of the host objects of the type, made the first time, named
    /// for the type, with the members it declares.
    fn template<'s>(
        &self,
        scope: &mut v8::PinScope<'s, '_>,
    ) -> v8::Local<'s, v8::FunctionTemplate> {
        let templates = scope.get_slot::<HostTemplates>().unwrap();
        if let Some(template) = templates.types.get(&self.type_id) {
            return v8::Local::new(scope, template);
        }
        // The type's own name, without its path or generic arguments.
        let name = (self.name)();
        let name = name.split('<').next().unwrap_or(name);
        let name = name.rsplit("::").next().unwrap_or(name);
        let template = self.class(scope, name, (self.members)());
        let global = v8::Global::new(scope, template);
        scope
            .get_slot_mut::<HostTemplates>()
            .unwrap()
            .types
            .insert(self.type_id, global);
        template
    }

    /// A class named `name` of host objects of the type, with `members`:
    /// its accessors, with one function each for getting and setting, and its
    /// methods on its prototype template, and the type's
    /// interceptors if `members` adds them.
    fn class<'s>(
        &self,
        scope: &mut v8::PinScope<'s, '_>,
        name: &str,
        members: MemberList,
    ) -> v8::Local<'s, v8::FunctionTemplate> {
        let class = v8::FunctionTemplate::builder(illegal_constructor).build(scope);
        class.set_class_name(v8::String::new(scope, name).unwrap());
        // Has V8 check, for each call to a member, that the receiver is an object
        // of the class, which the callbacks rely on.
        let signature = v8::Signature::new(scope, class);
        let instance = class.instance_template(scope);
        let prototype = class.prototype_template(scope);
        let mut accessors: Vec<(String, [Option<v8::Local<v8::FunctionTemplate>>; 2])> = Vec::new();
        for member in members.members {
            let mut builder = v8::FunctionTemplate::builder_raw(member.call)
                .signature(signature)
                .length(member.length)
                .constructor_behavior(v8::ConstructorBehavior::Throw);
            if let Some(wrappable) = member.closure {
                builder = builder.data(wrappable.into_data(scope).into());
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
                    let key = v8::String::new(scope, &member.name).unwrap();
                    prototype.set_with_attr(
                        key.into(),
                        function.into(),
                        v8::PropertyAttribute::DONT_ENUM,
                    );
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
            let key = v8::String::new(scope, &name).unwrap();
            prototype.set_accessor_property(
                key.into(),
                getter,
                setter,
                v8::PropertyAttribute::NONE,
            );
        }
        if members.named_property_interceptor_enabled {
            instance.set_named_property_handler(
                v8::NamedPropertyHandlerConfiguration::new()
                    .getter_raw(self.named_get)
                    .setter_raw(self.named_set)
                    .enumerator_raw(self.named_keys)
                    .flags(v8::PropertyHandlerFlags::ONLY_INTERCEPT_STRINGS),
            );
        }
        if members.indexed_property_interceptor_enabled {
            instance.set_indexed_property_handler(
                v8::IndexedPropertyHandlerConfiguration::new()
                    .getter_raw(self.indexed_get)
                    .setter_raw(self.indexed_set)
                    .enumerator_raw(self.indexed_keys),
            );
        }
        class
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

/// Metadata about a host object's type
struct HostType {
    type_id: TypeId,
    name: fn() -> &'static str,
    members: fn() -> MemberList,
    named_get: v8::NamedPropertyGetterCallback,
    named_set: v8::NamedPropertySetterCallback,
    named_keys: v8::NamedPropertyEnumeratorCallback,
    indexed_get: v8::IndexedPropertyGetterCallback,
    indexed_set: v8::IndexedPropertySetterCallback,
    indexed_keys: v8::IndexedPropertyEnumeratorCallback,
}

impl HostType {
    fn of<T: HostObject>() -> &'static HostType {
        fn members<T: HostObject>() -> MemberList {
            let mut members = Members::new();
            T::members(&mut members);
            members.list
        }

        /// A generic interceptor's call of its type's [`HostObject::get`], given its
        /// holder's Rust value, as [`intercept_get`] makes it.
        type Get<'a> = dyn for<'s> FnMut(
                &mut Scope<'s, '_>,
                NonNull<()>,
                Key<'_>,
            ) -> Result<Option<Value<'s>>, Exception<'s>>
            + 'a;

        /// A generic interceptor's call of its type's [`HostObject::set`], as
        /// [`intercept_set`] makes it.
        type Set<'a> = dyn for<'s> FnMut(
                &mut Scope<'s, '_>,
                NonNull<()>,
                Key<'_>,
                Value<'s>,
            ) -> Result<bool, Exception<'s>>
            + 'a;

        /// A generic interceptor's call of its type's [`HostObject::keys`], as
        /// [`intercept_keys`] makes it.
        type Keys<'a> = dyn for<'s> FnMut(&mut Scope<'s, '_>, NonNull<()>) -> Result<Vec<String>, Exception<'s>>
            + 'a;

        /// The key of the property V8 called an interceptor for, as V8 passed it.
        enum InterceptedKey {
            Name(v8::SealedLocal<v8::Name>),
            Index(u32),
        }

        /// Runs a call V8 made to a getter interceptor: opens its scope, reads the
        /// key and the holder's Rust value, passes them to `get`, and sets the
        /// call's return value to what it gets, or throws what it throws, or an
        /// `Error` if it panics. As [`slow_member`] is for a member's slow
        /// callback, it's the one call into this crate of a getter
        /// interceptor.
        ///
        /// # Safety
        ///
        /// `info` must be what V8 passed the getter interceptor that's running, of a
        /// host object template, for `key`.
        unsafe fn intercept_get(
            info: *const v8::PropertyCallbackInfo<v8::Value>,
            key: InterceptedKey,
            get: &mut Get<'_>,
        ) -> v8::Intercepted {
            let mut callback = pin!(unsafe { CallbackScope::interceptor(info.cast()) });
            let cx = callback.as_mut().scope();
            let mut buffer = [MaybeUninit::uninit(); NAME_BUFFER];
            let name;
            let key = match key {
                InterceptedKey::Index(index) => Key::Index(index),
                InterceptedKey::Name(key) => {
                    // SAFETY: the caller's.
                    let Some(key) = (unsafe { property_name(cx, key, &mut buffer) }) else {
                        return v8::Intercepted::kNo;
                    };
                    name = key;
                    Key::Name(&name)
                }
            };
            // SAFETY: the caller's.
            let holder = unsafe { holder(cx, info.cast()) };
            match cx.catch(|cx| get(cx, holder, key)) {
                Ok(Some(value)) => {
                    // SAFETY: the caller's.
                    v8::ReturnValue::from_property_callback_info(unsafe { &*info }).set(value.0);
                    v8::Intercepted::kYes
                }
                Ok(None) => v8::Intercepted::kNo,
                Err(exception) => {
                    cx.0.throw_exception(exception.0);
                    v8::Intercepted::kYes
                }
            }
        }

        /// Runs a call V8 made to a setter interceptor, as [`intercept_get`] does to
        /// a getter interceptor, and tells V8 whether `set` set the property.
        ///
        /// # Safety
        ///
        /// `info` must be what V8 passed the setter interceptor that's running, of a
        /// host object template, for `key` and `value`.
        unsafe fn intercept_set(
            info: *const v8::PropertyCallbackInfo<v8::Boolean>,
            key: InterceptedKey,
            value: v8::SealedLocal<v8::Value>,
            set: &mut Set<'_>,
        ) -> v8::Intercepted {
            let mut callback = pin!(unsafe { CallbackScope::interceptor(info.cast()) });
            let cx = callback.as_mut().scope();
            let mut buffer = [MaybeUninit::uninit(); NAME_BUFFER];
            let name;
            let key = match key {
                InterceptedKey::Index(index) => Key::Index(index),
                InterceptedKey::Name(key) => {
                    // SAFETY: the caller's.
                    let Some(key) = (unsafe { property_name(cx, key, &mut buffer) }) else {
                        return v8::Intercepted::kNo;
                    };
                    name = key;
                    Key::Name(&name)
                }
            };
            // SAFETY: the caller's.
            let value = Value(unsafe { cx.0.unseal(value) });
            // SAFETY: the caller's.
            let holder = unsafe { holder(cx, info.cast()) };
            match cx.catch(|cx| set(cx, holder, key, value)) {
                Ok(true) => {
                    // SAFETY: the caller's.
                    v8::ReturnValue::from_property_callback_info(unsafe { &*info }).set_bool(true);
                    v8::Intercepted::kYes
                }
                Ok(false) => v8::Intercepted::kNo,
                Err(exception) => {
                    cx.0.throw_exception(exception.0);
                    v8::Intercepted::kYes
                }
            }
        }

        /// Runs a call V8 made to an enumerator interceptor, as [`intercept_get`]
        /// does to a getter interceptor, and sets its return value to the keys
        /// `keys` lists: those that are array indices if `indices`, else the others.
        ///
        /// # Safety
        ///
        /// `info` must be what V8 passed the enumerator interceptor that's running,
        /// of a host object template.
        unsafe fn intercept_keys(
            info: *const v8::PropertyCallbackInfo<v8::Array>,
            indices: bool,
            keys: &mut Keys<'_>,
        ) {
            /// Whether `key` is an array index, which V8 passes to the indexed
            /// interceptors, rather than the named ones.
            fn array_index(key: &str) -> Option<u32> {
                let index: u32 = key.parse().ok()?;
                (index != u32::MAX && index.to_string() == key).then_some(index)
            }

            let mut callback = pin!(unsafe { CallbackScope::interceptor(info.cast()) });
            let cx = callback.as_mut().scope();
            // SAFETY: the caller's.
            let holder = unsafe { holder(cx, info.cast()) };
            let keys = match cx.catch(|cx| keys(cx, holder)) {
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
            // SAFETY: the caller's.
            v8::ReturnValue::from_property_callback_info(unsafe { &*info })
                .set(v8::Array::new_with_elements(scope, &keys));
        }

        /// The name of the property an interceptor was called for, if it's a
        /// string: in `buffer` if it fits, as most do, or else allocated. Symbols
        /// aren't intercepted (`ONLY_INTERCEPT_STRINGS`).
        ///
        /// # Safety
        ///
        /// `key` must be the key V8 passed the interceptor `cx` is for.
        unsafe fn property_name<'a>(
            cx: &mut Scope,
            key: v8::SealedLocal<v8::Name>,
            buffer: &'a mut [MaybeUninit<u8>; NAME_BUFFER],
        ) -> Option<Cow<'a, str>> {
            // SAFETY: the caller's.
            let key = unsafe { cx.0.unseal(key) };
            let key = v8::Local::<v8::String>::try_from(key).ok()?;
            Some(key.to_rust_cow_lossy(&mut cx.0, buffer))
        }

        /// The Rust value in the wrappable of the holder an interceptor was called
        /// for.
        ///
        /// # Safety
        ///
        /// `info` must be what V8 passed an interceptor of a host object template
        /// that's running, for `cx`.
        unsafe fn holder(cx: &mut Scope, info: *const v8::PropertyCallbackInfo<()>) -> NonNull<()> {
            unsafe extern "C" {
                /// rusty_v8's binding of V8's `PropertyCallbackInfo::Holder`, in the
                /// V8 library this crate links. rusty_v8 offers it only through
                /// `PropertyCallbackArguments`, which only its own wrappers of Rust
                /// callbacks can make.
                fn v8__PropertyCallbackInfo__Holder(
                    info: *const v8::PropertyCallbackInfo<()>,
                ) -> v8::Local<'static, v8::Object>;
            }

            // SAFETY: the caller's. A `Local` is the pointer to its handle that the
            // binding returns (`#[repr(C)]`), here for as long as the interceptor
            // runs.
            let holder = unsafe { v8__PropertyCallbackInfo__Holder(info) };
            // SAFETY: the holder, an API wrapper of a host object template, stays
            // alive while the interceptor runs, which `holder` is called from.
            let wrappable = unsafe { JSWrappedObject::unwrapping(&mut cx.0, holder) };
            wrappable.expect("a host object wraps a wrappable").value
        }

        // The interceptors of `T`'s template, each of which calls one of
        // `intercept_get`, `intercept_set` and `intercept_keys`, which calls
        // back into it once, to call `T`'s method.
        //
        // SAFETY: V8 calls them only as the interceptors of `T`'s template,
        // which `template` registers them as, whose holders wrap `T`s.
        unsafe extern "C" fn named_get<T: HostObject>(
            key: v8::SealedLocal<v8::Name>,
            info: *const v8::PropertyCallbackInfo<v8::Value>,
        ) -> v8::Intercepted {
            unsafe {
                intercept_get(info, InterceptedKey::Name(key), &mut |cx, holder, key| {
                    holder.cast::<T>().as_ref().get(cx, key)
                })
            }
        }

        unsafe extern "C" fn indexed_get<T: HostObject>(
            index: u32,
            info: *const v8::PropertyCallbackInfo<v8::Value>,
        ) -> v8::Intercepted {
            unsafe {
                intercept_get(
                    info,
                    InterceptedKey::Index(index),
                    &mut |cx, holder, key| holder.cast::<T>().as_ref().get(cx, key),
                )
            }
        }

        unsafe extern "C" fn named_set<T: HostObject>(
            key: v8::SealedLocal<v8::Name>,
            value: v8::SealedLocal<v8::Value>,
            info: *const v8::PropertyCallbackInfo<v8::Boolean>,
        ) -> v8::Intercepted {
            unsafe {
                intercept_set(
                    info,
                    InterceptedKey::Name(key),
                    value,
                    &mut |cx, holder, key, value| holder.cast::<T>().as_ref().set(cx, key, value),
                )
            }
        }

        unsafe extern "C" fn indexed_set<T: HostObject>(
            index: u32,
            value: v8::SealedLocal<v8::Value>,
            info: *const v8::PropertyCallbackInfo<v8::Boolean>,
        ) -> v8::Intercepted {
            unsafe {
                intercept_set(
                    info,
                    InterceptedKey::Index(index),
                    value,
                    &mut |cx, holder, key, value| holder.cast::<T>().as_ref().set(cx, key, value),
                )
            }
        }

        unsafe extern "C" fn named_keys<T: HostObject>(
            info: *const v8::PropertyCallbackInfo<v8::Array>,
        ) {
            unsafe {
                intercept_keys(info, false, &mut |cx, holder| {
                    holder.cast::<T>().as_ref().keys(cx)
                })
            }
        }

        unsafe extern "C" fn indexed_keys<T: HostObject>(
            info: *const v8::PropertyCallbackInfo<v8::Array>,
        ) {
            unsafe {
                intercept_keys(info, true, &mut |cx, holder| {
                    holder.cast::<T>().as_ref().keys(cx)
                })
            }
        }

        const {
            &HostType {
                type_id: TypeId::of::<T>(),
                name: std::any::type_name::<T>,
                members: members::<T>,
                named_get: named_get::<T>,
                named_set: named_set::<T>,
                named_keys: named_keys::<T>,
                indexed_get: indexed_get::<T>,
                indexed_set: indexed_set::<T>,
                indexed_keys: indexed_keys::<T>,
            }
        }
    }
}
