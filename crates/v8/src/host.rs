//! Host objects: JavaScript objects whose properties are Rust's; and
//! JavaScript functions made of Rust closures.
//!
//! Each type of host object has a class of its own, made with its first
//! object from the members the type declares ([`HostObject::members`]):
//! accessors and methods, which V8 calls without asking the object, and
//! interceptors, which have V8 ask the type's [`HostObject`] methods for the
//! other properties. A class can also be made at runtime, from members known
//! only then ([`Scope::class`]).
//!
//! V8 calls generic functions here, for the type: the interceptors, and each
//! member's callback, generic over its closure's type. Being generic, they're
//! compiled where the type is, so they reach V8 only through functions
//! compiled here: a `Frame` opens and closes the callback's scope, and the
//! functions beside them read V8's arguments and return to it.
//!
//! A typed member, which takes and returns Rust numbers and booleans, also
//! has a fast callback, which V8 calls straight from optimized code, as a
//! fast API call: with the member's arguments as they are, and the object
//! it's called on, which the member's signature has V8 check is an object of
//! its class. Its slow callback runs the same closure for the code V8 hasn't
//! optimized.
//!
//! A function made of a closure works as a member does, with one callback,
//! generic over the closure's type, for each type of closure.
//!
//! A host object's Rust value lives in a [`HostCell`], an object in V8's C++
//! heap (cppgc) that the JavaScript object wraps (`v8::Object::wrap`): the
//! garbage collector keeps the cell while it keeps the object, and drops it,
//! and so the value, when it sweeps them. A function's or a member's closure
//! lives in a cell the same way, which an object made for it wraps, as the
//! function's data; but for a member's closure that's empty, which its
//! callbacks make up.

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

use crate::{Scope, Thrown, Value};

/// The tag the objects here wrap their cells with.
const CELL_TAG: u16 = 1;

/// The longest property name, in bytes of UTF-8, that an interceptor reads
/// without allocating.
const NAME_BUFFER: usize = 128;

/// A JavaScript object whose properties are Rust's.
///
/// Its class has the members the type declares ([`members`](Self::members)),
/// which V8 calls without asking the object; for the other properties, if the
/// class asks for them, a script that reads, writes or lists them calls
/// [`get`](Self::get), [`set`](Self::set) and [`keys`](Self::keys). Each of
/// those can leave the request to the object's ordinary properties and its
/// prototype, as if it weren't a host object, such as for `toString`.
///
/// The object is made with [`Scope::object`], and dropped once scripts can no
/// longer reach it and the garbage collector frees it, or with its runtime.
/// The collector frees host objects only in the collections that mark the
/// whole heap, which V8 runs as the heap grows, and in
/// [`Runtime::collect_garbage`](crate::Runtime::collect_garbage); and it drops
/// them as it sweeps, which can be inside any call to this crate that has V8
/// allocate, so their `Drop` can't count on running at a quiet point.
///
/// The methods and members take `&self`: a script can reach the same object
/// again while one of them runs, so state that changes lives in a `Cell` or
/// `RefCell`.
pub trait HostObject: 'static {
    /// Declares the members of the type's class, once per runtime, with its
    /// first object. The default declares none, and has V8 ask
    /// [`get`](Self::get), [`set`](Self::set) and [`keys`](Self::keys) for
    /// every property ([`Members::named`], [`Members::indexed`]).
    fn members(members: &mut Members<Self>)
    where
        Self: Sized,
    {
        members.named();
        members.indexed();
    }

    /// The value of the property `key`, or `None` to leave it to the object's
    /// ordinary properties.
    fn get<'s>(
        &self,
        cx: &mut Scope<'s, '_>,
        key: Key<'_>,
    ) -> Result<Option<Value<'s>>, Thrown<'s>> {
        let _ = (cx, key);
        Ok(None)
    }

    /// Sets the property `key` to `value`, and returns `true`, or returns
    /// `false` to set it as an ordinary property of the object.
    fn set<'s>(
        &self,
        cx: &mut Scope<'s, '_>,
        key: Key<'_>,
        value: Value<'s>,
    ) -> Result<bool, Thrown<'s>> {
        let _ = (cx, key, value);
        Ok(false)
    }

    /// The keys of the properties [`get`](Self::get) answers, as
    /// `Object.keys` lists them: an index as its decimal digits, such as `"0"`.
    /// One listing may ask for them more than once.
    fn keys<'s>(&self, cx: &mut Scope<'s, '_>) -> Result<Vec<String>, Thrown<'s>> {
        let _ = cx;
        Ok(Vec::new())
    }
}

/// The key of a property a script reads or writes. A key that's an array
/// index, such as `"0"` in `object[0]` or `object["0"]`, is an `Index`;
/// any other string is a `Name`. Properties keyed by symbols are always the
/// object's ordinary ones.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Key<'a> {
    Name(&'a str),
    Index(u32),
}

/// The members of a class of host objects of the type `T`: accessors, each
/// object's own properties, which `Object.keys` lists; and methods, on the
/// class's prototype. V8 calls them only on objects of the class, and throws
/// a `TypeError` for any other.
///
/// A typed member ([`getter`](Self::getter), [`setter`](Self::setter),
/// [`method`](Self::method)) takes the object and [`Primitive`]s, and returns
/// what [`Returns`] allows: V8 calls it straight from optimized code, which
/// makes it many times faster to call than the others. A JavaScript member
/// ([`js_getter`](Self::js_getter), [`js_setter`](Self::js_setter),
/// [`js_method`](Self::js_method)) takes the object, a [`Scope`] and
/// JavaScript [`Value`]s, and can make and return any value, and throw any.
///
/// A member's closure can capture values, which the class keeps for as long
/// as its runtime. Either kind of member panicking throws an `Error`.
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

    /// An accessor named `name` that a script sets by calling `set` with the
    /// value it assigns. What `set` returns is ignored, as a setter's is.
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
    /// [`Primitive`]s, annotated, such as
    /// `|point: &Point, factor: f64| point.scale(factor)`.
    pub fn method<A>(&mut self, name: &str, method: impl Method<T, A>) {
        let member = method.member(name, MemberKind::Method);
        self.list.members.push(member);
    }

    /// An accessor named `name` that reads as what `get` returns, or throws
    /// what it throws.
    pub fn js_getter<F>(&mut self, name: &str, get: F)
    where
        F: for<'s> Fn(&T, &mut Scope<'s, '_>) -> Result<Value<'s>, Thrown<'s>> + 'static,
    {
        unsafe extern "C" fn call<T: 'static, F>(info: *const v8::FunctionCallbackInfo)
        where
            F: for<'s> Fn(&T, &mut Scope<'s, '_>) -> Result<Value<'s>, Thrown<'s>> + 'static,
        {
            let mut frame = pin!(unsafe { Frame::function(info) });
            let cx = frame.as_mut().scope();
            // SAFETY: V8 calls it only as the getter of an object of `T`'s
            // class, with `F`'s data.
            let (this, f) = unsafe { (receiver::<T>(cx, info), closure::<F>(|| data(cx, info))) };
            let result = catch(cx, |cx| f(this, cx));
            unsafe { return_call(cx, info, result) }
        }

        let member = Member::new(name, MemberKind::Getter, call::<T, F>, &[], 0, get);
        self.list.members.push(member);
    }

    /// An accessor named `name` that a script sets by calling `set` with the
    /// value it assigns, which throws what `set` throws.
    pub fn js_setter<F>(&mut self, name: &str, set: F)
    where
        F: for<'s> Fn(&T, &mut Scope<'s, '_>, Value<'s>) -> Result<(), Thrown<'s>> + 'static,
    {
        unsafe extern "C" fn call<T: 'static, F>(info: *const v8::FunctionCallbackInfo)
        where
            F: for<'s> Fn(&T, &mut Scope<'s, '_>, Value<'s>) -> Result<(), Thrown<'s>> + 'static,
        {
            let mut frame = pin!(unsafe { Frame::function(info) });
            let cx = frame.as_mut().scope();
            // SAFETY: V8 calls it only as the setter of an object of `T`'s
            // class, with `F`'s data, and the value it sets.
            let (this, f, value) = unsafe {
                (
                    receiver::<T>(cx, info),
                    closure::<F>(|| data(cx, info)),
                    argument(info, 0),
                )
            };
            let result = catch(cx, |cx| f(this, cx, value).map(|()| cx.undefined()));
            unsafe { return_call(cx, info, result) }
        }

        let member = Member::new(name, MemberKind::Setter, call::<T, F>, &[], 1, set);
        self.list.members.push(member);
    }

    /// A method named `name`, which calls `method` with the arguments it's
    /// called with, and returns what it returns, or throws what it throws.
    pub fn js_method<F>(&mut self, name: &str, method: F)
    where
        F: for<'s> Fn(&T, &mut Scope<'s, '_>, &[Value<'s>]) -> Result<Value<'s>, Thrown<'s>>
            + 'static,
    {
        unsafe extern "C" fn call<T: 'static, F>(info: *const v8::FunctionCallbackInfo)
        where
            F: for<'s> Fn(&T, &mut Scope<'s, '_>, &[Value<'s>]) -> Result<Value<'s>, Thrown<'s>>
                + 'static,
        {
            let mut frame = pin!(unsafe { Frame::function(info) });
            let cx = frame.as_mut().scope();
            // SAFETY: V8 calls it only as a method of an object of `T`'s
            // class, with `F`'s data.
            let (this, f, args) = unsafe {
                (
                    receiver::<T>(cx, info),
                    closure::<F>(|| data(cx, info)),
                    arguments(info),
                )
            };
            let result = catch(cx, |cx| f(this, cx, &args));
            unsafe { return_call(cx, info, result) }
        }

        let member = Member::new(name, MemberKind::Method, call::<T, F>, &[], 0, method);
        self.list.members.push(member);
    }
}

impl<T: HostObject> Members<T> {
    /// Has V8 ask the type's [`HostObject`] methods for the properties named
    /// other than by an array index. V8 then asks them first, for every
    /// property, and calls no member from optimized code.
    pub fn named(&mut self) {
        self.list.named = true;
    }

    /// Has V8 ask the type's [`HostObject`] methods for the properties named
    /// by an array index, such as a list's elements, which costs the members
    /// nothing.
    pub fn indexed(&mut self) {
        self.list.indexed = true;
    }
}

/// A typed method of `T`'s objects ([`Members::method`]): a closure that
/// takes a `&T` and up to six [`Primitive`]s, and returns what [`Returns`]
/// allows. `A` tells the closures of each signature apart.
pub trait Method<T, A>: sealed::Method<T, A> {}

impl<T, A, F: sealed::Method<T, A>> Method<T, A> for F {}

/// A Rust value a typed member takes: a `bool`, `i32`, `u32`, `f32` or
/// `f64`. A script's argument is converted to it as JavaScript converts a
/// value to a boolean or a number, which can run the script's code, such as
/// its `valueOf`; an integer as by `x | 0` and `x >>> 0`.
pub trait Primitive: sealed::Primitive {}

/// What a typed member returns: a [`Primitive`], or `()`, or either in a
/// `Result` with an [`Exception`] to throw.
pub trait Returns: sealed::Returns {}

impl<R: sealed::Returns> Returns for R {}

/// An exception a typed member throws: an error of one of JavaScript's
/// kinds, with its message.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Exception {
    Error(Cow<'static, str>),
    TypeError(Cow<'static, str>),
    RangeError(Cow<'static, str>),
}

impl Exception {
    /// The `Error` thrown for Rust code that panicked with `panic`.
    fn from_panic(panic: Box<dyn Any + Send>) -> Exception {
        let message = if let Some(message) = panic.downcast_ref::<&str>() {
            format!("panicked: {message}")
        } else if let Some(message) = panic.downcast_ref::<String>() {
            format!("panicked: {message}")
        } else {
            "panicked".to_owned()
        };
        Exception::Error(message.into())
    }

    /// The JavaScript error to throw.
    fn thrown<'s>(&self, cx: &mut Scope<'s, '_>) -> Thrown<'s> {
        match self {
            Exception::Error(message) => cx.error(message),
            Exception::TypeError(message) => cx.type_error(message),
            Exception::RangeError(message) => cx.range_error(message),
        }
    }
}

/// The traits behind [`Primitive`], [`Returns`] and [`Method`], which only
/// this crate implements: they know V8's types.
mod sealed {
    use super::*;

    /// What a typed member gives V8, once it hasn't thrown: a [`Primitive`],
    /// or `()`.
    pub trait Output: Default + Copy + 'static {
        /// Its type, in a fast call.
        const TYPE: CTypeInfo;

        /// Returns it from a slow call.
        ///
        /// # Safety
        ///
        /// `info` must be what V8 passed the call that's running.
        unsafe fn set_return(self, info: *const v8::FunctionCallbackInfo);
    }

    pub trait Primitive: Output {
        /// A script's argument, converted as V8 converts it for a fast call,
        /// or `None` if converting it threw.
        fn convert<'s>(cx: &mut Scope<'s, '_>, value: Value<'s>) -> Option<Self>;
    }

    pub trait Returns: 'static {
        type Ok: Output;
        fn into_result(self) -> Result<Self::Ok, Exception>;
    }

    pub trait Method<T, A> {
        /// The member, named `name`, of the kind `kind`.
        fn member(self, name: &str, kind: MemberKind) -> Member;
    }

    /// A member of a class.
    pub struct Member {
        pub(super) name: String,
        pub(super) kind: MemberKind,
        /// The callback V8 calls but from optimized code.
        pub(super) call: v8::FunctionCallback,
        /// The callbacks V8 calls from optimized code, if any.
        pub(super) fast: &'static [CFunction],
        /// The number of arguments it takes.
        pub(super) length: i32,
        /// The closure, unless it's made up: its function's data.
        pub(super) closure: Option<HostCell>,
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    pub enum MemberKind {
        Getter,
        Setter,
        Method,
    }
}

use sealed::{Member, MemberKind};

impl sealed::Output for () {
    const TYPE: CTypeInfo = Type::Void.as_info();

    unsafe fn set_return(self, _: *const v8::FunctionCallbackInfo) {}
}

/// Implements [`Primitive`] for each type, given its type in a fast call, how
/// to convert a script's argument to it, and how to return it.
macro_rules! primitive {
    ($($type:ty: $fast:ident, |$value:ident, $scope:ident| $convert:expr, $set:ident;)*) => {$(
        impl Primitive for $type {}

        impl sealed::Output for $type {
            const TYPE: CTypeInfo = Type::$fast.as_info();

            unsafe fn set_return(self, info: *const v8::FunctionCallbackInfo) {
                // SAFETY: the caller's.
                v8::ReturnValue::from_function_callback_info(unsafe { &*info }).$set(self.into());
            }
        }

        impl sealed::Primitive for $type {
            fn convert<'s>(cx: &mut Scope<'s, '_>, value: Value<'s>) -> Option<Self> {
                let ($value, $scope) = (value.0, &cx.0);
                $convert
            }
        }
    )*};
}

primitive! {
    bool: Bool, |value, scope| Some(value.boolean_value(scope)), set_bool;
    i32: Int32, |value, scope| value.int32_value(scope), set_int32;
    u32: Uint32, |value, scope| value.uint32_value(scope), set_uint32;
    f32: Float32, |value, scope| value.number_value(scope).map(|value| value as f32), set_double;
    f64: Float64, |value, scope| value.number_value(scope), set_double;
}

impl<R: sealed::Output> sealed::Returns for R {
    type Ok = R;

    fn into_result(self) -> Result<R, Exception> {
        Ok(self)
    }
}

impl<R: sealed::Output> sealed::Returns for Result<R, Exception> {
    type Ok = R;

    fn into_result(self) -> Result<R, Exception> {
        self
    }
}

/// Implements [`Method`] for the closures that take a `&T` and these
/// arguments: their fast and slow callbacks, and their fast callback's type.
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
                // class, with `F`'s data, and these arguments.
                unsafe extern "C" fn slow<T: 'static, F, R, $($type),*>(
                    info: *const v8::FunctionCallbackInfo,
                ) where
                    F: Fn(&T, $($type),*) -> R + 'static,
                    R: Returns,
                    $($type: Primitive,)*
                {
                    let mut frame = pin!(unsafe { Frame::function(info) });
                    let cx = frame.as_mut().scope();
                    #[allow(unused_mut, unused_variables)]
                    let mut indices = 0..;
                    $(
                        let value = unsafe { argument(info, indices.next().unwrap()) };
                        // V8 has thrown if converting the argument threw.
                        let Some($arg) = <$type as sealed::Primitive>::convert(cx, value) else {
                            return;
                        };
                    )*
                    let (this, f) =
                        unsafe { (receiver::<T>(cx, info), closure::<F>(|| data(cx, info))) };
                    unsafe { return_typed(cx, info, || f(this, $($arg),*)) }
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
                    let (this, f) = unsafe {
                        (
                            fast_receiver(receiver, options).cast::<T>().as_ref(),
                            closure::<F>(|| fast_data(options)),
                        )
                    };
                    unsafe { return_fast(options, || f(this, $($arg),*)) }
                }

                /// The fast callback, and its type, which V8 keeps for as
                /// long as the class: `'static`, as constants' references
                /// are.
                struct Fast<T, F, R, $($type),*>(PhantomData<fn(&T, F, R, $($type),*)>);

                impl<T: 'static, F, R, $($type),*> Fast<T, F, R, $($type),*>
                where
                    F: Fn(&T, $($type),*) -> R + 'static,
                    R: Returns,
                    $($type: Primitive,)*
                {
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
                let fast = Fast::<T, F, R, $($type),*>::FUNCTIONS;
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

/// Returns what a typed member's slow callback got to V8: its result, or the
/// exception it returned, or an `Error` if it panicked.
///
/// # Safety
///
/// `info` must be what V8 passed the call `cx` is for.
unsafe fn return_typed<R: Returns>(
    cx: &mut Scope,
    info: *const v8::FunctionCallbackInfo,
    f: impl FnOnce() -> R,
) {
    let exception = match panic::catch_unwind(AssertUnwindSafe(f)) {
        Ok(result) => match result.into_result() {
            Ok(value) => {
                // SAFETY: the caller's.
                return unsafe { sealed::Output::set_return(value, info) };
            }
            Err(exception) => exception,
        },
        Err(panic) => Exception::from_panic(panic),
    };
    throw(cx, &exception);
}

/// Returns what a typed member's fast callback got to V8: its result, or,
/// having thrown the exception it returned, or an `Error` if it panicked,
/// what V8 ignores.
///
/// # Safety
///
/// `options` must be what V8 passed the fast call that's running.
unsafe fn return_fast<R: Returns>(
    options: *mut FastApiCallbackOptions,
    f: impl FnOnce() -> R,
) -> R::Ok {
    let exception = match panic::catch_unwind(AssertUnwindSafe(f)) {
        Ok(result) => match result.into_result() {
            Ok(value) => return value,
            Err(exception) => exception,
        },
        Err(panic) => Exception::from_panic(panic),
    };
    // SAFETY: the caller's.
    unsafe { throw_fast(options, &exception) };
    R::Ok::default()
}

/// Throws `exception` for the call `cx` is for.
fn throw(cx: &mut Scope, exception: &Exception) {
    let thrown = exception.thrown(cx);
    cx.0.throw_exception(thrown.0);
}

/// Throws `exception` for a fast call, which can throw from a scope of its
/// own.
///
/// # Safety
///
/// `options` must be what V8 passed the fast call that's running.
unsafe fn throw_fast(options: *mut FastApiCallbackOptions, exception: &Exception) {
    // SAFETY: the caller's.
    let storage = pin!(unsafe { v8::CallbackScope::new(&*options) });
    let scope = &mut storage.init();
    throw(Scope::wrap(scope), exception);
}

/// The value of the cell of the object a fast call was made on.
///
/// # Safety
///
/// `options` must be what V8 passed the fast call that's running, of a
/// member, whose signature has V8 check that `receiver` is an object of its
/// class, which wraps a cell, and keeps it while the call runs.
unsafe fn fast_receiver(
    receiver: v8::Local<v8::Object>,
    options: *mut FastApiCallbackOptions,
) -> NonNull<()> {
    // SAFETY: the caller's.
    let isolate = unsafe { (*options).isolate_unchecked_mut() };
    // SAFETY: the caller's.
    let cell = unsafe { HostCell::unwrapping(isolate, receiver) };
    cell.expect("a member's receiver wraps a cell").value
}

/// The value of the cell of a fast call's data.
///
/// # Safety
///
/// `options` must be what V8 passed the fast call that's running, of a
/// member with a data object, which keeps its closure's cell.
unsafe fn fast_data(options: *mut FastApiCallbackOptions) -> NonNull<()> {
    // SAFETY: the caller's.
    let options = unsafe { &mut *options };
    let data = v8::Local::<v8::Object>::try_from(options.data).unwrap();
    // SAFETY: the caller's.
    let isolate = unsafe { options.isolate_unchecked_mut() };
    // SAFETY: the caller's: the data, an API wrapper, lives with the member.
    let cell = unsafe { HostCell::unwrapping(isolate, data) };
    cell.expect("a member's data wraps a cell").value
}

/// Whether a member's closure of the type `F` is made up by its callbacks
/// rather than kept in a cell: a closure that captures nothing.
const fn made_up<F>() -> bool {
    mem::size_of::<F>() == 0 && !mem::needs_drop::<F>()
}

/// A member's closure, made up if it captures nothing ([`made_up`]), or else
/// in the cell `data` gives.
///
/// # Safety
///
/// `data` must give the value of a cell of an `F`, if it's called, which
/// lives for `'a`.
unsafe fn closure<'a, F>(data: impl FnOnce() -> NonNull<()>) -> &'a F {
    if made_up::<F>() {
        // SAFETY: an `F` takes no memory, and there are no others.
        unsafe { NonNull::<F>::dangling().as_ref() }
    } else {
        // SAFETY: the caller's.
        unsafe { data().cast::<F>().as_ref() }
    }
}

/// A class's members, as `Members` declares them for [`class`] to build.
#[derive(Default)]
struct MemberList {
    members: Vec<Member>,
    /// Whether the interceptors ask for named properties.
    named: bool,
    /// Whether the interceptors ask for indexed properties.
    indexed: bool,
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
        let closure = if made_up::<F>() {
            mem::forget(closure);
            None
        } else {
            Some(HostCell::new(closure))
        };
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
/// It's for the runtime that made it, while that runtime lasts, but it can be
/// dropped after it.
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

/// Drops a class's template, here, as `v8::Global`'s `Drop` calls V8. A
/// handle whose isolate is gone drops as nothing.
///
/// # Safety
///
/// `template` mustn't be used again.
unsafe fn drop_class(template: &mut ManuallyDrop<v8::Global<v8::FunctionTemplate>>) {
    // SAFETY: the caller's.
    unsafe { ManuallyDrop::drop(template) };
}

impl<'s> Scope<'s, '_> {
    /// A host object, made of `object`, of the type's class
    /// ([`HostObject::members`]).
    pub fn object<T: HostObject>(&mut self, object: T) -> Value<'s> {
        let class = template(&mut self.0, HostType::of::<T>());
        // SAFETY: the cell holds a `T`, the type of the class's members.
        unsafe { self.instantiate(class, HostCell::new(object)) }
    }

    /// A class of host objects of the type `T`, named `name`, whose members
    /// `declare` declares, rather than [`HostObject::members`]: for a type
    /// whose objects' members are known only at runtime, such as a reflected
    /// type's fields. Its interceptors, if it asks for them, ask `T`'s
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
    /// in a handle that its `Class` drops.
    fn class_erased(
        &mut self,
        name: &str,
        ty: &HostType,
        members: MemberList,
    ) -> ManuallyDrop<v8::Global<v8::FunctionTemplate>> {
        let template = class(&mut self.0, name, ty, members);
        ManuallyDrop::new(v8::Global::new(&self.0, template))
    }

    /// A host object of the class `class`, made of `object`.
    ///
    /// Panics if another runtime, or one that's been dropped, made `class`.
    pub fn instance<T: HostObject>(&mut self, class: &Class<T>, object: T) -> Value<'s> {
        let class = self.local_class(&class.template);
        // SAFETY: the cell holds a `T`, the type of the class's members.
        unsafe { self.instantiate(class, HostCell::new(object)) }
    }

    /// `class`'s template, in the scope: made here, as `v8::Local::new` calls
    /// V8, which `instance`, being generic, can't.
    fn local_class(
        &mut self,
        class: &v8::Global<v8::FunctionTemplate>,
    ) -> v8::Local<'s, v8::FunctionTemplate> {
        v8::Local::new(&self.0, class)
    }

    /// An object of `class`, whose Rust half is `cell`.
    ///
    /// # Safety
    ///
    /// `cell` must hold a value of the type of `class`'s members.
    unsafe fn instantiate(
        &mut self,
        class: v8::Local<v8::FunctionTemplate>,
        cell: HostCell,
    ) -> Value<'s> {
        let scope = &mut self.0;
        let template = class.instance_template(scope);
        // A class's objects have only accessors, which only need allocating,
        // as its constructor does, which doesn't fail: V8 crashes when it runs
        // out of memory.
        let wrapper = template.new_instance(scope).unwrap();
        cell.place_inside(scope, wrapper);
        Value(wrapper.into())
    }

    /// A JavaScript function that calls `f` with the arguments it's called
    /// with, and returns what `f` returns, or throws what it throws, or an
    /// `Error` if it panics. It isn't a constructor: `new` throws. `f` is
    /// dropped once scripts can no longer reach the function and the garbage
    /// collector frees it, as a [`HostObject`] is, or with the runtime.
    ///
    /// `f` is `Fn`: a script can call the function again while it runs, so
    /// state that changes lives in a `Cell` or `RefCell`.
    pub fn function<F>(&mut self, f: F) -> Value<'s>
    where
        F: for<'a> Fn(&mut Scope<'a, '_>, &[Value<'a>]) -> Result<Value<'a>, Thrown<'a>> + 'static,
    {
        /// The function's callback. V8 calls it with its own arguments, which,
        /// as `F`, it reads and answers through a `Frame` and `Scope`.
        ///
        /// # Safety
        ///
        /// V8 calls it only for a function made by `function_erased`, with a
        /// cell of an `F`.
        unsafe extern "C" fn call<F>(info: *const v8::FunctionCallbackInfo)
        where
            F: for<'a> Fn(&mut Scope<'a, '_>, &[Value<'a>]) -> Result<Value<'a>, Thrown<'a>>
                + 'static,
        {
            let mut frame = pin!(unsafe { Frame::function(info) });
            let cx = frame.as_mut().scope();
            // SAFETY: the function, which is running, keeps its cell, of an
            // `F`.
            let (f, args) = unsafe { (data(cx, info).cast::<F>().as_ref(), arguments(info)) };
            let result = catch(cx, |cx| f(cx, &args));
            unsafe { return_call(cx, info, result) }
        }

        // SAFETY: the cell holds an `F`, which `call::<F>` reads it as.
        unsafe { self.function_erased(call::<F>, HostCell::new(f)) }
    }

    /// A JavaScript function whose callback is `call`, and whose Rust half
    /// is `cell`, which an object made for it wraps, as its data: V8 wraps
    /// only objects, of templates, but a function keeps its data.
    ///
    /// # Safety
    ///
    /// `cell` must hold what `call` reads it as.
    unsafe fn function_erased(&mut self, call: v8::FunctionCallback, cell: HostCell) -> Value<'s> {
        let scope = &mut self.0;
        let data = data_object(scope, cell);
        // A function without a prototype or properties only needs allocating,
        // which doesn't fail: V8 crashes when it runs out of memory.
        let function = v8::Function::builder_raw(call)
            .data(data.into())
            .constructor_behavior(v8::ConstructorBehavior::Throw)
            .build(scope)
            .unwrap();
        Value(function.into())
    }
}

/// An object that only wraps `cell`, as a function's or a member's data.
fn data_object<'s>(scope: &mut v8::PinScope<'s, '_>, cell: HostCell) -> v8::Local<'s, v8::Object> {
    let templates = scope.get_slot::<HostTemplates>().unwrap();
    let template = match &templates.data {
        Some(template) => v8::Local::new(scope, template),
        None => {
            // Of a class, as V8 wraps only its objects.
            let class = v8::FunctionTemplate::builder(illegal_constructor).build(scope);
            let template = class.instance_template(scope);
            let global = v8::Global::new(scope, template);
            scope.get_slot_mut::<HostTemplates>().unwrap().data = Some(global);
            template
        }
    };
    // A template without properties only needs allocating, which doesn't
    // fail: V8 crashes when it runs out of memory.
    let data = template.new_instance(scope).unwrap();
    cell.place_inside(scope, data);
    data
}

/// The arguments V8 called a function or a member with, for as long as its
/// scope: the first few inline, so that most calls don't allocate.
///
/// # Safety
///
/// `info` must be what V8 passed the call that's running.
unsafe fn arguments<'s>(info: *const v8::FunctionCallbackInfo) -> SmallVec<[Value<'s>; 8]> {
    // SAFETY: the caller's.
    let args = v8::FunctionCallbackArguments::from_function_callback_info(unsafe { &*info });
    (0..args.length()).map(|i| Value(args.get(i))).collect()
}

/// The argument at `index` V8 called a function or a member with, or
/// `undefined` if it called it with fewer.
///
/// # Safety
///
/// As for [`arguments`].
unsafe fn argument<'s>(info: *const v8::FunctionCallbackInfo, index: i32) -> Value<'s> {
    // SAFETY: the caller's.
    let args = v8::FunctionCallbackArguments::from_function_callback_info(unsafe { &*info });
    Value(args.get(index))
}

/// The value of the cell of a function's or a member's data.
///
/// # Safety
///
/// `info` must be what V8 passed the call `cx` is for, of a function or a
/// member with a data object, which keeps the closure's cell.
unsafe fn data(cx: &mut Scope, info: *const v8::FunctionCallbackInfo) -> NonNull<()> {
    // SAFETY: the caller's.
    let args = v8::FunctionCallbackArguments::from_function_callback_info(unsafe { &*info });
    let data = v8::Local::<v8::Object>::try_from(args.data()).unwrap();
    // SAFETY: the data, an API wrapper, lives with the function or member.
    let cell = unsafe { HostCell::unwrapping(&mut cx.0, data) };
    cell.expect("a function's data wraps a cell").value
}

/// The object a member was called on, which its signature has V8 check is an
/// object of the member's class.
///
/// # Safety
///
/// `info` must be what V8 passed the call `cx` is for, of a member of a
/// class of `T`s. The object lives while the call runs.
unsafe fn receiver<'a, T>(cx: &mut Scope, info: *const v8::FunctionCallbackInfo) -> &'a T {
    /// The value of the cell of the object a member was called on.
    ///
    /// # Safety
    ///
    /// As for [`receiver`].
    unsafe fn this(cx: &mut Scope, info: *const v8::FunctionCallbackInfo) -> NonNull<()> {
        // SAFETY: the caller's.
        let args = v8::FunctionCallbackArguments::from_function_callback_info(unsafe { &*info });
        // SAFETY: the caller's: the object is of the member's class, an API
        // wrapper with a cell.
        let cell = unsafe { HostCell::unwrapping(&mut cx.0, args.this()) };
        cell.expect("a member's receiver wraps a cell").value
    }

    // SAFETY: the caller's: the class's objects' cells hold `T`s.
    unsafe { this(cx, info).cast::<T>().as_ref() }
}

/// Returns what a function or a JavaScript member returned to V8.
///
/// # Safety
///
/// `info` must be what V8 passed the call `cx` is for.
unsafe fn return_call<'s>(
    cx: &mut Scope<'s, '_>,
    info: *const v8::FunctionCallbackInfo,
    result: Result<Value<'s>, Thrown<'s>>,
) {
    match result {
        // SAFETY: the caller's.
        Ok(value) => v8::ReturnValue::from_function_callback_info(unsafe { &*info }).set(value.0),
        Err(thrown) => {
            cx.0.throw_exception(thrown.0);
        }
    }
}

impl<'s> Value<'s> {
    /// The value if it's a host object of the type `T`, which it keeps for
    /// as long as the scope.
    pub fn as_host<T: HostObject>(self, cx: &mut Scope<'s, '_>) -> Option<&'s T> {
        /// The value of `value`'s cell, if it's a host object of the type
        /// `type_id`, as its cell tells.
        fn host_value(
            cx: &mut Scope,
            value: v8::Local<v8::Value>,
            type_id: TypeId,
        ) -> Option<NonNull<()>> {
            let object = v8::Local::<v8::Object>::try_from(value).ok()?;
            if !object.is_api_wrapper() {
                return None;
            }
            // SAFETY: `object` is an API wrapper, and the cell is only read
            // here, while `object` is in the scope.
            let cell = unsafe { HostCell::unwrapping(&mut cx.0, object) }?;
            (cell.type_id == type_id).then_some(cell.value)
        }

        let value = host_value(cx, self.0, TypeId::of::<T>())?;
        // SAFETY: `value` is a `T`, in the cell of the object `self` is, which
        // the scope keeps.
        Some(unsafe { value.cast::<T>().as_ref() })
    }
}

/// The Rust half of a host object or of a function, in V8's C++ heap: its
/// value, boxed, which it drops when the garbage collector sweeps it.
///
/// It holds nothing the garbage collector traces: a value can't hold
/// JavaScript values, as none of V8's types are in this crate's API.
///
/// The collector frees cells only in collections that mark the whole heap:
/// young-generation ones free the JavaScript objects that wrap them, but not
/// the cells. It sweeps them at the end of a collection, in a task
/// ([`Runtime::run_tasks`](crate::Runtime::run_tasks)), or when V8
/// allocates, which can be inside a call to this crate, with other Rust code
/// running; but always on the runtime's thread, as cppgc defers destructors
/// to the heap's own thread.
struct HostCell {
    value: NonNull<()>,
    /// The value's type.
    type_id: TypeId,
    /// Drops the value, and frees its box.
    drop: unsafe fn(*mut ()),
}

impl HostCell {
    fn new<T: 'static>(value: T) -> HostCell {
        /// # Safety
        ///
        /// `value` must be the box of a `T` a `HostCell` made, which nothing
        /// uses again.
        unsafe fn drop_box<T>(value: *mut ()) {
            // SAFETY: the caller's.
            mem::drop(unsafe { Box::from_raw(value.cast::<T>()) });
        }

        HostCell {
            value: NonNull::from(Box::leak(Box::new(value))).cast(),
            type_id: TypeId::of::<T>(),
            drop: drop_box::<T>,
        }
    }

    /// Has `wrapper`, made of a template, wrap `self`, which the garbage collector
    /// keeps for as long as it keeps `wrapper`.
    fn place_inside(self, scope: &mut v8::PinScope, wrapper: v8::Local<v8::Object>) {
        // Only objects of templates' classes, which V8 calls API wrappers, can
        // wrap a cell: V8 would take another object's, but not keep the cell.
        debug_assert!(wrapper.is_api_wrapper());
        // V8 gives each isolate a C++ heap of its own.
        let heap = scope.get_cpp_heap().unwrap();
        // SAFETY: the cell's pointer stays on the stack, where the collector
        // finds it, until `object` wraps it.
        let cell = unsafe { v8::cppgc::make_garbage_collected(heap, self) };
        // SAFETY: only `HostCell`s are wrapped with this tag.
        unsafe { v8::Object::wrap::<CELL_TAG, HostCell>(scope, wrapper, &cell) };
    }

    /// The cell `object` wraps, if it's a host object, or a function's data.
    ///
    /// # Safety
    ///
    /// `object` must be an API wrapper (`v8::Object::is_api_wrapper`), as V8
    /// reads the cell's slot of any object as if it were one. The cell is the
    /// collector's: `object` must outlive the reference, which keeps it.
    unsafe fn unwrapping<'a>(
        isolate: &mut v8::Isolate,
        object: v8::Local<v8::Object>,
    ) -> Option<&'a Self> {
        // SAFETY: only `HostCell`s are wrapped with this tag.
        let cell = unsafe { v8::Object::unwrap::<CELL_TAG, HostCell>(isolate, object) }?;
        // SAFETY: the caller's.
        Some(unsafe { &*(cell.as_ref() as *const HostCell) })
    }
}

impl Drop for HostCell {
    fn drop(&mut self) {
        // The value's `Drop` runs under V8's garbage collector, which calls
        // this from C++, where a panic can't unwind.
        let _ = panic::catch_unwind(AssertUnwindSafe(|| {
            // SAFETY: a cell is dropped once, and nothing reaches its value
            // after: the object that wrapped it is gone.
            unsafe { (self.drop)(self.value.as_ptr()) }
        }));
    }
}

// SAFETY: a cell holds no pointers the collector traces.
unsafe impl v8::cppgc::GarbageCollected for HostCell {
    fn trace(&self, _: &mut v8::cppgc::Visitor) {}

    fn get_name(&self) -> &'static CStr {
        c"dust_v8::HostCell"
    }
}

/// The scope of a call V8 makes to an interceptor or a function, which a
/// generic callback opens and closes through this, as it can't call V8
/// itself.
struct Frame {
    // Dropped in `Drop`.
    storage: ManuallyDrop<v8::ScopeStorage<v8::CallbackScope<'static>>>,
    /// The scope, once open: a pointer into `storage`, which is pinned.
    scope: Option<v8::PinnedRef<'static, v8::CallbackScope<'static>>>,
}

impl Frame {
    /// # Safety
    ///
    /// `info` must be what V8 passed the interceptor that's running,
    /// and the frame must be dropped before it returns.
    unsafe fn interceptor(info: *const v8::PropertyCallbackInfo<()>) -> Frame {
        // SAFETY: the caller's. The `'static` the scope takes from
        // `info` is the lifetime of its handles, which `scope` shortens
        // to the frame's.
        let storage = unsafe { v8::CallbackScope::new(&*info) };
        Frame {
            storage: ManuallyDrop::new(storage),
            scope: None,
        }
    }

    /// # Safety
    ///
    /// As for [`Frame::interceptor`], for the function that's running.
    unsafe fn function(info: *const v8::FunctionCallbackInfo) -> Frame {
        // SAFETY: as in `Frame::interceptor`.
        let storage = unsafe { v8::CallbackScope::new(&*info) };
        Frame {
            storage: ManuallyDrop::new(storage),
            scope: None,
        }
    }

    /// The callback's scope, opened the first time.
    fn scope<'a>(self: Pin<&'a mut Frame>) -> &'a mut Scope<'a, 'a> {
        // SAFETY: neither field is moved out of the pinned frame.
        let frame = unsafe { self.get_unchecked_mut() };
        let scope = frame.scope.get_or_insert_with(|| {
            // SAFETY: `storage` is pinned with the frame.
            let storage = unsafe { Pin::new_unchecked(&mut *frame.storage) };
            // SAFETY: the scope points into the pinned frame, and the
            // references to it this hands out last no longer than it.
            unsafe { mem::transmute(storage.init()) }
        });
        let scope = Scope::wrap(scope);
        // SAFETY: shortens the lifetimes of the scope and its handles
        // to the frame's borrow.
        unsafe { mem::transmute::<&mut Scope<'static, 'static>, &'a mut Scope<'a, 'a>>(scope) }
    }
}

impl Drop for Frame {
    fn drop(&mut self) {
        self.scope = None;
        // SAFETY: it's not used again.
        unsafe { ManuallyDrop::drop(&mut self.storage) };
    }
}

/// Runs `f`, a call to a host object or a function, and returns what it
/// returns, or an `Error` if it panics.
fn catch<'s, 'i, R>(
    cx: &mut Scope<'s, 'i>,
    f: impl FnOnce(&mut Scope<'s, 'i>) -> Result<R, Thrown<'s>>,
) -> Result<R, Thrown<'s>> {
    match panic::catch_unwind(AssertUnwindSafe(|| f(&mut *cx))) {
        Ok(result) => result,
        Err(panic) => Err(Exception::from_panic(panic).thrown(cx)),
    }
}

/// A runtime's templates, in a slot of its isolate, where [`Scope::object`]
/// and [`Scope::function`] reach them, each made the first time.
#[derive(Default)]
pub(crate) struct HostTemplates {
    /// Host objects' classes, by their types.
    types: HashMap<TypeId, v8::Global<v8::FunctionTemplate>>,
    /// Functions' and members' data's, objects that only wrap their cells.
    data: Option<v8::Global<v8::ObjectTemplate>>,
}

/// The class of the host objects of the type `ty`, made the first time, named
/// for the type, with the members it declares.
fn template<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    ty: &HostType,
) -> v8::Local<'s, v8::FunctionTemplate> {
    let templates = scope.get_slot::<HostTemplates>().unwrap();
    if let Some(template) = templates.types.get(&ty.type_id) {
        return v8::Local::new(scope, template);
    }
    // The type's own name, without its path or generic arguments.
    let name = (ty.name)();
    let name = name.split('<').next().unwrap_or(name);
    let name = name.rsplit("::").next().unwrap_or(name);
    let template = class(scope, name, ty, (ty.members)());
    let global = v8::Global::new(scope, template);
    scope
        .get_slot_mut::<HostTemplates>()
        .unwrap()
        .types
        .insert(ty.type_id, global);
    template
}

/// A class named `name` of host objects of the type `ty`, with `members`:
/// its accessors on its objects, with one function each for getting and
/// setting, its methods on its prototype, and `ty`'s interceptors as
/// `members` asks.
fn class<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    name: &str,
    ty: &HostType,
    members: MemberList,
) -> v8::Local<'s, v8::FunctionTemplate> {
    let class = v8::FunctionTemplate::builder(illegal_constructor).build(scope);
    class.set_class_name(v8::String::new(scope, name).unwrap());
    // Has V8 check, for each call to a member, that it's on an object of the
    // class, which the callbacks count on.
    let signature = v8::Signature::new(scope, class);
    let instance = class.instance_template(scope);
    let prototype = class.prototype_template(scope);
    let mut accessors: Vec<(String, [Option<v8::Local<v8::FunctionTemplate>>; 2])> = Vec::new();
    for member in members.members {
        let mut builder = v8::FunctionTemplate::builder_raw(member.call)
            .signature(signature)
            .length(member.length)
            .constructor_behavior(v8::ConstructorBehavior::Throw);
        if let Some(cell) = member.closure {
            builder = builder.data(data_object(scope, cell).into());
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
        instance.set_accessor_property(
            key.into(),
            getter,
            setter,
            v8::PropertyAttribute::DONT_DELETE,
        );
    }
    if members.named {
        instance.set_named_property_handler(
            v8::NamedPropertyHandlerConfiguration::new()
                .getter_raw(ty.named_get)
                .setter_raw(ty.named_set)
                .enumerator_raw(ty.named_keys)
                .flags(v8::PropertyHandlerFlags::ONLY_INTERCEPT_STRINGS),
        );
    }
    if members.indexed {
        instance.set_indexed_property_handler(
            v8::IndexedPropertyHandlerConfiguration::new()
                .getter_raw(ty.indexed_get)
                .setter_raw(ty.indexed_set)
                .enumerator_raw(ty.indexed_keys),
        );
    }
    class
}

/// The constructor of the classes here, which a script reaches as a host
/// object's `constructor`: only Rust makes their objects, as `new` would make
/// one without its cell.
fn illegal_constructor<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    _: v8::FunctionCallbackArguments<'s>,
    _: v8::ReturnValue<'s, v8::Value>,
) {
    let error = Scope::wrap(scope).type_error("Illegal constructor");
    scope.throw_exception(error.0);
}

/// A type of host object, as this needs it: its interceptors, and the
/// members it declares.
struct HostType {
    type_id: TypeId,
    /// The type's name, as `std::any::type_name` gives it.
    name: fn() -> &'static str,
    /// The members of its class, as it declares them.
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

        /// The name of a property an interceptor was called for, if it's a
        /// string, in `buffer` if it fits, as most do, rather than allocated.
        /// Symbols aren't intercepted (`ONLY_INTERCEPT_STRINGS`).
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

        /// Returns what a getter got to V8.
        ///
        /// # Safety
        ///
        /// `info` must be what V8 passed the getter `cx` is for.
        unsafe fn return_get<'s>(
            cx: &mut Scope<'s, '_>,
            info: *const v8::PropertyCallbackInfo<v8::Value>,
            result: Result<Option<Value<'s>>, Thrown<'s>>,
        ) -> v8::Intercepted {
            match result {
                Ok(Some(value)) => {
                    // SAFETY: the caller's.
                    v8::ReturnValue::from_property_callback_info(unsafe { &*info }).set(value.0);
                    v8::Intercepted::kYes
                }
                Ok(None) => v8::Intercepted::kNo,
                Err(thrown) => {
                    cx.0.throw_exception(thrown.0);
                    v8::Intercepted::kYes
                }
            }
        }

        /// Returns what a setter did to V8.
        ///
        /// # Safety
        ///
        /// `info` must be what V8 passed the setter `cx` is for.
        unsafe fn return_set<'s>(
            cx: &mut Scope<'s, '_>,
            info: *const v8::PropertyCallbackInfo<v8::Boolean>,
            result: Result<bool, Thrown<'s>>,
        ) -> v8::Intercepted {
            match result {
                Ok(true) => {
                    // SAFETY: the caller's.
                    v8::ReturnValue::from_property_callback_info(unsafe { &*info }).set_bool(true);
                    v8::Intercepted::kYes
                }
                Ok(false) => v8::Intercepted::kNo,
                Err(thrown) => {
                    cx.0.throw_exception(thrown.0);
                    v8::Intercepted::kYes
                }
            }
        }

        /// Returns the keys an enumerator got to V8: those that are array
        /// indices if `indices`, else the others.
        ///
        /// # Safety
        ///
        /// `info` must be what V8 passed the enumerator `cx` is for.
        unsafe fn return_keys<'s>(
            cx: &mut Scope<'s, '_>,
            info: *const v8::PropertyCallbackInfo<v8::Array>,
            result: Result<Vec<String>, Thrown<'s>>,
            indices: bool,
        ) {
            /// Whether `key` is an array index, which V8 asks the indexed
            /// interceptors for, rather than the named ones.
            fn array_index(key: &str) -> Option<u32> {
                let index: u32 = key.parse().ok()?;
                (index != u32::MAX && index.to_string() == key).then_some(index)
            }

            let keys = match result {
                Ok(keys) => keys,
                Err(thrown) => {
                    cx.0.throw_exception(thrown.0);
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

        /// The host object of the type `T` an interceptor was called for.
        ///
        /// # Safety
        ///
        /// `info` must be what V8 passed an interceptor of `T`'s template
        /// that's running, for `cx`. The object lives while it runs.
        unsafe fn object_of<'a, T: HostObject, I>(
            cx: &mut Scope,
            info: *const v8::PropertyCallbackInfo<I>,
        ) -> &'a T {
            /// The value of the cell of the object an interceptor was called
            /// for.
            ///
            /// # Safety
            ///
            /// `info` must be what V8 passed an interceptor of a host object
            /// template that's running, for `cx`.
            unsafe fn holder(
                cx: &mut Scope,
                info: *const v8::PropertyCallbackInfo<()>,
            ) -> NonNull<()> {
                unsafe extern "C" {
                    /// rusty_v8's binding of V8's
                    /// `PropertyCallbackInfo::Holder`, in the V8 library this
                    /// crate links. rusty_v8 offers it only through
                    /// `PropertyCallbackArguments`, which only its own wrappers
                    /// of Rust callbacks can make.
                    fn v8__PropertyCallbackInfo__Holder(
                        info: *const v8::PropertyCallbackInfo<()>,
                    ) -> v8::Local<'static, v8::Object>;
                }

                // SAFETY: the caller's. A `Local` is the pointer to its handle
                // that the binding returns (`#[repr(C)]`), here for as long as
                // the interceptor runs.
                let holder = unsafe { v8__PropertyCallbackInfo__Holder(info) };
                // SAFETY: the holder, an API wrapper of a host object
                // template, lives while the interceptor runs, which `holder`
                // is for.
                let cell = unsafe { HostCell::unwrapping(&mut cx.0, holder) };
                cell.expect("a host object wraps a cell").value
            }

            // SAFETY: the caller's: `T`'s objects' cells hold `T`s.
            unsafe { holder(cx, info.cast()).cast::<T>().as_ref() }
        }

        // The interceptors of `T`'s template. V8 calls them with its own
        // arguments, which, as `T`'s methods, they read and answer through a
        // `Frame` and `Scope`.
        //
        // SAFETY: V8 calls them only as the interceptors of `T`'s template,
        // which `template` registers them as.
        unsafe extern "C" fn named_get<T: HostObject>(
            key: v8::SealedLocal<v8::Name>,
            info: *const v8::PropertyCallbackInfo<v8::Value>,
        ) -> v8::Intercepted {
            let mut frame = pin!(unsafe { Frame::interceptor(info.cast()) });
            let cx = frame.as_mut().scope();
            let mut buffer = [MaybeUninit::uninit(); NAME_BUFFER];
            let Some(name) = (unsafe { property_name(cx, key, &mut buffer) }) else {
                return v8::Intercepted::kNo;
            };
            let object = unsafe { object_of::<T, _>(cx, info) };
            let result = catch(cx, |cx| object.get(cx, Key::Name(&name)));
            unsafe { return_get(cx, info, result) }
        }

        unsafe extern "C" fn indexed_get<T: HostObject>(
            index: u32,
            info: *const v8::PropertyCallbackInfo<v8::Value>,
        ) -> v8::Intercepted {
            let mut frame = pin!(unsafe { Frame::interceptor(info.cast()) });
            let cx = frame.as_mut().scope();
            let object = unsafe { object_of::<T, _>(cx, info) };
            let result = catch(cx, |cx| object.get(cx, Key::Index(index)));
            unsafe { return_get(cx, info, result) }
        }

        unsafe extern "C" fn named_set<T: HostObject>(
            key: v8::SealedLocal<v8::Name>,
            value: v8::SealedLocal<v8::Value>,
            info: *const v8::PropertyCallbackInfo<v8::Boolean>,
        ) -> v8::Intercepted {
            let mut frame = pin!(unsafe { Frame::interceptor(info.cast()) });
            let cx = frame.as_mut().scope();
            let mut buffer = [MaybeUninit::uninit(); NAME_BUFFER];
            let Some(name) = (unsafe { property_name(cx, key, &mut buffer) }) else {
                return v8::Intercepted::kNo;
            };
            // SAFETY: V8 passed `value` to this setter.
            let value = Value(unsafe { cx.0.unseal(value) });
            let object = unsafe { object_of::<T, _>(cx, info) };
            let result = catch(cx, |cx| object.set(cx, Key::Name(&name), value));
            unsafe { return_set(cx, info, result) }
        }

        unsafe extern "C" fn indexed_set<T: HostObject>(
            index: u32,
            value: v8::SealedLocal<v8::Value>,
            info: *const v8::PropertyCallbackInfo<v8::Boolean>,
        ) -> v8::Intercepted {
            let mut frame = pin!(unsafe { Frame::interceptor(info.cast()) });
            let cx = frame.as_mut().scope();
            // SAFETY: V8 passed `value` to this setter.
            let value = Value(unsafe { cx.0.unseal(value) });
            let object = unsafe { object_of::<T, _>(cx, info) };
            let result = catch(cx, |cx| object.set(cx, Key::Index(index), value));
            unsafe { return_set(cx, info, result) }
        }

        unsafe extern "C" fn named_keys<T: HostObject>(
            info: *const v8::PropertyCallbackInfo<v8::Array>,
        ) {
            let mut frame = pin!(unsafe { Frame::interceptor(info.cast()) });
            let cx = frame.as_mut().scope();
            let object = unsafe { object_of::<T, _>(cx, info) };
            let result = catch(cx, |cx| object.keys(cx));
            unsafe { return_keys(cx, info, result, false) }
        }

        unsafe extern "C" fn indexed_keys<T: HostObject>(
            info: *const v8::PropertyCallbackInfo<v8::Array>,
        ) {
            let mut frame = pin!(unsafe { Frame::interceptor(info.cast()) });
            let cx = frame.as_mut().scope();
            let object = unsafe { object_of::<T, _>(cx, info) };
            let result = catch(cx, |cx| object.keys(cx));
            unsafe { return_keys(cx, info, result, true) }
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
