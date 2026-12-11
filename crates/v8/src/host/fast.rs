//! Typed members: members whose arguments and results are primitives, which
//! V8 calls directly from optimized code as fast API calls.
//!
//! Each typed member has two callbacks, both generic over its closure:
//!
//! - the fast callback, which V8 calls from optimized code with the arguments
//!   unconverted, after the member's signature has V8 check that the receiver
//!   is an object of the member's class;
//! - the slow callback, which V8 calls from code it hasn't optimized, and
//!   which converts the arguments as V8 would for the fast callback.

use std::ffi::c_void;
use std::marker::PhantomData;
use std::panic::{self, AssertUnwindSafe};

use v8::MapFnTo;
use v8::fast_api::{
    CFunction, CFunctionInfo, CTypeInfo, FastApiCallbackOptions, Int64Representation, Type,
};

use super::error::Error;
use super::host_ref;
use super::members::{Member, MemberKind, Name, receiver_and_closure};
use crate::Scope;

/// A typed method of `T`'s objects ([`Members::method`](crate::Members::method)):
/// a closure that takes a `&T` and up to six arguments, each a [`Primitive`]
/// or a reference to a host object's value, and returns a [`Returns`]. `A`
/// tells apart the implementations for each signature.
pub trait Method<T, A>: sealed::Method<T, A> {}

impl<T, A, F: sealed::Method<T, A>> Method<T, A> for F {}

/// An argument type of a typed member:
///
/// - `bool`, `i32`, `u32`, `f32` or `f64`, to which a script's argument is
///   converted by JavaScript's `ToBoolean`, `ToInt32` (as `x | 0` does),
///   `ToUint32` (as `x >>> 0` does) or `ToNumber`, which can run the script's
///   code, such as its `valueOf`;
/// - `i64` or `u64`, which take a BigInt, wrapped to 64 bits as
///   `BigInt.asIntN(64, x)` and `BigInt.asUintN(64, x)` do, and throw a
///   `TypeError` for any other value.
pub trait Primitive: sealed::Primitive {}

/// The result type of a typed member: a [`Primitive`] (`i64` and `u64` are
/// returned as BigInts, whatever their value), or `()`, or either of them in
/// a `Result` with an [`Error`] to throw.
pub trait Returns: sealed::Returns {}

impl<R: sealed::Returns> Returns for R {}

/// The traits behind [`Primitive`], [`Returns`] and [`Method`], which only
/// this crate implements, as their methods use V8's types.
pub(super) mod sealed {
    use super::*;

    /// A fast callback's return type: a [`Primitive`], or `()`.
    pub trait Output: Default + Copy + 'static {
        /// The type, as V8 describes a fast callback's types.
        const TYPE: CTypeInfo;

        /// Sets it as a slow callback's return value.
        fn set(self, cx: &mut Scope, rv: &mut v8::ReturnValue<v8::Value>);
    }

    /// An [`Argument`] that is its own parameter type.
    pub trait Primitive: Output + for<'a> Argument<Param<'a> = Self> {}

    /// An argument type of a typed method: a [`Primitive`], or a host object's
    /// value, a `&U`.
    pub trait Argument {
        /// The closure's parameter, for a call whose arguments live for `'a`.
        type Param<'a>;

        /// The fast callback's parameter.
        type Fast<'a>;

        /// The fast callback parameter's type, as V8 describes a fast
        /// callback's types.
        const TYPE: CTypeInfo;

        /// A slow call's argument `value`, the `index`th (from 0), converted
        /// as V8 converts a fast call's; or, for a `&U`, a `TypeError` if it
        /// isn't a host object whose Rust value is a `U`. `None` after
        /// throwing.
        fn from_slow<'s>(
            cx: &mut Scope<'s, '_>,
            value: v8::Local<'s, v8::Value>,
            index: usize,
        ) -> Option<Self::Param<'s>>;

        /// A fast call's argument, or `None` if it isn't a host object of the
        /// right type, which the fast callback then throws for.
        ///
        /// # Safety
        ///
        /// `options` must be what V8 passed the running fast call, and `value`
        /// its argument, which it keeps alive for `'a`.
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
        fn member(self, name: Name, kind: MemberKind) -> Member;
    }
}

use sealed::Argument;

impl sealed::Output for () {
    const TYPE: CTypeInfo = Type::Void.as_info();

    #[inline]
    fn set(self, _: &mut Scope, _: &mut v8::ReturnValue<v8::Value>) {}
}

/// Implements [`Primitive`] for `bool`, `i32`, `u32`, `f32` and `f64`, given
/// their names in V8's fast call types, the `ReturnValue` method a slow
/// callback returns them with, and how V8 converts a fast call's argument to
/// them.
macro_rules! number {
    ($($type:ty: $kind:ident, $set:ident, |$cx:ident, $value:ident| $convert:expr;)*) => {$(
        impl Primitive for $type {}

        impl sealed::Primitive for $type {}

        impl sealed::Output for $type {
            const TYPE: CTypeInfo = Type::$kind.as_info();

            #[inline]
            fn set(self, _: &mut Scope, rv: &mut v8::ReturnValue<v8::Value>) {
                rv.$set(self.into());
            }
        }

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

number! {
    bool: Bool, set_bool, |cx, value| Some(value.boolean_value(&cx.0));
    i32: Int32, set_int32, |cx, value| value.int32_value(&cx.0);
    u32: Uint32, set_uint32, |cx, value| value.uint32_value(&cx.0);
    f32: Float32, set_double, |cx, value| value.number_value(&cx.0).map(|value| value as f32);
    f64: Float64, set_double, |cx, value| value.number_value(&cx.0);
}

/// Implements [`Primitive`] for 64-bit integers, which members take and
/// return as BigInts, as a number can't hold them all exactly. `$read` is the
/// `v8::BigInt` method that reads one wrapped to 64 bits, as V8 converts a
/// fast call's argument.
macro_rules! bigint {
    ($($type:ty: $kind:ident, $new:ident, $read:ident;)*) => {$(
        impl Primitive for $type {}

        impl sealed::Primitive for $type {}

        impl sealed::Output for $type {
            const TYPE: CTypeInfo = Type::$kind.as_info();

            #[inline]
            fn set(self, cx: &mut Scope, rv: &mut v8::ReturnValue<v8::Value>) {
                rv.set(cx.$new(self).0);
            }
        }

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

bigint! {
    i64: Int64, bigint_i64, i64_value;
    u64: Uint64, bigint_u64, u64_value;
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
/// from its associated type; `Fn(&T, A)` does, from the closure's parameters,
/// with some lifetime for a `&U`, which no callback calls it with.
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
                    let (this, f) = unsafe {
                        receiver_and_closure::<T, F>(&mut cx.0, args.this(), args.data())
                    };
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
                        receiver_and_closure::<T, F>(options.isolate_unchecked_mut(), receiver, data)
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

/// A fast callback's return value: what its closure returns; or, after
/// throwing the error it returns, or an `Error` if it panics, a default
/// value, which V8 ignores.
///
/// # Safety
///
/// `options` must be what V8 passed the running fast call.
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
