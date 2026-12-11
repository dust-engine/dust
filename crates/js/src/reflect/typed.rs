//! Typed fields: fields of booleans, numbers and entities, which scripts read
//! and write as JavaScript primitives.
//!
//! Their accessors are typed members, which V8 calls from optimized code as
//! fast API calls. [`TypedField`] describes each type by the fast API types
//! its getter returns and its setter takes:
//!
//! | Rust type                              | Scripts read                           | Scripts assign                  |
//! |----------------------------------------|----------------------------------------|---------------------------------|
//! | `bool`, `f32`, `f64`                   | a boolean or number                    | the same                        |
//! | `i8`, `i16`, `i32`, `u8`, `u16`, `u32` | a number                               | a number the type holds exactly |
//! | `isize`, `usize`                       | a number; a `RangeError` past 2^53 - 1 | a safe integer the type holds   |
//! | `i64`, `u64`                           | a BigInt                               | a BigInt, wrapped to 64 bits    |
//! | `Entity`                               | a BigInt of its bits                   | a BigInt of an entity's bits    |
//!
//! Sizes are numbers rather than BigInts because scripts do arithmetic with
//! them, and entities are BigInts so that two copies of one are `===`.
//!
//! [`typed_fields!`] lists the types, for the code that handles each of them.

use bevy::ecs::entity::Entity;
use bevy::reflect::Reflect;
use dust_v8::{BigInt, Error, Exception, Primitive, Scope, Value};

/// A typed field's type.
pub(crate) trait TypedField: Reflect + Copy {
    /// The type's name in `nested.js`.
    const KIND: &'static str;
    /// What a typed getter returns for this type.
    type Js: Primitive + IntoValue;
    /// What a typed setter takes for this type.
    type JsInput: Primitive + FromValue;

    fn into_js(self) -> Result<Self::Js, Error>;

    fn from_js_input(input: Self::JsInput) -> Result<Self, Error>;

    /// The value as a JavaScript value, for code that isn't a typed member.
    #[inline(always)]
    fn to_value<'s>(self, cx: &mut Scope<'s, '_>) -> Result<Value<'s>, Exception<'s>> {
        match self.into_js() {
            Ok(js) => Ok(js.into_value(cx)),
            Err(error) => Err(error.to_exception(cx)),
        }
    }

    /// `value` as this type, for code that isn't a typed member. Stricter than
    /// a typed setter, whose argument V8 converts (`'1'` to `1`): `value` must
    /// already be a value of `JsInput`'s JavaScript type.
    fn from_value<'s>(cx: &mut Scope<'s, '_>, value: Value<'s>) -> Result<Self, Exception<'s>> {
        let input = Self::JsInput::from_value(cx, value)?;
        Self::from_js_input(input).map_err(|error| error.to_exception(cx))
    }
}

/// Expands code for each typed field type.
///
/// - `typed_fields!(match ty, |T| body)` evaluates to `Some(body)`, with the
///   type alias `T` set to the typed field type whose `TypeId` is `ty`, or to
///   `None` if there's none.
/// - `typed_fields!(for |T| body)` runs `body` once for each type.
macro_rules! typed_fields {
    (@types [$($field:ty),*] match $ty:expr, |$T:ident| $body:expr) => {{
        let ty: ::std::any::TypeId = $ty;
        $(if ty == ::std::any::TypeId::of::<$field>() {
            type $T = $field;
            Some($body)
        } else)* {
            None
        }
    }};
    (@types [$($field:ty),*] for |$T:ident| $body:expr) => {
        $({
            type $T = $field;
            $body;
        })*
    };
    ($($input:tt)*) => {
        $crate::reflect::typed::typed_fields!(@types [
            bool, f32, f64, i8, i16, i32, u8, u16, u32, i64, u64,
            ::bevy::ecs::entity::Entity, isize, usize
        ] $($input)*)
    };
}

pub(crate) use typed_fields;

/// Types that scripts read and assign as themselves.
macro_rules! as_itself {
    ($($ty:ty: $kind:literal),*) => {$(
        impl TypedField for $ty {
            const KIND: &'static str = $kind;
            type Js = $ty;
            type JsInput = $ty;

            #[inline(always)]
            fn into_js(self) -> Result<$ty, Error> {
                Ok(self)
            }

            #[inline(always)]
            fn from_js_input(input: $ty) -> Result<$ty, Error> {
                Ok(input)
            }
        }
    )*};
}

as_itself!(bool: "bool", f32: "f32", f64: "f64", i64: "i64", u64: "u64");

/// Integers of 32 bits or fewer: read as the fast API's `i32` or `u32`, and
/// assigned as a number that must be an integer the type holds.
macro_rules! small_integer {
    ($($ty:ty: $kind:literal => $js:ty),*) => {$(
        impl TypedField for $ty {
            const KIND: &'static str = $kind;
            type Js = $js;
            type JsInput = f64;

            #[inline(always)]
            fn into_js(self) -> Result<$js, Error> {
                Ok(self.into())
            }

            #[inline(always)]
            fn from_js_input(input: f64) -> Result<$ty, Error> {
                number_to_integer(input)
            }
        }
    )*};
}

small_integer!(
    i8: "i8" => i32, i16: "i16" => i32, i32: "i32" => i32,
    u8: "u8" => u32, u16: "u16" => u32, u32: "u32" => u32
);

impl TypedField for isize {
    const KIND: &'static str = "isize";
    type Js = f64;
    type JsInput = f64;

    #[inline(always)]
    fn into_js(self) -> Result<f64, Error> {
        if self.unsigned_abs() as u64 <= MAX_SAFE_INTEGER {
            Ok(self as f64)
        } else {
            Err(unsafe_integer(self))
        }
    }

    #[inline(always)]
    fn from_js_input(input: f64) -> Result<isize, Error> {
        number_to_integer(input)
    }
}

impl TypedField for usize {
    const KIND: &'static str = "usize";
    type Js = f64;
    type JsInput = f64;

    #[inline(always)]
    fn into_js(self) -> Result<f64, Error> {
        if self as u64 <= MAX_SAFE_INTEGER {
            Ok(self as f64)
        } else {
            Err(unsafe_integer(self))
        }
    }

    #[inline(always)]
    fn from_js_input(input: f64) -> Result<usize, Error> {
        number_to_integer(input)
    }
}

impl TypedField for Entity {
    const KIND: &'static str = "entity";
    type Js = u64;
    type JsInput = u64;

    #[inline(always)]
    fn into_js(self) -> Result<u64, Error> {
        Ok(self.to_bits())
    }

    #[inline(always)]
    fn from_js_input(input: u64) -> Result<Entity, Error> {
        entity_from_bits(input)
    }
}

/// A fast API type that converts to a JavaScript value.
pub(crate) trait IntoValue {
    fn into_value<'s>(self, cx: &mut Scope<'s, '_>) -> Value<'s>;
}

/// A fast API type that a JavaScript value of its own type converts to.
pub(crate) trait FromValue: Sized {
    fn from_value<'s>(cx: &mut Scope<'s, '_>, value: Value<'s>) -> Result<Self, Exception<'s>>;
}

macro_rules! into_value {
    ($($ty:ty => |$cx:ident, $value:ident| $convert:expr),* $(,)?) => {$(
        impl IntoValue for $ty {
            #[inline(always)]
            fn into_value<'s>(self, $cx: &mut Scope<'s, '_>) -> Value<'s> {
                let $value = self;
                $convert
            }
        }
    )*};
}

into_value! {
    bool => |cx, value| cx.boolean(value),
    f32 => |cx, value| cx.number(f64::from(value)),
    f64 => |cx, value| cx.number(value),
    i32 => |cx, value| cx.number(f64::from(value)),
    u32 => |cx, value| cx.number(f64::from(value)),
    i64 => |cx, value| cx.bigint_i64(value),
    u64 => |cx, value| cx.bigint_u64(value),
}

impl FromValue for bool {
    fn from_value<'s>(cx: &mut Scope<'s, '_>, value: Value<'s>) -> Result<bool, Exception<'s>> {
        value
            .as_bool()
            .ok_or_else(|| cx.type_error("not a boolean"))
    }
}

impl FromValue for f32 {
    fn from_value<'s>(cx: &mut Scope<'s, '_>, value: Value<'s>) -> Result<f32, Exception<'s>> {
        number(cx, value).map(|value| value as f32)
    }
}

impl FromValue for f64 {
    fn from_value<'s>(cx: &mut Scope<'s, '_>, value: Value<'s>) -> Result<f64, Exception<'s>> {
        number(cx, value)
    }
}

impl FromValue for i64 {
    fn from_value<'s>(cx: &mut Scope<'s, '_>, value: Value<'s>) -> Result<i64, Exception<'s>> {
        bigint(cx, value).map(BigInt::wrapping_i64)
    }
}

impl FromValue for u64 {
    fn from_value<'s>(cx: &mut Scope<'s, '_>, value: Value<'s>) -> Result<u64, Exception<'s>> {
        bigint(cx, value).map(BigInt::wrapping_u64)
    }
}

/// `value` if it's a number, or else a `TypeError`.
fn number<'s>(cx: &mut Scope<'s, '_>, value: Value<'s>) -> Result<f64, Exception<'s>> {
    value
        .as_number()
        .ok_or_else(|| cx.type_error("not a number"))
}

/// `value` if it's a BigInt, or else a `TypeError`.
fn bigint<'s>(cx: &mut Scope<'s, '_>, value: Value<'s>) -> Result<BigInt<'s>, Exception<'s>> {
    value
        .as_bigint()
        .ok_or_else(|| cx.type_error("not a BigInt"))
}

/// The entity whose bits ([`Entity::to_bits`]) are `bits`, or a `TypeError`
/// if no entity has them.
pub(crate) fn entity_from_bits(bits: u64) -> Result<Entity, Error> {
    Entity::try_from_bits(bits)
        .ok_or_else(|| Error::TypeError(format!("{bits}n isn't an entity").into()))
}

/// JavaScript's `Number.MAX_SAFE_INTEGER`: integers up to this magnitude are
/// the safe integers, which a number holds exactly.
const MAX_SAFE_INTEGER: u64 = (1 << 53) - 1;

/// `value` as a `T`, or a `RangeError` if it isn't a safe integer that a `T`
/// holds.
fn number_to_integer<T: TryFrom<i64>>(value: f64) -> Result<T, Error> {
    if value.fract() == 0.0
        && value.abs() <= MAX_SAFE_INTEGER as f64
        && let Ok(value) = T::try_from(value as i64)
    {
        return Ok(value);
    }
    Err(Error::RangeError(
        format!(
            "{value} isn't a safe integer that {} holds",
            std::any::type_name::<T>()
        )
        .into(),
    ))
}

/// The `RangeError` for a size that a number can't hold exactly.
fn unsafe_integer(value: impl std::fmt::Display) -> Error {
    Error::RangeError(format!("{value} isn't a safe integer, which a number holds exactly").into())
}
