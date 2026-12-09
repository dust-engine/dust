//! Reflected values, for scripts: any value Bevy reflects
//! ([`PartialReflect`]), such as an [`Entity`](bevy::ecs::entity::Entity), as
//! a JavaScript value ([`to_js`]).
//!
//! Booleans, numbers and strings become JavaScript's own, of one type for each
//! Rust type, whatever the value: `i64` and `u64` become BigInts, which hold
//! them exactly; `isize` and `usize`, sizes and indices, which scripts do
//! arithmetic with, numbers, and converting one that isn't a safe integer
//! (past 2^53 - 1), which a number can't hold exactly, throws a `RangeError`.
//! Any other value becomes a [`Reflected`], a host object that holds a copy of
//! it, of a class of its type, named for it (`Entity`), and made at runtime
//! from its [`TypeInfo`] the first time a value of the type is made
//! ([`Classes`]). The class has:
//!
//! - an accessor for each of a struct's fields, which reads it as [`to_js`]
//!   converts it; one of a field of a boolean or a number reads it as a
//!   typed member, which V8 calls as a fast API call;
//! - `toString()`, the value's `Debug` text, such as `5v1` for an entity, which
//!   V8 doesn't call to describe it, as a console does (`[object Entity]`);
//! - `equals(other)`, whether `other`, a reflected value, is equal to it
//!   ([`PartialReflect::reflect_partial_eq`]), which throws a `TypeError` for
//!   any other value: each conversion makes a new object, so two objects of
//!   one value aren't `===`.
//!
//! A script can't change the copy. Only a struct's fields are accessors yet,
//! not those of tuples, tuple structs and enums, nor the items of lists,
//! arrays, maps and sets.

use std::any::{Any, TypeId};
use std::borrow::Cow;
use std::cell::RefCell;
use std::rc::Rc;

use bevy::reflect::{PartialReflect, Reflect, ReflectRef, TypeInfo};
use bevy::utils::TypeIdHashMap;
use dust_v8::{Class, Error, Exception, Members, Scope, Value};

/// A reflected value, for scripts: a host object that holds a copy of it.
pub(crate) struct Reflected(Box<dyn PartialReflect>);

impl Reflected {
    /// The value, if it's a `T`.
    pub(crate) fn downcast_ref<T: Reflect>(&self) -> Option<&T> {
        self.0.try_downcast_ref()
    }
}

/// The classes of reflected values, by their types, each made the first time
/// a value of its type is made, in the runtime of the scope that makes it.
/// One runtime's, as a class can be used only in the runtime that made it. A
/// type's `TypeId` is a hash already, so the map doesn't hash it again.
#[derive(Default)]
pub(crate) struct Classes(RefCell<TypeIdHashMap<Rc<Class>>>);

impl Classes {
    /// The class of the values of the type `ty`, which is `value`'s, made the
    /// first time.
    fn get<'s>(
        self: &Rc<Self>,
        cx: &mut Scope<'s, '_>,
        ty: TypeId,
        value: &dyn PartialReflect,
    ) -> Result<Rc<Class>, Exception<'s>> {
        if let Some(class) = self.0.borrow().get(&ty) {
            return Ok(class.clone());
        }
        let Some(info) = value.get_represented_type_info() else {
            return Err(cx.type_error("no type information available"));
        };
        let class = Rc::new(self.declare(cx, info));
        self.0.borrow_mut().insert(ty, class.clone());
        Ok(class)
    }

    /// A new class of the values of the type `info` describes, with its
    /// members.
    fn declare(self: &Rc<Self>, cx: &mut Scope, info: &'static TypeInfo) -> Class {
        let path = info.type_path_table();
        let name = path.ident().unwrap_or(path.short_path());
        cx.class::<Reflected>(name, |members| {
            members.js_method("toString", |this: &Reflected, cx, _| {
                cx.string(&format!("{:?}", this.0))
            });
            members.method("equals", |this: &Reflected, other: &Reflected| {
                this.0.reflect_partial_eq(&*other.0).unwrap_or(false)
            });
            if let TypeInfo::Struct(info) = info {
                for (index, field) in info.iter().enumerate() {
                    self.field(members, field.name(), field.type_id(), index);
                }
            }
        })
    }

    /// Declares the accessor of the field `index` of a struct, named `name`,
    /// whose type is `ty`: a typed getter if its type is a boolean or a
    /// number.
    fn field(
        self: &Rc<Self>,
        members: &mut Members<Reflected>,
        name: &str,
        ty: TypeId,
        index: usize,
    ) {
        /// A typed getter, which reads a field of the type `$field` as `$js`,
        /// converted by `$convert`, for each `$field => $js: |value| $convert`.
        macro_rules! typed {
            ($($field:ty => $js:ty: |$value:ident| $convert:expr),* $(,)?) => {$(
                if ty == TypeId::of::<$field>() {
                    members.getter(name, move |this: &Reflected| -> Result<$js, Error> {
                        let $value = typed_field::<$field>(this, index)?;
                        $convert
                    });
                    return;
                }
            )*};
        }
        typed! {
            bool => bool: |value| Ok(value),
            f32 => f32: |value| Ok(value),
            f64 => f64: |value| Ok(value),
            i8 => i32: |value| Ok(value.into()),
            i16 => i32: |value| Ok(value.into()),
            i32 => i32: |value| Ok(value),
            u8 => u32: |value| Ok(value.into()),
            u16 => u32: |value| Ok(value.into()),
            u32 => u32: |value| Ok(value),
            i64 => i64: |value| Ok(value),
            u64 => u64: |value| Ok(value),
            isize => f64: |value| isize_to_number(value).map_err(range_error),
            usize => f64: |value| usize_to_number(value).map_err(range_error),
        }
        let classes = self.clone();
        members.js_getter(name, move |this: &Reflected, cx| {
            let Some(field) = struct_field(&*this.0, index) else {
                return Err(cx.type_error(MISSING_FIELD));
            };
            to_js(cx, &classes, field)
        });
    }
}

/// What reading a field the value doesn't have throws, as a dynamic value can
/// lack a field of the type it represents.
const MISSING_FIELD: &str = "the value doesn't have this field of its type";

/// The field `index` of `value`, if it's a struct.
fn struct_field(value: &dyn PartialReflect, index: usize) -> Option<&dyn PartialReflect> {
    match value.reflect_ref() {
        ReflectRef::Struct(value) => value.field_at(index),
        _ => None,
    }
}

/// The field `index` of a struct, a `T`.
fn typed_field<T: Reflect + Copy>(this: &Reflected, index: usize) -> Result<T, Error> {
    struct_field(&*this.0, index)
        .and_then(|field| field.try_downcast_ref::<T>())
        .copied()
        .ok_or(Error::TypeError(Cow::Borrowed(MISSING_FIELD)))
}

/// `value` as a JavaScript value: a boolean, number, BigInt or string, if
/// it's one; or else a copy of it, in a [`Reflected`] of its type's class.
///
/// Throws a `TypeError` if `value` has no type, as a dynamic value can lack
/// one, or can't be copied.
pub(crate) fn to_js<'s>(
    cx: &mut Scope<'s, '_>,
    classes: &Rc<Classes>,
    value: &dyn PartialReflect,
) -> Result<Value<'s>, Exception<'s>> {
    // The value's type: its own, if it's a `Reflect`, as all but dynamic
    // values are, which may be a primitive's; or else the type it represents.
    let ty = match value.try_as_reflect() {
        Some(value) => {
            let value: &dyn Any = value;
            let ty = value.type_id();
            if let Some(primitive) = primitive(cx, ty, value) {
                return primitive;
            }
            ty
        }
        None => match value.get_represented_type_info() {
            Some(info) => info.type_id(),
            None => return Err(cx.type_error("no type information available")),
        },
    };
    let class = classes.get(cx, ty, value)?;
    let copy = match value.reflect_clone() {
        Ok(copy) => copy.into_partial_reflect(),
        Err(_) => value.to_dynamic().map_err(|error| {
            cx.type_error(&format!(
                "{} can't be copied: {error}",
                value.reflect_type_path()
            ))
        })?,
    };
    Ok(cx.instance(&class, Reflected(copy)))
}

/// JavaScript's `Number.MAX_SAFE_INTEGER`, the largest integer that a number
/// holds exactly and that no other integer rounds to, as are all those between
/// it and its negation: the safe integers.
const MAX_SAFE_INTEGER: u64 = (1 << 53) - 1;

/// `value`, whose type is `ty`, as a JavaScript boolean, number, BigInt or
/// string, if it's one, such as an `f32` or a `String`. It compares `ty` with
/// each of theirs, rather than downcasting `value` to each, as each downcast
/// calls through the vtable for the value's type.
fn primitive<'s>(
    cx: &mut Scope<'s, '_>,
    ty: TypeId,
    value: &dyn Any,
) -> Option<Result<Value<'s>, Exception<'s>>> {
    /// Converts `$value`, a `&$type`, with `$convert`, if `ty` is `$type`.
    macro_rules! convert {
        ($($type:ty => |$value:ident| $convert:expr),* $(,)?) => {$(
            if ty == TypeId::of::<$type>() {
                let $value = value.downcast_ref::<$type>().expect("`ty` is its type");
                return Some($convert);
            }
        )*};
    }
    convert! {
        bool => |value| Ok(cx.boolean(*value)),
        f32 => |value| Ok(cx.number(f64::from(*value))),
        f64 => |value| Ok(cx.number(*value)),
        i8 => |value| Ok(cx.number(f64::from(*value))),
        i16 => |value| Ok(cx.number(f64::from(*value))),
        i32 => |value| Ok(cx.number(f64::from(*value))),
        u8 => |value| Ok(cx.number(f64::from(*value))),
        u16 => |value| Ok(cx.number(f64::from(*value))),
        u32 => |value| Ok(cx.number(f64::from(*value))),
        i64 => |value| Ok(cx.bigint_i64(*value)),
        u64 => |value| Ok(cx.bigint_u64(*value)),
        isize => |value| match isize_to_number(*value) {
            Ok(value) => Ok(cx.number(value)),
            Err(error) => Err(cx.range_error(&error)),
        },
        usize => |value| match usize_to_number(*value) {
            Ok(value) => Ok(cx.number(value)),
            Err(error) => Err(cx.range_error(&error)),
        },
        String => |value| cx.string(value),
        &'static str => |value| cx.string(value),
        Cow<'static, str> => |value| cx.string(value),
        char => |value| cx.string(value.encode_utf8(&mut [0; 4])),
    }
    None
}

/// `value` as a number, or what converting it throws if it isn't a safe
/// integer, which a number holds exactly.
fn isize_to_number(value: isize) -> Result<f64, String> {
    if value.unsigned_abs() as u64 <= MAX_SAFE_INTEGER {
        Ok(value as f64)
    } else {
        Err(unsafe_integer(value))
    }
}

/// `value` as a number, or what converting it throws if it isn't a safe
/// integer, which a number holds exactly.
fn usize_to_number(value: usize) -> Result<f64, String> {
    if value as u64 <= MAX_SAFE_INTEGER {
        Ok(value as f64)
    } else {
        Err(unsafe_integer(value))
    }
}

/// A `RangeError` with `message`, for a typed getter to throw.
fn range_error(message: String) -> Error {
    Error::RangeError(message.into())
}

/// What converting `value`, an integer a number can't hold exactly, throws.
#[cold]
fn unsafe_integer(value: impl std::fmt::Display) -> String {
    format!("{value} isn't a safe integer, which a number holds exactly")
}

#[cfg(test)]
mod tests {
    use bevy::ecs::entity::Entity;
    use bevy::reflect::Reflect;
    use dust_v8::{Access, Runtime};

    use super::*;

    #[derive(Reflect, Clone)]
    pub(super) struct Inner {
        label: String,
    }

    #[derive(Reflect, Clone)]
    pub(super) struct Sample {
        x: f32,
        small: u8,
        negative: i16,
        flag: bool,
        big: u64,
        count: usize,
        letter: char,
        inner: Inner,
        entity: Entity,
    }

    pub(super) fn sample() -> Sample {
        Sample {
            x: 1.5,
            small: 200,
            negative: -3,
            flag: true,
            big: (1 << 53) + 1,
            count: 7,
            letter: 'z',
            inner: Inner {
                label: "hi".to_owned(),
            },
            entity: Entity::from_raw_u32(3).unwrap(),
        }
    }

    /// Runs each of `sources` in a context whose `v` is `value`, converted.
    fn eval(value: &dyn PartialReflect, sources: &[&str]) -> Vec<Result<String, String>> {
        let mut runtime = Runtime::new();
        let context = runtime.new_context();
        let classes = Rc::new(Classes::default());
        runtime.enter(&context, |cx| {
            let Ok(value) = to_js(cx, &classes, value) else {
                panic!("converting the value threw");
            };
            cx.set_global("v", value, Access::Writable).unwrap();
            sources.iter().map(|source| cx.eval(source)).collect()
        })
    }

    /// A struct's fields read as JavaScript's primitives, or as reflected
    /// values of their types' classes.
    #[test]
    fn reads_struct_fields() {
        let results = eval(
            &sample(),
            &[
                "[v.x, v.small, v.negative, v.flag, v.count, v.letter, v.inner.label].join()",
                "typeof v.big + ' ' + v.big",
                "typeof v.count",
                "v",
                "v.inner",
                "v.entity",
                "String(v.entity)",
                "Object.getPrototypeOf(v.entity).constructor.name",
                "Object.keys(Object.getPrototypeOf(v)).join()",
            ],
        );
        let expected = [
            "1.5,200,-3,true,7,z,hi",
            "bigint 9007199254740993",
            "number",
            "[object Sample]",
            "[object Inner]",
            "[object Entity]",
            "3v0",
            "Entity",
            "x,small,negative,flag,big,count,letter,inner,entity",
        ];
        for (result, expected) in results.iter().zip(expected) {
            assert_eq!(result.as_deref(), Ok(expected));
        }
    }

    /// Typed getters read the same once V8 has optimized the code that calls
    /// them, as fast API calls.
    #[test]
    fn reads_fields_from_optimized_code() {
        let hot = |field: &str| {
            format!(
                "(function () {{ let sum = 0; for (let i = 0; i < 100000; i++) \
                 sum += v.{field}; return sum; }})()"
            )
        };
        let big = "(function () { let sum = 0n; for (let i = 0; i < 100000; i++) \
                   sum += v.big; return sum; })()";
        let results = eval(
            &sample(),
            &[
                &hot("x"),
                &hot("small"),
                &hot("negative"),
                &hot("count"),
                big,
            ],
        );
        assert_eq!(
            results,
            [
                Ok("150000".into()),
                Ok("20000000".into()),
                Ok("-300000".into()),
                Ok("700000".into()),
                Ok("900719925474099300000".into()),
            ]
        );
    }

    /// A field of a size that isn't a safe integer throws a `RangeError`,
    /// from optimized code too.
    #[test]
    fn throws_for_unsafe_sizes() {
        #[derive(Reflect)]
        struct Sizes {
            size: usize,
            offset: isize,
            safe: isize,
        }
        let sizes = Sizes {
            size: 1 << 53,
            offset: -(1 << 53),
            safe: -((1 << 53) - 1),
        };
        let hot = |field: &str| {
            format!(
                "(function () {{ let last; for (let i = 0; i < 100000; i++) \
                 last = v.{field}; return last; }})()"
            )
        };
        let size =
            "RangeError: 9007199254740992 isn't a safe integer, which a number holds exactly";
        let offset =
            "RangeError: -9007199254740992 isn't a safe integer, which a number holds exactly";
        let results = eval(
            &sizes,
            &[
                "v.size",
                &hot("size"),
                "v.offset",
                &hot("offset"),
                "v.safe",
                &hot("safe"),
            ],
        );
        assert_eq!(
            results,
            [
                Err(size.to_owned()),
                Err(size.to_owned()),
                Err(offset.to_owned()),
                Err(offset.to_owned()),
                Ok("-9007199254740991".to_owned()),
                Ok("-9007199254740991".to_owned()),
            ]
        );
    }

    /// Each read makes a new copy, so copies of a value aren't `===`, but are
    /// `equals`, which takes only reflected values; and a script can't change
    /// them.
    #[test]
    fn compares_copies() {
        let results = eval(
            &sample(),
            &[
                "v.entity === v.entity",
                "v.entity.equals(v.entity)",
                "v.inner.equals(v.entity)",
                "v.entity.equals(1)",
                "v.x = 5; v.x",
            ],
        );
        let wrong = "TypeError: argument 1 isn't an object of the type the method takes";
        assert_eq!(
            results,
            [
                Ok("false".to_owned()),
                Ok("true".to_owned()),
                Ok("false".to_owned()),
                Err(wrong.to_owned()),
                Ok("1.5".to_owned()),
            ]
        );
    }

    /// Primitives convert to JavaScript's own, of one type for each Rust
    /// type: `i64` and `u64` to BigInts, and `isize` and `usize` to numbers.
    #[test]
    fn converts_primitives() {
        let typeof_ = |value: &dyn PartialReflect| eval(value, &["typeof v + ' ' + v"]).remove(0);
        assert_eq!(typeof_(&true), Ok("boolean true".into()));
        assert_eq!(typeof_(&-2i64), Ok("bigint -2".into()));
        assert_eq!(
            typeof_(&(-(1i64 << 53))),
            Ok("bigint -9007199254740992".into())
        );
        assert_eq!(typeof_(&0u64), Ok("bigint 0".into()));
        assert_eq!(typeof_(&u64::MAX), Ok("bigint 18446744073709551615".into()));
        assert_eq!(typeof_(&-2isize), Ok("number -2".into()));
        assert_eq!(
            typeof_(&((1usize << 53) - 1)),
            Ok("number 9007199254740991".into())
        );
        assert_eq!(typeof_(&"text".to_owned()), Ok("string text".into()));
        let mut runtime = Runtime::new();
        let context = runtime.new_context();
        let classes = Rc::new(Classes::default());
        runtime.enter(&context, |cx| {
            assert!(to_js(cx, &classes, &(1usize << 53)).is_err());
            assert!(to_js(cx, &classes, &isize::MIN).is_err());
        });
        assert_eq!(
            typeof_(&Cow::<'static, str>::Borrowed("cow")),
            Ok("string cow".into())
        );
    }
}

/// How long a script takes to read a reflected value's fields, as the values
/// [`to_js`] converts them to, in a loop V8 has optimized: an iteration is one
/// call of a function that reads 100,000 times ([`READS`]), so a read takes
/// ns/iter divided by 100,000, the loop's own time (`empty_loop`) included.
/// The fields of the entity and of the struct make an object each read.
///
/// `cargo bench -p dust_js`, or `bazel run -c opt //crates/js:dust_js_test --
/// --bench`. Without `--bench`, each runs once, as a test.
#[cfg(test)]
mod benches {
    use std::rc::Rc;

    use dust_v8::{Access, Runtime};
    use test::Bencher;

    use super::tests::sample;
    use super::{Classes, to_js};

    /// Reads in an iteration.
    const READS: u32 = 100_000;
    /// Iterations before timing, for V8 to optimize the loop.
    const WARMUPS: u32 = 5;

    /// Times `expression`, read `READS` times an iteration, in a runtime of its
    /// own whose globals are `v`, a `Sample`, converted, and `inner`, its
    /// `inner`.
    fn bench(b: &mut Bencher, expression: &str) {
        let mut runtime = Runtime::new();
        let context = runtime.new_context();
        let classes = Rc::new(Classes::default());
        let define = format!(
            "globalThis.inner = v.inner; globalThis.read = function () {{ let sum = 0; \
             for (let i = 0; i < {READS}; i++) sum += {expression}; return sum; }}"
        );
        runtime
            .enter(&context, |cx| {
                let Ok(value) = to_js(cx, &classes, &sample()) else {
                    panic!("converting the sample threw");
                };
                cx.set_global("v", value, Access::Writable)?;
                cx.eval(&define)
            })
            .unwrap();
        for _ in 0..WARMUPS {
            runtime.enter(&context, |cx| cx.eval("read()")).unwrap();
        }
        b.iter(|| runtime.enter(&context, |cx| cx.eval("read()")).unwrap());
    }

    #[bench]
    fn empty_loop(b: &mut Bencher) {
        bench(b, "i");
    }

    /// A typed getter's.
    #[bench]
    fn f32_field(b: &mut Bencher) {
        bench(b, "v.x");
    }

    #[bench]
    fn usize_field(b: &mut Bencher) {
        bench(b, "v.count");
    }

    /// A BigInt.
    #[bench]
    fn u64_field(b: &mut Bencher) {
        bench(b, "(v.big ? 1 : 0)");
    }

    #[bench]
    fn string_field(b: &mut Bencher) {
        bench(b, "inner.label.length");
    }

    /// An `Entity` object each read.
    #[bench]
    fn entity_field(b: &mut Bencher) {
        bench(b, "(v.entity ? 1 : 0)");
    }

    /// An `Inner` object each read.
    #[bench]
    fn struct_field(b: &mut Bencher) {
        bench(b, "(v.inner ? 1 : 0)");
    }

    /// A method that takes another reflected value.
    #[bench]
    fn equals(b: &mut Bencher) {
        bench(b, "(inner.equals(inner) ? 1 : 0)");
    }
}
