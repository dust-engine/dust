//! Conversions between reflected values and JavaScript values.

use std::any::{Any, TypeId};
use std::borrow::Cow;
use std::rc::Rc;

use bevy::reflect::enums::{DynamicEnum, DynamicVariant, EnumInfo, VariantInfo};
use bevy::reflect::structs::DynamicStruct;
use bevy::reflect::tuple::DynamicTuple;
use bevy::reflect::tuple_struct::DynamicTupleStruct;
use bevy::reflect::{PartialReflect, ReflectRef, TypeInfo};
use dust_v8::{Exception, Object, Scope, Value};

use super::copies::Reflected;
use super::fields::{FieldInfo, fields, variant_fields};
use super::live::Live;
use super::typed::{TypedField, typed_fields};
use super::{Classes, Source, type_name};

/// `value` as a JavaScript value: a primitive for a typed field's type or a
/// string; a string or `null` for a fieldless enum or an `Option`
/// ([`enum_to_js`]); or else a copy of it, in a host object of its type's
/// class.
///
/// Throws a `TypeError` if `value` can't be copied, or has no type, as a
/// dynamic value can.
pub(crate) fn to_js<'s>(
    cx: &mut Scope<'s, '_>,
    classes: &Rc<Classes>,
    value: &dyn PartialReflect,
) -> Result<Value<'s>, Exception<'s>> {
    let ty = match primitive_to_js(cx, value) {
        Ok(value) => return value,
        Err(ty) => ty,
    };
    // Fieldless enums and `Option`s have no class, so a type with a class
    // isn't one, which saves looking at its type information.
    let class = match classes.copy_class_if_made(ty) {
        Some(class) => class,
        None => match enum_to_js(cx, value) {
            Some(EnumValue::Js(value)) => return value,
            Some(EnumValue::Some(some)) => return to_js(cx, classes, some),
            None => classes.copy_class(cx, ty, || value.get_represented_type_info())?,
        },
    };
    let copy = copy(value).map_err(|message| cx.type_error(&message))?;
    Ok(cx.instance(&class, Reflected(copy)))
}

/// `value` as a JavaScript primitive (`Ok`), if it's of a typed field's type
/// or a string, or what converting it throws; or else its type (`Err`).
///
/// Always inlined: when called, it returns its nested `Result` through
/// memory, which made reading a string field slower.
#[inline(always)]
fn primitive_to_js<'s>(
    cx: &mut Scope<'s, '_>,
    value: &dyn PartialReflect,
) -> Result<Result<Value<'s>, Exception<'s>>, TypeId> {
    // A dynamic value isn't a `Reflect`; the type it represents is never a
    // primitive.
    let Some(value) = value.try_as_reflect() else {
        return match value.get_represented_type_info() {
            Some(info) => Err(info.type_id()),
            None => Ok(Err(cx.type_error("no type information available"))),
        };
    };
    let value: &dyn Any = value;
    // Comparing the type with each primitive's, rather than downcasting the
    // value to each, calls through the value's vtable only once.
    let ty = value.type_id();
    let typed = typed_fields!(match ty, |T| {
        let value = *value.downcast_ref::<T>().expect("`ty` is its type");
        value.to_value(cx)
    });
    if let Some(converted) = typed {
        return Ok(converted);
    }
    /// Converts `$value`, a `&$type`, with `$convert`, if `ty` is `$type`.
    macro_rules! string {
        ($($type:ty => |$value:ident| $convert:expr),* $(,)?) => {$(
            if ty == TypeId::of::<$type>() {
                let $value = value.downcast_ref::<$type>().expect("`ty` is its type");
                return Ok($convert);
            }
        )*};
    }
    string! {
        String => |value| cx.string(value),
        &'static str => |value| cx.string(value),
        Cow<'static, str> => |value| cx.string(value),
        char => |value| cx.string(value.encode_utf8(&mut [0; 4])),
    }
    Err(ty)
}

/// Whether `ty` is a type that scripts see as a string.
pub(super) fn is_string(ty: TypeId) -> bool {
    [
        TypeId::of::<String>(),
        TypeId::of::<&'static str>(),
        TypeId::of::<Cow<'static, str>>(),
        TypeId::of::<char>(),
    ]
    .contains(&ty)
}

/// How scripts see an enum.
pub(super) enum EnumKind {
    /// As the name of its variant, a string, as none has fields.
    Fieldless,
    /// As `null` for `None`, or else as its value: an `Option`.
    Option,
    /// As an object of its type's class.
    Object,
}

pub(super) fn enum_kind(info: &EnumInfo) -> EnumKind {
    let path = info.type_path_table();
    if path.module_path() == Some("core::option") && path.ident() == Some("Option") {
        EnumKind::Option
    } else if info
        .iter()
        .all(|variant| matches!(variant, VariantInfo::Unit(_)))
    {
        EnumKind::Fieldless
    } else {
        EnumKind::Object
    }
}

/// What scripts see for a fieldless enum or an `Option` ([`enum_to_js`]).
enum EnumValue<'v, 's> {
    /// A fieldless enum's variant name, or `null` for `None`, or what
    /// converting it threw.
    Js(Result<Value<'s>, Exception<'s>>),
    /// The value of a `Some`, which scripts see in its place.
    Some(&'v dyn PartialReflect),
}

/// What scripts see for `value`, if it's a fieldless enum or an `Option`.
fn enum_to_js<'v, 's>(
    cx: &mut Scope<'s, '_>,
    value: &'v dyn PartialReflect,
) -> Option<EnumValue<'v, 's>> {
    let ReflectRef::Enum(value) = value.reflect_ref() else {
        return None;
    };
    match enum_kind(value.get_represented_enum_info()?) {
        EnumKind::Fieldless => Some(EnumValue::Js(cx.string(value.variant_name()))),
        EnumKind::Option => Some(match value.field_at(0) {
            Some(some) => EnumValue::Some(some),
            None => EnumValue::Js(Ok(cx.null())),
        }),
        EnumKind::Object => None,
    }
}

/// `value`, assigned to a field of the type `ty` (described by `info`), as a
/// value of that type:
///
/// - a primitive, as [`TypedField::from_value`] converts it, or a string to a
///   `String`, a `Cow<str>` or a `char`;
/// - a string to the variant of a fieldless enum it names;
/// - `null` or `undefined` to `None`, and any other value to `Some` of it;
/// - a reflected value of the type, a copy or a live one, to a copy of it;
/// - a plain object to a struct, a tuple struct, a tuple or an enum, by its
///   properties ([`from_object`]).
///
/// Throws a `TypeError`, or a `RangeError` for a number the integer type
/// doesn't hold, if `value` doesn't convert.
pub(super) fn from_js<'s>(
    cx: &mut Scope<'s, '_>,
    value: Value<'s>,
    ty: TypeId,
    info: Option<&'static TypeInfo>,
) -> Result<Box<dyn PartialReflect>, Exception<'s>> {
    let typed = typed_fields!(match ty, |T| {
        Box::new(T::from_value(cx, value)?) as Box<dyn PartialReflect>
    });
    if let Some(converted) = typed {
        return Ok(converted);
    }
    if ty == TypeId::of::<String>() {
        return Ok(Box::new(string(cx, value)?));
    }
    if ty == TypeId::of::<Cow<'static, str>>() {
        return Ok(Box::new(Cow::<'static, str>::Owned(string(cx, value)?)));
    }
    if ty == TypeId::of::<char>() {
        let string = string(cx, value)?;
        let mut chars = string.chars();
        return match (chars.next(), chars.next()) {
            (Some(char), None) => Ok(Box::new(char)),
            _ => Err(cx.type_error("not a string of one character")),
        };
    }
    if let Some(info @ TypeInfo::Enum(enum_info)) = info {
        match enum_kind(enum_info) {
            EnumKind::Fieldless => return fieldless_from_js(cx, value, info, enum_info),
            EnumKind::Option => return option_from_js(cx, value, enum_info),
            EnumKind::Object => {}
        }
    }
    let copied = if let Some(value) = value.as_host::<Reflected>(cx) {
        copy(&*value.0)
    } else if let Some(value) = value.as_host::<Live>(cx) {
        value.with(copy).map_err(|error| error.to_exception(cx))?
    } else if let Some(info) = info
        && let Some(converted) = from_object(cx, value, info)?
    {
        return Ok(converted);
    } else {
        return Err(cx.type_error("not a value of the field's type"));
    };
    let copied = copied.map_err(|message| cx.type_error(&message))?;
    if copied.get_represented_type_info().map(TypeInfo::type_id) != Some(ty) {
        return Err(cx.type_error("not a value of the field's type"));
    }
    Ok(copied)
}

/// `value`, the name of one of the variants of the fieldless enum `info`
/// describes, as that variant.
fn fieldless_from_js<'s>(
    cx: &mut Scope<'s, '_>,
    value: Value<'s>,
    info: &'static TypeInfo,
    enum_info: &'static EnumInfo,
) -> Result<Box<dyn PartialReflect>, Exception<'s>> {
    let name = string(cx, value)?;
    if !enum_info.contains_variant(&name) {
        let ty = type_name(info);
        return Err(cx.type_error(&format!("'{name}' isn't a variant of {ty}")));
    }
    Ok(Box::new(DynamicEnum::new(name, DynamicVariant::Unit)))
}

/// `value` as the `Option` `info` describes: `None` for `null` or
/// `undefined`, or else `Some` of it, converted.
fn option_from_js<'s>(
    cx: &mut Scope<'s, '_>,
    value: Value<'s>,
    info: &'static EnumInfo,
) -> Result<Box<dyn PartialReflect>, Exception<'s>> {
    if value.is_null() || value.is_undefined() {
        return Ok(Box::new(DynamicEnum::new("None", DynamicVariant::Unit)));
    }
    let Some(VariantInfo::Tuple(variant)) = info.variant("Some") else {
        return Err(cx.type_error("the Option has no Some"));
    };
    let Some(field) = variant.field_at(0) else {
        return Err(cx.type_error("the Option's Some has no value"));
    };
    let some = from_js(cx, value, field.type_id(), field.type_info())?;
    let mut tuple = DynamicTuple::default();
    tuple.insert_boxed(some);
    Ok(Box::new(DynamicEnum::new("Some", tuple)))
}

/// `value`, a plain object, as a value of the type `info` describes, its
/// fields converted from its properties by [`from_js`]:
///
/// - a struct from the properties named for its fields;
/// - a tuple struct or a tuple from those named for its indices, as an
///   array's are;
/// - an enum from the name of a variant without fields, or from an object
///   whose `variant` names its variant and whose other properties are the
///   variant's fields (`{ variant: 'Circle', radius: 2 }`).
///
/// `None` if `value` isn't an object, or the type is none of these.
fn from_object<'s>(
    cx: &mut Scope<'s, '_>,
    value: Value<'s>,
    info: &'static TypeInfo,
) -> Result<Option<Box<dyn PartialReflect>>, Exception<'s>> {
    if let TypeInfo::Enum(enum_info) = info {
        return enum_from_js(cx, value, info, enum_info).map(Some);
    }
    let Some(object) = value.as_object() else {
        return Ok(None);
    };
    let converted: Box<dyn PartialReflect> = match info {
        TypeInfo::Struct(_) => {
            let mut value = DynamicStruct::default();
            for field in fields(info) {
                let converted = from_property(cx, object, &field, info)?;
                value.insert_boxed(field.name, converted);
            }
            value.set_represented_type(Some(info));
            Box::new(value)
        }
        TypeInfo::TupleStruct(_) => {
            let mut value = DynamicTupleStruct::default();
            for field in fields(info) {
                value.insert_boxed(from_property(cx, object, &field, info)?);
            }
            value.set_represented_type(Some(info));
            Box::new(value)
        }
        TypeInfo::Tuple(_) => {
            let mut value = DynamicTuple::default();
            for field in fields(info) {
                value.insert_boxed(from_property(cx, object, &field, info)?);
            }
            value.set_represented_type(Some(info));
            Box::new(value)
        }
        _ => return Ok(None),
    };
    Ok(Some(converted))
}

/// `value` as the enum `info` describes: the name of a variant without
/// fields, or an object whose `variant` names its variant.
fn enum_from_js<'s>(
    cx: &mut Scope<'s, '_>,
    value: Value<'s>,
    info: &'static TypeInfo,
    enum_info: &'static EnumInfo,
) -> Result<Box<dyn PartialReflect>, Exception<'s>> {
    let object = value.as_object();
    let name = match object {
        Some(object) => object.get(cx, "variant")?,
        None => value,
    };
    let name = name
        .as_string(cx)
        .ok_or_else(|| cx.type_error("not a variant's name, or an object whose variant is one"))?;
    let Some(variant) = enum_info.variant(&name) else {
        let ty = type_name(info);
        return Err(cx.type_error(&format!("'{name}' isn't a variant of {ty}")));
    };
    let variant = match (variant, object) {
        (VariantInfo::Unit(_), _) => DynamicVariant::Unit,
        (_, None) => {
            return Err(cx.type_error(&format!(
                "{name} has fields: assign an object whose variant is '{name}'"
            )));
        }
        (VariantInfo::Struct(_), Some(object)) => {
            let mut value = DynamicStruct::default();
            for field in variant_fields(variant, None) {
                let converted = from_property(cx, object, &field, info)?;
                value.insert_boxed(field.name, converted);
            }
            DynamicVariant::Struct(value)
        }
        (VariantInfo::Tuple(_), Some(object)) => {
            let mut value = DynamicTuple::default();
            for field in variant_fields(variant, None) {
                value.insert_boxed(from_property(cx, object, &field, info)?);
            }
            DynamicVariant::Tuple(value)
        }
    };
    let mut value = DynamicEnum::new(name, variant);
    value.set_represented_type(Some(info));
    Ok(Box::new(value))
}

/// The property of `object` named for `field`, a field of the type `info`
/// describes, as [`from_js`] converts it. Throws a `TypeError` if it's missing
/// and the field isn't an `Option`.
fn from_property<'s>(
    cx: &mut Scope<'s, '_>,
    object: Object<'s>,
    field: &FieldInfo,
    info: &'static TypeInfo,
) -> Result<Box<dyn PartialReflect>, Exception<'s>> {
    let value = object.get(cx, &field.name)?;
    let optional = matches!(field.info, Some(TypeInfo::Enum(info))
        if matches!(enum_kind(info), EnumKind::Option));
    if value.is_undefined() && !optional {
        let ty = type_name(info);
        return Err(cx.type_error(&format!("the {ty}'s {} is missing", field.name)));
    }
    from_js(cx, value, field.ty, field.info)
}

/// `value` if it's a string, or else a `TypeError`.
fn string<'s>(cx: &mut Scope<'s, '_>, value: Value<'s>) -> Result<String, Exception<'s>> {
    value
        .as_string(cx)
        .ok_or_else(|| cx.type_error("not a string"))
}

/// A copy of `value`, or why it can't be copied.
pub(super) fn copy(value: &dyn PartialReflect) -> Result<Box<dyn PartialReflect>, String> {
    match value.reflect_clone() {
        Ok(copy) => Ok(copy.into_partial_reflect()),
        Err(_) => value
            .to_dynamic()
            .map_err(|error| format!("{} can't be copied: {error}", value.reflect_type_path())),
    }
}
