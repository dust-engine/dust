//! Copies of reflected values: host objects that hold a copy of the value
//! they were made from. Scripts can read them, but not change them.

use std::borrow::Cow;
use std::rc::Rc;

use bevy::reflect::enums::VariantType;
use bevy::reflect::{PartialReflect, ReflectRef, TypeInfo};
use dust_v8::{Error, Members};

use super::convert::to_js;
use super::fields::{MISSING_FIELD, fields, struct_field};
use super::{Classes, Source, declare_to_string, declare_typed_getter, type_name};

/// The Rust value of a copy's host object.
pub(crate) struct Reflected(pub(super) Box<dyn PartialReflect>);

impl Source for Reflected {
    #[inline(always)]
    fn with<R>(&self, f: impl FnOnce(&dyn PartialReflect) -> R) -> Result<R, Error> {
        Ok(f(&*self.0))
    }
}

/// Declares the members of the class of copies of the type `info` describes:
///
/// - `toString()`;
/// - `equals(other)`, which takes only other copies;
/// - a getter for each field, which reads a copy of it, or a primitive;
/// - an enum's `variant`.
pub(super) fn declare(
    classes: &Rc<Classes>,
    members: &mut Members<Reflected>,
    info: &'static TypeInfo,
) {
    declare_to_string(members);
    members.method("equals", |this: &Reflected, other: &Reflected| {
        this.0.reflect_partial_eq(&*other.0).unwrap_or(false)
    });
    match info {
        TypeInfo::Struct(info) => {
            for (index, field) in info.iter().enumerate() {
                let name = field.name();
                if !declare_typed_getter(members, name, index, field.type_id()) {
                    declare_struct_field_getter(classes, members, name, index);
                }
            }
        }
        TypeInfo::Enum(_) => {
            declare_variant_getter(members);
            declare_field_getters_by_name(classes, members, info);
        }
        TypeInfo::TupleStruct(_) | TypeInfo::Tuple(_) => {
            declare_field_getters_by_name(classes, members, info);
        }
        _ => {}
    }
}

/// A getter of the struct field `index`, as [`to_js`] converts it.
fn declare_struct_field_getter(
    classes: &Rc<Classes>,
    members: &mut Members<Reflected>,
    name: &'static str,
    index: usize,
) {
    let classes = classes.clone();
    members.js_getter(name, move |this: &Reflected, cx| {
        match struct_field(&*this.0, index) {
            Some(field) => to_js(cx, &classes, field),
            None => Err(MISSING_FIELD.to_exception(cx)),
        }
    });
}

fn declare_variant_getter(members: &mut Members<Reflected>) {
    members.js_getter("variant", |this: &Reflected, cx| {
        match this.0.reflect_ref() {
            ReflectRef::Enum(value) => cx.string(value.variant_name()),
            _ => Err(cx.type_error("the value isn't an enum")),
        }
    });
}

/// Getters of a tuple's or a tuple struct's fields, named by index, or of an
/// enum's fields, named by name or, in a tuple variant, by index. Variants
/// can share a field name: its one getter reads the field of the enum's
/// current variant, and throws a `TypeError` if that variant has none.
fn declare_field_getters_by_name(
    classes: &Rc<Classes>,
    members: &mut Members<Reflected>,
    info: &'static TypeInfo,
) {
    let mut names: Vec<Cow<'static, str>> = Vec::new();
    for field in fields(info) {
        if !names.contains(&field.name) {
            names.push(field.name);
        }
    }
    for name in names {
        let classes = classes.clone();
        let index = name.parse::<usize>().ok();
        let key = name.clone();
        members.js_getter(name, move |this: &Reflected, cx| {
            let field = match (this.0.reflect_ref(), index) {
                (ReflectRef::TupleStruct(value), Some(index)) => value.field(index),
                (ReflectRef::Tuple(value), Some(index)) => value.field(index),
                (ReflectRef::Enum(value), Some(index))
                    if value.variant_type() == VariantType::Tuple =>
                {
                    value.field_at(index)
                }
                (ReflectRef::Enum(value), None) => value.field(&key),
                _ => None,
            };
            match (field, this.0.reflect_ref()) {
                (Some(field), _) => to_js(cx, &classes, field),
                (None, ReflectRef::Enum(value)) => Err(cx.type_error(&format!(
                    "the {} is {}, which has no {key}",
                    value.get_represented_type_info().map_or("value", type_name),
                    value.variant_name()
                ))),
                (None, _) => Err(MISSING_FIELD.to_exception(cx)),
            }
        });
    }
}
