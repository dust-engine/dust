//! The fields of reflected values, by their types and by index.
//!
//! An enum's fields are numbered across all its variants, in order: in
//! `enum Shape { Dot, Circle { radius: f32 }, Ring { radius: f32, width: f32 } }`,
//! field 0 is `Circle`'s `radius`, 1 is `Ring`'s `radius`, and 2 is `Ring`'s
//! `width`. One index thus names a field of one variant, which can be read
//! only while the enum has that variant.

use std::any::TypeId;
use std::borrow::Cow;

use bevy::reflect::enums::{Enum, VariantInfo};
use bevy::reflect::{PartialReflect, ReflectMut, ReflectRef, TypeInfo, UnnamedField};
use dust_v8::Error;

use super::type_name;

/// What reading a field that the value doesn't have throws. A dynamic value
/// can lack a field of the type it represents.
pub(super) const MISSING_FIELD: Error = Error::TypeError(Cow::Borrowed(
    "the value doesn't have this field of its type",
));

/// A field of a struct, a tuple struct, a tuple, or an enum's variant.
pub(super) struct FieldInfo {
    /// The name scripts use: a named field's name, or a tuple field's index.
    pub(super) name: Cow<'static, str>,
    pub(super) ty: TypeId,
    pub(super) info: Option<&'static TypeInfo>,
    /// The index of the enum variant it belongs to, or `None` outside enums.
    pub(super) variant: Option<usize>,
}

/// The fields of a value of the type `info` describes, in index order: a
/// struct's, a tuple struct's or a tuple's, or every variant's of an enum.
pub(super) fn fields(info: &'static TypeInfo) -> Vec<FieldInfo> {
    match info {
        TypeInfo::Struct(info) => info
            .iter()
            .map(|field| FieldInfo {
                name: Cow::Borrowed(field.name()),
                ty: field.type_id(),
                info: field.type_info(),
                variant: None,
            })
            .collect(),
        TypeInfo::TupleStruct(info) => unnamed_fields(info.iter().as_slice(), None),
        TypeInfo::Tuple(info) => unnamed_fields(info.iter().as_slice(), None),
        TypeInfo::Enum(info) => info
            .iter()
            .enumerate()
            .flat_map(|(index, variant)| variant_fields(variant, Some(index)))
            .collect(),
        _ => Vec::new(),
    }
}

/// The fields of the enum variant `info` describes, whose index is `variant`.
pub(super) fn variant_fields(info: &'static VariantInfo, variant: Option<usize>) -> Vec<FieldInfo> {
    match info {
        VariantInfo::Struct(info) => info
            .iter()
            .map(|field| FieldInfo {
                name: Cow::Borrowed(field.name()),
                ty: field.type_id(),
                info: field.type_info(),
                variant,
            })
            .collect(),
        VariantInfo::Tuple(info) => unnamed_fields(info.iter().as_slice(), variant),
        VariantInfo::Unit(_) => Vec::new(),
    }
}

fn unnamed_fields(fields: &'static [UnnamedField], variant: Option<usize>) -> Vec<FieldInfo> {
    fields
        .iter()
        .map(|field| FieldInfo {
            name: Cow::Owned(field.index().to_string()),
            ty: field.type_id(),
            info: field.type_info(),
            variant,
        })
        .collect()
}

/// The field `index` of `value`, if it's a struct.
pub(super) fn struct_field(
    value: &dyn PartialReflect,
    index: usize,
) -> Option<&dyn PartialReflect> {
    match value.reflect_ref() {
        ReflectRef::Struct(value) => value.field_at(index),
        _ => None,
    }
}

/// The field `index` of `value`, a struct, a tuple struct, a tuple or an enum.
/// Throws a `TypeError` for an enum's field of a variant it doesn't have.
pub(super) fn field_at(
    value: &dyn PartialReflect,
    index: usize,
) -> Result<&dyn PartialReflect, Error> {
    match value.reflect_ref() {
        ReflectRef::Struct(value) => value.field_at(index),
        ReflectRef::TupleStruct(value) => value.field(index),
        ReflectRef::Tuple(value) => value.field(index),
        ReflectRef::Enum(value) => value.field_at(index_in_variant(value, index)?),
        _ => None,
    }
    .ok_or(MISSING_FIELD)
}

/// [`field_at`], to change the field.
pub(super) fn field_at_mut(
    value: &mut dyn PartialReflect,
    index: usize,
) -> Result<&mut dyn PartialReflect, Error> {
    match value.reflect_mut() {
        ReflectMut::Struct(value) => value.field_at_mut(index),
        ReflectMut::TupleStruct(value) => value.field_mut(index),
        ReflectMut::Tuple(value) => value.field_mut(index),
        ReflectMut::Enum(value) => {
            let index = index_in_variant(value, index)?;
            value.field_at_mut(index)
        }
        _ => None,
    }
    .ok_or(MISSING_FIELD)
}

/// Converts the index of one of `value`'s fields, counted across all its
/// variants, to its index within its variant. Throws a `TypeError` if the
/// field belongs to a variant that `value` doesn't have.
fn index_in_variant(value: &dyn Enum, index: usize) -> Result<usize, Error> {
    let Some(info) = value.get_represented_enum_info() else {
        return Ok(index);
    };
    let mut first = 0;
    for (variant, variant_info) in info.iter().enumerate() {
        let len = match variant_info {
            VariantInfo::Struct(info) => info.field_len(),
            VariantInfo::Tuple(info) => info.field_len(),
            VariantInfo::Unit(_) => 0,
        };
        if index < first + len {
            if variant != value.variant_index() {
                let message = format!(
                    "the {} is {}, not {}",
                    value.get_represented_type_info().map_or("value", type_name),
                    value.variant_name(),
                    variant_info.name()
                );
                return Err(Error::TypeError(message.into()));
            }
            return Ok(index - first);
        }
        first += len;
    }
    Err(MISSING_FIELD)
}
