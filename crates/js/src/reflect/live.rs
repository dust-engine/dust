//! Live values: host objects of resources and components, which hold no copy
//! but read the world on each access, and write it when scripts assign their
//! fields.

use std::any::TypeId;
use std::borrow::Cow;
use std::cell::Cell;
use std::rc::Rc;

use bevy::ecs::change_detection::DetectChangesMut;
use bevy::ecs::component::ComponentId;
use bevy::ecs::entity::Entity;
use bevy::ecs::world::World;
use bevy::reflect::{PartialReflect, Reflect, ReflectMut, ReflectRef, TypeInfo};
use dust_v8::{Error, Exception, Members, Scope};

use super::convert::{from_js, to_js};
use super::fields::{FieldInfo, MISSING_FIELD, field_at, field_at_mut, fields, struct_field};
use super::nested::{self, Symbols};
use super::typed::{TypedField, typed_fields};
use super::{Classes, Source, declare_to_string, declare_typed_getter};
use crate::Scoped;

/// The Rust value of a live value's host object.
pub(crate) struct Live {
    pub(super) world: Rc<Scoped<World>>,
    pub(super) root: Root,
}

/// The resource or component a [`Live`] value reads.
#[derive(Clone, Copy)]
pub(crate) struct Root {
    pub(crate) id: ComponentId,
    /// The entity whose component it is, or `None` for a resource.
    pub(crate) entity: Option<Entity>,
    /// Casts a pointer to the value to a `dyn Reflect` of its type.
    pub(crate) cast: Cast,
}

/// A cast of a pointer to a value to a `dyn Reflect` of its type
/// ([`ReflectFromPtr::raw_pointer_cast`](bevy::reflect::ReflectFromPtr::raw_pointer_cast)).
pub(crate) type Cast = fn(*mut ()) -> *mut dyn Reflect;

/// What the constructor of a class of live values carries, for when scripts
/// pass the class to Rust, as `world.get(entity, Class)` does.
pub(crate) struct LiveClassData {
    pub(crate) info: &'static TypeInfo,
    /// The cast of the type's values, set once `world.component(name)` has
    /// returned the class ([`Classes::component`]).
    pub(crate) cast: Cell<Option<Cast>>,
}

const NO_RESOURCE: Error = Error::TypeError(Cow::Borrowed("the resource isn't in the world"));
const NO_ENTITY: Error = Error::TypeError(Cow::Borrowed("the entity doesn't exist"));
const NO_COMPONENT: Error =
    Error::TypeError(Cow::Borrowed("the entity doesn't have the component"));
const IMMUTABLE: Error = Error::TypeError(Cow::Borrowed("the component is immutable"));

impl Source for Live {
    fn with<R>(&self, f: impl FnOnce(&dyn PartialReflect) -> R) -> Result<R, Error> {
        self.world.with(|world| {
            let ptr = match self.root.entity {
                None => world.get_resource_by_id(self.root.id).ok_or(NO_RESOURCE)?,
                Some(entity) => world
                    .get_entity(entity)
                    .map_err(|_| NO_ENTITY)?
                    .get_by_id(self.root.id)
                    .map_err(|_| NO_COMPONENT)?,
            };
            // SAFETY: `cast` is for the root's type ([`Classes::live`]).
            let root = unsafe { &*(self.root.cast)(ptr.as_ptr().cast_mut().cast()) };
            Ok(f(root.as_partial_reflect()))
        })?
    }
}

impl Live {
    /// Runs `f` with the value to change it, and marks it changed unless `f`
    /// returns an error. Returns the error to throw if the value can't be
    /// changed. Scripts can't use the world while `f` runs.
    pub(super) fn with_mut<R>(
        &self,
        f: impl FnOnce(&mut dyn PartialReflect) -> Result<R, Error>,
    ) -> Result<R, Error> {
        self.world.with(|world| {
            let mut value = match self.root.entity {
                None => world
                    .get_resource_mut_by_id(self.root.id)
                    .ok_or(NO_RESOURCE)?,
                Some(entity) => {
                    let mutable = world
                        .components()
                        .get_info(self.root.id)
                        .is_none_or(|info| info.mutable());
                    if !mutable {
                        return Err(IMMUTABLE);
                    }
                    world
                        .get_entity_mut(entity)
                        .map_err(|_| NO_ENTITY)?
                        .into_mut_by_id(self.root.id)
                        .map_err(|_| NO_COMPONENT)?
                }
            };
            let ptr = value.bypass_change_detection().reborrow();
            // SAFETY: `cast` is for the root's type ([`Classes::live`]).
            let root = unsafe { &mut *(self.root.cast)(ptr.as_ptr().cast()) };
            let result = f(root.as_partial_reflect_mut());
            if result.is_ok() {
                value.set_changed();
            }
            result
        })?
    }

    /// Runs `f` with the struct field `index`, to change it.
    fn with_struct_field_mut<R>(
        &self,
        index: usize,
        f: impl FnOnce(&mut dyn PartialReflect) -> R,
    ) -> Result<R, Error> {
        self.with_mut(|value| match value.reflect_mut() {
            ReflectMut::Struct(value) => value.field_at_mut(index).map(f).ok_or(MISSING_FIELD),
            _ => Err(MISSING_FIELD),
        })
    }
}

/// Declares the members of the class of live values of the type `info`
/// describes. Rust declares:
///
/// - `toString()`;
/// - the methods `nested.js` reads and writes typed fields through
///   ([`nested::declare_root_natives`]);
/// - the fields of typed field types, and of strings and fieldless enums, and
///   an enum's `variant`, which a console's preview shows, as it calls native
///   accessors but not JavaScript ones.
///
/// `nested.js` defines the rest ([`nested::install`]): `equals`, the other
/// fields, and those whose name several of an enum's variants share.
pub(super) fn declare(
    classes: &Rc<Classes>,
    symbols: &Symbols,
    members: &mut Members<Live>,
    info: &'static TypeInfo,
) {
    declare_to_string(members);
    members.class_data(LiveClassData {
        info,
        cast: Cell::new(None),
    });
    nested::declare_root_natives(members, symbols);
    let TypeInfo::Struct(info) = info else {
        declare_fields_by_index(classes, members, info);
        return;
    };
    for (index, field) in info.iter().enumerate() {
        let (name, ty, field_info) = (field.name(), field.type_id(), field.type_info());
        if declare_typed_getter(members, name, index, ty) {
            declare_typed_setter(members, name, index, ty);
        } else if nested::is_value_kind(ty, field_info) {
            declare_value_accessor(classes, members, name, index, ty, field_info);
        }
    }
}

/// A typed setter of the struct field `index`, whose type is `ty`, a typed
/// field type.
fn declare_typed_setter(members: &mut Members<Live>, name: &'static str, index: usize, ty: TypeId) {
    typed_fields!(match ty, |T| {
        members.setter(name, move |this: &Live, value: <T as TypedField>::JsInput| -> Result<(), Error> {
            let value = T::from_js_input(value)?;
            this.with_struct_field_mut(index, |field| {
                field.try_downcast_mut::<T>().map(|field| *field = value)
            })?
            .ok_or(MISSING_FIELD)
        })
    });
}

/// An accessor of the struct field `index`, whose type is `ty`, as [`to_js`]
/// and [`from_js`] convert it.
fn declare_value_accessor(
    classes: &Rc<Classes>,
    members: &mut Members<Live>,
    name: &'static str,
    index: usize,
    ty: TypeId,
    info: Option<&'static TypeInfo>,
) {
    let classes = classes.clone();
    members.js_getter(name, move |this: &Live, cx| {
        let field =
            this.with(|value| struct_field(value, index).map(|field| to_js(cx, &classes, field)));
        match field {
            Ok(Some(field)) => field,
            Ok(None) => Err(MISSING_FIELD.to_exception(cx)),
            Err(error) => Err(error.to_exception(cx)),
        }
    });
    members.js_setter(name, move |this: &Live, cx, value| {
        let value = from_js(cx, value, ty, info)?;
        match this.with_struct_field_mut(index, |field| field.try_apply(&*value)) {
            Ok(Ok(())) => Ok(()),
            Ok(Err(error)) => Err(cx.type_error(&error.to_string())),
            Err(error) => Err(error.to_exception(cx)),
        }
    });
}

/// The accessors of the fields of a tuple struct or an enum, other than an
/// enum's fields whose name another variant's field has, which read and write
/// them by index ([`field_at`]); and an enum's `variant`.
fn declare_fields_by_index(
    classes: &Rc<Classes>,
    members: &mut Members<Live>,
    info: &'static TypeInfo,
) {
    if let TypeInfo::Enum(_) = info {
        declare_variant_accessor(members, info);
    }
    let fields = fields(info);
    for (index, field) in fields.iter().enumerate() {
        if fields
            .iter()
            .filter(|other| other.name == field.name)
            .count()
            > 1
        {
            continue;
        }
        let name = field.name.clone();
        typed_fields!(match field.ty, |T| {
            members.getter(name.clone(), move |this: &Live| -> Result<<T as TypedField>::Js, Error> {
                this.with(|value| {
                    let field = field_at(value, index)?;
                    field.try_downcast_ref::<T>().copied().ok_or(MISSING_FIELD)
                })??
                .into_js()
            });
            members.setter(name.clone(), move |this: &Live, value: <T as TypedField>::JsInput| -> Result<(), Error> {
                let value = T::from_js_input(value)?;
                this.with_mut(|root| {
                    let field = field_at_mut(root, index)?.try_downcast_mut::<T>();
                    field.map(|field| *field = value).ok_or(MISSING_FIELD)
                })
            });
        })
        .or_else(|| {
            nested::is_value_kind(field.ty, field.info).then(|| {
                declare_value_accessor_by_index(classes, members, name, index, field);
            })
        });
    }
}

/// An accessor of the field `index` ([`field_at`]), as [`to_js`] and
/// [`from_js`] convert it.
fn declare_value_accessor_by_index(
    classes: &Rc<Classes>,
    members: &mut Members<Live>,
    name: Cow<'static, str>,
    index: usize,
    field: &FieldInfo,
) {
    let classes = classes.clone();
    members.js_getter(name.clone(), move |this: &Live, cx| {
        let field =
            this.with(|value| field_at(value, index).map(|field| to_js(cx, &classes, field)));
        match field {
            Ok(Ok(field)) => field,
            Ok(Err(error)) | Err(error) => Err(error.to_exception(cx)),
        }
    });
    let (ty, info) = (field.ty, field.info);
    members.js_setter(name, move |this: &Live, cx, value| {
        let value = from_js(cx, value, ty, info)?;
        apply(cx, this, Some(index), &*value)
    });
}

/// An enum's `variant`, its variant's name, to which assigning the name of a
/// variant without fields switches it.
fn declare_variant_accessor(members: &mut Members<Live>, info: &'static TypeInfo) {
    members.js_getter("variant", |this: &Live, cx| {
        let name = this.with(|value| match value.reflect_ref() {
            ReflectRef::Enum(value) => cx.string(value.variant_name()),
            _ => Err(MISSING_FIELD.to_exception(cx)),
        });
        name.unwrap_or_else(|error| Err(error.to_exception(cx)))
    });
    members.js_setter("variant", move |this: &Live, cx, value| {
        if value.as_string(cx).is_none() {
            return Err(cx.type_error("not a string"));
        }
        let value = from_js(cx, value, info.type_id(), Some(info))?;
        apply(cx, this, None, &*value)
    });
}

/// Applies `value` to `this`'s value, or to its field `index` ([`field_at`]).
fn apply<'s>(
    cx: &mut Scope<'s, '_>,
    this: &Live,
    index: Option<usize>,
    value: &dyn PartialReflect,
) -> Result<(), Exception<'s>> {
    let applied = this.with_mut(|root| {
        let target = match index {
            Some(index) => field_at_mut(root, index)?,
            None => root,
        };
        Ok(target.try_apply(value))
    });
    match applied {
        Ok(Ok(())) => Ok(()),
        Ok(Err(error)) => Err(cx.type_error(&error.to_string())),
        Err(error) => Err(error.to_exception(cx)),
    }
}
