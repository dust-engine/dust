//! Rust values as scripts see them, through Bevy's reflection.
//!
//! [`to_js`](convert::to_js) converts any reflected value ([`PartialReflect`]):
//!
//! - booleans, numbers and entities become JavaScript primitives ([`typed`]);
//!   strings become strings;
//! - a fieldless enum becomes its variant's name (`'Off'`), and an `Option`
//!   becomes `null` or its value;
//! - anything else becomes a host object of a class made at runtime for its
//!   type, named for it (`Transform`), the first time a value of the type is
//!   converted ([`Classes`]).
//!
//! Those objects come in two kinds, with classes of their own:
//!
//! - a copy ([`copies`]), which holds a copy of the value;
//! - a live value ([`live`]), of a resource or a component, which holds where
//!   the value is and reads the world on each access. Scripts can assign its
//!   fields, which converts the values assigned
//!   ([`from_js`](convert::from_js)) and marks the resource or component
//!   changed. A value nested in a live value is an object of a JavaScript
//!   class instead ([`nested`]).
//!
//! The classes have:
//!
//! - an accessor for each field, named by its name or, in a tuple, its index
//!   (`pair[0]`). Fields of typed field types have typed accessors, which V8
//!   calls as fast API calls. An enum has an accessor for each field name of
//!   any of its variants, which throws a `TypeError` while the enum has
//!   another variant, and a `variant` accessor;
//! - `toString()`, the value's `Debug` text;
//! - `equals(other)`, whether `other` is an equal reflected value. Each
//!   conversion makes a new object, so two objects of one value aren't `===`.
//!
//! The items of lists, arrays, maps and sets aren't accessible yet.

mod convert;
mod copies;
mod fields;
mod live;
mod nested;
mod typed;

#[cfg(test)]
mod benches;
#[cfg(test)]
mod tests;

use std::any::TypeId;
use std::cell::RefCell;
use std::rc::Rc;

use bevy::ecs::world::World;
use bevy::reflect::{PartialReflect, TypeInfo};
use bevy::utils::TypeIdHashMap;
use dust_v8::{Class, Error, Exception, Members, Scope, Value};

pub(crate) use live::{Cast, LiveClassData, Root};
pub(crate) use typed::entity_from_bits;

use fields::{MISSING_FIELD, struct_field};
use live::Live;
use typed::{TypedField, typed_fields};

use crate::Scoped;

/// The Rust value of a reflected value's host object, a copy or a live
/// value, as the members they share read it.
trait Source: Sized + 'static {
    /// Runs `f` with the value, or returns the error to throw if it can't be
    /// read. Scripts can't use the world while `f` runs.
    fn with<R>(&self, f: impl FnOnce(&dyn PartialReflect) -> R) -> Result<R, Error>;
}

/// One runtime's classes of reflected values, by type, each made the first
/// time a value of the type is converted.
///
/// `TypeId`s are hashes already, so the maps don't hash them again.
#[derive(Default)]
pub(crate) struct Classes {
    copies: RefCell<TypeIdHashMap<Rc<Class>>>,
    live: RefCell<TypeIdHashMap<Rc<Class>>>,
    pub(crate) nested: nested::RuntimeState,
}

impl Classes {
    /// The class of copies of the type `ty`, if it's been made.
    fn copy_class_if_made(&self, ty: TypeId) -> Option<Rc<Class>> {
        self.copies.borrow().get(&ty).cloned()
    }

    /// The class of copies of the type `ty`, made from `info()` the first
    /// time.
    fn copy_class<'s>(
        self: &Rc<Self>,
        cx: &mut Scope<'s, '_>,
        ty: TypeId,
        info: impl FnOnce() -> Option<&'static TypeInfo>,
    ) -> Result<Rc<Class>, Exception<'s>> {
        if let Some(class) = self.copy_class_if_made(ty) {
            return Ok(class);
        }
        let Some(info) = info() else {
            return Err(cx.type_error("no type information available"));
        };
        let class = Rc::new(cx.class(type_name(info), |members| {
            copies::declare(self, members, info);
        }));
        self.copies.borrow_mut().insert(ty, class.clone());
        Ok(class)
    }

    /// The class of live values of the type `info` describes, made the first
    /// time, with `nested.js`'s accessors installed on it in the scope's
    /// context.
    fn live_class<'s>(
        self: &Rc<Self>,
        cx: &mut Scope<'s, '_>,
        info: &'static TypeInfo,
    ) -> Result<Rc<Class>, Exception<'s>> {
        let made = self.live.borrow().get(&info.type_id()).cloned();
        let class = match made {
            Some(class) => class,
            None => self.make_live_class(cx, info),
        };
        nested::install(self, cx, &class, info)?;
        Ok(class)
    }

    /// Makes the class of live values of the type `info` describes. Kept out
    /// of [`live_class`](Self::live_class), which runs for each live value
    /// made, while this runs once per type.
    #[cold]
    fn make_live_class(self: &Rc<Self>, cx: &mut Scope, info: &'static TypeInfo) -> Rc<Class> {
        let symbols = self.nested.symbols(cx);
        let class = Rc::new(cx.class(type_name(info), |members| {
            live::declare(self, &symbols, members, info);
        }));
        self.live.borrow_mut().insert(info.type_id(), class.clone());
        class
    }

    /// A live value of `root`, a resource or component of the type `info`
    /// describes, which reads it from `world` on each access.
    ///
    /// # Safety
    ///
    /// `root.cast` must be for the type of the resource or component
    /// `root.id` identifies, in any world `world` holds.
    pub(crate) unsafe fn live<'s>(
        self: &Rc<Self>,
        cx: &mut Scope<'s, '_>,
        world: Rc<Scoped<World>>,
        root: Root,
        info: &'static TypeInfo,
    ) -> Result<Value<'s>, Exception<'s>> {
        let class = self.live_class(cx, info)?;
        Ok(cx.instance(&class, Live { world, root }))
    }

    /// The class of the component of the type `info` describes, as scripts
    /// see it: the constructor of its class of live values.
    ///
    /// # Safety
    ///
    /// `cast` must be for the type `info` describes.
    pub(crate) unsafe fn component<'s>(
        self: &Rc<Self>,
        cx: &mut Scope<'s, '_>,
        info: &'static TypeInfo,
        cast: Cast,
    ) -> Result<Value<'s>, Exception<'s>> {
        let class = self.live_class(cx, info)?;
        let constructor = class.constructor(cx);
        let data = constructor
            .as_class_data::<LiveClassData>(cx)
            .expect("a class of live values carries its type");
        data.cast.set(Some(cast));
        Ok(constructor)
    }
}

/// The name scripts know the type `info` describes by.
fn type_name(info: &'static TypeInfo) -> &'static str {
    let path = info.type_path_table();
    path.ident().unwrap_or(path.short_path())
}

/// Declares `toString()`, which returns the value's `Debug` text. V8 doesn't
/// call it to describe the object, as a console does (`[object Transform]`).
fn declare_to_string<S: Source>(members: &mut Members<S>) {
    members.js_method("toString", |this: &S, cx, _| {
        match this.with(|value| format!("{value:?}")) {
            Ok(text) => cx.string(&text),
            Err(error) => Err(error.to_exception(cx)),
        }
    });
}

/// Declares a typed getter of the struct field `index`, named `name`, if its
/// type `ty` is a typed field type, and returns whether it did.
fn declare_typed_getter<S: Source>(
    members: &mut Members<S>,
    name: &'static str,
    index: usize,
    ty: TypeId,
) -> bool {
    typed_fields!(match ty, |T| {
        members.getter(name, move |this: &S| -> Result<<T as TypedField>::Js, Error> {
            this.with(|value| {
                struct_field(value, index)
                    .and_then(|field| field.try_downcast_ref::<T>())
                    .copied()
            })?
            .ok_or(MISSING_FIELD)?
            .into_js()
        })
    })
    .is_some()
}
