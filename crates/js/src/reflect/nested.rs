//! Values nested in resources and components, for scripts: objects of the
//! JavaScript classes `nested.js` makes, which hold their root, the [`Live`]
//! value of their resource or component, and their path from it, and read
//! and write the value through [`Natives`] each time. V8 makes a JavaScript
//! object far faster than a host object, so a read such as `c.position.x`
//! costs about what a read of a field of `c` does.
//!
//! A path packs the field indices from the root: a step to the field `index`
//! makes `path * 256 + index + 1`. An enum's fields are those of all its
//! variants, in order, so a step names a field of one variant, and reading it
//! throws while the enum has another ([`path_field`]); a step into an
//! `Option` is a step to the field of its `Some`. A path names any field of a
//! root, so Rust checks the type of the field it ends at before reading or
//! writing it.
//!
//! A struct root's class has typed accessors for its fields of booleans,
//! numbers and entities, as copies' do; `nested.js` installs the others, the
//! fields of other roots, and `equals`, on the class's prototype in each
//! context, the first time the context needs the class ([`install`]).

use std::any::TypeId;
use std::cell::{OnceCell, RefCell};
use std::rc::{Rc, Weak};

use bevy::ecs::entity::Entity;
use bevy::platform::collections::HashSet;
use bevy::platform::hash::NoOpHash;
use bevy::reflect::enums::{DynamicEnum, VariantInfo};
use bevy::reflect::tuple::DynamicTuple;
use bevy::reflect::{PartialReflect, ReflectRef, TypeInfo};
use bevy::utils::TypeIdHashMap;
use dust_v8::{Arguments, Class, ContextKey, Error, Exception, Members, Scope, Symbol, Value};

use super::{
    Classes, EnumKind, Live, MISSING_FIELD, Reflected, Source, SourceMut, copy, entity_from_bits,
    enum_kind, from_js, isize_to_number, number_to_integer, path_field, path_field_mut,
    range_error, to_js, usize_to_number,
};

/// The types of nested values, by the keys `nested.js` knows them by, and the
/// class of [`Natives`]. One runtime's, as [`Classes`] is.
#[derive(Default)]
pub(crate) struct Types {
    infos: RefCell<Vec<&'static TypeInfo>>,
    keys: RefCell<TypeIdHashMap<u32>>,
    natives: RefCell<Option<Rc<Class>>>,
    symbols: RefCell<Option<Rc<Symbols>>>,
    /// The key under which a context holds the function its `nested.js`
    /// returns, which installs its accessors on a root class's prototype.
    install: OnceCell<ContextKey>,
}

/// The kinds of fields roots' typed methods read and write ([`root_natives`]),
/// as `nested.js` names them.
const TYPED: [&str; 14] = [
    "bool", "f32", "f64", "i8", "i16", "i32", "u8", "u16", "u32", "i64", "u64", "entity", "isize",
    "usize",
];

/// The symbols that name roots' typed methods, for each of [`TYPED`]: its read
/// and its write. Only `nested.js` is given them.
pub(crate) struct Symbols([(Symbol, Symbol); TYPED.len()]);

impl Symbols {
    fn of(&self, kind: &str) -> &(Symbol, Symbol) {
        let index = TYPED.iter().position(|typed| *typed == kind);
        &self.0[index.expect("a typed kind")]
    }
}

impl Types {
    /// The key of the type `info` describes.
    fn key(&self, info: &'static TypeInfo) -> u32 {
        *self
            .keys
            .borrow_mut()
            .entry(info.type_id())
            .or_insert_with(|| {
                let mut infos = self.infos.borrow_mut();
                infos.push(info);
                (infos.len() - 1) as u32
            })
    }

    /// The type whose key is `key`, a number a script passes.
    fn info(&self, key: f64) -> Option<&'static TypeInfo> {
        self.infos.borrow().get(key as usize).copied()
    }

    /// The symbols of roots' typed methods, made the first time.
    pub(super) fn symbols(&self, cx: &mut Scope) -> Rc<Symbols> {
        self.symbols
            .borrow_mut()
            .get_or_insert_with(|| {
                Rc::new(Symbols(TYPED.map(|kind| {
                    (cx.symbol(kind), cx.symbol(&format!("set {kind}")))
                })))
            })
            .clone()
    }

    /// The class of [`Natives`], made the first time, for `classes`, whose
    /// [`Types`] these are.
    fn natives(&self, cx: &mut Scope, classes: &Rc<Classes>) -> Rc<Class> {
        self.natives
            .borrow_mut()
            .get_or_insert_with(|| Rc::new(cx.class("Natives", natives(Rc::downgrade(classes)))))
            .clone()
    }
}

/// The root classes, by their types, whose prototypes `nested.js` has
/// installed its accessors on in a context: its [`Scope::context_state`].
#[derive(Default)]
struct Installed(RefCell<HashSet<TypeId, NoOpHash>>);

/// Installs `nested.js`'s accessors on the prototype of `class`, the class of
/// the live values of the type `info` describes, in the scope's context, if
/// they aren't yet; and runs `nested.js` in the context, with its
/// [`Natives`], if it hasn't run there yet.
pub(super) fn install<'s>(
    classes: &Rc<Classes>,
    cx: &mut Scope<'s, '_>,
    class: &Class,
    info: &'static TypeInfo,
) -> Result<(), Exception<'s>> {
    let ty = info.type_id();
    let installed = cx.context_state::<Installed>();
    if installed.0.borrow().contains(&ty) {
        return Ok(());
    }
    let key = classes
        .nested
        .install
        .get_or_init(|| cx.context_key("dust_js::nested::install"));
    let install = match cx.context_value(key) {
        Some(install) => install,
        None => {
            let make = cx.compile_function(&["natives", "typed"], include_str!("nested.js"))?;
            let class = classes.nested.natives(cx, classes);
            let natives = cx.instance(&class, Natives);
            let symbols = classes.nested.symbols(cx);
            let mut typed = Vec::new();
            for (kind, (get, set)) in TYPED.iter().zip(&symbols.0) {
                let kind = cx.string(kind)?;
                let (get, set) = (get.value(cx), set.value(cx));
                typed.push(cx.array(&[kind, get, set]));
            }
            let typed = cx.array(&typed);
            let undefined = cx.undefined();
            let install = make.call(cx, undefined, &[natives, typed])?;
            cx.set_context_value(key, install);
            install
        }
    };
    let constructor = class.constructor(cx);
    let key = cx.number(classes.nested.key(info).into());
    let undefined = cx.undefined();
    install.call(cx, undefined, &[constructor, key])?;
    installed.0.borrow_mut().insert(ty);
    Ok(())
}

/// The field indices of a path, from the root, as `nested.js` packs them.
/// A byte of 0, which no step packs, yields an index no value has.
struct Steps {
    path: u64,
    /// The bits below the next step's.
    shift: u32,
}

impl Steps {
    fn new(path: f64) -> Result<Steps, Error> {
        // `as` saturates, so a path that isn't a whole number below 2^64
        // converts back to another number.
        let bits = path as u64;
        if bits as f64 != path {
            return Err(MISSING_FIELD);
        }
        let shift = (u64::BITS - bits.leading_zeros()).div_ceil(8) * 8;
        Ok(Steps { path: bits, shift })
    }
}

impl Iterator for Steps {
    type Item = usize;

    fn next(&mut self) -> Option<usize> {
        if self.shift == 0 {
            return None;
        }
        self.shift -= 8;
        Some((((self.path >> self.shift) & 0xff) as usize).wrapping_sub(1))
    }
}

impl Live {
    /// Runs `f` with the value at `path` from this one, or returns what to
    /// throw if it can't be read.
    fn with_at<R>(&self, path: f64, f: impl FnOnce(&dyn PartialReflect) -> R) -> Result<R, Error> {
        let steps = Steps::new(path)?;
        self.with(|root| {
            let mut value = root;
            for index in steps {
                value = path_field(value, index)?;
            }
            Ok(f(value))
        })?
    }

    /// Runs `f` with the value at `path` from this one, to change it, which
    /// marks the root changed, or returns what to throw if it can't be
    /// changed, without marking it.
    fn with_at_mut<R>(
        &self,
        path: f64,
        f: impl FnOnce(&mut dyn PartialReflect) -> R,
    ) -> Result<R, Error> {
        let steps = Steps::new(path)?;
        self.with_mut(|root| {
            let mut value = root;
            for index in steps {
                value = path_field_mut(value, index)?;
            }
            Ok(f(value))
        })
    }
}

/// Declares the typed methods `nested.js` reads and writes a root's nested
/// fields of booleans, numbers and entities with, given their paths, named by
/// `symbols`, which only it has. They're members of each root's class, rather
/// than of [`Natives`], so that V8 unwraps only their receiver, the root.
pub(super) fn root_natives(members: &mut Members<Live>, symbols: &Symbols) {
    /// A typed method for `$kind` that reads the field of the type `$field`
    /// at a path from the root as `$js`, converted by `$read`; and one that
    /// converts the `$input` assigned with `$write`, and writes it, for each
    /// line.
    macro_rules! typed {
        ($($kind:literal: $field:ty => $js:ty, |$value:ident| $read:expr,
           $input:ty, |$assigned:ident| $write:expr;)*) => {$(
            let (get, set) = symbols.of($kind);
            members.method(get, |root: &Live, path: f64| -> Result<$js, Error> {
                let $value = root
                    .with_at(path, |field| field.try_downcast_ref::<$field>().copied())?
                    .ok_or(MISSING_FIELD)?;
                $read
            });
            members.method(
                set,
                |root: &Live, path: f64, $assigned: $input| -> Result<(), Error> {
                    let value: $field = $write?;
                    root.with_at_mut(path, |field| {
                        field.try_downcast_mut::<$field>().map(|field| *field = value)
                    })?
                    .ok_or(MISSING_FIELD)
                },
            );
        )*};
    }
    typed! {
        "bool": bool => bool, |value| Ok(value), bool, |value| Ok::<_, Error>(value);
        "f32": f32 => f32, |value| Ok(value), f32, |value| Ok::<_, Error>(value);
        "f64": f64 => f64, |value| Ok(value), f64, |value| Ok::<_, Error>(value);
        "i8": i8 => i32, |value| Ok(value.into()), f64, |value| number_to_integer(value);
        "i16": i16 => i32, |value| Ok(value.into()), f64, |value| number_to_integer(value);
        "i32": i32 => i32, |value| Ok(value), f64, |value| number_to_integer(value);
        "u8": u8 => u32, |value| Ok(value.into()), f64, |value| number_to_integer(value);
        "u16": u16 => u32, |value| Ok(value.into()), f64, |value| number_to_integer(value);
        "u32": u32 => u32, |value| Ok(value), f64, |value| number_to_integer(value);
        "i64": i64 => i64, |value| Ok(value), i64, |value| Ok::<_, Error>(value);
        "u64": u64 => u64, |value| Ok(value), u64, |value| Ok::<_, Error>(value);
        "entity": Entity => u64, |value| Ok(value.to_bits()),
            u64, |value| entity_from_bits(value);
        "isize": isize => f64, |value| isize_to_number(value).map_err(range_error),
            f64, |value| number_to_integer(value);
        "usize": usize => f64, |value| usize_to_number(value).map_err(range_error),
            f64, |value| number_to_integer(value);
    }
}

/// What `nested.js` reads and writes nested values through, with their roots
/// and paths. Scripts can't reach it. Its methods hold `classes` weakly, as
/// the class holds them, and `classes` the class.
struct Natives;

fn natives(classes: Weak<Classes>) -> impl FnOnce(&mut Members<Natives>) {
    move |members| declare_natives(members, classes)
}

fn declare_natives(members: &mut Members<Natives>, classes: Weak<Classes>) {
    members.method("isSome", |_: &Natives, root: &Live, path: f64| {
        root.with_at(path, |value| match value.reflect_ref() {
            ReflectRef::Enum(value) => Ok(value.field_len() != 0),
            _ => Err(MISSING_FIELD),
        })?
    });

    // The value at a path, as `to_js` converts it.
    let weak = classes.clone();
    members.js_method("get", move |_: &Natives, cx, mut args| {
        let (root, path) = located(cx, &mut args)?;
        let classes = upgrade(cx, &weak)?;
        root.with_at(path, |value| to_js(cx, &classes, value))
            .unwrap_or_else(|error| Err(error.to_exception(cx)))
    });

    // Assigns `value` to the field at a path, or, if the next two arguments
    // locate a nested value, a copy of that.
    members.js_method("set", |_: &Natives, cx, mut args| {
        let (root, path) = located(cx, &mut args)?;
        let value = match args.next() {
            Some(value) => value,
            None => cx.undefined(),
        };
        let source = located(cx, &mut args).ok();
        let info = root
            .with_at(path, |field| field.get_represented_type_info())
            .map_err(|error| error.to_exception(cx))?
            .ok_or_else(|| cx.type_error("no type information available"))?;
        let value = match source {
            Some((source, path)) => {
                let copied = source
                    .with_at(path, copy)
                    .map_err(|error| error.to_exception(cx))?
                    .map_err(|message| cx.type_error(&message))?;
                fit(cx, copied, info)?
            }
            None => from_js(cx, value, info.type_id(), Some(info))?,
        };
        match root.with_at_mut(path, |field| field.try_apply(&*value)) {
            Ok(Ok(())) => Ok(cx.undefined()),
            Ok(Err(error)) => Err(cx.type_error(&error.to_string())),
            Err(error) => Err(error.to_exception(cx)),
        }
    });

    // Whether the value at a path equals `other`: a nested value the next two
    // arguments locate, or a copy, or a root.
    members.js_method("equals", |_: &Natives, cx, mut args| {
        let (root, path) = located(cx, &mut args)?;
        let other = args.next();
        let source = located(cx, &mut args).ok();
        let copied;
        let other: &dyn PartialReflect = if let Some((source, path)) = source {
            copied = source
                .with_at(path, copy)
                .map_err(|error| error.to_exception(cx))?
                .map_err(|message| cx.type_error(&message))?;
            &*copied
        } else if let Some(other) = other.and_then(|other| other.as_host::<Reflected>(cx)) {
            &*other.0
        } else if let Some(other) = other.and_then(|other| other.as_host::<Live>(cx)) {
            // Copied first, as reading both at once would borrow the world
            // twice.
            copied = other
                .with(copy)
                .map_err(|error| error.to_exception(cx))?
                .map_err(|message| cx.type_error(&message))?;
            &*copied
        } else {
            return Err(cx.type_error("argument 1 isn't a reflected value"));
        };
        let equal = root
            .with_at(path, |value| value.reflect_partial_eq(other))
            .map_err(|error| error.to_exception(cx))?;
        Ok(cx.boolean(equal.unwrap_or(false)))
    });

    // The `Debug` text of the value at a path.
    members.js_method("text", |_: &Natives, cx, mut args| {
        let (root, path) = located(cx, &mut args)?;
        match root.with_at(path, |value| format!("{value:?}")) {
            Ok(text) => cx.string(&text),
            Err(error) => Err(error.to_exception(cx)),
        }
    });

    // The name of the variant of the enum at a path.
    members.js_method("variant", |_: &Natives, cx, mut args| {
        let (root, path) = located(cx, &mut args)?;
        root.with_at(path, |value| match value.reflect_ref() {
            ReflectRef::Enum(value) => cx.string(value.variant_name()),
            _ => Err(cx.type_error("the value isn't an enum")),
        })
        .unwrap_or_else(|error| Err(error.to_exception(cx)))
    });

    // Throws what reading the value at a path would, if it can't be read.
    members.method("check", |_: &Natives, root: &Live, path: f64| {
        root.with_at(path, |_| ())
    });

    // The index of the variant of the enum at a path.
    members.method("variantIndex", |_: &Natives, root: &Live, path: f64| {
        root.with_at(path, |value| match value.reflect_ref() {
            ReflectRef::Enum(value) => Ok(value.variant_index() as u32),
            _ => Err(Error::TypeError("the value isn't an enum".into())),
        })?
    });

    // The type whose key is the argument, as `nested.js` makes its class
    // from: `[name, form, [[fieldName, kind, step, variant], ...], variants]`,
    // where `form` is 'struct', 'enum' or 'other', `kind` is the field's
    // [`kind`], `step` the path's step to it, `variant` the index of the
    // enum's variant it's a field of, or -1, and `variants` the names of the
    // enum's variants.
    members.js_method("describe", move |_: &Natives, cx, mut args| {
        let classes = upgrade(cx, &classes)?;
        let Some(info) = args
            .next()
            .and_then(|key| key.as_number())
            .and_then(|key| classes.nested.info(key))
        else {
            return Err(cx.type_error("not a type's key"));
        };
        let name = cx.string(super::type_name(Some(info)))?;
        let form = cx.string(match info {
            TypeInfo::Struct(_) => "struct",
            TypeInfo::Enum(_) => "enum",
            _ => "other",
        })?;
        let fields = super::fields(info);
        // A path's step holds an index below 255.
        if fields.len() > 255 {
            return Err(cx.range_error("the value has more than 255 fields"));
        }
        let mut described = Vec::new();
        for (index, (field, variant)) in fields.iter().enumerate() {
            let name = cx.string(&field.name)?;
            let kind = kind(cx, &classes, field.ty, field.info)?;
            let step = cx.number((index + 1) as f64);
            let variant = cx.number(variant.map_or(-1.0, |variant| variant as f64));
            described.push(cx.array(&[name, kind, step, variant]));
        }
        let fields = cx.array(&described);
        let mut variants = Vec::new();
        if let TypeInfo::Enum(info) = info {
            for name in info.variant_names() {
                variants.push(cx.string(name)?);
            }
        }
        let variants = cx.array(&variants);
        Ok(cx.array(&[name, form, fields, variants]))
    });
}

/// `classes`, which outlive the runtime's scripts.
fn upgrade<'s>(
    cx: &mut Scope<'s, '_>,
    classes: &Weak<Classes>,
) -> Result<Rc<Classes>, Exception<'s>> {
    classes
        .upgrade()
        .ok_or_else(|| cx.error("the runtime is being dropped"))
}

/// The root and the path a `js_method`'s next two arguments locate a value
/// with.
fn located<'s>(
    cx: &mut Scope<'s, '_>,
    args: &mut Arguments<'s>,
) -> Result<(&'s Live, f64), Exception<'s>> {
    let root = args.next().and_then(|root| root.as_host::<Live>(cx));
    let path = args.next().and_then(|path| path.as_number());
    match (root, path) {
        (Some(root), Some(path)) => Ok((root, path)),
        _ => Err(cx.type_error("not a nested value's root and path")),
    }
}

/// Whether a field of the type `ty`, which `info` describes, is one `nested.js`
/// reads as [`to_js`] converts it (`['value']`, [`kind`]): a string or a
/// fieldless enum.
pub(super) fn is_value(ty: TypeId, info: Option<&'static TypeInfo>) -> bool {
    [
        TypeId::of::<String>(),
        TypeId::of::<&'static str>(),
        TypeId::of::<std::borrow::Cow<'static, str>>(),
        TypeId::of::<char>(),
    ]
    .contains(&ty)
        || match info {
            None => true,
            Some(TypeInfo::Enum(info)) => matches!(enum_kind(info), EnumKind::Fieldless),
            Some(_) => false,
        }
}

/// How `nested.js` reads and writes a field of the type `ty`, which `info`
/// describes: `[name]` of the typed native of a boolean, a number or an
/// entity; `['value']`, for the value [`to_js`] converts it to, for a string
/// or a fieldless enum; `['option', kind]` for an `Option` of a field of
/// `kind`; or else `['object', key]`, for a nested value of the type whose
/// key is `key`.
fn kind<'s>(
    cx: &mut Scope<'s, '_>,
    classes: &Classes,
    ty: TypeId,
    info: Option<&'static TypeInfo>,
) -> Result<Value<'s>, Exception<'s>> {
    /// Returns `[$name]` if `ty` is `$type`.
    macro_rules! named {
        ($($type:ty => $name:literal),* $(,)?) => {$(
            if ty == TypeId::of::<$type>() {
                let name = cx.string($name)?;
                return Ok(cx.array(&[name]));
            }
        )*};
    }
    named! {
        bool => "bool", f32 => "f32", f64 => "f64",
        i8 => "i8", i16 => "i16", i32 => "i32", u8 => "u8", u16 => "u16", u32 => "u32",
        i64 => "i64", u64 => "u64", Entity => "entity", isize => "isize", usize => "usize",
        String => "value", &'static str => "value",
        std::borrow::Cow<'static, str> => "value", char => "value",
    }
    let object = |cx: &mut Scope<'s, '_>, info| {
        let name = cx.string("object")?;
        let key = cx.number(classes.nested.key(info).into());
        Ok(cx.array(&[name, key]))
    };
    match info {
        None => {
            let name = cx.string("value")?;
            Ok(cx.array(&[name]))
        }
        Some(TypeInfo::Enum(enum_info)) => match enum_kind(enum_info) {
            EnumKind::Fieldless => {
                let name = cx.string("value")?;
                Ok(cx.array(&[name]))
            }
            EnumKind::Option => {
                let Some(VariantInfo::Tuple(some)) = enum_info.variant("Some") else {
                    return Err(cx.type_error("the Option has no Some"));
                };
                let Some(field) = some.field_at(0) else {
                    return Err(cx.type_error("the Option's Some has no value"));
                };
                let name = cx.string("option")?;
                let some = kind(cx, classes, field.type_id(), field.type_info())?;
                Ok(cx.array(&[name, some]))
            }
            EnumKind::Object => object(cx, info.unwrap()),
        },
        Some(info) => object(cx, info),
    }
}

/// `copied`, a copy of a nested value assigned to a field of the type `info`
/// describes, as a value of it: itself, or `Some` of it for an `Option` of
/// its type.
fn fit<'s>(
    cx: &mut Scope<'s, '_>,
    copied: Box<dyn PartialReflect>,
    info: &'static TypeInfo,
) -> Result<Box<dyn PartialReflect>, Exception<'s>> {
    let ty = copied.get_represented_type_info().map(TypeInfo::type_id);
    if ty == Some(info.type_id()) {
        return Ok(copied);
    }
    if let TypeInfo::Enum(enum_info) = info
        && let EnumKind::Option = enum_kind(enum_info)
        && let Some(VariantInfo::Tuple(some)) = enum_info.variant("Some")
        && some.field_at(0).map(|field| field.type_id()) == ty
    {
        let mut tuple = DynamicTuple::default();
        tuple.insert_boxed(copied);
        return Ok(Box::new(DynamicEnum::new("Some", tuple)));
    }
    Err(cx.type_error("not a value of the field's type"))
}
