//! Values nested in resources and components, such as `c.position` in
//! `c.position.x`.
//!
//! A nested value is an object of a JavaScript class that `nested.js` makes
//! for its type. It holds its root, the [`Live`] value of its resource or
//! component, and its path from the root, and reads and writes the value
//! through Rust ([`Natives`] and the root's typed methods) on each access.
//! V8 makes JavaScript objects far faster than host objects, so reading
//! `c.position.x` costs about as much as reading a field of `c`.
//!
//! A path is a list of field indices ([`fields`](super::fields)) packed into
//! a number: a step to the field `index` turns `path` into
//! `path * 256 + index + 1`. A step into an `Option` is a step to the field
//! of its `Some`. A path can name any field of any type, so Rust checks the
//! type of the field it ends at before reading or writing it.
//!
//! The class of a struct root has typed accessors for its typed fields, as a
//! copy's does ([`live::declare`](super::live::declare)). `nested.js`
//! defines its other accessors and `equals` on the class's prototype, in each
//! context, the first time the context needs the class ([`install`]).

use std::any::TypeId;
use std::cell::{OnceCell, RefCell};
use std::rc::{Rc, Weak};

use bevy::platform::collections::HashSet;
use bevy::platform::hash::NoOpHash;
use bevy::reflect::enums::{DynamicEnum, VariantInfo};
use bevy::reflect::tuple::DynamicTuple;
use bevy::reflect::{PartialReflect, ReflectRef, TypeInfo};
use bevy::utils::TypeIdHashMap;
use dust_v8::{Arguments, Class, ContextKey, Error, Exception, Members, Scope, Symbol, Value};

use super::convert::{EnumKind, copy, enum_kind, from_js, is_string, to_js};
use super::copies::Reflected;
use super::fields::{MISSING_FIELD, field_at, field_at_mut, fields};
use super::live::Live;
use super::typed::{TypedField, typed_fields};
use super::{Classes, Source, type_name};

/// One runtime's state for nested values.
#[derive(Default)]
pub(crate) struct RuntimeState {
    /// The types `nested.js` has asked about, indexed by the keys it knows
    /// them by.
    infos: RefCell<Vec<&'static TypeInfo>>,
    /// The key of each type in `infos`.
    keys: RefCell<TypeIdHashMap<u32>>,
    natives: RefCell<Option<Rc<Class>>>,
    symbols: RefCell<Option<Rc<Symbols>>>,
    /// The key under which each context holds the function its run of
    /// `nested.js` returned, which installs accessors on a root class.
    install: OnceCell<ContextKey>,
}

impl RuntimeState {
    /// The key `nested.js` knows the type `info` describes by.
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

    /// The type whose key is `key`, a number a script passed.
    fn info(&self, key: f64) -> Option<&'static TypeInfo> {
        self.infos.borrow().get(key as usize).copied()
    }

    /// The symbols of roots' typed methods, made the first time.
    pub(super) fn symbols(&self, cx: &mut Scope) -> Rc<Symbols> {
        self.symbols
            .borrow_mut()
            .get_or_insert_with(|| Rc::new(Symbols::new(cx)))
            .clone()
    }

    /// The class of [`Natives`], made the first time.
    fn natives_class(&self, cx: &mut Scope, classes: &Rc<Classes>) -> Rc<Class> {
        let classes = Rc::downgrade(classes);
        self.natives
            .borrow_mut()
            .get_or_insert_with(|| {
                Rc::new(cx.class("Natives", |members| declare_natives(members, classes)))
            })
            .clone()
    }
}

/// The symbols naming each root class's typed methods, which only
/// `nested.js` is given, so that other scripts can't call them.
pub(crate) struct Symbols(Vec<TypedSymbols>);

/// The symbols of the methods that read and write fields of one typed field
/// type.
struct TypedSymbols {
    kind: &'static str,
    get: Symbol,
    set: Symbol,
}

impl Symbols {
    fn new(cx: &mut Scope) -> Symbols {
        let mut symbols = Vec::new();
        typed_fields!(for |T| symbols.push(TypedSymbols {
            kind: T::KIND,
            get: cx.symbol(T::KIND),
            set: cx.symbol(&format!("set {}", T::KIND)),
        }));
        Symbols(symbols)
    }

    fn of<T: TypedField>(&self) -> &TypedSymbols {
        let symbols = self.0.iter().find(|symbols| symbols.kind == T::KIND);
        symbols.expect("each typed field type has symbols")
    }
}

/// The root classes, by type, on whose prototypes `nested.js` has installed
/// its accessors in a context: its [`Scope::context_state`].
#[derive(Default)]
struct Installed(RefCell<HashSet<TypeId, NoOpHash>>);

/// Installs `nested.js`'s accessors on the prototype of `class`, the class of
/// the live values of the type `info` describes, in the scope's context, if
/// they aren't there yet. Runs `nested.js` in the context first, if it hasn't
/// run there yet.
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
            let install = run_nested_js(classes, cx)?;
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

/// Runs `nested.js` in the scope's context, and returns the function it
/// returns, which installs accessors on a root class.
fn run_nested_js<'s>(
    classes: &Rc<Classes>,
    cx: &mut Scope<'s, '_>,
) -> Result<Value<'s>, Exception<'s>> {
    let make = cx.compile_function(&["natives", "typed"], include_str!("nested.js"))?;
    let class = classes.nested.natives_class(cx, classes);
    let natives = cx.instance(&class, Natives);
    let mut typed = Vec::new();
    for symbols in &classes.nested.symbols(cx).0 {
        let kind = cx.string(symbols.kind)?;
        let (get, set) = (symbols.get.value(cx), symbols.set.value(cx));
        typed.push(cx.array(&[kind, get, set]));
    }
    let typed = cx.array(&typed);
    let undefined = cx.undefined();
    make.call(cx, undefined, &[natives, typed])
}

/// The field indices of a path, from the root. A byte of 0, which no step
/// packs, yields an index no value has.
struct Steps {
    path: u64,
    /// How many bits are below the next step's.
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
    /// Runs `f` with the value at `path` from this one, or returns the error
    /// to throw if it can't be read.
    fn with_at<R>(&self, path: f64, f: impl FnOnce(&dyn PartialReflect) -> R) -> Result<R, Error> {
        let steps = Steps::new(path)?;
        self.with(|root| {
            let mut value = root;
            for index in steps {
                value = field_at(value, index)?;
            }
            Ok(f(value))
        })?
    }

    /// Runs `f` with the value at `path` from this one, to change it, and
    /// marks the root changed. Returns the error to throw, without marking
    /// the root, if it can't be changed.
    fn with_at_mut<R>(
        &self,
        path: f64,
        f: impl FnOnce(&mut dyn PartialReflect) -> R,
    ) -> Result<R, Error> {
        let steps = Steps::new(path)?;
        self.with_mut(|root| {
            let mut value = root;
            for index in steps {
                value = field_at_mut(value, index)?;
            }
            Ok(f(value))
        })
    }
}

/// Declares the typed methods through which `nested.js` reads and writes a
/// root's nested typed fields, given their paths, named by [`Symbols`].
/// They're methods of each root class rather than of [`Natives`], so that V8
/// unwraps only one host object per call: the root.
pub(super) fn declare_root_natives(members: &mut Members<Live>, symbols: &Symbols) {
    typed_fields!(for |T| {
        let TypedSymbols { get, set, .. } = symbols.of::<T>();
        members.method(get, |root: &Live, path: f64| -> Result<<T as TypedField>::Js, Error> {
            root.with_at(path, |field| field.try_downcast_ref::<T>().copied())?
                .ok_or(MISSING_FIELD)?
                .into_js()
        });
        members.method(
            set,
            |root: &Live, path: f64, value: <T as TypedField>::JsInput| -> Result<(), Error> {
                let value = T::from_js_input(value)?;
                root.with_at_mut(path, |field| {
                    field.try_downcast_mut::<T>().map(|field| *field = value)
                })?
                .ok_or(MISSING_FIELD)
            },
        );
    });
}

/// The functions through which `nested.js` reads and writes nested values,
/// given their roots and paths. Only `nested.js` has its object.
struct Natives;

/// Declares the methods of [`Natives`]. They hold `classes` weakly, as
/// `classes` holds their class.
fn declare_natives(members: &mut Members<Natives>, classes: Weak<Classes>) {
    // Whether the `Option` at a path is `Some`.
    members.method("isSome", |_: &Natives, root: &Live, path: f64| {
        root.with_at(path, |value| match value.reflect_ref() {
            ReflectRef::Enum(value) => Ok(value.field_len() != 0),
            _ => Err(MISSING_FIELD),
        })?
    });

    // The value at a path, as `to_js` converts it.
    let weak = classes.clone();
    members.js_method("get", move |_: &Natives, cx, mut args| {
        let (root, path) = root_and_path(cx, &mut args)?;
        let classes = upgrade(cx, &weak)?;
        root.with_at(path, |value| to_js(cx, &classes, value))
            .unwrap_or_else(|error| Err(error.to_exception(cx)))
    });

    // `set(root, path, value, sourceRoot, sourcePath)`: assigns `value` to
    // the field at a path, or a copy of the nested value at the source, if
    // given.
    members.js_method("set", |_: &Natives, cx, mut args| {
        let (root, path) = root_and_path(cx, &mut args)?;
        let value = match args.next() {
            Some(value) => value,
            None => cx.undefined(),
        };
        let source = root_and_path(cx, &mut args).ok();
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

    // `equals(root, path, other, otherRoot, otherPath)`: whether the value at
    // a path equals the nested value at `otherRoot` and `otherPath`, if given,
    // or else `other`, a copy or a live value.
    members.js_method("equals", |_: &Natives, cx, mut args| {
        let (root, path) = root_and_path(cx, &mut args)?;
        let other = args.next();
        let source = root_and_path(cx, &mut args).ok();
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
            // Copied first: reading both at once would borrow the world twice.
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
        let (root, path) = root_and_path(cx, &mut args)?;
        match root.with_at(path, |value| format!("{value:?}")) {
            Ok(text) => cx.string(&text),
            Err(error) => Err(error.to_exception(cx)),
        }
    });

    // The name of the variant of the enum at a path.
    members.js_method("variant", |_: &Natives, cx, mut args| {
        let (root, path) = root_and_path(cx, &mut args)?;
        root.with_at(path, |value| match value.reflect_ref() {
            ReflectRef::Enum(value) => cx.string(value.variant_name()),
            _ => Err(cx.type_error("the value isn't an enum")),
        })
        .unwrap_or_else(|error| Err(error.to_exception(cx)))
    });

    // Throws what reading the value at a path would throw, if anything.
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

    // `describe(key)`: the type whose key is `key`, for `nested.js` to make
    // its class from, as `[name, form, fields, variants]`:
    //
    // - `form` is 'struct', 'enum' or 'other';
    // - each field is `[name, kind, step, variant]`: its kind ([`kind`]), the
    //   path's step to it, and the index of its enum variant, or -1;
    // - `variants` are an enum's variant names.
    members.js_method("describe", move |_: &Natives, cx, mut args| {
        let classes = upgrade(cx, &classes)?;
        let Some(info) = args
            .next()
            .and_then(|key| key.as_number())
            .and_then(|key| classes.nested.info(key))
        else {
            return Err(cx.type_error("not a type's key"));
        };
        let name = cx.string(type_name(info))?;
        let form = cx.string(match info {
            TypeInfo::Struct(_) => "struct",
            TypeInfo::Enum(_) => "enum",
            _ => "other",
        })?;
        let fields = fields(info);
        // A step holds an index below 255.
        if fields.len() > 255 {
            return Err(cx.range_error("the value has more than 255 fields"));
        }
        let mut described = Vec::new();
        for (index, field) in fields.iter().enumerate() {
            let name = cx.string(&field.name)?;
            let kind = kind(cx, &classes, field.ty, field.info)?;
            let step = cx.number((index + 1) as f64);
            let variant = cx.number(field.variant.map_or(-1.0, |variant| variant as f64));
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

/// `classes`, which live as long as the runtime's scripts.
fn upgrade<'s>(
    cx: &mut Scope<'s, '_>,
    classes: &Weak<Classes>,
) -> Result<Rc<Classes>, Exception<'s>> {
    classes
        .upgrade()
        .ok_or_else(|| cx.error("the runtime is being dropped"))
}

/// The root and path given as a native's next two arguments.
fn root_and_path<'s>(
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

/// Whether `nested.js` reads a field of the type `ty` (described by `info`)
/// as the value [`to_js`] converts it to, its kind `['value']`: a string, a
/// fieldless enum, or a type without type information.
pub(super) fn is_value_kind(ty: TypeId, info: Option<&'static TypeInfo>) -> bool {
    is_string(ty)
        || match info {
            None => true,
            Some(TypeInfo::Enum(info)) => matches!(enum_kind(info), EnumKind::Fieldless),
            Some(_) => false,
        }
}

/// How `nested.js` reads and writes a field of the type `ty` (described by
/// `info`):
///
/// - `[kind]` for a typed field type, by its [`TypedField::KIND`];
/// - `['value']` for the value [`to_js`] converts it to ([`is_value_kind`]);
/// - `['option', kind]` for an `Option` of a field of `kind`;
/// - `['object', key]` for a nested value of the type whose key is `key`.
fn kind<'s>(
    cx: &mut Scope<'s, '_>,
    classes: &Classes,
    ty: TypeId,
    info: Option<&'static TypeInfo>,
) -> Result<Value<'s>, Exception<'s>> {
    let name = typed_fields!(match ty, |T| T::KIND);
    if let Some(name) = name.or(is_value_kind(ty, info).then_some("value")) {
        let name = cx.string(name)?;
        return Ok(cx.array(&[name]));
    }
    let Some(info) = info else {
        unreachable!("a type without type information is a value");
    };
    if let TypeInfo::Enum(enum_info) = info
        && let EnumKind::Option = enum_kind(enum_info)
    {
        let Some(VariantInfo::Tuple(some)) = enum_info.variant("Some") else {
            return Err(cx.type_error("the Option has no Some"));
        };
        let Some(field) = some.field_at(0) else {
            return Err(cx.type_error("the Option's Some has no value"));
        };
        let name = cx.string("option")?;
        let some = kind(cx, classes, field.type_id(), field.type_info())?;
        return Ok(cx.array(&[name, some]));
    }
    let name = cx.string("object")?;
    let key = cx.number(classes.nested.key(info).into());
    Ok(cx.array(&[name, key]))
}

/// `copied`, a copy of a nested value assigned to a field of the type `info`
/// describes, as a value of that type: itself, or `Some` of it for an
/// `Option` of its type.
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
