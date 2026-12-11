//! Interceptors: the properties of host objects beyond their class's members,
//! implemented by their type's [`HostInterceptor`].

use std::borrow::Cow;
use std::mem::MaybeUninit;

use super::wrap::JSWrappedObject;
use crate::{Exception, Scope, Value};

/// The longest property name, in bytes of UTF-8, that an interceptor reads
/// without allocating.
const NAME_BUFFER: usize = 128;

/// The Rust value of host objects whose properties, beyond their class's
/// members, are implemented in Rust: a script that reads, writes or lists them
/// calls [`get`](Self::get), [`set`](Self::set) and [`keys`](Self::keys),
/// through the interceptors of a class made with
/// [`Scope::class_with_interceptors`]. Each of these can decline a property,
/// which V8 then looks up as on an ordinary object: among the object's own
/// properties, then its prototype's, such as `toString`.
///
/// The class has only the interceptors the type turns on with its constants,
/// which are all `false` by default: implementing a method doesn't install the
/// interceptor that calls it.
///
/// The methods take `&self`: a script can call them again on the same object
/// while one of them runs, so state that changes goes in a `Cell` or
/// `RefCell`.
pub trait HostInterceptor: 'static {
    /// Whether [`get`](Self::get) intercepts properties whose keys aren't
    /// array indices. V8 then calls it first for every such property, members
    /// included, and calls no member through its fast callback.
    const INTERCEPT_NAMED_GET: bool = false;
    /// Whether [`set`](Self::set) intercepts properties whose keys aren't
    /// array indices.
    const INTERCEPT_NAMED_SET: bool = false;
    /// Whether [`get`](Self::get) intercepts properties whose keys are array
    /// indices, such as a list's elements. It doesn't slow down members.
    const INTERCEPT_INDEXED_GET: bool = false;
    /// Whether [`set`](Self::set) intercepts properties whose keys are array
    /// indices.
    const INTERCEPT_INDEXED_SET: bool = false;
    /// Whether listing the object's keys, as `Object.keys` does, lists those
    /// [`keys`](Self::keys) returns that aren't array indices.
    const INTERCEPT_NAMED_KEYS: bool = false;
    /// Whether listing the object's keys lists those [`keys`](Self::keys)
    /// returns that are array indices.
    const INTERCEPT_INDEXED_KEYS: bool = false;

    /// The value of the property `key`, or `None` to decline it.
    fn get<'s>(
        &self,
        cx: &mut Scope<'s, '_>,
        key: Key<'_>,
    ) -> Result<Option<Value<'s>>, Exception<'s>> {
        let _ = (cx, key);
        Ok(None)
    }

    /// Sets the property `key` to `value` and returns `true`, or returns
    /// `false` to decline it, so that V8 sets it as an ordinary property of
    /// the object.
    fn set<'s>(
        &self,
        cx: &mut Scope<'s, '_>,
        key: Key<'_>,
        value: Value<'s>,
    ) -> Result<bool, Exception<'s>> {
        let _ = (cx, key, value);
        Ok(false)
    }

    /// The keys of the properties [`get`](Self::get) returns, as
    /// `Object.keys` lists them: an index as its decimal digits, such as
    /// `"0"`. One listing may ask for them more than once.
    fn keys<'s>(&self, cx: &mut Scope<'s, '_>) -> Result<Vec<String>, Exception<'s>> {
        let _ = cx;
        Ok(Vec::new())
    }
}

/// The key of a property a script reads or writes. A key that's an array
/// index, such as `"0"` in `object[0]` or `object["0"]`, is an `Index`; any
/// other string is a `Name`. Interceptors don't see properties keyed by
/// symbols: those are always ordinary properties.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Key<'a> {
    Name(&'a str),
    Index(u32),
}

/// Installs the interceptors `T` turns on, on `instance`, the template of a
/// class's objects.
pub(super) fn install<T: HostInterceptor>(instance: v8::Local<v8::ObjectTemplate>) {
    if T::INTERCEPT_NAMED_GET || T::INTERCEPT_NAMED_SET || T::INTERCEPT_NAMED_KEYS {
        let mut config = v8::NamedPropertyHandlerConfiguration::new()
            .flags(v8::PropertyHandlerFlags::ONLY_INTERCEPT_STRINGS);
        if T::INTERCEPT_NAMED_GET {
            config = config.getter(named_get::<T>);
        }
        if T::INTERCEPT_NAMED_SET {
            config = config.setter(named_set::<T>);
        }
        if T::INTERCEPT_NAMED_KEYS {
            config = config.enumerator(named_keys::<T>);
        }
        instance.set_named_property_handler(config);
    }
    if T::INTERCEPT_INDEXED_GET || T::INTERCEPT_INDEXED_SET || T::INTERCEPT_INDEXED_KEYS {
        let mut config = v8::IndexedPropertyHandlerConfiguration::new();
        if T::INTERCEPT_INDEXED_GET {
            config = config.getter(indexed_get::<T>);
        }
        if T::INTERCEPT_INDEXED_SET {
            config = config.setter(indexed_set::<T>);
        }
        if T::INTERCEPT_INDEXED_KEYS {
            config = config.enumerator(indexed_keys::<T>);
        }
        instance.set_indexed_property_handler(config);
    }
}

// The interceptors. V8 calls them only for objects of `T`'s classes, which
// are their holders.

fn named_get<'s, T: HostInterceptor>(
    scope: &mut v8::PinScope<'s, '_>,
    key: v8::Local<'s, v8::Name>,
    args: v8::PropertyCallbackArguments<'s>,
    rv: v8::ReturnValue<v8::Value>,
) -> v8::Intercepted {
    let mut buffer = [MaybeUninit::uninit(); NAME_BUFFER];
    let cx = Scope::wrap(scope);
    match property_name(cx, key, &mut buffer) {
        Some(name) => get::<T>(cx, &args, Key::Name(&name), rv),
        None => v8::Intercepted::kNo,
    }
}

fn indexed_get<'s, T: HostInterceptor>(
    scope: &mut v8::PinScope<'s, '_>,
    index: u32,
    args: v8::PropertyCallbackArguments<'s>,
    rv: v8::ReturnValue<v8::Value>,
) -> v8::Intercepted {
    get::<T>(Scope::wrap(scope), &args, Key::Index(index), rv)
}

/// Calls [`HostInterceptor::get`] for `key`, and sets the call's return value
/// to what it returns, or throws what it throws, or an `Error` if it panics.
fn get<'s, T: HostInterceptor>(
    cx: &mut Scope<'s, '_>,
    args: &v8::PropertyCallbackArguments<'s>,
    key: Key,
    mut rv: v8::ReturnValue<v8::Value>,
) -> v8::Intercepted {
    // SAFETY: V8 calls the interceptors only for objects of `T`'s classes.
    let holder = unsafe { holder::<T>(cx, args) };
    match cx.catch(|cx| holder.get(cx, key)) {
        Ok(Some(value)) => {
            rv.set(value.0);
            v8::Intercepted::kYes
        }
        Ok(None) => v8::Intercepted::kNo,
        Err(exception) => {
            cx.0.throw_exception(exception.0);
            v8::Intercepted::kYes
        }
    }
}

fn named_set<'s, T: HostInterceptor>(
    scope: &mut v8::PinScope<'s, '_>,
    key: v8::Local<'s, v8::Name>,
    value: v8::Local<'s, v8::Value>,
    args: v8::PropertyCallbackArguments<'s>,
    rv: v8::ReturnValue<v8::Boolean>,
) -> v8::Intercepted {
    let mut buffer = [MaybeUninit::uninit(); NAME_BUFFER];
    let cx = Scope::wrap(scope);
    match property_name(cx, key, &mut buffer) {
        Some(name) => set::<T>(cx, &args, Key::Name(&name), Value(value), rv),
        None => v8::Intercepted::kNo,
    }
}

fn indexed_set<'s, T: HostInterceptor>(
    scope: &mut v8::PinScope<'s, '_>,
    index: u32,
    value: v8::Local<'s, v8::Value>,
    args: v8::PropertyCallbackArguments<'s>,
    rv: v8::ReturnValue<v8::Boolean>,
) -> v8::Intercepted {
    let cx = Scope::wrap(scope);
    set::<T>(cx, &args, Key::Index(index), Value(value), rv)
}

/// Calls [`HostInterceptor::set`] for `key` and `value`, and tells V8 whether
/// it set the property, or throws what it throws, or an `Error` if it panics.
fn set<'s, T: HostInterceptor>(
    cx: &mut Scope<'s, '_>,
    args: &v8::PropertyCallbackArguments<'s>,
    key: Key,
    value: Value<'s>,
    mut rv: v8::ReturnValue<v8::Boolean>,
) -> v8::Intercepted {
    // SAFETY: as in `get`.
    let holder = unsafe { holder::<T>(cx, args) };
    match cx.catch(|cx| holder.set(cx, key, value)) {
        Ok(true) => {
            rv.set_bool(true);
            v8::Intercepted::kYes
        }
        Ok(false) => v8::Intercepted::kNo,
        Err(exception) => {
            cx.0.throw_exception(exception.0);
            v8::Intercepted::kYes
        }
    }
}

fn named_keys<'s, T: HostInterceptor>(
    scope: &mut v8::PinScope<'s, '_>,
    args: v8::PropertyCallbackArguments<'s>,
    rv: v8::ReturnValue<v8::Array>,
) {
    keys::<T>(Scope::wrap(scope), &args, false, rv);
}

fn indexed_keys<'s, T: HostInterceptor>(
    scope: &mut v8::PinScope<'s, '_>,
    args: v8::PropertyCallbackArguments<'s>,
    rv: v8::ReturnValue<v8::Array>,
) {
    keys::<T>(Scope::wrap(scope), &args, true, rv);
}

/// Calls [`HostInterceptor::keys`], and sets the call's return value to the
/// keys it lists that are array indices if `indices`, or else to the others;
/// or throws what it throws, or an `Error` if it panics.
fn keys<'s, T: HostInterceptor>(
    cx: &mut Scope<'s, '_>,
    args: &v8::PropertyCallbackArguments<'s>,
    indices: bool,
    mut rv: v8::ReturnValue<v8::Array>,
) {
    // SAFETY: as in `get`.
    let holder = unsafe { holder::<T>(cx, args) };
    let keys = match cx.catch(|cx| holder.keys(cx)) {
        Ok(keys) => keys,
        Err(exception) => {
            cx.0.throw_exception(exception.0);
            return;
        }
    };
    let scope = &cx.0;
    let keys: Vec<v8::Local<v8::Value>> = keys
        .iter()
        .filter_map(|key| match (indices, array_index(key)) {
            (true, Some(index)) => Some(v8::Integer::new_from_unsigned(scope, index).into()),
            (false, None) => v8::String::new(scope, key).map(Into::into),
            _ => None,
        })
        .collect();
    rv.set(v8::Array::new_with_elements(scope, &keys));
}

/// The index `key` is, if it's an array index, for which V8 calls the indexed
/// interceptors rather than the named ones.
fn array_index(key: &str) -> Option<u32> {
    let index: u32 = key.parse().ok()?;
    (index != u32::MAX && index.to_string() == key).then_some(index)
}

/// The `T` of the host object an interceptor was called for.
///
/// # Safety
///
/// `args` must be those of a call to an interceptor of a class of `T`s.
unsafe fn holder<'a, T: 'static>(cx: &mut Scope, args: &v8::PropertyCallbackArguments) -> &'a T {
    // SAFETY: the holder, an object of the class, wraps a `T`, and stays
    // alive while the interceptor runs.
    unsafe { JSWrappedObject::unwrap(&mut cx.0, args.holder()) }
}

/// The name of the property an interceptor was called for, if it's a string:
/// in `buffer` if it fits, as most do, or else allocated. Symbols aren't
/// intercepted (`ONLY_INTERCEPT_STRINGS`).
fn property_name<'a>(
    cx: &mut Scope,
    key: v8::Local<v8::Name>,
    buffer: &'a mut [MaybeUninit<u8>; NAME_BUFFER],
) -> Option<Cow<'a, str>> {
    let key = v8::Local::<v8::String>::try_from(key).ok()?;
    Some(key.to_rust_cow_lossy(&mut cx.0, buffer))
}
