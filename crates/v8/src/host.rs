//! Host objects: JavaScript objects whose properties are Rust's; and
//! JavaScript functions made of Rust closures.
//!
//! Each type of host object has a template of its own, made with its first
//! object: a class named for the type, which tells its objects from others
//! ([`Value::as_host`]), and whose interceptors are generic functions here,
//! for the type: V8 calls them for the type's objects, and they call the
//! type's [`HostObject`] methods. Being generic, they're compiled where the
//! type is, so they reach V8 only through functions compiled here: a `Frame`
//! opens and closes the callback's scope, and the functions beside them read
//! V8's arguments and return to it.
//!
//! A function made of a closure works the same way, with one callback,
//! generic over the closure's type, for each type of closure.
//!
//! A host object's one internal field points to its [`HostObjectData`], as a
//! function's data does to its own. It holds a weak handle to the object,
//! whose guaranteed finalizer drops the `HostObjectData` once the garbage
//! collector has freed the object, or when the runtime drops its isolate.

use std::any::{Any, TypeId};
use std::collections::HashMap;
use std::mem::{self, ManuallyDrop};
use std::panic::{self, AssertUnwindSafe};
use std::pin::{Pin, pin};
use std::ptr::NonNull;

use crate::{Scope, Thrown, Value};

/// The tag of the pointer in a host object's internal field.
const HOST_TAG: u16 = 1;

/// A JavaScript object whose properties are Rust's: a script that reads,
/// writes or lists them calls these methods. Each method can leave the
/// request to the object's ordinary properties and its prototype, as if it
/// weren't a host object, such as for `toString`.
///
/// The object is made with [`Scope::object`], and dropped once scripts can no
/// longer reach it and the garbage collector frees it, or with its runtime.
///
/// The methods take `&self`: a script can reach the same object again while
/// one of them runs, so state that changes lives in a `Cell` or `RefCell`.
pub trait HostObject: 'static {
    /// The value of the property `key`, or `None` to leave it to the object's
    /// ordinary properties.
    fn get<'s>(
        &self,
        cx: &mut Scope<'s, '_>,
        key: Key<'_>,
    ) -> Result<Option<Value<'s>>, Thrown<'s>> {
        let _ = (cx, key);
        Ok(None)
    }

    /// Sets the property `key` to `value`, and returns `true`, or returns
    /// `false` to set it as an ordinary property of the object.
    fn set<'s>(
        &self,
        cx: &mut Scope<'s, '_>,
        key: Key<'_>,
        value: Value<'s>,
    ) -> Result<bool, Thrown<'s>> {
        let _ = (cx, key, value);
        Ok(false)
    }

    /// The keys of the properties [`get`](Self::get) answers, as
    /// `Object.keys` lists them: an index as its decimal digits, such as `"0"`.
    /// One listing may ask for them more than once.
    fn keys<'s>(&self, cx: &mut Scope<'s, '_>) -> Result<Vec<String>, Thrown<'s>> {
        let _ = cx;
        Ok(Vec::new())
    }
}

/// The key of a property a script reads or writes. A key that's an array
/// index, such as `"0"` in `object[0]` or `object["0"]`, is an `Index`;
/// any other string is a `Name`. Properties keyed by symbols are always the
/// object's ordinary ones.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Key<'a> {
    Name(&'a str),
    Index(u32),
}

impl<'s> Scope<'s, '_> {
    /// A host object, made of `object`.
    pub fn object<T: HostObject>(&mut self, object: T) -> Value<'s> {
        // SAFETY: `HostObjectData::into_raw` makes the `HostObjectData`
        // `object_erased` takes.
        unsafe { self.object_erased(HostType::of::<T>(), HostObjectData::into_raw(object)) }
    }

    /// A host object of the type `ty`, whose Rust half is `host`.
    ///
    /// # Safety
    ///
    /// `host` must be a `HostObjectData` of `ty`'s type, made by
    /// [`HostObjectData::into_raw`], which this takes.
    unsafe fn object_erased(
        &mut self,
        ty: &'static HostType,
        host: NonNull<()>, // Pointer to HostObjectData<T>
    ) -> Value<'s> {
        let scope = &mut self.0;
        let template = template(scope, ty).instance_template(scope);
        // Neither a host object template nor its class's constructor has
        // properties or a prototype template to make, so making an object of
        // it only allocates, which doesn't fail: V8 crashes when it runs out of
        // memory.
        let wrapper = template
            .new_instance(scope)
            .expect("an object of a host object template is always made");
        wrapper.set_aligned_pointer_in_internal_field(0, host.as_ptr().cast(), HOST_TAG);
        // SAFETY: the caller's. Only `wrapper`'s internal field points to
        // `host`.
        unsafe { adopt(scope, wrapper, host, ty.drop) };
        Value(wrapper.into())
    }

    /// A JavaScript function that calls `f` with the arguments it's called
    /// with, and returns what `f` returns, or throws what it throws, or an
    /// `Error` if it panics. It isn't a constructor: `new` throws. `f` is
    /// dropped once scripts can no longer reach the function and the garbage
    /// collector frees it, or with the runtime.
    ///
    /// `f` is `Fn`: a script can call the function again while it runs, so
    /// state that changes lives in a `Cell` or `RefCell`.
    pub fn function<F>(&mut self, f: F) -> Value<'s>
    where
        F: for<'a> Fn(&mut Scope<'a, '_>, &[Value<'a>]) -> Result<Value<'a>, Thrown<'a>> + 'static,
    {
        /// The `HostObjectData` of the function V8 called, and the arguments
        /// it called it with, for as long as `_cx`.
        ///
        /// # Safety
        ///
        /// `info` must be what V8 passed the function `_cx` is for, made by
        /// [`Scope::function_erased`].
        unsafe fn arguments<'s>(
            _cx: &mut Scope<'s, '_>,
            info: *const v8::FunctionCallbackInfo,
        ) -> (*const (), Vec<Value<'s>>) {
            // SAFETY: the caller's.
            let args =
                v8::FunctionCallbackArguments::from_function_callback_info(unsafe { &*info });
            let host = v8::Local::<v8::External>::try_from(args.data())
                .expect("a function's data is its `HostObjectData`")
                .value();
            let values = (0..args.length()).map(|i| Value(args.get(i))).collect();
            (host.cast_const().cast(), values)
        }

        /// Returns what a function returned to V8.
        ///
        /// # Safety
        ///
        /// `info` must be what V8 passed the function `cx` is for.
        unsafe fn return_call<'s>(
            cx: &mut Scope<'s, '_>,
            info: *const v8::FunctionCallbackInfo,
            result: Result<Value<'s>, Thrown<'s>>,
        ) {
            match result {
                // SAFETY: the caller's.
                Ok(value) => {
                    v8::ReturnValue::from_function_callback_info(unsafe { &*info }).set(value.0)
                }
                Err(thrown) => {
                    cx.0.throw_exception(thrown.0);
                }
            }
        }

        /// The function's callback. V8 calls it with its own arguments, which,
        /// as `F`, it reads and answers through a `Frame` and `Scope`.
        ///
        /// # Safety
        ///
        /// V8 calls it only for a function made by `function_erased`, with the
        /// `HostObjectData<F>` it was given as its data.
        unsafe extern "C" fn call<F>(info: *const v8::FunctionCallbackInfo)
        where
            F: for<'a> Fn(&mut Scope<'a, '_>, &[Value<'a>]) -> Result<Value<'a>, Thrown<'a>>
                + 'static,
        {
            let mut frame = pin!(unsafe { Frame::function(info) });
            let cx = frame.as_mut().scope();
            let (host, args) = unsafe { arguments(cx, info) };
            // SAFETY: the function, which is running, owns its
            // `HostObjectData<F>`.
            let f = unsafe { &(*host.cast::<HostObjectData<F>>()).data };
            let result = catch(cx, |cx| f(cx, &args));
            unsafe { return_call(cx, info, result) }
        }

        // SAFETY: `HostObjectData::into_raw` makes the `HostObjectData<F>`
        // that `call::<F>` reads and `drop_raw` drops.
        unsafe {
            self.function_erased(
                call::<F>,
                HostObjectData::<F>::drop_raw,
                HostObjectData::into_raw(f),
            )
        }
    }

    /// A JavaScript function whose callback is `call`, and whose Rust half
    /// is `host`, which `drop` drops.
    ///
    /// # Safety
    ///
    /// `host` must be a `HostObjectData` made by [`HostObjectData::into_raw`],
    /// which this takes, of what `call` reads and `drop` drops.
    unsafe fn function_erased(
        &mut self,
        call: v8::FunctionCallback,
        drop: unsafe fn(*mut ()),
        host: NonNull<()>,
    ) -> Value<'s> {
        let scope = &mut self.0;
        let data = v8::External::new(scope, host.as_ptr().cast());
        // A function without a prototype or properties only needs allocating,
        // which doesn't fail: V8 crashes when it runs out of memory.
        let function = v8::Function::builder_raw(call)
            .data(data.into())
            .constructor_behavior(v8::ConstructorBehavior::Throw)
            .build(scope)
            .expect("a function is always made");
        // SAFETY: the caller's. Only `function`'s data points to `host`.
        unsafe { adopt(scope, function.into(), host, drop) };
        Value(function.into())
    }
}

impl<'s> Value<'s> {
    /// The value if it's a host object of the type `T`, which it keeps for
    /// as long as the scope.
    pub fn as_host<T: HostObject>(self, cx: &mut Scope<'s, '_>) -> Option<&'s T> {
        /// The `HostObjectData` of `value`, if it's a host object of the
        /// type `type_id`.
        fn host_data(
            cx: &mut Scope,
            value: v8::Local<v8::Value>,
            type_id: TypeId,
        ) -> Option<NonNull<()>> {
            let scope = &cx.0;
            let templates = scope
                .get_slot::<HostTemplates>()
                .expect("the runtime keeps its host object templates");
            // A type without a template has no objects.
            let class = v8::Local::new(scope, templates.0.get(&type_id)?);
            if !class.has_instance(value) {
                return None;
            }
            let object = v8::Local::<v8::Object>::try_from(value).ok()?;
            // SAFETY: an object of a host object template has a pointer with
            // this tag in its internal field, or none, if a script made it.
            let host = unsafe { object.get_aligned_pointer_from_internal_field(0, HOST_TAG) };
            NonNull::new(host.cast_mut().cast())
        }

        let host = host_data(cx, self.0, TypeId::of::<T>())?;
        // SAFETY: `host` is the `HostObjectData<T>` of the object `self` is,
        // which the scope keeps.
        Some(unsafe { &(*host.as_ptr().cast::<HostObjectData<T>>()).data })
    }
}

/// Has `object` own `host`, its Rust half: writes into `host` a weak handle
/// to `object`, whose guaranteed finalizer drops `host` with `drop` once the
/// garbage collector has freed `object`, or when the runtime drops its
/// isolate.
///
/// # Safety
///
/// `host` must be a `HostObjectData` made by [`HostObjectData::into_raw`],
/// which this takes, that `drop` drops, and which only `object` reaches.
unsafe fn adopt(
    scope: &mut v8::PinScope,
    object: v8::Local<v8::Object>,
    host: NonNull<()>,
    drop: unsafe fn(*mut ()),
) {
    let weak = v8::Weak::with_guaranteed_finalizer(
        scope,
        object,
        Box::new(move || {
            // The Rust half's `Drop` runs under V8's garbage collector,
            // which a panic can't unwind into.
            let _ = panic::catch_unwind(AssertUnwindSafe(|| {
                // SAFETY: the finalizer runs once, after the object it was
                // made for, the only other way to the `HostObjectData`, is
                // gone. Its weak handle is written below.
                unsafe { drop(host.as_ptr()) }
            }));
        }),
    );
    // SAFETY: a `HostObjectData` starts with its weak handle, which
    // `HostObjectData::into_raw` leaves unwritten, and the finalizer can't
    // run while `object` is in this scope.
    unsafe {
        host.cast::<ManuallyDrop<v8::Weak<v8::Object>>>()
            .write(ManuallyDrop::new(weak))
    };
}

/// The scope of a call V8 makes to an interceptor or a function, which a
/// generic callback opens and closes through this, as it can't call V8
/// itself.
struct Frame {
    // Dropped in `Drop`.
    storage: ManuallyDrop<v8::ScopeStorage<v8::CallbackScope<'static>>>,
    /// The scope, once open: a pointer into `storage`, which is pinned.
    scope: Option<v8::PinnedRef<'static, v8::CallbackScope<'static>>>,
}

impl Frame {
    /// # Safety
    ///
    /// `info` must be what V8 passed the interceptor that's running,
    /// and the frame must be dropped before it returns.
    unsafe fn interceptor(info: *const v8::PropertyCallbackInfo<()>) -> Frame {
        // SAFETY: the caller's. The `'static` the scope takes from
        // `info` is the lifetime of its handles, which `scope` shortens
        // to the frame's.
        let storage = unsafe { v8::CallbackScope::new(&*info) };
        Frame {
            storage: ManuallyDrop::new(storage),
            scope: None,
        }
    }

    /// # Safety
    ///
    /// As for [`Frame::interceptor`], for the function that's running.
    unsafe fn function(info: *const v8::FunctionCallbackInfo) -> Frame {
        // SAFETY: as in `Frame::interceptor`.
        let storage = unsafe { v8::CallbackScope::new(&*info) };
        Frame {
            storage: ManuallyDrop::new(storage),
            scope: None,
        }
    }

    /// The callback's scope, opened the first time.
    fn scope<'a>(self: Pin<&'a mut Frame>) -> &'a mut Scope<'a, 'a> {
        // SAFETY: neither field is moved out of the pinned frame.
        let frame = unsafe { self.get_unchecked_mut() };
        let scope = frame.scope.get_or_insert_with(|| {
            // SAFETY: `storage` is pinned with the frame.
            let storage = unsafe { Pin::new_unchecked(&mut *frame.storage) };
            // SAFETY: the scope points into the pinned frame, and the
            // references to it this hands out last no longer than it.
            unsafe { mem::transmute(storage.init()) }
        });
        let scope = Scope::wrap(scope);
        // SAFETY: shortens the lifetimes of the scope and its handles
        // to the frame's borrow.
        unsafe { mem::transmute::<&mut Scope<'static, 'static>, &'a mut Scope<'a, 'a>>(scope) }
    }
}

impl Drop for Frame {
    fn drop(&mut self) {
        self.scope = None;
        // SAFETY: it's not used again.
        unsafe { ManuallyDrop::drop(&mut self.storage) };
    }
}

/// Runs `f`, a call to a host object or a function, and returns what it
/// returns, or an `Error` if it panics.
fn catch<'s, 'i, R>(
    cx: &mut Scope<'s, 'i>,
    f: impl FnOnce(&mut Scope<'s, 'i>) -> Result<R, Thrown<'s>>,
) -> Result<R, Thrown<'s>> {
    /// An `Error` for Rust code that panicked with `panic`.
    fn panic_error<'s>(cx: &mut Scope<'s, '_>, panic: Box<dyn Any + Send>) -> Thrown<'s> {
        let message = if let Some(message) = panic.downcast_ref::<&str>() {
            *message
        } else if let Some(message) = panic.downcast_ref::<String>() {
            message.as_str()
        } else {
            return cx.error("panicked");
        };
        cx.error(&format!("panicked: {message}"))
    }

    match panic::catch_unwind(AssertUnwindSafe(|| f(&mut *cx))) {
        Ok(result) => result,
        Err(panic) => Err(panic_error(cx, panic)),
    }
}

/// A runtime's host object templates, by their types, in a slot of its
/// isolate, where [`Scope::object`] reaches them.
#[derive(Default)]
pub(crate) struct HostTemplates(HashMap<TypeId, v8::Global<v8::FunctionTemplate>>);

/// The template of the host objects of the type `ty`, made the first time: a
/// class named for the type, whose objects have one internal field, which
/// points to an object's `HostObjectData`, and the type's interceptors.
fn template<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    ty: &HostType,
) -> v8::Local<'s, v8::FunctionTemplate> {
    /// The class's constructor, which a script reaches as `constructor`:
    /// only Rust makes host objects, as `new` would make one without its
    /// `HostObjectData`.
    fn illegal_constructor<'s>(
        scope: &mut v8::PinScope<'s, '_>,
        _: v8::FunctionCallbackArguments<'s>,
        _: v8::ReturnValue<'s, v8::Value>,
    ) {
        let error = Scope::wrap(scope).type_error("Illegal constructor");
        scope.throw_exception(error.0);
    }

    let templates = scope
        .get_slot::<HostTemplates>()
        .expect("the runtime keeps its host object templates");
    if let Some(template) = templates.0.get(&ty.type_id) {
        return v8::Local::new(scope, template);
    }
    let class = v8::FunctionTemplate::builder(illegal_constructor).build(scope);
    // The type's own name, without its path or generic arguments.
    let name = (ty.name)();
    let name = name.split('<').next().unwrap_or(name);
    let name = name.rsplit("::").next().unwrap_or(name);
    class.set_class_name(v8::String::new(scope, name).unwrap());
    let template = class.instance_template(scope);
    template.set_internal_field_count(1);
    template.set_named_property_handler(
        v8::NamedPropertyHandlerConfiguration::new()
            .getter_raw(ty.named_get)
            .setter_raw(ty.named_set)
            .enumerator_raw(ty.named_keys)
            .flags(v8::PropertyHandlerFlags::ONLY_INTERCEPT_STRINGS),
    );
    template.set_indexed_property_handler(
        v8::IndexedPropertyHandlerConfiguration::new()
            .getter_raw(ty.indexed_get)
            .setter_raw(ty.indexed_set)
            .enumerator_raw(ty.indexed_keys),
    );
    let global = v8::Global::new(scope, class);
    scope
        .get_slot_mut::<HostTemplates>()
        .expect("the runtime keeps its host object templates")
        .0
        .insert(ty.type_id, global);
    class
}

/// A type of host object, as this needs it: its interceptors, and how to
/// drop a `HostObjectData` of it.
struct HostType {
    type_id: TypeId,
    /// The type's name, as `std::any::type_name` gives it.
    name: fn() -> &'static str,
    named_get: v8::NamedPropertyGetterCallback,
    named_set: v8::NamedPropertySetterCallback,
    named_keys: v8::NamedPropertyEnumeratorCallback,
    indexed_get: v8::IndexedPropertyGetterCallback,
    indexed_set: v8::IndexedPropertySetterCallback,
    indexed_keys: v8::IndexedPropertyEnumeratorCallback,
    /// Drops a `HostObjectData`, and frees it.
    drop: unsafe fn(*mut ()),
}

impl HostType {
    fn of<T: HostObject>() -> &'static HostType {
        /// The name of a property an interceptor was called for, if it's a
        /// string. Symbols aren't intercepted (`ONLY_INTERCEPT_STRINGS`).
        ///
        /// # Safety
        ///
        /// `key` must be the key V8 passed the interceptor `cx` is for.
        unsafe fn property_name(cx: &mut Scope, key: v8::SealedLocal<v8::Name>) -> Option<String> {
            // SAFETY: the caller's.
            let key = unsafe { cx.0.unseal(key) };
            let key = v8::Local::<v8::String>::try_from(key).ok()?;
            Some(key.to_rust_string_lossy(&cx.0))
        }

        /// Returns what a getter got to V8.
        ///
        /// # Safety
        ///
        /// `info` must be what V8 passed the getter `cx` is for.
        unsafe fn return_get<'s>(
            cx: &mut Scope<'s, '_>,
            info: *const v8::PropertyCallbackInfo<v8::Value>,
            result: Result<Option<Value<'s>>, Thrown<'s>>,
        ) -> v8::Intercepted {
            match result {
                Ok(Some(value)) => {
                    // SAFETY: the caller's.
                    v8::ReturnValue::from_property_callback_info(unsafe { &*info }).set(value.0);
                    v8::Intercepted::kYes
                }
                Ok(None) => v8::Intercepted::kNo,
                Err(thrown) => {
                    cx.0.throw_exception(thrown.0);
                    v8::Intercepted::kYes
                }
            }
        }

        /// Returns what a setter did to V8.
        ///
        /// # Safety
        ///
        /// `info` must be what V8 passed the setter `cx` is for.
        unsafe fn return_set<'s>(
            cx: &mut Scope<'s, '_>,
            info: *const v8::PropertyCallbackInfo<v8::Boolean>,
            result: Result<bool, Thrown<'s>>,
        ) -> v8::Intercepted {
            match result {
                Ok(true) => {
                    // SAFETY: the caller's.
                    v8::ReturnValue::from_property_callback_info(unsafe { &*info }).set_bool(true);
                    v8::Intercepted::kYes
                }
                Ok(false) => v8::Intercepted::kNo,
                Err(thrown) => {
                    cx.0.throw_exception(thrown.0);
                    v8::Intercepted::kYes
                }
            }
        }

        /// Returns the keys an enumerator got to V8: those that are array
        /// indices if `indices`, else the others.
        ///
        /// # Safety
        ///
        /// `info` must be what V8 passed the enumerator `cx` is for.
        unsafe fn return_keys<'s>(
            cx: &mut Scope<'s, '_>,
            info: *const v8::PropertyCallbackInfo<v8::Array>,
            result: Result<Vec<String>, Thrown<'s>>,
            indices: bool,
        ) {
            /// Whether `key` is an array index, which V8 asks the indexed
            /// interceptors for, rather than the named ones.
            fn array_index(key: &str) -> Option<u32> {
                let index: u32 = key.parse().ok()?;
                (index != u32::MAX && index.to_string() == key).then_some(index)
            }

            let keys = match result {
                Ok(keys) => keys,
                Err(thrown) => {
                    cx.0.throw_exception(thrown.0);
                    return;
                }
            };
            let scope = &cx.0;
            let keys: Vec<v8::Local<v8::Value>> = keys
                .iter()
                .filter_map(|key| match (indices, array_index(key)) {
                    (true, Some(index)) => {
                        Some(v8::Integer::new_from_unsigned(scope, index).into())
                    }
                    (false, None) => v8::String::new(scope, key).map(Into::into),
                    _ => None,
                })
                .collect();
            // SAFETY: the caller's.
            v8::ReturnValue::from_property_callback_info(unsafe { &*info })
                .set(v8::Array::new_with_elements(scope, &keys));
        }

        /// The host object of the type `T` an interceptor was called for.
        ///
        /// # Safety
        ///
        /// `info` must be what V8 passed an interceptor of `T`'s template
        /// that's running. The object lives while it runs.
        unsafe fn object_of<'a, T: HostObject, I>(
            info: *const v8::PropertyCallbackInfo<I>,
        ) -> &'a T {
            /// The `HostObjectData` of the object an interceptor was called
            /// for.
            ///
            /// # Safety
            ///
            /// `info` must be what V8 passed an interceptor of a host object
            /// template that's running.
            unsafe fn holder(info: *const v8::PropertyCallbackInfo<()>) -> *const () {
                unsafe extern "C" {
                    /// rusty_v8's binding of V8's
                    /// `PropertyCallbackInfo::Holder`, in the V8 library this
                    /// crate links. rusty_v8 offers it only through
                    /// `PropertyCallbackArguments`, which only its own wrappers
                    /// of Rust callbacks can make.
                    fn v8__PropertyCallbackInfo__Holder(
                        info: *const v8::PropertyCallbackInfo<()>,
                    ) -> *const v8::Object;
                }

                // SAFETY: the caller's. The holder is a host object, whose
                // internal field holds a pointer with this tag.
                unsafe {
                    (*v8__PropertyCallbackInfo__Holder(info))
                        .get_aligned_pointer_from_internal_field(0, HOST_TAG)
                        .cast()
                }
            }

            // SAFETY: the caller's.
            unsafe { &(*holder(info.cast()).cast::<HostObjectData<T>>()).data }
        }

        // The interceptors of `T`'s template. V8 calls them with its own
        // arguments, which, as `T`'s methods, they read and answer through a
        // `Frame` and `Scope`.
        //
        // SAFETY: V8 calls them only as the interceptors of `T`'s template,
        // which `template` registers them as.
        unsafe extern "C" fn named_get<T: HostObject>(
            key: v8::SealedLocal<v8::Name>,
            info: *const v8::PropertyCallbackInfo<v8::Value>,
        ) -> v8::Intercepted {
            let mut frame = pin!(unsafe { Frame::interceptor(info.cast()) });
            let cx = frame.as_mut().scope();
            let Some(name) = (unsafe { property_name(cx, key) }) else {
                return v8::Intercepted::kNo;
            };
            let object = unsafe { object_of::<T, _>(info) };
            let result = catch(cx, |cx| object.get(cx, Key::Name(&name)));
            unsafe { return_get(cx, info, result) }
        }

        unsafe extern "C" fn indexed_get<T: HostObject>(
            index: u32,
            info: *const v8::PropertyCallbackInfo<v8::Value>,
        ) -> v8::Intercepted {
            let mut frame = pin!(unsafe { Frame::interceptor(info.cast()) });
            let cx = frame.as_mut().scope();
            let object = unsafe { object_of::<T, _>(info) };
            let result = catch(cx, |cx| object.get(cx, Key::Index(index)));
            unsafe { return_get(cx, info, result) }
        }

        unsafe extern "C" fn named_set<T: HostObject>(
            key: v8::SealedLocal<v8::Name>,
            value: v8::SealedLocal<v8::Value>,
            info: *const v8::PropertyCallbackInfo<v8::Boolean>,
        ) -> v8::Intercepted {
            let mut frame = pin!(unsafe { Frame::interceptor(info.cast()) });
            let cx = frame.as_mut().scope();
            let Some(name) = (unsafe { property_name(cx, key) }) else {
                return v8::Intercepted::kNo;
            };
            // SAFETY: V8 passed `value` to this setter.
            let value = Value(unsafe { cx.0.unseal(value) });
            let object = unsafe { object_of::<T, _>(info) };
            let result = catch(cx, |cx| object.set(cx, Key::Name(&name), value));
            unsafe { return_set(cx, info, result) }
        }

        unsafe extern "C" fn indexed_set<T: HostObject>(
            index: u32,
            value: v8::SealedLocal<v8::Value>,
            info: *const v8::PropertyCallbackInfo<v8::Boolean>,
        ) -> v8::Intercepted {
            let mut frame = pin!(unsafe { Frame::interceptor(info.cast()) });
            let cx = frame.as_mut().scope();
            // SAFETY: V8 passed `value` to this setter.
            let value = Value(unsafe { cx.0.unseal(value) });
            let object = unsafe { object_of::<T, _>(info) };
            let result = catch(cx, |cx| object.set(cx, Key::Index(index), value));
            unsafe { return_set(cx, info, result) }
        }

        unsafe extern "C" fn named_keys<T: HostObject>(
            info: *const v8::PropertyCallbackInfo<v8::Array>,
        ) {
            let mut frame = pin!(unsafe { Frame::interceptor(info.cast()) });
            let cx = frame.as_mut().scope();
            let object = unsafe { object_of::<T, _>(info) };
            let result = catch(cx, |cx| object.keys(cx));
            unsafe { return_keys(cx, info, result, false) }
        }

        unsafe extern "C" fn indexed_keys<T: HostObject>(
            info: *const v8::PropertyCallbackInfo<v8::Array>,
        ) {
            let mut frame = pin!(unsafe { Frame::interceptor(info.cast()) });
            let cx = frame.as_mut().scope();
            let object = unsafe { object_of::<T, _>(info) };
            let result = catch(cx, |cx| object.keys(cx));
            unsafe { return_keys(cx, info, result, true) }
        }
        const {
            &HostType {
                type_id: TypeId::of::<T>(),
                name: std::any::type_name::<T>,
                named_get: named_get::<T>,
                named_set: named_set::<T>,
                named_keys: named_keys::<T>,
                indexed_get: indexed_get::<T>,
                indexed_set: indexed_set::<T>,
                indexed_keys: indexed_keys::<T>,
                drop: HostObjectData::<T>::drop_raw,
            }
        }
    }
}

/// The Rust half of a host object, or of a function made of a closure. It
/// starts with its weak handle, where the code here that doesn't know `T`
/// finds it.
#[repr(C)]
struct HostObjectData<T> {
    weak: ManuallyDrop<v8::Weak<v8::Object>>,
    data: T,
}

impl<T> Drop for HostObjectData<T> {
    fn drop(&mut self) {
        // SAFETY: it's not used again.
        unsafe { drop_weak(&mut self.weak) };
    }
}

/// Drops a host object's weak handle. `v8::Weak`'s `Drop` calls V8, so it's
/// compiled here, rather than in `HostObjectData<T>`'s, which is compiled where
/// `T` is.
///
/// # Safety
///
/// `weak` mustn't be used again.
unsafe fn drop_weak(weak: &mut ManuallyDrop<v8::Weak<v8::Object>>) {
    // SAFETY: the caller's.
    unsafe { ManuallyDrop::drop(weak) };
}

impl<T> HostObjectData<T> {
    /// A `HostObjectData` of `object`, made by `Box`, but for its weak
    /// handle, which [`adopt`] writes.
    fn into_raw(object: T) -> NonNull<()> {
        let host =
            Box::into_raw(Box::<HostObjectData<T>>::new_uninit()).cast::<HostObjectData<T>>();
        // SAFETY: `host` is allocated for a `HostObjectData<T>`.
        unsafe { (&raw mut (*host).data).write(object) };
        // SAFETY: `Box` doesn't make null pointers.
        unsafe { NonNull::new_unchecked(host) }.cast()
    }

    /// Drops a `HostObjectData`, and frees it.
    ///
    /// # Safety
    ///
    /// `host` must point to a `HostObjectData<T>` made by
    /// [`HostObjectData::into_raw`], whose weak handle is written, and which
    /// nothing uses again.
    unsafe fn drop_raw(host: *mut ()) {
        // SAFETY: the caller's.
        mem::drop(unsafe { Box::from_raw(host.cast::<HostObjectData<T>>()) });
    }
}
