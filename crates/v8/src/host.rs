//! Host objects: JavaScript objects whose properties are Rust's; and
//! JavaScript functions made of Rust closures.
//!
//! Each type of host object has a template of its own, made with its first
//! object: a class named for the type, whose interceptors are generic
//! functions here, for the type: V8 calls them for the type's objects, and they call the
//! type's [`HostObject`] methods. Being generic, they're compiled where the
//! type is, so they reach V8 only through functions compiled here: a `Frame`
//! opens and closes the callback's scope, and the functions beside them read
//! V8's arguments and return to it.
//!
//! A function made of a closure works the same way, with one callback,
//! generic over the closure's type, for each type of closure.
//!
//! A host object's Rust value lives in a [`HostCell`], an object in V8's C++
//! heap (cppgc) that the JavaScript object wraps (`v8::Object::wrap`): the
//! garbage collector keeps the cell while it keeps the object, and drops it,
//! and so the value, when it sweeps them. A function's closure lives in a cell
//! the same way, which an object made for it wraps, as the function's data.

use std::any::{Any, TypeId};
use std::collections::HashMap;
use std::ffi::CStr;
use std::mem::{self, ManuallyDrop};
use std::panic::{self, AssertUnwindSafe};
use std::pin::{Pin, pin};
use std::ptr::NonNull;

use crate::{Scope, Thrown, Value};

/// The tag the objects here wrap their cells with.
const CELL_TAG: u16 = 1;

/// A JavaScript object whose properties are Rust's: a script that reads,
/// writes or lists them calls these methods. Each method can leave the
/// request to the object's ordinary properties and its prototype, as if it
/// weren't a host object, such as for `toString`.
///
/// The object is made with [`Scope::object`], and dropped once scripts can no
/// longer reach it and the garbage collector frees it, or with its runtime.
/// The collector frees host objects only in the collections that mark the
/// whole heap, which V8 runs as the heap grows, and in
/// [`Runtime::collect_garbage`](crate::Runtime::collect_garbage); and it drops
/// them as it sweeps, which can be inside any call to this crate that has V8
/// allocate, so their `Drop` can't count on running at a quiet point.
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
        // SAFETY: the cell holds a `T`, the type of `T`'s `HostType`.
        unsafe { self.object_erased(HostType::of::<T>(), HostCell::new(object)) }
    }

    /// A host object of the type `ty`, whose Rust half is `cell`.
    ///
    /// # Safety
    ///
    /// `cell` must hold a value of `ty`'s type, which the type's interceptors
    /// read it as.
    unsafe fn object_erased(&mut self, ty: &'static HostType, cell: HostCell) -> Value<'s> {
        let scope = &mut self.0;
        let template = template(scope, ty).instance_template(scope);
        // Neither a host object template nor its class's constructor has
        // properties or a prototype template to make, so making an object of
        // it only allocates, which doesn't fail: V8 crashes when it runs out of
        // memory.
        let wrapper = template.new_instance(scope).unwrap();
        cell.place_inside(scope, wrapper);
        Value(wrapper.into())
    }

    /// A JavaScript function that calls `f` with the arguments it's called
    /// with, and returns what `f` returns, or throws what it throws, or an
    /// `Error` if it panics. It isn't a constructor: `new` throws. `f` is
    /// dropped once scripts can no longer reach the function and the garbage
    /// collector frees it, as a [`HostObject`] is, or with the runtime.
    ///
    /// `f` is `Fn`: a script can call the function again while it runs, so
    /// state that changes lives in a `Cell` or `RefCell`.
    pub fn function<F>(&mut self, f: F) -> Value<'s>
    where
        F: for<'a> Fn(&mut Scope<'a, '_>, &[Value<'a>]) -> Result<Value<'a>, Thrown<'a>> + 'static,
    {
        /// The closure of the function V8 called, and the arguments it
        /// called it with, for as long as `cx`.
        ///
        /// # Safety
        ///
        /// `info` must be what V8 passed the function `cx` is for, made by
        /// [`Scope::function_erased`].
        unsafe fn arguments<'s>(
            cx: &mut Scope<'s, '_>,
            info: *const v8::FunctionCallbackInfo,
        ) -> (NonNull<()>, Vec<Value<'s>>) {
            // SAFETY: the caller's.
            let args =
                v8::FunctionCallbackArguments::from_function_callback_info(unsafe { &*info });
            // The function's data, which wraps the closure's cell.
            let data = v8::Local::<v8::Object>::try_from(args.data()).unwrap();
            // SAFETY: the function's data, an API wrapper made by
            // `function_erased`, lives while the function runs.
            let cell = unsafe { HostCell::unwrapping(&mut cx.0, data) }.unwrap();
            let values = (0..args.length()).map(|i| Value(args.get(i))).collect();
            (cell.value, values)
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
        /// V8 calls it only for a function made by `function_erased`, with a
        /// cell of an `F`.
        unsafe extern "C" fn call<F>(info: *const v8::FunctionCallbackInfo)
        where
            F: for<'a> Fn(&mut Scope<'a, '_>, &[Value<'a>]) -> Result<Value<'a>, Thrown<'a>>
                + 'static,
        {
            let mut frame = pin!(unsafe { Frame::function(info) });
            let cx = frame.as_mut().scope();
            let (f, args) = unsafe { arguments(cx, info) };
            // SAFETY: the function, which is running, keeps its cell, of an
            // `F`.
            let f = unsafe { f.cast::<F>().as_ref() };
            let result = catch(cx, |cx| f(cx, &args));
            unsafe { return_call(cx, info, result) }
        }

        // SAFETY: the cell holds an `F`, which `call::<F>` reads it as.
        unsafe { self.function_erased(call::<F>, HostCell::new(f)) }
    }

    /// A JavaScript function whose callback is `call`, and whose Rust half
    /// is `cell`, which an object made for it wraps, as its data: V8 wraps
    /// only objects, of templates, but a function keeps its data.
    ///
    /// # Safety
    ///
    /// `cell` must hold what `call` reads it as.
    unsafe fn function_erased(&mut self, call: v8::FunctionCallback, cell: HostCell) -> Value<'s> {
        let scope = &mut self.0;
        let templates = scope.get_slot::<HostTemplates>().unwrap();
        let template = match &templates.data {
            Some(template) => v8::Local::new(scope, template),
            None => {
                // Of a class, as V8 wraps only its objects.
                let class = v8::FunctionTemplate::builder(illegal_constructor).build(scope);
                let template = class.instance_template(scope);
                let global = v8::Global::new(scope, template);
                scope.get_slot_mut::<HostTemplates>().unwrap().data = Some(global);
                template
            }
        };
        // A template without properties only needs allocating, as does a
        // function without a prototype or properties, which doesn't fail: V8
        // crashes when it runs out of memory.
        let data = template.new_instance(scope).unwrap();
        cell.place_inside(scope, data);
        let function = v8::Function::builder_raw(call)
            .data(data.into())
            .constructor_behavior(v8::ConstructorBehavior::Throw)
            .build(scope)
            .unwrap();
        Value(function.into())
    }
}

impl<'s> Value<'s> {
    /// The value if it's a host object of the type `T`, which it keeps for
    /// as long as the scope.
    pub fn as_host<T: HostObject>(self, cx: &mut Scope<'s, '_>) -> Option<&'s T> {
        /// The value of `value`'s cell, if it's a host object of the type
        /// `type_id`, as its cell tells.
        fn host_value(
            cx: &mut Scope,
            value: v8::Local<v8::Value>,
            type_id: TypeId,
        ) -> Option<NonNull<()>> {
            let object = v8::Local::<v8::Object>::try_from(value).ok()?;
            if !object.is_api_wrapper() {
                return None;
            }
            // SAFETY: `object` is an API wrapper, and the cell is only read
            // here, while `object` is in the scope.
            let cell = unsafe { HostCell::unwrapping(&mut cx.0, object) }?;
            (cell.type_id == type_id).then_some(cell.value)
        }

        let value = host_value(cx, self.0, TypeId::of::<T>())?;
        // SAFETY: `value` is a `T`, in the cell of the object `self` is, which
        // the scope keeps.
        Some(unsafe { value.cast::<T>().as_ref() })
    }
}

/// The Rust half of a host object or of a function, in V8's C++ heap: its
/// value, boxed, which it drops when the garbage collector sweeps it.
///
/// It holds nothing the garbage collector traces: a value can't hold
/// JavaScript values, as none of V8's types are in this crate's API.
///
/// The collector frees cells only in collections that mark the whole heap:
/// young-generation ones free the JavaScript objects that wrap them, but not
/// the cells. It sweeps them at the end of a collection, in a task
/// ([`Runtime::run_tasks`](crate::Runtime::run_tasks)), or when V8
/// allocates, which can be inside a call to this crate, with other Rust code
/// running; but always on the runtime's thread, as cppgc defers destructors
/// to the heap's own thread.
struct HostCell {
    value: NonNull<()>,
    /// The value's type.
    type_id: TypeId,
    /// Drops the value, and frees its box.
    drop: unsafe fn(*mut ()),
}

impl HostCell {
    fn new<T: 'static>(value: T) -> HostCell {
        /// # Safety
        ///
        /// `value` must be the box of a `T` a `HostCell` made, which nothing
        /// uses again.
        unsafe fn drop_box<T>(value: *mut ()) {
            // SAFETY: the caller's.
            mem::drop(unsafe { Box::from_raw(value.cast::<T>()) });
        }

        HostCell {
            value: NonNull::from(Box::leak(Box::new(value))).cast(),
            type_id: TypeId::of::<T>(),
            drop: drop_box::<T>,
        }
    }

    /// Has `wrapper`, made of a template, wrap `self`, which the garbage collector
    /// keeps for as long as it keeps `wrapper`.
    fn place_inside(self, scope: &mut v8::PinScope, wrapper: v8::Local<v8::Object>) {
        // Only objects of templates' classes, which V8 calls API wrappers, can
        // wrap a cell: V8 would take another object's, but not keep the cell.
        debug_assert!(wrapper.is_api_wrapper());
        // V8 gives each isolate a C++ heap of its own.
        let heap = scope.get_cpp_heap().unwrap();
        // SAFETY: the cell's pointer stays on the stack, where the collector
        // finds it, until `object` wraps it.
        let cell = unsafe { v8::cppgc::make_garbage_collected(heap, self) };
        // SAFETY: only `HostCell`s are wrapped with this tag.
        unsafe { v8::Object::wrap::<CELL_TAG, HostCell>(scope, wrapper, &cell) };
    }

    /// The cell `object` wraps, if it's a host object, or a function's data.
    ///
    /// # Safety
    ///
    /// `object` must be an API wrapper (`v8::Object::is_api_wrapper`), as V8
    /// reads the cell's slot of any object as if it were one. The cell is the
    /// collector's: `object` must outlive the reference, which keeps it.
    unsafe fn unwrapping<'a>(
        scope: &mut v8::PinScope,
        object: v8::Local<v8::Object>,
    ) -> Option<&'a Self> {
        // SAFETY: only `HostCell`s are wrapped with this tag.
        let cell = unsafe { v8::Object::unwrap::<CELL_TAG, HostCell>(scope, object) }?;
        // SAFETY: the caller's.
        Some(unsafe { &*(cell.as_ref() as *const HostCell) })
    }
}

impl Drop for HostCell {
    fn drop(&mut self) {
        // The value's `Drop` runs under V8's garbage collector, which calls
        // this from C++, where a panic can't unwind.
        let _ = panic::catch_unwind(AssertUnwindSafe(|| {
            // SAFETY: a cell is dropped once, and nothing reaches its value
            // after: the object that wrapped it is gone.
            unsafe { (self.drop)(self.value.as_ptr()) }
        }));
    }
}

// SAFETY: a cell holds no pointers the collector traces.
unsafe impl v8::cppgc::GarbageCollected for HostCell {
    fn trace(&self, _: &mut v8::cppgc::Visitor) {}

    fn get_name(&self) -> &'static CStr {
        c"dust_v8::HostCell"
    }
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

/// A runtime's templates, in a slot of its isolate, where [`Scope::object`]
/// and [`Scope::function`] reach them, each made the first time.
#[derive(Default)]
pub(crate) struct HostTemplates {
    /// Host objects', by their types.
    types: HashMap<TypeId, v8::Global<v8::FunctionTemplate>>,
    /// Functions' data's, objects that only wrap the functions' cells.
    data: Option<v8::Global<v8::ObjectTemplate>>,
}

/// The template of the host objects of the type `ty`, made the first time: a
/// class named for the type, with the type's interceptors.
fn template<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    ty: &HostType,
) -> v8::Local<'s, v8::FunctionTemplate> {
    let templates = scope.get_slot::<HostTemplates>().unwrap();
    if let Some(template) = templates.types.get(&ty.type_id) {
        return v8::Local::new(scope, template);
    }
    let class = v8::FunctionTemplate::builder(illegal_constructor).build(scope);
    // The type's own name, without its path or generic arguments.
    let name = (ty.name)();
    let name = name.split('<').next().unwrap_or(name);
    let name = name.rsplit("::").next().unwrap_or(name);
    class.set_class_name(v8::String::new(scope, name).unwrap());
    let template = class.instance_template(scope);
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
        .unwrap()
        .types
        .insert(ty.type_id, global);
    class
}

/// The constructor of the classes here, which a script reaches as a host
/// object's `constructor`: only Rust makes their objects, as `new` would make
/// one without its cell.
fn illegal_constructor<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    _: v8::FunctionCallbackArguments<'s>,
    _: v8::ReturnValue<'s, v8::Value>,
) {
    let error = Scope::wrap(scope).type_error("Illegal constructor");
    scope.throw_exception(error.0);
}

/// A type of host object, as this needs it: its interceptors.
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
        /// that's running, for `cx`. The object lives while it runs.
        unsafe fn object_of<'a, T: HostObject, I>(
            cx: &mut Scope,
            info: *const v8::PropertyCallbackInfo<I>,
        ) -> &'a T {
            /// The value of the cell of the object an interceptor was called
            /// for.
            ///
            /// # Safety
            ///
            /// `info` must be what V8 passed an interceptor of a host object
            /// template that's running, for `cx`.
            unsafe fn holder(
                cx: &mut Scope,
                info: *const v8::PropertyCallbackInfo<()>,
            ) -> NonNull<()> {
                unsafe extern "C" {
                    /// rusty_v8's binding of V8's
                    /// `PropertyCallbackInfo::Holder`, in the V8 library this
                    /// crate links. rusty_v8 offers it only through
                    /// `PropertyCallbackArguments`, which only its own wrappers
                    /// of Rust callbacks can make.
                    fn v8__PropertyCallbackInfo__Holder(
                        info: *const v8::PropertyCallbackInfo<()>,
                    ) -> v8::Local<'static, v8::Object>;
                }

                // SAFETY: the caller's. A `Local` is the pointer to its handle
                // that the binding returns (`#[repr(C)]`), here for as long as
                // the interceptor runs.
                let holder = unsafe { v8__PropertyCallbackInfo__Holder(info) };
                // SAFETY: the holder, an API wrapper of a host object
                // template, lives while the interceptor runs, which `holder`
                // is for.
                let cell = unsafe { HostCell::unwrapping(&mut cx.0, holder) };
                cell.expect("a host object wraps a cell").value
            }

            // SAFETY: the caller's: `T`'s objects' cells hold `T`s.
            unsafe { holder(cx, info.cast()).cast::<T>().as_ref() }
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
            let object = unsafe { object_of::<T, _>(cx, info) };
            let result = catch(cx, |cx| object.get(cx, Key::Name(&name)));
            unsafe { return_get(cx, info, result) }
        }

        unsafe extern "C" fn indexed_get<T: HostObject>(
            index: u32,
            info: *const v8::PropertyCallbackInfo<v8::Value>,
        ) -> v8::Intercepted {
            let mut frame = pin!(unsafe { Frame::interceptor(info.cast()) });
            let cx = frame.as_mut().scope();
            let object = unsafe { object_of::<T, _>(cx, info) };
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
            let object = unsafe { object_of::<T, _>(cx, info) };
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
            let object = unsafe { object_of::<T, _>(cx, info) };
            let result = catch(cx, |cx| object.set(cx, Key::Index(index), value));
            unsafe { return_set(cx, info, result) }
        }

        unsafe extern "C" fn named_keys<T: HostObject>(
            info: *const v8::PropertyCallbackInfo<v8::Array>,
        ) {
            let mut frame = pin!(unsafe { Frame::interceptor(info.cast()) });
            let cx = frame.as_mut().scope();
            let object = unsafe { object_of::<T, _>(cx, info) };
            let result = catch(cx, |cx| object.keys(cx));
            unsafe { return_keys(cx, info, result, false) }
        }

        unsafe extern "C" fn indexed_keys<T: HostObject>(
            info: *const v8::PropertyCallbackInfo<v8::Array>,
        ) {
            let mut frame = pin!(unsafe { Frame::interceptor(info.cast()) });
            let cx = frame.as_mut().scope();
            let object = unsafe { object_of::<T, _>(cx, info) };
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
            }
        }
    }
}
