//! [`JSWrappedObject`]: where host objects' values and closures live.

use std::any::TypeId;
use std::ffi::CStr;
use std::mem::{self, ManuallyDrop};
use std::panic::{self, AssertUnwindSafe};
use std::ptr::NonNull;

use super::{RuntimeHandles, illegal_constructor};

/// The tag of the pointer to a [`JSWrappedObject`] in its wrapper.
const WRAPPABLE_TAG: u16 = 1;

/// The C++ object that a host object (or a function's data object) wraps: a
/// garbage-collected object in V8's C++ heap (cppgc), which holds a Rust
/// value and drops it when the garbage collector sweeps it.
///
/// It holds no pointers that the collector traces: a Rust value can't hold
/// JavaScript values, as none of V8's types are in this crate's API.
///
/// The collector frees wrappables only in major collections: minor
/// collections free their wrappers but not the wrappables. It sweeps them at
/// the end of a collection, in a task
/// ([`Runtime::run_tasks`](crate::Runtime::run_tasks)), or when V8 allocates,
/// which can be during a call to this crate, with other Rust code on the
/// stack. It always runs destructors on the runtime's thread.
///
/// Every wrappable is aligned to 16 bytes, the most cppgc allows, so that its
/// first field, the value's type, is at the same offset in its allocation
/// whatever the value's type: rusty_v8 puts the object after a header of its
/// own, at the offset its alignment gives. That lets
/// [`try_unwrap`](JSWrappedObject::try_unwrap) read the type from any
/// wrappable.
#[repr(C, align(16))]
pub(super) struct JSWrappedObject<T> {
    type_id: TypeId,
    // Dropped in `Drop`.
    value: ManuallyDrop<T>,
}

impl<T: 'static> JSWrappedObject<T> {
    /// Has `wrapper`, an object of a template, wrap `value`, which the garbage
    /// collector then keeps alive for as long as `wrapper`.
    pub(super) fn wrap(scope: &mut v8::PinScope, wrapper: v8::Local<v8::Object>, value: T) {
        const {
            assert!(
                mem::align_of::<Self>() == 16,
                "a host object's or a closure's alignment is at most 16 bytes",
            )
        };
        // Only objects of templates, which V8 calls API wrappers, can wrap:
        // V8 accepts another object, but doesn't keep the wrappable alive.
        debug_assert!(wrapper.is_api_wrapper());
        let wrappable = JSWrappedObject {
            type_id: TypeId::of::<T>(),
            value: ManuallyDrop::new(value),
        };
        // V8 gives each isolate a C++ heap of its own.
        let heap = scope.get_cpp_heap().unwrap();
        // SAFETY: the wrappable's pointer stays on the stack, which the
        // collector scans, until `wrapper` wraps it.
        let wrappable = unsafe { v8::cppgc::make_garbage_collected(heap, wrappable) };
        // SAFETY: only `JSWrappedObject`s are wrapped with this tag.
        unsafe { v8::Object::wrap::<WRAPPABLE_TAG, Self>(scope, wrapper, &wrappable) };
    }

    /// The value `object` wraps.
    ///
    /// # Safety
    ///
    /// `object` must wrap a `JSWrappedObject<T>`, which it keeps alive for
    /// `'a`.
    pub(super) unsafe fn unwrap<'a>(
        isolate: &mut v8::Isolate,
        object: v8::Local<v8::Object>,
    ) -> &'a T {
        // SAFETY: the caller's.
        let wrappable = unsafe { v8::Object::unwrap::<WRAPPABLE_TAG, Self>(isolate, object) };
        let wrappable = wrappable.expect("a host object or a data object wraps a wrappable");
        // SAFETY: the caller's.
        unsafe { &(*(wrappable.as_ref() as *const Self)).value }
    }

    /// The value `object` wraps, if it's a `T`.
    ///
    /// # Safety
    ///
    /// `object` must be an API wrapper (`v8::Object::is_api_wrapper`), as V8
    /// reads the wrappable's slot of any object as if it were one, and must
    /// keep what it wraps alive for `'a`.
    pub(super) unsafe fn try_unwrap<'a>(
        isolate: &mut v8::Isolate,
        object: v8::Local<v8::Object>,
    ) -> Option<&'a T> {
        // SAFETY: the caller's; and any wrappable can be read as a
        // `JSWrappedObject<()>` to read its type, which is at the same offset
        // whatever the value's type.
        let wrappable =
            unsafe { v8::Object::unwrap::<WRAPPABLE_TAG, JSWrappedObject<()>>(isolate, object)? };
        // SAFETY: as above.
        let wrappable = unsafe { wrappable.as_ref() } as *const JSWrappedObject<()>;
        // SAFETY: as above.
        if unsafe { (*wrappable).type_id } != TypeId::of::<T>() {
            return None;
        }
        // SAFETY: it's a `JSWrappedObject<T>`, which the caller keeps alive.
        Some(unsafe { &(*(wrappable as *const Self)).value })
    }

    /// Whether a closure of the type `T` needs no storage: it captures
    /// nothing (it's zero-sized) and has nothing to drop. Such a closure isn't
    /// stored: its callbacks make a `&T` from a dangling pointer, which is
    /// valid for a zero-sized type, and its function has no data.
    pub(super) const fn needs_no_storage() -> bool {
        mem::size_of::<T>() == 0 && !mem::needs_drop::<T>()
    }

    /// An object made to wrap `closure`, as a function's or a member's data,
    /// unless the closure [needs no storage](Self::needs_no_storage).
    pub(super) fn data<'s>(
        scope: &mut v8::PinScope<'s, '_>,
        closure: T,
    ) -> Option<v8::Local<'s, v8::Object>> {
        if Self::needs_no_storage() {
            return None;
        }
        Some(Self::object(scope, closure))
    }

    /// An object made to wrap `value`.
    pub(super) fn object<'s>(
        scope: &mut v8::PinScope<'s, '_>,
        value: T,
    ) -> v8::Local<'s, v8::Object> {
        let handles = scope.get_slot::<RuntimeHandles>().unwrap();
        let template = match &handles.data_template {
            Some(template) => v8::Local::new(scope, template),
            None => {
                // Of a class, as only objects of templates can be wrappers.
                let class = v8::FunctionTemplate::builder(illegal_constructor).build(scope);
                let template = class.instance_template(scope);
                let global = v8::Global::new(scope, template);
                scope
                    .get_slot_mut::<RuntimeHandles>()
                    .unwrap()
                    .data_template = Some(global);
                template
            }
        };
        // Making an object of a template without properties only allocates,
        // which doesn't fail: V8 aborts when it runs out of memory.
        let object = template.new_instance(scope).unwrap();
        Self::wrap(scope, object, value);
        object
    }

    /// A function's or a member's closure, from its data: made from a
    /// dangling pointer if it [needs no storage](Self::needs_no_storage), or
    /// else read from the wrappable that the data wraps.
    ///
    /// # Safety
    ///
    /// Unless `T` needs no storage, `data` must wrap a `JSWrappedObject<T>`,
    /// which it keeps alive for `'a`.
    pub(super) unsafe fn closure<'a>(
        isolate: &mut v8::Isolate,
        data: v8::Local<v8::Value>,
    ) -> &'a T {
        if Self::needs_no_storage() {
            // SAFETY: a `T` takes no memory, and there are no others.
            return unsafe { NonNull::<T>::dangling().as_ref() };
        }
        let data = v8::Local::<v8::Object>::try_from(data).expect("the data is an object");
        // SAFETY: the caller's.
        unsafe { Self::unwrap(isolate, data) }
    }
}

impl<T> Drop for JSWrappedObject<T> {
    fn drop(&mut self) {
        // The value's `Drop` runs during garbage collection, which calls this
        // from C++, where a panic can't unwind.
        let _ = panic::catch_unwind(AssertUnwindSafe(|| {
            // SAFETY: a wrappable is dropped once, and nothing uses its value
            // after: its wrapper is gone.
            unsafe { ManuallyDrop::drop(&mut self.value) }
        }));
    }
}

// SAFETY: a wrappable holds no pointers the collector traces.
unsafe impl<T> v8::cppgc::GarbageCollected for JSWrappedObject<T> {
    fn trace(&self, _: &mut v8::cppgc::Visitor) {}

    fn get_name(&self) -> &'static CStr {
        c"dust_v8::JSWrappedObject"
    }
}
