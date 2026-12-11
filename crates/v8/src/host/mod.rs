//! Host objects: JavaScript objects whose properties are implemented in Rust;
//! and JavaScript functions made from Rust closures ([`Scope::function`]).
//!
//! A host object is an object of a [`Class`] that Rust makes at runtime for
//! one type of Rust value ([`Scope::class`]), with the accessors and methods
//! it declares ([`Members`]). Members whose arguments and results are
//! primitives are typed ([`fast`]): V8 calls them from optimized code as fast
//! API calls. A type that implements [`HostInterceptor`] can also intercept
//! other properties ([`Scope::class_with_interceptors`]).
//!
//! V8 calls each member, interceptor and function through a callback that is
//! generic over the Rust type or closure it calls. rusty_v8 wraps the callback
//! (`v8::MapFnTo`) to open its scope; the callback reads V8's arguments, calls
//! the Rust code, and sets the return value.
//!
//! A host object's Rust value lives in a [`JSWrappedObject`]: an object in
//! V8's garbage-collected C++ heap, which the JavaScript object wraps. The
//! garbage collector keeps it alive while the JavaScript object is, and drops
//! the value when it frees both. A function's or a member's closure lives in
//! one the same way, wrapped by an object made to be the function's data,
//! unless the closure [needs no storage](JSWrappedObject::needs_no_storage).

mod error;
mod fast;
mod function;
mod interceptor;
mod members;
mod wrap;

use std::any::TypeId;
use std::panic::{self, AssertUnwindSafe};

pub use error::Error;
pub use fast::{Method, Primitive, Returns};
pub use function::Arguments;
pub use interceptor::{HostInterceptor, Key};
pub use members::{Members, Name, Symbol};

use members::{MemberKind, MemberList};
use wrap::JSWrappedObject;

use crate::{Exception, Scope, Value};

/// A class of host objects, whose Rust values are of the type it was made for
/// ([`Scope::class`]). [`Scope::instance`] makes its objects, which work
/// without it once made. It can be used only in the runtime that made it,
/// while that runtime exists, but can be dropped after it.
///
/// A host object is dropped once it's unreachable and the garbage collector
/// frees it, or with its runtime. The collector frees host objects only in
/// major collections, which V8 runs as the heap grows, and in
/// [`Runtime::collect_garbage`](crate::Runtime::collect_garbage). It drops
/// them as it sweeps, which can happen during any call to this crate that
/// allocates, so their `Drop` can run in the middle of other Rust code.
///
/// Its members take `&T`: a script can call them again on the same object
/// while one of them runs, so state that changes goes in a `Cell` or
/// `RefCell`.
pub struct Class {
    template: v8::Global<v8::FunctionTemplate>,
    /// The type of its objects' Rust values.
    type_id: TypeId,
    /// The object that wraps its constructor's data, if it has any
    /// ([`Members::class_data`]).
    data: Option<v8::Global<v8::Object>>,
}

impl Class {
    /// The class's constructor in the scope's context: the function scripts
    /// see as the class, named for it, whose `prototype` its objects inherit,
    /// so that `instanceof` works. It's the same function each time. Calling
    /// it throws a `TypeError`, as scripts can't make host objects.
    ///
    /// Panics if another runtime, or one that's been dropped, made the class.
    pub fn constructor<'s>(&self, cx: &mut Scope<'s, '_>) -> Value<'s> {
        let scope = &mut cx.0;
        let template = v8::Local::new(scope, &self.template);
        // Making the context's function, the first time, only allocates,
        // which doesn't fail: V8 aborts when it runs out of memory.
        let function = template.get_function(scope).unwrap();
        if let Some(data) = &self.data {
            let key = RuntimeHandles::class_data_key(scope);
            let data = v8::Local::new(scope, data);
            function.set_private(scope, key, data.into());
        }
        Value(function.into())
    }
}

impl<'s> Scope<'s, '_> {
    /// A class named `name` of host objects whose Rust values are `T`s, with
    /// the members `declare` declares, and no interceptors.
    pub fn class<T: 'static>(
        &mut self,
        name: &str,
        declare: impl FnOnce(&mut Members<T>),
    ) -> Class {
        let (template, data) = self.class_template(name, declare);
        Class {
            template: v8::Global::new(&self.0, template),
            type_id: TypeId::of::<T>(),
            data,
        }
    }

    /// A class named `name` of host objects whose Rust values are `T`s, as
    /// [`class`](Self::class) makes, with the interceptors `T` turns on
    /// ([`HostInterceptor`]), which call its methods for the properties that
    /// aren't members.
    pub fn class_with_interceptors<T: HostInterceptor>(
        &mut self,
        name: &str,
        declare: impl FnOnce(&mut Members<T>),
    ) -> Class {
        let (template, data) = self.class_template(name, declare);
        let scope = &mut self.0;
        interceptor::install::<T>(template.instance_template(scope));
        Class {
            template: v8::Global::new(scope, template),
            type_id: TypeId::of::<T>(),
            data,
        }
    }

    /// The template of a class named `name` with the members `declare`
    /// declares, and the object that wraps its constructor's data, if any.
    fn class_template<T: 'static>(
        &mut self,
        name: &str,
        declare: impl FnOnce(&mut Members<T>),
    ) -> (
        v8::Local<'s, v8::FunctionTemplate>,
        Option<v8::Global<v8::Object>>,
    ) {
        let mut members = Members::new();
        declare(&mut members);
        let scope = &mut self.0;
        let data = members.list.class_data.take().map(|data| {
            let object = data.into_object(scope);
            v8::Global::new(scope, object)
        });
        (self.template(name, members.list), data)
    }

    /// A class's template, named `name`, with `members` on its prototype
    /// template: each accessor with a getter and setter function, and each
    /// method. Its name is also its prototype's `Symbol.toStringTag`.
    fn template(&mut self, name: &str, members: MemberList) -> v8::Local<'s, v8::FunctionTemplate> {
        let scope = &mut self.0;
        let class = v8::FunctionTemplate::builder(illegal_constructor).build(scope);
        let name = v8::String::new(scope, name).unwrap();
        class.set_class_name(name);
        // Has V8 check, for each call to a member, that the receiver is an
        // object of the class, which the callbacks rely on.
        let signature = v8::Signature::new(scope, class);
        let prototype = class.prototype_template(scope);
        // `Object.prototype.toString` names the class, as for the web's
        // classes: `[object Point]`. So does V8's description of an object
        // whose class has a `toString` of its own, which it doesn't call.
        prototype.set_with_attr(
            v8::Symbol::get_to_string_tag(scope).into(),
            name.into(),
            v8::PropertyAttribute::READ_ONLY | v8::PropertyAttribute::DONT_ENUM,
        );
        // Each accessor's name, getter and setter, in the order of their
        // first declaration.
        let mut accessors: Vec<(members::Name, [Option<v8::Local<v8::FunctionTemplate>>; 2])> =
            Vec::new();
        for member in members.members {
            let mut builder = v8::FunctionTemplate::builder_raw(member.call)
                .signature(signature)
                .length(member.length)
                .constructor_behavior(v8::ConstructorBehavior::Throw);
            if let Some(closure) = member.closure {
                builder = builder.data(closure.into_data(scope).into());
            }
            let function = if member.fast.is_empty() {
                builder.build(scope)
            } else {
                builder.build_fast(scope, member.fast)
            };
            let side = match member.kind {
                MemberKind::Getter => 0,
                MemberKind::Setter => 1,
                MemberKind::Method => {
                    let key = member.name.key(scope);
                    prototype.set_with_attr(key, function.into(), v8::PropertyAttribute::DONT_ENUM);
                    continue;
                }
            };
            match accessors.iter_mut().find(|(name, _)| *name == member.name) {
                Some((_, sides)) => sides[side] = Some(function),
                None => {
                    let mut sides = [None, None];
                    sides[side] = Some(function);
                    accessors.push((member.name, sides));
                }
            }
        }
        for (name, [getter, setter]) in accessors {
            let key = name.key(scope);
            prototype.set_accessor_property(key, getter, setter, v8::PropertyAttribute::NONE);
        }
        class
    }

    /// A host object of `class`, whose Rust value is `object`.
    ///
    /// Panics if `class` was made for another type than `T`, or if another
    /// runtime, or one that's been dropped, made it.
    pub fn instance<T: 'static>(&mut self, class: &Class, object: T) -> Value<'s> {
        assert!(
            class.type_id == TypeId::of::<T>(),
            "`class` was made for a type other than {}",
            std::any::type_name::<T>(),
        );
        let scope = &mut self.0;
        let template = v8::Local::new(scope, &class.template).instance_template(scope);
        // A class's objects have only accessors, so making one only
        // allocates, which doesn't fail: V8 aborts when it runs out of memory.
        let wrapper = template.new_instance(scope).unwrap();
        // The wrapper wraps a `T`, the type of the class's members, as checked
        // above.
        JSWrappedObject::wrap(scope, wrapper, object);
        Value(wrapper.into())
    }

    /// Runs `f`, a call to a host object or a function, and returns what it
    /// returns, or an `Error` if it panics.
    fn catch<R>(
        &mut self,
        f: impl FnOnce(&mut Self) -> Result<R, Exception<'s>>,
    ) -> Result<R, Exception<'s>> {
        match panic::catch_unwind(AssertUnwindSafe(|| f(&mut *self))) {
            Ok(result) => result,
            Err(panic) => Err(Error::from_panic(panic).to_exception(self)),
        }
    }

    /// Runs `f`, a callback's call to Rust code, and throws what it returns as
    /// an error, or an `Error` if it panics.
    fn callback(&mut self, f: impl FnOnce(&mut Self) -> Result<(), Exception<'s>>) {
        if let Err(exception) = self.catch(f) {
            self.0.throw_exception(exception.0);
        }
    }
}

impl<'s> Value<'s> {
    /// The value if it's a host object whose Rust value is a `T`, which stays
    /// alive as long as the scope.
    pub fn as_host<T: 'static>(self, cx: &mut Scope<'s, '_>) -> Option<&'s T> {
        // SAFETY: the scope keeps the value alive.
        unsafe { host_ref(&mut cx.0, self.0) }
    }

    /// The data of the class whose constructor the value is
    /// ([`Class::constructor`]), if the data is a `D`
    /// ([`Members::class_data`]). It stays alive as long as the scope.
    pub fn as_class_data<D: 'static>(self, cx: &mut Scope<'s, '_>) -> Option<&'s D> {
        let function = v8::Local::<v8::Function>::try_from(self.0).ok()?;
        let scope = &mut cx.0;
        let key = RuntimeHandles::class_data_key(scope);
        let data = function.get_private(scope, key)?;
        // SAFETY: the function, which the scope keeps alive, keeps its data
        // alive, as scripts can't change a private property.
        unsafe { host_ref(scope, data) }
    }
}

/// `value`'s Rust value, if it's a host object whose Rust value is a `T`.
///
/// # Safety
///
/// `value` must stay alive for `'a`, as a scope keeps its values alive.
unsafe fn host_ref<'a, T: 'static>(
    isolate: &mut v8::Isolate,
    value: v8::Local<v8::Value>,
) -> Option<&'a T> {
    let object = v8::Local::<v8::Object>::try_from(value).ok()?;
    if !object.is_api_wrapper() {
        return None;
    }
    // SAFETY: `object` is an API wrapper, which keeps what it wraps alive
    // while it's alive, for `'a`.
    unsafe { JSWrappedObject::try_unwrap(isolate, object) }
}

/// The handles a runtime makes once and keeps, in a slot of its isolate, each
/// made the first time it's needed.
#[derive(Default)]
pub(crate) struct RuntimeHandles {
    /// The template of the objects that only wrap a function's, member's or
    /// class's data.
    data_template: Option<v8::Global<v8::ObjectTemplate>>,
    /// The key of the private property of a class's constructor that holds
    /// its data.
    class_data_key: Option<v8::Global<v8::Private>>,
}

impl RuntimeHandles {
    /// The private key under which a class's constructor holds the object
    /// that wraps its data, which scripts can't read or change.
    fn class_data_key<'s>(scope: &mut v8::PinScope<'s, '_>) -> v8::Local<'s, v8::Private> {
        if let Some(key) = &scope.get_slot::<RuntimeHandles>().unwrap().class_data_key {
            return v8::Local::new(scope, key);
        }
        let name = v8::String::new(scope, "dust_v8::class_data").unwrap();
        let key = v8::Private::new(scope, Some(name));
        let global = v8::Global::new(scope, key);
        scope
            .get_slot_mut::<RuntimeHandles>()
            .unwrap()
            .class_data_key = Some(global);
        key
    }
}

/// Stops scripts from constructing this host object directly.
/// In JavaScript, you can do this:
/// ```js
/// const anotherInstance = new literallyAnyObject.constructor();
/// ```
/// This will use the constructor of that object to create a new, empty instance.
/// Clearly we wouldn't want this for host objects that are meant to be created only by Rust.
fn illegal_constructor<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    _: v8::FunctionCallbackArguments<'s>,
    _: v8::ReturnValue<'s, v8::Value>,
) {
    let error = Scope::wrap(scope).type_error("Illegal constructor");
    scope.throw_exception(error.0);
}
