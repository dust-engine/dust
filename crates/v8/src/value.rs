//! JavaScript values, as Rust reads them without converting them. Each lives
//! as long as the [`Scope`] it came from.

use crate::Scope;

/// A JavaScript value.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub struct Value<'s>(pub(crate) v8::Local<'s, v8::Value>);

/// A thrown JavaScript value: thrown by a script, or by Rust code for the
/// script that called it.
pub struct Exception<'s>(pub(crate) v8::Local<'s, v8::Value>);

/// A JavaScript object, which may be an array, a function or a host object.
#[derive(Clone, Copy)]
pub struct Object<'s>(pub(crate) v8::Local<'s, v8::Object>);

/// A JavaScript array.
#[derive(Clone, Copy)]
pub struct Array<'s>(pub(crate) v8::Local<'s, v8::Array>);

/// A JavaScript BigInt.
#[derive(Clone, Copy)]
pub struct BigInt<'s>(pub(crate) v8::Local<'s, v8::BigInt>);

/// `values` as V8's handles.
pub(crate) fn as_locals<'a, 's>(values: &'a [Value<'s>]) -> &'a [v8::Local<'s, v8::Value>] {
    // SAFETY: `Value` is a transparent wrapper of `Local<Value>`.
    unsafe { &*(values as *const [Value<'s>] as *const [v8::Local<'s, v8::Value>]) }
}

/// The exception a [`v8::TryCatch`] scope caught, after V8 returned `None`.
/// V8 fails a call only by throwing, as nothing terminates scripts.
macro_rules! caught {
    ($scope:expr) => {
        $crate::Exception($scope.exception().expect("V8 failed without throwing"))
    };
}

pub(crate) use caught;

impl<'s> Value<'s> {
    pub fn is_undefined(self) -> bool {
        self.0.is_undefined()
    }

    pub fn is_null(self) -> bool {
        self.0.is_null()
    }

    /// The value if it's a boolean.
    pub fn as_bool(self) -> Option<bool> {
        self.0.is_boolean().then(|| self.0.is_true())
    }

    /// The value if it's a number.
    pub fn as_number(self) -> Option<f64> {
        v8::Local::<v8::Number>::try_from(self.0)
            .ok()
            .map(|number| number.value())
    }

    /// The value if it's an object, which may be an array, a function or a
    /// host object.
    pub fn as_object(self) -> Option<Object<'s>> {
        v8::Local::<v8::Object>::try_from(self.0).ok().map(Object)
    }

    pub fn as_array(self) -> Option<Array<'s>> {
        v8::Local::<v8::Array>::try_from(self.0).ok().map(Array)
    }

    pub fn as_bigint(self) -> Option<BigInt<'s>> {
        v8::Local::<v8::BigInt>::try_from(self.0).ok().map(BigInt)
    }

    /// The value if it's a string. A lone surrogate becomes U+FFFD.
    pub fn as_string(self, cx: &mut Scope<'s, '_>) -> Option<String> {
        v8::Local::<v8::String>::try_from(self.0)
            .ok()
            .map(|string| string.to_rust_string_lossy(&cx.0))
    }

    /// Calls the value, a function, with `this` and `args`, and returns what
    /// it returns or throws. Throws a `TypeError` if it isn't a function.
    pub fn call(
        self,
        cx: &mut Scope<'s, '_>,
        this: Value<'s>,
        args: &[Value<'s>],
    ) -> Result<Value<'s>, Exception<'s>> {
        let Ok(function) = v8::Local::<v8::Function>::try_from(self.0) else {
            return Err(cx.type_error("not a function"));
        };
        v8::tc_scope!(let scope, &mut cx.0);
        match function.call(scope, this.0, as_locals(args)) {
            Some(value) => Ok(Value(value)),
            None => Err(caught!(scope)),
        }
    }
}

// Reading an object can run code, which can throw: a script's getter or
// proxy trap, or a host object's interceptor. Each read runs in a `TryCatch`,
// so that what it throws is returned for Rust to throw or ignore; left
// pending in V8, it would reach the script even if Rust ignored it.

impl<'s> Object<'s> {
    /// `object[key]`: `undefined` if it has no such property, or what reading
    /// it throws.
    pub fn get(self, cx: &mut Scope<'s, '_>, key: &str) -> Result<Value<'s>, Exception<'s>> {
        let key = cx.string(key)?;
        v8::tc_scope!(let scope, &mut cx.0);
        match self.0.get(scope, key.0) {
            Some(value) => Ok(Value(value)),
            None => Err(caught!(scope)),
        }
    }

    /// `Object.keys(object)`: its own enumerable keys that aren't symbols,
    /// indices as their digits; or what listing them throws, as a proxy's
    /// `ownKeys` trap can.
    pub fn keys(self, cx: &mut Scope<'s, '_>) -> Result<Vec<String>, Exception<'s>> {
        v8::tc_scope!(let scope, &mut cx.0);
        let args = v8::GetPropertyNamesArgs {
            mode: v8::KeyCollectionMode::OwnOnly,
            property_filter: v8::PropertyFilter::ONLY_ENUMERABLE | v8::PropertyFilter::SKIP_SYMBOLS,
            index_filter: v8::IndexFilter::IncludeIndices,
            key_conversion: v8::KeyConversionMode::ConvertToString,
        };
        let Some(keys) = self.0.get_own_property_names(scope, args) else {
            return Err(caught!(scope));
        };
        // A new array of strings, which runs no code to read.
        Ok((0..keys.length())
            .map(|index| {
                keys.get_index(scope, index)
                    .unwrap()
                    .to_rust_string_lossy(scope)
            })
            .collect())
    }
}

impl<'s> Array<'s> {
    pub fn len(self) -> u32 {
        self.0.length()
    }

    pub fn is_empty(self) -> bool {
        self.len() == 0
    }

    /// `array[index]`: `undefined` past its end or at a hole, or what reading
    /// it throws.
    pub fn get(self, cx: &mut Scope<'s, '_>, index: u32) -> Result<Value<'s>, Exception<'s>> {
        v8::tc_scope!(let scope, &mut cx.0);
        match self.0.get_index(scope, index) {
            Some(value) => Ok(Value(value)),
            None => Err(caught!(scope)),
        }
    }

    pub fn as_object(self) -> Object<'s> {
        Object(self.0.into())
    }
}

impl BigInt<'_> {
    /// The BigInt as an `i64`, if one holds it.
    pub fn to_i64(self) -> Option<i64> {
        let (value, lossless) = self.0.i64_value();
        lossless.then_some(value)
    }

    /// The BigInt as a `u64`, if one holds it.
    pub fn to_u64(self) -> Option<u64> {
        let (value, lossless) = self.0.u64_value();
        lossless.then_some(value)
    }

    /// The BigInt wrapped to 64 bits, as `BigInt.asIntN(64, value)` does, and
    /// as a typed member's `i64` argument takes it.
    pub fn wrapping_i64(self) -> i64 {
        self.0.i64_value().0
    }

    /// The BigInt wrapped to 64 bits, as `BigInt.asUintN(64, value)` does, and
    /// as a typed member's `u64` argument takes it.
    pub fn wrapping_u64(self) -> u64 {
        self.0.u64_value().0
    }
}

impl<'s> Exception<'s> {
    /// An exception of `value`, which Rust code throws by returning it as an
    /// `Err`.
    pub fn new(value: Value<'s>) -> Exception<'s> {
        Exception(value.0)
    }

    /// The value thrown.
    pub fn value(&self) -> Value<'s> {
        Value(self.0)
    }
}
