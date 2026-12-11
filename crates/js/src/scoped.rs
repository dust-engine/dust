//! [`Scoped`]: a `&mut T` lent to code that runs during one call.

use std::cell::Cell;
use std::ptr::NonNull;

/// A `&mut T` lent for the duration of a call, such as the world to scripts:
/// [`set`](Scoped::set) lends it while a closure runs, and code that runs
/// meanwhile, such as a host object's members, borrows it with
/// [`with`](Scoped::with), one borrow at a time.
pub struct Scoped<T>(Cell<Option<NonNull<T>>>);

impl<T> Default for Scoped<T> {
    fn default() -> Scoped<T> {
        Scoped(Cell::new(None))
    }
}

impl<T> Scoped<T> {
    /// Lends `value` while `f` runs, then restores what was lent before, if
    /// anything, even if `f` panics.
    pub fn set<R>(&self, value: &mut T, f: impl FnOnce() -> R) -> R {
        let _restore = Restore(&self.0, self.0.replace(Some(NonNull::from(value))));
        f()
    }

    /// Runs `f` with the value lent, or returns [`WorldUnavailable`] if none
    /// is. The value is taken out while `f` runs, so that a `with` inside `f`
    /// gets `WorldUnavailable` rather than a second `&mut T`.
    pub fn with<R>(&self, f: impl FnOnce(&mut T) -> R) -> Result<R, WorldUnavailable> {
        let mut value = self.0.take().ok_or(WorldUnavailable)?;
        let _restore = Restore(&self.0, Some(value));
        // SAFETY: `set` borrows the value for as long as it's lent, and it's
        // out of the `Cell` while `f` has it, so `f` has its only reference.
        Ok(f(unsafe { value.as_mut() }))
    }
}

/// Puts a `Cell`'s earlier value back when dropped, so that it's restored
/// even on a panic.
struct Restore<'a, T>(&'a Cell<Option<NonNull<T>>>, Option<NonNull<T>>);

impl<T> Drop for Restore<'_, T> {
    fn drop(&mut self) {
        self.0.set(self.1);
    }
}

/// What [`Scoped::with`] returns while no value is available: none is lent,
/// or it's borrowed already.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorldUnavailable;

/// The `TypeError` that a script using the world while it isn't available
/// throws.
impl From<WorldUnavailable> for dust_v8::Error {
    fn from(_: WorldUnavailable) -> dust_v8::Error {
        dust_v8::Error::TypeError(std::borrow::Cow::Borrowed("the world isn't available here"))
    }
}

#[cfg(test)]
mod tests {
    use std::panic::{self, AssertUnwindSafe};

    use super::*;

    /// A value set is borrowed one borrow at a time, and unavailable after
    /// its `set` returns.
    #[test]
    fn borrows_one_at_a_time() {
        let scoped = Scoped::default();
        assert_eq!(scoped.with(|value: &mut i32| *value), Err(WorldUnavailable));
        let mut value = 1;
        scoped.set(&mut value, || {
            assert_eq!(
                scoped.with(|value| {
                    *value += 1;
                    scoped.with(|_| ())
                }),
                Ok(Err(WorldUnavailable))
            );
            assert_eq!(scoped.with(|value| *value), Ok(2));
        });
        assert_eq!(scoped.with(|value| *value), Err(WorldUnavailable));
        assert_eq!(value, 2);
    }

    /// A `set` inside another sets its own value, and restores the other's
    /// after.
    #[test]
    fn nests_sets() {
        let scoped = Scoped::default();
        let (mut outer, mut inner) = (1, 2);
        scoped.set(&mut outer, || {
            scoped.set(&mut inner, || {
                assert_eq!(scoped.with(|value| *value), Ok(2))
            });
            assert_eq!(scoped.with(|value| *value), Ok(1));
        });
    }

    /// A panic in a `set`, or in a `with`, leaves the value as it was.
    #[test]
    fn restores_after_panics() {
        let scoped = Scoped::default();
        let mut value = 1;
        let panicked = panic::catch_unwind(AssertUnwindSafe(|| {
            scoped.set(&mut value, || panic!("in the set"))
        }));
        assert!(panicked.is_err());
        assert_eq!(scoped.with(|value: &mut i32| *value), Err(WorldUnavailable));
        scoped.set(&mut value, || {
            let panicked =
                panic::catch_unwind(AssertUnwindSafe(|| scoped.with(|_| panic!("in the with"))));
            assert!(panicked.is_err());
            assert_eq!(scoped.with(|value| *value), Ok(1));
        });
    }
}
