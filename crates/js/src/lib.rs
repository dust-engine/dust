//! The game's JavaScript in Bevy, on top of [`dust_v8`], which doesn't know
//! Bevy.
//!
//! [`JsPlugin`] puts a [`Runtime`] in the world as a NonSend resource. V8 runs
//! a runtime only on the thread that made it, so systems access it with
//! `NonSend<Runtime>` or `NonSendMut<Runtime>`, which Bevy runs on the thread
//! that runs the app. That is the thread that builds its plugins, and so makes
//! the runtime. Every frame, it runs the tasks V8 has queued for that thread
//! ([`Runtime::run_tasks`]), such as the garbage collector's, which drop the
//! host objects it has freed.
//!
//! It also makes the console's context. [`eval_console_command`] runs a
//! script there with a mutable borrow of the world, scoped to that call
//! ([`Scoped`]), as `globalThis.world`.

mod world;

use std::cell::Cell;
use std::ptr::NonNull;

use bevy::prelude::*;
use dust_v8::Class;
pub use dust_v8::{Context, Runtime};

/// Puts a [`Runtime`] in the world, as a NonSend resource, with the console's
/// context, and runs its queued tasks every frame.
pub struct JsPlugin;

impl Plugin for JsPlugin {
    fn build(&self, app: &mut App) {
        let mut runtime = Runtime::new();
        let context = runtime.new_context();
        let world = runtime.enter(&context, |cx| {
            cx.class_with_interceptors::<world::World>("World", |_| {})
        });
        let console = Console { context, world };
        app.insert_non_send(runtime)
            .insert_non_send(console)
            .add_systems(Last, |mut runtime: NonSendMut<Runtime>| runtime.run_tasks());
    }
}

/// The console's context, a NonSend resource, and the class of its `world`s.
struct Console {
    context: Context,
    world: Class,
}

/// Runs `source` in the console's context, as
/// [`Scope::eval`](dust_v8::Scope::eval) does, with `world` available to its
/// scripts as `globalThis.world` for the duration of this call: a new `world`
/// object each call, which can't access the world once the call returns. The
/// runtime and the console are removed from the world during the call, and
/// inserted again after.
///
/// Panics if the world has no [`JsPlugin`], or if it's called on a thread
/// other than the app's.
pub fn eval_console_command(world: &mut World, source: &str) -> Result<String, String> {
    let mut runtime = world.remove_non_send::<Runtime>().unwrap();
    let console = world.remove_non_send::<Console>().unwrap();
    let result = runtime.enter(&console.context, |cx| {
        let object = cx.instance(&console.world, world::World(Scoped::default()));
        cx.set_global("world", object)?;
        let scoped = &object
            .as_host::<world::World>(cx)
            .expect("`object` is a `World`")
            .0;
        scoped.set(world, || cx.eval(source))
    });
    world.insert_non_send(console);
    world.insert_non_send(runtime);
    result
}

/// A `&mut T` scoped to a call, such as the world for scripts: [`set`]
/// makes it available for the duration of a call, and the code that runs
/// during the call, such as a host object's methods, borrows it with
/// [`with`], one borrow at a time.
///
/// [`set`]: Scoped::set
/// [`with`]: Scoped::with
pub struct Scoped<T>(Cell<Option<NonNull<T>>>);

impl<T> Default for Scoped<T> {
    fn default() -> Scoped<T> {
        Scoped(Cell::new(None))
    }
}

/// Restores a `Cell`'s earlier value, when dropped, so that the value is
/// restored even if `f` panics.
struct Restore<'a, T>(&'a Cell<Option<NonNull<T>>>, Option<NonNull<T>>);

impl<T> Drop for Restore<'_, T> {
    fn drop(&mut self) {
        self.0.set(self.1);
    }
}

impl<T> Scoped<T> {
    /// Makes `value` available while `f` runs, then restores the value set
    /// before, if any, also if `f` panics.
    pub fn set<R>(&self, value: &mut T, f: impl FnOnce() -> R) -> R {
        let _restore = Restore(&self.0, self.0.replace(Some(NonNull::from(value))));
        f()
    }

    /// Runs `f` with the value set, or returns `None` if none is. The
    /// value is taken out while `f` runs, so that a `with` inside `f` gets
    /// `None` rather than a second `&mut T`.
    pub fn with<R>(&self, f: impl FnOnce(&mut T) -> R) -> Option<R> {
        let mut value = self.0.take()?;
        let _restore = Restore(&self.0, Some(value));
        // SAFETY: `set` borrows the value for as long as it's set, and it's
        // taken out of the `Cell` while `f` has it, so `f`'s is its only
        // reference.
        Some(f(unsafe { value.as_mut() }))
    }
}

#[cfg(test)]
mod tests {
    use std::panic::{self, AssertUnwindSafe};

    use super::*;

    #[derive(Resource, Default)]
    struct Answer(Option<String>);

    /// A system accesses the runtime through `NonSendMut`, and runs a script
    /// in it.
    #[test]
    fn systems_run_scripts() {
        let mut app = App::new();
        app.add_plugins(JsPlugin).init_resource::<Answer>();
        app.add_systems(
            Update,
            |mut runtime: NonSendMut<Runtime>, mut answer: ResMut<Answer>| {
                let context = runtime.new_context();
                answer.0 = runtime.enter(&context, |cx| cx.eval("6 * 7")).ok();
            },
        );
        app.update();
        assert_eq!(app.world().resource::<Answer>().0.as_deref(), Some("42"));
    }

    /// The console's scripts see the world, as `world`, while
    /// `eval_console_command` runs.
    #[test]
    fn scripts_see_the_world() {
        let mut app = App::new();
        app.add_plugins(JsPlugin);
        let world = app.world_mut();
        let count = |world: &mut World| -> f64 {
            eval_console_command(world, "world.entityCount")
                .unwrap()
                .parse()
                .unwrap()
        };
        let before = count(world);
        world.spawn_empty();
        world.spawn_empty();
        assert_eq!(count(world) - before, 2.0);
        assert_eq!(eval_console_command(world, "world").unwrap(), "#<World>");
        assert_eq!(
            eval_console_command(world, "JSON.stringify(Object.keys(world))").unwrap(),
            r#"["entityCount"]"#
        );
        // The runtime and the console are back in the world.
        assert!(world.get_non_send::<Runtime>().is_some());
        assert!(world.get_non_send::<Console>().is_some());
    }

    /// Other contexts have no `world`.
    #[test]
    fn other_contexts_have_no_world() {
        let mut app = App::new();
        app.add_plugins(JsPlugin);
        let world = app.world_mut();
        eval_console_command(world, "world").unwrap();
        let mut runtime = world.non_send_mut::<Runtime>();
        let context = runtime.new_context();
        assert_eq!(
            runtime
                .enter(&context, |cx| cx.eval("typeof world"))
                .unwrap(),
            "undefined"
        );
    }

    /// A `world` a script kept can't access the world once its call returns,
    /// in later calls too, which have their own; nor can the last call's,
    /// between calls.
    #[test]
    fn worlds_last_one_call() {
        let mut app = App::new();
        app.add_plugins(JsPlugin);
        let world = app.world_mut();
        eval_console_command(world, "var kept = world").unwrap();
        let unavailable = "TypeError: the world isn't available here";
        assert_eq!(
            eval_console_command(world, "kept.entityCount").unwrap_err(),
            unavailable
        );
        assert!(eval_console_command(world, "world.entityCount").is_ok());
        let mut runtime = world.remove_non_send::<Runtime>().unwrap();
        let console = world.remove_non_send::<Console>().unwrap();
        assert_eq!(
            runtime
                .enter(&console.context, |cx| cx.eval("world.entityCount"))
                .unwrap_err(),
            unavailable
        );
        world.insert_non_send(console);
        world.insert_non_send(runtime);
    }

    /// A value set is borrowed one borrow at a time, and unavailable after
    /// its `set` returns.
    #[test]
    fn borrows_one_at_a_time() {
        let scoped = Scoped::default();
        assert_eq!(scoped.with(|value: &mut i32| *value), None);
        let mut value = 1;
        scoped.set(&mut value, || {
            assert_eq!(
                scoped.with(|value| {
                    *value += 1;
                    scoped.with(|_| ())
                }),
                Some(None)
            );
            assert_eq!(scoped.with(|value| *value), Some(2));
        });
        assert_eq!(scoped.with(|value| *value), None);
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
                assert_eq!(scoped.with(|value| *value), Some(2))
            });
            assert_eq!(scoped.with(|value| *value), Some(1));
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
        assert_eq!(scoped.with(|value: &mut i32| *value), None);
        scoped.set(&mut value, || {
            let panicked =
                panic::catch_unwind(AssertUnwindSafe(|| scoped.with(|_| panic!("in the with"))));
            assert!(panicked.is_err());
            assert_eq!(scoped.with(|value| *value), Some(1));
        });
    }
}
