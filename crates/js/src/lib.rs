//! The game's JavaScript in Bevy, on top of [`dust_v8`], which doesn't know
//! Bevy.
//!
//! [`JsPlugin`] puts a [`Runtime`] in the world as a NonSend resource: a
//! [`dust_v8::Runtime`], with what this crate makes in it. V8 runs
//! a runtime only on the thread that made it, so systems access it with
//! `NonSend<Runtime>` or `NonSendMut<Runtime>`, which Bevy runs on the thread
//! that runs the app. That is the thread that builds its plugins, and so makes
//! the runtime. Every frame, it runs the tasks V8 has queued for that thread
//! ([`Runtime::run_tasks`]), such as the garbage collector's, which drop the
//! host objects it has freed.
//!
//! While a console is attached ([`Runtime::attach_console`]), scripts' calls
//! to `console`, such as `console.log`, log through `tracing`, with the
//! target [`TARGET`], as the rest of the game does (`console`).
//!
//! It also makes the console's context, a NonSend [`Console`]. In
//! [`with_console`], the console's scripts have a mutable borrow of the
//! world, scoped to that call ([`Scoped`]), as `globalThis.world`.
//!
//! Scripts see Rust's values through reflection: any value Bevy reflects,
//! such as an entity, has a class of its type, made at runtime (`reflect`).

// libtest's benchmarks, among the tests: `reflect`'s.
#![cfg_attr(test, feature(test))]

#[cfg(test)]
extern crate test;

mod console;
mod reflect;
mod world;

use std::cell::Cell;
use std::ptr::NonNull;
use std::rc::Rc;

use bevy::prelude::*;
pub use console::{REPLAY_TARGET, TARGET, take_logged_parts};
use dust_v8::{Access, Scope};
pub use dust_v8::{
    Context, Evaluation, InspectedContext, ObjectId, Part, Properties, RemoteObject, Style, Styled,
};

/// The game's JavaScript runtime: a [`dust_v8::Runtime`], with what this crate
/// makes in it, which works only in it: the classes of reflected values
/// (`reflect`), each made the first time a script sees a value of its type.
/// [`JsPlugin`] puts one in the world, as a NonSend resource.
pub struct Runtime {
    runtime: dust_v8::Runtime,
    /// The classes of reflected values, made in `runtime`.
    classes: Rc<reflect::Classes>,
    /// How many consoles are attached ([`Runtime::attach_console`]).
    consoles: usize,
}

impl Runtime {
    pub fn new() -> Runtime {
        let mut runtime = dust_v8::Runtime::new();
        let mut logger = console::Logger::default();
        runtime
            .inspector()
            .set_console_handler(move |message| logger.log(message));
        Runtime {
            runtime,
            classes: Rc::default(),
            consoles: 0,
        }
    }

    /// The runtime's inspector. Attach a console with
    /// [`Runtime::attach_console`], which counts the consoles attached, rather
    /// than with the inspector's own `attach`.
    pub fn inspector(&mut self) -> dust_v8::Inspector<'_> {
        self.runtime.inspector()
    }

    /// Attaches a console, such as DevTools' while its tab is shown, as
    /// opening a browser's DevTools does. While any is attached, scripts'
    /// calls to `console` log through `tracing`, starting with those V8 kept
    /// from before ([`dust_v8::Inspector::attach`]), and their values stay
    /// alive, for the consoles to explore, until a console is cleared. Each
    /// console attached detaches with [`Runtime::detach_console`].
    pub fn attach_console(&mut self) {
        self.consoles += 1;
        if self.consoles == 1 {
            self.runtime.inspector().attach();
        }
    }

    /// Detaches a console that [`Runtime::attach_console`] attached. Once
    /// none is, the values kept for them are let go of, and scripts' calls to
    /// `console` are kept by V8, the last 1000, for the next console.
    pub fn detach_console(&mut self) {
        self.consoles = self.consoles.saturating_sub(1);
        if self.consoles == 0 {
            self.runtime.inspector().detach();
        }
    }

    /// Makes a context, as [`dust_v8::Runtime::new_context`] does, whose
    /// `console` logs through `tracing` while a console is attached, as every
    /// context of the runtime's does.
    pub fn new_context(&mut self) -> Context {
        self.new_inspected_context().0
    }

    /// Makes a context whose `console` logs, and the inspector's handle to
    /// it, by which a console evaluates lines in it.
    fn new_inspected_context(&mut self) -> (Context, InspectedContext) {
        let context = self.runtime.new_context();
        let inspected = self.runtime.inspector().inspect(&context);
        (context, inspected)
    }

    /// Runs `f` in `context`, as [`dust_v8::Runtime::enter`] does.
    ///
    /// Panics if another runtime, or one that's been dropped, made `context`.
    pub fn enter<F, R>(&mut self, context: &Context, f: F) -> R
    where
        F: for<'s> FnOnce(&mut Scope<'s, '_>) -> R,
    {
        self.runtime.enter(context, f)
    }

    /// Runs the tasks V8 has queued for the runtime's thread, as
    /// [`dust_v8::Runtime::run_tasks`] does.
    pub fn run_tasks(&mut self) {
        self.runtime.run_tasks();
    }

    /// Has the garbage collector free all it can, now, as
    /// [`dust_v8::Runtime::collect_garbage`] does.
    pub fn collect_garbage(&mut self) {
        self.runtime.collect_garbage();
    }
}

impl Default for Runtime {
    fn default() -> Runtime {
        Runtime::new()
    }
}

/// Puts a [`Runtime`] in the world, as a NonSend resource, with the console's
/// context, and runs its queued tasks every frame.
pub struct JsPlugin;

impl Plugin for JsPlugin {
    fn build(&self, app: &mut App) {
        let mut runtime = Runtime::new();
        let console = Console::new(&mut runtime);
        app.insert_non_send(runtime)
            .insert_non_send(console)
            .add_systems(Last, |mut runtime: NonSendMut<Runtime>| runtime.run_tasks());
    }
}

/// The console's context, a NonSend resource, with its `world`, which its
/// scripts can use in [`with_console`].
pub struct Console {
    /// Kept for as long as the console, as the inspector holds the context
    /// only weakly.
    context: Context,
    /// The inspector's handle to `context`, in which it evaluates lines.
    inspected: InspectedContext,
    /// The world, for the console's `world`, while a line runs.
    world: Rc<Scoped<World>>,
}
impl Console {
    fn new(runtime: &mut Runtime) -> Self {
        let (context, inspected) = runtime.new_inspected_context();
        let scoped = Rc::new(Scoped::default());
        let object = world::World::new(scoped.clone(), runtime.classes.clone());
        runtime
            .enter(&context, |cx| {
                // The object works without its class once made.
                let class = cx.class("World", world::World::members);
                let object = cx.instance(&class, object);
                cx.set_global("world", object, Access::ReadOnly)
            })
            .expect("a new context has no `world`");
        Console {
            context,
            inspected,
            world: scoped,
        }
    }

    /// The console's context, in which Rust can run scripts
    /// ([`Runtime::enter`]), whose `world` works in [`with_console`].
    pub fn context(&self) -> &Context {
        &self.context
    }

    /// The inspector's handle to the console's context, in which it
    /// evaluates the console's lines ([`dust_v8::Inspector::evaluate`]).
    pub fn inspected(&self) -> &InspectedContext {
        &self.inspected
    }
}

/// Runs `f` with the runtime and the console, with the world available to
/// the console's `world`, and to host objects' accessors, for the duration of
/// the call. Run in it what may run scripts or read host objects: evaluating
/// the console's lines, listing properties, calling getters, and attaching a
/// console, whose replay previews the values it shows. The runtime and the
/// console are removed from the world during the call, and inserted again
/// after.
///
/// Panics if the world has no [`JsPlugin`], or if it's called on a thread
/// other than the app's.
pub fn with_console<R>(world: &mut World, f: impl FnOnce(&mut Runtime, &Console) -> R) -> R {
    let mut runtime = world.remove_non_send::<Runtime>().unwrap();
    let console = world.remove_non_send::<Console>().unwrap();
    let result = console.world.set(world, || f(&mut runtime, &console));
    world.insert_non_send(console);
    world.insert_non_send(runtime);
    result
}

/// Runs `source` in the console's context, as [`dust_v8::Inspector::evaluate`]
/// does, in [`with_console`], and returns its value as text, or what it
/// threw, or why it couldn't finish, such as when no console is attached.
pub fn eval_console_command(world: &mut World, source: &str) -> Result<String, String> {
    let evaluation = with_console(world, |runtime, console| {
        runtime.inspector().evaluate(console.inspected(), source)
    })?;
    match evaluation.thrown {
        true => Err(evaluation.text()),
        false => Ok(evaluation.text()),
    }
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

    /// Runs `f` with the value set, or returns [`WorldUnavailable`] if none
    /// is. The value is taken out while `f` runs, so that a `with` inside `f`
    /// gets `WorldUnavailable` rather than a second `&mut T`.
    pub fn with<R>(&self, f: impl FnOnce(&mut T) -> R) -> Result<R, WorldUnavailable> {
        let mut value = self.0.take().ok_or(WorldUnavailable)?;
        let _restore = Restore(&self.0, Some(value));
        // SAFETY: `set` borrows the value for as long as it's set, and it's
        // taken out of the `Cell` while `f` has it, so `f`'s is its only
        // reference.
        Ok(f(unsafe { value.as_mut() }))
    }
}

/// What [`Scoped::with`] returns while no value is available: none is set,
/// or it's borrowed already.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorldUnavailable;

/// The `TypeError` a script that uses the world while it isn't available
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

    /// The first line of what a line threw, without the stack after it.
    fn first_line(result: Result<String, String>) -> String {
        let thrown = result.unwrap_err();
        thrown.lines().next().unwrap_or_default().to_owned()
    }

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
        with_console(world, |runtime, _| runtime.attach_console());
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
        // A preview, which reads the world's accessors.
        let preview = eval_console_command(world, "world").unwrap();
        assert_eq!(
            preview,
            format!("World {{entityCount: {}}}", world.entity_count())
        );
        // Read-only: assigning it does nothing, or throws in strict code.
        assert_eq!(
            eval_console_command(world, "world = 1; typeof world").unwrap(),
            "object"
        );
        let thrown = first_line(eval_console_command(world, "'use strict'; world = 1"));
        assert!(thrown.starts_with("TypeError: "), "{thrown}");
        // Nor can a declaration hide it from the lines after.
        let thrown = first_line(eval_console_command(world, "let world = 1"));
        assert!(thrown.starts_with("SyntaxError: "), "{thrown}");
        assert_eq!(
            eval_console_command(world, "typeof world").unwrap(),
            "object"
        );
        assert_eq!(
            eval_console_command(world, "Object.keys(Object.getPrototypeOf(world)).join()")
                .unwrap(),
            "entityCount"
        );
        // The runtime and the console are back in the world.
        assert!(world.get_non_send::<Runtime>().is_some());
        assert!(world.get_non_send::<Console>().is_some());
    }

    /// Scripts spawn and despawn entities, which are reflected values of the
    /// class `Entity`, and can keep them across calls.
    #[test]
    fn scripts_handle_entities() {
        let mut app = App::new();
        app.add_plugins(JsPlugin);
        let world = app.world_mut();
        with_console(world, |runtime, _| runtime.attach_console());
        eval_console_command(world, "var e = world.spawn()").unwrap();
        assert_eq!(eval_console_command(world, "e").unwrap(), "Entity {}");
        let spawned = eval_console_command(world, "String(e)").unwrap();
        let found = world
            .query::<Entity>()
            .iter(world)
            .any(|entity| entity.to_string() == spawned);
        assert!(found, "{spawned} isn't in the world");
        assert_eq!(
            eval_console_command(world, "world.contains(e)").unwrap(),
            "true"
        );
        assert_eq!(
            eval_console_command(
                world,
                "[world.despawn(e), world.despawn(e), world.contains(e)].join()"
            )
            .unwrap(),
            "true,false,false"
        );
        assert!(
            !world
                .query::<Entity>()
                .iter(world)
                .any(|entity| entity.to_string() == spawned)
        );
        // Fast methods, which take only reflected values.
        for source in [
            "world.despawn()",
            "world.despawn({})",
            "world.despawn(world)",
            "world.contains()",
            "world.contains(world)",
        ] {
            assert_eq!(
                first_line(eval_console_command(world, source)),
                "TypeError: argument 1 isn't an object of the type the method takes",
                "{source}"
            );
        }
    }

    /// Despawning runs Bevy's observers and the commands they queue, from
    /// optimized code too, whose calls are fast calls.
    #[test]
    fn despawns_from_optimized_code() {
        use std::collections::HashSet;

        use bevy::ecs::lifecycle::Despawn;

        #[derive(Component)]
        struct Marked;
        #[derive(Resource, Default)]
        struct Despawned(u32);

        const ENTITIES: u32 = 100_000;
        let mut app = App::new();
        app.add_plugins(JsPlugin).init_resource::<Despawned>();
        let world = app.world_mut();
        with_console(world, |runtime, _| runtime.attach_console());
        world.add_observer(|_: On<Despawn<Marked>>, mut commands: Commands| {
            commands.queue(|world: &mut World| world.resource_mut::<Despawned>().0 += 1);
        });
        let before: HashSet<Entity> = world.query::<Entity>().iter(world).collect();
        let spawn = format!(
            "var spawned = []; for (let i = 0; i < {ENTITIES}; i++) spawned.push(world.spawn())"
        );
        eval_console_command(world, &spawn).unwrap();
        let spawned: Vec<Entity> = world
            .query::<Entity>()
            .iter(world)
            .filter(|entity| !before.contains(entity))
            .collect();
        assert_eq!(spawned.len(), ENTITIES as usize);
        for entity in spawned {
            world.entity_mut(entity).insert(Marked);
        }
        let hot = "(function () { let despawned = 0; \
                   for (const e of spawned) despawned += world.despawn(e); \
                   return despawned; })()";
        assert_eq!(
            eval_console_command(world, hot).unwrap(),
            ENTITIES.to_string()
        );
        assert_eq!(world.resource::<Despawned>().0, ENTITIES);
        assert_eq!(world.query::<&Marked>().iter(world).count(), 0);
    }

    #[derive(Resource, Reflect)]
    struct Score {
        points: u32,
        ratio: f32,
        name: String,
        owner: Entity,
    }

    #[derive(Resource, Reflect)]
    struct Absent;

    mod first {
        #[derive(bevy::prelude::Reflect)]
        pub struct Twin;
    }

    mod second {
        #[derive(bevy::prelude::Reflect)]
        pub struct Twin;
    }

    /// A resource's handle reads the resource from the world each time, while
    /// the world has it, in later calls too.
    #[test]
    fn scripts_read_resources() {
        let mut app = App::new();
        app.add_plugins(JsPlugin)
            .register_type::<Score>()
            .register_type::<Absent>()
            .register_type::<first::Twin>()
            .register_type::<second::Twin>();
        let world = app.world_mut();
        with_console(world, |runtime, _| runtime.attach_console());
        let owner = world.spawn_empty().id();
        world.insert_resource(Score {
            points: 3,
            ratio: 0.5,
            name: "hi".to_owned(),
            owner,
        });
        let eval = eval_console_command;
        assert_eq!(
            eval(world, "var s = world.resource('Score'); s").unwrap(),
            "Score {points: 3, ratio: 0.5, name: 'hi', owner: Entity}"
        );
        assert_eq!(
            eval(world, "[s.points, s.ratio, s.name, s.owner].join()").unwrap(),
            format!("3,0.5,hi,{owner}")
        );
        world.resource_mut::<Score>().points = 9;
        let hot = "(function () { let sum = 0; for (let i = 0; i < 100000; i++) \
                   sum += s.points; return sum; })()";
        assert_eq!(eval(world, hot).unwrap(), "900000");
        assert_eq!(
            eval(world, "world.resource('dust_js::tests::Score').points").unwrap(),
            "9"
        );
        assert!(eval(world, "String(s)").unwrap().contains("points: 9"));
        assert_eq!(
            eval(
                world,
                "[s.equals(world.resource('Score')), s.equals(s.owner)].join()"
            )
            .unwrap(),
            "true,false"
        );
        assert_eq!(eval(world, "world.resource('Absent')").unwrap(), "null");
        for (source, thrown) in [
            (
                "world.resource('Nothing')",
                "no type named Nothing is registered",
            ),
            (
                "world.resource('Twin')",
                "more than one type is named Twin; name it by its type path",
            ),
            ("world.resource(1)", "not a type's name"),
        ] {
            assert_eq!(
                first_line(eval(world, source)),
                format!("TypeError: {thrown}"),
                "{source}"
            );
        }

        let score = world.remove_resource::<Score>().unwrap();
        let removed = "TypeError: the resource isn't in the world";
        assert_eq!(first_line(eval(world, "s.points")), removed);
        assert_eq!(first_line(eval(world, "s.name")), removed);
        assert_eq!(eval(world, "world.resource('Score')").unwrap(), "null");
        world.insert_resource(score);
        assert_eq!(eval(world, "s.points").unwrap(), "9");

        let mut runtime = world.remove_non_send::<Runtime>().unwrap();
        let console = world.remove_non_send::<Console>().unwrap();
        assert_eq!(
            runtime
                .enter(console.context(), |cx| cx.eval("s.points"))
                .unwrap_err(),
            "TypeError: the world isn't available here"
        );
        world.insert_non_send(console);
        world.insert_non_send(runtime);
    }

    #[derive(Resource, Reflect)]
    struct Settings {
        volume: f32,
        level: u8,
        offset: i32,
        enabled: bool,
        seed: u64,
        count: usize,
        title: String,
        key: char,
        owner: Entity,
    }

    /// A resource's handle changes the resource's fields, converting the
    /// values assigned to their types, and marks it changed.
    #[test]
    fn scripts_change_resources() {
        let mut app = App::new();
        app.add_plugins(JsPlugin).register_type::<Settings>();
        let world = app.world_mut();
        with_console(world, |runtime, _| runtime.attach_console());
        let owner = world.spawn_empty().id();
        world.insert_resource(Settings {
            volume: 1.0,
            level: 1,
            offset: 0,
            enabled: true,
            seed: 0,
            count: 0,
            title: String::new(),
            key: 'a',
            owner,
        });
        let eval = eval_console_command;
        eval(
            world,
            "var t = world.resource('Settings'); var e = world.spawn()",
        )
        .unwrap();
        world.clear_trackers();
        eval(
            world,
            "t.volume = 0.25; t.level = 200; t.offset = -7; t.enabled = false; \
             t.seed = 12345678901234567890n; t.count = 42; t.title = 'new'; t.key = 'k'; \
             t.owner = e",
        )
        .unwrap();
        assert!(world.is_resource_changed::<Settings>());
        let spawned = eval(world, "String(e)").unwrap();
        let settings = world.resource::<Settings>();
        assert_eq!(
            (
                settings.volume,
                settings.level,
                settings.offset,
                settings.enabled,
                settings.seed,
                settings.count,
                settings.title.as_str(),
                settings.key,
                settings.owner.to_string()
            ),
            (
                0.25,
                200,
                -7,
                false,
                12345678901234567890,
                42,
                "new",
                'k',
                spawned
            )
        );

        // A value that doesn't convert throws, and leaves the resource
        // unchanged.
        world.clear_trackers();
        for (source, thrown) in [
            (
                "t.level = 300",
                "RangeError: 300 isn't a safe integer that u8 holds",
            ),
            (
                "t.offset = 1.5",
                "RangeError: 1.5 isn't a safe integer that i32 holds",
            ),
            (
                "t.count = 2 ** 53",
                "RangeError: 9007199254740992 isn't a safe integer that usize holds",
            ),
            ("t.seed = 1", "TypeError: not a BigInt"),
            (
                "t.seed = -1n",
                "RangeError: the BigInt isn't one that a u64 holds",
            ),
            ("t.title = 5", "TypeError: not a string"),
            ("t.key = 'ab'", "TypeError: not a string of one character"),
            ("t.owner = t", "TypeError: not a value of the field's type"),
        ] {
            assert_eq!(first_line(eval(world, source)), thrown, "{source}");
        }
        assert!(!world.is_resource_changed::<Settings>());
        assert_eq!(world.resource::<Settings>().level, 200);

        // Typed setters convert and throw the same from optimized code.
        let hot = "(function () { for (let i = 0; i < 100000; i++) t.volume = i; \
                   return t.volume; })()";
        assert_eq!(eval(world, hot).unwrap(), "99999");
        let hot = "(function () { for (let i = 0; i < 100000; i++) t.level = i % 256; \
                   for (let i = 0; i < 100000; i++) t.level = i; })()";
        assert_eq!(
            first_line(eval(world, hot)),
            "RangeError: 256 isn't a safe integer that u8 holds"
        );
        assert_eq!(world.resource::<Settings>().level, 255);

        world.remove_resource::<Settings>();
        assert_eq!(
            first_line(eval(world, "t.volume = 1")),
            "TypeError: the resource isn't in the world"
        );
    }

    /// The runtime keeps the classes of reflected values: the entities of
    /// later calls are of the same class.
    #[test]
    fn keeps_classes_across_calls() {
        let mut app = App::new();
        app.add_plugins(JsPlugin);
        let world = app.world_mut();
        with_console(world, |runtime, _| runtime.attach_console());
        eval_console_command(world, "var kept = world.spawn()").unwrap();
        assert_eq!(
            eval_console_command(
                world,
                "Object.getPrototypeOf(kept) === Object.getPrototypeOf(world.spawn())"
            )
            .unwrap(),
            "true"
        );
    }

    /// `entityCount` is a typed getter, which reads the same once V8 has
    /// optimized the code that calls it.
    #[test]
    fn counts_entities_from_optimized_code() {
        let mut app = App::new();
        app.add_plugins(JsPlugin);
        let world = app.world_mut();
        with_console(world, |runtime, _| runtime.attach_console());
        let count = world.entity_count();
        let hot = "(function () { let count; for (let i = 0; i < 100000; i++) \
                   count = world.entityCount; return count; })()";
        assert_eq!(eval_console_command(world, hot).unwrap(), count.to_string());
    }

    /// Other contexts have no `world`.
    #[test]
    fn other_contexts_have_no_world() {
        let mut app = App::new();
        app.add_plugins(JsPlugin);
        let world = app.world_mut();
        with_console(world, |runtime, _| runtime.attach_console());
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

    /// The console has one `world`, which can access the world during each
    /// call, and only then.
    #[test]
    fn world_is_available_only_during_calls() {
        let mut app = App::new();
        app.add_plugins(JsPlugin);
        let world = app.world_mut();
        with_console(world, |runtime, _| runtime.attach_console());
        eval_console_command(world, "var kept = world").unwrap();
        assert_eq!(
            eval_console_command(world, "kept === world && typeof kept.entityCount").unwrap(),
            "number"
        );
        let unavailable = "TypeError: the world isn't available here";
        let mut runtime = world.remove_non_send::<Runtime>().unwrap();
        let console = world.remove_non_send::<Console>().unwrap();
        assert_eq!(
            runtime
                .enter(console.context(), |cx| cx.eval("world.entityCount"))
                .unwrap_err(),
            unavailable
        );
        world.insert_non_send(console);
        world.insert_non_send(runtime);
    }

    /// The console explores what its lines show, the world's host objects
    /// with the world available to them, until it's cleared.
    #[test]
    fn console_explores_values() {
        let mut app = App::new();
        app.add_plugins(JsPlugin);
        let world = app.world_mut();
        with_console(world, |runtime, _| runtime.attach_console());
        let shown = with_console(world, |runtime, console| {
            runtime.inspector().evaluate(console.inspected(), "world")
        })
        .unwrap()
        .value;
        let id = shown.object_id.unwrap();
        let properties = |world: &mut World| {
            with_console(world, |runtime, _| runtime.inspector().properties(&id))
        };
        let listed = properties(world).unwrap();
        // A host object's members, which it inherits, read when listed.
        let count = listed
            .properties
            .iter()
            .find(|property| property.name == "entityCount")
            .and_then(|property| property.value.as_ref())
            .expect("the world's members");
        assert_eq!(
            count.preview(false).text(),
            world.entity_count().to_string()
        );

        world.non_send_mut::<Runtime>().inspector().clear();
        assert!(properties(world).is_err());
    }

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
