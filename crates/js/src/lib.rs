//! The game's JavaScript in Bevy, on top of [`dust_v8`], which doesn't know
//! Bevy.
//!
//! [`JsPlugin`] puts two NonSend resources in the world:
//!
//! - the [`Runtime`], a [`dust_v8::Runtime`] with this crate's classes. V8 runs
//!   a runtime only on the thread that made it, and Bevy runs NonSend systems
//!   on the thread that built the app, which made the runtime. The plugin runs
//!   the runtime's queued tasks every frame ([`Runtime::run_tasks`]), among
//!   them the garbage collector's, which drop the host objects it freed.
//! - the [`Console`], the console's context. Its scripts can use the world,
//!   as `globalThis.world` (`world`), during [`with_console`].
//!
//! While a console is attached ([`Runtime::attach_console`]), scripts' calls
//! to `console`, such as `console.log`, are logged through `tracing` with the
//! target [`TARGET`] (`console`).
//!
//! Scripts see Rust values through Bevy's reflection (`reflect`).

// libtest's benchmarks, in `reflect`'s tests.
#![cfg_attr(test, feature(test))]

#[cfg(test)]
extern crate test;

mod console;
mod reflect;
mod scoped;
mod world;

#[cfg(test)]
mod tests;

use std::rc::Rc;

use bevy::prelude::*;
pub use console::{REPLAY_TARGET, TARGET, take_logged_parts};
use dust_v8::{Access, Scope};
pub use dust_v8::{
    Context, Evaluation, InspectedContext, ObjectId, Part, Properties, RemoteObject, Style, Styled,
};
pub use scoped::{Scoped, WorldUnavailable};

/// The game's JavaScript runtime: a [`dust_v8::Runtime`], with the classes of
/// reflected values made in it (`reflect`). [`JsPlugin`] puts one in the
/// world, as a NonSend resource.
pub struct Runtime {
    runtime: dust_v8::Runtime,
    /// The classes of reflected values, each made the first time a script
    /// sees a value of its type.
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

    /// The runtime's inspector. Attach consoles with
    /// [`Runtime::attach_console`], which counts them, rather than with the
    /// inspector's own `attach`.
    pub fn inspector(&mut self) -> dust_v8::Inspector<'_> {
        self.runtime.inspector()
    }

    /// Attaches a console, as opening a browser's DevTools does: DevTools'
    /// console while its tab is shown, or a dustctl connection.
    ///
    /// While any console is attached, scripts' calls to `console` are logged,
    /// starting with those V8 kept from before ([`dust_v8::Inspector::attach`]),
    /// and the values they show stay alive for the consoles to explore, until
    /// a console is cleared. Detach each console with
    /// [`Runtime::detach_console`].
    pub fn attach_console(&mut self) {
        self.consoles += 1;
        if self.consoles == 1 {
            self.runtime.inspector().attach();
        }
    }

    /// Detaches a console that [`Runtime::attach_console`] attached. Once
    /// none is attached, the values kept for them are released, and V8 keeps
    /// the last 1000 calls to `console` for the next console.
    pub fn detach_console(&mut self) {
        self.consoles = self.consoles.saturating_sub(1);
        if self.consoles == 0 {
            self.runtime.inspector().detach();
        }
    }

    /// Makes a context, as [`dust_v8::Runtime::new_context`] does, whose
    /// `console` is logged while a console is attached.
    pub fn new_context(&mut self) -> Context {
        self.new_inspected_context().0
    }

    /// Makes a context whose `console` is logged, and the inspector's handle
    /// to it, through which a console evaluates lines in it.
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

    /// Runs the tasks V8 has queued for the runtime's thread
    /// ([`dust_v8::Runtime::run_tasks`]).
    pub fn run_tasks(&mut self) {
        self.runtime.run_tasks();
    }

    /// Has the garbage collector free all it can, now
    /// ([`dust_v8::Runtime::collect_garbage`]).
    pub fn collect_garbage(&mut self) {
        self.runtime.collect_garbage();
    }
}

impl Default for Runtime {
    fn default() -> Runtime {
        Runtime::new()
    }
}

/// Puts a [`Runtime`] and the [`Console`] in the world, as NonSend resources,
/// and runs the runtime's queued tasks every frame.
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

/// The console's context, a NonSend resource. Its `world` works only during
/// [`with_console`].
pub struct Console {
    /// Kept here, as the inspector holds the context only weakly.
    context: Context,
    /// The inspector's handle to `context`, in which it evaluates lines.
    inspected: InspectedContext,
    /// The world, lent to the context's `world` during [`with_console`].
    world: Rc<Scoped<World>>,
}

impl Console {
    fn new(runtime: &mut Runtime) -> Self {
        let (context, inspected) = runtime.new_inspected_context();
        let scoped = Rc::new(Scoped::default());
        let object = world::ScriptWorld::new(scoped.clone(), runtime.classes.clone());
        runtime
            .enter(&context, |cx| {
                // The object works without its class once made.
                let class = cx.class("World", world::ScriptWorld::members);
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
    /// ([`Runtime::enter`]). Its `world` works only in [`with_console`].
    pub fn context(&self) -> &Context {
        &self.context
    }

    /// The inspector's handle to the console's context, in which it evaluates
    /// the console's lines ([`dust_v8::Inspector::evaluate`]).
    pub fn inspected(&self) -> &InspectedContext {
        &self.inspected
    }
}

/// Runs `f` with the runtime and the console, lending the world to the
/// console's `world` and to host objects' members for the duration of the
/// call. Run in it anything that may run scripts or read host objects:
/// evaluating the console's lines, listing properties, calling getters, and
/// attaching a console, whose replay previews the values it shows.
///
/// The runtime and the console are taken out of the world during the call.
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

/// Evaluates `source` in the console's context, in [`with_console`], and
/// returns its value as text, or what it threw, or why it couldn't finish,
/// such as when no console is attached.
pub fn eval_console_command(world: &mut World, source: &str) -> Result<String, String> {
    let evaluation = with_console(world, |runtime, console| {
        runtime.inspector().evaluate(console.inspected(), source)
    })?;
    match evaluation.thrown {
        true => Err(evaluation.text()),
        false => Ok(evaluation.text()),
    }
}
