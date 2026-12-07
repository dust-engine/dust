//! The game's JavaScript in Bevy, on top of [`dust_v8`], which doesn't know
//! Bevy.
//!
//! [`JsPlugin`] puts a [`Runtime`] in the world as a NonSend resource. V8 runs
//! a runtime only on the thread that made it, so systems reach it with
//! `NonSend<Runtime>` or `NonSendMut<Runtime>`, which Bevy runs on the thread
//! that runs the app. That is the thread that builds its plugins, and so makes
//! the runtime. Every frame, it runs the tasks V8 has queued for that thread
//! ([`Runtime::run_tasks`]), such as dropping the host objects the garbage
//! collector has freed.

use bevy::prelude::*;
pub use dust_v8::{Context, Runtime};

/// Puts a [`Runtime`] in the world, as a NonSend resource, and runs its
/// queued tasks every frame.
pub struct JsPlugin;

impl Plugin for JsPlugin {
    fn build(&self, app: &mut App) {
        app.init_non_send::<Runtime>()
            .add_systems(Last, |mut runtime: NonSendMut<Runtime>| runtime.run_tasks());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Resource, Default)]
    struct Answer(Option<String>);

    /// A system reaches the runtime through `NonSendMut`, and runs a script in
    /// it.
    #[test]
    fn systems_run_scripts() {
        let mut app = App::new();
        app.add_plugins(JsPlugin).init_resource::<Answer>();
        app.add_systems(
            Update,
            |mut runtime: NonSendMut<Runtime>, mut answer: ResMut<Answer>| {
                let context = runtime.new_context();
                answer.0 = runtime.eval(&context, "6 * 7").ok();
            },
        );
        app.update();
        assert_eq!(app.world().resource::<Answer>().0.as_deref(), Some("42"));
    }
}
