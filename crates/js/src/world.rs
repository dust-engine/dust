//! `globalThis.world`: the Bevy world, as scripts see it, while Rust makes it
//! available to them.

use dust_v8::{Exception, HostInterceptor, Key, Scope, Value};

use crate::Scoped;

/// The Bevy world, for scripts. Its class is named `World`
/// ([`JsPlugin`](crate::JsPlugin)), so that a console shows it as `#<World>`.
/// It can access the world only while Rust sets it in its `Scoped`, and
/// throws a `TypeError` otherwise, or while the world is borrowed already, as
/// when Rust reads a script's getter that uses it.
pub(crate) struct World(pub(crate) Scoped<bevy::ecs::world::World>);

impl World {
    /// Runs `f` with the world, or throws if it isn't available.
    fn with<'s, R>(
        &self,
        cx: &mut Scope<'s, '_>,
        f: impl FnOnce(&mut bevy::ecs::world::World) -> R,
    ) -> Result<R, Exception<'s>> {
        self.0
            .with(f)
            .ok_or_else(|| cx.type_error("the world isn't available here"))
    }
}

impl HostInterceptor for World {
    const INTERCEPT_NAMED_GET: bool = true;
    const INTERCEPT_NAMED_KEYS: bool = true;

    fn get<'s>(
        &self,
        cx: &mut Scope<'s, '_>,
        key: Key<'_>,
    ) -> Result<Option<Value<'s>>, Exception<'s>> {
        match key {
            Key::Name("entityCount") => {
                let count = self.with(cx, |world| world.entity_count())?;
                Ok(Some(cx.number(f64::from(count))))
            }
            _ => Ok(None),
        }
    }

    fn keys<'s>(&self, _: &mut Scope<'s, '_>) -> Result<Vec<String>, Exception<'s>> {
        Ok(vec!["entityCount".to_owned()])
    }
}
