//! `globalThis.world`: the Bevy world, as scripts see it, while Rust lends it
//! to them.

use dust_v8::{HostObject, Key, Scope, Thrown, Value};

use crate::Lent;

/// The Bevy world, for scripts. Named `World` so that a console shows it as
/// `#<World>`. It reaches the world only while Rust lends it to its `Lent`,
/// and throws a `TypeError` otherwise, or while it's in use, as when a
/// script's getter that Rust reads touches it.
pub(crate) struct World(pub(crate) Lent<bevy::ecs::world::World>);

impl World {
    /// Runs `f` with the lent world, or throws if it isn't available.
    fn with<'s, R>(
        &self,
        cx: &mut Scope<'s, '_>,
        f: impl FnOnce(&mut bevy::ecs::world::World) -> R,
    ) -> Result<R, Thrown<'s>> {
        self.0
            .with(f)
            .ok_or_else(|| cx.type_error("the world isn't available here"))
    }
}

impl HostObject for World {
    fn get<'s>(
        &self,
        cx: &mut Scope<'s, '_>,
        key: Key<'_>,
    ) -> Result<Option<Value<'s>>, Thrown<'s>> {
        match key {
            Key::Name("entityCount") => {
                let count = self.with(cx, |world| world.entity_count())?;
                Ok(Some(cx.number(f64::from(count))))
            }
            _ => Ok(None),
        }
    }

    fn keys<'s>(&self, _: &mut Scope<'s, '_>) -> Result<Vec<String>, Thrown<'s>> {
        Ok(vec!["entityCount".to_owned()])
    }
}
