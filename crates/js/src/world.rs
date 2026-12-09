//! `globalThis.world`: the Bevy world, as scripts see it, while Rust makes it
//! available to them.

use std::borrow::Cow;
use std::rc::Rc;

use bevy::ecs::entity::Entity;
use dust_v8::{Arguments, Error, Exception, Members, Scope};

use crate::Scoped;
use crate::reflect::{self, Classes, Reflected};

/// What a script that uses the world when it isn't available throws.
const UNAVAILABLE: &str = "the world isn't available here";

/// The Bevy world, for scripts. Its class is named `World`
/// ([`JsPlugin`](crate::JsPlugin)), so that a console shows it as `#<World>`.
/// It can access the world only while Rust sets it in the `Scoped` they share,
/// as the console does for each line, and throws a `TypeError` otherwise, or
/// while the world is borrowed already, as when Rust reads a script's getter
/// that uses it.
///
/// Its members:
///
/// - `entityCount`, the number of entities;
/// - `spawn()`, which spawns an entity without components, and returns it;
/// - `despawn(entity)`, which despawns `entity`, and returns whether it was
///   there to despawn;
/// - `contains(entity)`, whether `entity` exists.
///
/// An entity is a reflected value ([`reflect`]), of the class `Entity`.
pub(crate) struct World {
    /// The world, while Rust sets it.
    scoped: Rc<Scoped<bevy::ecs::world::World>>,
    /// The runtime's classes of reflected values, such as entities.
    classes: Rc<Classes>,
}

impl World {
    pub(crate) fn new(scoped: Rc<Scoped<bevy::ecs::world::World>>, classes: Rc<Classes>) -> World {
        World { scoped, classes }
    }

    /// The members of its class.
    pub(crate) fn members(members: &mut Members<World>) {
        members.getter("entityCount", |world: &World| {
            world.with_typed(|world| world.entity_count())
        });
        members.js_method("spawn", |world, cx, _| {
            let entity = world.with(cx, |world| world.spawn_empty().id())?;
            reflect::to_js(cx, &world.classes, &entity)
        });
        members.js_method("despawn", |world, cx, args| {
            let entity = entity(cx, args)?;
            // Not `World::despawn`, which logs a warning if it isn't there.
            let despawned = world.with(cx, |world| match world.get_entity_mut(entity) {
                Ok(entity) => {
                    entity.despawn();
                    true
                }
                Err(_) => false,
            })?;
            Ok(cx.boolean(despawned))
        });
        members.js_method("contains", |world, cx, args| {
            let entity = entity(cx, args)?;
            let contains = world.with(cx, |world| world.entities().contains(entity))?;
            Ok(cx.boolean(contains))
        });
    }

    /// Runs `f` with the world, or throws if it isn't available.
    fn with<'s, R>(
        &self,
        cx: &mut Scope<'s, '_>,
        f: impl FnOnce(&mut bevy::ecs::world::World) -> R,
    ) -> Result<R, Exception<'s>> {
        self.scoped
            .with(f)
            .ok_or_else(|| cx.type_error(UNAVAILABLE))
    }

    /// Runs `f` with the world, or throws if it isn't available, from a typed
    /// member, which has no scope.
    fn with_typed<R>(&self, f: impl FnOnce(&mut bevy::ecs::world::World) -> R) -> Result<R, Error> {
        self.scoped
            .with(f)
            .ok_or(Error::TypeError(Cow::Borrowed(UNAVAILABLE)))
    }
}

/// The entity a script passed first, or a `TypeError` if it's not one.
fn entity<'s>(cx: &mut Scope<'s, '_>, mut args: Arguments<'s>) -> Result<Entity, Exception<'s>> {
    args.next()
        .and_then(|value| value.as_host::<Reflected>(cx))
        .and_then(Reflected::downcast_ref::<Entity>)
        .copied()
        .ok_or_else(|| cx.type_error("not an Entity"))
}
