//! `globalThis.world`: the Bevy world, as scripts see it, while Rust makes it
//! available to them.

use std::borrow::Cow;
use std::rc::Rc;

use bevy::ecs::entity::Entity;
use bevy::ecs::reflect::AppTypeRegistry;
use bevy::reflect::ReflectFromPtr;
use dust_v8::{Error, Exception, Members, Scope};

use crate::Scoped;
use crate::reflect::{self, Classes, Reflected, ResourceType};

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
/// - `contains(entity)`, whether `entity` exists;
/// - `resource(name)`, the handle of the resource whose type is named `name`,
///   by its type path or, if no other registered type has it, its short one
///   (`"Time<Real>"`), which reads the resource each time a script reads it;
///   or `null` if the world doesn't have it. Throws a `TypeError` if no type
///   in the world's `AppTypeRegistry` has the name.
///
/// An entity is a reflected value ([`reflect`]), of the class `Entity`, and a
/// resource's handle one of the class of its type.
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
        members.method("despawn", |world: &World, entity: &Reflected| {
            let entity = entity
                .downcast_ref::<Entity>()
                .copied()
                .ok_or(Error::TypeError(Cow::Borrowed("not an Entity")))?;
            // Not `World::despawn`, which logs a warning if it isn't there.
            world.with_typed(|world| match world.get_entity_mut(entity) {
                Ok(entity) => {
                    entity.despawn();
                    true
                }
                Err(_) => false,
            })
        });
        members.method("contains", |world: &World, entity: &Reflected| {
            let entity = entity
                .downcast_ref::<Entity>()
                .copied()
                .ok_or(Error::TypeError(Cow::Borrowed("not an Entity")))?;
            world.with_typed(|world| world.entities().contains(entity))
        });
        members.js_method("resource", |world, cx, mut args| {
            let Some(name) = args.next().and_then(|name| name.as_string(cx)) else {
                return Err(cx.type_error("not a type's name"));
            };
            let found = world.with(cx, |world| {
                let Some(registry) = world.get_resource::<AppTypeRegistry>() else {
                    return Err("the world has no type registry".to_owned());
                };
                let registry = registry.read();
                let registration = registry
                    .get_with_type_path(&name)
                    .or_else(|| registry.get_with_short_type_path(&name));
                let Some(registration) = registration else {
                    return Err(if registry.is_ambiguous(&name) {
                        format!("more than one type is named {name}; name it by its type path")
                    } else {
                        format!("no type named {name} is registered")
                    });
                };
                let ty = registration.type_id();
                // A registration can hold another type's `ReflectFromPtr`.
                let Some(from_ptr) = registration
                    .data::<ReflectFromPtr>()
                    .filter(|from_ptr| from_ptr.type_id() == ty)
                else {
                    return Err(format!("{name} can't be read through reflection"));
                };
                let Some(id) = world.components().get_id(ty) else {
                    return Ok(None);
                };
                if world.get_resource_by_id(id).is_none() {
                    return Ok(None);
                }
                Ok(Some(ResourceType {
                    id,
                    cast: from_ptr.raw_pointer_cast(),
                    info: registration.type_info(),
                }))
            })?;
            match found {
                // SAFETY: `cast` is the resource's own type's, and a
                // `ComponentId` identifies one type in any world.
                Ok(Some(ty)) => unsafe { world.classes.resource(cx, world.scoped.clone(), ty) },
                Ok(None) => Ok(cx.null()),
                Err(message) => Err(cx.type_error(&message)),
            }
        });
    }

    /// Runs `f` with the world, or throws if it isn't available.
    fn with<'s, R>(
        &self,
        cx: &mut Scope<'s, '_>,
        f: impl FnOnce(&mut bevy::ecs::world::World) -> R,
    ) -> Result<R, Exception<'s>> {
        self.with_typed(f).map_err(|error| error.to_exception(cx))
    }

    /// Runs `f` with the world, or throws if it isn't available, from a typed
    /// member, which has no scope.
    fn with_typed<R>(&self, f: impl FnOnce(&mut bevy::ecs::world::World) -> R) -> Result<R, Error> {
        Ok(self.scoped.with(f)?)
    }
}
