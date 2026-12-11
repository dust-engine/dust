//! `globalThis.world`: the Bevy world, as scripts see it, while Rust makes it
//! available to them.

use std::rc::Rc;

use bevy::ecs::component::ComponentId;
use bevy::ecs::entity::Entity;
use bevy::ecs::reflect::{AppTypeRegistry, ReflectComponent};
use bevy::reflect::{ReflectFromPtr, TypeInfo};
use dust_v8::{Arguments, Error, Exception, Members, Scope, Value};

use crate::Scoped;
use crate::reflect::{Cast, ClassType, Classes, Root, entity_from_bits};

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
/// - `resource(name)`, the live value of the resource whose type is named
///   `name`, or `null` if the world doesn't have it;
/// - `component(name)`, the class of the component whose type is named
///   `name`, which `get`, `has` and `remove` take, and whose objects are the
///   component's live values (`t instanceof Transform`);
/// - `get(entity, Class)`, the live value of `entity`'s component of the
///   class, or `null` if it doesn't exist or doesn't have one;
/// - `has(entity, Class)`, whether `entity` exists and has a component of
///   the class;
/// - `remove(entity, Class)`, which removes `entity`'s component of the
///   class, and returns whether it had one.
///
/// A type is named by its type path or, if no other registered type has it,
/// its short one (`"Time<Real>"`); `resource` and `component` throw a
/// `TypeError` if no type in the world's `AppTypeRegistry` has the name, and
/// `component` if the type isn't reflected as a component
/// (`#[reflect(Component)]`).
///
/// An entity is a BigInt, of its bits ([`Entity::to_bits`]), which the
/// methods that take one throw a `TypeError` for if no entity has them. A
/// live value ([`reflect`]) reads its resource or component, or a field of
/// one, from the world each time.
///
/// It belongs to the context it's made in, whose live values it makes.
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
        members.method("spawn", |world: &World| {
            world.with_typed(|world| world.spawn_empty().id().to_bits())
        });
        members.method("despawn", |world: &World, entity: u64| {
            let entity = entity_from_bits(entity)?;
            // Not `World::despawn`, which logs a warning if it isn't there.
            world.with_typed(|world| match world.get_entity_mut(entity) {
                Ok(entity) => {
                    entity.despawn();
                    true
                }
                Err(_) => false,
            })
        });
        members.method("contains", |world: &World, entity: u64| {
            let entity = entity_from_bits(entity)?;
            world.with_typed(|world| world.entities().contains(entity))
        });
        members.js_method("resource", |world, cx, mut args| {
            let name = name(cx, &mut args)?;
            let found = world.with(cx, |world| {
                let ty = find_type(world, &name)?;
                let Some(id) = world.components().get_id(ty.info.type_id()) else {
                    return Ok::<_, String>(None);
                };
                Ok::<_, String>(world.get_resource_by_id(id).map(|_| (id, ty)))
            })?;
            match found {
                // SAFETY: `cast` is for the resource's own type, and a
                // `ComponentId` identifies one type in any world.
                Ok(Some((id, ty))) => unsafe {
                    let root = Root {
                        id,
                        entity: None,
                        cast: ty.cast,
                    };
                    world.classes.live(cx, world.scoped.clone(), root, ty.info)
                },
                Ok(None) => Ok(cx.null()),
                Err(message) => Err(cx.type_error(&message)),
            }
        });
        members.js_method("component", |world, cx, mut args| {
            let name = name(cx, &mut args)?;
            let ty = world.with(cx, |world| {
                let ty = find_type(world, &name)?;
                if !ty.component {
                    return Err(format!(
                        "{name} isn't reflected as a component (#[reflect(Component)])"
                    ));
                }
                Ok(ty)
            })?;
            let ty = ty.map_err(|message| cx.type_error(&message))?;
            // SAFETY: `cast` is for the type `info` describes.
            unsafe { world.classes.component(cx, ty.info, ty.cast) }
        });
        members.js_method("get", |world, cx, mut args| {
            let (entity, info, cast) = entity_and_class(cx, &mut args)?;
            match world.with(cx, |world| component_id(world, entity, info))? {
                // SAFETY: `cast` is for the component's own type, and a
                // `ComponentId` identifies one type in any world.
                Some(id) => unsafe {
                    let root = Root {
                        id,
                        entity: Some(entity),
                        cast,
                    };
                    world.classes.live(cx, world.scoped.clone(), root, info)
                },
                None => Ok(cx.null()),
            }
        });
        members.js_method("has", |world, cx, mut args| {
            let (entity, info, _) = entity_and_class(cx, &mut args)?;
            let has = world.with(cx, |world| component_id(world, entity, info).is_some())?;
            Ok(cx.boolean(has))
        });
        members.js_method("remove", |world, cx, mut args| {
            let (entity, info, _) = entity_and_class(cx, &mut args)?;
            let removed = world.with(cx, |world| {
                let Some(id) = component_id(world, entity, info) else {
                    return false;
                };
                world.entity_mut(entity).remove_by_id(id);
                true
            })?;
            Ok(cx.boolean(removed))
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

/// A registered type, as `resource(name)` and `component(name)` find it.
struct FoundType {
    info: &'static TypeInfo,
    /// The cast of its values' pointers.
    cast: Cast,
    /// Whether it's reflected as a component.
    component: bool,
}

/// The registered type named `name`, by its type path or, if no other
/// registered type has it, its short one, or what to throw.
fn find_type(world: &bevy::ecs::world::World, name: &str) -> Result<FoundType, String> {
    let Some(registry) = world.get_resource::<AppTypeRegistry>() else {
        return Err("the world has no type registry".to_owned());
    };
    let registry = registry.read();
    let registration = registry
        .get_with_type_path(name)
        .or_else(|| registry.get_with_short_type_path(name));
    let Some(registration) = registration else {
        return Err(if registry.is_ambiguous(name) {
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
    Ok(FoundType {
        info: registration.type_info(),
        cast: from_ptr.raw_pointer_cast(),
        component: registration.data::<ReflectComponent>().is_some(),
    })
}

/// The type's name a script passed first, or a `TypeError`.
fn name<'s>(cx: &mut Scope<'s, '_>, args: &mut Arguments<'s>) -> Result<String, Exception<'s>> {
    args.next()
        .and_then(|name| name.as_string(cx))
        .ok_or_else(|| cx.type_error("not a type's name"))
}

/// The entity and the component's class a script passed `get`, `has` or
/// `remove`, the class as its type and cast, or a `TypeError`.
fn entity_and_class<'s>(
    cx: &mut Scope<'s, '_>,
    args: &mut Arguments<'s>,
) -> Result<(Entity, &'static TypeInfo, Cast), Exception<'s>> {
    let entity = args
        .next()
        .and_then(Value::as_bigint)
        .ok_or_else(|| cx.type_error("argument 1 isn't a BigInt"))?;
    let entity = entity
        .to_u64()
        .ok_or_else(|| cx.type_error("argument 1 isn't an entity"))
        .and_then(|bits| entity_from_bits(bits).map_err(|error| error.to_exception(cx)))?;
    let class = args
        .next()
        .and_then(|class| class.as_class_data::<ClassType>(cx));
    match class.and_then(|class| Some((class.info, class.cast.get()?))) {
        Some((info, cast)) => Ok((entity, info, cast)),
        None => Err(
            cx.type_error("argument 2 isn't a component's class, as world.component(name) returns")
        ),
    }
}

/// The id of `entity`'s component of the type `info` describes, if `entity`
/// exists and has one.
fn component_id(
    world: &bevy::ecs::world::World,
    entity: Entity,
    info: &TypeInfo,
) -> Option<ComponentId> {
    let id = world.components().get_id(info.type_id())?;
    world.get_entity(entity).ok()?.contains_id(id).then_some(id)
}
