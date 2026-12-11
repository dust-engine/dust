//! `globalThis.world`: the Bevy world, as the console's scripts see it.

use std::rc::Rc;

use bevy::ecs::component::ComponentId;
use bevy::ecs::entity::Entity;
use bevy::ecs::reflect::{AppTypeRegistry, ReflectComponent};
use bevy::ecs::world::World;
use bevy::reflect::{ReflectFromPtr, TypeInfo};
use dust_v8::{Arguments, Error, Exception, Members, Scope, Value};

use crate::Scoped;
use crate::reflect::{Cast, Classes, LiveClassData, Root, entity_from_bits};

/// The Rust value of `globalThis.world`, whose class is named `World`.
///
/// It can use the world only while Rust lends it through the `Scoped` they
/// share, as [`with_console`](crate::with_console) does, and throws a
/// `TypeError` otherwise, or while the world is borrowed already, as when Rust
/// calls a script's getter that uses it.
///
/// Its members:
///
/// - `entityCount`, the number of entities;
/// - `spawn()`, which spawns an entity without components and returns it;
/// - `despawn(entity)`, which despawns `entity`, and returns whether it
///   existed;
/// - `contains(entity)`, whether `entity` exists;
/// - `resource(name)`, the live value of the resource whose type is named
///   `name`, or `null` if the world doesn't have one;
/// - `component(name)`, the class of the component whose type is named
///   `name`, whose objects are its live values (`t instanceof Transform`);
/// - `get(entity, Class)`, the live value of `entity`'s component of the
///   class, or `null` if it doesn't exist or doesn't have one;
/// - `has(entity, Class)`, whether `entity` exists and has a component of the
///   class;
/// - `remove(entity, Class)`, which removes `entity`'s component of the
///   class, and returns whether it had one.
///
/// A type is named by its type path, or by its short type path if no other
/// registered type has the same one (`"Time<Real>"`). `resource` and
/// `component` throw a `TypeError` if no type in the world's
/// `AppTypeRegistry` has the name, and `component` also if the type isn't
/// reflected as a component (`#[reflect(Component)]`).
///
/// An entity is a BigInt of its bits ([`Entity::to_bits`]). The methods that
/// take one throw a `TypeError` for bits that aren't an entity's.
pub(crate) struct ScriptWorld {
    /// The world, while Rust lends it.
    scoped: Rc<Scoped<World>>,
    classes: Rc<Classes>,
}

impl ScriptWorld {
    pub(crate) fn new(scoped: Rc<Scoped<World>>, classes: Rc<Classes>) -> ScriptWorld {
        ScriptWorld { scoped, classes }
    }

    pub(crate) fn members(members: &mut Members<ScriptWorld>) {
        members.getter("entityCount", |this: &ScriptWorld| {
            this.with_world(|world| world.entity_count())
        });
        members.method("spawn", |this: &ScriptWorld| {
            this.with_world(|world| world.spawn_empty().id().to_bits())
        });
        members.method("despawn", |this: &ScriptWorld, entity: u64| {
            let entity = entity_from_bits(entity)?;
            // Not `World::despawn`, which logs a warning if it isn't there.
            this.with_world(|world| match world.get_entity_mut(entity) {
                Ok(entity) => {
                    entity.despawn();
                    true
                }
                Err(_) => false,
            })
        });
        members.method("contains", |this: &ScriptWorld, entity: u64| {
            let entity = entity_from_bits(entity)?;
            this.with_world(|world| world.entities().contains(entity))
        });
        members.js_method("resource", |this, cx, mut args| {
            let name = type_name_argument(cx, &mut args)?;
            let found = this.with_world_or_throw(cx, |world| {
                let ty = find_type(world, &name)?;
                let Some(id) = world.components().get_id(ty.info.type_id()) else {
                    return Ok::<_, String>(None);
                };
                Ok(world.get_resource_by_id(id).map(|_| (id, ty)))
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
                    this.classes.live(cx, this.scoped.clone(), root, ty.info)
                },
                Ok(None) => Ok(cx.null()),
                Err(message) => Err(cx.type_error(&message)),
            }
        });
        members.js_method("component", |this, cx, mut args| {
            let name = type_name_argument(cx, &mut args)?;
            let ty = this.with_world_or_throw(cx, |world| {
                let ty = find_type(world, &name)?;
                if !ty.is_component {
                    return Err(format!(
                        "{name} isn't reflected as a component (#[reflect(Component)])"
                    ));
                }
                Ok(ty)
            })?;
            let ty = ty.map_err(|message| cx.type_error(&message))?;
            // SAFETY: `cast` is for the type `info` describes.
            unsafe { this.classes.component(cx, ty.info, ty.cast) }
        });
        members.js_method("get", |this, cx, mut args| {
            let (entity, info, cast) = entity_and_class_arguments(cx, &mut args)?;
            match this.with_world_or_throw(cx, |world| component_id(world, entity, info))? {
                // SAFETY: `cast` is for the component's own type, and a
                // `ComponentId` identifies one type in any world.
                Some(id) => unsafe {
                    let root = Root {
                        id,
                        entity: Some(entity),
                        cast,
                    };
                    this.classes.live(cx, this.scoped.clone(), root, info)
                },
                None => Ok(cx.null()),
            }
        });
        members.js_method("has", |this, cx, mut args| {
            let (entity, info, _) = entity_and_class_arguments(cx, &mut args)?;
            let has =
                this.with_world_or_throw(cx, |world| component_id(world, entity, info).is_some())?;
            Ok(cx.boolean(has))
        });
        members.js_method("remove", |this, cx, mut args| {
            let (entity, info, _) = entity_and_class_arguments(cx, &mut args)?;
            let removed = this.with_world_or_throw(cx, |world| {
                let Some(id) = component_id(world, entity, info) else {
                    return false;
                };
                world.entity_mut(entity).remove_by_id(id);
                true
            })?;
            Ok(cx.boolean(removed))
        });
    }

    /// Runs `f` with the world, or returns the error to throw if it isn't
    /// available. For typed members, which have no scope to throw with.
    fn with_world<R>(&self, f: impl FnOnce(&mut World) -> R) -> Result<R, Error> {
        Ok(self.scoped.with(f)?)
    }

    /// Runs `f` with the world, or throws if it isn't available.
    fn with_world_or_throw<'s, R>(
        &self,
        cx: &mut Scope<'s, '_>,
        f: impl FnOnce(&mut World) -> R,
    ) -> Result<R, Exception<'s>> {
        self.with_world(f).map_err(|error| error.to_exception(cx))
    }
}

/// A registered type, as `resource(name)` and `component(name)` find it.
struct FoundType {
    info: &'static TypeInfo,
    /// The cast of pointers to its values.
    cast: Cast,
    /// Whether it's reflected as a component.
    is_component: bool,
}

/// The registered type named `name`, or what to throw.
fn find_type(world: &World, name: &str) -> Result<FoundType, String> {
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
        is_component: registration.data::<ReflectComponent>().is_some(),
    })
}

/// The type name a script passed as the first argument, or a `TypeError`.
fn type_name_argument<'s>(
    cx: &mut Scope<'s, '_>,
    args: &mut Arguments<'s>,
) -> Result<String, Exception<'s>> {
    args.next()
        .and_then(|name| name.as_string(cx))
        .ok_or_else(|| cx.type_error("not a type's name"))
}

/// The entity and the component class a script passed `get`, `has` or
/// `remove`, the class as its type and cast; or a `TypeError`.
fn entity_and_class_arguments<'s>(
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
        .and_then(|class| class.as_class_data::<LiveClassData>(cx));
    match class.and_then(|class| Some((class.info, class.cast.get()?))) {
        Some((info, cast)) => Ok((entity, info, cast)),
        None => Err(
            cx.type_error("argument 2 isn't a component's class, as world.component(name) returns")
        ),
    }
}

/// The id of `entity`'s component of the type `info` describes, if `entity`
/// exists and has one.
fn component_id(world: &World, entity: Entity, info: &TypeInfo) -> Option<ComponentId> {
    let id = world.components().get_id(info.type_id())?;
    world.get_entity(entity).ok()?.contains_id(id).then_some(id)
}
