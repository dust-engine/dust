//! Scripts using the world through the console.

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
        eval_console_command(world, "Object.keys(Object.getPrototypeOf(world)).join()").unwrap(),
        "entityCount"
    );
    // The runtime and the console are back in the world.
    assert!(world.get_non_send::<Runtime>().is_some());
    assert!(world.get_non_send::<Console>().is_some());
}

/// Scripts spawn and despawn entities, which are BigInts of their bits,
/// and can keep them across calls.
#[test]
fn scripts_handle_entities() {
    let mut app = App::new();
    app.add_plugins(JsPlugin);
    let world = app.world_mut();
    with_console(world, |runtime, _| runtime.attach_console());
    eval_console_command(world, "var e = world.spawn()").unwrap();
    assert_eq!(eval_console_command(world, "typeof e").unwrap(), "bigint");
    let bits = eval_console_command(world, "String(e)").unwrap();
    let spawned = Entity::from_bits(bits.parse().unwrap());
    assert!(
        world.entities().contains(spawned),
        "{spawned} isn't in the world"
    );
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
    assert!(!world.entities().contains(spawned));
    // Fast methods, which take only BigInts.
    for source in [
        "world.despawn()",
        "world.despawn({})",
        "world.despawn(1)",
        "world.contains()",
        "world.contains('1')",
    ] {
        assert_eq!(
            first_line(eval_console_command(world, source)),
            "TypeError: argument 1 isn't a BigInt",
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
        format!(
            "Score {{points: 3, ratio: 0.5, name: 'hi', owner: {}n}}",
            owner.to_bits()
        )
    );
    assert_eq!(
        eval(world, "[s.points, s.ratio, s.name, s.owner].join()").unwrap(),
        format!("3,0.5,hi,{}", owner.to_bits())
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
            "[s.equals(world.resource('Score')), s.owner === world.resource('Score').owner]\
             .join()"
        )
        .unwrap(),
        "true,true"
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
            settings.owner.to_bits().to_string()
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
        ("t.seed = 1", "TypeError: argument 1 isn't a BigInt"),
        ("t.title = 5", "TypeError: not a string"),
        ("t.key = 'ab'", "TypeError: not a string of one character"),
        ("t.owner = t", "TypeError: argument 1 isn't a BigInt"),
        ("t.owner = 0n", "TypeError: 0n isn't an entity"),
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

#[derive(Reflect, Clone, Copy, PartialEq, Debug)]
enum Light {
    Off,
    Dim,
    Bright,
}

#[derive(Reflect, Clone, Copy, PartialEq, Debug)]
enum Shape {
    Dot,
    Circle { radius: f32 },
}

#[derive(Resource, Reflect)]
struct Lantern {
    light: Light,
    shape: Shape,
    anchor: Option<Point>,
    level: Option<u8>,
}

/// Fieldless enums are their variants' names, which scripts assign;
/// `Option`s are `null` or their values, which scripts assign or replace
/// with `null`; and other enums are objects of their classes.
#[test]
fn scripts_use_enums() {
    let mut app = App::new();
    app.add_plugins(JsPlugin).register_type::<Lantern>();
    let world = app.world_mut();
    with_console(world, |runtime, _| runtime.attach_console());
    world.insert_resource(Lantern {
        light: Light::Dim,
        shape: Shape::Circle { radius: 2.0 },
        anchor: Some(Point { x: 1.0, y: 2.0 }),
        level: None,
    });
    let eval = eval_console_command;
    eval(world, "var l = world.resource('Lantern'); var a = l.anchor").unwrap();
    for (source, result) in [
        ("typeof l.light + ' ' + l.light", "string Dim"),
        ("l.shape.variant", "Circle"),
        ("String(l.shape)", "Circle { radius: 2.0 }"),
        ("a.x + a.y", "3"),
        ("l.level", "null"),
    ] {
        assert_eq!(eval(world, source).as_deref(), Ok(result), "{source}");
    }

    world.clear_trackers();
    eval(world, "l.light = 'Bright'; l.level = 7; a.y = 5").unwrap();
    assert!(world.is_resource_changed::<Lantern>());
    let lamp = world.resource::<Lantern>();
    assert_eq!(
        (lamp.light, lamp.anchor, lamp.level),
        (Light::Bright, Some(Point { x: 1.0, y: 5.0 }), Some(7))
    );

    eval(world, "l.anchor = null; l.level = undefined").unwrap();
    let lamp = world.resource::<Lantern>();
    assert_eq!((lamp.anchor, lamp.level), (None, None));
    assert_eq!(
        first_line(eval(world, "a.x")),
        "TypeError: the Option is None, not Some"
    );
    eval(world, "var p = world.resource('Lantern'); l.anchor = a").unwrap_err();
    world.resource_mut::<Lantern>().anchor = Some(Point { x: 3.0, y: 4.0 });
    eval(world, "l.shape = world.resource('Lantern').shape").unwrap();
    assert_eq!(eval(world, "a.x").as_deref(), Ok("3"));

    world.clear_trackers();
    for (source, thrown) in [
        (
            "l.light = 'Dark'",
            "TypeError: 'Dark' isn't a variant of Light",
        ),
        ("l.light = 1", "TypeError: not a string"),
        (
            "l.level = 300",
            "RangeError: 300 isn't a safe integer that u8 holds",
        ),
        ("l.level = '1'", "TypeError: not a number"),
        ("l.anchor = 1", "TypeError: not a value of the field's type"),
        ("l.anchor = {}", "TypeError: the Point's x is missing"),
        (
            "l.shape = 'Circle'",
            "TypeError: Circle has fields: assign an object whose variant is 'Circle'",
        ),
    ] {
        assert_eq!(first_line(eval(world, source)), thrown, "{source}");
    }
    assert!(!world.is_resource_changed::<Lantern>());
}

#[derive(Reflect, Clone, Copy, PartialEq, Debug)]
enum Brush {
    Off,
    Round { radius: f32, soft: bool },
    Square { radius: u8 },
    Stamp(Point, f32),
}

#[derive(Reflect, Clone, Copy, PartialEq, Debug)]
struct Pair(f32, u8);

#[derive(Resource, Reflect)]
struct Canvas {
    brush: Brush,
    pair: Pair,
    tuple: (f32, bool),
    size: Option<Pair>,
}

#[derive(Resource, Reflect, Clone, Copy, PartialEq, Debug)]
enum Tool {
    Pen,
    Eraser { width: f32 },
}

#[derive(Component, Reflect)]
#[reflect(Component)]
struct Owner(Entity);

/// The fields of enums' variants, tuple structs and tuples are accessors
/// of nested values and roots, which throw while the enum has another
/// variant; and fields take objects of their fields, an enum's with its
/// `variant`.
#[test]
fn scripts_use_data_enums() {
    let mut app = App::new();
    app.add_plugins(JsPlugin)
        .register_type::<Canvas>()
        .register_type::<Tool>()
        .register_type::<Owner>();
    let world = app.world_mut();
    with_console(world, |runtime, _| runtime.attach_console());
    world.insert_resource(Canvas {
        brush: Brush::Round {
            radius: 2.0,
            soft: true,
        },
        pair: Pair(1.5, 2),
        tuple: (0.5, true),
        size: None,
    });
    world.insert_resource(Tool::Eraser { width: 2.0 });
    let owner = world.spawn_empty().id();
    let owned = world.spawn(Owner(owner)).id();
    let eval = eval_console_command;
    eval(
        world,
        &format!(
            "var c = world.resource('Canvas'); var b = c.brush; \
             var t = world.resource('Tool'); var o = world.get({}, world.component('Owner'))",
            bigint(owned)
        ),
    )
    .unwrap();
    let canvas = |world: &World| {
        let canvas = world.resource::<Canvas>();
        (canvas.brush, canvas.pair, canvas.tuple, canvas.size)
    };
    // A console's preview shows an enum's or a tuple struct's own fields.
    let owner_preview = format!("Owner {{0: {}}}", bigint(owner));
    for (source, result) in [
        ("t", "Tool {variant: 'Eraser', width: 2}"),
        ("o", &owner_preview),
    ] {
        assert_eq!(eval(world, source).as_deref(), Ok(result), "{source}");
    }
    for (source, result) in [
        ("[b.variant, b.radius, b.soft].join()", "Round,2,true"),
        (
            "Object.keys(Object.getPrototypeOf(b)).join()",
            "0,1,radius,soft,variant",
        ),
        ("(b.radius = 3, c.brush.radius)", "3"),
        (
            "[c.pair[0], c.pair[1], c.tuple[0], c.tuple[1]].join()",
            "1.5,2,0.5,true",
        ),
        ("[t.variant, t.width].join()", "Eraser,2"),
        ("o[0]", &bigint(owner)),
    ] {
        assert_eq!(eval(world, source).as_deref(), Ok(result), "{source}");
    }

    eval(
        world,
        "c.brush = { variant: 'Square', radius: 4 }; c.pair[1] = 9; c.tuple = [2, false]; \
         c.size = [3, 4]",
    )
    .unwrap();
    assert_eq!(
        canvas(world),
        (
            Brush::Square { radius: 4 },
            Pair(1.5, 9),
            (2.0, false),
            Some(Pair(3.0, 4))
        )
    );
    for (source, result) in [
        ("typeof b.radius + ' ' + b.radius", "number 4"),
        ("c.size[1]", "4"),
        ("(b.radius = 5, b.radius)", "5"),
    ] {
        assert_eq!(eval(world, source).as_deref(), Ok(result), "{source}");
    }

    // Objects of the enum's variant, and of tuples, write their fields,
    // from optimized code too, all or none.
    eval(
        world,
        "(function () { for (let i = 0; i < 100000; i++) { \
         c.brush = { variant: 'Square', radius: i & 255 }; c.pair = [i, 1]; } })()",
    )
    .unwrap();
    assert_eq!(
        (canvas(world).0, canvas(world).1),
        (Brush::Square { radius: 159 }, Pair(99999.0, 1))
    );
    world.clear_trackers();
    for (source, thrown) in [
        (
            "c.brush = { variant: 'Square', radius: 300 }",
            "RangeError: 300 isn't a safe integer that u8 holds",
        ),
        (
            "c.pair = [7, -1]",
            "RangeError: -1 isn't a safe integer that u8 holds",
        ),
        ("c.pair = [7]", "TypeError: the Pair's 1 is missing"),
    ] {
        assert_eq!(first_line(eval(world, source)), thrown, "{source}");
    }
    assert!(!world.is_resource_changed::<Canvas>());
    assert_eq!(canvas(world).1, Pair(99999.0, 1));

    eval(
        world,
        "c.brush = { variant: 'Stamp', 0: { x: 1, y: 2 }, 1: 0.5 }; b[0].y = 7",
    )
    .unwrap();
    assert_eq!(canvas(world).0, Brush::Stamp(Point { x: 1.0, y: 7.0 }, 0.5));
    eval(
        world,
        "c.brush = { variant: 'Round', radius: b[1], soft: false }",
    )
    .unwrap();
    assert_eq!(
        canvas(world).0,
        Brush::Round {
            radius: 0.5,
            soft: false
        }
    );
    eval(world, "b.variant = 'Off'").unwrap();
    assert_eq!(canvas(world).0, Brush::Off);

    eval(world, "t.width = 3").unwrap();
    assert_eq!(*world.resource::<Tool>(), Tool::Eraser { width: 3.0 });
    eval(world, "t.variant = 'Pen'").unwrap();
    assert_eq!(*world.resource::<Tool>(), Tool::Pen);
    eval(world, &format!("o[0] = {}", bigint(owned))).unwrap();
    assert_eq!(world.get::<Owner>(owned).unwrap().0, owned);

    world.clear_trackers();
    for (source, thrown) in [
        ("b.radius", "TypeError: the Brush is Off, not Round"),
        ("b[0]", "TypeError: the Brush is Off, not Stamp"),
        ("b.soft = true", "TypeError: the Brush is Off, not Round"),
        ("t.width", "TypeError: the Tool is Pen, not Eraser"),
        (
            "c.brush = { variant: 'Round', radius: 1 }",
            "TypeError: the Brush's soft is missing",
        ),
        (
            "c.brush = { variant: 'Oval' }",
            "TypeError: 'Oval' isn't a variant of Brush",
        ),
        (
            "c.brush = {}",
            "TypeError: not a variant's name, or an object whose variant is one",
        ),
        (
            "b.variant = 'Square'",
            "TypeError: Square has fields: assign an object whose variant is 'Square'",
        ),
        ("t.variant = 1", "TypeError: not a string"),
        (
            "c.brush = { variant: 'Square', radius: 300 }",
            "RangeError: 300 isn't a safe integer that u8 holds",
        ),
    ] {
        assert_eq!(first_line(eval(world, source)), thrown, "{source}");
    }
    assert!(!world.is_resource_changed::<Canvas>());
    assert!(!world.is_resource_changed::<Tool>());
}

#[derive(Reflect, Clone, Copy, PartialEq, Debug)]
struct Point {
    x: f32,
    y: f32,
}

#[derive(Component, Reflect)]
#[reflect(Component)]
struct Body {
    position: Point,
    mass: f32,
    tag: String,
}

/// A struct nested in a component is an object of its type's class, which
/// reads and writes the component each time, and compares and assigns as
/// a reflected value does.
#[test]
fn scripts_use_nested_values() {
    let mut app = App::new();
    app.add_plugins(JsPlugin).register_type::<Body>();
    let world = app.world_mut();
    with_console(world, |runtime, _| runtime.attach_console());
    let body = |x| Body {
        position: Point { x, y: 2.0 },
        mass: 1.0,
        tag: String::new(),
    };
    let first = world.spawn(body(1.0)).id();
    let second = world.spawn(body(5.0)).id();
    let eval = eval_console_command;
    eval(
        world,
        &format!(
            "var Body = world.component('Body'); var a = world.get({}, Body); \
             var b = world.get({}, Body); var p = a.position",
            bigint(first),
            bigint(second)
        ),
    )
    .unwrap();
    for (source, result) in [
        ("p.constructor.name", "Point"),
        ("p.constructor === b.position.constructor", "true"),
        ("p === a.position", "false"),
        ("Object.keys(Object.getPrototypeOf(p)).join()", "x,y"),
        ("String(p)", "dust_js::tests::Point { x: 1.0, y: 2.0 }"),
        ("p.equals(a.position)", "true"),
        ("p.equals(b.position)", "false"),
        ("a.equals(b)", "false"),
        ("(p.x = 3, a.position.x)", "3"),
    ] {
        assert_eq!(eval(world, source).as_deref(), Ok(result), "{source}");
    }
    assert_eq!(world.get::<Body>(first).unwrap().position.x, 3.0);

    eval(world, "b.position = { x: 8, y: 9 }").unwrap();
    assert_eq!(
        world.get::<Body>(second).unwrap().position,
        Point { x: 8.0, y: 9.0 }
    );
    assert_eq!(
        first_line(eval(world, "b.position = { x: 1 }")),
        "TypeError: the Point's y is missing"
    );
    eval(world, "b.position = p").unwrap();
    assert_eq!(world.get::<Body>(second).unwrap().position.x, 3.0);
    assert!(eval(world, "a.equals(b)").is_ok_and(|equal| equal == "true"));
    assert_eq!(
        first_line(eval(world, "a.position = a")),
        "TypeError: not a value of the field's type"
    );

    world.despawn(first);
    assert_eq!(
        first_line(eval(world, "p.x")),
        "TypeError: the entity doesn't exist"
    );
}

/// Each context has the classes of nested values, made the first time it
/// needs them.
#[test]
fn nested_values_work_in_each_context() {
    let mut app = App::new();
    app.add_plugins(JsPlugin).register_type::<Body>();
    let world = app.world_mut();
    let entity = world
        .spawn(Body {
            position: Point { x: 1.0, y: 2.0 },
            mass: 1.0,
            tag: String::new(),
        })
        .id();
    let mut runtime = world.remove_non_send::<Runtime>().unwrap();
    let consoles = [Console::new(&mut runtime), Console::new(&mut runtime)];
    let source = format!(
        "world.get({}, world.component('Body')).position.y",
        bigint(entity)
    );
    for console in &consoles {
        let read = console.world.set(world, || {
            runtime.enter(&console.context, |cx| cx.eval(&source))
        });
        assert_eq!(read.as_deref(), Ok("2"));
    }
}

#[derive(Component, Reflect)]
#[reflect(Component)]
#[component(immutable)]
struct Frozen {
    level: u32,
}

#[derive(Component, Reflect)]
struct Unreflected;

/// Bits of `entity`, as a script writes the BigInt.
fn bigint(entity: Entity) -> String {
    format!("{}n", entity.to_bits())
}

/// A component's class gets its live values, which read and change it,
/// and its nested fields, in the world; and tells whether an entity has
/// one, and removes it.
#[test]
fn scripts_use_components() {
    let mut app = App::new();
    app.add_plugins(JsPlugin)
        .register_type::<Body>()
        .register_type::<Frozen>()
        .register_type::<Unreflected>();
    let world = app.world_mut();
    with_console(world, |runtime, _| runtime.attach_console());
    let body = |x, tag: &str| Body {
        position: Point { x, y: 0.0 },
        mass: 2.0,
        tag: tag.to_owned(),
    };
    let first = world.spawn(body(1.0, "first")).id();
    let second = world.spawn(body(9.0, "second")).id();
    let empty = world.spawn_empty().id();
    let frozen = world.spawn(Frozen { level: 1 }).id();
    let eval = eval_console_command;
    eval(
        world,
        &format!(
            "var Body = world.component('Body'); var Frozen = world.component('Frozen'); \
             var e = {}, f = {}, empty = {}; var b = world.get(e, Body)",
            bigint(first),
            bigint(frozen),
            bigint(empty)
        ),
    )
    .unwrap();
    assert_eq!(
        eval(
            world,
            "[typeof Body, Body.name, Body === world.component('Body'), b instanceof Body, \
             b.mass, b.position.x, b.tag].join()"
        )
        .unwrap(),
        "function,Body,true,true,2,1,first"
    );
    assert_eq!(
        eval(
            world,
            "[world.has(e, Body), world.has(empty, Body), world.get(empty, Body)].join()"
        )
        .unwrap(),
        "true,false,"
    );

    // Live: reads see Rust's changes, and writes, also through a kept
    // nested value, change the component and mark it changed.
    world.get_mut::<Body>(first).unwrap().position.x = 3.0;
    assert_eq!(eval(world, "b.position.x").unwrap(), "3");
    world.clear_trackers();
    eval(
        world,
        "var p = b.position; b.position.x = 5; p.y = 7; b.mass = 4; b.tag = 'moved'",
    )
    .unwrap();
    let changed = world.entity(first).get_ref::<Body>().unwrap();
    assert!(changed.is_changed());
    assert_eq!(
        (changed.position, changed.mass, changed.tag.as_str()),
        (Point { x: 5.0, y: 7.0 }, 4.0, "moved")
    );
    assert!(!world.entity(second).get_ref::<Body>().unwrap().is_changed());

    // A struct field takes a copy or a live value of its type.
    eval(
        world,
        &format!("b.position = world.get({}, Body).position", bigint(second)),
    )
    .unwrap();
    assert_eq!(
        world.get::<Body>(first).unwrap().position,
        Point { x: 9.0, y: 0.0 }
    );
    assert_eq!(
        first_line(eval(world, "b.position = b")),
        "TypeError: not a value of the field's type"
    );
    assert_eq!(
        eval(world, "b.position.equals(world.get(e, Body).position)").unwrap(),
        "true"
    );

    // From optimized code.
    let hot = "(function () { let sum = 0; for (let i = 0; i < 100000; i++) { \
               b.position.y = i; sum += b.position.y + b.mass; } return sum; })()";
    assert_eq!(eval(world, hot).unwrap(), "5000350000");

    // Immutable components read, but don't change.
    assert_eq!(eval(world, "world.get(f, Frozen).level").unwrap(), "1");
    assert_eq!(
        first_line(eval(world, "world.get(f, Frozen).level = 2")),
        "TypeError: the component is immutable"
    );

    for (source, thrown) in [
        (
            "world.component('Unreflected')",
            "Unreflected isn't reflected as a component (#[reflect(Component)])",
        ),
        (
            "world.component('Nothing')",
            "no type named Nothing is registered",
        ),
        ("world.get(1, Body)", "argument 1 isn't a BigInt"),
        (
            "world.get(e, 'Body')",
            "argument 2 isn't a component's class, as world.component(name) returns",
        ),
        (
            "world.get(e, Object.getPrototypeOf(b.position).constructor)",
            "argument 2 isn't a component's class, as world.component(name) returns",
        ),
        ("new Body()", "Illegal constructor"),
    ] {
        assert_eq!(
            first_line(eval(world, source)),
            format!("TypeError: {thrown}"),
            "{source}"
        );
    }

    // Removed, and despawned.
    assert_eq!(
        eval(
            world,
            "[world.remove(e, Body), world.remove(e, Body), world.has(e, Body)].join()"
        )
        .unwrap(),
        "true,false,false"
    );
    assert!(world.get::<Body>(first).is_none());
    let missing = "TypeError: the entity doesn't have the component";
    assert_eq!(first_line(eval(world, "b.mass")), missing);
    assert_eq!(first_line(eval(world, "p.x = 1")), missing);
    world.despawn(first);
    assert_eq!(
        first_line(eval(world, "b.mass")),
        "TypeError: the entity doesn't exist"
    );
    assert_eq!(eval(world, "world.get(e, Body)").unwrap(), "null");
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
    let properties =
        |world: &mut World| with_console(world, |runtime, _| runtime.inspector().properties(&id));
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
