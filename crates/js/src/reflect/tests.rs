use std::borrow::Cow;
use std::rc::Rc;

use bevy::ecs::entity::Entity;
use bevy::reflect::Reflect;
use dust_v8::{Access, Runtime};

use super::*;
use crate::reflect::convert::to_js;

#[derive(Reflect, Clone)]
pub(super) struct Inner {
    label: String,
}

#[derive(Reflect, Clone)]
pub(super) struct Sample {
    x: f32,
    small: u8,
    negative: i16,
    flag: bool,
    big: u64,
    count: usize,
    letter: char,
    inner: Inner,
    entity: Entity,
}

pub(super) fn sample() -> Sample {
    Sample {
        x: 1.5,
        small: 200,
        negative: -3,
        flag: true,
        big: (1 << 53) + 1,
        count: 7,
        letter: 'z',
        inner: Inner {
            label: "hi".to_owned(),
        },
        entity: Entity::from_raw_u32(3).unwrap(),
    }
}

/// Runs each of `sources` in a context whose `v` is `value`, converted.
fn eval(value: &dyn PartialReflect, sources: &[&str]) -> Vec<Result<String, String>> {
    let mut runtime = Runtime::new();
    let context = runtime.new_context();
    let classes = Rc::new(Classes::default());
    runtime.enter(&context, |cx| {
        let Ok(value) = to_js(cx, &classes, value) else {
            panic!("converting the value threw");
        };
        cx.set_global("v", value, Access::Writable).unwrap();
        sources.iter().map(|source| cx.eval(source)).collect()
    })
}

/// A struct's fields read as JavaScript's primitives, or as reflected
/// values of their types' classes.
#[test]
fn reads_struct_fields() {
    let results = eval(
        &sample(),
        &[
            "[v.x, v.small, v.negative, v.flag, v.count, v.letter, v.inner.label].join()",
            "typeof v.big + ' ' + v.big",
            "typeof v.count",
            "v",
            "v.inner",
            "typeof v.entity + ' ' + v.entity",
            "Object.keys(Object.getPrototypeOf(v)).join()",
        ],
    );
    let entity = format!("bigint {}", sample().entity.to_bits());
    let expected = [
        "1.5,200,-3,true,7,z,hi",
        "bigint 9007199254740993",
        "number",
        "[object Sample]",
        "[object Inner]",
        &entity,
        "x,small,negative,flag,big,count,letter,inner,entity",
    ];
    for (result, expected) in results.iter().zip(expected) {
        assert_eq!(result.as_deref(), Ok(expected));
    }
}

/// Typed getters read the same once V8 has optimized the code that calls
/// them, as fast API calls.
#[test]
fn reads_fields_from_optimized_code() {
    let hot = |field: &str| {
        format!(
            "(function () {{ let sum = 0; for (let i = 0; i < 100000; i++) \
             sum += v.{field}; return sum; }})()"
        )
    };
    let big = "(function () { let sum = 0n; for (let i = 0; i < 100000; i++) \
               sum += v.big; return sum; })()";
    let results = eval(
        &sample(),
        &[
            &hot("x"),
            &hot("small"),
            &hot("negative"),
            &hot("count"),
            big,
        ],
    );
    assert_eq!(
        results,
        [
            Ok("150000".into()),
            Ok("20000000".into()),
            Ok("-300000".into()),
            Ok("700000".into()),
            Ok("900719925474099300000".into()),
        ]
    );
}

/// A field of a size that isn't a safe integer throws a `RangeError`,
/// from optimized code too.
#[test]
fn throws_for_unsafe_sizes() {
    #[derive(Reflect)]
    struct Sizes {
        size: usize,
        offset: isize,
        safe: isize,
    }
    let sizes = Sizes {
        size: 1 << 53,
        offset: -(1 << 53),
        safe: -((1 << 53) - 1),
    };
    let hot = |field: &str| {
        format!(
            "(function () {{ let last; for (let i = 0; i < 100000; i++) \
             last = v.{field}; return last; }})()"
        )
    };
    let size = "RangeError: 9007199254740992 isn't a safe integer, which a number holds exactly";
    let offset = "RangeError: -9007199254740992 isn't a safe integer, which a number holds exactly";
    let results = eval(
        &sizes,
        &[
            "v.size",
            &hot("size"),
            "v.offset",
            &hot("offset"),
            "v.safe",
            &hot("safe"),
        ],
    );
    assert_eq!(
        results,
        [
            Err(size.to_owned()),
            Err(size.to_owned()),
            Err(offset.to_owned()),
            Err(offset.to_owned()),
            Ok("-9007199254740991".to_owned()),
            Ok("-9007199254740991".to_owned()),
        ]
    );
}

/// Each read makes a new copy, so copies of a value aren't `===`, but are
/// `equals`, which takes only reflected values; and a script can't change
/// them. Entities, which are BigInts, are `===`.
#[test]
fn compares_copies() {
    let results = eval(
        &sample(),
        &[
            "v.inner === v.inner",
            "v.inner.equals(v.inner)",
            "v.inner.equals(v)",
            "v.inner.equals(v.entity)",
            "v.entity === v.entity",
            "v.x = 5; v.x",
        ],
    );
    let wrong = "TypeError: argument 1 isn't an object of the type the method takes";
    assert_eq!(
        results,
        [
            Ok("false".to_owned()),
            Ok("true".to_owned()),
            Ok("false".to_owned()),
            Err(wrong.to_owned()),
            Ok("true".to_owned()),
            Ok("1.5".to_owned()),
        ]
    );
}

/// A fieldless enum converts to its variant's name, an `Option` to `null`
/// or its value, and any other enum to an object with its `variant`.
#[test]
fn converts_enums() {
    #[derive(Reflect, Clone)]
    enum Light {
        Off,
        Dim,
    }
    #[derive(Reflect, Clone)]
    enum Shape {
        Dot,
        Circle { radius: f32 },
        Pair(u8, Inner),
    }
    #[derive(Reflect, Clone)]
    struct Wrap(u8, Inner);
    #[derive(Reflect, Clone)]
    struct Lamp {
        light: Light,
        off: Light,
        shape: Shape,
        dot: Shape,
        inner: Option<Inner>,
        level: Option<u8>,
        none: Option<f32>,
        pair: Shape,
        wrap: Wrap,
    }
    let lamp = Lamp {
        light: Light::Dim,
        off: Light::Off,
        shape: Shape::Circle { radius: 2.0 },
        dot: Shape::Dot,
        inner: Some(sample().inner),
        level: Some(3),
        none: None,
        pair: Shape::Pair(4, sample().inner),
        wrap: Wrap(5, sample().inner),
    };
    let results = eval(
        &lamp,
        &[
            "typeof v.light + ' ' + v.light + ' ' + v.off",
            "v.shape + ' ' + v.shape.variant + ' ' + v.dot.variant",
            "v.inner.label",
            "v.level",
            "v.none === null",
            "v.shape.equals(v.shape)",
            "Object.keys(Object.getPrototypeOf(v.shape)).join()",
            "v.shape.radius",
            "v.pair[0] + v.pair[1].label",
            "v.wrap[0] + v.wrap[1].label",
            "v.dot.radius",
            "v.shape[0]",
        ],
    );
    let expected = [
        "string Dim Off",
        "Circle { radius: 2.0 } Circle Dot",
        "hi",
        "3",
        "true",
        "true",
        "0,1,variant,radius",
        "2",
        "4hi",
        "5hi",
    ];
    for (result, expected) in results.iter().zip(expected) {
        assert_eq!(result.as_deref(), Ok(expected));
    }
    assert_eq!(
        results[expected.len()..],
        [
            Err("TypeError: the Shape is Dot, which has no radius".to_owned()),
            Err("TypeError: the Shape is Circle, which has no 0".to_owned()),
        ]
    );
}

/// Primitives convert to JavaScript's own, of one type for each Rust
/// type: `i64` and `u64` to BigInts, and `isize` and `usize` to numbers.
#[test]
fn converts_primitives() {
    let typeof_ = |value: &dyn PartialReflect| eval(value, &["typeof v + ' ' + v"]).remove(0);
    assert_eq!(typeof_(&true), Ok("boolean true".into()));
    assert_eq!(typeof_(&-2i64), Ok("bigint -2".into()));
    assert_eq!(
        typeof_(&(-(1i64 << 53))),
        Ok("bigint -9007199254740992".into())
    );
    assert_eq!(typeof_(&0u64), Ok("bigint 0".into()));
    assert_eq!(typeof_(&u64::MAX), Ok("bigint 18446744073709551615".into()));
    assert_eq!(typeof_(&-2isize), Ok("number -2".into()));
    assert_eq!(
        typeof_(&((1usize << 53) - 1)),
        Ok("number 9007199254740991".into())
    );
    assert_eq!(typeof_(&"text".to_owned()), Ok("string text".into()));
    let mut runtime = Runtime::new();
    let context = runtime.new_context();
    let classes = Rc::new(Classes::default());
    runtime.enter(&context, |cx| {
        assert!(to_js(cx, &classes, &(1usize << 53)).is_err());
        assert!(to_js(cx, &classes, &isize::MIN).is_err());
    });
    assert_eq!(
        typeof_(&Cow::<'static, str>::Borrowed("cow")),
        Ok("string cow".into())
    );
}
