//! Host objects whose properties their interceptors implement.

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread::{self, ThreadId};

use dust_v8::{Access, Class, Exception, HostInterceptor, Key, Runtime, Scope, Value};

/// A host object of a class of its own, named `name`, with no members but
/// `T`'s interceptors.
fn object<'s, T: HostInterceptor>(cx: &mut Scope<'s, '_>, name: &str, value: T) -> Value<'s> {
    let class = cx.class_with_interceptors::<T>(name, |_| {});
    cx.instance(&class, value)
}

/// Returns some properties, and declines the others.
struct Answers;

impl HostInterceptor for Answers {
    const INTERCEPT_NAMED_GET: bool = true;
    const INTERCEPT_INDEXED_GET: bool = true;
    const INTERCEPT_NAMED_KEYS: bool = true;
    const INTERCEPT_INDEXED_KEYS: bool = true;

    fn get<'s>(
        &self,
        cx: &mut Scope<'s, '_>,
        key: Key<'_>,
    ) -> Result<Option<Value<'s>>, Exception<'s>> {
        Ok(Some(match key {
            Key::Name("answer") => cx.number(42.0),
            Key::Name("greeting") => cx.string("héllo")?,
            Key::Name("nothing") => cx.undefined(),
            Key::Name("bad") => return Err(cx.type_error("bad property")),
            Key::Name("panic") => panic!("no answer"),
            Key::Index(index @ 0..3) => cx.number(f64::from(index * 2)),
            _ => return Ok(None),
        }))
    }

    fn keys<'s>(&self, _: &mut Scope<'s, '_>) -> Result<Vec<String>, Exception<'s>> {
        Ok(["0", "1", "2", "answer", "greeting"]
            .map(String::from)
            .into())
    }
}

/// A value a script set, as Rust sees it.
#[derive(Clone, Debug, PartialEq)]
enum Stored {
    Undefined,
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Other,
}

/// Keeps the properties scripts set on it, except those whose names start
/// with `_`, which it leaves to the object.
#[derive(Default)]
struct Store(Rc<RefCell<BTreeMap<String, Stored>>>);

fn key_text(key: Key) -> String {
    match key {
        Key::Name(name) => name.to_owned(),
        Key::Index(index) => index.to_string(),
    }
}

impl HostInterceptor for Store {
    const INTERCEPT_NAMED_GET: bool = true;
    const INTERCEPT_NAMED_SET: bool = true;
    const INTERCEPT_INDEXED_GET: bool = true;
    const INTERCEPT_INDEXED_SET: bool = true;
    const INTERCEPT_NAMED_KEYS: bool = true;
    const INTERCEPT_INDEXED_KEYS: bool = true;

    fn get<'s>(
        &self,
        cx: &mut Scope<'s, '_>,
        key: Key<'_>,
    ) -> Result<Option<Value<'s>>, Exception<'s>> {
        let Some(stored) = self.0.borrow().get(&key_text(key)).cloned() else {
            return Ok(None);
        };
        Ok(Some(match stored {
            Stored::Undefined => cx.undefined(),
            Stored::Null => cx.null(),
            Stored::Bool(value) => cx.boolean(value),
            Stored::Number(value) => cx.number(value),
            Stored::String(value) => cx.string(&value)?,
            Stored::Other => return Err(cx.error("can't keep that")),
        }))
    }

    fn set<'s>(
        &self,
        cx: &mut Scope<'s, '_>,
        key: Key<'_>,
        value: Value<'s>,
    ) -> Result<bool, Exception<'s>> {
        if let Key::Name(name) = key
            && name.starts_with('_')
        {
            return Ok(false);
        }
        if key == Key::Name("bad") {
            return Err(cx.range_error("not here"));
        }
        let stored = if value.is_undefined() {
            Stored::Undefined
        } else if value.is_null() {
            Stored::Null
        } else if let Some(value) = value.as_bool() {
            Stored::Bool(value)
        } else if let Some(value) = value.as_number() {
            Stored::Number(value)
        } else if let Some(value) = value.as_string(cx) {
            Stored::String(value)
        } else {
            Stored::Other
        };
        self.0.borrow_mut().insert(key_text(key), stored);
        Ok(true)
    }

    fn keys<'s>(&self, _: &mut Scope<'s, '_>) -> Result<Vec<String>, Exception<'s>> {
        Ok(self.0.borrow().keys().cloned().collect())
    }
}

/// Makes a new host object each time a script reads its `child`, and counts
/// those it makes, and those dropped, itself included.
struct Maker {
    made: Rc<Cell<usize>>,
    dropped: Rc<Cell<usize>>,
    /// Its class, which its children are objects of.
    class: Rc<Class>,
}

impl Maker {
    /// A maker, the first of its class, which counts with `made` and
    /// `dropped`.
    fn object<'s>(
        cx: &mut Scope<'s, '_>,
        made: &Rc<Cell<usize>>,
        dropped: &Rc<Cell<usize>>,
    ) -> Value<'s> {
        let class = Rc::new(cx.class_with_interceptors::<Maker>("Maker", |_| {}));
        let maker = Maker {
            made: made.clone(),
            dropped: dropped.clone(),
            class: class.clone(),
        };
        cx.instance(&class, maker)
    }
}

impl HostInterceptor for Maker {
    const INTERCEPT_NAMED_GET: bool = true;

    fn get<'s>(
        &self,
        cx: &mut Scope<'s, '_>,
        key: Key<'_>,
    ) -> Result<Option<Value<'s>>, Exception<'s>> {
        if key != Key::Name("child") {
            return Ok(None);
        }
        self.made.set(self.made.get() + 1);
        let child = Maker {
            made: self.made.clone(),
            dropped: self.dropped.clone(),
            class: self.class.clone(),
        };
        Ok(Some(cx.instance(&self.class, child)))
    }
}

impl Drop for Maker {
    fn drop(&mut self) {
        self.dropped.set(self.dropped.get() + 1);
    }
}

/// A script reads a host object's properties; those it declines are looked
/// up among the object's own properties, then its prototype's.
#[test]
fn gets_properties() {
    let mut runtime = Runtime::new();
    let context = runtime.new_context();
    runtime
        .enter(&context, |cx| {
            let host = object(cx, "Answers", Answers);
            cx.set_global("host", host, Access::Writable)
        })
        .unwrap();
    let mut eval = |source| runtime.enter(&context, |cx| cx.eval(source)).unwrap();
    assert_eq!(eval("host.answer"), "42");
    assert_eq!(eval("host['greeting']"), "héllo");
    assert_eq!(eval("host[1] + host['2']"), "6");
    assert_eq!(eval("host.nothing"), "undefined");
    assert_eq!(eval("'nothing' in host"), "true");
    assert_eq!(eval("host.missing"), "undefined");
    assert_eq!(eval("host[3]"), "undefined");
    assert_eq!(eval("typeof host.toString"), "function");
    assert_eq!(eval("host[Symbol.iterator]"), "undefined");
}

/// What a script sets on a host object is passed to it as Rust values, and
/// the properties it declines become the object's own.
#[test]
fn sets_properties() {
    let mut runtime = Runtime::new();
    let context = runtime.new_context();
    let store = Store::default();
    let stored = store.0.clone();
    runtime
        .enter(&context, |cx| {
            let store = object(cx, "Store", store);
            cx.set_global("store", store, Access::Writable)
        })
        .unwrap();
    let mut eval = |source| runtime.enter(&context, |cx| cx.eval(source)).unwrap();
    eval(
        "store.u = undefined; store.z = null; store.b = true; store.n = 1.5; \
         store.s = 'é'; store.o = {}; store[0] = 7; store._own = 'mine'",
    );
    assert_eq!(
        *stored.borrow(),
        BTreeMap::from([
            ("0".to_owned(), Stored::Number(7.0)),
            ("b".to_owned(), Stored::Bool(true)),
            ("n".to_owned(), Stored::Number(1.5)),
            ("o".to_owned(), Stored::Other),
            ("s".to_owned(), Stored::String("é".to_owned())),
            ("u".to_owned(), Stored::Undefined),
            ("z".to_owned(), Stored::Null),
        ])
    );
    assert_eq!(
        eval("JSON.stringify([store.z, store.b, store.n, store.s, store[0], store.u])"),
        r#"[null,true,1.5,"é",7,null]"#
    );
    assert_eq!(eval("store._own"), "mine");
    assert_eq!(
        eval("Object.getOwnPropertyNames(store).includes('_own')"),
        "true"
    );
}

/// A host object gets property names of any length whole, ASCII or not,
/// including those longer than the buffer an interceptor reads them into.
#[test]
fn reads_names_of_any_length() {
    let mut runtime = Runtime::new();
    let context = runtime.new_context();
    let store = Store::default();
    let stored = store.0.clone();
    runtime
        .enter(&context, |cx| {
            let store = object(cx, "Store", store);
            cx.set_global("store", store, Access::Writable)
        })
        .unwrap();
    let mut eval = |source| runtime.enter(&context, |cx| cx.eval(source)).unwrap();
    eval(
        "store['é'] = 1; store['😀'] = 2; store['x'.repeat(200)] = 3; \
         store['é'.repeat(100)] = 4",
    );
    assert_eq!(
        *stored.borrow(),
        BTreeMap::from([
            ("x".repeat(200), Stored::Number(3.0)),
            ("é".to_owned(), Stored::Number(1.0)),
            ("é".repeat(100), Stored::Number(4.0)),
            ("😀".to_owned(), Stored::Number(2.0)),
        ])
    );
    assert_eq!(
        eval("[store['é'], store['😀'], store['x'.repeat(200)], store['é'.repeat(100)]].join()"),
        "1,2,3,4"
    );
}

/// `Object.keys` lists the keys a host object gives, with its ordinary
/// properties.
#[test]
fn lists_keys() {
    let mut runtime = Runtime::new();
    let context = runtime.new_context();
    runtime
        .enter(&context, |cx| {
            let host = object(cx, "Answers", Answers);
            cx.set_global("host", host, Access::Writable)
        })
        .unwrap();
    runtime
        .enter(&context, |cx| {
            let store = object(cx, "Store", Store::default());
            cx.set_global("store", store, Access::Writable)
        })
        .unwrap();
    let mut eval = |source| runtime.enter(&context, |cx| cx.eval(source)).unwrap();
    assert_eq!(
        eval("JSON.stringify(Object.keys(host))"),
        r#"["0","1","2","answer","greeting"]"#
    );
    assert_eq!(
        eval("JSON.stringify(host)"),
        r#"{"0":0,"1":2,"2":4,"answer":42,"greeting":"héllo"}"#
    );
    eval("store.a = 1; store[1] = 2; store._own = 3");
    // Indices, then the object's own names, then the host object's.
    assert_eq!(
        eval("JSON.stringify(Object.keys(store))"),
        r#"["1","_own","a"]"#
    );
}

/// What a host object throws is thrown to the script, as is a panic, as an
/// `Error`; the runtime is still usable after either.
#[test]
fn throws_to_scripts() {
    let mut runtime = Runtime::new();
    let context = runtime.new_context();
    runtime
        .enter(&context, |cx| {
            let host = object(cx, "Answers", Answers);
            cx.set_global("host", host, Access::Writable)
        })
        .unwrap();
    runtime
        .enter(&context, |cx| {
            let store = object(cx, "Store", Store::default());
            cx.set_global("store", store, Access::Writable)
        })
        .unwrap();
    let mut eval = |source| runtime.enter(&context, |cx| cx.eval(source));
    assert_eq!(eval("host.bad").unwrap_err(), "TypeError: bad property");
    assert_eq!(
        eval("try { host.bad } catch (error) { error instanceof TypeError }").unwrap(),
        "true"
    );
    assert_eq!(eval("store.bad = 1").unwrap_err(), "RangeError: not here");
    assert_eq!(
        eval("store.o = {}; store.o").unwrap_err(),
        "Error: can't keep that"
    );
    assert_eq!(
        eval("host.panic").unwrap_err(),
        "Error: panicked: no answer"
    );
    assert_eq!(eval("host.answer").unwrap(), "42");
}

/// A host object is dropped once scripts can't reach it, and those left are
/// dropped with the runtime.
#[test]
fn drops_unreachable_objects() {
    let made = Rc::new(Cell::new(0));
    let dropped = Rc::new(Cell::new(0));
    let mut runtime = Runtime::new();
    let context = runtime.new_context();
    runtime
        .enter(&context, |cx| {
            let maker = Maker::object(cx, &made, &dropped);
            cx.set_global("maker", maker, Access::Writable)
        })
        .unwrap();
    runtime
        .enter(&context, |cx| {
            cx.eval(
                "for (let i = 0; i < 100; i++) maker.child; \
             globalThis.kept = maker.child.child; 0",
            )
        })
        .unwrap();
    assert_eq!(made.get(), 102);
    assert_eq!(dropped.get(), 0);
    runtime.collect_garbage();
    assert_eq!(dropped.get(), 101);
    runtime
        .enter(&context, |cx| cx.eval("delete globalThis.kept"))
        .unwrap();
    runtime.collect_garbage();
    assert_eq!(dropped.get(), 102);
    drop(runtime);
    assert_eq!(dropped.get(), 103);
    drop(context);
}

/// A host object made in a script outlives the call that made it, as a
/// property of another object.
#[test]
fn keeps_reachable_objects() {
    let made = Rc::new(Cell::new(0));
    let dropped = Rc::new(Cell::new(0));
    let mut runtime = Runtime::new();
    let context = runtime.new_context();
    runtime
        .enter(&context, |cx| {
            let maker = Maker::object(cx, &made, &dropped);
            cx.set_global("maker", maker, Access::Writable)
        })
        .unwrap();
    runtime
        .enter(&context, |cx| {
            cx.eval("var children = [maker.child, maker.child]")
        })
        .unwrap();
    runtime.collect_garbage();
    assert_eq!(dropped.get(), 0);
    assert_eq!(
        runtime
            .enter(&context, |cx| cx
                .eval("children[1].child === children[1].child"))
            .unwrap(),
        "false"
    );
}

/// A global is only its context's, and replaces what was there unless a
/// script has fixed it.
#[test]
fn sets_globals_per_context() {
    let mut runtime = Runtime::new();
    let console = runtime.new_context();
    let plugin = runtime.new_context();
    runtime
        .enter(&console, |cx| {
            let host = object(cx, "Answers", Answers);
            cx.set_global("host", host, Access::Writable)
        })
        .unwrap();
    assert_eq!(
        runtime
            .enter(&console, |cx| cx.eval("typeof host"))
            .unwrap(),
        "object"
    );
    assert_eq!(
        runtime.enter(&plugin, |cx| cx.eval("typeof host")).unwrap(),
        "undefined"
    );
    assert_eq!(
        runtime
            .enter(&console, |cx| cx
                .eval("Object.keys(globalThis).includes('host')"))
            .unwrap(),
        "false"
    );
    runtime
        .enter(&plugin, |cx| cx.eval("var host = 1"))
        .unwrap();
    assert_eq!(
        runtime
            .enter(&plugin, |cx| {
                let host = object(cx, "Answers", Answers);
                cx.set_global("host", host, Access::Writable)
            })
            .unwrap_err(),
        "globalThis.host can't be replaced"
    );
    runtime.enter(&console, |cx| cx.eval("host = 1")).unwrap();
    runtime
        .enter(&console, |cx| {
            let host = object(cx, "Answers", Answers);
            cx.set_global("host", host, Access::Writable)
        })
        .unwrap();
    assert_eq!(
        runtime
            .enter(&console, |cx| cx.eval("host.answer"))
            .unwrap(),
        "42"
    );
}

/// Dropping a runtime drops all its host objects, those scripts could still
/// reach and those they couldn't.
#[test]
fn drops_objects_with_the_runtime() {
    let made = Rc::new(Cell::new(0));
    let dropped = Rc::new(Cell::new(0));
    let mut runtime = Runtime::new();
    let context = runtime.new_context();
    runtime
        .enter(&context, |cx| {
            let maker = Maker::object(cx, &made, &dropped);
            cx.set_global("maker", maker, Access::Writable)
        })
        .unwrap();
    runtime
        .enter(&context, |cx| {
            cx.eval("for (let i = 0; i < 1000; i++) maker.child; var kept = maker.child")
        })
        .unwrap();
    drop(runtime);
    assert_eq!(made.get(), 1001);
    assert_eq!(dropped.get(), 1002);
}

/// Makes a new host object each time a script reads its `child`, which
/// counts its drop, and whether it's dropped on another thread than the one
/// that made it.
struct Spawner {
    dropped: Arc<AtomicUsize>,
    elsewhere: Arc<AtomicUsize>,
    /// The class of its children.
    spawned: Class,
}

struct Spawned {
    thread: ThreadId,
    dropped: Arc<AtomicUsize>,
    elsewhere: Arc<AtomicUsize>,
}

impl HostInterceptor for Spawner {
    const INTERCEPT_NAMED_GET: bool = true;

    fn get<'s>(
        &self,
        cx: &mut Scope<'s, '_>,
        key: Key<'_>,
    ) -> Result<Option<Value<'s>>, Exception<'s>> {
        if key != Key::Name("child") {
            return Ok(None);
        }
        let child = Spawned {
            thread: thread::current().id(),
            dropped: self.dropped.clone(),
            elsewhere: self.elsewhere.clone(),
        };
        Ok(Some(cx.instance(&self.spawned, child)))
    }
}

impl Drop for Spawned {
    fn drop(&mut self) {
        self.dropped.fetch_add(1, Ordering::Relaxed);
        if thread::current().id() != self.thread {
            self.elsewhere.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// The host objects V8's own collections free are dropped too, not only
/// `collect_garbage`'s: by major collections, which V8 runs as the heap
/// grows, on the runtime's thread.
#[test]
fn drops_freed_objects_in_full_collections() {
    let dropped = Arc::new(AtomicUsize::new(0));
    let elsewhere = Arc::new(AtomicUsize::new(0));
    let mut runtime = Runtime::new();
    let context = runtime.new_context();
    runtime
        .enter(&context, |cx| {
            let spawner = Spawner {
                dropped: dropped.clone(),
                elsewhere: elsewhere.clone(),
                spawned: cx.class::<Spawned>("Spawned", |_| {}),
            };
            let spawner = object(cx, "Spawner", spawner);
            cx.set_global("spawner", spawner, Access::Writable)
        })
        .unwrap();
    runtime
        .enter(&context, |cx| {
            cx.eval("for (let i = 0; i < 1000; i++) spawner.child; 0")
        })
        .unwrap();
    // Arrays a script keeps grow the old generation enough to have V8 run
    // major collections, more than once.
    runtime
        .enter(&context, |cx| {
            cx.eval("var kept = []; for (let i = 0; i < 400; i++) kept.push(new Array(100000).fill(i)); 0")
        })
        .unwrap();
    runtime.run_tasks();
    assert!(dropped.load(Ordering::Relaxed) > 0, "none of 1000 dropped");
    assert_eq!(elsewhere.load(Ordering::Relaxed), 0);
}

/// A host object with nothing but a number, which Rust reads back.
struct Tag(u32);

/// A host object whose value is aligned to 16 bytes, the most cppgc allows.
#[repr(align(16))]
struct Wide(u128);

/// Rust recognizes its host objects among the values a script passes it, by
/// their types, and reads them; anything else isn't one.
#[test]
fn recognizes_host_objects() {
    let mut runtime = Runtime::new();
    let context = runtime.new_context();
    runtime
        .enter(&context, |cx| {
            let host = object(cx, "Answers", Answers);
            cx.set_global("host", host, Access::Writable)?;
            let store = object(cx, "Store", Store::default());
            cx.set_global("store", store, Access::Writable)?;
            let maker = Maker::object(cx, &Rc::default(), &Rc::default());
            cx.set_global("maker", maker, Access::Writable)?;
            let tag = cx.class::<Tag>("Tag", |_| {});
            let tag = cx.instance(&tag, Tag(7));
            cx.set_global("tag", tag, Access::Writable)?;
            let wide = cx.class::<Wide>("Wide", |_| {});
            let wide = cx.instance(&wide, Wide(u128::MAX - 1));
            cx.set_global("wide", wide, Access::Writable)?;
            let which = cx.function(|cx, mut args| {
                let value = args.next().unwrap_or_else(|| cx.undefined());
                let kind = if value.as_host::<Answers>(cx).is_some() {
                    "answers".to_owned()
                } else if value.as_host::<Store>(cx).is_some() {
                    "store".to_owned()
                } else if value.as_host::<Maker>(cx).is_some() {
                    "maker".to_owned()
                } else if let Some(tag) = value.as_host::<Tag>(cx) {
                    format!("tag {}", tag.0)
                } else if let Some(wide) = value.as_host::<Wide>(cx) {
                    format!("wide {}", u128::MAX - wide.0)
                } else {
                    "none".to_owned()
                };
                cx.string(&kind)
            });
            cx.set_global("which", which, Access::Writable)
        })
        .unwrap();
    let mut eval = |source| runtime.enter(&context, |cx| cx.eval(source)).unwrap();
    assert_eq!(eval("which(host)"), "answers");
    assert_eq!(eval("which(store)"), "store");
    assert_eq!(eval("which(maker.child)"), "maker");
    assert_eq!(eval("which(tag)"), "tag 7");
    assert_eq!(eval("which(wide)"), "wide 1");
    assert_eq!(eval("which(which)"), "none");
    assert_eq!(eval("which({})"), "none");
    assert_eq!(eval("which(1)"), "none");
    assert_eq!(eval("which()"), "none");
    assert_eq!(eval("which(Object.create(host))"), "none");
}

/// A host object's class has the name it was made with, and only Rust makes
/// its objects.
#[test]
fn names_classes() {
    let mut runtime = Runtime::new();
    let context = runtime.new_context();
    runtime
        .enter(&context, |cx| {
            let tag = cx.class::<Tag>("Tag", |_| {});
            let tag = cx.instance(&tag, Tag(1));
            cx.set_global("tag", tag, Access::Writable)
        })
        .unwrap();
    let mut eval = |source| runtime.enter(&context, |cx| cx.eval(source));
    assert_eq!(eval("tag").unwrap(), "#<Tag>");
    assert_eq!(eval("tag.constructor.name").unwrap(), "Tag");
    assert_eq!(
        eval("new tag.constructor()").unwrap_err(),
        "TypeError: Illegal constructor"
    );
    assert_eq!(
        eval("tag.constructor()").unwrap_err(),
        "TypeError: Illegal constructor"
    );
    assert_eq!(
        eval("Reflect.construct(tag.constructor, [])").unwrap_err(),
        "TypeError: Illegal constructor"
    );
}
