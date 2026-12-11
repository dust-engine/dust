// The classes of values nested in resources and components (see nested.rs).
//
// A nested value is an object of its type's class, holding where the value
// is: its root, the host object of its resource or component, and its path
// from the root, a number packing one step per byte (`path * 256 + index + 1`
// steps into the field `index`). Its accessors read and write the value
// through `natives` and through the root's typed methods, which are named by
// symbols. Only this script has `natives` and the symbols.
//
// Each root class gets nested classes of its own, so that each accessor only
// ever sees one root class, which V8 optimizes best.
//
// This is the body of a function of `natives` and `typed`, which returns the
// function that installs accessors on a root class. `typed` lists
// `[kind, getSymbol, setSymbol]` for each typed field type.

// A number holds integers exactly up to 2^53, and a step takes 8 bits, so a
// value whose fields are to have paths too must have a path below 2^45.
const MAX_PARENT_PATH = 2 ** 45;
const tooDeep = () => new RangeError("the value is nested too deeply");

const TYPED_KINDS = typed.map(([kind]) => kind);
const GET = {};
const SET = {};
for (const [kind, get, set] of typed) {
  GET[kind] = get;
  SET[kind] = set;
}

// The root and path of `value`, if it's a nested value.
let locate;
// Defines a class's accessors (see `Nested`'s static block).
let defineFields;

// Assigns `value` to the field at `path` from `root`, through Rust.
const write = (root, path, value) => {
  const at = locate(value);
  natives.set(root, path, value, at?.root, at?.path ?? 0);
};

const equals = (root, path, other) => {
  const at = locate(other);
  return natives.equals(root, path, other, at?.root, at?.path ?? 0);
};

class Nested {
  #root;
  #path;

  constructor(root, path) {
    this.#root = root;
    this.#path = path;
  }

  toString() {
    return natives.text(this.#root, this.#path);
  }

  equals(other) {
    return equals(this.#root, this.#path, other);
  }

  // In the class body, to read the private fields.
  static {
    locate = (value) =>
      typeof value === "object" && value !== null && #root in value
        ? { root: value.#root, path: value.#path }
        : undefined;

    // Defines the accessors of the fields in `description` on `prototype`,
    // and an enum's `variant`. The prototype is a nested class's if `nested`,
    // whose objects hold their root and path; or else a root class's, whose
    // objects are roots themselves, and on which Rust has defined a struct's
    // typed and value fields already. `cache` is the root class's.
    defineFields = (prototype, [, form, fields], cache, nested) => {
      // The fields by name: an enum's variants can share one.
      const byName = new Map();
      for (const field of fields) {
        const [name, kind] = field;
        const definedByRust =
          !nested && form === "struct" && (TYPED_KINDS.includes(kind[0]) || kind[0] === "value");
        if (definedByRust) continue;
        const same = byName.get(name);
        if (same === undefined) byName.set(name, [field]);
        else same.push(field);
      }
      for (const [name, same] of byName) {
        let property;
        if (same.length === 1) {
          const [, kind, step, variant] = same[0];
          const [read, write] = fieldAccessor(cache, kind, variant);
          property = nested
            ? {
                get() {
                  return read(this.#root, this.#path * 256 + step);
                },
                set(value) {
                  write(this.#root, this.#path * 256 + step, value);
                },
              }
            : {
                get() {
                  return read(this, step);
                },
                set(value) {
                  write(this, step, value);
                },
              };
        } else {
          // Several variants have a field of this name: the accessor asks
          // which variant the enum has. A variant without one falls back to
          // the first variant's field, whose read Rust then rejects.
          const byVariant = [];
          for (const [, kind, step, variant] of same) {
            byVariant[variant] = [...fieldAccessor(cache, kind, variant), step];
          }
          const first = byVariant[same[0][3]];
          const accessorAt = (root, path) =>
            byVariant[natives.variantIndex(root, path)] ?? first;
          const read = (root, path) => {
            const [get, , step] = accessorAt(root, path);
            return get(root, path * 256 + step);
          };
          const write = (root, path, value) => {
            const [, set, step] = accessorAt(root, path);
            set(root, path * 256 + step, value);
          };
          property = nested
            ? {
                get() {
                  return read(this.#root, this.#path);
                },
                set(value) {
                  write(this.#root, this.#path, value);
                },
              }
            : {
                get() {
                  return read(this, 0);
                },
                set(value) {
                  write(this, 0, value);
                },
              };
        }
        Object.defineProperty(prototype, name, { ...property, enumerable: true });
      }
      if (form === "enum") {
        // Assigning a variant's name switches to it, if it has no fields.
        const variantName = (value) => {
          if (typeof value !== "string") throw new TypeError("not a string");
          return value;
        };
        const property = nested
          ? {
              get() {
                return natives.variant(this.#root, this.#path);
              },
              set(value) {
                write(this.#root, this.#path, variantName(value));
              },
            }
          : {
              get() {
                return natives.variant(this, 0);
              },
              set(value) {
                write(this, 0, variantName(value));
              },
            };
        Object.defineProperty(prototype, "variant", { ...property, enumerable: true });
      }
    };
  }
}

// `[read, write]` for a field whose kind Rust describes as `[kind, argument]`
// (see `kind` in nested.rs), in the nested classes of the root class whose
// cache is `cache`.
const accessor = (cache, [kind, argument]) => {
  if (TYPED_KINDS.includes(kind)) {
    const get = GET[kind];
    const set = SET[kind];
    return [(root, path) => root[get](path), (root, path, value) => root[set](path, value)];
  }
  let read;
  switch (kind) {
    // Strings, fieldless enums, and values Rust copies.
    case "value":
      read = (root, path) => natives.get(root, path);
      break;
    case "object": {
      let Class;
      read = (root, path) => {
        if (path >= MAX_PARENT_PATH) throw tooDeep();
        return new (Class ??= classOf(cache, argument))(root, path);
      };
      let assign;
      const set = (root, path, value) => {
        if (isPlain(value)) {
          classOf(cache, argument);
          assign ??= assigner(cache.descriptions[argument]);
          if (assign(root, path, value)) return;
        }
        write(root, path, value);
      };
      return [read, set];
    }
    case "option": {
      const readSome = accessor(cache, argument)[0];
      read = (root, path) => {
        if (!natives.isSome(root, path)) return null;
        if (path >= MAX_PARENT_PATH) throw tooDeep();
        return readSome(root, path * 256 + 1);
      };
      break;
    }
    default:
      throw new TypeError(`no field of the kind ${kind}`);
  }
  return [read, write];
};

// `accessor`, for a field of the enum variant `variant`, or of a struct or a
// tuple for -1. A nested value of a variant's field is made only while the
// enum has that variant, as making one reads nothing that would check it.
const fieldAccessor = (cache, kind, variant) => {
  const [read, write] = accessor(cache, kind);
  if (variant < 0 || kind[0] !== "object") return [read, write];
  return [
    (root, path) => {
      natives.check(root, path);
      return read(root, path);
    },
    write,
  ];
};

// Whether `value` is an object literal or an array, which Rust converts by
// its properties, rather than a reflected value.
const isPlain = (value) =>
  typeof value === "object" &&
  value !== null &&
  (Object.getPrototypeOf(value) === Object.prototype || Array.isArray(value));

// Whether a value converts to each typed kind, as the root's typed setter
// would convert it. Only Rust can check an entity's bits, so it has none.
const fits = {
  bool: (value) => typeof value === "boolean",
  f32: (value) => typeof value === "number",
  f64: (value) => typeof value === "number",
  i8: (value) => Number.isInteger(value) && value >= -(2 ** 7) && value < 2 ** 7,
  i16: (value) => Number.isInteger(value) && value >= -(2 ** 15) && value < 2 ** 15,
  i32: (value) => Number.isInteger(value) && value >= -(2 ** 31) && value < 2 ** 31,
  u8: (value) => Number.isInteger(value) && value >= 0 && value < 2 ** 8,
  u16: (value) => Number.isInteger(value) && value >= 0 && value < 2 ** 16,
  u32: (value) => Number.isInteger(value) && value >= 0 && value < 2 ** 32,
  i64: (value) => typeof value === "bigint",
  u64: (value) => typeof value === "bigint",
  isize: (value) => Number.isSafeInteger(value),
  usize: (value) => Number.isSafeInteger(value) && value >= 0,
};

// `[name, fits, setSymbol, step]` for each of `fields`, if there are any and
// all are of kinds `fits` checks; or else `undefined`.
const typedWrites = (fields) => {
  // Rust's write of no fields still marks the value changed.
  if (fields.length === 0) return undefined;
  const writes = [];
  for (const [name, [kind], step] of fields) {
    if (fits[kind] === undefined) return undefined;
    writes.push([name, fits[kind], SET[kind], step]);
  }
  return writes;
};

// Writes the properties of `value` to the fields of the value at `path` from
// `root` with `writes`, if all of them fit, and returns whether it did. All
// are checked first, so that a write changes all fields or none, as Rust's
// does.
const writeAll = (writes, root, path, value) => {
  for (const [name, fit] of writes) {
    if (!fit(value[name])) return false;
  }
  for (const [name, , set, step] of writes) {
    root[set](path * 256 + step, value[name]);
  }
  return true;
};

// A function that assigns an object literal to a value of the type
// `description` describes, through its fields' typed setters, and returns
// whether it did. It declines a struct with fields of other kinds, an
// object of another variant than the enum's, which Rust makes whole, and a
// property that doesn't fit; Rust converts the object then, and throws what
// `fits` doesn't explain.
const assigner = ([, form, fields, variants]) => {
  if (form !== "enum") {
    const writes = typedWrites(fields);
    if (writes === undefined) return () => false;
    return (root, path, value) => writeAll(writes, root, path, value);
  }
  const indices = new Map(variants.map((name, index) => [name, index]));
  const writesByVariant = variants.map((_, index) =>
    typedWrites(fields.filter((field) => field[3] === index)),
  );
  return (root, path, value) => {
    const index = indices.get(value.variant);
    if (index === undefined) return false;
    const writes = writesByVariant[index];
    if (writes === undefined || natives.variantIndex(root, path) !== index) return false;
    return writeAll(writes, root, path, value);
  };
};

// The nested class of the type `key` for the root class whose cache is
// `cache`, made the first time; its description is then
// `cache.descriptions[key]`.
const classOf = (cache, key) => {
  let Class = cache.classes[key];
  if (Class === undefined) {
    const description = natives.describe(key);
    cache.descriptions[key] = description;
    const name = description[0];
    Class = { [name]: class extends Nested {} }[name];
    cache.classes[key] = Class;
    defineFields(Class.prototype, description, cache, true);
  }
  return Class;
};

// Installs, on the prototype of the root class `Root`, of the type `key`,
// the accessors Rust hasn't defined, and `equals`.
return (Root, key) => {
  const prototype = Root.prototype;
  const cache = { classes: [], descriptions: [] };
  defineFields(prototype, natives.describe(key), cache, false);
  Object.defineProperty(prototype, "equals", {
    value(other) {
      return equals(this, 0, other);
    },
  });
};
