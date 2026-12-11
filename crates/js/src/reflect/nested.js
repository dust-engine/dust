// The classes of values nested in resources and components, for `nested.rs`.
//
// A nested value is an object of its type's class that holds where the value
// is: its root, the host object of its resource or component, and its path of
// field indices from it, packed into a number, `path * 256 + index + 1` for a
// step to the field `index`, which in an enum counts the fields of all its
// variants, in order. Its accessors read and write the value through
// typed methods of the root's class, named by symbols only this script is
// given, and through `natives`, which Rust implements, and which scripts can't
// reach. A nested value is a JavaScript object, rather than a host
// object, as V8 makes those far faster.
//
// Each root's class has nested classes of its own, so that the calls of their
// accessors each see one root class, which V8 optimizes best.
//
// The body of a function of `natives` and `typed`, which returns the function
// `nested.rs` installs a root's class with. `typed` is `[kind, read, write]`
// for each kind of field the roots' typed methods read and write: the symbols
// of its read and its write.

// A number holds an integer exactly up to 2^53, so the path of a value
// whose fields are paths too must be below 2^45.
const MAX_PARENT = 2 ** 45;
const tooDeep = () => new RangeError("the value is nested too deeply");

const TYPED = typed.map(([kind]) => kind);
const GET = {};
const SET = {};
for (const [kind, read, write] of typed) {
  GET[kind] = read;
  SET[kind] = write;
}

// Where `value` is, if it's a nested value: its root and path.
let locate;
// Defines the fields of a class (`Nested`'s static block).
let defineFields;

const write = (r, p, v) => {
  const at = locate(v);
  natives.set(r, p, v, at?.root, at?.path ?? 0);
};

const equals = (r, p, other) => {
  const at = locate(other);
  return natives.equals(r, p, other, at?.root, at?.path ?? 0);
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

  static {
    locate = (value) =>
      typeof value === "object" && value !== null && #root in value
        ? { root: value.#root, path: value.#path }
        : undefined;

    // Defines the fields Rust describes, and an enum's `variant`, on
    // `prototype`, for the root class `root` describes: a nested class's,
    // whose objects are nested values; or the root class's own, on which
    // Rust defines a struct's fields of booleans, numbers, entities, strings
    // and fieldless enums.
    defineFields = (prototype, [, form, fields], root, nested) => {
      // An enum's fields by name, as variants can share names.
      const named = new Map();
      for (const field of fields) {
        const [name, kind] = field;
        if (!nested && form === "struct" && (TYPED.includes(kind[0]) || kind[0] === "value")) {
          continue;
        }
        const same = named.get(name);
        if (same === undefined) named.set(name, [field]);
        else same.push(field);
      }
      for (const [name, same] of named) {
        let property;
        if (same.length === 1) {
          const [, kind, step, variant] = same[0];
          const [read, write] = fieldAccessor(root, kind, variant);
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
          // The field of the enum's variant, or, if it has none of the name,
          // the first variant's, whose path Rust doesn't read.
          const variants = [];
          for (const [, kind, step, variant] of same) {
            variants[variant] = [...fieldAccessor(root, kind, variant), step];
          }
          const first = variants[same[0][3]];
          const at = (r, p) => variants[natives.variantIndex(r, p)] ?? first;
          const read = (r, p) => {
            const [get, , step] = at(r, p);
            return get(r, p * 256 + step);
          };
          const write = (r, p, value) => {
            const [, set, step] = at(r, p);
            set(r, p * 256 + step, value);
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
        const variant = (value) => {
          if (typeof value !== "string") throw new TypeError("not a string");
          return value;
        };
        const property = nested
          ? {
              get() {
                return natives.variant(this.#root, this.#path);
              },
              set(value) {
                write(this.#root, this.#path, variant(value));
              },
            }
          : {
              get() {
                return natives.variant(this, 0);
              },
              set(value) {
                write(this, 0, variant(value));
              },
            };
        Object.defineProperty(prototype, "variant", { ...property, enumerable: true });
      }
    };
  }
}

// The read and the write of a field Rust describes as `[kind, argument]`,
// in the nested classes of `root`.
const accessor = (root, [kind, argument]) => {
  if (TYPED.includes(kind)) {
    const get = GET[kind];
    const set = SET[kind];
    return [(r, p) => r[get](p), (r, p, v) => r[set](p, v)];
  }
  let read;
  switch (kind) {
    // Strings, fieldless enums, and values Rust copies.
    case "value":
      read = (r, p) => natives.get(r, p);
      break;
    case "object": {
      let Class;
      read = (r, p) => {
        if (p >= MAX_PARENT) throw tooDeep();
        return new (Class ??= classOf(root, argument))(r, p);
      };
      let assign;
      const set = (r, p, v) => {
        if (isPlain(v)) {
          classOf(root, argument);
          assign ??= assigner(root.descriptions[argument]);
          if (assign(r, p, v)) return;
        }
        write(r, p, v);
      };
      return [read, set];
    }
    case "option": {
      const some = accessor(root, argument)[0];
      read = (r, p) => {
        if (!natives.isSome(r, p)) return null;
        if (p >= MAX_PARENT) throw tooDeep();
        return some(r, p * 256 + 1);
      };
      break;
    }
    default:
      throw new TypeError(`no field of the kind ${kind}`);
  }
  return [read, write];
};

// The accessor of a field of the kind `kind`, of the enum's variant `variant`,
// or of a struct's or a tuple's for -1. A nested value of a variant's field
// is made only while the enum has the variant, as it reads nothing to make.
const fieldAccessor = (root, kind, variant) => {
  const [read, write] = accessor(root, kind);
  if (variant < 0 || kind[0] !== "object") return [read, write];
  return [
    (r, p) => {
      natives.check(r, p);
      return read(r, p);
    },
    write,
  ];
};

// Whether `value` is an object a script wrote, or an array, which Rust
// converts by its properties, rather than a reflected value.
const isPlain = (value) =>
  typeof value === "object" &&
  value !== null &&
  (Object.getPrototypeOf(value) === Object.prototype || Array.isArray(value));

// Whether a value converts to a field of each typed kind, as the root's typed
// write converts it. An entity's bits Rust checks, so it has none.
const fits = {
  bool: (v) => typeof v === "boolean",
  f32: (v) => typeof v === "number",
  f64: (v) => typeof v === "number",
  i8: (v) => Number.isInteger(v) && v >= -(2 ** 7) && v < 2 ** 7,
  i16: (v) => Number.isInteger(v) && v >= -(2 ** 15) && v < 2 ** 15,
  i32: (v) => Number.isInteger(v) && v >= -(2 ** 31) && v < 2 ** 31,
  u8: (v) => Number.isInteger(v) && v >= 0 && v < 2 ** 8,
  u16: (v) => Number.isInteger(v) && v >= 0 && v < 2 ** 16,
  u32: (v) => Number.isInteger(v) && v >= 0 && v < 2 ** 32,
  i64: (v) => typeof v === "bigint",
  u64: (v) => typeof v === "bigint",
  isize: (v) => Number.isSafeInteger(v),
  usize: (v) => Number.isSafeInteger(v) && v >= 0,
};

// The writes of `fields`, `[name, kind, step]`, if there are any and all are
// typed kinds that `fits` checks: `[name, fits, write, step]` each.
const typedWrites = (fields) => {
  // Rust's write of none still marks the value changed.
  if (fields.length === 0) return undefined;
  const writes = [];
  for (const [name, [kind], step] of fields) {
    if (fits[kind] === undefined) return undefined;
    writes.push([name, fits[kind], SET[kind], step]);
  }
  return writes;
};

// Writes `value`'s properties to the fields of the value at `p` from `r`, if
// all fit, with `writes`, and returns whether it did. Checked first, so that a
// write changes all the fields or none, as Rust's does.
const writeAll = (writes, r, p, value) => {
  for (const [name, fit] of writes) {
    if (!fit(value[name])) return false;
  }
  for (const [name, , set, step] of writes) {
    r[set](p * 256 + step, value[name]);
  }
  return true;
};

// The assignment of an object a script wrote to a value of the type
// `description` describes, with its fields' typed writes, which returns
// whether it assigned it. It doesn't for a struct with fields of other kinds,
// for an enum's other variant, which Rust makes whole, or for a property that
// doesn't fit; Rust converts the object then, as it throws what fits don't
// say.
const assigner = ([, form, fields, variants]) => {
  if (form !== "enum") {
    const writes = typedWrites(fields);
    if (writes === undefined) return () => false;
    return (r, p, value) => writeAll(writes, r, p, value);
  }
  const indices = new Map(variants.map((name, index) => [name, index]));
  const writes = variants.map((_, index) =>
    typedWrites(fields.filter((field) => field[3] === index)),
  );
  return (r, p, value) => {
    const index = indices.get(value.variant);
    if (index === undefined) return false;
    const variant = writes[index];
    if (variant === undefined || natives.variantIndex(r, p) !== index) return false;
    return writeAll(variant, r, p, value);
  };
};

// The nested class of the type `key` in `root`, made the first time, whose
// description is then `root.descriptions[key]`.
const classOf = (root, key) => {
  let Class = root.classes[key];
  if (Class === undefined) {
    const description = natives.describe(key);
    root.descriptions[key] = description;
    const name = description[0];
    Class = { [name]: class extends Nested {} }[name];
    root.classes[key] = Class;
    defineFields(Class.prototype, description, root, true);
  }
  return Class;
};

// Installs, on the prototype of the root class `Root`, of the type `key`,
// the fields Rust doesn't define, and `equals`.
return (Root, key) => {
  const prototype = Root.prototype;
  const root = { classes: [], descriptions: [] };
  defineFields(prototype, natives.describe(key), root, false);
  Object.defineProperty(prototype, "equals", {
    value(other) {
      return equals(this, 0, other);
    },
  });
};
