// The classes of values nested in resources and components, for `nested.rs`.
//
// A nested value is an object of its type's class that holds where the value
// is: its root, the host object of its resource or component, and its path of
// field indices from it, packed into a number, `path * 256 + index + 1` for a
// step to the field `index`. Its accessors read and write the value through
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
    // whose objects are nested values; or the root class's own, whose
    // fields of booleans, numbers, entities, strings and fieldless enums
    // Rust defines.
    defineFields = (prototype, [, isEnum, fields], root, nested) => {
      for (let index = 0; index < fields.length; index++) {
        const [name, kind] = fields[index];
        if (!nested && (TYPED.includes(kind[0]) || kind[0] === "value")) continue;
        const [read, write] = accessor(root, kind);
        const step = index + 1;
        const property = nested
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
        Object.defineProperty(prototype, name, { ...property, enumerable: true });
      }
      if (isEnum) {
        const variant = nested
          ? function () {
              return natives.variant(this.#root, this.#path);
            }
          : function () {
              return natives.variant(this, 0);
            };
        Object.defineProperty(prototype, "variant", { get: variant, enumerable: true });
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
      break;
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

// The nested class of the type `key` in `root`, made the first time.
const classOf = (root, key) => {
  let Class = root.classes[key];
  if (Class === undefined) {
    const description = natives.describe(key);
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
  const root = { classes: [] };
  defineFields(prototype, natives.describe(key), root, false);
  Object.defineProperty(prototype, "equals", {
    value(other) {
      return equals(this, 0, other);
    },
  });
};
