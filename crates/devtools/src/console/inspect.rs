//! Exploring the JavaScript values the console shows, as a browser's console
//! does: a value's triangle expands it into its properties, which the game
//! lists when it's first expanded (`dust_v8::Inspector::properties`), each of
//! which expands in turn; an accessor's `(...)` calls its getter. An array's
//! elements come in buckets of a hundred, `[0 … 99]`, nested for longer
//! arrays.
//!
//! The game keeps the values alive until the console is cleared, which lets
//! go of them in the game too.

use std::collections::{HashMap, HashSet};
use std::ops::Range;
use std::sync::Arc;

use dust_js::{Evaluation, ObjectId, Properties, RemoteObject};

/// A node of a value's tree: one of a row's parts, then the names of the
/// children down to the node, buckets' among them.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub(super) struct NodeKey {
    pub serial: u64,
    pub part: usize,
    pub path: Vec<String>,
}

impl NodeKey {
    pub fn child(&self, name: &str) -> NodeKey {
        let mut path = self.path.clone();
        path.push(name.to_owned());
        NodeKey {
            serial: self.serial,
            part: self.part,
            path,
        }
    }
}

pub(super) enum Loadable<T> {
    Loading,
    Loaded(T),
    Failed(String),
}

/// What the console's values show expanded, and what the game listed for
/// them.
#[derive(Default)]
pub(super) struct Inspection {
    pub expanded: HashSet<NodeKey>,
    /// The children of the objects expanded.
    pub children: HashMap<ObjectId, Loadable<Arc<Vec<Child>>>>,
    /// The getters called, by the object they were called on and the
    /// property's name.
    pub getters: HashMap<(ObjectId, String), Loadable<Evaluation>>,
}

/// A property of an object, as its tree shows it.
pub(super) struct Child {
    pub name: String,
    /// Whether it's shown dimmed, as a property that isn't the object's own
    /// and enumerable is.
    pub dimmed: bool,
    pub value: ChildValue,
}

pub(super) enum ChildValue {
    Value(RemoteObject),
    /// What reading it threw.
    Thrown(RemoteObject),
    /// An accessor, whose getter is called when it's clicked.
    Getter {
        owner: ObjectId,
        getter: ObjectId,
    },
    /// An accessor without a getter.
    Unreadable,
}

/// The children of the object `owner` identifies, in the order a browser's
/// console shows them: its properties, its own then the accessors it
/// inherits; its private fields; then its internal properties, its
/// `[[Prototype]]` last.
pub(super) fn children(owner: &ObjectId, properties: Properties) -> Vec<Child> {
    let accessor = |get: Option<RemoteObject>| match get.and_then(|get| get.object_id) {
        Some(getter) => ChildValue::Getter {
            owner: owner.clone(),
            getter,
        },
        None => ChildValue::Unreadable,
    };
    let mut children = Vec::new();
    for property in properties.properties {
        let value = match property.value {
            Some(value) if property.was_thrown => ChildValue::Thrown(value),
            Some(value) => ChildValue::Value(value),
            None => accessor(property.get),
        };
        children.push(Child {
            name: property.name,
            dimmed: !(property.is_own && property.enumerable),
            value,
        });
    }
    for property in properties.private {
        let value = match property.value {
            Some(value) => ChildValue::Value(value),
            None => accessor(property.get),
        };
        children.push(Child {
            name: property.name,
            dimmed: false,
            value,
        });
    }
    let mut internal = properties.internal;
    internal.sort_by_key(|property| property.name == "[[Prototype]]");
    for property in internal {
        children.push(Child {
            name: property.name,
            dimmed: true,
            value: property
                .value
                .map_or(ChildValue::Unreadable, ChildValue::Value),
        });
    }
    children
}

/// What a tree shows of some of an object's children: each child, or a
/// bucket of array elements.
pub(super) enum Entry<'a> {
    Child(&'a Child),
    Bucket { name: String, range: Range<usize> },
}

/// The most elements a tree shows without putting them in buckets.
const BUCKET: usize = 100;

/// The entries of `children[range]`: the array elements at its start in
/// buckets, if there are more than [`BUCKET`] of them, of the smallest power
/// of [`BUCKET`] that makes no more than [`BUCKET`] buckets; the other
/// children each as itself.
pub(super) fn entries(children: &[Child], range: Range<usize>) -> Vec<Entry<'_>> {
    let slice = &children[range.clone()];
    let elements = slice
        .iter()
        .take_while(|child| child.name.parse::<u32>().is_ok())
        .count();
    let mut entries = Vec::new();
    let mut rest = slice.iter();
    if elements > BUCKET {
        let mut size = BUCKET;
        while elements.div_ceil(size) > BUCKET {
            size *= BUCKET;
        }
        for start in (0..elements).step_by(size) {
            let end = (start + size).min(elements);
            let name = format!("[{} … {}]", slice[start].name, slice[end - 1].name);
            entries.push(Entry::Bucket {
                name,
                range: range.start + start..range.start + end,
            });
        }
        rest = slice[elements..].iter();
    }
    entries.extend(rest.map(Entry::Child));
    entries
}

#[cfg(test)]
mod tests {
    use super::*;

    fn elements(count: usize) -> Vec<Child> {
        (0..count)
            .map(|index| Child {
                name: index.to_string(),
                dimmed: false,
                value: ChildValue::Unreadable,
            })
            .chain(std::iter::once(Child {
                name: "length".to_owned(),
                dimmed: true,
                value: ChildValue::Unreadable,
            }))
            .collect()
    }

    fn names(entries: &[Entry]) -> Vec<String> {
        entries
            .iter()
            .map(|entry| match entry {
                Entry::Child(child) => child.name.clone(),
                Entry::Bucket { name, .. } => name.clone(),
            })
            .collect()
    }

    #[test]
    fn buckets_long_arrays() {
        let short = elements(3);
        assert_eq!(names(&entries(&short, 0..4)), ["0", "1", "2", "length"]);

        let long = elements(250);
        let top = entries(&long, 0..251);
        assert_eq!(
            names(&top),
            ["[0 … 99]", "[100 … 199]", "[200 … 249]", "length"]
        );
        let Entry::Bucket { range, .. } = &top[2] else {
            panic!("not a bucket");
        };
        assert_eq!(names(&entries(&long, range.clone())).len(), 50);

        let longer = elements(12_345);
        let top = entries(&longer, 0..12_346);
        assert_eq!(names(&top)[..2], ["[0 … 9999]", "[10000 … 12344]"]);
        let Entry::Bucket { range, .. } = &top[1] else {
            panic!("not a bucket");
        };
        assert_eq!(
            names(&entries(&longer, range.clone()))[0],
            "[10000 … 10099]"
        );
    }
}
