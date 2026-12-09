//! Showing the console's JavaScript values: a row's parts inline, each value
//! that has properties with a triangle that expands it, and under the line
//! the trees of the values expanded, one line a property, indented by depth.

use std::hash::{DefaultHasher, Hash as _, Hasher as _};
use std::sync::Arc;

use dust_js::{ObjectId, Part, RemoteObject, Style, Styled};
use gpui::{
    AnyElement, App, Hsla, InteractiveElement as _, IntoElement, ParentElement as _,
    StatefulInteractiveElement as _, Styled as _, WeakEntity, div, px, rems, rgb,
};
use gpui_component::{Icon, IconName, Sizable as _, Theme, h_flex, v_flex};

use super::Console;
use super::inspect::{self, Child, ChildValue, Entry, Inspection, Loadable, NodeKey};
use super::ui::{Highlighted, LINE_HEIGHT};

/// Width of a level of indentation, and of the triangle before a value.
const INDENT: f32 = 12.0;

/// What showing a row's values needs.
pub(super) struct Tree<'a> {
    pub inspection: &'a Inspection,
    pub console: WeakEntity<Console>,
    pub theme: &'a Theme,
    pub serial: u64,
    /// The color of the row's text.
    pub color: Hsla,
}

impl Tree<'_> {
    /// The row's parts inline, then the trees of the values expanded. A
    /// line's value shows a string in quotes (`quote_strings`), as a
    /// browser's console does.
    pub fn parts(&self, parts: &[Part], quote_strings: bool) -> AnyElement {
        let mut line = h_flex().flex_wrap().items_start();
        let mut trees = Vec::new();
        for (index, part) in parts.iter().enumerate() {
            match part {
                Part::Text(text) => {
                    line = line.child(div().text_color(self.color).child(text.clone()));
                }
                Part::Value(value) => {
                    let key = NodeKey {
                        serial: self.serial,
                        part: index,
                        path: Vec::new(),
                    };
                    let preview = self.styled(&value.preview(quote_strings)).build();
                    if !value.is_expandable() {
                        line = line.child(preview);
                        continue;
                    }
                    let expanded = self.inspection.expanded.contains(&key);
                    line = line.child(
                        h_flex()
                            .id(element_id(&key))
                            .items_start()
                            .cursor_pointer()
                            .child(self.triangle(expanded))
                            .child(preview)
                            .on_click(self.toggle(&key, value.object_id.clone())),
                    );
                    if expanded {
                        trees.extend(self.object(&key, value.object_id.as_ref().unwrap(), 1));
                    }
                }
            }
        }
        v_flex().child(line).children(trees).into_any_element()
    }

    /// The lines of the children of the object `object`, at `depth`.
    fn object(&self, key: &NodeKey, object: &ObjectId, depth: usize) -> Vec<AnyElement> {
        match self.inspection.children.get(object) {
            Some(Loadable::Loaded(children)) => {
                self.entries(key, children, 0..children.len(), depth)
            }
            Some(Loadable::Failed(error)) => vec![self.note(error, self.theme.danger, depth)],
            Some(Loadable::Loading) | None => {
                vec![self.note("Loading…", self.theme.muted_foreground, depth)]
            }
        }
    }

    /// The lines of `children[range]`, in buckets of elements if there are
    /// many, at `depth`.
    fn entries(
        &self,
        key: &NodeKey,
        children: &Arc<Vec<Child>>,
        range: std::ops::Range<usize>,
        depth: usize,
    ) -> Vec<AnyElement> {
        let mut lines = Vec::new();
        for entry in inspect::entries(children, range) {
            match entry {
                Entry::Child(child) => lines.extend(self.child(key, child, depth)),
                Entry::Bucket { name, range } => {
                    let bucket = key.child(&name);
                    let expanded = self.inspection.expanded.contains(&bucket);
                    let mut text = Highlighted::default();
                    text.push(&name, self.theme.muted_foreground);
                    lines.push(
                        self.line(&bucket, depth, Some(expanded), text)
                            .cursor_pointer()
                            .on_click(self.toggle(&bucket, None))
                            .into_any_element(),
                    );
                    if expanded {
                        lines.extend(self.entries(&bucket, children, range, depth + 1));
                    }
                }
            }
        }
        lines
    }

    /// The lines of a child: its own, and those of its children if it's
    /// expanded.
    fn child(&self, parent: &NodeKey, child: &Child, depth: usize) -> Vec<AnyElement> {
        let key = parent.child(&child.name);
        // Dimmed for a property that isn't the object's own and enumerable.
        let mut name_color = self.color_of(Style::Name);
        if child.dimmed {
            name_color = name_color.opacity(0.6);
        }
        let mut text = Highlighted::default();
        text.push(&child.name, name_color);
        text.push(": ", self.theme.muted_foreground);
        match &child.value {
            ChildValue::Value(value) => return self.value(&key, text, value, false, depth),
            ChildValue::Thrown(value) => return self.value(&key, text, value, true, depth),
            ChildValue::Unreadable => text.push("undefined", self.color_of(Style::Keyword)),
            ChildValue::Getter { owner, getter } => {
                let getters = &self.inspection.getters;
                match getters.get(&(owner.clone(), child.name.clone())) {
                    Some(Loadable::Loaded(evaluation)) => {
                        return self.value(&key, text, &evaluation.value, evaluation.thrown, depth);
                    }
                    Some(Loadable::Failed(error)) => text.push(error, self.theme.danger),
                    Some(Loadable::Loading) => text.push("(...)", self.theme.muted_foreground),
                    None => {
                        text.push("(...)", self.theme.link);
                        let console = self.console.clone();
                        let (serial, owner, getter) = (self.serial, owner.clone(), getter.clone());
                        let name = child.name.clone();
                        return vec![
                            self.line(&key, depth, None, text)
                                .cursor_pointer()
                                .on_click(move |_, _, cx| {
                                    console
                                        .update(cx, |console, cx| {
                                            console.invoke_getter(
                                                serial,
                                                owner.clone(),
                                                getter.clone(),
                                                name.clone(),
                                                cx,
                                            )
                                        })
                                        .ok();
                                })
                                .into_any_element(),
                        ];
                    }
                }
            }
        }
        vec![self.line(&key, depth, None, text).into_any_element()]
    }

    /// The lines of a child whose value is `value`, or threw it: its own,
    /// with a triangle if it has properties, and those of its children if
    /// it's expanded.
    fn value(
        &self,
        key: &NodeKey,
        mut text: Highlighted,
        value: &RemoteObject,
        thrown: bool,
        depth: usize,
    ) -> Vec<AnyElement> {
        let preview = self.styled(&value.preview(true));
        if thrown {
            text.push("[Exception: ", self.theme.danger);
            text.append(preview);
            text.push("]", self.theme.danger);
        } else {
            text.append(preview);
        }
        let Some(object) = value.object_id.clone().filter(|_| value.is_expandable()) else {
            return vec![self.line(key, depth, None, text).into_any_element()];
        };
        let expanded = self.inspection.expanded.contains(key);
        let mut lines = vec![
            self.line(key, depth, Some(expanded), text)
                .cursor_pointer()
                .on_click(self.toggle(key, Some(object.clone())))
                .into_any_element(),
        ];
        if expanded {
            lines.extend(self.object(key, &object, depth + 1));
        }
        lines
    }

    /// A line of a tree at `depth`: a triangle, if `expanded` says whether
    /// it's expanded, then `text`.
    fn line(
        &self,
        key: &NodeKey,
        depth: usize,
        expanded: Option<bool>,
        text: Highlighted,
    ) -> gpui::Stateful<gpui::Div> {
        h_flex()
            .id(element_id(key))
            .items_start()
            .pl(px(depth as f32 * INDENT))
            .child(match expanded {
                Some(expanded) => self.triangle(expanded),
                None => div().w(px(INDENT)).flex_shrink_0().into_any_element(),
            })
            .child(text.build())
    }

    /// A line of a tree that isn't a property, as while one loads.
    fn note(&self, note: &str, color: Hsla, depth: usize) -> AnyElement {
        div()
            .pl(px((depth + 1) as f32 * INDENT))
            .text_color(color)
            .child(note.to_owned())
            .into_any_element()
    }

    fn triangle(&self, expanded: bool) -> AnyElement {
        h_flex()
            .flex_shrink_0()
            .w(px(INDENT))
            .h(rems(LINE_HEIGHT))
            .child(
                Icon::new(match expanded {
                    true => IconName::ChevronDown,
                    false => IconName::ChevronRight,
                })
                .xsmall()
                .text_color(self.theme.muted_foreground),
            )
            .into_any_element()
    }

    /// Expands or collapses the node `key`, whose children are those of
    /// `object`, if it has them, as a bucket's are its parent's.
    fn toggle(
        &self,
        key: &NodeKey,
        object: Option<ObjectId>,
    ) -> impl Fn(&gpui::ClickEvent, &mut gpui::Window, &mut App) + 'static {
        let console = self.console.clone();
        let key = key.clone();
        move |_, _, cx| {
            console
                .update(cx, |console, cx| {
                    console.toggle_node(key.clone(), object.clone(), cx)
                })
                .ok();
        }
    }

    fn styled(&self, styled: &Styled) -> Highlighted {
        let mut text = Highlighted::default();
        for (style, piece) in &styled.0 {
            text.push(piece, self.color_of(*style));
        }
        text
    }

    /// Colors as Xcode's: strings red, numbers yellow, keywords pink, names
    /// purple.
    fn color_of(&self, style: Style) -> Hsla {
        match style {
            Style::Plain | Style::ClassName | Style::Function => self.color,
            Style::Punctuation => self.theme.muted_foreground,
            Style::Name => rgb(0xd0a8ff).into(),
            Style::String | Style::Symbol => rgb(0xfc6a5d).into(),
            Style::Number => rgb(0xd0bf69).into(),
            Style::Keyword => rgb(0xfc5fa3).into(),
            Style::Error => self.theme.danger,
        }
    }
}

/// An id for a node's element, unique among the rows' trees.
fn element_id(key: &NodeKey) -> gpui::ElementId {
    let mut hasher = DefaultHasher::new();
    key.hash(&mut hasher);
    ("console-value", hasher.finish() as usize).into()
}
