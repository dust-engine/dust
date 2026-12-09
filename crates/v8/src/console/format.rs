//! Values as a browser's console shows them inline, in styled pieces of text,
//! and the arguments of `console`'s calls as the parts of a message.

use std::fmt::Write as _;

use super::protocol::{ObjectPreview, PropertyPreview, RemoteObject, ValueType};

/// How a piece of [`Styled`] text is shown, which a console picks colors for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Style {
    Plain,
    /// Brackets, separators, and what stands in for what isn't shown, such as
    /// `…`.
    Punctuation,
    /// A property's name.
    Name,
    String,
    /// A number or BigInt.
    Number,
    /// `null`, `undefined`, `true` and `false`.
    Keyword,
    Symbol,
    Function,
    Error,
    /// An object's class, such as `Map(2)` or `Point`.
    ClassName,
}

/// Text in styled pieces.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Styled(pub Vec<(Style, String)>);

impl Styled {
    pub fn push(&mut self, style: Style, text: impl Into<String>) {
        self.0.push((style, text.into()));
    }

    pub fn append(&mut self, other: Styled) {
        self.0.extend(other.0);
    }

    pub fn text(&self) -> String {
        self.0.iter().map(|(_, text)| text.as_str()).collect()
    }

    fn of(style: Style, text: impl Into<String>) -> Styled {
        Styled(vec![(style, text.into())])
    }
}

impl RemoteObject {
    /// The value as a console shows it inline: a string in quotes if
    /// `quote_strings`, as a line's value is, rather than as itself, as an
    /// argument to `console.log` is; an object as a preview of its properties,
    /// such as `{x: 1, y: 2}` or `(2) [1, 2]`.
    pub fn preview(&self, quote_strings: bool) -> Styled {
        let description = self.description.as_deref();
        match self.ty {
            ValueType::Undefined => Styled::of(Style::Keyword, "undefined"),
            ValueType::String => {
                let string = self.value.as_ref().and_then(|value| value.as_str());
                let string = string.unwrap_or_default();
                match quote_strings {
                    true => Styled::of(Style::String, quoted(string)),
                    false => Styled::of(Style::Plain, string),
                }
            }
            ValueType::Number | ValueType::Bigint | ValueType::Boolean => {
                let text = description
                    .map(str::to_owned)
                    .or_else(|| self.unserializable_value.clone())
                    .or_else(|| self.value.as_ref().map(ToString::to_string))
                    .unwrap_or_default();
                let style = match self.ty {
                    ValueType::Boolean => Style::Keyword,
                    _ => Style::Number,
                };
                Styled::of(style, text)
            }
            ValueType::Symbol => Styled::of(Style::Symbol, description.unwrap_or("Symbol()")),
            ValueType::Function => Styled::of(Style::Function, function(description)),
            _ => match self.subtype.as_deref() {
                Some("null") => Styled::of(Style::Keyword, "null"),
                // With its stack.
                Some("error") => Styled::of(Style::Error, description.unwrap_or("Error")),
                _ => match &self.preview {
                    Some(preview) => object_preview(preview),
                    None => Styled::of(Style::ClassName, description.unwrap_or("Object")),
                },
            },
        }
    }
}

/// A function as Chrome shows it inline: `ƒ` and the first line of its
/// source.
fn function(source: Option<&str>) -> String {
    let line = source
        .unwrap_or_default()
        .lines()
        .next()
        .unwrap_or_default();
    let line = line.strip_prefix("function").unwrap_or(line).trim();
    format!("ƒ {line}")
}

fn quoted(string: &str) -> String {
    format!("'{}'", string.replace('\\', "\\\\").replace('\'', "\\'"))
}

/// An object's preview: `{x: 1}`, `(2) [1, 2]`, `Point {x: 1}`,
/// `Map(1) {'a' => 1}`; or, as an entry's key or value, a primitive.
fn object_preview(preview: &ObjectPreview) -> Styled {
    let description = preview.description.as_deref().unwrap_or("Object");
    match (preview.ty, preview.subtype.as_deref()) {
        (ValueType::String, _) => return Styled::of(Style::String, quoted(description)),
        (ValueType::Number | ValueType::Bigint, _) => {
            return Styled::of(Style::Number, description);
        }
        (ValueType::Boolean | ValueType::Undefined, _) | (_, Some("null")) => {
            return Styled::of(Style::Keyword, description);
        }
        (ValueType::Symbol, _) => return Styled::of(Style::Symbol, description),
        (ValueType::Function, _) => {
            return Styled::of(Style::Function, function(Some(description)));
        }
        (_, Some("error")) => return Styled::of(Style::Error, description),
        _ => {}
    }
    let array = matches!(preview.subtype.as_deref(), Some("array" | "typedarray"));
    let mut text = Styled::default();
    if array {
        // `Array(2)` as `(2)`, as Chrome shows it.
        let length = description.strip_prefix("Array").unwrap_or(description);
        text.push(Style::ClassName, length);
        text.push(Style::Punctuation, " [");
    } else if description == "Object" {
        text.push(Style::Punctuation, "{");
    } else {
        text.push(Style::ClassName, description);
        text.push(Style::Punctuation, " {");
    }
    let mut first = true;
    let mut separate = |text: &mut Styled| {
        if !std::mem::take(&mut first) {
            text.push(Style::Punctuation, ", ");
        }
    };
    if preview.entries.is_empty() {
        for property in &preview.properties {
            separate(&mut text);
            if !(array && property.name.parse::<u32>().is_ok()) {
                text.push(Style::Name, &property.name);
                text.push(Style::Punctuation, ": ");
            }
            text.append(property_preview(property));
        }
    } else {
        // A map's or set's preview has its `size` among its properties,
        // which its description shows already.
        for entry in &preview.entries {
            separate(&mut text);
            if let Some(key) = &entry.key {
                text.append(object_preview(key));
                text.push(Style::Punctuation, " => ");
            }
            text.append(object_preview(&entry.value));
        }
    }
    if preview.overflow {
        separate(&mut text);
        text.push(Style::Punctuation, "…");
    }
    text.push(Style::Punctuation, if array { "]" } else { "}" });
    text
}

/// A property's value in a preview.
fn property_preview(property: &PropertyPreview) -> Styled {
    if let Some(preview) = &property.value_preview {
        return object_preview(preview);
    }
    let value = property.value.as_deref().unwrap_or_default();
    match property.ty {
        ValueType::String => Styled::of(Style::String, quoted(value)),
        ValueType::Number | ValueType::Bigint => Styled::of(Style::Number, value),
        ValueType::Boolean | ValueType::Undefined => Styled::of(Style::Keyword, value),
        ValueType::Symbol => Styled::of(Style::Symbol, value),
        ValueType::Function => Styled::of(Style::Function, "ƒ"),
        ValueType::Accessor => Styled::of(Style::Punctuation, "(...)"),
        ValueType::Object if property.subtype.as_deref() == Some("null") => {
            Styled::of(Style::Keyword, "null")
        }
        ValueType::Object => Styled::of(Style::ClassName, value),
    }
}

/// A piece of a console message: text, or a value, which a console can show
/// to be explored.
#[derive(Clone, Debug, PartialEq)]
pub enum Part {
    Text(String),
    Value(Box<RemoteObject>),
}

impl Part {
    /// The part as text: a value as its preview.
    pub fn text(&self) -> String {
        match self {
            Part::Text(text) => text.clone(),
            Part::Value(value) => value.preview(false).text(),
        }
    }
}

/// The arguments of a call, separated by spaces, as a browser's console shows
/// them: after the substitutions of a first argument that's a string, the
/// strings as themselves and the other values to explore.
///
/// V8 has already made the substitutions that convert values, `%s`, `%d`,
/// `%i` and `%f`, as the Console Standard's Formatter does; `%o` and `%O`
/// stand for a value, `%c` for styles, which aren't shown.
pub(super) fn parts(args: &[RemoteObject]) -> Vec<Part> {
    let mut parts = Vec::new();
    let mut rest = args;
    let mut text = String::new();
    if let Some((first, after)) = args.split_first()
        && first.ty == ValueType::String
        && let Some(format) = first.value.as_ref().and_then(|value| value.as_str())
    {
        rest = after;
        let mut chars = format.chars().peekable();
        while let Some(char) = chars.next() {
            let specifier = chars.peek().copied().filter(|_| char == '%');
            match specifier {
                Some('%') => {
                    chars.next();
                    text.push('%');
                }
                Some(specifier @ ('s' | 'd' | 'i' | 'f' | 'o' | 'O' | 'c')) if !rest.is_empty() => {
                    chars.next();
                    let (arg, after) = rest.split_first().unwrap();
                    rest = after;
                    match specifier {
                        's' => text.push_str(&arg.preview(false).text()),
                        'd' | 'i' => text.push_str(&integer(arg)),
                        'f' => text.push_str(&match arg.ty {
                            ValueType::Number => arg.preview(false).text(),
                            _ => "NaN".to_owned(),
                        }),
                        // Styles, which aren't shown.
                        'c' => {}
                        _ => {
                            if !text.is_empty() {
                                parts.push(Part::Text(std::mem::take(&mut text)));
                            }
                            parts.push(Part::Value(Box::new(arg.clone())));
                        }
                    }
                }
                _ => text.push(char),
            }
        }
    }
    for arg in rest {
        if !text.is_empty() || !parts.is_empty() {
            text.push(' ');
        }
        match arg.ty {
            ValueType::String => {
                text.push_str(
                    arg.value
                        .as_ref()
                        .and_then(|value| value.as_str())
                        .unwrap_or_default(),
                );
            }
            _ => {
                if !text.is_empty() {
                    parts.push(Part::Text(std::mem::take(&mut text)));
                }
                parts.push(Part::Value(Box::new(arg.clone())));
            }
        }
    }
    if !text.is_empty() {
        parts.push(Part::Text(text));
    }
    parts
}

/// `%d` and `%i`: a number's integer part, `NaN` for other values.
fn integer(arg: &RemoteObject) -> String {
    match (arg.ty, arg.value.as_ref().and_then(|value| value.as_f64())) {
        (ValueType::Number, Some(number)) => format!("{}", number.trunc()),
        (ValueType::Bigint, _) => arg.preview(false).text(),
        _ => "NaN".to_owned(),
    }
}

/// `console.table(data)`'s grid: a row for each of the data's properties,
/// with a column for each of their own properties, and one, `Value`, for
/// those that aren't objects. Other arguments, such as the columns to show,
/// are left out. `None` if the data isn't an object with a preview.
pub(super) fn table(data: &RemoteObject) -> Option<String> {
    let preview = data
        .preview
        .as_ref()
        .filter(|_| data.ty == ValueType::Object)?;
    let mut columns: Vec<&str> = Vec::new();
    let mut values = false;
    for property in &preview.properties {
        match &property.value_preview {
            Some(row) => {
                for cell in &row.properties {
                    if !columns.contains(&cell.name.as_str()) {
                        columns.push(&cell.name);
                    }
                }
            }
            None => values = true,
        }
    }
    let mut header = vec!["(index)".to_owned()];
    header.extend(columns.iter().map(|&column| column.to_owned()));
    if values {
        header.push("Value".to_owned());
    }
    let mut rows = vec![header];
    for property in &preview.properties {
        let mut row = vec![property.name.clone()];
        let cells = property.value_preview.as_ref().map(|row| &row.properties);
        for column in &columns {
            let cell = cells
                .and_then(|cells| cells.iter().find(|cell| cell.name == *column))
                .map(|cell| property_preview(cell).text());
            row.push(cell.unwrap_or_default());
        }
        if values {
            row.push(match cells {
                Some(_) => String::new(),
                None => property_preview(property).text(),
            });
        }
        rows.push(row);
    }
    let widths: Vec<usize> = (0..rows[0].len())
        .map(|column| {
            rows.iter()
                .map(|row| row[column].chars().count())
                .max()
                .unwrap()
        })
        .collect();
    let mut text = String::new();
    let rule = |text: &mut String| {
        for width in &widths {
            text.push('+');
            text.push_str(&"-".repeat(width + 2));
        }
        text.push('+');
    };
    rule(&mut text);
    for (index, row) in rows.iter().enumerate() {
        text.push('\n');
        for (cell, width) in row.iter().zip(&widths) {
            let _ = write!(text, "| {cell:width$} ");
        }
        text.push('|');
        if index == 0 {
            text.push('\n');
            rule(&mut text);
        }
    }
    text.push('\n');
    rule(&mut text);
    Some(text)
}
