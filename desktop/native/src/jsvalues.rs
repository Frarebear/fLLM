//! JavaScript value wording shared by the chat and the Code page: how a JSON value reads
//! as a text (`String(value)`), the empty text for a missing one, and the first `n`
//! UTF-16 units of a text. These helpers used to live in the computer-use module; the
//! chat and the cards read them too, so they stand on their own now.

use serde_json::Value;

/// `String(value)` of JavaScript for a JSON value (`null` is `"null"`; arrays join with commas
/// and read `null` as nothing).
pub fn js_string(v: &Value) -> String {
    match v {
        Value::Null => "null".into(),
        Value::Bool(b) => b.to_string(),
        Value::Number(n) => crate::loopguard::js_number(n.as_f64().unwrap_or(f64::NAN)),
        Value::String(s) => s.clone(),
        Value::Array(items) => items.iter().map(|i| if i.is_null() { String::new() } else { js_string(i) }).collect::<Vec<_>>().join(","),
        Value::Object(_) => "[object Object]".into(),
    }
}

/// `String(x ?? '')`: nothing for a missing or `null` value.
pub fn text_or_empty(v: Option<&Value>) -> String {
    match v {
        None | Some(Value::Null) => String::new(),
        Some(other) => js_string(other),
    }
}


/// The first `n` UTF-16 units of a text (`String.prototype.slice(0, n)`).
pub fn slice_units(text: &str, n: usize) -> String {
    let mut used = 0;
    let mut out = String::new();
    for c in text.chars() {
        used += c.len_utf16();
        if used > n {
            break;
        }
        out.push(c);
    }
    out
}
