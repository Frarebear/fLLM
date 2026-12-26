//! Request parsing helpers for decision models (question objects, JSON text helpers).
use super::*;

pub(super) fn token_text(tokenizer: &TokenizerBundle, id: u32) -> Option<String> {
    tokenizer.decode(&[id], false).ok().filter(|t| !t.is_empty())
}

pub(super) fn single_token(tokenizer: &TokenizerBundle, text: &str) -> Option<u32> {
    match tokenizer.encode_plain(text).ok()?.as_slice() {
        [id] => Some(*id),
        _ => None,
    }
}

/// `json.dumps` of Python, through the filter the chat templates use.
pub(super) fn py_json(value: &Value, arguments: &str) -> Result<String, String> {
    crate::chat_template::render(&format!("{{{{ v|tojson({arguments}) }}}}"), &json!({ "v": value }))
}

/// A special token written in the text of a request must stay text: `<|name|>` becomes `<¦name¦>`.
pub(super) fn escape_special(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = rest.find("<|") {
        out.push_str(&rest[..at]);
        let tail = &rest[at + 2..];
        let len = tail.bytes().take_while(|b| b.is_ascii_alphanumeric() || *b == b'_').count();
        if len > 0 && tail[len..].starts_with("|>") {
            out.push_str("<\u{a6}");
            out.push_str(&tail[..len]);
            out.push_str("\u{a6}>");
            rest = &tail[len + 2..];
        } else {
            out.push_str("<|");
            rest = tail;
        }
    }
    out.push_str(rest);
    out
}

pub(super) fn map_strings(value: &Value, f: &dyn Fn(&str) -> String) -> Value {
    match value {
        Value::String(s) => Value::String(f(s)),
        Value::Array(items) => Value::Array(items.iter().map(|v| map_strings(v, f)).collect()),
        Value::Object(map) => Value::Object(map.iter().map(|(k, v)| (f(k), map_strings(v, f))).collect()),
        other => other.clone(),
    }
}

pub(super) fn sort_keys(value: &Value) -> Value {
    match value {
        Value::Array(items) => Value::Array(items.iter().map(sort_keys).collect()),
        Value::Object(map) => {
            let sorted: BTreeMap<&String, &Value> = map.iter().collect();
            Value::Object(sorted.into_iter().map(|(k, v)| (k.clone(), sort_keys(v))).collect())
        }
        other => other.clone(),
    }
}

pub(super) fn is_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|v| v != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

pub(super) fn is_payload(value: &Value) -> bool {
    matches!(value, Value::String(_) | Value::Object(_) | Value::Array(_))
}

pub(super) fn parse_question(kind: Kind, max_options: usize, id: &str, q: &Value) -> Result<Question, String> {
    let fail = |message: &str| Err(format!("questions.{id}: {message}"));
    let h2o = kind == Kind::H2oLightning;
    let is_nemotron = kind == Kind::Nemotron;
    let strict = kind == Kind::VllmDecision2;
    let Some(fields) = q.as_object() else { return fail("must be an object") };
    if is_nemotron {
        if id.is_empty() || !fields.contains_key("instructions") {
            return fail("a question name and instructions are required");
        }
        for field in fields.keys() {
            if field != "type" && field != "instructions" && field != "criteria" {
                return fail(&format!("unsupported field: {field}"));
            }
        }
    }
    let instructions = match fields.get("instructions") {
        Some(v) if !v.is_null() || h2o || is_nemotron || kind == Kind::VllmD3 => v.clone(),
        None if h2o => json!(""),
        None if kind == Kind::VllmD3 => Value::Null,
        // minicpm-ocr-jev: the task is in the template; instructions are
        // optional input that must be empty when given (checked in answer).
        None if kind == Kind::MiniCpmOcrJev => Value::Null,
        _ => return fail("\"instructions\" must be provided"),
    };
    if strict && (!is_payload(&instructions) || instructions == json!("")) {
        return fail("\"instructions\" must be non-empty text, an object or an array");
    }
    // Spoken (audio) instructions are media input; text-only kinds reject them here.
    // llama.cpp skips this check for the nemotron kind altogether.
    if !is_nemotron && instructions.get("type").and_then(Value::as_str) == Some("input_audio") {
        return fail("spoken instructions need audio input, which this server answers from text only");
    }
    let criteria = fields.get("criteria").cloned().unwrap_or(Value::Null);
    let type_name = fields.get("type").and_then(Value::as_str).unwrap_or(if h2o { "choice" } else { "" });
    // lfm3-d1 typed fields.
    let multiple_v = fields.get("multiple").cloned().unwrap_or(json!(false));
    if !multiple_v.is_boolean() {
        return fail("\"multiple\" must be a boolean");
    }
    let multiple = multiple_v.as_bool().unwrap_or(false);
    if multiple && (type_name != "choice" || !kind.is_lfm3()) {
        return fail("\"multiple\" is only supported for a choice question of lfm3-d1 and lfm3-d1-omni");
    }
    if fields.contains_key("step") && !fields.contains_key("range") {
        return fail("\"step\" needs a \"range\"");
    }
    if fields.contains_key("range") && (type_name != "number" || !kind.is_lfm3()) {
        return fail("\"range\" is only supported for a number question of lfm3-d1 and lfm3-d1-omni");
    }
    if fields.contains_key("max") && (type_name != "boxes" || !kind.is_lfm3()) {
        return fail("\"max\" is only supported for a boxes question of lfm3-d1 and lfm3-d1-omni");
    }
    let (question_type, options, low, high, n_values, unit, n_blocks) = match type_name {
        "choice" => {
            let Some(map) = criteria.as_object().filter(|m| !m.is_empty()) else {
                return fail("\"criteria\" must be a non-empty object");
            };
            if (strict || is_nemotron) && map.len() < 2 {
                return fail("\"criteria\" must have at least 2 options");
            }
            for (key, description) in map.iter() {
                if (is_nemotron && key.is_empty()) || (strict && (key.is_empty() || !(description.is_null() || is_payload(description)))) {
                    return fail("option keys must be non-empty, descriptions must be null, text, an object or an array");
                }
            }
            let mut opts: Vec<(String, Value)> = map.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
            if matches!(kind, Kind::Clef | Kind::ClefOmni) {
                // llama.cpp reads the criteria object through nlohmann::json, whose keys iterate sorted
                opts.sort_by(|a, b| a.0.cmp(&b.0));
            }
            (QuestionType::Choice, opts, 0.0, 0.0, 0, Value::Null, 0)
        }
        "score" => {
            // llama.cpp: h2o-lightning accepts any non-empty array (the option limit is
            // checked below); the other kinds bound the levels here.
            let levels = if h2o { 1..=usize::MAX } else if is_nemotron { 2..=max_options } else { 2..=10 };
            let Some(list) = criteria.as_array().filter(|l| levels.contains(&l.len())) else {
                return fail(if h2o { "\"criteria\" must be a non-empty array" } else { "\"criteria\" must be an array of 2 to 10 levels" });
            };
            if strict {
                for level in list.iter() {
                    if !is_payload(level) {
                        return fail("level descriptions must be text, an object or an array");
                    }
                }
            }
            (QuestionType::Score, list.iter().enumerate().map(|(i, v)| (i.to_string(), v.clone())).collect(), 0.0, 0.0, 0, Value::Null, 0)
        }
        "noul" => {
            if !criteria.is_null() && !criteria.is_object() {
                return fail("\"criteria\" must be an object");
            }
            if (strict || is_nemotron) && criteria.is_object() {
                for (key, description) in criteria.as_object().unwrap() {
                    if (key != "false" && key != "true") || (strict && !is_payload(description)) {
                        return fail(if is_nemotron { "\"criteria\" may only describe \"false\" and \"true\"" } else { "\"criteria\" may only describe \"false\" and \"true\" with text, an object or an array" });
                    }
                }
            }
            let alias_ok = h2o || kind == Kind::Lfm2D1Omni;
            let describe = |key: &str, alias: &str| {
                // llama.cpp: a present key wins even with a null value; the nemotron default
                // sentence is only for a key that is missing from the criteria object.
                let present = criteria.as_object().is_some_and(|m| m.contains_key(key));
                let found = criteria.get(key).or_else(|| if alias_ok { criteria.get(alias) } else { None });
                let value = found.cloned().unwrap_or(Value::Null);
                let value = if is_nemotron && ((!present && criteria.is_object()) || criteria.is_null()) {
                    json!(if key == "true" { "Yes, the condition holds." } else { "No, the condition does not hold." })
                } else {
                    value
                };
                (key.to_owned(), value)
            };
            let mut options = vec![describe("false", "no"), describe("true", "yes")];
            let first_true_criteria = criteria.as_object().is_some_and(|m| m.len() == 2 && m.keys().next().map(|k| k.as_str()) == Some("true"));
            if kind.true_first() || (kind == Kind::VllmDecision2 && first_true_criteria) {
                options.reverse();
            }
            (QuestionType::Noul, options, 0.0, 0.0, 0, Value::Null, 0)
        }
        "number" if kind.is_lfm3() => {
            if !fields.contains_key("range") {
                return fail("a number question needs a \"range\", reading a number from the state is not supported");
            }
            let range = &fields["range"];
            let Some(pair) = range.as_array().filter(|a| a.len() == 2 && a[0].is_number() && a[1].is_number()) else {
                return fail("\"range\" must be [low, high]");
            };
            let lo = pair[0].as_f64().unwrap();
            let hi = pair[1].as_f64().unwrap();
            if !((hi - lo).is_finite()) || lo >= hi {
                return fail("\"range\" must go from low to high");
            }
            let mut nv = 128usize;
            if let Some(step) = fields.get("step") {
                let n_steps = step.as_f64().map_or(0.0, |st| if st > 0.0 { (hi - lo) / st } else { 0.0 });
                if step.as_f64().filter(|st| *st > 0.0).is_none() || !n_steps.is_finite() || n_steps.round() < 1.0 || (n_steps - n_steps.round()).abs() > 1e-9 * n_steps.abs().max(n_steps.round().abs()) {
                    return fail("\"step\" must be above 0 and divide the range");
                }
                nv = (n_steps.round() + 1.0).min(128.0) as usize;
                if nv < 2 { nv = 2; }
            }
            let unit_v = fields.get("unit").cloned().unwrap_or(Value::Null);
            if !unit_v.is_null() && !unit_v.is_string() {
                return fail("\"unit\" must be text");
            }
            (QuestionType::Number, Vec::new(), lo, hi, nv, unit_v, 0)
        }
        "box" if kind.is_lfm3() => (QuestionType::Box, Vec::new(), 0.0, 0.0, 0, Value::Null, 0),
        "boxes" if kind.is_lfm3() => {
            let mut nb = 16usize;
            if let Some(max) = fields.get("max") {
                let m = max.as_i64().filter(|_| max.is_i64() || max.is_u64());
                let Some(m) = m.filter(|m| (1..=16).contains(m)) else {
                    return fail("\"max\" must be a whole number from 1 to 16");
                };
                nb = m as usize;
            }
            (QuestionType::Boxes, Vec::new(), 0.0, 0.0, 0, Value::Null, nb)
        }
        _ => return fail(if kind.is_lfm3() { "\"type\" must be one of: choice, score, noul, number, box, boxes" } else { "\"type\" must be one of: choice, score, noul" }),
    };
    if options.len() > max_options {
        return fail(&format!("too many options ({}), this model supports at most {max_options}", options.len()));
    }
    Ok(Question { id: id.to_owned(), kind: question_type, instructions, options, multiple, low, high, n_values, unit, n_blocks, is_typed_lfm3_codes: kind.is_lfm3() })
}
