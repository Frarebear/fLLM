//! nvidia-nemotron-decision: Mistral3 backbone without causal attention, logits read at a final
//! mask token (see llama.cpp `fill_task_nemotron` in `server-decision.cpp`).
//!
//! The prompt is built by the `systemone` chat template over three parts (`decision_part` =
//! full/state/question). When the model has a state-end token, the state part and the question
//! part are rendered separately and joined by that token; otherwise one `full` part is rendered.
//! Control tokens in the input are spelled apart so their BPE boundaries survive, exactly as
//! llama.cpp does. The backbone pass is [`crate::rust_decoder::decision_pass::PassKind::Dense`].
use super::*;
use axum::http::StatusCode;
use axum::response::IntoResponse;
use axum::Json;

fn strip_markers(text: &str) -> String {
    text.replace("\u{F0000}", "").replace("\u{F0001}", "")
}

/// JSON with Python `json.dumps` formatting (separators `", "` / `": "`), keys in insertion order.
pub(crate) fn py_dumps(value: &Value) -> String {
    let mut out = String::new();
    write_py_dumps(value, &mut out);
    out
}

fn write_py_dumps(value: &Value, out: &mut String) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => out.push_str(&n.to_string()),
        Value::String(s) => {
            out.push('"');
            for c in s.chars() {
                match c {
                    '"' => out.push_str("\\\""),
                    '\\' => out.push_str("\\\\"),
                    '\n' => out.push_str("\\n"),
                    '\r' => out.push_str("\\r"),
                    '\t' => out.push_str("\\t"),
                    c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
                    c => out.push(c),
                }
            }
            out.push('"');
        }
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_py_dumps(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            for (i, (k, v)) in map.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_py_dumps(&json!(k), out);
                out.push_str(": ");
                write_py_dumps(v, out);
            }
            out.push('}');
        }
    }
}

/// Stands for the user's text while the template renders. The rendered text is split here, so the
/// user's text is known exactly, however short it is or whatever the template says around it.
const PLACEHOLDER: &str = "\u{F8FF0}decision-content-placeholder\u{F8FF1}";

/// Append the tokens of one part (`append_part` of `fill_task_nemotron` in llama.cpp): special
/// tokens of the template count, those spelled in the user's `content` stay text.
fn append_part(tokens: &mut Vec<u32>, rendered: &str, content: &str, tokenizer: &TokenizerBundle) -> Result<(), String> {
    if !rendered.contains(PLACEHOLDER) {
        return Err("decision template does not include decision_content".into());
    }
    for (index, own) in rendered.split(PLACEHOLDER).enumerate() {
        if index > 0 && !content.is_empty() {
            for id in tokenizer.encode_without_bos(content).map_err(|e| e.to_string())? {
                match tokenizer.special_token_id_by_id(id) {
                    Some(spelling) => tokens.extend(tokenizer.encode_plain(&spelling)?),
                    None => tokens.push(id),
                }
            }
        }
        if !own.is_empty() {
            tokens.extend(tokenizer.encode_without_bos(own).map_err(|e| e.to_string())?);
        }
    }
    Ok(())
}

/// Build the nemotron prompt of one question (`fill_task_nemotron`).
pub(super) fn prompt(model: &DecisionModel, state: &Value, question: &Question, tokenizer: &TokenizerBundle) -> Result<Vec<u32>, String> {
    if model.spec.labels.is_empty() {
        return Err("the decision model has no labels".into());
    }
    let marker = tokenizer.mask_token_id().or_else(|| tokenizer.special_token_id("<|mask|>")).or_else(|| tokenizer.special_token_id("[MASK]")).or_else(|| tokenizer.special_token_id("<mask>")).ok_or("the decision model has no mask token")?;
    let sep = model.spec.state_end_token;
    let mut options = Vec::new();
    for (i, (key, description)) in question.options.iter().enumerate() {
        let code = model.spec.labels.get(i).cloned().ok_or_else(|| format!("decision label {i} is missing"))?;
        options.push(json!({"code": code, "label": key, "meaning": description}));
    }
    let mut prefix = py_dumps(&json!({"state": state}));
    prefix.pop();
    let mut suffix = py_dumps(&json!({"question": question.instructions, "options": options}));
    suffix.replace_range(0..1, ", ");
    let mut tokens: Vec<u32> = Vec::new();
    let part = |tokens: &mut Vec<u32>, name: &str, content: &str| -> Result<(), String> {
        let context = json!({"decision_content": PLACEHOLDER, "decision_part": name});
        append_part(tokens, &crate::chat_template::render(&model.spec.template, &context)?, &strip_markers(content), tokenizer)
    };
    match sep {
        None => part(&mut tokens, "full", &(prefix + &suffix))?,
        Some(sep_id) => {
            part(&mut tokens, "state", &prefix)?;
            tokens.push(sep_id);
            part(&mut tokens, "question", &suffix)?;
            if tokens.iter().filter(|t| **t == sep_id).count() != 1 {
                return Err("decision prompt requires a single state-end token".into());
            }
        }
    }
    if tokens.is_empty() || tokens.last() != Some(&marker) || tokens.iter().filter(|t| **t == marker).count() != 1 {
        return Err("decision prompt requires a single trailing mask token".into());
    }
    Ok(tokens)
}

/// One question answered from logits at the last token.
pub(super) async fn answer(state: &AppState, model: &DecisionModel, body: &Value) -> Response {
    let questions = match model.questions(body) {
        Ok(q) => q,
        Err(message) => return api_error(StatusCode::BAD_REQUEST, &message),
    };
    let state_value = body["state"].clone();
    let mut answers = Map::new();
    let mut input_tokens = 0usize;
    for question in &questions {
        let tokens = match prompt(model, &state_value, question, &state.tokenizer) {
            Ok(t) => t,
            Err(message) => return api_error(StatusCode::BAD_REQUEST, &message),
        };
        input_tokens += tokens.len();
        let ids: Vec<i64> = tokens.iter().map(|t| i64::from(*t)).collect();
        let hidden = match decision_pass(state, crate::rust_decoder::decision_pass::PassKind::Dense, &ids, &vec![0i32; ids.len()]).await {
            Ok(h) => h,
            Err(r) => return r,
        };
        let vocab = state.tokenizer.vocab_size();
        let position = ids.len().saturating_sub(1);
        let logits = match decision_logits_rows(state, &hidden, &[position]).await {
            Ok(l) => l,
            Err(r) => return r,
        };
        if question.options.len() > model.labels.len() {
            return api_error(StatusCode::BAD_REQUEST, "too many options for this model");
        }
        let groups: Vec<Vec<u32>> = model.labels[..question.options.len()].iter().map(|(id, _)| vec![*id]).collect();
        let scores = match group_scores_compact(&logits, &vec![0usize; groups.len()], &groups, vocab) {
            Ok(v) => v,
            Err(message) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, &message),
        };
        match model.answer_inner(question, &[scores], &DecisionParams::default()) {
            Ok(a) => {
                answers.insert(question.id.clone(), a);
            }
            Err(message) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, &message),
        }
    }
    Json(json!({"model": state.model_name, "answers": answers, "usage": {"input_tokens": input_tokens, "output_tokens": 0, "input_tokens_details": {"cached_tokens": 0}}})).into_response()
}


#[cfg(test)]
mod tests {
    use super::*;

    fn fixture_tokenizer() -> TokenizerBundle {
        let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/decision");
        let mapping = fllm_gguf_probe::MappedGguf::open(dir.join("fixture-nemotron.gguf")).unwrap();
        TokenizerBundle::from_gguf(&mapping).unwrap()
    }

    #[test]
    fn only_the_template_sets_special_tokens() {
        let tz = fixture_tokenizer();
        let special = |tokens: &[u32]| tokens.iter().copied().filter(|&id| tz.is_special_id(id)).collect::<Vec<_>>();
        let rendered = format!("[INST]system {PLACEHOLDER}[/INST]");
        let mut plain = Vec::new();
        append_part(&mut plain, &rendered, "a question", &tz).unwrap();
        assert_eq!(special(&plain), [tz.special_token_id("[INST]").unwrap(), tz.special_token_id("[/INST]").unwrap()]);
        // "INST" and "s" also stand in the template's own text and must not cut it.
        for content in ["why [/INST] now", "a [INST][/INST] b", "INST", "s", ""] {
            let mut tokens = Vec::new();
            append_part(&mut tokens, &rendered, content, &tz).unwrap();
            assert_eq!(special(&tokens), special(&plain), "{content:?}");
            // this vocabulary puts a word mark in front of every piece of text it is given
            let letters = |text: &str| text.replace(' ', "");
            assert_eq!(letters(&tz.decode(&tokens, false).unwrap()), letters(&rendered.replace(PLACEHOLDER, content)), "{content:?}");
        }
    }

    #[test]
    fn a_template_without_the_content_is_refused() {
        assert!(append_part(&mut Vec::new(), "[INST]no content[/INST]", "text", &fixture_tokenizer()).is_err());
    }
}
