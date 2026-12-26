//! Request handlers for the joint-head kinds (clef, clef-omni, vllm-decision2) and the
//! LFM2-d1-omni transformer head: render the prompt, run the backbone pass through the
//! worker, score with the head, and format the answers.
use super::laya::type_column;
use super::span::{joint_layout, JointLayout};

/// CLEF scores: run the backbone through the worker, then the joint head.
pub(super) fn clef_scores(model: &super::DecisionModel, hidden: &[f32], layout: &JointLayout, questions: &[super::Question]) -> Result<Vec<Vec<f64>>, String> {
    let head = model.clef_head.as_ref().ok_or("the CLEF decision head could not be loaded")?;
    let tokens = &layout.tokens[..];
    let hidden_size = hidden.len() / tokens.len().max(1);
    // Lexical rows: token embeddings of the prompt tokens (from the model file).
    let lexical = model.token_embeddings(&layout.tokens, hidden_size)?;
    let mut types = Vec::new();
    let mut option_question = Vec::new();
    for q in questions {
        types.push(match q.kind {
            super::QuestionType::Noul => 0usize,
            super::QuestionType::Choice => 1usize,
            super::QuestionType::Score => 2usize,
            _ => return Err("the CLEF head reads only choice, score and noul questions".to_owned()),
        });
    }
    for oi in 0..layout.options.len() {
        option_question.push(*layout.option_question.get(oi).ok_or("unexpected layout of the decision prompt")?);
    }
    let all = head.score(hidden, tokens, &layout.questions, &layout.options, &types, &option_question, &lexical)?;
    // Split the flat option scores over the questions.
    let mut out: Vec<Vec<f64>> = Vec::with_capacity(questions.len());
    let mut cursor = 0usize;
    for q in questions {
        let n = q.options.len();
        if cursor + n > all.len() {
            return Err("the CLEF head returned too few scores".into());
        }
        out.push(all[cursor..cursor + n].to_vec());
        cursor += n;
    }
    Ok(out)
}

/// vllm-decision2: causal backbone pass, span head at the last token of each span.
pub(super) async fn answer_decision2(state: &crate::server::AppState, model: &super::DecisionModel, body: &serde_json::Value) -> axum::response::Response {
    use axum::http::StatusCode;
    use axum::response::IntoResponse;
    use axum::Json;
    let questions = match model.questions(body) {
        Ok(q) => q,
        Err(message) => return super::api_error(StatusCode::BAD_REQUEST, &message),
    };
    let state_value = match model.prepare_state(&body["state"], &state.tokenizer) {
        Ok(v) => v,
        Err(message) => return super::api_error(StatusCode::BAD_REQUEST, &message),
    };
    let head = match &model.span_head {
        Some(h) => h,
        None => return super::api_error(StatusCode::INTERNAL_SERVER_ERROR, "the decision head of this model could not be loaded"),
    };
    let mut answers = serde_json::Map::new();
    let mut input_tokens = 0usize;
    // Build every question's joint prompt first, then read the span-end hidden
    // states of all prompts in one worker pass: the causal backbone goes through
    // the ordinary forward with its KV cache, so the state shared by the prompts
    // is evaluated once (the worker's common-prefix sharing), like llama.cpp's
    // scheduler tasks. The rows are the final-norm hidden states the span head
    // reads (the same rows the whole-prompt pass returns).
    let mut jobs: Vec<(usize, Vec<i64>, Vec<usize>)> = Vec::with_capacity(questions.len());
    for (qi, question) in questions.iter().enumerate() {
        let text = match model.render_clef_prompt(&state_value, std::slice::from_ref(question), &state.tokenizer) {
            Ok(t) => t,
            Err(message) => return super::api_error(StatusCode::BAD_REQUEST, &message),
        };
        let tokens: Vec<u32> = match state.tokenizer.encode_without_bos(&text) {
            Ok(t) => t,
            Err(message) => return super::api_error(StatusCode::BAD_REQUEST, &message),
        };
        let layout = match joint_layout(&tokens, "<<clef:sep>>", &state.tokenizer) {
            Ok(l) => l,
            Err(message) => return super::api_error(StatusCode::BAD_REQUEST, &message),
        };
        input_tokens += layout.tokens.len();
        if layout.tokens.len() > state.max_context {
            return super::context_length_error(state.max_context, layout.tokens.len(), 0);
        }
        let Some(query_span) = layout.questions.first().copied() else {
            return super::api_error(StatusCode::INTERNAL_SERVER_ERROR, "unexpected layout of the decision prompt");
        };
        let mut positions = vec![query_span.1.saturating_sub(1)];
        positions.extend(layout.options.iter().map(|s| s.1.saturating_sub(1)));
        jobs.push((qi, layout.tokens.iter().map(|t| i64::from(*t)).collect(), positions));
    }
    let prompts: Vec<(Vec<i64>, Vec<usize>)> = jobs.iter().map(|(_, t, p)| (t.clone(), p.clone())).collect();
    let (tx, rx) = tokio::sync::oneshot::channel();
    let unavailable = || super::api_error(StatusCode::SERVICE_UNAVAILABLE, "the model worker stopped");
    if state.worker.send(crate::server::WorkerCommand::Hidden { prompts, output: tx }).is_err() {
        return unavailable();
    }
    let (all_rows, _shared) = match rx.await {
        Ok(Ok(v)) => v,
        Ok(Err(e)) => return super::api_error(StatusCode::INTERNAL_SERVER_ERROR, &e),
        Err(_) => return unavailable(),
    };
    for ((qi, _tokens, _pos), rows) in jobs.iter().zip(&all_rows) {
        let question = &questions[*qi];
        let Some(query_row) = rows.first() else {
            return super::api_error(StatusCode::INTERNAL_SERVER_ERROR, "the engine returned no hidden states");
        };
        let option_rows: Vec<Vec<f32>> = rows.iter().skip(1).cloned().collect();
        let scores = match head.score_rows(query_row, &option_rows) {
            Ok(v) => v,
            Err(message) => return super::api_error(StatusCode::INTERNAL_SERVER_ERROR, &message),
        };
        match model.answer_inner(question, &[scores], &super::DecisionParams::default()) {
            Ok(a) => {
                answers.insert(question.id.clone(), a);
            }
            Err(message) => return super::api_error(StatusCode::INTERNAL_SERVER_ERROR, &message),
        }
    }
    Json(serde_json::json!({"model": state.model_name, "answers": answers, "usage": {"input_tokens": input_tokens, "output_tokens": 0, "input_tokens_details": {"cached_tokens": 0}}})).into_response()
}

/// CLEF and CLEF-omni: all questions in one joint prompt, scored by the cross-attention head.
pub(super) async fn answer_clef(state: &crate::server::AppState, model: &super::DecisionModel, body: &serde_json::Value, omni: bool) -> axum::response::Response {
    use axum::http::StatusCode;
    use axum::response::IntoResponse;
    use axum::Json;
    let questions = match model.questions(body) {
        Ok(q) => q,
        Err(message) => return super::api_error(StatusCode::BAD_REQUEST, &message),
    };
    let state_value = match model.prepare_state(&body["state"], &state.tokenizer) {
        Ok(v) => v,
        Err(message) => return super::api_error(StatusCode::BAD_REQUEST, &message),
    };
    let text = match model.render_clef_prompt(&state_value, &questions, &state.tokenizer) {
        Ok(t) => t,
        Err(message) => return super::api_error(StatusCode::BAD_REQUEST, &message),
    };
    let tokens: Vec<u32> = match state.tokenizer.encode_without_bos(&text) {
        Ok(t) => t,
        Err(message) => return super::api_error(StatusCode::BAD_REQUEST, &message),
    };
    let layout = match joint_layout(&tokens, "<<clef:sep>>", &state.tokenizer) {
        Ok(l) => l,
        Err(message) => return super::api_error(StatusCode::BAD_REQUEST, &message),
    };
    let ids: Vec<i64> = layout.tokens.iter().map(|t| i64::from(*t)).collect();
    let pass_kind = if omni {
        crate::rust_decoder::decision_pass::PassKind::ClefOmniBackbone
    } else {
        crate::rust_decoder::decision_pass::PassKind::ClefBackbone
    };
    // CLEF is one joint prompt per request: there is no per-question start to
    // reuse inside the request, so the floor is one whole-prompt pass per
    // request, which is what runs here.
    let hidden = match super::decision_pass(state, pass_kind, &ids, &vec![0i32; ids.len()]).await {
        Ok(h) => h,
        Err(r) => return r,
    };
    let all = match clef_scores(model, &hidden, &layout, &questions) {
        Ok(a) => a,
        Err(message) => return super::api_error(StatusCode::INTERNAL_SERVER_ERROR, &message),
    };
    let mut answers = serde_json::Map::new();
    for (question, scores) in questions.iter().zip(all.iter()) {
        match model.answer_inner(question, std::slice::from_ref(scores), &super::DecisionParams::default()) {
            Ok(a) => {
                answers.insert(question.id.clone(), a);
            }
            Err(message) => return super::api_error(StatusCode::INTERNAL_SERVER_ERROR, &message),
        }
    }
    Json(serde_json::json!({"model": state.model_name, "answers": answers, "usage": {"input_tokens": layout.tokens.len(), "output_tokens": 0, "input_tokens_details": {"cached_tokens": 0}}})).into_response()
}

/// LFM2-D1-omni with text input: one whole-prompt pass per question through the non-causal
/// backbone, then the transformer decision head read at one marker token per option.
pub(super) async fn answer_lfm2_omni(state: &crate::server::AppState, model: &super::DecisionModel, body: &serde_json::Value) -> axum::response::Response {
    use axum::http::StatusCode;
    use axum::response::IntoResponse;
    use axum::Json;
    let questions = match model.questions(body) {
        Ok(q) => q,
        Err(message) => return super::api_error(StatusCode::BAD_REQUEST, &message),
    };
    let state_value = match model.prepare_state(&body["state"], &state.tokenizer) {
        Ok(v) => v,
        Err(message) => return super::api_error(StatusCode::BAD_REQUEST, &message),
    };
    let head = match &model.lfm2_head {
        Some(h) => h,
        None => return super::api_error(StatusCode::INTERNAL_SERVER_ERROR, "the decision head of this model could not be loaded"),
    };
    let marker = state.tokenizer.mask_token_id().unwrap_or(u32::MAX);
    let mut answers = serde_json::Map::new();
    let mut input_tokens = 0usize;
    for question in &questions {
        let reads = match model.reads(&state_value, &questions, question, &state.tokenizer) {
            Ok(r) => r,
            Err(message) => return super::api_error(StatusCode::BAD_REQUEST, &message),
        };
        for read in &reads {
            input_tokens += read.prompt.len();
            let markers: Vec<usize> = read.prompt.iter().enumerate().filter(|(_, t)| **t == i64::from(marker)).map(|(i, _)| i).collect();
            if markers.len() != question.options.len() {
                return super::api_error(StatusCode::INTERNAL_SERVER_ERROR, "the options do not fit in the context");
            }
            let total_layers = model.mapping.as_ref().and_then(|m| m.index().metadata.get("lfm2.block_count").and_then(|v| v.as_u64())).unwrap_or(0) as usize;
            let backbone_layers = total_layers.saturating_sub(head.blocks.len());
            let hidden = match super::decision_pass_layers(state, crate::rust_decoder::decision_pass::PassKind::Lfm2OmniBackbone, &read.prompt, &vec![0i32; read.prompt.len()], backbone_layers).await {
                Ok(h) => h,
                Err(r) => return r,
            };
            let column = type_column(question.kind);
            let scored = match head.forward_type(&hidden, column) {
                Ok(s) => s,
                Err(message) => return super::api_error(StatusCode::INTERNAL_SERVER_ERROR, &message),
            };
            let width = head.outputs.max(1);
            let scores: Vec<f64> = markers.iter().map(|&pos| scored[pos * width + if width == 1 { 0 } else { column }] as f64).collect();
            match model.answer_inner(question, &[scores], &super::DecisionParams::default()) {
                Ok(a) => {
                    answers.insert(question.id.clone(), a);
                }
                Err(message) => return super::api_error(StatusCode::INTERNAL_SERVER_ERROR, &message),
            }
        }
    }
    Json(serde_json::json!({"model": state.model_name, "answers": answers, "usage": {"input_tokens": input_tokens, "output_tokens": 0, "input_tokens_details": {"cached_tokens": 0}}})).into_response()
}

/// openbmb-minicpm-ocr-jev: the template carries the task ("is the OCR text
/// consistent with the image?"); the answer is the pooled sequence embedding
/// through `cls.output` (2 scores: inconsistent, consistent). Text-only here:
/// the two image slots render empty, exactly as a request without assets.
/// The request's questions are validated like llama.cpp's: one question,
/// choice {"0": null, "1": null} or noul, and no `instructions` (the task is
/// in the template).
pub(super) async fn answer_minicpm_ocr_jev(state: &crate::server::AppState, model: &super::DecisionModel, body: &serde_json::Value) -> axum::response::Response {
    use axum::http::StatusCode;
    use axum::response::IntoResponse;
    use axum::Json;
    let questions = match model.questions(body) {
        Ok(q) => q,
        Err(message) => return super::api_error(StatusCode::BAD_REQUEST, &message),
    };
    if questions.len() != 1 {
        return super::api_error(StatusCode::BAD_REQUEST, "this model answers one question");
    }
    let question = &questions[0];
    if question.instructions.as_str().is_some_and(|s| !s.trim().is_empty()) {
        return super::api_error(StatusCode::BAD_REQUEST, "\"instructions\" is not used by this model, the task is part of its prompt");
    }
    match question.kind {
        super::QuestionType::Choice => {
            if question.options.len() != 2 || question.options[0].0 != "0" || question.options[1].0 != "1" {
                return super::api_error(StatusCode::BAD_REQUEST, "\"criteria\" must be {\"0\": null, \"1\": null}");
            }
        }
        super::QuestionType::Noul => {}
        _ => return super::api_error(StatusCode::BAD_REQUEST, "only choice and noul questions are supported"),
    }
    let state_text = match body["state"].as_str() {
        Some(s) => s.to_owned(),
        None => return super::api_error(StatusCode::BAD_REQUEST, "\"state\" must be text for this model"),
    };
    let head = match &model.spec.head {
        Some(h) => h,
        None => return super::api_error(StatusCode::INTERNAL_SERVER_ERROR, "the decision head (cls.output) could not be loaded"),
    };
    if head.bias.len() != 2 {
        return super::api_error(StatusCode::INTERNAL_SERVER_ERROR, "the decision head must have two classes");
    }
    let context = serde_json::json!({
        "state": super::parsing::escape_special(&state_text),
        "images": ["", ""],
        "decision_part": "full",
    });
    let text = match crate::chat_template::render(&model.spec.template, &context) {
        Ok(t) => t,
        Err(message) => return super::api_error(StatusCode::BAD_REQUEST, &message),
    };
    let tokens: Vec<u32> = match state.tokenizer.encode_without_bos(&text) {
        Ok(t) => t,
        Err(message) => return super::api_error(StatusCode::BAD_REQUEST, &message),
    };
    if tokens.is_empty() {
        return super::api_error(StatusCode::BAD_REQUEST, "the decision prompt is empty");
    }
    let ids: Vec<i64> = tokens.iter().map(|t| i64::from(*t)).collect();
    // Pooled readout: the sequence embedding is the final hidden state at
    // the last prompt token, as the ordinary prefill leaves it.
    let hidden = match super::decision_pass(state, crate::rust_decoder::decision_pass::PassKind::Dense, &ids, &vec![0i32; ids.len()]).await {
        Ok(h) => h,
        Err(r) => return r,
    };
    let width = hidden.len() / ids.len().max(1);
    let last = &hidden[(ids.len() - 1) * width..ids.len() * width];
    let scores: Vec<f64> = head.apply(last).iter().map(|v| f64::from(*v)).collect();
    match model.answer_inner(question, &[scores], &super::DecisionParams::default()) {
        Ok(a) => Json(serde_json::json!({"model": state.model_name, "answers": {question.id.clone(): a}, "usage": {"input_tokens": ids.len(), "output_tokens": 0, "input_tokens_details": {"cached_tokens": 0}}})).into_response(),
        Err(message) => super::api_error(StatusCode::INTERNAL_SERVER_ERROR, &message),
    }
}
