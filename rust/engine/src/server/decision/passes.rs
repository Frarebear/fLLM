//! Decision pass dispatch, whole-prompt answers and the systemone handler.
use super::*;
use super::parsing::*;

/// kev reads JSON as indented text whose object keys are labels.
pub(super) fn kev_text(value: &Value) -> Result<String, String> {
    fn render(value: &Value, indent: usize) -> Result<String, String> {
        let pad = "  ".repeat(indent);
        Ok(match value {
            Value::Null => String::new(),
            Value::Bool(b) => if *b { "True" } else { "False" }.to_owned(),
            Value::Number(_) => py_json(value, "")?,
            Value::String(s) => s.clone(),
            Value::Array(items) => {
                let lines = items.iter().map(|v| Ok(format!("{pad}- {}", render(v, indent + 1)?.trim_start_matches([' ', '\t', '\n', '\r']))));
                lines.collect::<Result<Vec<_>, String>>()?.join("\n")
            }
            Value::Object(map) => {
                let lines = map.iter().map(|(key, v)| {
                    let nested = v.is_object() || v.is_array();
                    Ok(format!("{pad}{key}{}{}", if nested { ":\n" } else { ": " }, render(v, if nested { indent + 1 } else { 0 })?))
                });
                lines.collect::<Result<Vec<_>, String>>()?.join("\n")
            }
        })
    }
    Ok(escape_special(&render(value, 0)?))
}

/// Normalized-entropy confidence (vllm-decision2, vllm-d3), as in the reference.
pub(super) fn entropy_confidence(probs: &[f64]) -> f64 {
    if probs.len() < 2 {
        return 1.0;
    }
    let entropy: f64 = probs.iter().filter(|p| **p > 0.0).map(|p| -p * p.ln()).sum();
    (1.0 - entropy / (probs.len() as f64).ln()).clamp(0.0, 1.0)
}

/// 0: all options equally likely, 1: certain.
pub(super) fn choice_confidence(probs: &[f64]) -> f64 {
    if probs.len() < 2 {
        return 1.0;
    }
    let uniform = 1.0 / probs.len() as f64;
    let max = probs.iter().copied().fold(0.0, f64::max);
    ((max - uniform) / (1.0 - uniform)).max(0.0)
}

/// The mean distance to the most likely level, relative to the one of a uniform distribution around its center.
pub(super) fn score_confidence(probs: &[f64]) -> f64 {
    let n = probs.len();
    if n < 2 {
        return 1.0;
    }
    let mode = (0..n).fold(0, |best, i| if probs[i] > probs[best] { i } else { best });
    let distance: f64 = probs.iter().enumerate().map(|(i, p)| p * i.abs_diff(mode) as f64).sum();
    let uniform: f64 = (0..n).map(|i| (i as f64 - (n - 1) as f64 / 2.0).abs() / n as f64).sum();
    (1.0 - distance / uniform).max(0.0)
}

/// kev: the scores of the options of every question, from the hidden states at their ends and at the last token. The questions go to the
/// worker together, so that it reads what they share once.
#[allow(clippy::result_large_err)]
pub(super) async fn run_pointers(state: &AppState, head: &Projection, reads: &[(usize, Read)]) -> Result<Vec<(Vec<f64>, usize)>, Response> {
    if let Some(longest) = reads.iter().map(|(_, r)| r.prompt.len()).max().filter(|n| *n > state.max_context) {
        return Err(context_length_error(state.max_context, longest, 0));
    }
    let _permit = state.admission.clone().try_acquire_owned().map_err(|_| queue_full(state))?;
    let total: usize = reads.iter().map(|(_, r)| r.prompt.len()).sum();
    if let Some(caller) = security::current_caller() {
        caller.stats.prompt_tokens.fetch_add(total as u64, Ordering::Relaxed);
        if let Some(limiter) = &caller.limiter {
            limiter.charge_tokens(total);
        }
    }
    state.metrics.observability.prompt_tokens(total);
    let prompts = reads
        .iter()
        .map(|(_, read)| {
            let mut positions = read.options.clone();
            positions.push(read.prompt.len() - 1);
            (read.prompt.clone(), positions)
        })
        .collect();
    let (tx, rx) = tokio::sync::oneshot::channel();
    let unavailable = || api_error(StatusCode::SERVICE_UNAVAILABLE, "the model worker stopped");
    state.worker.send(WorkerCommand::Hidden { prompts, output: tx }).map_err(|_| unavailable())?;
    let (states, shared) = rx.await.map_err(|_| unavailable())?.map_err(|e| api_error(StatusCode::INTERNAL_SERVER_ERROR, &e))?;
    let mut scores = Vec::with_capacity(states.len());
    for (index, mut rows) in states.into_iter().enumerate() {
        let Some(last_row) = rows.pop() else {
            return Err(api_error(StatusCode::INTERNAL_SERVER_ERROR, "the engine returned no hidden states"));
        };
        let question = head.apply(&last_row);
        let half = question.len() / 2;
        let score = |option: &Vec<f32>| {
            let option = head.apply(option);
            f64::from(question[..half].iter().zip(&option[half..]).map(|(q, o)| q * o).sum::<f32>() / (half as f32).sqrt())
        };
        scores.push((rows.iter().map(score).collect(), if index == 0 { 0 } else { shared }));
    }
    Ok(scores)
}

#[allow(clippy::result_large_err)]
/// Run one prompt: the score of each output, and how many prompt tokens came from the prefix cache.
pub(super) async fn run_read(state: &AppState, read: &Read, shared: usize, salt: u64) -> Result<(Vec<f64>, usize), Response> {
    let sampling = crate::sampling::SamplingParams {
        logprobs: Some(0),
        read_tokens: read.groups.iter().flatten().copied().collect(),
        ignore_eos: true,
        speculative: false,
        prefill_only: true,
        share_prefix_tokens: shared,
        ..Default::default()
    };
    let request_id = format!("decision-{}", state.next_request.fetch_add(1, Ordering::Relaxed));
    let mut rx = submit_constrained(state, &request_id, read.prompt.clone(), 1, sampling, None, ImageOverrides::default(), salt)?;
    let event = match rx.recv().await {
        Some(Ok(event)) => event,
        Some(Err(message)) => return Err(generation_error(&message)),
        None => return Err(api_error(StatusCode::SERVICE_UNAVAILABLE, "the model worker stopped")),
    };
    let Some(logprobs) = event.logprobs else {
        return Err(api_error(StatusCode::INTERNAL_SERVER_ERROR, "the engine returned no label scores"));
    };
    let values = logprobs.top;
    if values.len() != read.groups.iter().map(Vec::len).sum::<usize>() {
        return Err(api_error(StatusCode::INTERNAL_SERVER_ERROR, "the engine returned no label scores"));
    }
    let mut values = values.into_iter().map(|(_, logit)| logit);
    let scores = read.groups.iter().map(|g| values.by_ref().take(g.len()).fold(f64::NEG_INFINITY, |a, b| if b.is_nan() { b } else { a.max(b) })).collect();
    Ok((scores, event.cached_prompt_tokens))
}

/// Route whole-prompt kinds before the legacy scheduler path. `None` means: use the legacy path.
pub(super) async fn dispatch_whole_prompt(state: &AppState, model: &std::sync::Arc<DecisionModel>, body: &Value) -> Option<Response> {
    use crate::rust_decoder::decision_pass::PassKind;
    if body.get("stream").and_then(Value::as_bool) == Some(true) {
        return Some(api_error(StatusCode::BAD_REQUEST, "streaming is not supported: a decision is one answer"));
    }
    match model.kind {
        Kind::OpenJev | Kind::Lev | Kind::Nimble | Kind::PplxDecider | Kind::H2oLightning | Kind::Kev => None,
        Kind::Lfm3D1 | Kind::Lfm3D1Omni => {
            let params = match model.params(body) {
                Ok(p) => p,
                Err(message) => return Some(api_error(StatusCode::BAD_REQUEST, &message)),
            };
            Some(answer_lfm3_packed(state, model, body, &params).await)
        }
        Kind::Laya => Some(answer_laya(state, model, body).await),
        Kind::VllmD3 => Some(answer_whole_logs(state, model, body, PassKind::Qwen35NonCausal).await),
        Kind::Nemotron => Some(nemotron::answer(state, model, body).await),
        Kind::Clef => Some(answers::answer_clef(state, model, body, false).await),
        Kind::ClefOmni => Some(answers::answer_clef(state, model, body, true).await),
        Kind::VllmDecision2 => Some(answers::answer_decision2(state, model, body).await),
        Kind::GraniteSwitch => Some(crate::server::decision::switch::answer_switch(state, model, body).await),
        Kind::Lfm2D1Omni => Some(answers::answer_lfm2_omni(state, model, body).await),
        Kind::MiniCpmOcrJev => Some(answers::answer_minicpm_ocr_jev(state, model, body).await),
        Kind::Lfm2D1 => None,
    }
}

/// One whole-prompt pass through the worker; hidden rows are returned.
#[allow(clippy::result_large_err)]
pub(in crate::server) async fn decision_pass(state: &AppState, kind: crate::rust_decoder::decision_pass::PassKind, tokens: &[i64], scopes: &[i32]) -> Result<Vec<f32>, Response> {
    decision_pass_layers(state, kind, tokens, scopes, 0).await
}

#[allow(clippy::result_large_err)]
pub(in crate::server) async fn decision_pass_layers(state: &AppState, kind: crate::rust_decoder::decision_pass::PassKind, tokens: &[i64], scopes: &[i32], backbone_layers: usize) -> Result<Vec<f32>, Response> {
    Ok(decision_pass_prefix(state, kind, tokens, scopes, backbone_layers, None, 0).await?.0)
}

#[allow(clippy::result_large_err)]
pub(in crate::server) async fn decision_pass_prefix(
    state: &AppState,
    kind: crate::rust_decoder::decision_pass::PassKind,
    tokens: &[i64],
    scopes: &[i32],
    backbone_layers: usize,
    prefix: Option<crate::rust_decoder::decision_pass::PrefixState>,
    fill_rows: usize,
) -> Result<(Vec<f32>, Option<crate::rust_decoder::decision_pass::PrefixState>), Response> {
    if tokens.len() > state.max_context {
        return Err(context_length_error(state.max_context, tokens.len(), 0));
    }
    let (tx, rx) = tokio::sync::oneshot::channel();
    state
        .worker
        .send(WorkerCommand::DecisionPass { kind, tokens: tokens.to_vec(), scopes: scopes.to_vec(), backbone_layers, prefix, fill_rows, output: tx })
        .map_err(|_| api_error(StatusCode::SERVICE_UNAVAILABLE, "the model worker stopped"))?;
    rx.await.map_err(|_| api_error(StatusCode::SERVICE_UNAVAILABLE, "the model worker stopped")).and_then(|r| r.map_err(|e| api_error(StatusCode::INTERNAL_SERVER_ERROR, &e)))
}

/// One granite-switch pass through the worker, with this model's own switch weights.
#[allow(clippy::result_large_err)]
pub(in crate::server) async fn decision_pass_switch_prefix(
    state: &AppState,
    tokens: &[i64],
    slots: &[usize],
    switch: std::sync::Arc<switch::SwitchWeights>,
    prefix: Option<crate::rust_decoder::decision_pass::PrefixState>,
    fill_rows: usize,
) -> Result<(Vec<f32>, Option<crate::rust_decoder::decision_pass::PrefixState>), Response> {
    if tokens.len() > state.max_context {
        return Err(context_length_error(state.max_context, tokens.len(), 0));
    }
    let (tx, rx) = tokio::sync::oneshot::channel();
    state
        .worker
        .send(WorkerCommand::DecisionPassSwitch { tokens: tokens.to_vec(), slots: slots.to_vec(), switch, prefix, fill_rows, output: tx })
        .map_err(|_| api_error(StatusCode::SERVICE_UNAVAILABLE, "the model worker stopped"))?;
    rx.await.map_err(|_| api_error(StatusCode::SERVICE_UNAVAILABLE, "the model worker stopped")).and_then(|r| r.map_err(|e| api_error(StatusCode::INTERNAL_SERVER_ERROR, &e)))
}

/// Logits of single rows of a decision pass through the worker: only the named
/// rows are multiplied by the vocabulary.
#[allow(clippy::result_large_err)]
pub(in crate::server) async fn decision_logits_rows(state: &AppState, hidden: &[f32], rows: &[usize]) -> Result<Vec<f32>, Response> {
    let (tx, rx) = tokio::sync::oneshot::channel();
    state
        .worker
        .send(WorkerCommand::DecisionLogitsRows { hidden: hidden.to_vec(), rows: rows.to_vec(), output: tx })
        .map_err(|_| api_error(StatusCode::SERVICE_UNAVAILABLE, "the model worker stopped"))?;
    rx.await.map_err(|_| api_error(StatusCode::SERVICE_UNAVAILABLE, "the model worker stopped")).and_then(|r| r.map_err(|e| api_error(StatusCode::INTERNAL_SERVER_ERROR, &e)))
}

/// Scores from label logits of compacted rows: `positions[i]` is the index of
/// group `i`'s row in the picked-rows logits tensor.
pub(in crate::server) fn group_scores_compact(logits: &[f32], positions: &[usize], groups: &[Vec<u32>], vocab: usize) -> Result<Vec<f64>, String> {
    if positions.len() != groups.len() {
        return Err("the engine returned no label positions".into());
    }
    let mut out = Vec::with_capacity(groups.len());
    for (index, group) in groups.iter().enumerate() {
        let row = positions[index];
        let base = row.checked_mul(vocab).ok_or("label position overflow")?;
        let mut best = f64::NEG_INFINITY;
        for &token in group {
            let value = logits.get(base + token as usize).ok_or_else(|| format!("label token {token} outside the logits"))?;
            best = best.max(f64::from(*value));
        }
        out.push(best);
    }
    Ok(out)
}

/// vllm-d3: dense bidirectional pass, label logits of the canonical codes, entropy confidence.
pub(super) async fn answer_whole_logs(state: &AppState, model: &DecisionModel, body: &Value, kind: crate::rust_decoder::decision_pass::PassKind) -> Response {
    let questions = match model.questions(body) {
        Ok(qs) => qs,
        Err(message) => return api_error(StatusCode::BAD_REQUEST, &message),
    };
    let state_value = match model.prepare_state(&body["state"], &state.tokenizer) {
        Ok(v) => v,
        Err(message) => return super::api_error(StatusCode::BAD_REQUEST, &message),
    };
    let mut answers = Map::new();
    let mut input_tokens = 0usize;
    for question in &questions {
        match model.reads(&state_value, &questions, question, &state.tokenizer) {
            Ok(reads) => {
                for read in &reads {
                    input_tokens += read.prompt.len();
                    let scopes = vec![0i32; read.prompt.len()];
                    let hidden = match decision_pass(state, kind, &read.prompt, &scopes).await {
                        Ok(h) => h,
                        Err(r) => return r,
                    };
                    let vocab = state.tokenizer.vocab_size();
                    let position = read.prompt.len().saturating_sub(1);
                    let logits = match decision_logits_rows(state, &hidden, &[position]).await {
                        Ok(l) => l,
                        Err(r) => return r,
                    };
                    let scores = match group_scores_compact(&logits, &vec![0usize; read.groups.len()], &read.groups, vocab) {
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
            }
            Err(message) => return api_error(StatusCode::BAD_REQUEST, &message),
        }
    }
    Json(json!({"model": state.model_name, "answers": answers, "usage": {"input_tokens": input_tokens, "output_tokens": 0, "input_tokens_details": {"cached_tokens": 0}}})).into_response()
}

/// lfm3-d1 packed run: one pass per set of questions.
pub(super) async fn answer_lfm3_packed(state: &AppState, model: &DecisionModel, body: &Value, _params: &DecisionParams) -> Response {
    let params = _params.clone();
    let questions = match model.questions(body) {
        Ok(q) => q,
        Err(message) => return api_error(StatusCode::BAD_REQUEST, &message),
    };
    // Box questions need an image; refuse clearly (no media support yet).
    for q in &questions {
        if matches!(q.kind, QuestionType::Box | QuestionType::Boxes) {
            return api_error(StatusCode::BAD_REQUEST, "box and boxes questions need an image, which this server answers from text only");
        }
    }
    let state_value = match model.prepare_state(&body["state"], &state.tokenizer) {
        Ok(v) => v,
        Err(message) => return super::api_error(StatusCode::BAD_REQUEST, &message),
    };
    // Token counts per question (lone prompt lengths) for ubatch fitting.
    let mut n_tokens = vec![0usize; questions.len() + 1];
    for (i, q) in questions.iter().enumerate() {
        match typed::lone_prompt(model, &state_value, &questions, q, &state.tokenizer) {
            Ok((toks, _, _, _)) => n_tokens[i + 1] = toks.len(),
            Err(message) => return api_error(StatusCode::BAD_REQUEST, &message),
        }
    }
    let ubatch = 0usize;
    let ends = match typed::split_sets(&questions, &params, &n_tokens, ubatch) {
        Ok(e) => e,
        Err(message) => return api_error(StatusCode::BAD_REQUEST, &message),
    };
    let mut answers = Map::new();
    let mut input_tokens = 0usize;
    let mut start = 0usize;
    for end in ends {
        let set = &questions[start..end];
        let packed = match typed::pack_set(model, &state_value, set, &questions, &state.tokenizer) {
            Ok(p) => p,
            Err(message) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, &message),
        };
        input_tokens += packed.prompt.len();
        let hidden = match decision_pass(state, crate::rust_decoder::decision_pass::PassKind::Lfm3, &packed.prompt, &packed.scopes).await {
            Ok(h) => h,
            Err(r) => return r,
        };
        let vocab = state.tokenizer.vocab_size();
        // Only the packed read positions go through the LM head.
        let mut uniq: Vec<usize> = Vec::new();
        for &p in &packed.positions {
            if !uniq.contains(&p) {
                uniq.push(p);
            }
        }
        let logits = match decision_logits_rows(state, &hidden, &uniq).await {
            Ok(l) => l,
            Err(r) => return r,
        };
        let compact: Vec<usize> = packed.positions.iter().map(|p| uniq.iter().position(|u| u == p).unwrap_or(0)).collect();
        let scores = match group_scores_compact(&logits, &compact, &packed.groups, vocab) {
            Ok(v) => v,
            Err(message) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, &message),
        };
        // Distribute the flattened scores over the questions of the set.
        let mut cursor = 0usize;
        for q in set {
            let n_out = model.outputs(q);
            let n_pos = n_out;
            let slice = &scores[cursor..(cursor + n_pos).min(scores.len())];
            match model.answer_inner(q, &[slice.to_vec()], &params) {
                Ok(a) => {
                    answers.insert(q.id.clone(), a);
                }
                Err(message) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, &message),
            }
            cursor += n_pos;
        }
        start = end;
    }
    Json(json!({"model": state.model_name, "answers": answers, "usage": {"input_tokens": input_tokens, "output_tokens": 0, "input_tokens_details": {"cached_tokens": 0}}})).into_response()
}

/// LAYA answers: encode each question prompt, then read the head at the markers.
/// One core for both servers (the scheduler server and the encoder server); the caller
/// decides how the synchronous encode work is scheduled and which context limit applies.
pub(crate) fn laya_answers(model: &DecisionModel, laya: &crate::encoder_laya::LayaModel, tokenizer: &TokenizerBundle, body: &Value, model_name: &str, max_context: usize) -> Response {
    let questions = match model.questions(body) {
        Ok(q) => q,
        Err(message) => return api_error(StatusCode::BAD_REQUEST, &message),
    };
    let state_value = match model.prepare_state(&body["state"], tokenizer) {
        Ok(v) => v,
        Err(message) => return api_error(StatusCode::BAD_REQUEST, &message),
    };
    let Some(marker) = model.marker else {
        return api_error(StatusCode::INTERNAL_SERVER_ERROR, "the LAYA model has no mask token");
    };
    let Some(sep) = model.sep else {
        return api_error(StatusCode::INTERNAL_SERVER_ERROR, "the LAYA model has no sep token");
    };
    let mut answers = Map::new();
    let mut input_tokens = 0usize;
    // Build every question's layout first, then encode all prompts of the request
    // in one scoped pass (a row attends only inside its own prompt), so the shared
    // state text is read once per question row batch instead of once per encode
    // call overhead; at short lengths this is one encode instead of n.
    let mut layouts: Vec<laya::LayaLayout> = Vec::with_capacity(questions.len());
    for question in &questions {
        let text = match model.render_prompt(&state_value, &questions, question, 0, tokenizer) {
            Ok(t) => t,
            Err(message) => return api_error(StatusCode::BAD_REQUEST, &message),
        };
        let tokens: Vec<u32> = match tokenizer.encode_without_bos(&text) {
            Ok(t) => t,
            Err(message) => return api_error(StatusCode::BAD_REQUEST, &message),
        };
        let layout = match laya::laya_layout(&tokens, marker, sep, question.options.len(), model.spec.max_head_tokens, 64) {
            Ok(l) => l,
            Err(message) => return api_error(StatusCode::BAD_REQUEST, &message),
        };
        if layout.tokens.len() > max_context {
            return context_length_error(max_context, layout.tokens.len(), 0);
        }
        input_tokens += layout.tokens.len();
        layouts.push(layout);
    }
    let mut packed: Vec<u32> = Vec::new();
    let mut scopes: Vec<usize> = Vec::new();
    let mut offsets: Vec<usize> = Vec::with_capacity(layouts.len());
    for (qi, layout) in layouts.iter().enumerate() {
        offsets.push(packed.len());
        packed.extend_from_slice(&layout.tokens);
        scopes.extend(std::iter::repeat_n(qi, layout.tokens.len()));
    }
    let hidden_all = match laya.encode_scoped(&packed, &scopes) {
        Ok(h) => h,
        Err(message) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, &message),
    };
    let width_hidden = laya.hidden.max(1);
    for (qi, (question, layout)) in questions.iter().zip(&layouts).enumerate() {
        let off = offsets[qi];
        let hidden = &hidden_all[off * width_hidden..(off + layout.tokens.len()) * width_hidden];
        let column = laya::type_column(question.kind);
        let scored = match laya.decision_scores(hidden, column) {
            Ok(v) => v,
            Err(message) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, &message),
        };
        let width = laya.outputs.max(1);
        let mut scores = Vec::with_capacity(layout.markers.len());
        for &pos in &layout.markers {
            if width != 1 && column >= width {
                return api_error(StatusCode::INTERNAL_SERVER_ERROR, "the LAYA head has no score for this question type");
            }
            let at = if width == 1 { pos } else { pos * width + column };
            match scored.get(at) {
                Some(v) => scores.push(f64::from(*v)),
                None => return api_error(StatusCode::INTERNAL_SERVER_ERROR, "the LAYA head returned too few scores"),
            }
        }
        match model.answer_inner(question, &[scores], &DecisionParams::default()) {
            Ok(a) => {
                answers.insert(question.id.clone(), a);
            }
            Err(message) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, &message),
        }
    }
    Json(json!({"model": model_name, "answers": answers, "usage": {"input_tokens": input_tokens, "output_tokens": 0, "input_tokens_details": {"cached_tokens": 0}}})).into_response()
}

/// LAYA answer on the scheduler server: encode on the blocking pool under admission control,
/// so a long encode never blocks a network thread and a full queue answers 503.
async fn answer_laya(state: &AppState, model: &std::sync::Arc<DecisionModel>, body: &Value) -> Response {
    let laya = match &model.laya {
        Some(m) => m,
        None => return api_error(StatusCode::INTERNAL_SERVER_ERROR, "the LAYA model could not be loaded"),
    };
    let permit = match state.admission.clone().try_acquire_owned() {
        Ok(p) => p,
        Err(_) => return queue_full(state),
    };
    let model = model.clone();
    let laya_arc = std::sync::Arc::clone(laya);
    let tokenizer = state.tokenizer.clone();
    let body = body.clone();
    let name = state.model_name.clone();
    let max_context = state.max_context;
    let joined = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        laya_answers(&model, &laya_arc, &tokenizer, &body, &name, max_context)
    })
    .await;
    match joined {
        Ok(r) => r,
        Err(_) => api_error(StatusCode::INTERNAL_SERVER_ERROR, "the LAYA encode failed"),
    }
}

/// `POST /v1/systemone`.
#[allow(clippy::result_large_err)]
pub(in crate::server) async fn systemone(State(state): State<Arc<AppState>>, Json(body): Json<Value>) -> Response {
    use futures_util::StreamExt;
    if let Err(response) = state.resolve_model(&body) {
        return response;
    }
    let model = match &state.decision {
        Some(Ok(model)) => model.clone(),
        Some(Err(message)) => return api_error(StatusCode::NOT_IMPLEMENTED, message),
        None => {
            return api_error(StatusCode::NOT_IMPLEMENTED, "the loaded model is not a decision model (its GGUF has no <arch>.decision.type)");
        }
    };
    if body.get("stream").and_then(Value::as_bool) == Some(true) {
        return api_error(StatusCode::BAD_REQUEST, "streaming is not supported: a decision is one answer");
    }
    if let Some(refusal) = state.draining_response() {
        return refusal;
    }
    // Whole-prompt and encoder/span heads do not go through the scheduler.
    if let Some(response) = dispatch_whole_prompt(&state, &model, &body).await {
        return response;
    }
    let prepared = model.questions(&body).and_then(|questions| {
        let shared_state = model.prepare_state(&body["state"], &state.tokenizer)?;
        let mut reads = Vec::new();
        for (index, question) in questions.iter().enumerate() {
            reads.extend(model.reads(&shared_state, &questions, question, &state.tokenizer)?.into_iter().map(|read| (index, read)));
        }
        Ok((questions, reads))
    });
    let (questions, reads) = match prepared {
        Ok(prepared) => prepared,
        Err(message) => return api_error(StatusCode::BAD_REQUEST, &message),
    };
    let first = &reads[0].1.prompt;
    let shared = if reads.len() < 2 {
        0
    } else {
        reads[1..].iter().map(|(_, r)| first.iter().zip(&r.prompt).take_while(|(a, b)| a == b).count()).min().unwrap_or(0)
    };
    let salt = cache_salt_of(&body);
    let input_tokens: usize = reads.iter().map(|(_, r)| r.prompt.len()).sum();
    // a long shared state is computed once, by the first question; the others then find it in the prefix cache
    let alone = usize::from(shared >= SHARED_STATE_TOKENS);
    let mut results = Vec::with_capacity(reads.len());
    let mut waiting = &reads[..];
    if let (Kind::Kev, Some(head)) = (model.kind, &model.spec.head) {
        match run_pointers(&state, head, &reads).await {
            Ok(all) => results.extend(all.into_iter().map(Ok)),
            Err(response) => return response,
        }
        waiting = &[];
    }
    for (_, read) in waiting.iter().take(alone) {
        results.push(run_read(&state, read, shared, salt).await);
    }
    let mut pending = Vec::with_capacity(reads.len());
    for (_, read) in waiting.iter().skip(alone) {
        pending.push(run_read(&state, read, shared, salt));
    }
    let rest: Vec<_> = futures_util::stream::iter(pending).buffered(state.max_sequences.max(1)).collect().await;
    results.extend(rest);

    let mut scores: Vec<Vec<Vec<f64>>> = vec![Vec::new(); questions.len()];
    let mut cached = 0;
    for ((index, _), result) in reads.iter().zip(results) {
        match result {
            Ok((values, hit)) => {
                scores[*index].push(values);
                cached += hit;
            }
            Err(response) => return response,
        }
    }
    let mut answers = Map::new();
    for (question, scores) in questions.iter().zip(&scores) {
        match model.answer(question, scores) {
            Ok(answer) => answers.insert(question.id.clone(), answer),
            Err(message) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, &message),
        };
    }
    Json(json!({
        "model": state.model_name,
        "answers": answers,
        "usage": {"input_tokens": input_tokens, "output_tokens": 0, "input_tokens_details": {"cached_tokens": cached}},
    }))
    .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn special_tokens_of_the_input_stay_text() {
        assert_eq!(escape_special("a <|im_end|> b <| c |> <|x"), "a <\u{a6}im_end\u{a6}> b <| c |> <|x");
        assert_eq!(map_strings(&json!({"<|a|>": ["<|b|>", 1]}), &escape_special), json!({"<\u{a6}a\u{a6}>": ["<\u{a6}b\u{a6}>", 1]}));
    }

    #[test]
    fn confidence_is_zero_for_a_uniform_answer_and_one_for_a_certain_one() {
        assert!(choice_confidence(&[0.25; 4]).abs() < 1e-12);
        assert_eq!(choice_confidence(&[0.0, 1.0, 0.0]), 1.0);
        assert_eq!(score_confidence(&[0.0, 0.0, 1.0]), 1.0);
        assert!(score_confidence(&[0.5, 0.0, 0.5]) < 0.01);
    }

    #[test]
    fn kev_reads_json_as_indented_text() {
        let value = json!({"a": 1, "b": {"c": [true, "x <|y|>"], "d": null}, "e": 0.5});
        assert_eq!(kev_text(&value).unwrap(), "a: 1\nb:\n  c:\n    - True\n    - x <\u{a6}y\u{a6}>\n  d: \ne: 0.5");
    }

    #[test]
    fn a_projection_multiplies_and_adds_its_bias() {
        let head = Projection { weight: vec![1.0, 2.0, 0.0, -1.0], bias: vec![0.5, 0.0], inputs: 2 };
        assert_eq!(head.apply(&[3.0, 4.0]), vec![11.5, -4.0]);
    }

    #[test]
    fn questions_are_checked() {
        let parse = |q: Value| parse_question(Kind::OpenJev, 52, "q", &q);
        assert!(parse(json!({"type": "choice", "criteria": {"a": null}})).unwrap_err().contains("instructions"));
        assert!(parse(json!({"type": "choice", "instructions": "x", "criteria": {}})).is_err());
        assert!(parse(json!({"type": "score", "instructions": "x", "criteria": ["one"]})).is_err());
        assert!(parse(json!({"type": "text", "instructions": "x"})).is_err());
        let noul = parse(json!({"type": "noul", "instructions": "x", "criteria": {"true": "t"}})).unwrap();
        assert_eq!(noul.options, vec![("true".to_owned(), json!("t")), ("false".to_owned(), Value::Null)]);
        let keys: Vec<String> = parse(json!({"type": "choice", "instructions": "x", "criteria": {"z": null, "a": null}})).unwrap().options.into_iter().map(|o| o.0).collect();
        assert_eq!(keys, ["z", "a"], "the options keep the order of the request");
    }

    /// llama.cpp (`parse_questions`): the nemotron default sentence stands only for a missing
    /// criteria key; a key present with `null` keeps `null`. A null `instructions` is accepted
    /// for nemotron (the llcpp check exempts it), and `"step"` without `"range"` is rejected
    /// for every kind with the same message.
    #[test]
    fn nemotron_defaults_only_for_missing_criteria_keys() {
        let parse = |q: Value| parse_question(Kind::Nemotron, 26, "q", &q);
        let missing = parse(json!({"type": "noul", "instructions": "x"})).unwrap();
        assert_eq!(missing.options[0].1, json!("No, the condition does not hold."));
        assert_eq!(missing.options[1].1, json!("Yes, the condition holds."));
        let partial = parse(json!({"type": "noul", "instructions": "x", "criteria": {"true": null}})).unwrap();
        assert_eq!(partial.options[1], ("true".to_owned(), Value::Null), "a present null key stays null");
        assert_eq!(partial.options[0].1, json!("No, the condition does not hold."), "the missing key gets the default");
        let null_instructions = parse(json!({"type": "noul", "instructions": null, "criteria": {"true": "t", "false": "f"}})).unwrap();
        assert_eq!(null_instructions.instructions, Value::Null);
        let step = parse_question(Kind::OpenJev, 52, "q", &json!({"type": "noul", "instructions": "x", "step": 2})).unwrap_err();
        assert!(step.contains("\"step\" needs a \"range\""), "{step}");
    }

    /// The order of llama.cpp (`noul_true_first`): it is part of the prompt, so a wrong one mirrors every yes/no answer of a model that leans to a side.
    #[test]
    fn a_yes_no_question_lists_its_options_in_the_order_of_each_model() {
        let yes_first = ["openjev", "lfm2-d1", "h2o-lightning", "granite-switch", "lfm3-d1", "lfm3-d1-omni", "clef", "cloudflare-clef-omni"];
        let no_first = ["lev", "nimble", "pplx-decider", "kev", "laya", "vllm-d3", "nvidia-nemotron-decision", "vllm-decision2", "lfm2-d1-omni"];
        for (names, first) in [(&yes_first[..], "true"), (&no_first[..], "false")] {
            for name in names {
                let question = parse_question(Kind::parse(name).unwrap(), 52, "q", &json!({"type": "noul", "instructions": "x"})).unwrap();
                assert_eq!(question.options[0].0, first, "{name}");
            }
        }
    }
}


