//! The wiring between the HTTP layer and the response cache: build the fingerprint of a request, decide whether it may be
//! cached at all, and turn a cached entry back into an OpenAI-shaped answer.
//!
//! Configuration comes from the environment, so nothing has to change in the option parser:
//! `FLLM_OUTPUT_CACHE=exact|off` (default `exact`), `FLLM_OUTPUT_CACHE_BYTES` (default 64 MiB),
//! `FLLM_OUTPUT_CACHE_TTL` (seconds, default 3600), `FLLM_CACHE_SCOPE=global|tenant|off` (default `global`).
//!
//! Only requests whose answer is determined take part: `temperature = 0`, `n = 1`, no tools, no images (a stream takes part, but not with `logprobs`) and no
//! `best_of`. With `scope = tenant` a request without a `user` field is not cached at all — better no hit than a hit that
//! belongs to somebody else.
use super::*;
use crate::cache::response_cache::{Entry, Fingerprint, ResponseCache, Scope};
use std::time::Duration;

/// Reads the cache configuration from the environment.
pub(crate) fn from_env() -> Arc<ResponseCache> {
    let scope = Scope::parse(&std::env::var("FLLM_CACHE_SCOPE").unwrap_or_else(|_| "global".to_owned()));
    let enabled = !matches!(
        std::env::var("FLLM_OUTPUT_CACHE").unwrap_or_else(|_| "exact".to_owned()).to_ascii_lowercase().as_str(),
        "off" | "0" | "no" | "false" | "none"
    );
    let bytes = std::env::var("FLLM_OUTPUT_CACHE_BYTES").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(64 << 20);
    let ttl = std::env::var("FLLM_OUTPUT_CACHE_TTL").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(3600);
    let scope = if enabled { scope } else { Scope::Off };
    Arc::new(ResponseCache::new(bytes, Duration::from_secs(ttl), scope))
}

/// The cache switched off for this server (the test harness and any in-process
/// caller that must not touch the process-wide environment): the same cache the
/// `off` switch builds (scope off, never enabled).
pub(crate) fn off_cache() -> Arc<ResponseCache> {
    Arc::new(ResponseCache::new(0, Duration::ZERO, Scope::Off))
}

/// A stable identity of the loaded model and its templates: any change to either makes old answers uninteresting.
pub(crate) fn identity(model: &str, arch: &str, chat_template: &str, tool_template: &str) -> String {
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    hasher.update(b"fllm-cache-identity\0");
    hasher.update(model.as_bytes());
    hasher.update(b"\0");
    hasher.update(arch.as_bytes());
    hasher.update(b"\0");
    hasher.update(chat_template.as_bytes());
    hasher.update(b"\0");
    hasher.update(tool_template.as_bytes());
    let digest = hasher.finalize();
    digest.iter().take(16).map(|b| format!("{b:02x}")).collect()
}

/// The tenant namespace. With a tenant-scoped cache it is the API key of the caller (which the caller cannot choose) together with the
/// `user` field of the request; without keys it is the `user` field alone, and `None` when there is neither, so that the cache stays out
/// of the way.
pub(crate) fn tenant(body: &Value, scope: &Scope) -> Option<String> {
    match scope {
        Scope::Off => Some(String::new()),
        Scope::Global => Some(String::new()),
        Scope::Tenant => {
            let key = security::current_caller().and_then(|c| c.limiter).filter(|k| k.id != "anonymous").map(|k| k.id.clone());
            let user = body.get("user").and_then(Value::as_str).map(str::trim).filter(|user| !user.is_empty());
            match (key, user) {
                (Some(key), Some(user)) => Some(format!("{key}\0{user}")),
                (Some(key), None) => Some(key),
                (None, Some(user)) => Some(user.to_owned()),
                (None, None) => None,
            }
        }
    }
}

/// The resolved request inputs the cache key is built from: the sampling parameters exactly as
/// the engine receives them (after server defaults, Studio overrides, model recommendations and
/// the chat stop ids), the clamped token ceiling, the stop strings and the final grammar text.
/// Building the key from anything earlier (the request body) forgets every field the body does
/// not name — a Studio penalty, a server default, a stop id the server added itself.
pub(crate) struct Resolved<'a> {
    pub sampling: &'a crate::sampling::SamplingParams,
    pub max_tokens: usize,
    pub stop_strings: &'a [String],
    /// Canonical text of the final grammar (native tool grammar or the request's), empty when unconstrained.
    pub grammar: String,
    pub is_chat: bool,
    /// The thinking budget, when the request carries one: such answers are never cached.
    pub reasoning_budget: Option<usize>,
    /// Block diffusion only: decoding mode, passes per block and confidence threshold after the
    /// request, the start options and the defaults of the model.
    pub diffusion: Option<(crate::diffusion_lm::DiffusionMode, usize, Option<f32>)>,
}

/// The fingerprint of a resolved request, or `None` when it takes no part in the cache.
///
/// Every `SamplingParams` field is named by the destructure below, without `..`: a field added
/// to the struct does not compile here until somebody decides whether it changes the answer.
/// Fields that cannot change the text (scheduling priority, slot hint, the prefix hints,
/// speculative decoding) are named and left out on purpose; the seed joins the key only where
/// it can change the answer (temperature above zero — unreachable today, since only greedy
/// requests are cached, but correct by construction if that ever relaxes).
pub(crate) fn resolved_fingerprint(cache_identity: &str, body: &Value, r: &Resolved<'_>) -> Option<Fingerprint> {
    // A streamed request takes part: its answer is the same text, delivered in pieces (`stream` is not part of the key, so a plain request
    // reads what a stream stored and the other way round). The per-token numbers of a stream are not kept, so a stream that asks for
    // logprobs stays out.
    if body.get("stream").and_then(Value::as_bool).unwrap_or(false)
        && (body.get("logprobs").is_some_and(|v| !v.is_null() && v != &Value::Bool(false)) || body.get("top_logprobs").is_some_and(|v| !v.is_null()))
    {
        return None;
    }
    if r.is_chat && body.get("tools").is_some_and(|tools| tools.as_array().is_some_and(|a| !a.is_empty())) {
        return None; // tool calls have their own answer shape
    }
    // beam search ignores the sampling fields this key is made of, so the key would not describe the answer
    if body.get("use_beam_search").and_then(Value::as_bool) == Some(true) {
        return None;
    }
    for key in ["echo", "lora", "adapter", "adapters"] {
        if body.get(key).is_some_and(|value| !value.is_null()) {
            return None;
        }
    }
    if r.reasoning_budget.is_some() {
        return None; // a budgeted thinking block is cut at a token count the key would have to name
    }
    let crate::sampling::SamplingParams {
        temperature,
        top_p,
        top_k,
        repetition_penalty,
        min_p,
        typical_p,
        presence_penalty,
        frequency_penalty,
        repeat_last_n,
        dry_multiplier,
        dry_base,
        dry_allowed_length,
        dry_penalty_last_n,
        dry_breakers,
        mirostat,
        mirostat_tau,
        mirostat_eta,
        seed,
        logit_bias,
        logprobs,
        choices,
        min_tokens,
        ignore_eos,
        stop_token_ids,
        speculative: _,
        allowed_token_ids,
        bad_word_ids,
        logprobs_processed,
        priority: _,
        timeout_secs,
        share_prefix_tokens: _,
        boundary_prefix_tokens: _,
        slot_hint: _,
        read_tokens,
        prefill_only,
    } = r.sampling;
    // only a greedy request is determined
    if *temperature != 0.0 {
        return None;
    }
    if *choices != 1 {
        return None;
    }
    if !read_tokens.is_empty() || *prefill_only {
        return None; // a decision read-out is not a text answer
    }
    let f64_bits = |v: f64| v.to_bits().to_string();
    let f32_bits = |v: f32| v.to_bits().to_string();
    let mut sampling: Vec<(String, String)> = vec![
        ("temperature".into(), f64_bits(*temperature)),
        ("top_p".into(), f64_bits(*top_p)),
        ("top_k".into(), top_k.to_string()),
        ("repetition_penalty".into(), f32_bits(*repetition_penalty)),
        ("min_p".into(), f64_bits(*min_p)),
        ("typical_p".into(), f64_bits(*typical_p)),
        ("presence_penalty".into(), f32_bits(*presence_penalty)),
        ("frequency_penalty".into(), f32_bits(*frequency_penalty)),
        ("repeat_last_n".into(), repeat_last_n.to_string()),
        ("dry_multiplier".into(), f32_bits(*dry_multiplier)),
        ("dry_base".into(), f32_bits(*dry_base)),
        ("dry_allowed_length".into(), dry_allowed_length.to_string()),
        ("dry_penalty_last_n".into(), dry_penalty_last_n.to_string()),
        ("mirostat".into(), mirostat.to_string()),
        ("mirostat_tau".into(), f32_bits(*mirostat_tau)),
        ("mirostat_eta".into(), f32_bits(*mirostat_eta)),
        ("choices".into(), choices.to_string()),
        ("min_tokens".into(), min_tokens.to_string()),
        ("ignore_eos".into(), ignore_eos.to_string()),
        ("logprobs".into(), logprobs.map(|n| n.to_string()).unwrap_or_default()),
        ("logprobs_processed".into(), logprobs_processed.to_string()),
        ("timeout_secs".into(), timeout_secs.map(f64_bits).unwrap_or_default()),
        ("max_tokens".into(), r.max_tokens.to_string()),
        ("is_chat".into(), r.is_chat.to_string()),
    ];
    if let Some((mode, passes, threshold)) = r.diffusion {
        sampling.push(("diffusion".into(), format!("{}:{passes}:{}", mode.as_str(), threshold.map(f32_bits).unwrap_or_default())));
    }
    if *temperature > 0.0 {
        sampling.push(("seed".into(), seed.map(|s| s.to_string()).unwrap_or_default()));
    }
    let mut bias: Vec<(usize, u32)> = logit_bias.iter().map(|(id, v)| (*id, v.to_bits())).collect();
    bias.sort_unstable();
    sampling.push(("logit_bias".into(), bias.iter().map(|(id, v)| format!("{id}:{v}")).collect::<Vec<_>>().join(",")));
    let mut stops: Vec<i64> = stop_token_ids.clone();
    stops.sort_unstable();
    stops.dedup();
    sampling.push(("stop_token_ids".into(), stops.iter().map(|id| id.to_string()).collect::<Vec<_>>().join(",")));
    let mut allowed: Vec<usize> = allowed_token_ids.clone();
    allowed.sort_unstable();
    allowed.dedup();
    sampling.push(("allowed_token_ids".into(), allowed.iter().map(|id| id.to_string()).collect::<Vec<_>>().join(",")));
    let mut bad: Vec<&Vec<i64>> = bad_word_ids.iter().collect();
    bad.sort();
    sampling.push(("bad_word_ids".into(), bad.iter().map(|seq| seq.iter().map(|id| id.to_string()).collect::<Vec<_>>().join(".")).collect::<Vec<_>>().join(",")));
    let mut breakers: Vec<&Vec<i64>> = dry_breakers.iter().collect();
    breakers.sort();
    sampling.push(("dry_breakers".into(), breakers.iter().map(|seq| seq.iter().map(|id| id.to_string()).collect::<Vec<_>>().join(".")).collect::<Vec<_>>().join(",")));
    let mut strings: Vec<&str> = r.stop_strings.iter().map(String::as_str).collect();
    strings.sort_unstable();
    sampling.push(("stop_strings".into(), strings.join("\u{1f}")));
    // the salt does not change the text, but it names the namespace the answer belongs to
    if let Some(value) = body.get("cache_salt") {
        sampling.push(("cache_salt".into(), value.to_string()));
    }
    sampling.sort_by(|a, b| a.0.cmp(&b.0));
    let fingerprint = Fingerprint {
        model: cache_identity.to_owned(),
        template: String::new(),
        quantization: String::new(),
        loras: Vec::new(),
        sampling,
        grammar: r.grammar.clone(),
        media: String::new(),
    };
    if fingerprint.cacheable().is_err() {
        return None;
    }
    Some(fingerprint)
}

/// The answer from the cache, in the same shape the generator produces (one choice, `n = 1`).
pub(crate) fn response(entry: &Entry, request_id: &str, created: u64, model: &str, is_chat: bool) -> Value {
    let mut choice = if is_chat {
        json!({
            "index": 0,
            "message": {"role": "assistant", "content": entry.text},
            "finish_reason": entry.finish_reason,
            "logprobs": Value::Null,
        })
    } else {
        json!({
            "index": 0,
            "text": entry.text,
            "finish_reason": entry.finish_reason,
            "logprobs": Value::Null,
        })
    };
    choice["logprobs"] = entry.logprobs.clone().unwrap_or(Value::Null);
    json!({
        "id": request_id,
        "object": if is_chat { "chat.completion" } else { "text_completion" },
        "created": created,
        "model": model,
        "choices": [choice],
        "usage": {
            "prompt_tokens": entry.prompt_tokens,
            "completion_tokens": entry.completion_tokens,
            "total_tokens": entry.prompt_tokens + entry.completion_tokens,
        },
        // our own marker, like the prefix cache reports cached tokens: no client depends on it, tools can read it
        "fllm_cache": {"hit": true, "stored_at": entry.created_unix},
    })
}

/// Stores the finished non-streaming answer, if the cache is on.
/// The finished answer, in the pieces the cache stores.
pub(crate) struct Stored<'a> {
    pub text: &'a str,
    pub tokens: Vec<u32>,
    pub finish_reason: &'a str,
    pub logprobs: Option<Value>,
    pub prompt_tokens: usize,
}

pub(crate) fn store(state: &AppState, key: Option<[u8; 32]>, stored: Stored<'_>) {
    if !state.cache.enabled() {
        return;
    }
    let Some(key) = key else { return };
    let entry = Entry::new(stored.text.to_owned(), stored.tokens, stored.finish_reason.to_owned(), stored.prompt_tokens)
        .with_logprobs(stored.logprobs);
    state.cache.put(key, entry);
}

/// The cache key of this resolved request, when it takes part at all. Computed once in the
/// handler and used for the lookup, the stream replay, the coalescer and the store, so the
/// four can never disagree about which answer belongs to this request.
pub(crate) fn key_of(state: &AppState, body: &Value, prompt: &[i64], r: &Resolved<'_>) -> Option<[u8; 32]> {
    let fingerprint = resolved_fingerprint(&state.cache_identity, body, r)?;
    let salt = tenant(body, state.cache.scope())?;
    Some(fingerprint.key(prompt, &salt))
}

/// The stored answer of a streamed request, as the events of a replay: one per generated token, the last one carrying the finish reason.
/// `None` means: generate.
pub(crate) fn replay(state: &AppState, key: Option<[u8; 32]>) -> Option<Vec<crate::runtime::TokenEvent>> {
    if !state.cache.enabled() {
        return None;
    }
    let entry = state.cache.get(&key?)?;
    if entry.tokens.is_empty() {
        return None;
    }
    let reason: &'static str = if entry.finish_reason == "length" { "length" } else { "stop" };
    let last = entry.tokens.len() - 1;
    Some(
        entry
            .tokens
            .iter()
            .enumerate()
            .map(|(index, &token)| crate::runtime::TokenEvent {
                request_id: String::new(),
                sequence_id: 0,
                token_id: i64::from(token),
                finished: index == last,
                finish_reason: (index == last).then_some(reason),
                logprobs: None,
                cached_prompt_tokens: 0,
                id_slot: None,
                choice_index: 0,
                request_finished: index == last,
                diffusion_stats: None,
                timed_out: false,
            })
            .collect(),
    )
}

/// Looks up the answer for this request. `None` means: generate.
pub(crate) fn lookup(state: &AppState, key: Option<[u8; 32]>, is_chat: bool, request_id: &str, created: u64, model: &str) -> Option<Value> {
    if !state.cache.enabled() {
        return None;
    }
    let entry = state.cache.get(&key?)?;
    Some(response(&entry, request_id, created, model, is_chat))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_identity_changes_when_the_template_changes() {
        let a = identity("m", "llama", "tpl-a", "");
        let b = identity("m", "llama", "tpl-b", "");
        assert_ne!(a, b);
        assert_eq!(a.len(), 32);
        assert_eq!(a, identity("m", "llama", "tpl-a", ""));
    }

    #[test]
    fn tenant_scope_without_a_user_field_keeps_the_cache_out() {
        assert_eq!(tenant(&json!({}), &Scope::Tenant), None);
        assert_eq!(tenant(&json!({"user": "  "}), &Scope::Tenant), None);
        assert_eq!(tenant(&json!({"user": "marco"}), &Scope::Tenant), Some("marco".to_owned()));
        assert_eq!(tenant(&json!({}), &Scope::Global), Some(String::new()));
    }

    #[test]
    fn an_answer_with_logprobs_keeps_its_numbers() {
        let entry = Entry::new("x".to_owned(), vec![1], "stop".to_owned(), 3)
            .with_logprobs(Some(json!({"content": [{"token": "x", "logprob": -0.5}]})));
        let payload = response(&entry, "req_1", 1, "m", true);
        assert_eq!(payload["choices"][0]["logprobs"]["content"][0]["logprob"], -0.5);
        let without = response(&Entry::new("x".to_owned(), vec![1], "stop".to_owned(), 3), "req_1", 1, "m", true);
        assert!(without["choices"][0]["logprobs"].is_null());
    }

    #[test]
    fn the_response_has_the_openai_shape() {
        let entry = Entry::new("hallo".to_owned(), vec![1, 2], "stop".to_owned(), 12);
        let chat = response(&entry, "req_1", 1700, "m", true);
        assert_eq!(chat["choices"][0]["message"]["content"], "hallo");
        assert_eq!(chat["usage"]["completion_tokens"], 2);
        assert_eq!(chat["usage"]["prompt_tokens"], 12);
        assert_eq!(chat["fllm_cache"]["hit"], true);
        let text = response(&entry, "req_1", 1700, "m", false);
        assert_eq!(text["choices"][0]["text"], "hallo");
        assert_eq!(text["object"], "text_completion");
    }

    #[test]
    fn resolved_keys_differ_exactly_where_the_answer_can_differ() {
        // The coalescer joins two in-flight requests on this key, so the key — not the body —
        // has to separate them: same resolved inputs, same key; any answer-changing field, a
        // different key. Floats go in by bits, so even a last-bit penalty change separates.
        let base = crate::sampling::SamplingParams { temperature: 0.0, ignore_eos: true, ..Default::default() };
        let body = json!({"temperature": 0});
        let mk = |sampling: &crate::sampling::SamplingParams, is_chat: bool| {
            resolved_fingerprint(
                "identity",
                &body,
                &Resolved { sampling, max_tokens: 6, stop_strings: &[], grammar: String::new(), is_chat, reasoning_budget: None, diffusion: None },
            )
            .unwrap()
            .key(&[1, 2, 3], "")
        };
        let key = mk(&base, true);
        assert_eq!(mk(&base, true), key, "identical resolved inputs, identical key");
        assert_ne!(mk(&base, false), key, "chat and completion never share an answer");
        let mut other = base.clone();
        other.min_tokens = 3;
        assert_ne!(mk(&other, true), key, "min_tokens separates in-flight requests");
        let mut other = base.clone();
        other.repetition_penalty = f32::from_bits(base.repetition_penalty.to_bits() + 1);
        assert_ne!(mk(&other, true), key, "a last-bit penalty change separates (floats by bits)");
        let mut other = base.clone();
        other.seed = Some(42);
        assert_eq!(mk(&other, true), key, "the seed cannot change a greedy answer");
        let mut other = base.clone();
        other.priority = 7;
        assert_eq!(mk(&other, true), key, "scheduling priority never changes the text");
    }
}
