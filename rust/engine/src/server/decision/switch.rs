//! granite-switch: activated LoRA for the decision part.
//!
//! llama.cpp (`src/models/granite-switch.cpp`) substitutes the adapter tokens, recovers the SRAM
//! slot per token with a single causal head, then adds `B_slot * (A_slot * x)` to every projection.
//! The slot stacks are 3-D tensors `[in, rank, slots]` (A) and `[rank, out, slots]` (B); this module
//! slices one slot at a time as ordinary `Linear`s. The router is reimplemented exactly:
//! `Q = 1`, `K = +gain / -gain`, `V = slot / 0` on dim 0, causal softmax, clamp and round.

use crate::compute::Linear;
use crate::server::decision::{DecisionModel, DecisionParams};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::Value;
use fllm_gguf_probe::MappedGguf;

/// The LoRA factors of one switched projection. The base projection belongs to the decoder
/// layer (`Attn::Std` q/k/v, the attention output, the FFN), which already holds it packed;
/// keeping a second copy here would double the model in memory (an 8B Q4 model is about
/// 5 GB, and slice_rows() dequantized q/k/v to F32 on top). Only these pairs are added.
pub struct SwitchProj {
    /// `(a, b)` per slot; slot 0 carries a delta too (llama.cpp adds `B_0(A_0(x))` there).
    pub slots: Vec<(Linear, Linear)>,
}

pub struct SwitchWeights {
    pub rank: usize,
    pub slots: usize,
    pub gain: f32,
    /// activate token -> slot (1-based), substitute token -> embedding token.
    pub token_to_slot: std::collections::HashMap<u32, usize>,
    pub substitute: std::collections::HashMap<u32, u32>,
    /// `(layer, name) -> projection` (`attn_q`, `attn_k`, `attn_v`, `attn_output`, `ffn_gate`, `ffn_up`, `ffn_down`).
    pub projs: std::collections::HashMap<(usize, &'static str), SwitchProj>,
}

fn tensor(mapping: &MappedGguf, name: &str) -> Result<Vec<f32>, String> {
    let info = mapping.index().tensors.iter().find(|t| t.name == name).ok_or_else(|| format!("missing tensor {name}"))?;
    let count = usize::try_from(info.dimensions.iter().product::<u64>()).map_err(|_| format!("tensor {name} is too large"))?;
    crate::compute::dequantize(mapping.tensor_bytes(name)?, info.type_id, count).map_err(|e| format!("tensor {name}: {e}"))
}

fn dims(mapping: &MappedGguf, name: &str) -> Option<Vec<usize>> {
    mapping.index().tensors.iter().find(|t| t.name == name).map(|t| t.dimensions.iter().map(|d| *d as usize).collect())
}

impl SwitchWeights {
    #[allow(clippy::too_many_arguments)]
    pub fn load(mapping: &MappedGguf, arch: &str, layers: usize, hidden: usize, heads: usize, kv_heads: usize, head_dim: usize, ff: usize) -> Result<Self, String> {
        let meta = &mapping.index().metadata;
        let num = |key: &str| meta.get(&format!("{arch}.{key}")).and_then(|v| v.as_u64()).map(|n| n as usize);
        let adapters = num("adapters.count").ok_or("missing granite-switch adapters.count")?;
        let rank = num("adapters.lora_rank").ok_or("missing granite-switch adapters.lora_rank")?;
        let gain = meta.get(&format!("{arch}.adapters.router_gain")).and_then(|v| v.as_f64()).ok_or("missing granite-switch adapters.router_gain")? as f32;
        let tokens: Vec<u32> = meta
            .get(&format!("{arch}.adapters.token_ids_activate"))
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|v| v.as_u64().and_then(|n| u32::try_from(n).ok())).collect())
            .ok_or("missing granite-switch adapters.token_ids_activate")?;
        let subs: Vec<u32> = meta
            .get(&format!("{arch}.adapters.token_ids_substitute"))
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|v| v.as_u64().and_then(|n| u32::try_from(n).ok())).collect())
            .ok_or("missing granite-switch adapters.token_ids_activate")?;
        if tokens.len() != adapters || subs.len() != adapters {
            return Err("granite-switch adapter token arrays do not match the adapter count".into());
        }
        let mut token_to_slot = std::collections::HashMap::new();
        let mut substitute = std::collections::HashMap::new();
        for i in 0..adapters {
            token_to_slot.insert(tokens[i], i + 1);
            substitute.insert(tokens[i], subs[i]);
        }
        let slots = adapters + 1;
        let q_n = heads * head_dim;
        let kv_n = kv_heads * head_dim;
        let mut projs = std::collections::HashMap::new();
        for layer in 0..layers {
            let p = format!("blk.{layer}");
            let specs: [(&'static str, usize, usize, &str); 7] = [
                ("attn_q", q_n, hidden, "attn_q"),
                ("attn_k", kv_n, hidden, "attn_k"),
                ("attn_v", kv_n, hidden, "attn_v"),
                ("attn_output", hidden, q_n, "attn_output"),
                ("ffn_gate", ff, hidden, "ffn_gate"),
                ("ffn_up", ff, hidden, "ffn_up"),
                ("ffn_down", hidden, ff, "ffn_down"),
            ];
            for (name, rows, cols, _) in specs {
                let a_name = format!("{p}.{name}.lora_a");
                let b_name = format!("{p}.{name}.lora_b");
                let a_dims = dims(mapping, &a_name).ok_or_else(|| format!("missing {a_name}"))?;
                let b_dims = dims(mapping, &b_name).ok_or_else(|| format!("missing {b_name}"))?;
                // A is [in, rank, slots], B is [rank, out, slots] in GGUF order (dims[0] innermost).
                if a_dims.len() != 3 || a_dims[1] != rank || a_dims[2] != slots {
                    return Err(format!("invalid {a_name} dimensions {a_dims:?}"));
                }
                if b_dims.len() != 3 || b_dims[0] != rank || b_dims[2] != slots {
                    return Err(format!("invalid {b_name} dimensions {b_dims:?}"));
                }
                let a_flat = tensor(mapping, &a_name)?;
                let b_flat = tensor(mapping, &b_name)?;
                let mut slot_list = Vec::with_capacity(slots);
                for slot in 0..slots {
                    let a_data: Vec<f32> = (0..rank).flat_map(|r| a_flat[(slot * rank + r) * cols..(slot * rank + r + 1) * cols].to_vec()).collect();
                    let a = Linear::from_parts(crate::compute::Tensor { shape: vec![cols, rank], data: a_data }, rank, cols, None)?.fast();
                    let mut bvec = vec![0.0f32; rows * rank];
                    for o in 0..rows {
                        for r in 0..rank {
                            bvec[o * rank + r] = b_flat[r + rank * o + rank * rows * slot];
                        }
                    }
                    let b = Linear::from_parts(crate::compute::Tensor { shape: vec![rank, rows], data: bvec }, rows, rank, None)?.fast();
                    slot_list.push((a, b));
                }
                projs.insert((layer, name), SwitchProj { slots: slot_list });
            }
        }
        Ok(Self { rank, slots, gain, token_to_slot, substitute, projs })
    }

    /// Substitute adapter tokens with their embedding tokens.
    pub fn substitute_tokens(&self, tokens: &[i64]) -> Vec<i64> {
        tokens.iter().map(|t| {
            let id = u32::try_from(*t).unwrap_or(u32::MAX);
            self.substitute.get(&id).map_or(*t, |s| i64::from(*s))
        }).collect()
    }

    /// SRAM slot per token from the causal router (llama.cpp `llm_graph_input_switch` + readback).
    /// Must be called on the tokens before substitution: the router reads the activate ids.
    pub fn slots_for(&self, tokens: &[i64]) -> Result<Vec<usize>, String> {
        // The router's softmax has only two distinct keys (+gain for adapter tokens,
        // -gain otherwise) and values slot_or_0, so the weighted mean over the prefix
        // is two running sums: count and slot-sum of each class. That is the same
        // causal softmax in O(n) instead of O(n^2).
        // Formula (weights normalized by exp(+gain), so adapter tokens weigh 1 and the
        // others weigh exp(-2*gain)): mean = sum_pos / (cnt_pos + cnt_neg * exp(-2*gain)),
        // and 0 when no adapter token was seen yet. exp(-2*gain) underflows to 0 for a
        // large gain instead of overflowing (`exp(2 * gain)` leaves f32 at 44).
        let r = (-2.0 * self.gain).exp();
        let mut out = Vec::with_capacity(tokens.len());
        let (mut cnt_pos, mut sum_pos, mut cnt_neg) = (0.0f32, 0.0f32, 0.0f32);
        for &t in tokens {
            if t < 0 || t > u32::MAX as i64 {
                return Err(format!("token id {t} is outside the vocabulary"));
            }
            let id = u32::try_from(t).unwrap_or(u32::MAX);
            match self.token_to_slot.get(&id) {
                Some(&slot) => {
                    cnt_pos += 1.0;
                    sum_pos += slot as f32;
                }
                None => cnt_neg += 1.0,
            }
            let (num, den) = if cnt_pos > 0.0 {
                (sum_pos, cnt_pos + cnt_neg * r)
            } else {
                (0.0, cnt_neg)
            };
            let mean = if den > 0.0 { num / den } else { 0.0 };
            let slot = mean.clamp(0.0, self.slots as f32 - 1.0).round() as usize;
            out.push(slot);
        }
        Ok(out)
    }

    /// Bytes held for the LoRA factors (packed bytes plus F32 weights and biases).
    /// The base projections are the decoder layers'; this is all the switch adds
    /// beside them, so a test can prove no second copy of the model is kept.
    pub fn lora_bytes(&self) -> usize {
        fn linear_bytes(l: &Linear) -> usize {
            let packed = l.packed_storage().map(|(_, b)| b.len()).unwrap_or(0);
            packed + l.weight.data.len() * 4 + l.bias.as_ref().map(|b| b.len() * 4).unwrap_or(0)
        }
        self.projs.values().flat_map(|p| p.slots.iter()).map(|(a, b)| linear_bytes(a) + linear_bytes(b)).sum()
    }

    /// Add `B_slot(A_slot(x))` for each row to `out` (the base result), in place.
    /// Rows of one slot are mostly contiguous (slots change only at adapter tokens);
    /// contiguous runs skip the gather/scatter copy.
    fn add_delta(&self, proj: &SwitchProj, out: &mut [f32], rows_out: usize, input: &[f32], cols: usize, slots: &[usize]) -> Result<(), String> {
        let nrows = slots.len();
        let mut r = 0usize;
        while r < nrows {
            let slot = slots[r];
            if slot >= proj.slots.len() {
                return Err(format!("granite-switch slot {slot} out of range"));
            }
            let mut end = r + 1;
            while end < nrows && slots[end] == slot {
                end += 1;
            }
            let (a, b) = &proj.slots[slot];
            // The pass already runs on the decoder pool: the delta kernels stay on
            // this thread, so their rows are not stolen by the pool a second time.
            let mid = crate::cpu_spin::serial(|| a.forward(&input[r * cols..end * cols]))?;
            let delta = crate::cpu_spin::serial(|| b.forward(&mid))?;
            let span = (end - r) * rows_out;
            for (o, v) in out[r * rows_out..r * rows_out + span].iter_mut().zip(&delta[..span]) {
                *o += *v;
            }
            r = end;
        }
        Ok(())
    }

    /// `base(x) + B_slot(A_slot(x))` with the slot chosen per row; `base` is the decoder
    /// layer's own projection (shared, already packed), never a second copy.
    pub fn switched_with_base(&self, base: &Linear, layer: usize, name: &'static str, input: &[f32], slots: &[usize]) -> Result<Vec<f32>, String> {
        let proj = self.projs.get(&(layer, name)).ok_or_else(|| format!("missing switch projection {layer}.{name}"))?;
        let mut out = base.forward(input)?;
        self.add_delta(proj, &mut out, base.rows, input, base.cols, slots)?;
        Ok(out)
    }

    /// Grouped form for projections sharing one input (FFN gate/up): one grouped base
    /// pass over the decoder's own linears, then the per-slot deltas.
    pub fn switched_group_with_bases(&self, parts: &[(usize, &'static str, &Linear)], input: &[f32], slots: &[usize]) -> Result<Vec<Vec<f32>>, String> {
        let bases: Vec<&Linear> = parts.iter().map(|(_, _, b)| *b).collect();
        let mut out = Linear::forward_group(&bases, input)?;
        for (idx, (layer, name, base)) in parts.iter().enumerate() {
            let proj = self.projs.get(&(*layer, *name)).ok_or_else(|| format!("missing switch projection {layer}.{name}"))?;
            self.add_delta(proj, &mut out[idx], base.rows, input, base.cols, slots)?;
        }
        Ok(out)
    }
}

/// granite-switch answer: slots from the router, backbone pass with switched projections,
/// logits of the label codes at the last token (as llama.cpp `fill_task`).
///
/// The backbone is causal, so the prompts of one request share their state
/// prefix: the first question records it, the others continue from it (the
/// recorded K/V already carry the start rows' slot deltas; slots are a pure
/// function of the token prefix, so the reuse is exact). Below the shared
/// floor, or without a second question, every prompt runs whole as before.
pub(super) async fn answer_switch(state: &crate::server::AppState, model: &DecisionModel, body: &Value) -> Response {
    let questions = match model.questions(body) {
        Ok(q) => q,
        Err(message) => return super::api_error(StatusCode::BAD_REQUEST, &message),
    };
    let sw_arc = match &model.switch {
        Some(s) => s.clone(),
        None => return super::api_error(StatusCode::INTERNAL_SERVER_ERROR, "granite-switch weights could not be loaded"),
    };
    let sw = &sw_arc;
    let state_value = match model.prepare_state(&body["state"], &state.tokenizer) {
        Ok(v) => v,
        Err(message) => return super::api_error(StatusCode::BAD_REQUEST, &message),
    };
    // Tokenize every question first (rendering is the cheap part), so the
    // shared prefix is known before the first pass runs.
    let mut prompts: Vec<Vec<i64>> = Vec::with_capacity(questions.len());
    let mut slots_all: Vec<Vec<usize>> = Vec::with_capacity(questions.len());
    for question in &questions {
        let text = match model.render_prompt(&state_value, &questions, question, 0, &state.tokenizer) {
            Ok(t) => t,
            Err(message) => return super::api_error(StatusCode::BAD_REQUEST, &message),
        };
        let raw: Vec<i64> = match state.tokenizer.encode_without_bos(&text) {
            Ok(t) => t.into_iter().map(i64::from).collect(),
            Err(message) => return super::api_error(StatusCode::BAD_REQUEST, &message),
        };
        let slots = match sw.slots_for(&raw) {
            Ok(s) => s,
            Err(message) => return super::api_error(StatusCode::BAD_REQUEST, &message),
        };
        prompts.push(sw.substitute_tokens(&raw));
        slots_all.push(slots);
    }
    let shared = if prompts.len() < 2 {
        0
    } else {
        prompts[1..]
            .iter()
            .map(|p| prompts[0].iter().zip(p).take_while(|(a, b)| a == b).count())
            .min()
            .unwrap_or(0)
    };
    let _ = body;
    let mut answers = serde_json::Map::new();
    let mut input_tokens = 0usize;
    let mut cached_tokens = 0usize;
    // The shared start is computed by the first question alone; the rest
    // continue from it. Unlike the scheduler path (whose second request pays
    // scheduling, hence its 256-token floor), a whole-prompt continuation pays
    // only the K/V concatenation, so any real overlap is worth reusing.
    let reuse = shared >= 8 && questions.len() > 1;
    let mut prefix_state: Option<crate::rust_decoder::decision_pass::PrefixState> = None;
    for (qi, question) in questions.iter().enumerate() {
        let tokens = &prompts[qi];
        let slots = &slots_all[qi];
        input_tokens += tokens.len();
        // The pass is causal; the switched projections run inside it (PassOpts::switch), because
        // the LoRA deltas depend on each layer's input and cannot be added afterwards.
        let (fill_rows, use_prefix) = if reuse && qi == 0 {
            (shared, None)
        } else if reuse {
            (0, prefix_state.as_ref())
        } else {
            (0, None)
        };
        let (hidden, recorded) = match crate::server::decision::decision_pass_switch_prefix(state, tokens, slots, sw_arc.clone(), use_prefix.cloned(), fill_rows).await {
            Ok(v) => v,
            Err(r) => return r,
        };
        if qi == 0 {
            prefix_state = recorded;
        } else if use_prefix.is_some() {
            cached_tokens += shared;
        }
        let vocab = state.tokenizer.vocab_size();
        let logits = match crate::server::decision::decision_logits_rows(state, &hidden, &[tokens.len().saturating_sub(1)]).await {
            Ok(l) => l,
            Err(r) => return r,
        };
        if question.options.len() > model.labels.len() {
            return super::api_error(StatusCode::BAD_REQUEST, "too many options for this model");
        }
        let groups: Vec<Vec<u32>> = model.labels[..question.options.len()].iter().map(|(id, _)| vec![*id]).collect();
        let scores = match crate::server::decision::group_scores_compact(&logits, &vec![0usize; groups.len()], &groups, vocab) {
            Ok(v) => v,
            Err(message) => return super::api_error(StatusCode::INTERNAL_SERVER_ERROR, &message),
        };
        match model.answer_inner(question, &[scores], &DecisionParams::default()) {
            Ok(a) => {
                answers.insert(question.id.clone(), a);
            }
            Err(message) => return super::api_error(StatusCode::INTERNAL_SERVER_ERROR, &message),
        }
    }
    Json(serde_json::json!({"model": state.model_name, "answers": answers, "usage": {"input_tokens": input_tokens, "output_tokens": 0, "input_tokens_details": {"cached_tokens": cached_tokens}}})).into_response()
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slots_match_the_quadratic_softmax_oracle() {
        // Oracle: the literal causal softmax over the prefix (the previous form).
        let tokens: Vec<i64> = [2, 0, 9, 3, 10, 1, 10, 5, 9, 9, 2, 0].into_iter().map(i64::from).collect();
        let sw = SwitchWeights {
            rank: 1,
            slots: 4,
            gain: 1.7,
            token_to_slot: [(9u32, 2usize), (10u32, 3usize)].into_iter().collect(),
            substitute: Default::default(),
            projs: Default::default(),
        };
        let got = sw.slots_for(&tokens).unwrap();
        let mut want = Vec::new();
        for (i, &_t) in tokens.iter().enumerate() {
            let mut max = f32::NEG_INFINITY;
            let mut ks = Vec::new();
            for &u in &tokens[..=i] {
                let id = u32::try_from(u).unwrap();
                let ksig = if sw.token_to_slot.contains_key(&id) { sw.gain } else { -sw.gain };
                ks.push(ksig);
                max = max.max(ksig);
            }
            let (mut sum, mut acc) = (0.0f32, 0.0f32);
            for (j, &u) in tokens[..=i].iter().enumerate() {
                let e = (ks[j] - max).exp();
                sum += e;
                acc += e * sw.token_to_slot.get(&u32::try_from(u).unwrap()).copied().unwrap_or(0) as f32;
            }
            want.push((acc / sum).clamp(0.0, sw.slots as f32 - 1.0).round() as usize);
        }
        assert_eq!(got, want);
    }

    /// Slot 0 carries a delta like every other slot (llama.cpp adds `B_0(A_0(x))` even
    /// when no adapter token was seen); skipping it changes every granite answer.
    #[test]
    fn switched_applies_the_slot_zero_delta() {
        let linear = |rows: usize, cols: usize, data: Vec<f32>, bias: Vec<f32>| {
            Linear::from_parts(crate::compute::Tensor { shape: vec![cols, rows], data }, rows, cols, Some(bias)).expect("linear")
        };
        // base = identity-ish (2x2), slot0 delta = [[1,0],[0,0]] via A=[[1,0]] B=[[1],[0]],
        // slot1 delta = 0. Input [3, 4] at slot 0 must give [3+3, 4] = [6, 4], not [3, 4].
        let base = linear(2, 2, vec![1.0, 0.0, 0.0, 1.0], vec![0.0, 0.0]);
        let a0 = linear(1, 2, vec![1.0, 0.0], vec![0.0]);
        let b0 = linear(2, 1, vec![1.0, 0.0], vec![0.0, 0.0]);
        let a1 = linear(1, 2, vec![0.0, 0.0], vec![0.0]);
        let b1 = linear(2, 1, vec![0.0, 0.0], vec![0.0, 0.0]);
        let mut projs = std::collections::HashMap::new();
        projs.insert((0usize, "attn_q"), SwitchProj { slots: vec![(a0, b0), (a1, b1)] });
        let sw = SwitchWeights { rank: 1, slots: 2, gain: 1.0, token_to_slot: Default::default(), substitute: Default::default(), projs };
        let got = sw.switched_with_base(&base, 0, "attn_q", &[3.0, 4.0], &[0]).expect("switched");
        assert_eq!(got, vec![6.0, 4.0]);
        let grouped = sw.switched_group_with_bases(&[(0, "attn_q", &base)], &[3.0, 4.0], &[0]).expect("grouped");
        assert_eq!(grouped, vec![vec![6.0, 4.0]]);
    }
    #[test]
    fn slots_match_at_large_gain_without_overflow() {
        // exp(2*gain) is outside f32 at gain 60; the normalized
        // form must still give the adapter slot once an adapter token was seen.
        let sw = SwitchWeights {
            rank: 1,
            slots: 3,
            gain: 60.0,
            token_to_slot: [(9u32, 2usize)].into_iter().collect(),
            substitute: Default::default(),
            projs: Default::default(),
        };
        let got = sw.slots_for(&[1, 1, 9, 1]).unwrap();
        assert_eq!(got, vec![0, 0, 2, 2]);
    }

    #[test]
    fn lora_bytes_counts_only_the_factors() {
        let linear = |rows: usize, cols: usize, data: Vec<f32>| {
            Linear::from_parts(crate::compute::Tensor { shape: vec![cols, rows], data }, rows, cols, None).expect("linear")
        };
        let mut projs = std::collections::HashMap::new();
        projs.insert(
            (0usize, "attn_q"),
            SwitchProj { slots: vec![(linear(1, 2, vec![1.0, 0.0]), linear(2, 1, vec![1.0, 0.0]))] },
        );
        let sw = SwitchWeights { rank: 1, slots: 1, gain: 1.0, token_to_slot: Default::default(), substitute: Default::default(), projs };
        // A: 1x2, B: 2x1 -> (2 + 2) f32 = 16 bytes, no base copy.
        assert_eq!(sw.lora_bytes(), 16);
    }

}
