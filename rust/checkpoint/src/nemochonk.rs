//! NemoChonk-Nano (Mistral 5 Nano): plan for the checkpoint converter.
//!
//! The Hub layout is Mistral-native (`params.json`, `consolidated.*.safetensors`, tensor
//! names `layers.N.attention.*` with Megatron sublayer numbering). `mistral_native::rename`
//! first turns those into HF-style glue names; this plan then maps them to the llama.cpp
//! `nemochonk` GGUF layout (verified against the real MXFP4 file headers: 40 blocks,
//! head_count_kv 0 on GDP blocks, `moe_latent_size` 768, indexer 4 x 128 topk 2048).
//!
//! Native `layers.N` counts sublayers (72 in the real model): a mixer char (M or *) owns
//! the attention tensors, the next char (- or E) its feed-forward. Blocks pair them up:
//! `re.findall(r"[M*][-E]?", pattern)`. Sublayer N maps to block `block_ids[N]`, where
//! `block_ids` repeats each block index once per char of the block.
use super::plan::{Mapped, Plan};
use crate::gguf::Meta;
use serde_json::Value;

fn num(v: &Value, k: &str) -> Option<u64> {
    v.get(k).and_then(Value::as_u64)
}
fn flt(v: &Value, k: &str) -> Option<f64> {
    v.get(k).and_then(Value::as_f64)
}

/// GGUF block index (and 0 = mixer sublayer / 1 = ffn sublayer) of native sublayer `n`.
pub(crate) fn block_ids(pattern: &str) -> Result<Vec<usize>, String> {
    let mut ids = Vec::new();
    let mut bid = 0usize;
    let mut chars = pattern.chars().peekable();
    while let Some(c) = chars.next() {
        if !matches!(c, 'M' | '*') {
            return Err(format!("invalid NemoChonk layer pattern {pattern:?}"));
        }
        ids.push(bid);
        if matches!(chars.peek(), Some('-') | Some('E')) {
            chars.next();
            ids.push(bid);
        }
        bid += 1;
    }
    Ok(ids)
}

pub(crate) fn blocks(pattern: &str) -> Result<Vec<String>, String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for c in pattern.chars() {
        if matches!(c, 'M' | '*') {
            if !cur.is_empty() {
                out.push(cur.clone());
                cur.clear();
            }
            cur.push(c);
        } else if matches!(c, '-' | 'E') {
            cur.push(c);
            out.push(cur.clone());
            cur.clear();
        } else {
            return Err(format!("invalid NemoChonk layer pattern {pattern:?}"));
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    Ok(out)
}

pub(crate) fn plan(cfg: &Value) -> Result<Plan, String> {
    let get = |k: &str| num(cfg, k).ok_or_else(|| format!("config.json requires {k}"));
    let hidden = get("hidden_size")?;
    let pattern = cfg
        .get("hybrid_layer_pattern")
        .and_then(Value::as_str)
        .ok_or("NemoChonk config requires hybrid_layer_pattern")?
        .to_owned();
    let bl = blocks(&pattern)?;
    let layers = bl.len() as u64;
    let heads = get("num_attention_heads")?;
    let head_dim = num(cfg, "head_dim").unwrap_or(hidden / heads.max(1));
    let gdp = cfg.get("gdp").ok_or("NemoChonk config requires gdp")?;
    let gdp_heads = num(gdp, "n_qk_heads").ok_or("gdp requires n_qk_heads")?;
    let gdp_kdim = num(gdp, "qk_head_dim").ok_or("gdp requires qk_head_dim")?;
    let gdp_vdim = num(gdp, "v_head_dim").ok_or("gdp requires v_head_dim")?;
    let steps = num(gdp, "num_householder").unwrap_or(3);
    if steps != 3 {
        return Err(format!("NemoChonk num_householder must be 3, got {steps}"));
    }
    let conv_kernel = num(gdp, "conv_kernel_size").ok_or("gdp requires conv_kernel_size")?;
    let moe = cfg.get("moe").ok_or("NemoChonk config requires moe")?;
    let experts = num(moe, "num_experts").ok_or("moe requires num_experts")?;
    let used = num(moe, "num_experts_per_tok").ok_or("moe requires num_experts_per_tok")?;
    let latent = num(moe, "expert_latent_dim").ok_or("moe requires expert_latent_dim")?;
    let expert_ff = num(moe, "expert_hidden_dim").ok_or("moe requires expert_hidden_dim")?;
    let shared = num(moe, "num_shared_experts").unwrap_or(0);
    let strategy = moe.get("renorm_strategy").and_then(Value::as_str).unwrap_or("NORMALIZED_SIGMOID");
    if !matches!(strategy, "SIGMOID" | "NORMALIZED_SIGMOID") {
        return Err(format!("unsupported NemoChonk routing strategy {strategy:?}"));
    }
    let dsa = cfg.get("dsa").ok_or("NemoChonk config requires dsa")?;
    let idx_heads = num(dsa, "n_heads").ok_or("dsa requires n_heads")?;
    let idx_dim = num(dsa, "head_dim").ok_or("dsa requires head_dim")?;
    let idx_topk = num(dsa, "topk").ok_or("dsa requires topk")?;
    let idx_eps = flt(dsa, "norm_eps").unwrap_or(1e-6);
    let eps = flt(cfg, "rms_norm_eps").or_else(|| flt(cfg, "norm_eps")).unwrap_or(1e-5);
    let ctx = num(cfg, "max_position_embeddings").unwrap_or(1 << 20);
    let inter = num(cfg, "intermediate_size").unwrap_or(0);
    let u = |k: &str, v: u64| (format!("nemochonk.{k}"), Meta::U32(v as u32));
    let kv_heads: Vec<u32> = bl.iter().map(|b| if b.starts_with('M') { 0 } else { 1 }).collect();
    let ffs: Vec<u32> = bl.iter().map(|b| if b.ends_with('-') { inter as u32 } else { 0 }).collect();
    let exp_ffs: Vec<u32> = bl.iter().map(|b| if b.ends_with('E') { expert_ff as u32 } else { 0 }).collect();
    let mut meta = vec![
        ("general.architecture".to_owned(), Meta::Str("nemochonk".into())),
        (
            "general.name".to_owned(),
            Meta::Str(
                cfg.get("_name_or_path")
                    .and_then(Value::as_str)
                    .unwrap_or("nemochonk")
                    .into(),
            ),
        ),
        ("general.alignment".to_owned(), Meta::U32(32)),
        u("block_count", layers),
        u("context_length", ctx),
        u("embedding_length", hidden),
        ("nemochonk.feed_forward_length".to_owned(), Meta::U32s(ffs)),
        u("attention.head_count", heads),
        ("nemochonk.attention.head_count_kv".to_owned(), Meta::U32s(kv_heads)),
        u("attention.key_length", head_dim),
        u("attention.value_length", head_dim),
        u("expert_count", experts),
        u("expert_used_count", used),
        u("expert_shared_count", shared),
        ("nemochonk.expert_feed_forward_length".to_owned(), Meta::U32s(exp_ffs)),
        (
            "nemochonk.expert_weights_scale".to_owned(),
            Meta::F32(flt(moe, "routed_scale").unwrap_or(1.0) as f32),
        ),
        (
            "nemochonk.expert_weights_norm".to_owned(),
            Meta::Bool(strategy == "NORMALIZED_SIGMOID"),
        ),
        u("expert_gating_func", 2),
        u("moe_latent_size", latent),
        u("attention.indexer.head_count", idx_heads),
        u("attention.indexer.key_length", idx_dim),
        u("attention.indexer.top_k", idx_topk),
        ("nemochonk.attention.layer_norm_epsilon".to_owned(), Meta::F32(idx_eps as f32)),
        ("nemochonk.attention.layer_norm_rms_epsilon".to_owned(), Meta::F32(eps as f32)),
        ("nemochonk.rope.freq_base".to_owned(), Meta::F32(flt(cfg, "rope_theta").unwrap_or(10_000.0) as f32)),
        u("ssm.conv_kernel", conv_kernel),
        u("ssm.group_count", gdp_heads),
        u("ssm.state_size", gdp_kdim),
        u("ssm.time_step_rank", gdp_heads),
        u("ssm.inner_size", gdp_heads * gdp_vdim),
        u("hyper_connection.count", 3),
        (
            "nemochonk.router_bias_space".to_owned(),
            Meta::Str(moe.get("router_bias_space").and_then(Value::as_str).unwrap_or("score").to_owned()),
        ),
        u("vocab_size", num(cfg, "vocab_size").unwrap_or(0)),
    ];
    if let Some(lo) = gdp.get("decay").and_then(|d| d.get("lower_bound")).and_then(Value::as_f64) {
        meta.push(("nemochonk.ssm.decay_min".to_owned(), Meta::F32(lo as f32)));
    }
    let moe_count = bl.iter().filter(|b| b.ends_with('E')).count();
    let plan = Plan {
        arch: "nemochonk".into(),
        family: super::plan::Family::NemoChonk,
        meta,
        norm_add: 0.0,
        layers,
        moe: moe_count > 0,
        gated: false,
        moe_layers: bl.iter().map(|b| b.ends_with('E')).collect(),
        q_lora: false,
        mixtral_names: false,
        synthesized: Vec::new(),
        linear: None,
        kinds: pattern.bytes().collect(),
        classic: None,
    };
    Ok(plan)
}

/// Native (HF-renamed) tensor name -> GGUF name. The plan carries the pattern in `kinds`;
/// block ids are recomputed from it so `map` needs no extra state.
pub(crate) fn map(plan: &Plan, n: &str) -> Result<Mapped, String> {
    let plain = |name: String| Ok(Mapped::Tensor { name, add: 0.0 });
    match n {
        "model.embed_tokens.weight" => return plain("token_embd.weight".into()),
        "model.norm.weight" => return plain("output_norm.weight".into()),
        "lm_head.weight" => return plain("output.weight".into()),
        "wide_residual_readout.read_logit.weight" => return plain("hc_head_read.weight".into()),
        _ => {}
    }
    if n.starts_with("vision_encoder.") || n.starts_with("patch_merger.") || n.starts_with("vision_language_adapter.") || n.starts_with("pre_mm_projector_norm.") {
        return Ok(Mapped::Skip);
    }
    if n.starts_with("mtp_") || n.starts_with("mtp_layers.") || n.starts_with("model.mtp_layers.") {
        // The MTP draft head is a separate block; converting it is not part of this plan.
        return Ok(Mapped::Skip);
    }
    let pattern: String = plan.kinds.iter().map(|&b| b as char).collect();
    let ids = block_ids(&pattern)?;
    let rest = n
        .strip_prefix("model.layers.")
        .ok_or_else(|| format!("unrecognized NemoChonk tensor {n:?}"))?;
    let (sub, suf) = rest
        .split_once('.')
        .ok_or_else(|| format!("malformed NemoChonk tensor {n:?}"))?;
    let sub: usize = sub.parse().map_err(|_| format!("invalid NemoChonk layer in {n:?}"))?;
    if sub >= ids.len() {
        return Err(format!("NemoChonk tensor {n:?} refers to an out-of-range sublayer"));
    }
    let blk = ids[sub];
    let p = format!("blk.{blk}");
    let is_gdp = pattern.as_bytes().get(sub).copied() == Some(b'M');
    // hyper-connection glue (renamed by mistral_native)
    match suf {
        "hc_attn_read.weight" => return plain(format!("{p}.hc_attn_read.weight")),
        "hc_attn_write.weight" => return plain(format!("{p}.hc_attn_write.weight")),
        "hc_attn_mix.weight" => return plain(format!("{p}.hc_attn_mix.weight")),
        "hc_ffn_read.weight" => return plain(format!("{p}.hc_ffn_read.weight")),
        "hc_ffn_write.weight" => return plain(format!("{p}.hc_ffn_write.weight")),
        "hc_ffn_mix.weight" => return plain(format!("{p}.hc_ffn_mix.weight")),
        "hc_moe_read.weight" => return plain(format!("{p}.hc_moe_read.weight")),
        "input_layernorm.weight" if is_gdp || pattern.as_bytes()[sub] == b'*' => return plain(format!("{p}.attn_norm.weight")),
        "post_attention_layernorm.weight" => return plain(format!("{p}.ffn_norm.weight")),
        "ffn_pre_exp_norm.weight" => return plain(format!("{p}.ffn_pre_exp_norm.weight")),
        _ => {}
    }
    // attention / GDP mixers live on the model.layers.N.self_attn.* names after rename
    if let Some(rest) = suf.strip_prefix("self_attn.") {
        if is_gdp {
            return match rest {
                "q_proj.weight" => plain(format!("{p}.attn_q.weight")),
                "k_proj.weight" => plain(format!("{p}.attn_k.weight")),
                "v_proj.weight" => plain(format!("{p}.attn_v.weight")),
                "o_proj.weight" => plain(format!("{p}.attn_output.weight")),
                "wg.weight" => plain(format!("{p}.attn_gate.weight")),
                "conv_q.weight" => Ok(Mapped::Fused { layer: blk as u64, part: "conv_q".into() }),
                "conv_k.weight" => Ok(Mapped::Fused { layer: blk as u64, part: "conv_k".into() }),
                "conv_v.weight" => Ok(Mapped::Fused { layer: blk as u64, part: "conv_v".into() }),
                "alpha.weight" => plain(format!("{p}.ssm_alpha.weight")),
                "beta.weight" => plain(format!("{p}.ssm_beta.weight")),
                "ssm_a.weight" => plain(format!("{p}.ssm_a.weight")),
                "dt_bias.bias" => plain(format!("{p}.ssm_dt.bias")),
                "norm.weight" => plain(format!("{p}.ssm_norm.weight")),
                _ => Err(format!("unrecognized NemoChonk GDP tensor {n:?}")),
            };
        }
        return match rest {
            "q_proj.weight" => plain(format!("{p}.attn_q.weight")),
            "k_proj.weight" => plain(format!("{p}.attn_k.weight")),
            "v_proj.weight" => plain(format!("{p}.attn_v.weight")),
            "o_proj.weight" => plain(format!("{p}.attn_output.weight")),
            "indexer.attn_q_b.weight" => plain(format!("{p}.indexer.attn_q_b.weight")),
            "indexer.attn_k.weight" => plain(format!("{p}.indexer.attn_k.weight")),
            "indexer.proj.weight" => plain(format!("{p}.indexer.proj.weight")),
            "indexer.q_norm.weight" => plain(format!("{p}.indexer.q_norm.weight")),
            "indexer.q_norm.bias" => plain(format!("{p}.indexer.q_norm.bias")),
            "indexer.k_norm.weight" => plain(format!("{p}.indexer.k_norm.weight")),
            "indexer.k_norm.bias" => plain(format!("{p}.indexer.k_norm.bias")),
            _ => Err(format!("unrecognized NemoChonk MQA tensor {n:?}")),
        };
    }
    // dense feed-forward (sublayer with '-')
    match suf {
        "mlp.up_proj.weight" => return plain(format!("{p}.ffn_up.weight")),
        "mlp.down_proj.weight" => return plain(format!("{p}.ffn_down.weight")),
        "mlp.gate.weight" => return plain(format!("{p}.ffn_gate_inp.weight")),
        "router_bias.bias" => return plain(format!("{p}.exp_probs_b.bias")),
        "mlp.latent_down.weight" => return plain(format!("{p}.ffn_latent_down.weight")),
        "mlp.latent_up.weight" => return plain(format!("{p}.ffn_latent_up.weight")),
        "mlp.routed_norm.weight" => return plain(format!("{p}.ffn_routed_norm.weight")),
        "mlp.shared_up.weight" => return plain(format!("{p}.ffn_up_shexp.weight")),
        "mlp.shared_down.weight" => return plain(format!("{p}.ffn_down_shexp.weight")),
        _ => {}
    }
    if let Some(rest) = suf.strip_prefix("block_sparse_moe.experts.") {
        let (index, kind) = rest
            .split_once('.')
            .ok_or_else(|| format!("malformed NemoChonk expert tensor {n:?}"))?;
        let index: usize = index.parse().map_err(|_| format!("invalid NemoChonk expert in {n:?}"))?;
        let name = match kind {
            "w1.weight" => "ffn_up_exps.weight",
            "w2.weight" => "ffn_down_exps.weight",
            _ => return Err(format!("unrecognized NemoChonk expert tensor {n:?}")),
        };
        return Ok(Mapped::Expert { name: format!("{p}.{name}"), index });
    }
    Err(format!("unrecognized NemoChonk tensor {n:?}"))
}

/// Shape-check config for the NemoChonk plan: the generic checks read
/// `intermediate_size` as the dense width; MQA/GDP shapes are exempted in `expected`.
pub(crate) fn config(cfg: &Value) -> Result<Value, String> {
    let mut out = cfg.clone();
    let pattern = cfg
        .get("hybrid_layer_pattern")
        .and_then(Value::as_str)
        .ok_or("NemoChonk config requires hybrid_layer_pattern")?;
    out["num_hidden_layers"] = (blocks(pattern)?.len() as u64).into();
    Ok(out)
}

/// llama.cpp `prepare_tensors` conv assembly for one GDP block: `cat([q, reorder(k), reorder(v)])`
/// with rows `[head][update][dim]` transposed to `[update][head][dim]`.
fn reorder_updates(data: &[u8], heads: usize, steps: usize, dim: usize, elem: usize, cols: usize) -> Result<Vec<u8>, String> {
    // One head-step row holds `dim` values times `cols` storage columns (kernel taps for
    // conv parts, input features for projections). The number of rows is read off the
    // payload so a wrong `dim` is reported by the caller, not masked here.
    if cols == 0 || dim == 0 {
        return Err("GDP convolution part has the wrong size".into());
    }
    let row_bytes = dim * cols * elem;
    if !data.len().is_multiple_of(row_bytes) {
        return Err("GDP convolution part has the wrong size".into());
    }
    let rows = data.len() / row_bytes;
    if rows != heads * steps {
        return Err("GDP convolution part has the wrong size".into());
    }
    let mut out = vec![0u8; data.len()];
    for h in 0..heads {
        for s in 0..steps {
            let src_row = h * steps + s;
            let dst_row = s * heads + h;
            let (src, dst) = (src_row * row_bytes, dst_row * row_bytes);
            out[dst..dst + row_bytes].copy_from_slice(&data[src..src + row_bytes]);
        }
    }
    Ok(out)
}

/// One GDP block's `ssm_conv1d.weight` from its three native parts (payloads already in
/// `[out, in]` safetensors order: q `[heads*kdim, K]`, k `[heads*steps*kdim, K]`, v likewise).
#[allow(clippy::too_many_arguments)]
pub(crate) fn fused_conv(
    q: &[u8],
    k: &[u8],
    v: &[u8],
    heads: usize,
    kdim: usize,
    vdim: usize,
    steps: usize,
    elem: usize,
    cols: usize,
) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(q.len() + k.len() + v.len());
    out.extend_from_slice(q);
    out.extend(reorder_updates(k, heads, steps, kdim, elem, cols).map_err(|_| format!("GDP k conv part ({} bytes, heads {heads} steps {steps} dim {kdim} cols {cols})", k.len()))?);
    out.extend(reorder_updates(v, heads, steps, vdim, elem, cols).map_err(|_| format!("GDP v conv part ({} bytes, heads {heads} steps {steps} dim {vdim} cols {cols})", v.len()))?);
    Ok(out)
}

/// llama.cpp `modify_tensors` activations, applied before the generic dense loop maps names:
/// read -> sigmoid, write -> 2*sigmoid, retention -> diag(1 - max_forget*sigmoid(-r)),
/// A_log -> -exp(A_log), and the wk/wv/w_beta row reorder on GDP blocks. Tensors stay in their
/// source dtype; only the values change.
pub(crate) fn transform(cfg: &Value, t: &mut crate::safetensors::Tensor) -> Result<(), String> {
    let name = t.name.clone();
    let elem = match t.dtype.as_str() {
        "F32" => 4,
        "F16" | "BF16" => 2,
        _ => return Ok(()),
    };
    let is_read = name.ends_with(".hc_attn_read.weight") || name.ends_with(".hc_ffn_read.weight") || name.ends_with(".hc_moe_read.weight") || name == "wide_residual_readout.read_logit.weight";
    let is_write = name.ends_with(".hc_attn_write.weight") || name.ends_with(".hc_ffn_write.weight");
    let is_mix = name.ends_with(".hc_attn_mix.weight") || name.ends_with(".hc_ffn_mix.weight");
    let is_alog = name.ends_with(".self_attn.ssm_a.weight");
    let is_gdp_proj = name.contains(".self_attn.k_proj.weight")
        || name.contains(".self_attn.v_proj.weight")
        || name.contains(".self_attn.beta.weight");
    if !(is_read || is_write || is_mix || is_alog || is_gdp_proj) {
        return Ok(());
    }
    let data = t.payload.as_slice();
    let n = data.len() / elem;
    let mut vals = Vec::with_capacity(n);
    for i in 0..n {
        vals.push(crate::gguf::to_f32(&t.dtype, &data[i * elem..(i + 1) * elem]).map_err(|e| e.to_string())?);
    }
    // The reorder needs the real GDP shape; a config without it is an error, not a silent default.
    let gdp = cfg
        .get("gdp")
        .ok_or_else(|| format!("NemoChonk tensor {name} needs the gdp section of the config"))?;
    let need_gdp = |k: &str| -> Result<usize, String> {
        gdp.get(k)
            .and_then(Value::as_u64)
            .map(|v| v as usize)
            .ok_or_else(|| format!("NemoChonk config requires gdp.{k}"))
    };
    let (gh, steps, kd, vd) = (need_gdp("n_qk_heads")?, need_gdp("num_householder")?, need_gdp("qk_head_dim")?, need_gdp("v_head_dim")?);
    if is_gdp_proj {
        // GDP blocks only: the pattern's M sublayers. MQA k/v keep their order.
        let pattern = cfg.get("hybrid_layer_pattern").and_then(Value::as_str).unwrap_or("");
        let sub: Option<usize> = name
            .strip_prefix("model.layers.")
            .and_then(|r| r.split('.').next())
            .and_then(|s| s.parse().ok());
        let gdp_here = sub.is_some_and(|s| pattern.as_bytes().get(s).copied() == Some(b'M'));
        if !gdp_here {
            return Ok(());
        }
        let dim = if name.contains(".v_proj.") { vd } else if name.contains(".beta.") { 1 } else { kd };
        let cols = t.shape.get(1).copied().unwrap_or(0) as usize;
        let reordered = reorder_updates(data, gh, steps, dim, elem, cols)
            .map_err(|_| format!("reorder of {name} ({}x{} rows, dim {dim}) failed", t.shape.first().copied().unwrap_or(0), cols))?;
        t.payload = crate::safetensors::Payload::Owned(std::sync::Arc::new(reordered), 0..data.len());
        return Ok(());
    }
    let max_forget = cfg
        .get("residual")
        .and_then(|r| r.get("wide_residual"))
        .and_then(|w| w.get("retention"))
        .and_then(|r| r.get("max_forget"))
        .and_then(Value::as_f64)
        .unwrap_or(0.1) as f32;
    let mut out = Vec::with_capacity(if is_mix && t.shape == [3] { 9 * elem } else { data.len() });
    if is_mix && t.shape == [3] {
        // retention logits are [3]; GGUF mix is the full 3x3 diagonal matrix
        for (i, v) in vals.iter().enumerate() {
            for j in 0..3 {
                let nv = if i == j { 1.0 - max_forget * (1.0 / (1.0 + v.exp())) } else { 0.0 };
                crate::gguf::append_converted(&mut out, &t.dtype, nv).map_err(|e| e.to_string())?;
            }
        }
        t.payload = crate::safetensors::Payload::Owned(std::sync::Arc::new(out), 0..9 * elem);
        t.shape = vec![3, 3];
        return Ok(());
    }
    for (i, v) in vals.iter().enumerate() {
        let nv = if is_read {
            1.0 / (1.0 + (-v).exp())
        } else if is_write {
            2.0 / (1.0 + (-v).exp())
        } else if is_alog {
            -v.exp()
        } else if is_mix {
            // diagonal retention matrix (storage is the full 3x3; off-diagonals stay 0)
            let (idx, _) = (i / 3, i % 3);
            if idx == i % 3 {
                // 1 - max_forget * sigmoid(-v)
                1.0 - max_forget / (1.0 + v.exp())
            } else {
                0.0
            }
        } else {
            *v
        };
        crate::gguf::append_converted(&mut out, &t.dtype, nv).map_err(|e| e.to_string())?;
    }
    t.payload = crate::safetensors::Payload::Owned(std::sync::Arc::new(out), 0..data.len());
    Ok(())
}

/// Split for `prepare_checkpoint`: the experts' packed MXFP4 tensors (U8 codes + E8M0
/// `weight_scale` bytes) become `PackedData::Mxfp4` groups named like the dense expert
/// stacks; every other tensor stays dense for the generic loop (FP8 dense weights are
/// handled there). Plain bf16 experts (tiny fixtures) stay dense.
pub(crate) fn split(
    all: Vec<crate::safetensors::Tensor>,
    _plan: &Plan,
    map: &dyn Fn(&str) -> Result<Option<String>, String>,
) -> Result<(Vec<crate::safetensors::Tensor>, Vec<crate::convert::PackedGroup>), String> {
    let mut scales: std::collections::HashMap<String, crate::safetensors::Tensor> = Default::default();
    let mut dense = Vec::new();
    let mut packed = Vec::new();
    let mut rest = Vec::new();
    for t in all {
        if t.name.ends_with(".weight_scale") {
            let base = t.name.strip_suffix(".weight_scale").unwrap().to_owned();
            scales.insert(base, t);
        } else {
            rest.push(t);
        }
    }
    for t in rest {
        let is_expert = t.name.contains(".block_sparse_moe.experts.");
        let base = t.name.strip_suffix(".weight").unwrap_or(&t.name).to_owned();
        match scales.remove(&base) {
            Some(s) if is_expert && t.dtype == "U8" => {
                if t.shape.len() != 2 {
                    return Err(format!("{} must be a rank-2 U8 tensor, found {:?} {}", t.name, t.shape, t.dtype));
                }
                let (rows, cols) = (t.shape[0] as usize, t.shape[1] as usize * 2);
                let m = crate::dequant::Mxfp4::new(t.payload.clone(), s.payload.clone(), rows, cols)
                    .map_err(|e| format!("{}: {e}", t.name))?;
                let mapped = map(&t.name)?.ok_or_else(|| format!("packed tensor {:?} maps to a skipped tensor", t.name))?;
                packed.push((mapped, crate::packed_quant::PackedData::Mxfp4(m), vec![rows as u64, cols as u64], t.payload));
            }
            Some(s) => {
                // FP8 dense scale (or plain expert scale): put both back for the generic path.
                dense.push(t);
                dense.push(s);
            }
            None => dense.push(t),
        }
    }
    Ok((dense, packed))
}



#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reorder_transposes_head_and_update() {
        // heads=2, steps=3, dim=1, cols=1, elem=1: bytes are row markers 0..5
        let data: Vec<u8> = (0..6u8).collect();
        let out = reorder_updates(&data, 2, 3, 1, 1, 1).unwrap();
        // src [h0s0,h0s1,h0s2,h1s0,h1s1,h1s2] -> dst [s0h0,s0h1,s1h0,s1h1,s2h0,s2h1]
        assert_eq!(out, vec![0, 3, 1, 4, 2, 5]);
    }

    #[test]
    fn blocks_split_pattern() {
        assert_eq!(blocks("M-ME*E").unwrap(), vec!["M-", "ME", "*E"]);
        assert_eq!(blocks("M*").unwrap(), vec!["M", "*"]);
        assert!(blocks("MX").is_err());
    }

    #[test]
    fn block_ids_repeat_per_char() {
        assert_eq!(block_ids("M-ME*E").unwrap(), vec![0, 0, 1, 1, 2, 2]);
        assert_eq!(block_ids("M*").unwrap(), vec![0, 1]);
    }

    #[test]
    fn transform_mix_diagonal() {
        // retention logits r=[0,0,0] -> diag = 1 - 0.1*sigmoid(0) = 0.95
        let mut t = crate::safetensors::Tensor {
            name: "model.layers.0.hc_attn_mix.weight".into(),
            dtype: "F32".into(),
            shape: vec![3],
            payload: crate::safetensors::Payload::Owned(std::sync::Arc::new(vec![0u8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]), 0..12),
        };
        let cfg = serde_json::json!({"hybrid_layer_pattern": "M-", "gdp": {"n_qk_heads": 24, "num_householder": 3, "qk_head_dim": 128, "v_head_dim": 64}, "residual": {"wide_residual": {"retention": {"max_forget": 0.1}}}});
        transform(&cfg, &mut t).unwrap();
        assert_eq!(t.shape, vec![3, 3]);
        let bytes = t.payload.as_slice();
        let vals: Vec<f32> = (0..9).map(|i| f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap())).collect();
        assert!((vals[0] - 0.95).abs() < 1e-6 && (vals[4] - 0.95).abs() < 1e-6 && (vals[8] - 0.95).abs() < 1e-6);
        assert_eq!(vals[1], 0.0);
    }

    /// llama.cpp `modify_tensors` reorders w_beta like wk/wv: [head][step] -> [step][head]
    /// (conversion/nemochonk.py:162-163). Fails while the converter leaves beta alone.
    #[test]
    fn transform_reorders_beta_like_k_and_v() {
        // heads=2, steps=3, dim 1 (one value per head-step), cols=hidden=4: marker = h*10+s
        let mut payload = Vec::new();
        for h in 0..2u8 {
            for s in 0..3u8 {
                payload.extend_from_slice(&[(h * 10 + s) as f32, 0.0, 0.0, 0.0].map(f32::to_le_bytes).concat());
            }
        }
        let mut t = crate::safetensors::Tensor {
            name: "model.layers.0.self_attn.beta.weight".into(),
            dtype: "F32".into(),
            shape: vec![6, 4],
            payload: crate::safetensors::Payload::Owned(std::sync::Arc::new(payload), 0..96),
        };
        let cfg = serde_json::json!({"hybrid_layer_pattern": "M-", "gdp": {"n_qk_heads": 2, "num_householder": 3, "qk_head_dim": 128, "v_head_dim": 64}});
        transform(&cfg, &mut t).unwrap();
        let bytes = t.payload.as_slice();
        let got: Vec<f32> = (0..6).map(|i| f32::from_le_bytes(bytes[i * 16..i * 16 + 4].try_into().unwrap())).collect();
        // destination row [step][head]: s0h0, s0h1, s1h0, s1h1, s2h0, s2h1 -> markers 0, 10, 1, 11, 2, 12
        assert_eq!(got, vec![0.0, 10.0, 1.0, 11.0, 2.0, 12.0]);
    }

    /// Without a gdp section the converter must refuse, not silently use 24/3/128/64.
    #[test]
    fn transform_without_gdp_config_is_an_error() {
        let mut t = crate::safetensors::Tensor {
            name: "model.layers.0.self_attn.k_proj.weight".into(),
            dtype: "F32".into(),
            // sized so the old (24, 3, 128) defaults would have accepted it
            shape: vec![24 * 3 * 128, 2],
            payload: crate::safetensors::Payload::Owned(std::sync::Arc::new(vec![0u8; 24 * 3 * 128 * 2 * 4]), 0..24 * 3 * 128 * 2 * 4),
        };
        let err = transform(&serde_json::json!({"hybrid_layer_pattern": "M-"}), &mut t);
        assert!(err.is_err(), "expected an error without gdp config, got {err:?}");
    }

    #[test]
    fn transform_read_sigmoid_moe_read() {
        let mut t = crate::safetensors::Tensor {
            name: "model.layers.1.hc_moe_read.weight".into(),
            dtype: "F32".into(),
            shape: vec![3],
            payload: crate::safetensors::Payload::Owned(std::sync::Arc::new(vec![0u8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]), 0..12),
        };
        let cfg = serde_json::json!({"hybrid_layer_pattern": "M-", "gdp": {"n_qk_heads": 24, "num_householder": 3, "qk_head_dim": 128, "v_head_dim": 64}});
        transform(&cfg, &mut t).unwrap();
        let bytes = t.payload.as_slice();
        let v0 = f32::from_le_bytes(bytes[0..4].try_into().unwrap());
        assert!((v0 - 0.5).abs() < 1e-6);
    }
}
