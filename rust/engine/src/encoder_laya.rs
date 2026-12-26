//! LAYA (arch `modern-bert` with a decision head): the ModernBERT encoder plus a transformer
//! decision head, as in llama.cpp `llama_model_modern_bert::graph` with `decision` set.
//!
//! The encoder blocks run exactly as the independent ModernBERT encoder does (biased fused
//! QKV, rotary with a local/global split, gated GELU-tanh MLP, `output_norm`). The decision
//! head then adds the token-type row of the question type to every token and runs plain
//! pre-norm transformer blocks with biases and full attention without rotary, then the scorer
//! (`cls.norm`, `cls.weight` + bias, GELU-erf, `cls.output`). One score per question type is
//! produced; the caller reads the column of the question type at each `[MASK]` marker.
//! This mirrors `build_decision_head` in llama.cpp.
use crate::compute::{Linear, Tensor};
use crate::server::decision::headblock::{HeadBlock, Scorer};
use fllm_gguf_probe::MappedGguf;
use serde_json::Value;

#[derive(Clone)]
struct Norm {
    weight: Vec<f32>,
    bias: Vec<f32>,
    eps: f32,
}

impl Norm {
    fn apply(&self, x: &mut [f32]) {
        crate::rust_decoder::layer_norm(x, &self.weight, Some(&self.bias), self.eps);
    }
}

fn load_norm(model: &MappedGguf, base: &str, hidden: usize, eps: f32) -> Result<Norm, String> {
    let weight = Tensor::load(model, &format!("{base}.weight"))?;
    if weight.data.len() != hidden {
        return Err(format!("invalid {base} dimensions"));
    }
    let bias = if model.index().tensors.iter().any(|t| t.name == format!("{base}.bias")) {
        let b = Tensor::load(model, &format!("{base}.bias"))?;
        if b.data.len() != hidden {
            return Err(format!("invalid {base} bias dimensions"));
        }
        b.data
    } else {
        vec![0.0; hidden]
    };
    Ok(Norm { weight: weight.data, bias, eps })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GegluKind {
    /// `gelu_erf(first) * second` (llama.cpp default and `gelu` metadata).
    Erf,
    /// `gelu_tanh(first) * second` (`gelu_pytorch_tanh` and friends).
    Tanh,
    /// `silu(first) * second` (`silu` metadata gives SwiGLU).
    Swiglu,
}

struct ModernLayer {
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    attn_norm: Option<Norm>,
    up: Linear,
    gate: Linear,
    down: Linear,
    ffn_norm: Norm,
    global: bool,
    /// KV heads of this layer (`attention.head_count_kv`, defaulting to `heads`).
    kv_heads: usize,
}

/// The LAYA encoder and its decision head.
pub struct LayaModel {
    token: Tensor,
    embedding_norm: Norm,
    output_norm: Norm,
    layers: Vec<ModernLayer>,
    head_blocks: Vec<HeadBlock>,
    scorer: Scorer,
    token_types: Vec<f32>,
    pub hidden: usize,
    pub heads: usize,
    pub outputs: usize,
    rope_global: Vec<f32>,
    rope_local: Vec<f32>,
    rope_dims: usize,
    sliding_half: usize,
    /// Encoder FFN activation (GEGLU variant selected from `hidden_activation`).
    geglu: crate::encoder_laya::GegluKind,
    /// Model context length (`modern-bert.context_length`): the rotary table size.
    pub context_len: usize,
    /// The process decision pool: every kernel below reads
    /// `rayon::current_num_threads()`, so the encode and the head run installed on
    /// it and honour `--threads` like the decoder passes do.
    pool: std::sync::Arc<rayon::ThreadPool>,
}


fn rope_table(rows: usize, dim: usize, theta: f32) -> Vec<f32> {
    let mut table = vec![0.0f32; rows * dim];
    for p in 0..rows {
        for i in 0..dim / 2 {
            let freq = 1.0 / theta.powf(2.0 * i as f32 / dim as f32);
            let angle = p as f32 * freq;
            table[p * dim + i] = angle.cos();
            table[p * dim + dim / 2 + i] = angle.sin();
        }
    }
    table
}

fn apply_rope(x: &mut [f32], positions: &[usize], heads: usize, dim: usize, table: &[f32]) {
    for (r, &pos) in positions.iter().enumerate() {
        for h in 0..heads {
            let base = (r * heads + h) * dim;
            for i in 0..dim / 2 {
                // NeoX pairs (halves), as llama.cpp rotary for modern-bert.
                let (a, b) = (x[base + i], x[base + i + dim / 2]);
                let (c, s) = (table[pos * dim + i], table[pos * dim + dim / 2 + i]);
                x[base + i] = a * c - b * s;
                x[base + i + dim / 2] = b * c + a * s;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn modern_attention(q: &[f32], k: &[f32], v: &[f32], positions: &[usize], hidden: usize, heads: usize, kv_heads: usize, global: bool, sliding_half: usize) -> Vec<f32> {
    use rayon::prelude::*;
    // Inside the pool install the rows are already shared between its workers:
    // a nested collector would only contend with them.
    let count = positions.len();
    let dim = hidden / heads.max(1);
    let kdim = hidden / heads.max(1);
    let scale = 1.0 / (dim as f32).sqrt();
    let group = (heads / kv_heads.max(1)).max(1);
    (0..count)
        .into_par_iter()
        .map(|i| crate::cpu_spin::serial(|| {
            let mut row = vec![0.0f32; hidden];
            for h in 0..heads {
                let kh = (h / group).min(kv_heads.saturating_sub(1));
                let base = h * dim;
                let kbase = kh * kdim;
                let out = &mut row[base..base + dim];
                // Visible range: global layers see all keys; local layers see the symmetric
                // window (positions are 0..count here, so the range is contiguous).
                let (lo, hi) = if global {
                    (0, count)
                } else {
                    (positions[i].saturating_sub(sliding_half), (positions[i] + sliding_half + 1).min(count))
                };
                // Online softmax in one pass (no score vector).
                let mut m = f32::NEG_INFINITY;
                let mut sum = 0.0f32;
                let mut acc = vec![0.0f32; dim];
                for j in lo..hi {
                    let score = crate::compute::dot(&q[i * hidden + base..i * hidden + base + dim], &k[j * kv_heads * kdim + kbase..j * kv_heads * kdim + kbase + kdim]) * scale;
                    if score > m {
                        let rescale = if m == f32::NEG_INFINITY { 0.0 } else { (m - score).exp() };
                        for a in &mut acc {
                            *a *= rescale;
                        }
                        sum *= rescale;
                        m = score;
                    }
                    let w = (score - m).exp();
                    sum += w;
                    let source = &v[j * kv_heads * kdim + kbase..j * kv_heads * kdim + kbase + kdim];
                    for d in 0..dim {
                        acc[d] += w * source[d];
                    }
                }
                if sum > 0.0 {
                    for d in 0..dim {
                        out[d] = acc[d] / sum;
                    }
                }
            }
            row
        }))
        .collect::<Vec<_>>()
        .concat()
}

impl LayaModel {
    pub fn load(model: &MappedGguf) -> Result<Self, String> {
        let meta = &model.index().metadata;
        let arch = meta.get("general.architecture").and_then(Value::as_str).unwrap_or_default();
        if arch != "modern-bert" {
            return Err("LAYA requires the modern-bert architecture".into());
        }
        let integer = |key: &str| -> Result<usize, String> {
            meta.get(&format!("modern-bert.{key}")).and_then(Value::as_u64).and_then(|n| usize::try_from(n).ok()).filter(|&n| n > 0).ok_or_else(|| format!("invalid/missing modern-bert.{key}"))
        };
        let hidden = integer("embedding_length")?;
        let context = integer("context_length")?;
        let heads = integer("attention.head_count")?;
        let epsilon = meta.get("modern-bert.attention.layer_norm_epsilon").and_then(Value::as_f64).unwrap_or(1e-5) as f32;
        let eps = epsilon;
        let decision_layers = meta.get("modern-bert.decision.block_count").and_then(Value::as_u64).unwrap_or(0) as usize;
        let total_layers = integer("block_count")?;
        if decision_layers == 0 || decision_layers >= total_layers {
            return Err("invalid LAYA decision block count".into());
        }
        let encoder_layers = total_layers - decision_layers;
        // Per-layer KV head counts (`attention.head_count_kv`, scalar or one per layer;
        // zeros mean no attention layer). llama.cpp defaults to the query head count.
        let kv_of = |layer: usize| -> usize {
            match meta.get("modern-bert.attention.head_count_kv") {
                Some(Value::Array(values)) if values.len() == total_layers => values.get(layer).and_then(Value::as_u64).map(|n| n as usize).filter(|&n| n > 0).unwrap_or(heads),
                Some(v) => v.as_u64().map(|n| n as usize).filter(|&n| n > 0).unwrap_or(heads),
                None => heads,
            }
        };
        let token = Tensor::load(model, "token_embd.weight")?;
        if token.data.len() % hidden != 0 {
            return Err("invalid token embeddings".into());
        }
        let embedding_norm = load_norm(model, "token_embd_norm", hidden, eps)?;
        let output_norm = load_norm(model, "output_norm", hidden, eps)?;
        let pattern = meta.get("modern-bert.attention.sliding_window_pattern").and_then(Value::as_u64).unwrap_or(3) as usize;
        let window = meta.get("modern-bert.attention.sliding_window").and_then(Value::as_u64).unwrap_or(128) as usize;
        let mut layers = Vec::new();
        for i in 0..encoder_layers {
            let p = format!("blk.{i}");
            let global = pattern == 0 || i % pattern == 0;
            let up_info = model.index().tensors.iter().find(|t| t.name == format!("{p}.ffn_up.weight")).ok_or_else(|| format!("missing {p}.ffn_up.weight"))?;
            let up_rows = up_info.dimensions.get(1).copied().unwrap_or(0) as usize;
            if up_rows == 0 || up_rows % 2 != 0 {
                return Err(format!("invalid {p}.ffn_up.weight dimensions"));
            }
            let half = up_rows / 2;
            let kv_heads = kv_of(i);
            let head_dim = hidden / heads.max(1);
            let kv_rows = kv_heads * head_dim;
            layers.push(ModernLayer {
                q: Linear::load_rows(model, &format!("{p}.attn_qkv.weight"), None, 0, hidden, hidden)?.fast(),
                k: Linear::load_rows(model, &format!("{p}.attn_qkv.weight"), None, hidden, kv_rows, hidden)?.fast(),
                v: Linear::load_rows(model, &format!("{p}.attn_qkv.weight"), None, hidden + kv_rows, kv_rows, hidden)?.fast(),
                out: Linear::load(model, &format!("{p}.attn_output"), hidden, hidden)?.fast(),
                attn_norm: if model.index().tensors.iter().any(|t| t.name == format!("{p}.attn_norm.weight")) {
                    Some(load_norm(model, &format!("{p}.attn_norm"), hidden, eps)?)
                } else {
                    None
                },
                up: Linear::load_rows(model, &format!("{p}.ffn_up.weight"), None, 0, half, hidden)?.fast(),
                gate: Linear::load_rows(model, &format!("{p}.ffn_up.weight"), None, half, half, hidden)?.fast(),
                down: Linear::load(model, &format!("{p}.ffn_down"), hidden, half)?.fast(),
                ffn_norm: load_norm(model, &format!("{p}.ffn_norm"), hidden, eps)?,
                global,
                kv_heads,
            });
        }
        let mut head_blocks = Vec::new();
        for k in 0..decision_layers {
            let layer = encoder_layers + k;
            let p = format!("blk.{layer}");
            let info = model.index().tensors.iter().find(|t| t.name == format!("{p}.ffn_up.weight")).ok_or_else(|| format!("missing {p}.ffn_up.weight"))?;
            let ff = info.dimensions.get(1).copied().unwrap_or(0) as usize;
            head_blocks.push(HeadBlock::load(model, layer, hidden, ff, heads, kv_of(layer), eps)?);
        }
        let scorer = Scorer::load(model, hidden, eps)?;
        let outputs = scorer.outputs;
        let token_types = if model.index().tensors.iter().any(|t| t.name == "token_types.weight") {
            let t = Tensor::load(model, "token_types.weight")?;
            t.data
        } else {
            Vec::new()
        };
        let head_dim = hidden / heads.max(1);
        let geglu = match meta.get("modern-bert.hidden_activation").and_then(Value::as_str) {
            Some("gelu_pytorch_tanh" | "gelu_new" | "gelu_fast" | "gelu_accurate" | "gelu_python_tanh" | "geglu") => GegluKind::Tanh,
            Some("silu" | "swish" | "swiglu") => GegluKind::Swiglu,
            _ => GegluKind::Erf,
        };
        let theta_global = meta.get("modern-bert.rope.freq_base").and_then(Value::as_f64).unwrap_or(160_000.0) as f32;
        let theta_local = meta.get("modern-bert.rope.freq_base_swa").and_then(Value::as_f64).unwrap_or(10_000.0) as f32;
        Ok(Self {
            token,
            embedding_norm,
            output_norm,
            layers,
            head_blocks,
            scorer,
            token_types,
            hidden,
            heads,
            outputs,
            rope_global: rope_table(context.max(1), head_dim, theta_global),
            rope_local: rope_table(context.max(1), head_dim, theta_local),
            rope_dims: head_dim,
            sliding_half: window / 2,
            geglu,
            context_len: context,
            pool: crate::cpu_threads::decision_pool()?,
        })
    }

    fn encoder_ffn_act(&self, first: f32, second: f32) -> f32 {
        // llama.cpp build_ffn GEGLU: gelu(first) * second, with the activation from hidden_activation.
        match self.geglu {
            GegluKind::Erf => crate::rust_decoder::gelu_erf_pub(first) * second,
            GegluKind::Tanh => crate::rust_decoder::gelu_tanh_pub(first) * second,
            GegluKind::Swiglu => first / (1.0 + (-first).exp()) * second,
        }
    }

    /// Encoder hidden states (after `output_norm`), one row per token.
    pub fn encode(&self, input: &[u32]) -> Result<Vec<f32>, String> {
        self.encode_scoped(input, &std::iter::repeat_n(0, input.len()).collect::<Vec<_>>())
    }

    /// Encoder hidden states of several prompts packed into one row list.
    ///
    /// `scopes[i]` is the packed-prompt index of row `i`; a row attends only to
    /// rows of its own prompt (plus the sliding window within it, by position
    /// inside the prompt). Rotary positions restart per prompt. The per-prompt
    /// rows of the result equal `encode` of each prompt alone: the blocked
    /// attention visits keys in one fixed order in both forms.
    pub fn encode_scoped(&self, input: &[u32], scopes: &[usize]) -> Result<Vec<f32>, String> {
        self.pool.install(|| self.encode_scoped_pooled(input, scopes))
    }

    fn encode_scoped_pooled(&self, input: &[u32], scopes: &[usize]) -> Result<Vec<f32>, String> {
        let prof = std::env::var_os("FLLM_LAYA_PROFILE").is_some_and(|v| !v.is_empty() && v != "0");
        let t_start = std::time::Instant::now();
        let hidden = self.hidden;
        let head_dim = self.rope_dims;
        let rows = input.len();
        if scopes.len() != rows {
            return Err("LAYA packed scopes do not match the tokens".into());
        }
        let mut x = Vec::with_capacity(rows * hidden);
        for &id in input {
            let base = id as usize * hidden;
            if base + hidden > self.token.data.len() {
                return Err("encoder token id outside the vocabulary".into());
            }
            x.extend_from_slice(&self.token.data[base..base + hidden]);
        }
        self.embedding_norm.apply(&mut x);
        // Local positions (restart per prompt) for rotary and the sliding window.
        let mut positions = vec![0usize; rows];
        for r in 0..rows {
            if r == 0 || scopes[r] != scopes[r - 1] {
                positions[r] = 0;
            } else {
                positions[r] = positions[r - 1] + 1;
            }
        }
        for layer in &self.layers {
            let mut h = x.clone();
            self.attn_input_norm(layer, &mut h);
            let mut q = layer.q.forward(&h)?;
            let mut k = layer.k.forward(&h)?;
            let v = layer.v.forward(&h)?;
            let table = if layer.global { &self.rope_global } else { &self.rope_local };
            apply_rope(&mut q, &positions, self.heads, head_dim, table);
            apply_rope(&mut k, &positions, layer.kv_heads, head_dim, table);
            let a = crate::decision_attn::blocked_scoped_attention(&q, &k, &v, &positions, scopes, hidden, self.heads, layer.kv_heads, layer.global, self.sliding_half)
                .unwrap_or_else(|| modern_attention(&q, &k, &v, &positions, hidden, self.heads, layer.kv_heads, layer.global, self.sliding_half));
            crate::compute::add(&mut x, &layer.out.forward(&a)?);
            let mut m = x.clone();
            layer.ffn_norm.apply(&mut m);
            let up = layer.up.forward(&m)?;
            let gate = layer.gate.forward(&m)?;
            let mut f = Vec::with_capacity(up.len());
            for (u, g) in up.iter().zip(gate.iter()) {
                f.push(self.encoder_ffn_act(*u, *g));
            }
            crate::compute::add(&mut x, &layer.down.forward(&f)?);
            crate::encoder::apply_act_dtype(&mut x);
        }
        let mut out = x;
        self.output_norm.apply(&mut out);
        if prof {
            eprintln!("LAYA_PROFILE_ENCODE rows={rows} total_ms={:.3}", t_start.elapsed().as_secs_f64() * 1e3);
        }
        Ok(out)
    }

    fn attn_input_norm(&self, layer: &ModernLayer, h: &mut [f32]) {
        // Pre-norm attention (layer 0 has no attn_norm: identity).
        if let Some(norm) = &layer.attn_norm {
            norm.apply(h);
        }
    }

    /// Decision scores: run the head for question type `column` and read every row.
    /// Runs on the process decision pool, so the thread choice holds here too.
    pub fn decision_scores(&self, encoder_hidden: &[f32], column: usize) -> Result<Vec<f32>, String> {
        self.pool.install(|| self.decision_scores_pooled(encoder_hidden, column))
    }

    fn decision_scores_pooled(&self, encoder_hidden: &[f32], column: usize) -> Result<Vec<f32>, String> {
        // FLLM_LAYA_PROFILE=1: stage times for the speed work (stderr, off by default).
        let prof = std::env::var_os("FLLM_LAYA_PROFILE").is_some_and(|v| !v.is_empty() && v != "0");
        let t0 = std::time::Instant::now();
        let rows = encoder_hidden.len() / self.hidden;
        let mut x = encoder_hidden.to_vec();
        if !self.token_types.is_empty() {
            let n_types = self.token_types.len() / self.hidden;
            if column >= n_types {
                return Err("decision question type outside the token-type table".into());
            }
            let row = &self.token_types[column * self.hidden..(column + 1) * self.hidden];
            for r in 0..rows {
                for d in 0..self.hidden {
                    x[r * self.hidden + d] += row[d];
                }
            }
        }
        for block in &self.head_blocks {
            x = block.forward(&x)?;
        }
        let scored = self.scorer.forward(&x)?;
        if prof {
            eprintln!("LAYA_PROFILE rows={rows} head_ms={:.3} total_ms={:.3}", t0.elapsed().as_secs_f64() * 1e3, t0.elapsed().as_secs_f64() * 1e3);
        }
        Ok(scored)
    }
}

impl std::fmt::Debug for LayaModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "LayaModel(hidden={}, layers={})", self.hidden, self.layers.len())
    }
}
