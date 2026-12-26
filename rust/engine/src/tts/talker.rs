//! Talker and code-predictor weights, and their forward passes.
//!
//! Both stacks are plain pre-norm decoder transformers with RMSNorm (with
//! per-head q/k norms in the talker), SwiGLU MLPs and RoPE. The talker's
//! RoPE is plain (non-multimodal) for text-only prompts: the reference
//! M-RoPE expands one position grid to three equal grids, so the rotation
//! is pair i by `pos * theta^(-2i/head_dim)` in rotate-half layout.
//!
//! Matrix products run on the engine's own packed CPU kernels, the same
//! ones the text decoder uses: F32 (kind 0), BF16 (kind 30) and Q8_0
//! (kind 8) weights, in parallel over output rows with a pool of
//! `--threads` workers. The precision is chosen once at load (the serve
//! `--quant` option; the default keeps the checkpoint's precision). The
//! kernels quantize or round the activations exactly as the text decoder
//! does, so the numerics match the engine's other models.
//!
//! KV caches are flat host buffers, one `[layers][heads..]` block per
//! stack, appended position by position.
//!
//! Cost per generated frame (0.6B checkpoint: hidden 1024, intermediate
//! 3072, 28 talker layers, 5 predictor layers, 16 code groups, 12.5
//! frames/s): one talker layer reads about 12.6M parameters (q/k/v/o +
//! gate/up/down), so the talker reads about 350M per frame; the predictor
//! runs 15 steps of its 5 layers plus 15 lm heads (2048x1024 each), about
//! 950M parameters per frame. In FP32 that is about 5.2 GB read per
//! frame, in BF16 about 2.6 GB, in Q8_0 about 1.3 GB. At 12.5 frames/s
//! even Q8_0 needs about 16 GB/s of sustained weight bandwidth, which is
//! why the kernels above run in parallel and the attention, RoPE and
//! elementwise parts keep no per-call allocations.

use super::config::{PredictorConfig, SampleSettings, TalkerConfig};
use fllm_checkpoint::{quantize_row, QType};
use std::collections::HashMap;
use std::sync::Arc;

pub type TensorMap = HashMap<String, Vec<f32>>;

/// Weight precision of the talker stacks, chosen at load.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinKind {
    /// Full precision (weights converted to FP32; the checkpoints
    /// store BF16, so BF16 storage below keeps the same weights).
    F32,
    /// BF16 storage (kind 30 in the engine kernels), half the bytes.
    Bf16,
    /// Q8_0 storage (kind 8), a quarter of the FP32 bytes.
    Q8,
}

impl LinKind {
    pub fn kernel_id(self) -> u32 {
        match self {
            LinKind::F32 => 0,
            LinKind::Bf16 => 30,
            LinKind::Q8 => 8,
        }
    }
    /// Bytes read per parameter.
    pub fn bytes_per_param(self) -> f64 {
        match self {
            LinKind::F32 => 4.0,
            LinKind::Bf16 => 2.0,
            LinKind::Q8 => 34.0 / 32.0,
        }
    }
    pub fn parse(name: &str) -> Option<Self> {
        Some(match name.to_ascii_lowercase().as_str() {
            "f32" | "preserve" | "fp32" => LinKind::F32,
            "bf16" | "bfloat16" => LinKind::Bf16,
            "q8_0" | "q8" | "int8" => LinKind::Q8,
            _ => return None,
        })
    }

    /// (talker, predictor) precisions for a `--tts-quant` value. The
    /// `q8_0` profile quantizes only the predictor (its weights are
    /// re-read 17 times per frame, the dominant traffic); measured on
    /// the 23-sentence set it keeps the BF16 word error rate (3.25 %)
    /// while the all-Q8_0 profile costs 5.42 %.
    pub fn kinds_for(self) -> (Self, Self) {
        match self {
            LinKind::Q8 => (LinKind::Bf16, LinKind::Q8),
            other => (other, other),
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            LinKind::F32 => "f32",
            LinKind::Bf16 => "bf16",
            LinKind::Q8 => "q8_0",
        }
    }
}

fn need<'a>(t: &'a TensorMap, name: &str) -> Result<&'a [f32], String> {
    t.get(name).map(|v| v.as_slice()).ok_or_else(|| format!("checkpoint is missing tensor {name:?}"))
}

/// One projection layer's weights in the chosen precision, packed once at
/// load. `weights` are the raw kernel bytes: FP32 rows, BF16 rows, or Q8_0
/// blocks of 32 values (2-byte scale + 32 int8 codes).
#[derive(Clone)]
pub struct Lin {
    pub weights: Vec<u8>,
    pub kind: LinKind,
    pub bias: Option<Vec<f32>>,
    pub out: usize,
    pub inp: usize,
}

impl Lin {
    fn pack(w: &[f32], _out: usize, inp: usize, kind: LinKind) -> Vec<u8> {
        match kind {
            LinKind::F32 => {
                let mut bytes = Vec::with_capacity(w.len() * 4);
                for v in w {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
                bytes
            }
            LinKind::Bf16 => {
                let mut bytes = Vec::with_capacity(w.len() * 2);
                for &v in w {
                    bytes.extend_from_slice(&half::bf16::from_f32(v).to_bits().to_le_bytes());
                }
                bytes
            }
            LinKind::Q8 => {
                let mut bytes = Vec::with_capacity(w.len() / 32 * 34);
                let mut row = vec![0u8; inp / 32 * 34];
                for r in w.chunks_exact(inp) {
                    row.clear();
                    quantize_row(QType::Q8_0, r, &mut row);
                    bytes.extend_from_slice(&row);
                }
                bytes
            }
        }
    }

    fn new(t: &TensorMap, name: &str, out: usize, inp: usize, kind: LinKind) -> Result<Self, String> {
        let w = need(t, name)?;
        if w.len() != out * inp {
            return Err(format!("tensor {name:?} has {} values, expected {out}x{inp}", w.len()));
        }
        Ok(Self { weights: Self::pack(w, out, inp, kind), kind, bias: None, out, inp })
    }
    fn with_bias(t: &TensorMap, name: &str, out: usize, inp: usize, kind: LinKind) -> Result<Self, String> {
        let bias = need(t, &format!("{}.bias", name.trim_end_matches(".weight")))?;
        Ok(Self { weights: Self::pack(need(t, name)?, out, inp, kind), kind, bias: Some(bias.to_vec()), out, inp })
    }

    /// y = x @ W^T (+ bias) for `rows` input rows of width `inp`, written
    /// into `y` (exactly rows*out values). Runs on the engine's packed
    /// kernels in parallel over output rows; returns false when the host
    /// has no kernel for the kind (the caller then uses the portable path).
    pub fn apply_into(&self, x: &[f32], rows: usize, y: &mut Vec<f32>) -> bool {
        let got = match self.kind {
            LinKind::Q8 => crate::cpu_kernels::q8_linear(&self.weights, x, self.out, self.inp, self.bias.as_deref()),
            _ => crate::cpu_float::linear(&self.weights, self.kind.kernel_id(), x, self.out, self.inp, self.bias.as_deref()),
        };
        match got {
            Some(v) => {
                // Swap, not copy: the kernel's buffer becomes the
                // caller's (the old buffer returns to the allocator).
                *y = v;
                true
            }
            None => {
                self.apply_portable(x, rows, y);
                true
            }
        }
    }

    /// Portable fallback (machines without the packed kernels): dequantize
    /// each row and dot in FP32. Slow but correct everywhere.
    fn apply_portable(&self, x: &[f32], rows: usize, y: &mut Vec<f32>) {
        y.clear();
        y.resize(rows * self.out, 0.0);
        let decode = |row: usize, dst: &mut [f32]| match self.kind {
            LinKind::F32 => {
                let base = row * self.inp * 4;
                for (j, d) in dst.iter_mut().enumerate() {
                    *d = f32::from_le_bytes([self.weights[base + j * 4], self.weights[base + j * 4 + 1], self.weights[base + j * 4 + 2], self.weights[base + j * 4 + 3]]);
                }
            }
            LinKind::Bf16 => {
                let base = row * self.inp * 2;
                for (j, d) in dst.iter_mut().enumerate() {
                    *d = half::bf16::from_bits(u16::from_le_bytes([self.weights[base + j * 2], self.weights[base + j * 2 + 1]])).to_f32();
                }
            }
            LinKind::Q8 => {
                let rb = self.inp / 32 * 34;
                let base = row * rb;
                for (j, d) in dst.iter_mut().enumerate() {
                    let blk = base + (j / 32) * 34;
                    let scale = half::f16::from_le_bytes([self.weights[blk], self.weights[blk + 1]]).to_f32();
                    *d = scale * self.weights[blk + 2 + j % 32] as i8 as f32;
                }
            }
        };
        let mut wrow = vec![0.0f32; self.inp];
        for r in 0..rows {
            let xr = &x[r * self.inp..(r + 1) * self.inp];
            for o in 0..self.out {
                decode(o, &mut wrow);
                y[r * self.out + o] = crate::compute::dot(xr, &wrow) + self.bias.as_deref().map_or(0.0, |b| b[o]);
            }
        }
    }

    pub fn apply(&self, x: &[f32], rows: usize) -> Vec<f32> {
        let mut y = Vec::new();
        self.apply_into(x, rows, &mut y);
        y
    }
}

/// Per-session scratch buffers, reused across layers and frames so the hot
/// path allocates nothing per projection.
#[derive(Default)]
pub struct Scratch {
    pub h: Vec<f32>,
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub attn: Vec<f32>,
    pub ao: Vec<f32>,
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    pub act: Vec<f32>,
    pub down: Vec<f32>,
    pub scores: Vec<f32>,
    pub tmp: Vec<f32>,
}

impl Scratch {
    pub fn new() -> Self {
        Self::default()
    }
}

fn rms_into(x: &mut [f32], rows: usize, dim: usize, w: &[f32], eps: f32) {
    for r in 0..rows {
        let row = &mut x[r * dim..(r + 1) * dim];
        let mut ss = 0.0f32;
        for v in row.iter() {
            ss += *v * *v;
        }
        let inv = 1.0 / (ss / dim as f32 + eps).sqrt();
        for (i, v) in row.iter_mut().enumerate() {
            *v *= inv * w[i];
        }
    }
}

fn silu(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}

/// RoPE tables for one (head_dim, theta, positions): (cos, sin) per
/// position per pair, computed in f64 once and reused across every head
/// and layer (positions repeat across heads and layers). Positions are
/// appended in order, so the table grows monotonically.
pub struct RopeTable {
    head_dim: usize,
    theta: f64,
    cos: Vec<f32>,
    sin: Vec<f32>,
    built: usize,
}

impl RopeTable {
    pub fn new(head_dim: usize, theta: f64) -> Self {
        Self { head_dim, theta, cos: Vec::new(), sin: Vec::new(), built: 0 }
    }

    fn ensure(&mut self, upto: usize) {
        let half = self.head_dim / 2;
        while self.built < upto {
            let pos = self.built as f64;
            for i in 0..half {
                let freq = self.theta.powf(-2.0 * i as f64 / self.head_dim as f64);
                let ang = pos * freq;
                self.cos.push(ang.cos() as f32);
                self.sin.push(ang.sin() as f32);
            }
            self.built += 1;
        }
    }

    /// Rotates `buf` ([rows][heads][head_dim]) rotate-half at `positions`.
    pub fn apply(&mut self, buf: &mut [f32], rows: usize, heads: usize, positions: &[usize]) {
        let half = self.head_dim / 2;
        let upto = positions.iter().take(rows).max().copied().unwrap_or(0) + 1;
        self.ensure(upto);
        for (r, &pos) in positions.iter().take(rows).enumerate() {
            let (cos, sin) = (&self.cos[pos * half..(pos + 1) * half], &self.sin[pos * half..(pos + 1) * half]);
            for h in 0..heads {
                let base = (r * heads + h) * self.head_dim;
                for i in 0..half {
                    let (a, b) = (buf[base + i], buf[base + i + half]);
                    buf[base + i] = a * cos[i] - b * sin[i];
                    buf[base + i + half] = b * cos[i] + a * sin[i];
                }
            }
        }
    }
}

/// One decoder layer's weights (shared shape for both stacks).
#[derive(Clone)]
pub struct Layer {
    pub q: Lin,
    pub k: Lin,
    pub v: Lin,
    pub o: Lin,
    pub gate: Lin,
    pub up: Lin,
    pub down: Lin,
    pub in_norm: Vec<f32>,
    pub post_norm: Vec<f32>,
    pub q_norm: Option<Vec<f32>>,
    pub k_norm: Option<Vec<f32>>,
}

#[allow(clippy::too_many_arguments)]
fn layer(t: &TensorMap, prefix: &str, hidden: usize, inter: usize, heads: usize, kv_heads: usize, head_dim: usize, kind: LinKind) -> Result<Layer, String> {
    let qk_norm = t.contains_key(&format!("{prefix}.self_attn.q_norm.weight"));
    let q_dim = heads * head_dim;
    let kv_dim = kv_heads * head_dim;
    Ok(Layer {
        q: Lin::new(t, &format!("{prefix}.self_attn.q_proj.weight"), q_dim, hidden, kind)?,
        k: Lin::new(t, &format!("{prefix}.self_attn.k_proj.weight"), kv_dim, hidden, kind)?,
        v: Lin::new(t, &format!("{prefix}.self_attn.v_proj.weight"), kv_dim, hidden, kind)?,
        o: Lin::new(t, &format!("{prefix}.self_attn.o_proj.weight"), hidden, q_dim, kind)?,
        gate: Lin::new(t, &format!("{prefix}.mlp.gate_proj.weight"), inter, hidden, kind)?,
        up: Lin::new(t, &format!("{prefix}.mlp.up_proj.weight"), inter, hidden, kind)?,
        down: Lin::new(t, &format!("{prefix}.mlp.down_proj.weight"), hidden, inter, kind)?,
        in_norm: need(t, &format!("{prefix}.input_layernorm.weight"))?.to_vec(),
        post_norm: need(t, &format!("{prefix}.post_attention_layernorm.weight"))?.to_vec(),
        q_norm: qk_norm.then(|| need(t, &format!("{prefix}.self_attn.q_norm.weight")).map(|v| v.to_vec())).transpose()?,
        k_norm: qk_norm.then(|| need(t, &format!("{prefix}.self_attn.k_norm.weight")).map(|v| v.to_vec())).transpose()?,
    })
}

/// Flat KV cache of one stack: per layer, K and V rows of
/// `kv_heads * head_dim` per position, positions in insertion order.
pub struct KvCache {
    pub layers: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub len: usize,
    pub k: Vec<Vec<f32>>,
    pub v: Vec<Vec<f32>>,
}

impl KvCache {
    pub fn new(layers: usize, kv_heads: usize, head_dim: usize) -> Self {
        Self { layers, kv_heads, head_dim, len: 0, k: vec![Vec::new(); layers], v: vec![Vec::new(); layers] }
    }
    pub fn reset(&mut self) {
        for l in 0..self.layers {
            self.k[l].clear();
            self.v[l].clear();
        }
        self.len = 0;
    }
    /// Reserves `len` positions in every layer (amortized growth).
    pub fn reserve(&mut self, len: usize) {
        let dim = self.kv_heads * self.head_dim;
        for l in 0..self.layers {
            self.k[l].reserve(len * dim);
            self.v[l].reserve(len * dim);
        }
    }
}

/// Runs one decoder layer over `rows` rows (the hidden states are the
/// residual stream; attention reads/writes the cache `kv` at layer `li`).
/// `rope_q`/`rope_k` rotate q and k in place at this layer's positions.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_layer(
    layer: &Layer,
    li: usize,
    x: &mut [f32],
    rows: usize,
    hidden: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    eps: f32,
    rope_q: &mut RopeTable,
    rope_k: &mut RopeTable,
    kv: &mut KvCache,
    positions: &[usize],
    sc: &mut Scratch,
) {
    sc.h.clear();
    sc.h.extend_from_slice(x);
    rms_into(&mut sc.h, rows, hidden, &layer.in_norm, eps);
    layer.q.apply_into(&sc.h, rows, &mut sc.q);
    layer.k.apply_into(&sc.h, rows, &mut sc.k);
    layer.v.apply_into(&sc.h, rows, &mut sc.v);
    if let (Some(qw), Some(kw)) = (&layer.q_norm, &layer.k_norm) {
        rms_into(&mut sc.q, rows * heads, head_dim, qw, eps);
        rms_into(&mut sc.k, rows * kv_heads, head_dim, kw, eps);
    }
    rope_q.apply(&mut sc.q, rows, heads, positions);
    rope_k.apply(&mut sc.k, rows, kv_heads, positions);
    let kv_dim = kv_heads * head_dim;
    kv.k[li].extend_from_slice(&sc.k);
    kv.v[li].extend_from_slice(&sc.v);
    let scale = 1.0 / (head_dim as f32).sqrt();
    let group = heads / kv_heads.max(1);
    sc.attn.clear();
    sc.attn.resize(rows * heads * head_dim, 0.0);
    let (kall, vall) = (&kv.k[li], &kv.v[li]);
    // One row of attention (all heads) into `out` (heads*head_dim).
    // Scores go through the engine dot kernel and the vectorised
    // exp_shifted softmax; the weighted sum is a plain axpy loop.
    let one_row = |r: usize, out: &mut [f32], q: &[f32], scores: &mut Vec<f32>| {
        let upto = kv.len + r + 1;
        for head in 0..heads {
            let kv_head = head / group;
            let qbase = (r * heads + head) * head_dim;
            scores.clear();
            scores.resize(upto, 0.0);
            let mut mx = f32::NEG_INFINITY;
            for (p, slot) in scores.iter_mut().enumerate() {
                let kbase = p * kv_dim + kv_head * head_dim;
                let s = crate::compute::dot(&q[qbase..qbase + head_dim], &kall[kbase..kbase + head_dim]) * scale;
                *slot = s;
                if s > mx {
                    mx = s;
                }
            }
            let sum = crate::cpu_elementwise::exp_shifted(scores, mx);
            let obase = head * head_dim;
            let inv = 1.0 / sum;
            for (p, &sw) in scores.iter().enumerate() {
                let w = sw * inv;
                if w == 0.0 {
                    continue;
                }
                let vbase = p * kv_dim + kv_head * head_dim;
                let o = &mut out[obase..obase + head_dim];
                for d in 0..head_dim {
                    o[d] += w * vall[vbase + d];
                }
            }
        }
    };
    if rows > 1 {
        // Prefill: rows are independent given the extended KV cache;
        // one task per row on the current (TTS) pool.
        let row_w = heads * head_dim;
        let q = &sc.q;
        let chunks: Vec<&mut [f32]> = sc.attn.chunks_mut(row_w).collect();
        rayon::scope(|scope| {
            for (r, out) in chunks.into_iter().enumerate() {
                let one_row = &one_row;
                scope.spawn(move |_| {
                    let mut scores: Vec<f32> = Vec::new();
                    one_row(r, out, q, &mut scores);
                });
            }
        });
    } else {
        let mut scores = std::mem::take(&mut sc.scores);
        one_row(0, &mut sc.attn, &sc.q, &mut scores);
        sc.scores = scores;
    }
    let attn = std::mem::take(&mut sc.attn);
    layer.o.apply_into(&attn, rows, &mut sc.ao);
    sc.attn = attn;
    for i in 0..x.len() {
        x[i] += sc.ao[i];
    }
    sc.h.clear();
    sc.h.extend_from_slice(x);
    rms_into(&mut sc.h, rows, hidden, &layer.post_norm, eps);
    layer.gate.apply_into(&sc.h, rows, &mut sc.gate);
    layer.up.apply_into(&sc.h, rows, &mut sc.up);
    // SwiGLU through the engine kernel (silu(gate) * up, in place).
    let mut gate = std::mem::take(&mut sc.gate);
    crate::cpu_elementwise::swiglu(&mut gate, &sc.up);
    sc.act = gate;
    let act = std::mem::take(&mut sc.act);
    layer.down.apply_into(&act, rows, &mut sc.down);
    sc.act = act;
    for i in 0..x.len() {
        x[i] += sc.down[i];
    }
}

/// Talker weights: text/code embeddings, the resize MLP, the 28 layers, the
/// final norm and the codec head (first codebook logits).
#[derive(Clone)]
pub struct TalkerWeights {
    pub cfg: TalkerConfig,
    pub text_embedding: Vec<f32>,
    pub codec_embedding: Vec<f32>,
    pub proj1: Lin,
    pub proj2: Lin,
    pub layers: Vec<Layer>,
    pub norm: Vec<f32>,
    pub codec_head: Lin,
    pub kind: LinKind,
}

impl TalkerWeights {
    pub fn from_tensors(cfg: &TalkerConfig, t: &TensorMap, kind: LinKind) -> Result<Self, String> {
        let p = "talker";
        let text_embedding = need(t, &format!("{p}.model.text_embedding.weight"))?.to_vec();
        let codec_embedding = need(t, &format!("{p}.model.codec_embedding.weight"))?.to_vec();
        let proj1 = Lin::with_bias(t, &format!("{p}.text_projection.linear_fc1.weight"), cfg.text_hidden, cfg.text_hidden, kind)?;
        let proj2 = Lin::with_bias(t, &format!("{p}.text_projection.linear_fc2.weight"), cfg.hidden, cfg.text_hidden, kind)?;
        let mut layers = Vec::new();
        for li in 0..cfg.layers {
            layers.push(layer(t, &format!("{p}.model.layers.{li}"), cfg.hidden, cfg.intermediate, cfg.heads, cfg.kv_heads, cfg.head_dim, kind)?);
        }
        Ok(Self {
            cfg: cfg.clone(),
            text_embedding,
            codec_embedding,
            proj1,
            proj2,
            layers,
            norm: need(t, &format!("{p}.model.norm.weight"))?.to_vec(),
            codec_head: Lin::new(t, &format!("{p}.codec_head.weight"), cfg.vocab, cfg.hidden, kind)?,
            kind,
        })
    }

    pub fn text_embed(&self, id: u32) -> &[f32] {
        let th = self.cfg.text_hidden;
        let row = (id as usize).min(self.cfg.text_vocab.saturating_sub(1));
        &self.text_embedding[row * th..(row + 1) * th]
    }

    pub fn codec_embed(&self, id: u32) -> &[f32] {
        let h = self.cfg.hidden;
        let row = (id as usize).min(self.cfg.vocab.saturating_sub(1));
        &self.codec_embedding[row * h..(row + 1) * h]
    }

    /// `text_projection` (fc1 -> silu -> fc2) over `rows` text embeddings.
    pub fn project(&self, x: &[f32], rows: usize, sc: &mut Scratch) -> Vec<f32> {
        self.proj1.apply_into(x, rows, &mut sc.gate);
        for v in sc.gate.iter_mut() {
            *v = silu(*v);
        }
        let act = std::mem::take(&mut sc.gate);
        self.proj2.apply_into(&act, rows, &mut sc.up);
        std::mem::take(&mut sc.up)
    }

    pub fn project_one(&self, id: u32, sc: &mut Scratch) -> Vec<f32> {
        self.project(self.text_embed(id), 1, sc)
    }

    /// Forward pass of `rows` input embeddings through the talker; returns
    /// the normalised hidden states (before the codec head) and fills the
    /// cache. `positions` are each row's position (all grids equal).
    pub fn forward(&self, x: &mut [f32], rows: usize, positions: &[usize], kv: &mut KvCache, rope: &mut RopeTable, sc: &mut Scratch) -> Vec<f32> {
        let cfg = &self.cfg;
        let mut rope_k = RopeTable::new(cfg.head_dim, cfg.rope_theta);
        for (li, layer) in self.layers.iter().enumerate() {
            run_layer(layer, li, x, rows, cfg.hidden, cfg.heads, cfg.kv_heads, cfg.head_dim, cfg.eps, rope, &mut rope_k, kv, positions, sc);
        }
        kv.len += rows;
        sc.h.clear();
        sc.h.extend_from_slice(x);
        rms_into(&mut sc.h, rows, cfg.hidden, &self.norm, cfg.eps);
        sc.h.clone()
    }

    /// First-codebook logits of the last row of a forward pass.
    pub fn codec_logits(&self, hidden_last: &[f32], sc: &mut Scratch) -> Vec<f32> {
        self.codec_head.apply_into(hidden_last, 1, &mut sc.down);
        sc.down.clone()
    }
}

/// Code predictor weights: 15 code embeddings + 15 lm heads + 5 layers.
/// The predictor hidden size equals the talker hidden size in every real
/// checkpoint, so `small_to_mtp_projection` is present but unused; when a
/// checkpoint has it, it is applied (loaded when found).
#[derive(Clone)]
pub struct PredictorWeights {
    pub cfg: PredictorConfig,
    pub embeddings: Vec<Vec<f32>>,
    pub layers: Vec<Layer>,
    pub norm: Vec<f32>,
    pub lm_heads: Vec<Lin>,
    pub projection: Option<Lin>,
    pub kind: LinKind,
}

impl PredictorWeights {
    pub fn from_tensors(cfg: &PredictorConfig, t: &TensorMap, kind: LinKind) -> Result<Self, String> {
        let p = "talker.code_predictor";
        let groups = cfg.num_code_groups.saturating_sub(1);
        let emb_dim = t
            .get(&format!("{p}.model.codec_embedding.0.weight"))
            .map(|v| v.len().checked_div(cfg.vocab).unwrap_or(0))
            .unwrap_or(0);
        let mut embeddings = Vec::new();
        for i in 0..groups {
            let name = format!("{p}.model.codec_embedding.{i}.weight");
            let w = need(t, &name)?;
            if emb_dim > 0 && w.len() != cfg.vocab * emb_dim {
                return Err(format!("tensor {name:?} has {} values, expected {}x{emb_dim}", w.len(), cfg.vocab));
            }
            embeddings.push(w.to_vec());
        }
        let mut layers = Vec::new();
        for li in 0..cfg.layers {
            layers.push(layer(t, &format!("{p}.model.layers.{li}"), cfg.hidden, cfg.intermediate, cfg.heads, cfg.kv_heads, cfg.head_dim, kind)?);
        }
        let mut lm_heads = Vec::new();
        for i in 0..groups {
            lm_heads.push(Lin::new(t, &format!("{p}.lm_head.{i}.weight"), cfg.vocab, cfg.hidden, kind)?);
        }
        let projection = match t.get(&format!("{p}.small_to_mtp_projection.weight")) {
            Some(_) => {
                let inp = emb_dim.max(cfg.hidden);
                Some(Lin::with_bias(t, &format!("{p}.small_to_mtp_projection.weight"), cfg.hidden, inp, kind)?)
            }
            None => None,
        };
        Ok(Self { cfg: cfg.clone(), embeddings, layers, norm: need(t, &format!("{p}.model.norm.weight"))?.to_vec(), lm_heads, projection, kind })
    }

    pub fn embedding_row(&self, group: usize, id: u32) -> &[f32] {
        let emb = &self.embeddings[group];
        let dim = emb.len() / self.cfg.vocab.max(1);
        let row = (id as usize).min(self.cfg.vocab.saturating_sub(1));
        &emb[row * dim..(row + 1) * dim]
    }

    fn project_in(&self, x: &[f32], rows: usize, sc: &mut Scratch) -> Vec<f32> {
        match &self.projection {
            None => x.to_vec(),
            Some(lin) => {
                lin.apply_into(x, rows, &mut sc.tmp);
                sc.tmp.clone()
            }
        }
    }

    /// One predictor step returning its normalised hidden state (the input
    /// to the next codebook's head). `position` is the predictor position
    /// of this row within the current frame.
    pub fn step_hidden(&self, embed: &[f32], position: usize, kv: &mut KvCache, rope: &mut RopeTable, sc: &mut Scratch) -> Vec<f32> {
        let mut x = self.project_in(embed, 1, sc);
        if x.len() != self.cfg.hidden {
            x.resize(self.cfg.hidden, 0.0);
        }
        let positions = [position];
        let cfg = &self.cfg;
        let mut rope_k = RopeTable::new(cfg.head_dim, cfg.rope_theta);
        for (li, layer) in self.layers.iter().enumerate() {
            run_layer(layer, li, &mut x, 1, cfg.hidden, cfg.heads, cfg.kv_heads, cfg.head_dim, cfg.eps, rope, &mut rope_k, kv, &positions, sc);
        }
        kv.len += 1;
        let mut out = x;
        rms_into(&mut out, 1, cfg.hidden, &self.norm, cfg.eps);
        out
    }

    /// One predictor step: `embed` is the single-row input embedding for
    /// generation step `step` (0-based over codebooks 1..16); returns the
    /// logits of `lm_head[step]` and appends to the cache.
    #[allow(clippy::too_many_arguments)]
    pub fn step(&self, embed: &[f32], step: usize, position: usize, kv: &mut KvCache, rope: &mut RopeTable, sc: &mut Scratch) -> Vec<f32> {
        let h = self.step_hidden(embed, position, kv, rope, sc);
        let head = &self.lm_heads[step.min(self.lm_heads.len().saturating_sub(1))];
        head.apply_into(&h, 1, &mut sc.tmp);
        sc.tmp.clone()
    }

    /// Prefill helper used by the parity tests: run a whole embedding block
    /// and return the last row's normalised hidden state.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_block(&self, x: &mut [f32], rows: usize, start_pos: usize, kv: &mut KvCache, rope: &mut RopeTable, sc: &mut Scratch) -> Vec<f32> {
        let mut block = self.project_in(x, rows, sc);
        if block.len() != rows * self.cfg.hidden {
            block.resize(rows * self.cfg.hidden, 0.0);
        }
        x.copy_from_slice(&block);
        let positions: Vec<usize> = (0..rows).map(|r| start_pos + r).collect();
        let cfg = &self.cfg;
        let mut rope_k = RopeTable::new(cfg.head_dim, cfg.rope_theta);
        for (li, layer) in self.layers.iter().enumerate() {
            run_layer(layer, li, x, rows, cfg.hidden, cfg.heads, cfg.kv_heads, cfg.head_dim, cfg.eps, rope, &mut rope_k, kv, &positions, sc);
        }
        kv.len += rows;
        let mut out = x.to_vec();
        rms_into(&mut out, rows, cfg.hidden, &self.norm, cfg.eps);
        out
    }
}

/// Deterministic sampler shared by talker and predictor. Greedy = argmax
/// after suppression and repetition penalty. Sampled = temperature, top-k,
/// top-p exactly as transformers `LogitsProcessorList` order used by the
/// reference generate (repetition penalty, suppress tokens, temperature,
/// top-k, top-p, then categorical draw), driven by a seeded SplitMix64 so a
/// fixed seed gives the same sound.
#[derive(Clone, Debug)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng { state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15) }
    }
    pub fn next_u64(&mut self) -> u64 {
        let mut z = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        self.state = z;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    pub fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// Samples one id from `logits`. `history` holds previously sampled ids of
/// this generation (for the repetition penalty, applied per distinct id
/// once, as transformers does over the generated ids). `vocab` is the logit
/// width; `eos` is exempt from suppression.
pub fn sample_id(logits: &[f32], settings: &SampleSettings, history: &[u32], vocab: usize, eos: Option<u32>, rng: &mut Rng) -> u32 {
    let mut l: Vec<f32> = logits.to_vec();
    if settings.repetition_penalty != 1.0 && !history.is_empty() {
        let mut seen: Vec<u32> = Vec::new();
        for &id in history {
            if (id as usize) < l.len() && !seen.contains(&id) {
                seen.push(id);
                let v = l[id as usize];
                l[id as usize] = if v > 0.0 { v / settings.repetition_penalty } else { v * settings.repetition_penalty };
            }
        }
    }
    if settings.suppress_special && vocab > 1024 {
        let lo = vocab - 1024;
        for i in lo..vocab.min(l.len()) {
            if Some(i as u32) != eos {
                l[i] = f32::NEG_INFINITY;
            }
        }
    }
    if !settings.do_sample {
        let mut best = 0usize;
        let mut bv = f32::NEG_INFINITY;
        for (i, &v) in l.iter().enumerate() {
            if v > bv {
                bv = v;
                best = i;
            }
        }
        return best as u32;
    }
    let temp = settings.temperature.max(1e-5);
    for v in l.iter_mut() {
        *v /= temp;
    }
    let mut order: Vec<usize> = (0..l.len()).collect();
    order.sort_by(|&a, &b| l[b].partial_cmp(&l[a]).unwrap_or(std::cmp::Ordering::Equal));
    let mut keep = order.len();
    if settings.top_k > 0 && settings.top_k < order.len() {
        keep = settings.top_k;
    }
    if settings.top_p < 1.0 {
        let m = order[..keep].iter().map(|&j| l[j]).fold(f32::NEG_INFINITY, f32::max);
        let mut probs: Vec<f32> = order[..keep].iter().map(|&i| (l[i] - m).exp()).collect();
        let sum: f32 = probs.iter().sum();
        let mut cum = 0.0f32;
        let mut cut = keep;
        for (idx, &p) in probs.iter().enumerate() {
            cum += if sum > 0.0 { p / sum } else { 0.0 };
            if cum > settings.top_p {
                cut = idx + 1;
                break;
            }
        }
        keep = cut.max(1);
        let _ = &mut probs;
    }
    let kept = &order[..keep];
    let m = kept.iter().map(|&i| l[i]).fold(f32::NEG_INFINITY, f32::max);
    let weights: Vec<f32> = kept.iter().map(|&i| (l[i] - m).exp()).collect();
    let sum: f32 = weights.iter().sum();
    if sum.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) || !sum.is_finite() {
        return kept.first().copied().unwrap_or(0) as u32;
    }
    let mut r = rng.next_f32() * sum;
    for (n, &i) in kept.iter().enumerate() {
        r -= weights[n];
        if r <= 0.0 {
            return i as u32;
        }
    }
    kept.last().copied().unwrap_or(0) as u32
}

/// Shared handle for one loaded checkpoint, used by the stream session.
pub type SharedTalker = Arc<TalkerWeights>;
pub type SharedPredictor = Arc<PredictorWeights>;

/// The TTS thread pool: owned by the speech path (the serve `--threads`
/// value), never the global rayon pool, so starting TTS beside a text
/// model neither resizes the shared pool nor is silently ignored when a
/// pool already exists. Built once on first use.
static TTS_POOL: std::sync::OnceLock<rayon::ThreadPool> = std::sync::OnceLock::new();

pub fn tts_pool(threads: usize) -> &'static rayon::ThreadPool {
    // The codec decode thread (driver + one pool worker) gets 2 of
    // the `--threads` budget when there are at least 3; the talker
    // pool keeps the rest, so busy threads stay within `--threads`.
    let talker_threads = if threads >= 3 { threads - 2 } else { threads.max(1) };
    TTS_POOL.get_or_init(|| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(talker_threads.max(1))
            .thread_name(|i| format!("tts-{i}"))
            .build()
            .expect("build TTS thread pool")
    })
}

/// Runs `f` inside the TTS pool (kernels dispatch on the current pool,
/// so parallel work stays within `--threads` in total).
pub fn install<R: Send>(threads: usize, f: impl FnOnce() -> R + Send) -> R {
    tts_pool(threads).install(f)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampler_greedy_suppression_and_penalty() {
        let mut rng = Rng::new(1);
        let logits = vec![0.0, 5.0, 1.0];
        let s = SampleSettings { suppress_special: false, ..SampleSettings::greedy() };
        assert_eq!(sample_id(&logits, &s, &[], 3, None, &mut rng), 1);
        let sp = SampleSettings { repetition_penalty: 2.0, suppress_special: false, ..SampleSettings::greedy() };
        assert_eq!(sample_id(&logits, &sp, &[1], 3, None, &mut rng), 1);
        let sp2 = SampleSettings { repetition_penalty: 10.0, suppress_special: false, ..SampleSettings::greedy() };
        assert_eq!(sample_id(&logits, &sp2, &[1], 3, None, &mut rng), 2);
    }

    #[test]
    fn rng_is_deterministic() {
        let mut a = Rng::new(42);
        let mut b = Rng::new(42);
        for _ in 0..8 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
    }

    #[test]
    fn lin_kinds_agree_with_f32() {
        // BF16 and Q8 projections of the same weights stay close to FP32.
        let w: Vec<f32> = (0..64 * 32).map(|i| ((i * 37) % 101) as f32 * 0.01 - 0.5).collect();
        let x: Vec<f32> = (0..32).map(|i| ((i * 13) % 29) as f32 * 0.05 - 0.7).collect();
        let mk = |kind: LinKind| Lin { weights: Lin::pack(&w, 64, 32, kind), kind, bias: None, out: 64, inp: 32 };
        let want = mk(LinKind::F32).apply(&x, 1);
        for kind in [LinKind::Bf16, LinKind::Q8] {
            let got = mk(kind).apply(&x, 1);
            let spread = want.iter().cloned().fold(f32::NEG_INFINITY, f32::max) - want.iter().cloned().fold(f32::INFINITY, f32::min);
            let err = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(err / spread < 0.05, "{kind:?} err/spread {}", err / spread);
        }
    }
}
