//! Architecture-independent description of a decoder-only transformer, read from GGUF metadata
//! (llama.cpp key names) and tensor presence. The decoder is driven entirely by this description.
use fllm_gguf_probe::MappedGguf;
use serde_json::{Map, Value};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NormKind {
    /// `x / rms(x) * w`
    Rms,
    /// `(x - mean) / std * w + b`
    Layer,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Activation {
    Silu,
    GeluTanh,
    /// Tanh GELU rounded through the F16 table llama.cpp's CPU kernel uses for every
    /// input type (its `GGML_GELU_FP16` path): files of that writer only.
    GeluTanhTable,
    GeluErf,
    Relu,
    /// `relu(x)^2`
    ReluSquared,
}

impl Activation {
    /// The activation an accelerator runs. The F16 table belongs to llama.cpp's CPU kernel; its GPU
    /// kernels compute the exact tanh form, and so do the ones here, with their merged and
    /// half-precision paths.
    pub fn on_device(self) -> Self {
        if self == Activation::GeluTanhTable { Activation::GeluTanh } else { self }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QkNorm {
    None,
    /// RMS norm over each head's `head_dim` values (Qwen3, Gemma3)
    PerHead,
    /// RMS norm over the whole projected vector (OLMo2)
    Full,
}

/// How rotary frequencies are adjusted for long contexts.
#[derive(Clone, Debug, PartialEq)]
pub enum RopeScaling {
    None,
    /// positions are divided by `factor`
    Linear {
        factor: f32,
    },
    /// Phi-3: `RopeConfig::factors` are the short factors; contexts beyond `original_context`
    /// use `long` and scale cos/sin by `attention`.
    LongRope {
        original_context: usize,
        /// cos/sin scale for long contexts (past `original_context`); `attention_short` for shorter ones when set
        attention: f32,
        attention_short: Option<f32>,
        long: Vec<f32>,
    },
    Yarn {
        factor: f32,
        original_context: usize,
        extrapolation: f32,
        attention: f32,
        beta_fast: f32,
        beta_slow: f32,
        /// Round the correction range to whole dimensions (ggml does; GPT-OSS turns it off).
        truncate: bool,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct RopeConfig {
    /// Number of leading head dimensions that rotate.
    pub dims: usize,
    pub base: f32,
    /// Alternative base for sliding-window layers (Gemma3).
    pub local_base: Option<f32>,
    /// Rotating dimensions of the sliding-window layers when they differ from `dims` (Gemma 4: 256 of 512).
    pub local_dims: Option<usize>,
    /// Pair `(i, i + dims/2)` (NeoX) instead of `(2i, 2i + 1)`.
    pub neox: bool,
    pub scaling: RopeScaling,
    /// Per-frequency divisors (`rope_freqs.weight`), length `dims / 2`.
    pub factors: Option<Vec<f32>>,
    /// Rotate by the opposite angle (NanoChat's flipped `rotate_half`).
    pub flipped: bool,
}

/// Activation of the per-head attention output gate (`attn_gate.weight`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AttnGate {
    Sigmoid,
    /// `softplus` with the given `beta` (K2 Horizon: ln 2)
    Softplus(f32),
}

impl AttnGate {
    pub fn apply(self, x: f32) -> f32 {
        match self {
            AttnGate::Sigmoid => 1.0 / (1.0 + (-x).exp()),
            AttnGate::Softplus(beta) => {
                let scaled = beta * x;
                if scaled > 20.0 {
                    x
                } else {
                    scaled.exp().ln_1p() / beta
                }
            }
        }
    }
}

/// K2 Horizon MoVA: the values of a layer are a sum of routed per-expert projections.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ValueExperts {
    pub count: usize,
    pub used: usize,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Gating {
    Softmax,
    Sigmoid,
    SparseMixer { jitter_eps: f32 },
    /// `sqrt(softplus(logit))` (DeepSeek-V4).
    SqrtSoftplus,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MoeConfig {
    pub experts: usize,
    pub used: usize,
    pub expert_ff: usize,
    pub gating: Gating,
    /// Renormalise the selected weights so they sum to one.
    pub normalize: bool,
    /// DBRX divides the selected softmax scores by their p-norm (null disables it).
    pub weight_norm_p: Option<f32>,
    pub weight_scale: f32,
    /// Number of always-active shared experts (their projections are fused in one FFN).
    pub shared: usize,
    pub shared_ff: usize,
    /// First layers use an ordinary dense FFN.
    pub dense_layers: usize,
    /// Group-limited routing (DeepSeek): experts are split in `groups`, only the best
    /// `groups_used` groups may be chosen from. `groups <= 1` disables it.
    pub groups: usize,
    pub groups_used: usize,
    /// Rank groups by the sum of their two best scores instead of the best one.
    pub group_top2: bool,
    /// The router score scales the expert's input instead of its output (Llama 4).
    pub input_scaled: bool,
    /// GPT-OSS clamped SwiGLU: `(alpha, limit)`.
    pub swiglu_oai: Option<(f32, f32)>,
    /// DeepSeek-V4 clamped SwiGLU: the gate is limited above, the up projection on both sides, `silu(gate) * up`.
    pub swiglu_clamp: Option<f32>,
    /// The shared expert is clamped too (DeepSeek-V4); Hy4 clamps the routed experts only.
    pub swiglu_clamp_shared: bool,
    /// Per-layer routed SwiGLU clamp bounds (Step-3.7-Flash); empty when uniform (`swiglu_clamp`).
    pub layer_swiglu_clamp: Vec<Option<f32>>,
    /// Per-layer shared-expert SwiGLU clamp bounds (Step-3.7-Flash); empty when uniform (`swiglu_clamp_shared`).
    pub layer_swiglu_clamp_shared: Vec<Option<f32>>,
    /// Nemotron-H latent MoE: the routed experts work on a `latent`-wide projection of the hidden state.
    pub latent: Option<usize>,
    /// Experts that return their input (LongCat-Flash): the router scores `experts` of which the last `zero_experts` have no weights.
    pub zero_experts: usize,
    /// Router logits go through `cap * tanh(logit / cap)` before the gating function (Laguna).
    pub router_softcap: Option<f32>,
}

impl MoeConfig {
    /// SwiGLU clamp limit for the routed experts of `layer` (`None` when unclamped).
    pub fn routed_clamp(&self, layer: usize) -> Option<f32> {
        if !self.layer_swiglu_clamp.is_empty() {
            self.layer_swiglu_clamp.get(layer).copied().flatten()
        } else {
            self.swiglu_clamp
        }
    }

    /// SwiGLU clamp limit for the shared expert of `layer` (`None` when unclamped).
    pub fn shared_clamp(&self, layer: usize) -> Option<f32> {
        if !self.layer_swiglu_clamp_shared.is_empty() {
            self.layer_swiglu_clamp_shared.get(layer).copied().flatten()
        } else if self.swiglu_clamp_shared {
            self.routed_clamp(layer)
        } else {
            None
        }
    }
}

/// Gated DeltaNet layers (Qwen3-Next, Qwen3.5): a recurrent state replaces the KV cache.
#[derive(Clone, Debug, PartialEq)]
pub struct DeltaConfig {
    pub conv_kernel: usize,
    pub k_heads: usize,
    pub v_heads: usize,
    pub k_dim: usize,
    pub v_dim: usize,
    /// Multiplier on the write strength (`2.0` lets Olmo-Hybrid reach negative eigenvalues).
    pub beta_scale: f32,
    /// Epsilon of the gated output norm when it differs from the model's.
    pub norm_eps: Option<f32>,
    /// The gated output norm multiplies with `sigmoid(z)` instead of `silu(z)` (Qwen3.8-Flash-Next, `output_gate_type: sigmoid`).
    pub sigmoid_gate: bool,
    /// Head grouping of the recurrence: `true` tiles value heads over key heads (`j % k_heads`,
    /// llama.cpp `qwen35` files), `false` groups them consecutively (`j / ratio`, every
    /// Hugging Face checkpoint and fLLM's own converter output, arch `qwen3next`).
    pub tiled_heads: bool,
}

/// Mamba-2 state-space layers: a recurrent state replaces the KV cache.
#[derive(Clone, Debug, PartialEq)]
pub struct MambaConfig {
    pub conv_kernel: usize,
    pub inner: usize,
    pub state: usize,
    pub heads: usize,
    pub groups: usize,
    /// Groups of the gated RMS norm over the inner width (1 = one norm over everything).
    pub norm_groups: usize,
    pub step_min: f32,
    /// Upper clamp of the time step after the softplus (infinite: none).
    pub step_max: f32,
    /// Epsilon of the gated norm when it differs from the model's (Zamba2: 1e-5).
    pub norm_eps: Option<f32>,
    /// How the scan output meets the gate branch.
    pub norm: MambaNorm,
}

/// Order of the gate and the RMS norm behind a Mamba-2 scan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MambaNorm {
    /// `norm(y * silu(z))` (Mamba-2, Bamba, Nemotron-H).
    GateThenNorm,
    /// `y * silu(z)` without a norm (Falcon-H1 with `mamba_rms_norm = false`).
    NoNorm,
    /// `norm(y) * silu(z)` (Falcon-H1 with `mamba_norm_before_gate`).
    NormThenGate,
}

/// LFM2 gated depthwise convolution, with an independent history for each sequence/layer.
#[derive(Clone, Debug, PartialEq)]
pub struct ShortConvConfig {
    pub kernel: usize,
    pub layers: Vec<bool>,
}

/// RecurrentGemma / Griffin: layers whose temporal mixer is a gated convolution plus an RG-LRU (`true`), the others are local attention.
#[derive(Clone, Debug, PartialEq)]
pub struct RgLruConfig {
    /// Width of the recurrence (`lru_width`).
    pub width: usize,
    /// Kernel of the depthwise causal convolution.
    pub kernel: usize,
    /// Blocks of the block-diagonal gate matrices (the attention heads of the checkpoint).
    pub blocks: usize,
    pub layers: Vec<bool>,
}

/// Doge: dynamic mask attention (a query keeps the `keep` keys with the largest learned decay) and, with `experts > 0`, the cross-domain mixture of experts of the feed-forward.
#[derive(Clone, Debug, PartialEq)]
pub struct DogeConfig {
    pub keep: usize,
    pub experts: usize,
    pub top_k: usize,
    pub norm_topk: bool,
}

/// n-gram embeddings of LongCat-Flash-Lite: `neighbor - 1` extra orders with `split` hash tables each, `ratio` times the vocabulary in rows.
#[derive(Clone, Debug, PartialEq)]
pub struct LongcatNgram {
    pub neighbor: usize,
    pub split: usize,
    pub ratio: usize,
    pub eos: i64,
}

/// ZAYA: kernel sizes of the two convolutions over time of the compressed convolutional attention, and the width of the router.
#[derive(Clone, Debug, PartialEq)]
pub struct ZayaConfig {
    pub k0: usize,
    pub k1: usize,
    pub router: usize,
}

/// xLSTM: soft cap of the gate pre-activations and the epsilon of the normaliser of the mLSTM cell.
#[derive(Clone, Debug, PartialEq)]
pub struct XlstmConfig {
    pub gate_cap: f32,
    pub eps: f32,
}

/// Mamba-1 layers (per-channel state, low-rank time step); Falcon-Mamba also normalises the
/// time step, B and C.
#[derive(Clone, Debug, PartialEq)]
pub struct Mamba1Config {
    pub conv_kernel: usize,
    pub inner: usize,
    pub state: usize,
    pub rank: usize,
    pub bc_rms_eps: Option<f32>,
}

/// RWKV-6 / RWKV-7 layers: a time-mix (matrix-valued state per head) and a channel-mix block in every layer.
#[derive(Clone, Debug, PartialEq)]
pub struct RwkvConfig {
    /// RWKV-7 ("Goose") when true, RWKV-6 ("Finch") otherwise.
    pub v7: bool,
    /// Width of one head (`wkv.head_size`, 64 in all released models).
    pub head_size: usize,
    /// Epsilon of the group norm over the heads of the time-mix output.
    pub group_eps: f32,
    /// llama.cpp files of RWKV-6 hold weights pre-divided by `2^(layer / n)`: the residual stream is halved after every `n`-th layer
    /// (`0`: no rescaling).
    pub rescale_every: usize,
    /// QRWKV (`rwkv6qwen2`): key/value head count when the GQA width differs from the hidden size (`hidden` for plain RWKV-6/7).
    pub kv_width: usize,
    /// QRWKV: scale the keys by `1 - exp(w)` before the recurrence (`balance_state`).
    pub balance_state: bool,
    /// QRWKV: group-norm the time-mix output (`groupnorm_att`); plain RWKV-6/7 always do.
    pub groupnorm_att: bool,
    /// QRWKV: apply the sigmoid gate to the time-mix output (`gate_rank_type != 0`).
    pub gated: bool,
}

/// Multi-head latent attention (DeepSeek-V2/V3, Kimi-K2): keys and values are rebuilt from a
/// compressed `kv_lora`-wide latent. The cache holds the rebuilt per-head keys and values.
#[derive(Clone, Debug, PartialEq)]
pub struct MlaConfig {
    pub q_lora: Option<usize>,
    pub kv_lora: usize,
    /// Per-head query/key width without position information.
    pub nope: usize,
    /// Rotary part, shared by all heads on the key side.
    pub rope: usize,
    pub value: usize,
    /// Rotary embeddings on the `rope` part of queries and keys (Kimi-Linear's attention layers use none).
    pub rotary: bool,
}

/// DeepSeek sparse attention (DeepSeek-V3.2, GLM-5): a lightning indexer scores every earlier token with
/// `sum_h w_h * relu(q_h . k) * scale` and the layer attends to the `topk` best only.
#[derive(Clone, Debug, PartialEq)]
pub struct IndexerConfig {
    pub heads: usize,
    /// Width of the indexer queries and keys; the first `MlaConfig::rope` values are rotated.
    pub dim: usize,
    pub topk: usize,
    /// The rotation pairs `(i, i + rope / 2)` (DeepSeek-V3.2) instead of `(2i, 2i + 1)` (GLM-5).
    pub neox: bool,
    /// The rotated values are the last `MlaConfig::rope` of the head instead of the first (Hy4).
    pub rope_last: bool,
    /// Epsilon of the LayerNorm over the indexer keys.
    pub norm_eps: f32,
    /// GLM-5-Next: the indexer scores pools of `kpool` keys (a softmax-weighted sum of their keys) and keeps `topk / kpool` pools; 1: no pools.
    pub kpool: usize,
    /// With pools: the tokens of the incomplete last pool are always selected.
    pub always_tail: bool,
}

impl IndexerConfig {
    /// Values stored per token: the key, and with pools the gate score of the pooling as well.
    pub fn store_width(&self) -> usize {
        if self.kpool > 1 { 2 * self.dim } else { self.dim }
    }
}

/// Qwen3.8-Flash-Next: Qwen3.5 layers whose residual stream is `hc` streams mixed by learned gates, per-layer hashed n-gram embeddings
/// (PLE) added to the streams of some delta layers, and a token indexer on the attention layers that keeps the best blocks of
/// `ratio` tokens (`budget / ratio` of them) plus the unfinished last block.
#[derive(Clone, Debug, PartialEq)]
pub struct Qwen4Config {
    pub hc: usize,
    pub lowrank: usize,
    /// `(heads, head_dim, budget, ratio)` of the token indexer.
    pub indexer: Option<(usize, usize, usize, usize)>,
    /// Per layer: n-gram embedding.
    pub ple: Vec<bool>,
    pub ple_embed: usize,
    pub ple_kernel: usize,
    pub ngram: usize,
    pub heads_per_ngram: usize,
    pub vocab_base: u64,
    pub divisible: usize,
    pub seed: u64,
    pub eos: i64,
    /// Rows of the token embedding: the unigram vocabulary of the hash.
    pub vocab: u64,
    /// Hash constants stored in the file (llama.cpp layout); `None`: derived from `vocab_base`, `seed` and `vocab`.
    pub tables: Option<PleTables>,
}

/// Constants of the n-gram hash of a file that carries them.
#[derive(Clone, Debug, PartialEq)]
pub struct PleTables {
    /// One odd multiplier per n-gram position.
    pub multipliers: Vec<i64>,
    /// Rows of every head's slice of the table.
    pub sizes: Vec<u64>,
    /// First row of every head's slice of the table.
    pub offsets: Vec<u64>,
}

/// MiniMax-M3: block-sparse attention selected by an indexer, gpt-oss style SwiGLU, shared expert. The pool geometry of the model is a
/// placeholder: keys and values live in the per-sequence layer states.
#[derive(Clone, Debug, PartialEq)]
pub struct Minimax3Config {
    pub kv_heads: usize,
    pub head_dim: usize,
    /// Rotated values per head.
    pub rot: usize,
    pub theta: f32,
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub block: usize,
    pub topk: usize,
    pub local: usize,
    pub alpha: f32,
    pub limit: f32,
    pub experts: usize,
    pub used: usize,
    pub moe_ff: usize,
    pub shared_ff: usize,
    pub route_scale: f32,
    pub sparse_attn: Vec<bool>,
    pub sparse_mlp: Vec<bool>,
}

impl Minimax3Config {
    /// The expert layout as a [`MoeConfig`]: sigmoid scores with a selection bias, the chosen scores renormalised and scaled, a shared expert, the gpt-oss
    /// style clamped SwiGLU everywhere (`swiglu_alpha`, `swiglu_limit`). The device mixture-of-experts operations read this; the host reference reads the
    /// fields of `Minimax3Config` it was written for.
    pub fn moe_config(&self) -> MoeConfig {
        MoeConfig {
            experts: self.experts,
            used: self.used,
            expert_ff: self.moe_ff,
            gating: Gating::Sigmoid,
            normalize: true,
            weight_norm_p: None,
            weight_scale: self.route_scale,
            shared: 1,
            shared_ff: self.shared_ff,
            dense_layers: self.sparse_mlp.iter().take_while(|&&sparse| !sparse).count(),
            groups: 1,
            groups_used: 1,
            group_top2: false,
            input_scaled: false,
            swiglu_oai: Some((self.alpha, self.limit)),
            swiglu_clamp: None,
            swiglu_clamp_shared: true,
            layer_swiglu_clamp: Vec::new(),
            layer_swiglu_clamp_shared: Vec::new(),
            latent: None,
            zero_experts: 0,
            router_softcap: None,
        }
    }
}

/// Inkling: attention without rotary embeddings (a learned distance profile mixed per token), short convolutions, own head counts on the
/// sliding layers. The pool geometry of the model is a placeholder: the keys and values live in the per-sequence layer states.
#[derive(Clone, Debug, PartialEq)]
pub struct InklingConfig {
    /// Key/value heads and head width of the global layers (`ModelConfig::heads` is their query head count).
    pub kv_heads: usize,
    pub head_dim: usize,
    pub swa_heads: usize,
    pub swa_kv_heads: usize,
    pub swa_dim: usize,
    pub window: usize,
    pub d_rel: usize,
    pub rel_extent: usize,
    /// Queries and the position bias of global layers are scaled by `1 + alpha * ln(max(1, (position + 1) / floor))`; 0: off.
    pub log_floor: usize,
    pub log_alpha: f32,
    /// Taps of the convolutions on keys and values / on the outputs of the two blocks.
    pub conv_kernel: usize,
    pub block_conv_kernel: usize,
    pub sliding: Vec<bool>,
    pub sparse: Vec<bool>,
    pub routed: usize,
    pub used: usize,
    pub moe_ff: usize,
    pub shared: usize,
    pub route_scale: f32,
}

/// Hyper-connections around the blocks of an ordinary decoder (Hy4, GLM-5-Next): `hc_mult` residual streams.
#[derive(Clone, Debug, PartialEq)]
pub struct HcConfig {
    pub hc_mult: usize,
    /// `Some`: independent connections without a mixing matrix, `post = magnitude * sigmoid(..) + eps` (Hy4). `None`: manifold-constrained
    /// connections with a Sinkhorn-projected mixing matrix and `post = 2 * sigmoid(..)` (GLM-5-Next).
    pub magnitude: Option<f32>,
    pub iters: usize,
    pub eps: f32,
    /// The final collapse is the mean of the streams instead of a learned weighting.
    pub head_mean: bool,
}

/// DeepSeek-V4: several residual streams per token (manifold-constrained hyper-connections), shared-KV multi-query attention with a
/// sliding window plus compressed long-range entries, a grouped low-rank output projection, hash-routed and top-k MoE layers.
/// The pool geometry of the model (`head_dim`, `value_dim`) is a placeholder: all attention state lives in per-sequence layer states.
#[derive(Clone, Debug, PartialEq)]
pub struct V4Config {
    /// Width of one attention head (the query, key and value width; K = V).
    pub head_dim: usize,
    pub q_lora: usize,
    pub window: usize,
    pub hc_mult: usize,
    pub hc_iters: usize,
    pub hc_eps: f32,
    pub o_groups: usize,
    pub o_lora: usize,
    pub index_heads: usize,
    pub index_dim: usize,
    pub index_topk: usize,
    /// Compression rate per layer: 0 (window only), 4 (compressed sparse attention, with an indexer) or another rate (heavily compressed).
    pub ratios: Vec<usize>,
    /// Per layer: the experts come from a token-id table instead of the router scores.
    pub hash: Vec<bool>,
}

/// NemoChonk-Nano: GDP (gated delta product) and sparse multi-query mixers, static-wide hyper-connections,
/// dense or shortcut latent MoE. Host path only; the device gate in `init_backend` keeps it on the host.
#[derive(Clone, Debug, PartialEq)]
pub struct NemoChonkConfig {
    pub gdp_heads: usize,
    pub gdp_kdim: usize,
    pub gdp_vdim: usize,
    pub gdp_steps: usize,
    pub conv_kernel: usize,
    pub indexer_heads: usize,
    pub indexer_dim: usize,
    pub indexer_topk: usize,
    pub indexer_norm_eps: f32,
    /// Lower bound of the GDP decay (llama.cpp writes it only when the model has one).
    pub decay_min: Option<f32>,
    /// Whether the router bias is added to the logits or to the sigmoid scores
    /// (`nemochonk.router_bias_space`; llama.cpp refuses any other value).
    pub router_bias_on_logits: bool,
    /// Squared-ReLU tanh clamp scale (`squared_relu_tanh_clamp_scale`, 16 in the real model);
    /// llama.cpp hardcodes `relu_clamp = 16` for this architecture.
    pub relu_clamp: f32,
    pub gdp_layers: Vec<bool>,
    pub streams: usize,
}

#[derive(Clone, Debug)]
pub struct Inkling2Config {
    pub phys_layers: usize,
    pub attn_res_block: usize,
    pub conv_taps: usize,
    pub d_rel: usize,
    pub rel_extent: usize,
    pub qk_clip: f32,
    pub rel_clip: f32,
    pub log_floor: usize,
    pub log_alpha: f32,
    pub situ_beta: f32,
    pub situ_linear_beta: f32,
    pub routed: usize,
    pub used: usize,
    pub ff_exp: usize,
    pub route_scale: f32,
    pub vocab_padded: usize,
    pub loop_start: usize,
    pub loop_end: usize,
    pub loop_passes: usize,
    pub gate_rank: usize,
    pub varying: bool,
}

impl Inkling2Config {
    pub fn layer_phys(&self, slot: usize) -> usize {
        if slot < self.phys_layers {
            slot
        } else {
            self.loop_start + (slot - self.phys_layers) % (self.loop_end - self.loop_start)
        }
    }

    pub fn is_looped(&self) -> bool {
        self.loop_passes > 1
    }
}

/// Attention geometry of one layer. A model whose layers differ in head count, head width, KV heads or
/// KV sharing carries one entry per layer in `ModelConfig::layer_geoms`; the scalar fields of
/// `ModelConfig` then describe the first layer that owns a cache.
#[derive(Clone, Debug, PartialEq)]
pub struct LayerGeom {
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub value_dim: usize,
    /// The layer reads (and does not write) the cache of this earlier layer.
    pub kv_source: Option<usize>,
    /// Feed-forward width of the layer.
    pub ff: usize,
}

/// Dory 2.0 looped hybrid (`dory2`). See `rust_decoder/dory2.rs`.
#[derive(Clone, Debug)]
pub struct Dory2Config {
    pub n_input: usize,
    pub n_recurrent: usize,
    pub n_output: usize,
    pub n_loops: usize,
    pub pattern: String,
    pub n_cond: usize,
    pub max_loops: usize,
    pub adapter_rank: usize,
    pub input_mixing: bool,
    pub last_loop_kv: bool,
    pub conv_kernel: usize,
    pub hk: usize,
    pub hv: usize,
    pub sk: usize,
    pub sv: usize,
    pub householder: usize,
}

impl Dory2Config {
    pub fn physical(&self) -> usize {
        self.n_input + self.n_recurrent + self.n_output
    }
    pub fn key_dim(&self) -> usize {
        self.hk * self.sk
    }
    pub fn value_dim(&self) -> usize {
        self.hv * self.sv
    }
    pub fn conv_dim(&self) -> usize {
        self.householder * self.value_dim() + (self.householder + 1) * self.key_dim()
    }
}

#[derive(Clone, Debug)]
pub struct ModelConfig {
    pub arch: String,
    pub hidden: usize,
    pub layers: usize,
    pub vocab: usize,
    pub heads: usize,
    pub kv_heads: usize,
    /// Per-head query/key width.
    pub head_dim: usize,
    /// Per-head value width.
    pub value_dim: usize,
    pub ff: usize,
    pub eps: f32,
    /// Epsilon of the final output norm (the main epsilon unless the file names its own:
    /// JetMoE layer norms take the class default 1e-6, its final norm the config value).
    pub output_eps: f32,
    /// Epsilon of the norms behind the attention / feed-forward branches (Muse Glimmer: 1e-8).
    pub post_eps: f32,
    pub norm: NormKind,
    pub rope: RopeConfig,
    pub qk_norm: QkNorm,
    pub activation: Activation,
    /// Gate and up projections (false: a single up projection and an activation).
    pub gated_ffn: bool,
    /// Attention and FFN read the same normalised input and add to the residual together.
    pub parallel_residual: bool,
    /// Norms applied to the attention / FFN output before it joins the residual.
    pub post_norms: bool,
    /// Attention scale; `None` means `1 / sqrt(head_dim)`.
    pub attention_scale: Option<f32>,
    /// Multiplier applied to non-windowed (global) attention scores over `1 / sqrt(head_dim)`.
    pub global_attention_scale: Option<f32>,
    pub attention_softcap: Option<f32>,
    pub logit_softcap: Option<f32>,
    pub sliding_window: Option<usize>,
    /// Per-layer window sizes (`attention.sliding_windows`, 0 = full attention) when the file carries them.
    pub window_sizes: Option<Vec<Option<usize>>>,
    /// Layer `i` uses the window when `i % n < n - 1` (n = pattern); 1 means every layer.
    pub window_pattern: usize,
    /// Explicit per-layer flags (override `window_pattern` when present).
    pub window_flags: Option<Vec<bool>>,
    pub embedding_scale: f32,
    pub logit_scale: f32,
    pub residual_scale: f32,
    pub tied_embeddings: bool,
    pub moe: Option<MoeConfig>,
    /// The embeddings go through a parameter-free RMS norm before the first layer.
    pub embedding_norm: bool,
    /// Learned absolute positions are added to the embeddings (`position_embd.weight`); OPT
    /// shifts the index by `position_offset`.
    pub position_offset: usize,
    /// ALiBi slope per head, added as `slope * (key_position - query_position)` to the scores.
    pub alibi_slopes: Option<Vec<f32>>,
    /// Queries, keys and values are clamped to `[-clip, clip]` after projection.
    pub qkv_clip: Option<f32>,
    pub mla: Option<MlaConfig>,
    /// Sparse-attention indexer of the MLA layers (a layer without `blk.N.indexer.*` tensors reuses the selection of the layer before).
    pub indexer: Option<IndexerConfig>,
    /// LongCat-Flash: scalings of the normalised low-rank query and key/value latents `(sqrt(hidden / q_lora), sqrt(hidden / kv_lora))`.
    pub mla_scales: Option<(f32, f32)>,
    /// A.X-K2: the query projection reads `[normalised, raw]` low-rank query and the gate of the attention output rides along (`attn_q_b.weight`: queries, then gates).
    pub mla_q_gate: bool,
    /// A.X-K2: rank of the gates behind the input and post-attention norms (0: plain norms).
    pub gated_norm_rank: usize,
    pub v4: Option<V4Config>,
    pub nemochonk: Option<NemoChonkConfig>,
    pub inkling: Option<InklingConfig>,
    pub inkling2: Option<Inkling2Config>,
    pub minimax3: Option<Minimax3Config>,
    pub qwen4: Option<Qwen4Config>,
    pub dory2: Option<Dory2Config>,
    /// SiTU gated activation (Kimi K3): `beta * tanh(gate / beta) * sigmoid(gate) * (linear_beta * tanh(up / linear_beta))`;
    /// the second value is 0 when the up projection is left alone.
    pub situ: Option<(f32, f32)>,
    /// Clamped SwiGLU clamps the sigmoid output (`min(silu(gate), limit) * clamp(up)`, the form
    /// llama.cpp's graph builds for `bailingmoe3` and `step35`) instead of the gate before it
    /// (`silu(min(gate, limit)) * clamp(up)`, the `ggml_swiglu_clamp` kernel form the other
    /// clamped architectures use).
    pub clamp_after_silu: bool,
    /// Block attention residuals (Kimi K3): the input of every block is a learned softmax mixture of the sums of earlier blocks of this many
    /// layers and the running sum.
    pub attn_res: Option<usize>,
    /// LongCat-Flash-Lite: hashed n-gram embeddings added to the token embedding.
    pub longcat_ngram: Option<LongcatNgram>,
    pub hc: Option<HcConfig>,
    pub delta: Option<DeltaConfig>,
    pub mamba: Option<MambaConfig>,
    pub mamba1: Option<Mamba1Config>,
    pub rwkv: Option<RwkvConfig>,
    pub shortconv: Option<ShortConvConfig>,
    /// RG-LRU recurrent layers (RecurrentGemma).
    pub rglru: Option<RgLruConfig>,
    pub doge: Option<DogeConfig>,
    pub zaya: Option<ZayaConfig>,
    pub xlstm: Option<XlstmConfig>,
    /// Layers that skip rotary embeddings (`None`: all rotate).
    pub rope_layers: Option<Vec<bool>>,
    /// Rotary base of every layer (Granite SWA); `0` marks a layer without rotary embeddings.
    pub layer_rope_bases: Option<Vec<f32>>,
    /// Query/key norms run after the rotary embedding (Hunyuan).
    pub qk_norm_after_rope: bool,
    /// Queries are scaled by `1 + beta * ln(1 + floor((position + offset) / context))`.
    pub attn_temperature: Option<(f32, usize)>,
    pub temperature_offset: usize,
    /// Only layers without rotary embeddings use the temperature scale (Llama 4).
    pub temperature_nope_only: bool,
    /// Layers that rotate attend within aligned chunks of this many positions (Llama 4).
    pub attention_chunk: Option<usize>,
    pub attn_gate: AttnGate,
    pub gate_per_element: bool,
    pub num_loops: usize,
    pub skip_loop_final_norm: bool,
    pub value_experts: Option<ValueExperts>,
    /// Shared transformer blocks (Zamba2), Kimi Delta Attention layers and other hybrid-family settings.
    pub hybrid: crate::hybrid_config::HybridConfig,
    /// Per-layer attention geometry (`None`: every layer uses `heads`, `kv_heads`, `head_dim`, `value_dim`, `ff`).
    pub layer_geoms: Option<Vec<LayerGeom>>,
    /// Values go through a weightless RMS norm per head (Gemma 4).
    pub value_norm: bool,
    /// Values are multiplied by this constant after the projection (MiMo-V2: 0.707).
    pub value_scale: f32,
    /// BitLinear activation quantization (original 1bitLLM checkpoints):
    /// round every linear input to 8 bits per token before projection.
    pub bitnet_activation_quant: bool,
    /// Gemma 4 / Gemma 3n extensions (per-layer embeddings, layer scalars, AltUp ...).
    pub gemma: Option<GemmaConfig>,
    /// nanochat of the authors' gpt.py family: per-layer residual scalars, value
    /// embeddings with their gates, the smear and backout scalars, and the sliding
    /// window pattern (`None` for the plain transformers-class nanochat).
    pub nanochat: Option<NanoChatConfig>,
    /// Baichuan-M1: K and V projections are convolved with a window-`n` kernel per layer
    /// (`blk.N.attn_conv_k.weight` / `attn_conv_v.weight`); 0 for every other model.
    pub kv_conv_window: usize,
    /// `false` for the non-causal decision graphs (`<arch>.attention.causal = false`): llama.cpp reads
    /// the whole prompt in one pass with bidirectional attention (see `rust_decoder::decision_pass`).
    pub causal: bool,
    /// The output head rows are unit-normalized at load (Baichuan2's NormHead). Files of this
    /// converter and direct safetensors loads carry the raw rows and read with this set; llama.cpp
    /// files carry the raw rows too but its graph never normalizes them, so they read with it clear.
    pub head_norm_rows: bool,
}

/// nanochat (authors' gpt.py family): the block input is `resid[i] * x + x0[i] * x0`, the
/// values of the layers with a value embedding gain `3 * sigmoid(ve_gate(x[:channels]))`
/// times that embedding, the previous token's embedding is smeared into the current one
/// after the embedding norm, and the stream after layer `layers / 2` is subtracted scaled
/// by `backout` before the final norm.
#[derive(Clone, Debug, PartialEq)]
pub struct NanoChatConfig {
    pub resid: Vec<f32>,
    pub x0: Vec<f32>,
    pub smear_lambda: f32,
    /// Layers that carry a value embedding.
    pub value_layers: Vec<bool>,
    /// Input channels of the value gate (12 in the released checkpoints).
    pub ve_gate_channels: usize,
    pub backout: f32,
    /// Sliding window of the `S` layers of the pattern, `None` when every layer is full.
    pub window: Option<usize>,
}

/// Features of the Gemma 4 and Gemma 3n text models beyond the common decoder.
#[derive(Clone, Debug, PartialEq)]
pub struct GemmaConfig {
    /// Width of the per-layer embedding / input (0: none).
    pub ple_dim: usize,
    /// Each layer's output is multiplied by `blk.N.layer_output_scale.weight` (Gemma 4).
    pub layer_scalar: bool,
    /// Gemma 3n: number of parallel residual streams (0: ordinary residual).
    pub altup_inputs: usize,
    pub altup_active: usize,
    pub altup_coef_clip: Option<f32>,
    pub altup_correct_scale: bool,
    /// Gemma 3n: rank of the LAuReL low-rank residual (0: none).
    pub laurel_rank: usize,
    /// Gemma 3n: fraction of the first feed-forward activations that are zeroed per layer (0: dense).
    pub sparsity: Vec<f32>,
}

fn key<'a>(meta: &'a Map<String, Value>, arch: &str, name: &str) -> Option<&'a Value> {
    meta.get(&format!("{arch}.{name}"))
        .or_else(|| meta.get(name))
}

/// `key` through the mapping, so the coverage audit sees the touch. Used by the config reader below
/// (`from_gguf_metadata_inner`) where the mapping is at hand; the free helpers above stay for the
/// many callers that only carry the metadata map.
fn mkey<'a>(mapping: &'a MappedGguf, arch: &str, name: &str) -> Option<&'a Value> {
    mapping
        .meta_get(&format!("{arch}.{name}"))
        .or_else(|| mapping.meta_get(name))
}

fn muint(mapping: &MappedGguf, arch: &str, name: &str) -> Option<usize> {
    mkey(mapping, arch, name).and_then(Value::as_u64).map(|v| v as usize)
}

fn mfloat(mapping: &MappedGguf, arch: &str, name: &str) -> Option<f32> {
    mkey(mapping, arch, name).and_then(Value::as_f64).map(|v| v as f32)
}

fn muniform(mapping: &MappedGguf, arch: &str, name: &str) -> Option<usize> {
    match mkey(mapping, arch, name)? {
        Value::Array(values) => values
            .iter()
            .filter_map(Value::as_u64)
            .find(|&v| v > 0)
            .or_else(|| values.first().and_then(Value::as_u64))
            .map(|v| v as usize),
        value => value.as_u64().map(|v| v as usize),
    }
}

fn uint(meta: &Map<String, Value>, arch: &str, name: &str) -> Option<usize> {
    key(meta, arch, name)
        .and_then(Value::as_u64)
        .map(|v| v as usize)
}

fn float(meta: &Map<String, Value>, arch: &str, name: &str) -> Option<f32> {
    key(meta, arch, name)
        .and_then(Value::as_f64)
        .map(|v| v as f32)
}

fn has(mapping: &MappedGguf, name: &str) -> bool {
    mapping.index().tensors.iter().any(|t| t.name == name)
}


impl ModelConfig {
    pub fn from_gguf(mapping: &MappedGguf) -> Result<Self, String> {
        let mut cfg = Self::from_gguf_metadata(mapping)?;
        cfg.drop_recurrent_kv(mapping);
        Ok(cfg)
    }

    /// In a hybrid model the layers that keep a recurrent state instead of keys and values (Gated DeltaNet, Mamba: they have `ssm_*`
    /// tensors and no key projection) get no KV cache: their entry in `layer_geoms` has no KV heads, so the pool holds only the attention
    /// layers (Qwen3.5: 6 of 24 layers, a quarter of the memory). `FLLM_FULL_KV=1` keeps a cache for every layer.
    fn drop_recurrent_kv(&mut self, mapping: &MappedGguf) {
        if self.mla.is_some() || std::env::var_os("FLLM_FULL_KV").is_some_and(|v| !v.is_empty() && v != "0") {
            return;
        }
        let names: std::collections::HashSet<&str> = mapping.index().tensors.iter().map(|t| t.name.as_str()).collect();
        let recurrent: Vec<bool> = (0..self.layers)
            .map(|l| {
                let prefix = format!("blk.{l}.");
                let state = names.iter().any(|n| n.strip_prefix(prefix.as_str()).is_some_and(|rest| rest.starts_with("ssm_")));
                state && !names.contains(format!("{prefix}attn_k.weight").as_str())
            })
            .collect();
        // a model without attention layers keeps its tiny dummy cache; layers that read another layer's cache must keep their source
        if recurrent.iter().all(|&r| !r) || recurrent.iter().all(|&r| r) {
            return;
        }
        if (0..self.layers).any(|l| self.layer_kv_source(l).is_some_and(|src| recurrent.get(src).copied().unwrap_or(false))) {
            return;
        }
        let mut geoms = self.layer_geoms.take().unwrap_or_else(|| {
            (0..self.layers)
                .map(|_| LayerGeom { heads: self.heads, kv_heads: self.kv_heads, head_dim: self.head_dim, value_dim: self.value_dim, kv_source: None, ff: self.ff })
                .collect()
        });
        for (g, &r) in geoms.iter_mut().zip(&recurrent) {
            if r {
                g.kv_heads = 0;
            }
        }
        self.layer_geoms = Some(geoms);
    }

    fn from_gguf_metadata(mapping: &MappedGguf) -> Result<Self, String> {
        Self::from_gguf_metadata_inner(mapping, true)
    }

    /// Like `from_gguf`, but reads no tensor payload: rope factors (the only payload reads in the
    /// metadata path) stay empty. For header-only planning over a mapping whose bytes are not at hand.
    pub fn from_gguf_headers(mapping: &MappedGguf) -> Result<Self, String> {
        let mut cfg = Self::from_gguf_metadata_inner(mapping, false)?;
        cfg.drop_recurrent_kv(mapping);
        Ok(cfg)
    }

    fn from_gguf_metadata_inner(mapping: &MappedGguf, read_payloads: bool) -> Result<Self, String> {
        let meta = &mapping.index().metadata;
        let arch = meta
            .get("general.architecture")
            .and_then(Value::as_str)
            .unwrap_or("qwen3")
            .to_owned();
        let name = arch.clone();
        let a = name.as_str();
        let hidden = muint(mapping, a, "embedding_length").ok_or("missing embedding_length")?;
        let phys_layers = muint(mapping, a, "block_count").ok_or("missing block_count")?;
        // state-space models have no attention; a one-head dummy keeps the cache tiny
        let state_space = matches!(a, "mamba2" | "mamba" | "rwkv6" | "rwkv7" | "rwkv6qwen2");
        let heads = if state_space {
            1
        } else {
            muniform(mapping, a, "attention.head_count").ok_or("missing head_count")?
        };
        let kv_heads = muniform(mapping, a, "attention.head_count_kv").unwrap_or(heads);
        let head_dim = muint(mapping, a, "attention.key_length")
            .or_else(|| muint(mapping, a, "attention.head_dim"))
            .unwrap_or(if state_space {
                2
            } else {
                hidden / heads.max(1)
            });
        let value_dim = muint(mapping, a, "attention.value_length").unwrap_or(head_dim);
        let ff = muniform(mapping, a, "feed_forward_length").unwrap_or(hidden * 4);
        // NemoChonk GDP layers carry head_count_kv 0 (no KV cache); llama.cpp files start
        // with such a layer, so the uniform kv count is 0 there by design.
        let kv_heads = if a == "nemochonk" && kv_heads == 0 { 1 } else { kv_heads };
        if hidden == 0 || phys_layers == 0 || heads == 0 || kv_heads == 0 || head_dim == 0 {
            return Err(format!("GGUF has invalid {arch} dimensions"));
        }
        if !heads.is_multiple_of(kv_heads) {
            return Err(format!(
                "{arch}: head count {heads} is not a multiple of {kv_heads}"
            ));
        }
        let (vocab, tied) = if matches!(a, "dspine" | "dflash") {
            (
                muint(mapping, a, "vocab_size")
                    .or_else(|| (a == "dflash").then_some(0))
                    .ok_or("missing vocab_size for DSpine/DFlash draft")?,
                false,
            )
        } else if matches!(a, "inkling2" | "inkling2_loop") {
            let padded = muint(mapping, a, "vocab_size").ok_or("missing vocab_size")?;
            let unpadded = muint(mapping, a, "vocab_size_unpadded").ok_or("missing vocab_size_unpadded")?;
            if unpadded == 0 || unpadded > padded {
                return Err(format!("invalid inkling2 vocab_size_unpadded={unpadded} > vocab_size={padded}"));
            }
            (unpadded, false)
        } else {
            let embedding = mapping
                .index()
                .tensors
                .iter()
                .find(|t| t.name == "token_embd.weight")
                .ok_or("missing token_embd.weight")?;
            if embedding.dimensions.len() != 2 || embedding.dimensions[0] as usize != hidden {
                return Err(format!(
                    "embedding width {:?} does not match metadata {hidden}",
                    embedding.dimensions
                ));
            }
            let tied = !has(mapping, "output.weight");
            let vocab = if tied {
                embedding.dimensions[1] as usize
            } else {
                mapping
                    .index()
                    .tensors
                    .iter()
                    .find(|t| t.name == "output.weight")
                    .map(|t| t.dimensions.get(1).copied().unwrap_or(0) as usize)
                    .unwrap_or(0)
            };
            (vocab, tied)
        };
        let inkling2 = if matches!(a, "inkling2" | "inkling2_loop") {
            let need = |k: &str| muint(mapping, a, k).ok_or_else(|| format!("inkling2: missing {a}.{k}"));
            let needf = |k: &str| mfloat(mapping, a, k).ok_or_else(|| format!("inkling2: missing {a}.{k}"));
            let attn_res_block = need("attn_res.block_size")?;
            let conv_taps = need("shortconv.l_cache")?;
            let (loop_start, loop_end, loop_passes, gate_rank, varying) = if a == "inkling2_loop" {
                let ls = need("loop.start")?;
                let le = need("loop.end")?;
                let lp = need("loop.count")?;
                let gr = need("loop.gate_rank")?;
                let var = mkey(mapping, a, "loop.varying").and_then(Value::as_bool).unwrap_or(false);
                if lp < if var { 1 } else { 2 }
                    || gr == 0
                    || ls == 0
                    || ls >= le
                    || le > phys_layers
                    || !ls.is_multiple_of(attn_res_block)
                    || !le.is_multiple_of(attn_res_block)
                {
                    return Err(format!("inkling2_loop: invalid loop [{ls}, {le}) block {attn_res_block} passes {lp} rank {gr}"));
                }
                (ls, le, lp, gr, var)
            } else {
                (0, 0, 1, 0, false)
            };
            Some(Inkling2Config {
                phys_layers,
                attn_res_block,
                conv_taps,
                d_rel: need("attention.relative_length")?,
                rel_extent: need("attention.relative_extent")?,
                qk_clip: needf("attention.qk_clip")?,
                rel_clip: needf("attention.relative_clip")?,
                log_floor: need("attention.log_scale_floor")?,
                log_alpha: mfloat(mapping, a, "attention.log_scale_alpha").unwrap_or(0.0),
                situ_beta: needf("activation.situ_beta")?,
                situ_linear_beta: needf("activation.situ_linear_beta")?,
                routed: need("expert_count")?,
                used: need("expert_used_count")?,
                ff_exp: muint(mapping, a, "expert_feed_forward_length").unwrap_or(ff),
                route_scale: mfloat(mapping, a, "expert_weights_scale").unwrap_or(1.0),
                vocab_padded: muint(mapping, a, "vocab_size").unwrap_or(vocab),
                loop_start,
                loop_end,
                loop_passes,
                gate_rank,
                varying,
            })
        } else {
            None
        };
        let layers = match &inkling2 {
            Some(i2) if i2.is_looped() => i2.phys_layers + (i2.loop_passes - 1) * (i2.loop_end - i2.loop_start),
            // llama.cpp's Qwen3.5 and GLM-4-MoE files count the multi-token-prediction block
            // (`blk.N.nextn.*`, after the trunk) in block_count; the trunk stops before it,
            // the block is the MTP draft (`--speculative mtp`). The qwen4exp view already
            // reports only trunk layers in block_count (and no nextn_predict_layers), so its count stands as-is.
            _ if matches!(a, "qwen35" | "qwen35moe" | "glm4moe" | "bailingmoe3") => {
                let nextn = muint(mapping, a, "nextn_predict_layers").unwrap_or(0);
                if nextn > 0 && nextn < phys_layers
                    && (has(mapping, &format!("blk.{}.nextn.eh_proj.weight", phys_layers - nextn))
                        // llama.cpp's GLM-4-MoE converter counts the MTP block even when the checkpoint
                        // carries none and writes no tensor for it. A block with tensors is a trunk
                        // layer: files of this converter name the count without counting the block.
                        || !mapping.index().tensors.iter().any(|t| t.name.starts_with(&format!("blk.{}.", phys_layers - nextn))))
                {
                    phys_layers - nextn
                } else {
                    phys_layers
                }
            }
            _ => phys_layers,
        };
        let eps = mfloat(mapping, a, "attention.layer_norm_rms_epsilon")
            .or_else(|| mfloat(mapping, a, "attention.layer_norm_epsilon"))
            .unwrap_or(1e-6);
        let norm = if a == "phimoe" {
            // phimoe: the reference model uses LayerNorm, but the phi3 graph phimoe reuses in llama.cpp RMS-normalises (bias added after); follow the file's writer
            if fllm_checkpoint::gguf_layout::written_by_llama_cpp(meta) {
                NormKind::Rms
            } else {
                NormKind::Layer
            }
        } else if has(mapping, "blk.0.attn_norm.bias")
            || has(mapping, "output_norm.bias")
            || matches!(
                a,
                "command-r" | "cohere" | "cohere2" | "cohere2_moe" | "jais2" | "nemotron" | "mpt" | "olmo" | "opt" | "stablelm" | "dbrx"
            ) {
            NormKind::Layer
        } else {
            NormKind::Rms
        };
        // Cohere2 files name a partial rotary width (rotary_pct of the old checkpoint), but
        // the reference model rotates the whole head; files of this converter omit the key
        // now, and llama.cpp's files keep their partial width (its graph rotates that many).
        let rope_dims = if matches!(a, "cohere2" | "cohere2_moe")
            && !fllm_checkpoint::gguf_layout::written_by_llama_cpp(meta)
        {
            head_dim
        } else {
            muint(mapping, a, "rope.dimension_count").unwrap_or(head_dim)
        };
        let rope = RopeConfig {
            dims: rope_dims,
            base: mfloat(mapping, a, "rope.freq_base").unwrap_or_else(|| fllm_checkpoint::gguf_layout::default_rope_base(meta)),
            // Gemma 3 GGUFs do not store the sliding-window layers' base; llama.cpp hardcodes 10000 for them
            local_base: mfloat(mapping, a, "rope.freq_base_swa").or((a == "gemma3").then_some(10_000.0)),
            local_dims: muint(mapping, a, "rope.dimension_count_swa"),
            neox: fllm_checkpoint::gguf_layout::split_rotary_pairs(meta, a),
            scaling: {
                let mut scaling = parse_scaling(meta, a)?;
                // Phi-3 GGUFs carry no rope.scaling.type: the long / short factor tensors and rope.scaling.attn_factor
                // are what llama.cpp goes by (the factors pick by context length, the factor scales cos / sin)
                if matches!(scaling, RopeScaling::None)
                    && matches!(a, "phi3" | "phimoe")
                    && has(mapping, "rope_factors_long.weight")
                    && mfloat(mapping, a, "rope.scaling.attn_factor").is_some()
                {
                    if let Some(original_context) = muint(mapping, a, "rope.scaling.original_context_length") {
                        scaling = RopeScaling::LongRope {
                            original_context,
                            attention: mfloat(mapping, a, "rope.scaling.attn_factor").unwrap_or(1.0),
                            attention_short: mfloat(mapping, a, "rope.scaling.attn_factor_short"),
                            long: Vec::new(),
                        };
                    }
                }
                scaling
            },
            flipped: mkey(mapping, a, "rope.flipped")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            factors: if read_payloads {
                rope_factors(mapping, rope_dims, head_dim, "rope_freqs.weight")?.or(rope_factors(
                    mapping,
                    rope_dims,
                    head_dim,
                    "rope_factors_short.weight",
                )?)
            } else {
                None
            },
        };
        let mut rope = rope;
        if read_payloads {
            if let RopeScaling::LongRope { long, .. } = &mut rope.scaling {
                *long = rope_factors(mapping, rope_dims, head_dim, "rope_factors_long.weight")?
                    .ok_or("longrope scaling needs rope_factors_long.weight")?;
                if rope.factors.is_none() {
                    return Err("longrope scaling needs rope_factors_short.weight".into());
                }
            }
        }
        let qk_norm = if mapping
            .index()
            .tensors
            .iter()
            .any(|t| t.name.ends_with(".attn_q_norm.weight"))
        {
            let width = mapping
                .index()
                .tensors
                .iter()
                .find(|t| t.name.ends_with(".attn_q_norm.weight"))
                .map_or(0, |t| t.dimensions.iter().product::<u64>() as usize);
            if width == heads * head_dim && width != head_dim {
                QkNorm::Full
            } else if a == "olmoe" && width == heads * head_dim {
                // OLMoE's reference normalises the whole projected query in one RMSNorm but
                // the key over its kv heads in one (together heads*head_dim and kv_heads*head_dim);
                // both files here carry the projections in that shape, so the full-width
                // reading reproduces both sides.
                QkNorm::Full
            } else {
                QkNorm::PerHead
            }
        } else {
            QkNorm::None
        };
        let post_norms = has(mapping, "blk.0.post_attention_norm.weight")
            && has(mapping, "blk.0.post_ffw_norm.weight")
            || mkey(mapping, a, "post_norms").and_then(Value::as_bool).unwrap_or(false);
        let sliding_window = muint(mapping, a, "attention.sliding_window").filter(|&w| w > 0);
        let window_sizes = per_layer(meta, a, "attention.sliding_windows", phys_layers).map(|sizes| {
            let mapped: Vec<Option<usize>> = sizes.into_iter().map(|w| (w > 0).then_some(w)).collect();
            match &inkling2 {
                Some(i2) if layers != phys_layers => (0..layers).map(|s| mapped[i2.layer_phys(s)]).collect(),
                _ => mapped,
            }
        });
        let window_flags = match mkey(mapping, a, "attention.sliding_window_pattern") {
            Some(Value::Array(values)) if values.len() == phys_layers => {
                let base = values
                    .iter()
                    // llama.cpp writes the pattern as booleans or as 0/1 integers
                    .map(|v| v.as_bool().or_else(|| v.as_u64().map(|n| n != 0)))
                    .collect::<Option<Vec<bool>>>();
                match (&inkling2, base) {
                    (Some(i2), Some(b)) if layers != phys_layers => Some((0..layers).map(|s| b[i2.layer_phys(s)]).collect()),
                    (_, b) => b,
                }
            }
            _ => None,
        };
        // llama.cpp's Laguna graph derives its sliding pattern when the file omits it: period 4,
        // dense first (full attention at layers 0, 4, 8, ...); its converter writes no pattern key
        let window_flags = window_flags.or((a == "laguna" && muint(mapping, a, "attention.sliding_window").is_some_and(|w| w > 0))
            .then(|| (0..phys_layers).map(|il| il % 4 != 0).collect()));
        // llama.cpp's Cohere2 graph derives its pattern the same way when the file omits it:
        // period 4 with the first layer sliding (`load_swa_pattern(ml, 4)` in cohere2.cpp,
        // non-dense-first: layers with il % 4 < 3 slide). Its converter writes no pattern key.
        // The MoE graph passes dense_first=true (`load_swa_pattern(ml, 4, true)` in
        // cohere2moe.cpp), so there the full layers are il % 4 == 0 instead.
        let window_flags = window_flags.or_else(|| {
            if muint(mapping, a, "attention.sliding_window").is_none_or(|w| w == 0) {
                return None;
            }
            match a {
                "cohere2" => Some((0..phys_layers).map(|il| il % 4 < 3).collect::<Vec<bool>>()),
                "cohere2_moe" => Some((0..phys_layers).map(|il| il % 4 != 0).collect::<Vec<bool>>()),
                _ => None,
            }
        });
        let gemma = a.starts_with("gemma") || a == "vaultgemma";
        let window_pattern = muint(mapping, a, "attention.sliding_window_pattern")
            .unwrap_or(match a {
                "gemma2" | "vaultgemma" => 2,
                "gemma3" => 6,
                // GPT-OSS alternates sliding and global attention; llama.cpp's converter writes no
                // pattern key and its graph alternates starting with a sliding layer
                "gpt-oss" => 2,
                _ => 1,
            })
            .max(1);
        let gated_ffn =
            has(mapping, "blk.0.ffn_gate.weight") || has(mapping, "blk.0.ffn_gate_exps.weight") || has(mapping, "blk.0.ffn_gate_up_exps.weight");
        // hybrids may start with a layer of another kind (Kimi-Linear: KDA), so look for the first layer with latent attention
        let mla_layer = (0..layers).find(|i| has(mapping, &format!("blk.{i}.attn_kv_a_mqa.weight")));
        let mla = if let Some(first_mla) = mla_layer {
            let rope = rope_dims;
            let key_width = muint(mapping, a, "attention.key_length_mla")
                .or_else(|| muint(mapping, a, "attention.key_length"))
                .ok_or("MLA model needs attention.key_length")?;
            Some(MlaConfig {
                q_lora: has(mapping, &format!("blk.{first_mla}.attn_q_a.weight"))
                    .then(|| muint(mapping, a, "attention.q_lora_rank"))
                    .flatten(),
                kv_lora: muint(mapping, a, "attention.kv_lora_rank").ok_or("missing kv_lora_rank")?,
                nope: key_width
                    .checked_sub(rope)
                    .filter(|&n| n > 0)
                    .ok_or("invalid MLA key width")?,
                rope,
                value: muint(mapping, a, "attention.value_length_mla")
                    .or_else(|| muint(mapping, a, "attention.value_length"))
                    .ok_or("MLA model needs attention.value_length")?,
                rotary: !mkey(mapping, a, "attention.mla_no_rope").and_then(Value::as_bool).unwrap_or(false),
            })
        } else {
            None
        };
        let indexer = match (&mla, muint(mapping, a, "attention.indexer.head_count"), muint(mapping, a, "attention.indexer.key_length"), muint(mapping, a, "attention.indexer.top_k")) {
            (Some(m), Some(heads), Some(dim), Some(topk)) if heads > 0 && topk > 0 && dim >= m.rope => Some(IndexerConfig {
                heads,
                dim,
                topk,
                neox: mkey(mapping, a, "attention.indexer.rope_neox").and_then(Value::as_bool).unwrap_or(false),
                rope_last: mkey(mapping, a, "attention.indexer.rope_last").and_then(Value::as_bool).unwrap_or(false),
                norm_eps: mfloat(mapping, a, "attention.indexer.norm_eps").unwrap_or(1e-6),
                kpool: muint(mapping, a, "attention.indexer.kpool").unwrap_or(1).max(1),
                always_tail: mkey(mapping, a, "attention.indexer.kpool_always_tail").and_then(Value::as_bool).unwrap_or(true),
            }),
            _ => None,
        };
        let v4 = if a == "deepseek4" {
            let ratios: Vec<usize> = match mkey(mapping, a, "v4.compress_ratio") {
                Some(Value::Array(values)) if values.len() == layers => values.iter().filter_map(|v| v.as_u64().map(|n| n as usize)).collect(),
                _ => return Err("DeepSeek-V4 needs v4.compress_ratio with one entry per layer".into()),
            };
            let hash: Vec<bool> = match mkey(mapping, a, "v4.hash_layers") {
                Some(Value::Array(values)) if values.len() == layers => values.iter().map(|v| v.as_bool().unwrap_or(false)).collect(),
                _ => vec![false; layers],
            };
            let need = |name: &str| muint(mapping, a, name).ok_or_else(|| format!("DeepSeek-V4 needs {a}.{name}"));
            Some(V4Config {
                head_dim,
                q_lora: need("attention.q_lora_rank")?,
                window: need("v4.window")?,
                hc_mult: need("v4.hc_mult")?,
                hc_iters: need("v4.hc_sinkhorn_iters")?,
                hc_eps: mfloat(mapping, a, "v4.hc_eps").unwrap_or(1e-6),
                o_groups: need("v4.o_groups")?,
                o_lora: need("v4.o_lora_rank")?,
                index_heads: need("v4.index_head_count")?,
                index_dim: need("v4.index_head_dim")?,
                index_topk: need("v4.index_top_k")?,
                ratios,
                hash,
            })
        } else {
            None
        };
        let inkling = if a == "inkling" {
            let flags = |name: &str| -> Result<Vec<bool>, String> {
                match mkey(mapping, a, name) {
                    Some(Value::Array(values)) if values.len() == layers => Ok(values.iter().map(|v| v.as_bool().unwrap_or(false)).collect()),
                    _ => Err(format!("Inkling needs {a}.{name} with one entry per layer")),
                }
            };
            let need = |name: &str| muint(mapping, a, name).ok_or_else(|| format!("Inkling needs {a}.{name}"));
            Some(InklingConfig {
                kv_heads,
                head_dim,
                swa_heads: need("swa.head_count")?,
                swa_kv_heads: need("swa.head_count_kv")?,
                swa_dim: need("swa.head_dim")?,
                window: need("swa.window")?,
                d_rel: need("rel.dim")?,
                rel_extent: need("rel.extent")?,
                log_floor: muint(mapping, a, "log_scaling_floor").unwrap_or(0),
                log_alpha: mfloat(mapping, a, "log_scaling_alpha").unwrap_or(0.1),
                conv_kernel: need("conv_kernel")?,
                block_conv_kernel: need("block_conv_kernel")?,
                sliding: flags("layer_sliding")?,
                sparse: flags("layer_sparse")?,
                routed: muint(mapping, a, "moe.routed").unwrap_or(0),
                used: muint(mapping, a, "moe.used").unwrap_or(0),
                moe_ff: muint(mapping, a, "moe.feed_forward_length").unwrap_or(0),
                shared: muint(mapping, a, "moe.shared").unwrap_or(0),
                route_scale: mfloat(mapping, a, "moe.route_scale").unwrap_or(1.0),
            })
        } else {
            None
        };
        let qwen4 = if matches!(a, "qwen3next" | "qwen35" | "qwen35moe") && muint(mapping, a, "hc.count").is_some() {
            let need = |name: &str| muint(mapping, a, name).ok_or_else(|| format!("Qwen3.8-Flash-Next needs {a}.{name}"));
            let indexer = match muint(mapping, a, "indexer.heads") {
                Some(heads) => Some((heads, need("indexer.head_dim")?, need("indexer.budget")?, need("indexer.compress_ratio")?)),
                None => None,
            };
            let ple = match mkey(mapping, a, "ple.layer_flags") {
                Some(Value::Array(values)) if values.len() == layers => values.iter().map(|v| v.as_bool().unwrap_or(false)).collect(),
                _ => vec![false; layers],
            };
            let any_ple = ple.iter().any(|&f| f);
            let list = |name: &str| match mkey(mapping, a, name) {
                Some(Value::Array(values)) => Some(values.clone()),
                _ => None,
            };
            let tables = match (list("ple.multipliers"), list("ple.head_sizes"), list("ple.head_offsets")) {
                (Some(m), Some(s), Some(o)) if any_ple => Some(PleTables {
                    multipliers: m.iter().filter_map(|v| v.as_i64().or_else(|| v.as_u64().map(|u| u as i64))).collect(),
                    sizes: s.iter().filter_map(Value::as_u64).collect(),
                    offsets: o.iter().filter_map(Value::as_u64).collect(),
                }),
                _ => None,
            };
            // a file that carries the hash constants needs none of the values they are derived from
            let ple_key = |name: &str| if !any_ple { Ok(0) } else if tables.is_some() { Ok(muint(mapping, a, name).unwrap_or(0)) } else { need(name) };
            Some(Qwen4Config {
                hc: need("hc.count")?,
                lowrank: need("hc.lowrank")?,
                indexer,
                ple,
                ple_embed: ple_key("ple.embed_dim")?,
                ple_kernel: ple_key("ple.conv_kernel")?,
                ngram: ple_key("ple.ngram_size")?,
                heads_per_ngram: ple_key("ple.heads_per_ngram")?,
                vocab_base: ple_key("ple.vocab_base")? as u64,
                divisible: ple_key("ple.divisible")?,
                seed: ple_key("ple.seed")? as u64,
                eos: ple_key("ple.eos")? as i64,
                vocab: ple_key("ple.vocab")? as u64,
                tables,
            })
        } else {
            None
        };
        let minimax3 = if a == "minimax3" {
            let flags = |name: &str| -> Result<Vec<bool>, String> {
                match mkey(mapping, a, name) {
                    Some(Value::Array(values)) if values.len() == layers => Ok(values.iter().map(|v| v.as_bool().unwrap_or(false)).collect()),
                    _ => Err(format!("MiniMax-M3 needs {a}.{name} with one entry per layer")),
                }
            };
            let need = |name: &str| muint(mapping, a, name).ok_or_else(|| format!("MiniMax-M3 needs {a}.{name}"));
            Some(Minimax3Config {
                kv_heads,
                head_dim,
                rot: rope_dims,
                theta: mfloat(mapping, a, "rope.freq_base").unwrap_or(10000.0),
                idx_heads: need("index.head_count")?,
                idx_dim: need("index.head_dim")?,
                block: need("index.block_size")?,
                topk: need("index.topk_blocks")?,
                local: need("index.local_blocks")?,
                alpha: mfloat(mapping, a, "swiglu_alpha").unwrap_or(1.702),
                limit: mfloat(mapping, a, "swiglu_limit").unwrap_or(7.0),
                experts: need("moe.experts")?,
                used: need("moe.used")?,
                moe_ff: need("moe.feed_forward_length")?,
                shared_ff: need("moe.shared_feed_forward_length")?,
                route_scale: mfloat(mapping, a, "moe.route_scale").unwrap_or(1.0),
                sparse_attn: flags("layer_sparse_attention")?,
                sparse_mlp: flags("layer_sparse_mlp")?,
            })
        } else {
            None
        };
        // NemoChonk: GDP layers are those with ssm tensors (llama.cpp writes head_count_kv 0 there);
        // the MQA layers keep one KV head. GDP state is recurrent, MQA keys/values go through the pools.
        let nemochonk = if a == "nemochonk" {
            let kv_flags = per_layer(meta, a, "attention.head_count_kv", layers)
                .ok_or("NemoChonk needs attention.head_count_kv with one entry per layer")?;
            let gdp_layers: Vec<bool> = kv_flags.iter().map(|&n| n == 0).collect();
            let need = |name: &str| uint(meta, a, name).ok_or_else(|| format!("NemoChonk needs {a}.{name}"));
            let streams = uint(meta, a, "hyper_connection.count").unwrap_or(3);
            if streams != 3 {
                return Err(format!("NemoChonk needs hyper_connection.count 3, got {streams}"));
            }
            let router_bias_on_logits = match key(meta, a, "router_bias_space").and_then(Value::as_str) {
                Some("score") => false,
                Some("logit") => true,
                other => {
                    return Err(format!(
                        "NemoChonk needs {a}.router_bias_space with a score or logit value, got {other:?}"
                    ))
                }
            };
            Some(NemoChonkConfig {
                gdp_heads: need("ssm.group_count")?,
                gdp_kdim: need("ssm.state_size")?,
                gdp_vdim: need("ssm.inner_size")? / need("ssm.group_count")?,
                gdp_steps: 3,
                conv_kernel: need("ssm.conv_kernel")?,
                indexer_heads: need("attention.indexer.head_count")?,
                indexer_dim: need("attention.indexer.key_length")?,
                indexer_topk: need("attention.indexer.top_k")?,
                indexer_norm_eps: float(meta, a, "attention.layer_norm_epsilon").unwrap_or(1e-6),
                decay_min: float(meta, a, "ssm.decay_min"),
                router_bias_on_logits,
                relu_clamp: float(meta, a, "squared_relu_tanh_clamp_scale")
                    .filter(|v| *v > 0.0)
                    .unwrap_or(16.0),
                gdp_layers,
                streams,
            })
        } else {
            None
        };
        // MiniMax-M3 and Inkling keep keys and values in the KV pools on a device (the host path keeps them per sequence and ignores the pools); Inkling's
        // sliding layers have their own geometry (`layer_geoms` below)
        let (kv_heads, head_dim, value_dim) = match (&mla, &v4) {
            (Some(m), _) => (heads, m.nope + m.rope, m.value),
            // placeholder cache geometry: the attention state of this model is kept per sequence outside the KV pools
            (None, Some(_)) => (1, 2, 2),
            (None, None) => (kv_heads, head_dim, value_dim),
        };
        let swa_flag = |l: usize| {
            sliding_window.is_some()
                && match &window_flags {
                    Some(flags) => flags.get(l).copied().unwrap_or(false),
                    None => window_pattern <= 1 || l % window_pattern < window_pattern - 1,
                }
        };
        let layer_geoms = if mla.is_none() && inkling.is_none() && nemochonk.is_none() {
            parse_geometry(meta, a, layers, (heads, kv_heads, head_dim, value_dim, ff), swa_flag)?
        } else {
            None
        };
        // the scalar fields describe the first layer
        let (heads, kv_heads, head_dim, value_dim, ff) = match layer_geoms.as_ref().and_then(|g| g.first()) {
            Some(g) => (g.heads, g.kv_heads, g.head_dim, g.value_dim, g.ff),
            None => (heads, kv_heads, head_dim, value_dim, ff),
        };
        // Inkling: the sliding layers have their own head counts and width; the scalar fields keep the global layers' (what `InklingConfig` documents)
        let layer_geoms = match &inkling {
            Some(ic) => Some(
                ic.sliding
                    .iter()
                    .map(|&sliding| {
                        if sliding {
                            LayerGeom { heads: ic.swa_heads, kv_heads: ic.swa_kv_heads, head_dim: ic.swa_dim, value_dim: ic.swa_dim, kv_source: None, ff }
                        } else {
                            LayerGeom { heads, kv_heads, head_dim, value_dim, kv_source: None, ff }
                        }
                    })
                    .collect(),
            ),
            None => layer_geoms,
        };
        let gemma_cfg = parse_gemma(meta, a, mapping, layers);
        let (nanochat_cfg, nanochat_window) = parse_nanochat(meta, a, mapping, layers)?;
        let (sliding_window, window_flags) = match nanochat_window {
            Some((w, flags)) => (Some(w), Some(flags)),
            None => (sliding_window, window_flags),
        };
        let alibi_slopes = match mkey(mapping, a, "attention.alibi_slopes") {
            Some(Value::Array(values)) if values.len() == heads => Some(
                values
                    .iter()
                    .map(|v| v.as_f64().map(|f| f as f32))
                    .collect::<Option<Vec<_>>>()
                    .ok_or("invalid attention.alibi_slopes".to_string())?,
            ),
            // llama.cpp's converter writes no slopes: its BLOOM graph sets the maximum bias to 8, its
            // MPT files name the maximum bias, and both derive the slopes from the head count
            _ if a == "bloom" => Some(fllm_checkpoint::alibi_slopes(heads, 8.0)),
            // llama.cpp's Baichuan graph derives the slopes for the released 13B shape (40 layers)
            // from `f_max_alibi_bias = 8`; files of this converter name the slopes above.
            _ if a == "baichuan"
                && layers == 40
                && fllm_checkpoint::gguf_layout::written_by_llama_cpp(meta) =>
            {
                Some(fllm_checkpoint::alibi_slopes(heads, 8.0))
            }
            _ if a == "mpt" => mfloat(mapping, a, "attention.max_alibi_bias").filter(|&b| b > 0.0).map(|b| fllm_checkpoint::alibi_slopes(heads, f64::from(b))),
            _ => mfloat(mapping, a, "attention.max_alibi_bias").filter(|&b| b > 0.0).map(|b| fllm_checkpoint::alibi_slopes(heads, f64::from(b))),
        };
        let mut attention_scale = mfloat(mapping, a, "attention.scale");
        // llama.cpp does not write the key for these models: their queries are normalized and the scores are not scaled
        if attention_scale.is_none() && matches!(a, "gemma4" | "gemma3n") {
            attention_scale = Some(1.0);
        }
        // `yarn_log_multiplier` m (Ministral 3 files of llama.cpp): the rotation has the magnitude
        // (1 + 0.1 ln f) / (1 + 0.1 m ln f). `rope::build` supplies the numerator. A file that also names
        // `yarn_attn_factor` has the quotient in it (fLLM's converter), and older files of that converter
        // store 0.1 m here, so the explicit factor wins.
        if mla.is_none() && mkey(mapping, a, "rope.scaling.yarn_attn_factor").is_none() {
            let m = mfloat(mapping, a, "rope.scaling.yarn_log_multiplier").unwrap_or(0.0);
            if let RopeScaling::Yarn { factor, extrapolation, attention, .. } = &mut rope.scaling {
                if *extrapolation != 0.0 && *factor > 1.0 {
                    *attention /= 1.0 + 0.1 * m * factor.ln();
                }
            }
        }
        if mla.is_some() {
            // ggml folds the YaRN magnitude into the softmax scale for DeepSeek models
            let multiplier = mfloat(mapping, a, "rope.scaling.yarn_log_multiplier").unwrap_or(0.0);
            let mut mscale = 1.0f32;
            if let RopeScaling::Yarn {
                factor, attention, ..
            } = &mut rope.scaling
            {
                mscale = 1.0 + multiplier * factor.ln();
                *attention = 1.0 / (1.0 + 0.1 * factor.ln());
            }
            attention_scale = Some(mscale * mscale / (head_dim as f32).sqrt());
        }
        let has_alibi = alibi_slopes.is_some();
        let cfg = Self {
            arch,
            hidden,
            layers,
            vocab,
            heads,
            kv_heads,
            head_dim,
            value_dim,
            ff,
            eps,
            output_eps: mfloat(mapping, a, "attention.output_norm_epsilon").unwrap_or(eps),
            post_eps: mfloat(mapping, a, "attention.layer_norm_post_epsilon")
                .unwrap_or(if a == "muse-glimmer" { 1e-8 } else { eps }),
            norm,
            rope,
            qk_norm,
            activation: match a {
                _ if mkey(mapping, a, "hidden_act").and_then(Value::as_str) == Some("relu2") => {
                    Activation::ReluSquared
                }
                _ if a == "recurrent_gemma" => {
                    match mkey(mapping, a, "activation").and_then(Value::as_str) {
                        Some("silu") => Activation::Silu,
                        _ => {
                            if fllm_checkpoint::gguf_layout::written_by_llama_cpp(meta) {
                                Activation::GeluTanhTable
                            } else {
                                Activation::GeluTanh
                            }
                        }
                    }
                }
                _ if gemma => {
                    // llama.cpp's CPU GELU rounds through its F16 table (GGML_GELU_FP16 in
                    // ggml-cpu/vec.h); its converter's files get that rounding, this
                    // converter's files keep the exact tanh form.
                    if fllm_checkpoint::gguf_layout::written_by_llama_cpp(meta) {
                        Activation::GeluTanhTable
                    } else {
                        Activation::GeluTanh
                    }
                }
                "starcoder2" | "gpt2" | "starcoder" | "gpt_neo" | "gptj" | "bloom" | "phi" => {
                    // llama.cpp's CPU GELU rounds through its F16 table for every input
                    // type (GGML_GELU_FP16 in ggml-cpu/vec.h); its converter's files get
                    // that rounding, this converter's files keep the exact form.
                    if fllm_checkpoint::gguf_layout::written_by_llama_cpp(meta) {
                        Activation::GeluTanhTable
                    } else {
                        Activation::GeluTanh
                    }
                }
                "falcon" | "mpt" | "zamba2" => {
                    // llama.cpp's graphs run the tanh-form GELU (LLM_FFN_GELU) through its
                    // F16 table on its converter's files; this converter's files keep the
                    // reference model's erf form.
                    if fllm_checkpoint::gguf_layout::written_by_llama_cpp(meta) {
                        Activation::GeluTanhTable
                    } else {
                        Activation::GeluErf
                    }
                }
                "opt" => match mkey(mapping, a, "hidden_act").and_then(Value::as_str) {
                    // transformers' "gelu" is the exact erf form; the tanh
                    // spellings are the approximation. Anything else was
                    // refused by name at conversion.
                    Some("gelu") => Activation::GeluErf,
                    Some("gelu_new" | "gelu_pytorch_tanh" | "gelu_fast") => Activation::GeluTanh,
                    _ => Activation::Relu,
                },
                // llama.cpp's `bitnet` is the SiLU model of 1bitLLM; the squared ReLU of BitNet b1.58 2B-4T comes from the fork's
                // `bitnet-b1.58` files (the view names it) and from this program's converter
                "bitnet" if fllm_checkpoint::gguf_layout::written_by_llama_cpp(meta) && mkey(mapping, a, "hidden_act").and_then(Value::as_str) != Some("relu2") => {
                    Activation::Silu
                }
                "arcee" | "bitnet" | "nemotron" | "nemotron_h" | "nemotron_h_moe" | "jais2" | "nanochat"
                | "persimmon" | "ergo" => Activation::ReluSquared,
                "gptneox" => Activation::GeluErf,
                // cwm takes the activation from its config (gelu in the tiny-random repo,
                // silu in the released checkpoints); gelu is the exact erf form here
                "cwm" if mkey(mapping, a, "hidden_act").and_then(Value::as_str) == Some("gelu") => {
                    Activation::GeluErf
                }
                _ => Activation::Silu,
            },
            gated_ffn,
            parallel_residual: mkey(mapping, a, "use_parallel_residual")
                .and_then(Value::as_bool)
                // Phi-1/2 is a parallel-residual model in its reference code (one norm feeds
                // attention and FFN, both branches add to the input); llama.cpp's converter
                // writes no key for it and its phi2 graph is parallel too
                // (llama.cpp src/models/phi2.cpp: the FFN reads attn_norm_output), so the
                // default follows it; this converter writes the key explicitly.
                .unwrap_or(matches!(a, "command-r" | "cohere" | "cohere2" | "cohere2_moe" | "falcon" | "phi")),
            post_norms,
            attention_scale,
            global_attention_scale: mfloat(mapping, a, "attention.global_scale")
                .filter(|s| s.is_finite() && *s > 0.0),
            attention_softcap: mfloat(mapping, a, "attn_logit_softcapping"),
            logit_softcap: mfloat(mapping, a, "final_logit_softcapping"),
            sliding_window,
            window_sizes,
            window_pattern,
            window_flags,
            embedding_scale: mfloat(mapping, a, "embedding_scale").unwrap_or(if gemma {
                (hidden as f32).sqrt()
            } else {
                1.0
            }),
            // Granite divides the logits, Cohere multiplies them.
            logit_scale: match (mfloat(mapping, a, "logit_scale"), a) {
                (Some(v), "granite" | "granitemoe" | "granitehybrid") if v != 0.0 => 1.0 / v,
                (Some(v), _) => v,
                (None, _) => 1.0,
            },
            residual_scale: mfloat(mapping, a, "residual_scale").unwrap_or(1.0),
            tied_embeddings: tied,
            moe: match &minimax3 {
                Some(m) => Some(m.moe_config()),
                None => parse_moe(mapping, a, ff, layers)?,
            },
            position_offset: muint(mapping, a, "position_embedding_offset").unwrap_or(0),
            alibi_slopes,
            qkv_clip: mfloat(mapping, a, "attention.clip_qkv").or_else(|| mfloat(mapping, a, "attention.clamp_kqv")),
            embedding_norm: mkey(mapping, a, "embedding_norm")
                .and_then(Value::as_bool)
                .unwrap_or(a == "muse-glimmer"),
            mla,
            indexer,
            mla_q_gate: mkey(mapping, a, "attention.q_gate").and_then(Value::as_bool).unwrap_or(false),
            gated_norm_rank: muint(mapping, a, "gated_norm_rank").unwrap_or(0),
            mla_scales: match (mfloat(mapping, a, "attention.q_lora_scale"), mfloat(mapping, a, "attention.kv_lora_scale")) {
                (Some(q), Some(kv)) => Some((q, kv)),
                _ => None,
            },
            v4,
            nemochonk,
            inkling,
            inkling2,
            minimax3,
            qwen4,
            dory2: if a == "dory2" {
                let need = |name: &str| muint(mapping, a, name).ok_or_else(|| format!("dory2 needs {a}.{name}"));
                let pattern = mkey(mapping, a, "layer_pattern")
                    .and_then(Value::as_str)
                    .ok_or("dory2 needs layer_pattern")?
                    .to_owned();
                let cache = mkey(mapping, a, "recurrent_kv_cache_mode").and_then(Value::as_str).unwrap_or("per_loop");
                if cache != "per_loop" && cache != "last_loop" {
                    return Err("dory2 recurrent_kv_cache_mode must be per_loop or last_loop".into());
                }
                let n_input = need("input_layer_count")?;
                let n_recurrent = need("recurrent_layer_count")?;
                let n_output = need("output_layer_count")?;
                if n_input + n_recurrent + n_output != layers || pattern.len() != layers {
                    return Err("dory2 layer counts do not match block_count".into());
                }
                let hv = need("ssm.time_step_rank")?;
                let inner = need("ssm.inner_size")?;
                if hv == 0 || inner % hv != 0 {
                    return Err("dory2 ssm.inner_size must be a multiple of ssm.time_step_rank".into());
                }
                Some(Dory2Config {
                    n_input,
                    n_recurrent,
                    n_output,
                    n_loops: need("num_loops")?,
                    pattern,
                    n_cond: need("loop_conditioning.hidden_size")?,
                    max_loops: need("loop_conditioning.max_loops")?,
                    adapter_rank: muint(mapping, a, "loop_adapter_rank").unwrap_or(0),
                    input_mixing: mkey(mapping, a, "loop_input_mixing").and_then(Value::as_bool).unwrap_or(false),
                    last_loop_kv: cache == "last_loop",
                    conv_kernel: need("ssm.conv_kernel")?,
                    hk: need("ssm.group_count")?,
                    hv,
                    sk: need("ssm.state_size")?,
                    sv: inner / hv,
                    householder: need("ssm.householder_count")?,
                })
            } else {
                None
            },
            situ: mfloat(mapping, a, "situ_beta")
                .or_else(|| mfloat(mapping, a, "activation.situ_beta"))
                .map(|b| (b, mfloat(mapping, a, "situ_linear_beta").or_else(|| mfloat(mapping, a, "activation.situ_linear_beta")).unwrap_or(0.0))),
            clamp_after_silu: matches!(a, "bailingmoe3" | "step35"),
            attn_res: muint(mapping, a, "attention_residual_block_size").filter(|&n| n > 0),
            longcat_ngram: match (muint(mapping, a, "ngram.neighbor"), muint(mapping, a, "ngram.split"), muint(mapping, a, "ngram.vocab_ratio")) {
                (Some(neighbor), Some(split), Some(ratio)) if neighbor >= 2 && split > 0 => {
                    Some(LongcatNgram { neighbor, split, ratio, eos: muint(mapping, a, "ngram.eos").unwrap_or(2) as i64 })
                }
                _ => None,
            },
            hc: muint(mapping, a, "hc_mult").filter(|&n| n > 0).map(|hc_mult| HcConfig {
                hc_mult,
                magnitude: mfloat(mapping, a, "hc_magnitude"),
                iters: muint(mapping, a, "hc_sinkhorn_iters").unwrap_or(20),
                eps: mfloat(mapping, a, "hc_eps").unwrap_or(1e-6),
                head_mean: mkey(mapping, a, "hc_head_mean").and_then(Value::as_bool).unwrap_or(false),
            }),
            shortconv: parse_shortconv(meta, a, layers)?,
            rglru: parse_rglru(meta, a, layers)?,
            doge: parse_doge(meta, a)?,
            zaya: parse_zaya(meta, a)?,
            xlstm: (a == "xlstm").then(|| XlstmConfig { gate_cap: mfloat(mapping, a, "gate_soft_cap").unwrap_or(15.0), eps: mfloat(mapping, a, "cell_epsilon").unwrap_or(1e-6) }),
            delta: parse_delta(meta, a),
            mamba: parse_mamba(meta, a),
            rwkv: matches!(a, "rwkv6" | "rwkv7" | "rwkv6qwen2")
                .then(|| {
                    let head_size = muint(mapping, a, "wkv.head_size").unwrap_or(64);
                    let kv_heads = muint(mapping, a, "attention.head_count_kv").unwrap_or(0);
                    Some(RwkvConfig {
                        v7: a == "rwkv7",
                        head_size,
                        group_eps: mfloat(mapping, a, "attention.group_norm_epsilon").unwrap_or(1e-5 * 64.0),
                        rescale_every: muint(mapping, a, "rescale_every_n_layers").unwrap_or(0),
                        kv_width: if kv_heads > 0 { kv_heads * head_size } else { muint(mapping, a, "embedding_length").unwrap_or(0) },
                        balance_state: mkey(mapping, a, "rwkv.balance_state").and_then(Value::as_bool).unwrap_or(false),
                        groupnorm_att: mkey(mapping, a, "rwkv.groupnorm_att").and_then(Value::as_bool).unwrap_or(true),
                        gated: mkey(mapping, a, "rwkv.gated").and_then(Value::as_bool).unwrap_or(true),
                    })
                })
                .flatten(),
            mamba1: matches!(a, "mamba" | "jamba")
                .then(|| {
                    Some(Mamba1Config {
                        conv_kernel: muint(mapping, a, "ssm.conv_kernel")?,
                        inner: muint(mapping, a, "ssm.inner_size")?,
                        state: muint(mapping, a, "ssm.state_size")?,
                        rank: muint(mapping, a, "ssm.time_step_rank")?,
                        bc_rms_eps: mfloat(mapping, a, "ssm.dt_b_c_rms_eps").or_else(|| {
                            // llama.cpp Jamba files name no dt_b_c_rms_eps: its graph applies the norms with the
                            // model's RMS eps (build_norm in models/mamba-base.cpp), which transformers also uses
                            // (config.rms_norm_eps for dt/B/C layernorms). Own files write the key explicitly.
                            fllm_checkpoint::gguf_layout::written_by_llama_cpp(meta).then_some(eps)
                        }),
                    })
                })
                .flatten(),
            rope_layers: match mkey(mapping, a, "rope.layer_flags").or_else(|| mkey(mapping, a, "attention.rope_pattern")) {
                Some(Value::Array(values)) if values.len() == layers => values
                    .iter()
                    .map(|v| v.as_bool().or_else(|| v.as_u64().map(|n| n != 0)))
                    .collect(),
                // llama.cpp's Granite files switch the rotary embedding off with this key (Granite 4 hybrids have no position encoding)
                _ if matches!(a, "granite" | "granitemoe" | "granitehybrid") && mkey(mapping, a, "rope.scaling.finetuned").and_then(Value::as_bool) == Some(false) => {
                    Some(vec![false; layers])
                }
                // llama.cpp's Baichuan loader enables rotary positions only for the released 7B
                // shape (32 layers; `load_arch_hparams` in src/models/baichuan.cpp): the 13B shape
                // (40 layers) uses ALiBi instead, and any other layer count gets neither. Files of
                // this converter and direct loads name the variant with `rope.layer_flags` above,
                // so only llama.cpp files (no such key) take this rule.
                _ if a == "baichuan"
                    && fllm_checkpoint::gguf_layout::written_by_llama_cpp(meta)
                    && layers != 32 =>
                {
                    Some(vec![false; layers])
                }
                // A file that carries ALiBi slopes (or names only the maximum bias)
                // positions its attention with the bias; rotating it as well would
                // move every key twice. Files of this converter write the flags
                // above, llama.cpp's MPT files do not.
                _ if has_alibi => Some(vec![false; layers]),
                _ => None,
            },
            layer_rope_bases: match mkey(mapping, a, "rope.layer_bases") {
                Some(Value::Array(values)) if values.len() == layers => values.iter().map(|v| v.as_f64().map(|f| f as f32)).collect(),
                _ => None,
            },
            qk_norm_after_rope: mkey(mapping, a, "attention.qk_norm_after_rope")
                .and_then(Value::as_bool)
                .unwrap_or(matches!(a, "hunyuan-dense" | "hunyuan-moe")
                    // llama.cpp's llama4 graph RMS-normalises Q/K after rotary unless the model is the 128-expert type (`use_kq_norm = type != LLM_TYPE_17B_128E`); its converter writes no key and no norm tensors
                    || (a == "llama4" && muint(mapping, a, "expert_count") != Some(128))),
            // llama.cpp's llama4 loader hardcodes the temperature tuning (scale 0.1, floor 8192, offset 1, NoPE layers only)
            // unless the file says sliding_window = 0; its converter writes none of these keys
            temperature_offset: muint(mapping, a, "attention.temperature_offset")
                .unwrap_or(if a == "llama4" && muint(mapping, a, "attention.sliding_window") != Some(0) { 1 } else { 0 }),
            temperature_nope_only: mkey(mapping, a, "attention.temperature_nope_only")
                .and_then(Value::as_bool)
                .unwrap_or(a == "llama4" && muint(mapping, a, "attention.sliding_window") != Some(0)),
            attention_chunk: muint(mapping, a, "attention.chunk_size")
                .or_else(|| (a == "llama4" && muint(mapping, a, "attention.sliding_window") != Some(0)).then_some(8192)),
            attn_gate: if is_k2(a) {
                AttnGate::Softplus(std::f32::consts::LN_2)
            } else if matches!(a, "laguna" | "step35") && !mkey(mapping, a, "attention.gate_sigmoid").and_then(Value::as_bool).unwrap_or(a == "step35") {
                // Laguna gates with softplus; Step-3.5 files (same layers) say `attention.gate_sigmoid`
                AttnGate::Softplus(1.0)
            } else {
                AttnGate::Sigmoid
            },
            gate_per_element: mkey(mapping, a, "attention.gate_per_element")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            num_loops: muint(mapping, a, "num_loops").unwrap_or(1).max(1),
            skip_loop_final_norm: mkey(mapping, a, "skip_loop_final_norm")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            hybrid: crate::hybrid_config::parse(meta, a, layers)?,
            value_experts: muint(mapping, a, "attention.value_expert_count")
                .filter(|&n| n > 0)
                .map(|count| ValueExperts {
                    count,
                    used: muint(mapping, a, "attention.value_expert_used_count").unwrap_or(1).clamp(1, count),
                }),
            attn_temperature: mfloat(mapping, a, "attention.temperature_beta")
                .or_else(|| mfloat(mapping, a, "attention.temperature_scale"))
                .or_else(|| (a == "llama4" && muint(mapping, a, "attention.sliding_window") != Some(0)).then_some(0.1f32))
                .map(|beta| {
                (
                    beta,
                    // llama.cpp's Mistral3 graph floors the position by the YaRN original context
                    // (`n_attn_temp_floor_scale = n_ctx_orig_yarn`); files of this converter name
                    // the floor explicitly. The 8192 default is the Llama 4 key's own convention.
                    muint(mapping, a, "attention.temperature_context")
                        .or(muint(mapping, a, "rope.scaling.original_context_length"))
                        .unwrap_or(8192),
                )
            }),
            layer_geoms,
            value_norm: matches!(a, "gemma4" | "gemma3n"),
            value_scale: mfloat(mapping, a, "attention.value_scale").unwrap_or(1.0),
            bitnet_activation_quant: mkey(mapping, a, "bitnet_activation_quant").and_then(Value::as_bool) == Some(true)
                || mkey(mapping, a, "bitnet_activation_quant").and_then(Value::as_u64) == Some(1),
            gemma: gemma_cfg,
            nanochat: nanochat_cfg,
            kv_conv_window: muint(mapping, a, "attention.conv_window").unwrap_or(0),
            causal: key(meta, a, "attention.causal").and_then(Value::as_bool).unwrap_or(true),
            head_norm_rows: (a == "baichuan" || a == "baichuan_m1")
                && !fllm_checkpoint::gguf_layout::written_by_llama_cpp(meta)
                && mkey(mapping, a, "output.norm_rows").and_then(Value::as_bool).unwrap_or(false),
        };
        if cfg.num_loops > 1 {
            if !cfg.uniform_geometry() {
                return Err("looped transformers (num_loops > 1) do not support per-layer KV geometries".into());
            }
            if cfg.v4.is_some()
                || cfg.inkling.is_some()
                || cfg.inkling2.is_some()
                || cfg.minimax3.is_some()
                || cfg.qwen4.is_some()
                || cfg.hc.is_some()
                || cfg.hybrid.stateful()
                || cfg.delta.is_some()
                || cfg.mamba.is_some()
                || cfg.mamba1.is_some()
                || cfg.rwkv.is_some()
                || cfg.shortconv.is_some()
                || cfg.rglru.is_some()
                || cfg.doge.is_some()
                || cfg.zaya.is_some()
                || cfg.xlstm.is_some()
                || cfg.attn_res.is_some()
                || cfg.gemma.is_some()
            {
                return Err("looped transformers (num_loops > 1) only support standard transformer layers".into());
            }
        }
        Ok(cfg)
    }

    /// Query heads of `layer`.
    pub fn layer_heads(&self, layer: usize) -> usize {
        self.layer_geoms.as_ref().and_then(|g| g.get(layer)).map_or(self.heads, |g| g.heads)
    }

    /// Key / value heads of `layer` (the geometry of the cache it reads).
    pub fn layer_kv_heads(&self, layer: usize) -> usize {
        self.layer_geoms.as_ref().and_then(|g| g.get(layer)).map_or(self.kv_heads, |g| g.kv_heads)
    }

    /// Per-head query / key width of `layer`.
    pub fn layer_head_dim(&self, layer: usize) -> usize {
        self.layer_geoms.as_ref().and_then(|g| g.get(layer)).map_or(self.head_dim, |g| g.head_dim)
    }

    /// Per-head value width of `layer`.
    pub fn layer_value_dim(&self, layer: usize) -> usize {
        self.layer_geoms.as_ref().and_then(|g| g.get(layer)).map_or(self.value_dim, |g| g.value_dim)
    }

    /// Feed-forward width of `layer`.
    pub fn layer_ff(&self, layer: usize) -> usize {
        self.layer_geoms.as_ref().and_then(|g| g.get(layer)).map_or(self.ff, |g| g.ff)
    }

    /// The earlier layer whose cache `layer` reads instead of writing its own.
    pub fn layer_kv_source(&self, layer: usize) -> Option<usize> {
        self.layer_geoms.as_ref().and_then(|g| g.get(layer)).and_then(|g| g.kv_source)
    }

    /// Rotating head dimensions of `layer`.
    pub fn layer_rope_dims(&self, layer: usize) -> usize {
        match (self.rope.local_dims, self.layer_window(layer)) {
            (Some(dims), Some(_)) => dims,
            _ => self.rope.dims,
        }
    }

    /// Every layer has the same attention geometry and owns its cache (the original single-geometry layout).
    pub fn uniform_geometry(&self) -> bool {
        self.layer_geoms.is_none()
    }

    /// Total virtual KV-cache layers (`layers * num_loops`), giving each loop pass its own KV slots.
    pub fn kv_layers(&self) -> usize {
        self.layers.saturating_mul(self.num_loops.max(1))
    }

    /// Chunked attention applies to the layers that rotate.
    pub fn layer_chunk(&self, layer: usize) -> Option<usize> {
        self.attention_chunk.filter(|_| self.layer_rotates(layer))
    }

    /// Whether `layer` applies rotary embeddings.
    pub fn layer_rotates(&self, layer: usize) -> bool {
        match &self.rope_layers {
            Some(flags) => flags.get(layer).copied().unwrap_or(true),
            None => match self.arch.as_str() {
                "smollm3" => !(layer + 1).is_multiple_of(4),
                // architectures whose attention carries no rotary embedding in llama.cpp's graph
                // (learned positions or ALiBi instead; files of this converter mark it with
                // rope.layer_flags, llama.cpp files rely on the architecture)
                "nemotron_h" | "nemotron_h_moe" | "bloom" | "gpt2" | "mpt" | "jamba" | "starcoder" | "opt" => false,
                // Muse Glimmer: the global-attention layers have no position encoding
                "muse-glimmer" if self.sliding_window.is_some() => self.layer_window(layer).is_some(),
                "exaone4" | "exaone_moe" | "cohere2" | "cohere2_moe" if self.sliding_window.is_some() => {
                    self.layer_window(layer).is_some()
                }
                _ => true,
            },
        }
    }

    /// Attention scale for `layer`; applies `global_attention_scale` on non-windowed/NoPE global layers when set.
    pub fn layer_attention_scale(&self, layer: usize) -> Option<f32> {
        if let Some(scale) = self.global_attention_scale {
            if self.layer_window(layer).is_none() && (self.window_flags.is_some() || !self.layer_rotates(layer)) {
                return Some(scale / (self.layer_head_dim(layer) as f32).sqrt());
            }
        }
        self.attention_scale
    }

    /// Whether `layer` attends only to the last `sliding_window` positions.
    pub fn layer_window(&self, layer: usize) -> Option<usize> {
        if let Some(sizes) = &self.window_sizes {
            return sizes.get(layer).copied().flatten();
        }
        let window = self.sliding_window?;
        if let Some(flags) = &self.window_flags {
            return flags.get(layer).copied().unwrap_or(false).then_some(window);
        }
        (self.window_pattern <= 1 || layer % self.window_pattern < self.window_pattern - 1)
            .then_some(window)
    }
}

/// One value per layer when the key holds an array of exactly `layers` unsigned integers.
fn per_layer(meta: &Map<String, Value>, arch: &str, name: &str, layers: usize) -> Option<Vec<usize>> {
    match key(meta, arch, name)? {
        Value::Array(values) if values.len() == layers => {
            values.iter().map(|v| v.as_u64().map(|n| n as usize)).collect()
        }
        _ => None,
    }
}

/// Per-layer attention geometry.
///
/// Keys (llama.cpp names where they exist): `attention.head_count` / `attention.head_count_kv` /
/// `feed_forward_length` as arrays with one entry per layer; `attention.key_length` and
/// `attention.value_length` for the global layers and `attention.key_length_swa` /
/// `attention.value_length_swa` for the sliding-window layers; `attention.shared_kv_layers`: the last n
/// layers reuse the cache of the last earlier layer of the same kind. Returns `None` when all layers agree.
fn parse_geometry(
    meta: &Map<String, Value>,
    arch: &str,
    layers: usize,
    base: (usize, usize, usize, usize, usize),
    sliding: impl Fn(usize) -> bool,
) -> Result<Option<Vec<LayerGeom>>, String> {
    let (heads, kv_heads, head_dim, value_dim, ff) = base;
    let heads_l = per_layer(meta, arch, "attention.head_count", layers);
    let kv_l = per_layer(meta, arch, "attention.head_count_kv", layers);
    let ff_l = per_layer(meta, arch, "feed_forward_length", layers);
    let key_swa = uint(meta, arch, "attention.key_length_swa");
    let value_swa = uint(meta, arch, "attention.value_length_swa");
    let shared = uint(meta, arch, "attention.shared_kv_layers").unwrap_or(0);
    let differs = |values: &Option<Vec<usize>>| {
        values.as_ref().is_some_and(|v| v.iter().all(|&n| n > 0) && v.iter().any(|&n| n != v[0]))
    };
    let gemma = matches!(arch, "gemma4" | "gemma3n");
    if !(gemma || key_swa.is_some() || value_swa.is_some() || shared > 0 || differs(&heads_l) || differs(&kv_l) || differs(&ff_l)) {
        return Ok(None);
    }
    if shared >= layers {
        return Err(format!("{arch}: shared_kv_layers {shared} leaves no layer with its own cache"));
    }
    let own = layers - shared;
    let mut geoms: Vec<LayerGeom> = Vec::with_capacity(layers);
    for l in 0..layers {
        let swa = sliding(l);
        let mut g = LayerGeom {
            heads: heads_l.as_ref().map_or(heads, |v| v[l]),
            kv_heads: kv_l.as_ref().map_or(kv_heads, |v| v[l]),
            head_dim: if swa { key_swa.unwrap_or(head_dim) } else { head_dim },
            value_dim: if swa { value_swa.or(key_swa).unwrap_or(value_dim) } else { value_dim },
            kv_source: None,
            ff: ff_l.as_ref().map_or(ff, |v| v[l]),
        };
        if l >= own {
            let source = (0..own)
                .rev()
                .find(|&s| sliding(s) == swa)
                .ok_or_else(|| format!("{arch}: layer {l} has no earlier layer of its kind to share a cache with"))?;
            g.kv_heads = geoms[source].kv_heads;
            g.head_dim = geoms[source].head_dim;
            g.value_dim = geoms[source].value_dim;
            g.kv_source = Some(source);
        }
        if g.heads == 0 || g.head_dim == 0 || g.value_dim == 0 || (g.kv_heads != 0 && !g.heads.is_multiple_of(g.kv_heads)) {
            return Err(format!(
                "{arch}: layer {l} has invalid attention geometry ({} heads, {} KV heads, key {}, value {})",
                g.heads, g.kv_heads, g.head_dim, g.value_dim
            ));
        }
        geoms.push(g);
    }
    Ok(Some(geoms))
}

/// Gemma 4 / Gemma 3n extras: `embedding_length_per_layer_input`, `altup.num_inputs`, `altup.active_idx`,
/// `altup.coef_clip`, `altup.correct_scale`, `laurel_rank`, `activation_sparsity_scale` (per layer).
/// nanochat of the authors' gpt.py family, recognised by its tensors: the scalar set
/// (`resid_lambdas.weight`, `x0_lambdas.weight`, `smear_gate.weight`,
/// `smear_lambda.weight`, `backout_lambda.weight`) and the value embeddings either
/// appear together or the file is refused, never silently answered without them. The
/// sliding layers of the window pattern get ceil(sequence_len / 4) rounded up to a
/// multiple of 128, the final layer is always full, exactly as the authors compute it.
/// Returns the config and, for a pattern with sliding layers, the (window, flags) pair
/// the caller stores in `sliding_window` / `window_flags`.
#[allow(clippy::type_complexity)]
fn parse_nanochat(
    meta: &Map<String, Value>,
    arch: &str,
    mapping: &MappedGguf,
    layers: usize,
) -> Result<(Option<NanoChatConfig>, Option<(usize, Vec<bool>)>), String> {
    if arch != "nanochat" {
        return Ok((None, None));
    }
    let scalars = [
        "resid_lambdas.weight",
        "x0_lambdas.weight",
        "smear_gate.weight",
        "smear_lambda.weight",
        "backout_lambda.weight",
    ];
    let present: Vec<bool> = scalars.iter().map(|n| has(mapping, n)).collect();
    let value_layers: Vec<bool> = (0..layers)
        .map(|i| has(mapping, &format!("value_embeds.{i}.weight")))
        .collect();
    if !present.iter().any(|p| *p) && !value_layers.iter().any(|v| *v) {
        return Ok((None, None));
    }
    if !present.iter().all(|p| *p) {
        let missing: Vec<&str> = scalars
            .iter()
            .zip(&present)
            .filter(|(_, p)| !**p)
            .map(|(n, _)| *n)
            .collect();
        return Err(format!(
            "nanochat file carries part of the gpt.py scalar set (missing {}); refusing it instead of answering without those tensors",
            missing.join(", ")
        ));
    }
    // value layers come in pairs: a gate without its embedding (or the reverse) is broken
    for (i, &has_ve) in value_layers.iter().enumerate() {
        let gate = has(mapping, &format!("blk.{i}.attn_ve_gate.weight"));
        if gate != has_ve {
            return Err(format!(
                "nanochat layer {i} carries {} value gate but {} the value embedding; refusing the file",
                if gate { "a" } else { "no" },
                if has_ve { "has" } else { "lacks" }
            ));
        }
    }
    let read_vec = |name: &str, size: usize| -> Result<Vec<f32>, String> {
        let t = crate::compute::Tensor::load(mapping, name)?;
        if t.data.len() < size {
            return Err(format!("nanochat tensor {name} has {} values, expected at least {size}", t.data.len()));
        }
        // a trimmed checkpoint can carry the full-length vector of the released file;
        // the authors' GPT takes the first `n_layer` entries
        Ok(t.data[..size].to_vec())
    };
    let resid = read_vec("resid_lambdas.weight", layers)?;
    let x0 = read_vec("x0_lambdas.weight", layers)?;
    let smear_lambda = read_vec("smear_lambda.weight", 1)?[0];
    let backout = read_vec("backout_lambda.weight", 1)?[0];
    // the smear gate reads the first 24 channels of the normed embeddings
    let smear_gate = crate::compute::Tensor::load(mapping, "smear_gate.weight")?;
    if smear_gate.shape.first().copied().unwrap_or(0) != 24 {
        return Err(format!(
            "nanochat smear_gate.weight reads {} channels, expected 24",
            smear_gate.shape.first().copied().unwrap_or(0)
        ));
    }
    let ve_gate_channels = match value_layers.iter().position(|v| *v) {
        None => 0,
        Some(i) => {
            let t = crate::compute::Tensor::load(mapping, &format!("blk.{i}.attn_ve_gate.weight"))?;
            let channels = t.shape.first().copied().unwrap_or(0);
            if channels == 0 || channels > 24 {
                return Err(format!("nanochat value gate of layer {i} reads {channels} channels"));
            }
            channels
        }
    };
    // window pattern: characters tile over the layers, the final layer is always full
    let window = match key(meta, arch, "attention.window_pattern").and_then(Value::as_str) {
        None => None,
        Some("") => None,
        Some(pattern) => {
            let sequence = uint(meta, arch, "context_length").unwrap_or(0);
            if sequence == 0 {
                return Err("nanochat names a window_pattern without a context length".into());
            }
            let short = sequence.div_ceil(4).div_ceil(128) * 128;
            let mut flags = vec![false; layers];
            for (i, flag) in flags.iter_mut().enumerate() {
                match pattern.as_bytes()[i % pattern.len()] {
                    b'L' | b'l' => {}
                    b'S' | b's' => *flag = true,
                    other => {
                        return Err(format!(
                            "nanochat window_pattern character {:?} is not S or L",
                            other as char
                        ))
                    }
                }
            }
            if layers > 0 {
                flags[layers - 1] = false;
            }
            flags.iter().any(|f| *f).then_some((short, flags))
        }
    };
    Ok((
        Some(NanoChatConfig {
            resid,
            x0,
            smear_lambda,
            value_layers,
            ve_gate_channels,
            backout,
            window: window.as_ref().map(|(w, _)| *w),
        }),
        window,
    ))
}

fn parse_gemma(meta: &Map<String, Value>, arch: &str, mapping: &MappedGguf, layers: usize) -> Option<GemmaConfig> {
    if !matches!(arch, "gemma4" | "gemma3n") {
        return None;
    }
    Some(GemmaConfig {
        ple_dim: uint(meta, arch, "embedding_length_per_layer_input").unwrap_or(0),
        layer_scalar: has(mapping, "blk.0.layer_output_scale.weight"),
        altup_inputs: uint(meta, arch, "altup.num_inputs").unwrap_or(0),
        altup_active: uint(meta, arch, "altup.active_idx").unwrap_or(0),
        altup_coef_clip: float(meta, arch, "altup.coef_clip"),
        altup_correct_scale: key(meta, arch, "altup.correct_scale").and_then(Value::as_bool).unwrap_or(true),
        laurel_rank: uint(meta, arch, "laurel_rank").unwrap_or(0),
        sparsity: match key(meta, arch, "activation_sparsity_scale") {
            Some(Value::Array(values)) if values.len() == layers => {
                values.iter().map(|v| v.as_f64().unwrap_or(0.0) as f32).collect()
            }
            _ => Vec::new(),
        },
    })
}

pub(crate) fn is_k2(arch: &str) -> bool {
    matches!(arch, "k2_horizon" | "k2-horizon" | "k2horizon" | "k2")
}

fn parse_shortconv(
    meta: &Map<String, Value>,
    arch: &str,
    layers: usize,
) -> Result<Option<ShortConvConfig>, String> {
    if !matches!(arch, "lfm2" | "lfm2moe") {
        return Ok(None);
    }
    let kernel = uint(meta, arch, "shortconv.kernel").ok_or("missing LFM2 shortconv.kernel")?;
    if kernel == 0 {
        return Err("LFM2 shortconv.kernel must be positive".into());
    }
    let flags = key(meta, arch, "shortconv.layer_flags")
        .and_then(Value::as_array)
        .ok_or("missing LFM2 shortconv.layer_flags")?;
    let flags = flags
        .iter()
        .map(|v| {
            v.as_bool()
                .ok_or("LFM2 shortconv.layer_flags must be booleans")
        })
        .collect::<Result<Vec<_>, _>>()?;
    if flags.len() != layers {
        return Err("LFM2 shortconv.layer_flags length differs from block_count".into());
    }
    Ok(Some(ShortConvConfig {
        kernel,
        layers: flags,
    }))
}

fn parse_zaya(meta: &Map<String, Value>, arch: &str) -> Result<Option<ZayaConfig>, String> {
    if arch != "zaya" {
        return Ok(None);
    }
    let kernels = key(meta, arch, "attention.cca_kernels").and_then(Value::as_array).ok_or("missing ZAYA attention.cca_kernels")?;
    let (k0, k1) = match (kernels.first().and_then(Value::as_u64), kernels.get(1).and_then(Value::as_u64)) {
        (Some(a), Some(b)) if a > 0 && b > 0 => (a as usize, b as usize),
        _ => return Err("invalid ZAYA attention.cca_kernels".into()),
    };
    let router = uint(meta, arch, "router.hidden_size").ok_or("missing ZAYA router.hidden_size")?;
    Ok(Some(ZayaConfig { k0, k1, router }))
}

fn parse_doge(meta: &Map<String, Value>, arch: &str) -> Result<Option<DogeConfig>, String> {
    if arch != "doge" {
        return Ok(None);
    }
    let keep = uint(meta, arch, "attention.keep_window_size").ok_or("missing Doge attention.keep_window_size")?;
    let experts = uint(meta, arch, "expert_count").unwrap_or(0);
    let top_k = uint(meta, arch, "expert_used_count").unwrap_or(0);
    if keep == 0 || (experts > 0 && (top_k == 0 || top_k > (experts as f64).sqrt().floor() as usize * (experts as f64).sqrt().floor() as usize)) {
        return Err("invalid Doge keep_window_size or expert counts".into());
    }
    Ok(Some(DogeConfig { keep, experts, top_k, norm_topk: key(meta, arch, "norm_topk_prob").and_then(Value::as_bool).unwrap_or(false) }))
}

fn parse_rglru(meta: &Map<String, Value>, arch: &str, layers: usize) -> Result<Option<RgLruConfig>, String> {
    if arch != "recurrent_gemma" {
        return Ok(None);
    }
    let width = uint(meta, arch, "rglru.width").ok_or("missing RecurrentGemma rglru.width")?;
    let kernel = uint(meta, arch, "rglru.kernel").ok_or("missing RecurrentGemma rglru.kernel")?;
    let blocks = uint(meta, arch, "rglru.blocks").ok_or("missing RecurrentGemma rglru.blocks")?;
    if width == 0 || kernel == 0 || blocks == 0 || !width.is_multiple_of(blocks) {
        return Err("RecurrentGemma rglru width, kernel and blocks must be positive and the width a multiple of the blocks".into());
    }
    let flags = key(meta, arch, "rglru.layer_flags")
        .and_then(Value::as_array)
        .ok_or("missing RecurrentGemma rglru.layer_flags")?
        .iter()
        .map(|v| v.as_bool().ok_or("RecurrentGemma rglru.layer_flags must be booleans"))
        .collect::<Result<Vec<_>, _>>()?;
    if flags.len() != layers {
        return Err("RecurrentGemma rglru.layer_flags length differs from block_count".into());
    }
    Ok(Some(RgLruConfig { width, kernel, blocks, layers: flags }))
}

fn parse_mamba(meta: &Map<String, Value>, arch: &str) -> Option<MambaConfig> {
    if !matches!(arch, "mamba2" | "granitehybrid" | "bamba" | "nemotron_h" | "nemotron_h_moe" | "falcon-h1" | "zamba2") {
        return None;
    }
    let groups = uint(meta, arch, "ssm.group_count").unwrap_or(1).max(1);
    Some(MambaConfig {
        conv_kernel: uint(meta, arch, "ssm.conv_kernel")?,
        inner: uint(meta, arch, "ssm.inner_size")?,
        state: uint(meta, arch, "ssm.state_size")?,
        heads: uint(meta, arch, "ssm.time_step_rank")?,
        groups,
        // the gated norm of these models always runs over the groups of the mixer; earlier files of
        // this converter name one group by mistake
        norm_groups: if matches!(arch, "mamba2" | "granitehybrid" | "bamba") { groups } else { uint(meta, arch, "ssm.norm_groups").unwrap_or(groups) },
        // Nemotron-H clamps dt only to time_step_limit (default (0, inf)) in transformers;
        // earlier fLLM conversions wrote the config's init-only time_step_min (0.001) into
        // this slot, so files of this arch carry the key without meaning it: ignore both
        // keys here (every released config has the (0, inf) limit, old files included).
        step_min: if matches!(arch, "nemotron_h" | "nemotron_h_moe") { 0.0 } else { float(meta, arch, "ssm.time_step_min").unwrap_or(0.0) },
        step_max: if matches!(arch, "nemotron_h" | "nemotron_h_moe") { f32::INFINITY } else { float(meta, arch, "ssm.time_step_max").unwrap_or(f32::INFINITY) },
        norm_eps: float(meta, arch, "ssm.norm_eps"),
        norm: match uint(meta, arch, "ssm.norm_mode") {
            Some(1) => MambaNorm::NoNorm,
            Some(2) => MambaNorm::NormThenGate,
            _ => MambaNorm::GateThenNorm,
        },
    })
}

#[cfg(test)]
mod tiled_heads_tests {
    use super::*;
    fn delta(arch: &str) -> Option<DeltaConfig> {
        let mut meta = serde_json::Map::new();
        let mut put = |k: &str, v: u64| {
            meta.insert(format!("{arch}.{k}"), Value::from(v));
        };
        put("ssm.conv_kernel", 4);
        put("ssm.group_count", 16);
        put("ssm.time_step_rank", 32);
        put("ssm.state_size", 128);
        put("ssm.inner_size", 4096);
        parse_delta(&meta, arch)
    }

    /// The grouping comes from the architecture alone, exactly as the two call sites that
    /// used `arch.starts_with("qwen35")` before did: llama.cpp files (arch `qwen35` and
    /// `qwen35moe`) tile the value heads, converted and HF files (`qwen3next`, and the
    /// other delta arch `olmo_hybrid`) group them. No file changes behaviour.
    #[test]
    fn tiled_heads_matches_the_arch_rule() {
        assert_eq!(delta("qwen35").map(|d| d.tiled_heads), Some(true));
        assert_eq!(delta("qwen35moe").map(|d| d.tiled_heads), Some(true));
        assert_eq!(delta("qwen3next").map(|d| d.tiled_heads), Some(false));
        assert_eq!(delta("olmo_hybrid").map(|d| d.tiled_heads), Some(false));
        assert_eq!(delta("llama"), None);
    }
}

fn parse_delta(meta: &Map<String, Value>, arch: &str) -> Option<DeltaConfig> {
    if !matches!(arch, "qwen3next" | "qwen35" | "qwen35moe" | "olmo_hybrid") {
        return None;
    }
    let v_heads = uint(meta, arch, "ssm.time_step_rank")?;
    Some(DeltaConfig {
        conv_kernel: uint(meta, arch, "ssm.conv_kernel")?,
        k_heads: uint(meta, arch, "ssm.group_count")?,
        v_heads,
        k_dim: uint(meta, arch, "ssm.state_size")?,
        v_dim: uint(meta, arch, "ssm.inner_size")? / v_heads.max(1),
        beta_scale: float(meta, arch, "ssm.beta_scale").unwrap_or(1.0),
        norm_eps: float(meta, arch, "ssm.norm_eps"),
        sigmoid_gate: key(meta, arch, "delta.gate_sigmoid").and_then(Value::as_bool).unwrap_or(false),
        // llama.cpp writes these models as arch `qwen35`/`qwen35moe` with tiled heads; the
        // converter (and every HF checkpoint) writes arch `qwen3next` with grouped heads.
        // Tiled order permutes the value heads as [ratio][key head] in the gate rows, the
        // value rows of qkv and of the convolution, the beta/alpha rows, A and dt, and the
        // out-projection columns, consistently: the recurrence pairs value head j with key
        // head j % key_heads and the gate stream is read in the same order, so no other
        // permutation is needed.
        tiled_heads: arch.starts_with("qwen35"),
    })
}

fn parse_moe(mapping: &MappedGguf, arch: &str, ff: usize, layers: usize) -> Result<Option<MoeConfig>, String> {
    let meta = &mapping.index().metadata;
    let experts = uint(meta, arch, "expert_count").unwrap_or(0);
    if experts == 0 {
        return Ok(None);
    }
    let used = uint(meta, arch, "expert_used_count").ok_or("missing expert_used_count")?;
    if used == 0 || used > experts {
        return Err(format!(
            "{arch}: invalid expert_used_count {used} of {experts}"
        ));
    }
    // Per-layer arrays (NemoChonk): the first non-zero entry is the expert width.
    let expert_ff = match key(meta, arch, "expert_feed_forward_length") {
        Some(Value::Array(values)) => values
            .iter()
            .filter_map(Value::as_u64)
            .find(|&v| v > 0)
            .map(|v| v as usize)
            .unwrap_or(ff),
        _ => uint(meta, arch, "expert_feed_forward_length").unwrap_or(ff),
    };
    let shared_rows = mapping
        .index()
        .tensors
        .iter()
        .find(|t| t.name.ends_with(".ffn_up_shexp.weight"))
        .map(|t| t.dimensions.iter().skip(1).product::<u64>() as usize);
    let gating = match uint(meta, arch, "expert_gating_func") {
        Some(2) => Gating::Sigmoid,
        Some(4) => Gating::SqrtSoftplus,
        Some(3) => Gating::SparseMixer {
            jitter_eps: float(meta, arch, "expert_router_jitter_noise").unwrap_or(0.01),
        },
        // llama.cpp defaults K2 Horizon and Inkling2 to sigmoid scores with normalization
        None if is_k2(arch) || matches!(arch, "inkling2" | "inkling2_loop") => Gating::Sigmoid,
        // the exaone-moe converter writes no gating key; transformers scores it with sigmoid (`scores = router_logits.sigmoid()`)
        None if arch == "exaone_moe" => Gating::Sigmoid,
        // llama.cpp's llama4 graph hardcodes sigmoid scoring and its converter writes no gating key
        None if arch == "llama4" => Gating::Sigmoid,
        // Nemotron-H routes with sigmoid scores (its converter writes no gating key, the graph
        // passes LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID); files of this converter write the key.
        None if matches!(arch, "nemotron_h" | "nemotron_h_moe") => Gating::Sigmoid,
        // llama.cpp's OLMoE graph scores with softmax and never renormalises, and its
        // converter writes no gating key for it either
        None if arch == "olmoe" => Gating::Softmax,
        _ => Gating::Softmax,
    };
    // Mixtral-style (llama arch) models always renormalise; others say so in the metadata.
    // llama.cpp's Qwen3-MoE and Qwen3.5 graphs renormalise unconditionally (their converters
    // never write the key; `qwen35moe.cpp` passes `norm_w = true` to `build_moe_ffn`),
    // while Qwen2-MoE and OLMoE graphs never do; the missing key therefore means renormalise
    // for qwen3moe/qwen35moe/qwen35 and not for the others.
    let normalize = key(meta, arch, "expert_weights_norm")
        .and_then(Value::as_bool)
        // llama.cpp hardcodes norm_w=true for the qwen3vlmoe graph (also used by clef-omni, aliased to qwen3moe),
        // for ernie4_5moe (`ernie4-5-moe.cpp` passes true with softmax) and for hunyuan-moe (`hunyuan-moe.cpp` passes true)
        .unwrap_or(matches!(arch, "llama" | "mistral" | "granitemoe" | "gpt-oss" | "inkling2" | "inkling2_loop" | "qwen3moe" | "qwen35moe" | "qwen35" | "minimax-m2" | "ernie4_5moe" | "hunyuan-moe" | "phimoe" | "lfm2moe")); // gpt-oss: softmax over the selected logits; phimoe: the phi3 graph phimoe reuses passes norm_w=true; lfm2moe: llama.cpp's LFM graph passes norm_w=true (build_lfm_moe_ffn) and its converter writes no key; transformers renormalises when norm_topk_prob is set (released checkpoints set it with scale 1.0)
    let weight_norm_p = if arch == "dbrx" {
        // The choice follows the file: this converter writes the reference model's p
        // (its config's `moe_normalize_expert_weights`, 2.0 for the released DBRX);
        // llama.cpp's DBRX graph divides the top-k weights by their sum and its
        // converter writes no key (llama-graph.cpp build_moe_ffn, norm_w branch),
        // which is the p=1 norm, so a file without the key uses 1.0.
        Some(float(meta, arch, "expert_weights_norm_p").unwrap_or(1.0))
    } else {
        None
    };
    if weight_norm_p.is_some_and(|p| !p.is_finite() || p <= 0.0) {
        return Err("DBRX expert_weights_norm_p must be finite and positive".into());
    }
    let clamp_val = key(meta, arch, "expert_swiglu_clamp").or_else(|| key(meta, arch, "swiglu_clamp_exp"));
    let (swiglu_clamp, layer_swiglu_clamp) = match clamp_val {
        Some(Value::Array(values)) => {
            let per_layer: Vec<Option<f32>> = (0..layers)
                .map(|i| values.get(i).and_then(Value::as_f64).map(|f| f as f32).filter(|f| f.is_finite() && *f > 0.0))
                .collect();
            if per_layer.iter().all(Option::is_none) {
                (None, Vec::new())
            } else {
                let uniform = per_layer.first().copied().flatten().filter(|first| per_layer.iter().all(|v| *v == Some(*first)));
                (uniform, per_layer)
            }
        }
        Some(v) => (v.as_f64().map(|f| f as f32).filter(|f| f.is_finite() && *f > 0.0), Vec::new()),
        None => (None, Vec::new()),
    };
    let clamp_shared_val = key(meta, arch, "expert_swiglu_clamp_shared").or_else(|| key(meta, arch, "swiglu_clamp_shexp"));
    let (swiglu_clamp_shared, layer_swiglu_clamp_shared) = match clamp_shared_val {
        Some(Value::Array(values)) => {
            let per_layer: Vec<Option<f32>> = (0..layers)
                .map(|i| match values.get(i) {
                    Some(Value::Bool(true)) => {
                        if layer_swiglu_clamp.is_empty() {
                            swiglu_clamp
                        } else {
                            layer_swiglu_clamp.get(i).copied().flatten()
                        }
                    }
                    Some(Value::Bool(false)) | None => None,
                    Some(v) => v.as_f64().map(|f| f as f32).filter(|f| f.is_finite() && *f > 0.0),
                })
                .collect();
            if per_layer.iter().all(Option::is_none) {
                (false, Vec::new())
            } else {
                (true, per_layer)
            }
        }
        Some(Value::Bool(b)) => (*b, Vec::new()),
        Some(v) => match v.as_f64().map(|f| f as f32).filter(|f| f.is_finite() && *f > 0.0) {
            Some(limit) => (true, vec![Some(limit); layers]),
            None => (false, Vec::new()),
        },
        None => (true, Vec::new()),
    };
    Ok(Some(MoeConfig {
        experts,
        used,
        expert_ff,
        gating,
        normalize,
        weight_norm_p,
        weight_scale: float(meta, arch, "expert_weights_scale").unwrap_or(1.0),
        shared: uint(meta, arch, "expert_shared_count")
            .unwrap_or(usize::from(shared_rows.is_some())),
        shared_ff: shared_rows.unwrap_or(0),
        dense_layers: uint(meta, arch, "leading_dense_block_count").unwrap_or(0),
        groups: uint(meta, arch, "expert_group_count").unwrap_or(1),
        groups_used: uint(meta, arch, "expert_group_used_count").unwrap_or(1),
        input_scaled: key(meta, arch, "expert_weights_apply_to_input")
            .and_then(Value::as_bool)
            // llama.cpp's graph applies the router weights to the expert input for llama4 (`weight_before_ffn`); its converter writes no key
            .unwrap_or(arch == "llama4"),
        // Group ranking: DeepSeek-V2 ranks groups by their best score, V3 by the sum of the
        // two best. llama.cpp's graph always uses the sum, and its converter stores the MLA
        // down-projections split (attn_k_b/attn_v_b) for that graph, while this converter
        // stores them fused (attn_kv_b). A file without the explicit key therefore follows
        // the layout it carries: split tensors rank by the sum (llama.cpp's graph), fused
        // tensors by the best score (the reference model). Files converted earlier by this
        // program carry the fused tensor and keep the reference behaviour.
        group_top2: key(meta, arch, "expert_group_top2").and_then(Value::as_bool).unwrap_or_else(|| {
            arch == "deepseek2"
                && mapping
                    .index()
                    .tensors
                    .iter()
                    .any(|t| t.name == "blk.0.attn_k_b.weight")
        }),
        latent: uint(meta, arch, "moe_latent_size").filter(|&n| n > 0),
        zero_experts: uint(meta, arch, "expert_zero_count").unwrap_or(0),
        router_softcap: float(meta, arch, "router_logit_softcapping").filter(|c| *c > 0.0),
        swiglu_clamp,
        swiglu_clamp_shared,
        layer_swiglu_clamp,
        layer_swiglu_clamp_shared,
        swiglu_oai: match (arch, float(meta, arch, "expert_swiglu_limit")) {
            (_, Some(limit)) => Some((
                float(meta, arch, "expert_swiglu_alpha").unwrap_or(1.702),
                limit,
            )),
            ("gpt-oss", None) => Some((1.702, 7.0)),
            _ => None,
        },
    }))
}

fn parse_scaling(meta: &Map<String, Value>, arch: &str) -> Result<RopeScaling, String> {
    let kind = key(meta, arch, "rope.scaling.type")
        .and_then(Value::as_str)
        .unwrap_or("none");
    let factor = float(meta, arch, "rope.scaling.factor").unwrap_or(1.0);
    match kind {
        "none" => Ok(RopeScaling::None),
        "linear" if factor > 0.0 => Ok(RopeScaling::Linear { factor }),
        "longrope" => Ok(RopeScaling::LongRope {
            original_context: uint(meta, arch, "rope.scaling.original_context_length")
                .ok_or("longrope scaling needs rope.scaling.original_context_length")?,
            attention: float(meta, arch, "rope.scaling.attn_factor").unwrap_or(1.0),
            attention_short: float(meta, arch, "rope.scaling.attn_factor_short"),
            long: Vec::new(),
        }),
        "yarn" if factor > 0.0 => Ok(RopeScaling::Yarn {
            factor,
            original_context: uint(meta, arch, "rope.scaling.original_context_length")
                .ok_or("YaRN scaling needs rope.scaling.original_context_length")?,
            extrapolation: float(meta, arch, "rope.scaling.yarn_ext_factor").unwrap_or(1.0),
            attention: float(meta, arch, "rope.scaling.yarn_attn_factor").unwrap_or(1.0),
            beta_fast: float(meta, arch, "rope.scaling.yarn_beta_fast").unwrap_or(32.0),
            beta_slow: float(meta, arch, "rope.scaling.yarn_beta_slow").unwrap_or(1.0),
            // llama.cpp's graph never reads the file's yarn_truncate key: its rope op
            // truncates the correction dims to integers by default, so a file of that
            // writer always gets the truncated range. Files of this converter carry the
            // reference model's flag and keep it.
            truncate: fllm_checkpoint::gguf_layout::written_by_llama_cpp(meta)
                || key(meta, arch, "rope.scaling.yarn_truncate")
                    .and_then(Value::as_bool)
                    .unwrap_or(true),
        }),
        other => Err(format!("unsupported rope scaling type {other:?}")),
    }
}

fn rope_factors(mapping: &MappedGguf, dims: usize, head_dim: usize, name: &str) -> Result<Option<Vec<f32>>, String> {
    if !has(mapping, name) {
        return Ok(None);
    }
    let tensor = crate::compute::Tensor::load(mapping, name)?;
    let want = dims / 2;
    if tensor.data.len() == want {
        return Ok(Some(tensor.data));
    }
    if dims <= head_dim && tensor.data.len() == head_dim / 2 {
        return Ok(Some(tensor.data[..want].to_vec()));
    }
    Err(format!(
        "{name} has {} entries, expected {want}",
        tensor.data.len(),
    ))
}

#[cfg(test)]
pub(crate) mod tests_support {
    use super::*;

    /// A two-head, one-KV-head, 16-wide dense configuration with every optional feature off.
    pub(crate) fn minimal() -> ModelConfig {
        ModelConfig {
            arch: "llama".into(),
            hidden: 32,
            layers: 2,
            vocab: 16,
            heads: 2,
            kv_heads: 1,
            head_dim: 16,
            value_dim: 16,
            ff: 64,
            eps: 1e-6,
            output_eps: 1e-6,
            post_eps: 1e-6,
            norm: NormKind::Rms,
            rope: RopeConfig {
                dims: 16,
                base: 10_000.0,
                local_base: None,
                local_dims: None,
                neox: true,
                scaling: RopeScaling::None,
                factors: None,
                flipped: false,
            },
            qk_norm: QkNorm::None,
            activation: Activation::Silu,
            gated_ffn: true,
            parallel_residual: false,
            post_norms: false,
            attention_scale: None,
            global_attention_scale: None,
            attention_softcap: None,
            logit_softcap: None,
            sliding_window: None,
            window_sizes: None,
            window_pattern: 1,
            window_flags: None,
            embedding_scale: 1.0,
            logit_scale: 1.0,
            residual_scale: 1.0,
            tied_embeddings: true,
            moe: None,
            embedding_norm: false,
            position_offset: 0,
            alibi_slopes: None,
            qkv_clip: None,
            mla: None,
            indexer: None,
            mla_scales: None,
            mla_q_gate: false,
            gated_norm_rank: 0,
            v4: None,
            nemochonk: None,
            inkling: None,
            inkling2: None,
            minimax3: None,
            qwen4: None,
            dory2: None,
            situ: None,
            clamp_after_silu: false,
            attn_res: None,
            longcat_ngram: None,
            hc: None,
            delta: None,
            mamba: None,
            mamba1: None,
            rwkv: None,
            shortconv: None,
            rglru: None,
            doge: None,
            zaya: None,
            xlstm: None,
            rope_layers: None,
            layer_rope_bases: None,
            qk_norm_after_rope: false,
            attn_temperature: None,
            temperature_offset: 0,
            temperature_nope_only: false,
            attention_chunk: None,
            attn_gate: AttnGate::Sigmoid,
            gate_per_element: false,
            num_loops: 1,
            skip_loop_final_norm: false,
            value_experts: None,
            layer_geoms: None,
            value_norm: false,
            value_scale: 1.0,
            bitnet_activation_quant: false,
            gemma: None,
            nanochat: None,
            kv_conv_window: 0,
            causal: true,
            head_norm_rows: false,
            hybrid: Default::default(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fllm_checkpoint::gguf::{write_to, Meta, OutTensor};
    use fllm_checkpoint::safetensors::Payload;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Arc;

    fn f32_tensor(name: &str, dims: Vec<u64>, data: &[f32]) -> OutTensor {
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let data_len = bytes.len() as u64;
        OutTensor {
            name: name.to_owned(),
            dims,
            source_dtype: "F32".into(),
            dtype: "F32".into(),
            data: Payload::Owned(Arc::new(Vec::new()), 0..0),
            packed: None,
            data_len,
            source_for_output: None,
            add: 0.0,
            owned: Some(bytes),
            parts: Vec::new(),
        }
    }

    fn write_test_gguf(meta: Vec<(String, Meta)>, tensors: Vec<OutTensor>) -> MappedGguf {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("fllm_config_test_{}_{}.gguf", std::process::id(), id));
        {
            let mut file = std::fs::File::create(&path).unwrap();
            write_to(&mut file, &meta, &tensors).unwrap();
        }
        let mapped = MappedGguf::open(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        mapped
    }

    fn base_meta(arch: &str) -> Vec<(String, Meta)> {
        vec![
            ("general.architecture".into(), Meta::Str(arch.into())),
            (format!("{arch}.embedding_length"), Meta::U32(32)),
            (format!("{arch}.block_count"), Meta::U32(2)),
            (format!("{arch}.attention.head_count"), Meta::U32(2)),
            (format!("{arch}.attention.head_count_kv"), Meta::U32(1)),
            (format!("{arch}.attention.key_length"), Meta::U32(16)),
            (format!("{arch}.feed_forward_length"), Meta::U32(64)),
        ]
    }

    fn config_of(arch: &str, extra: Vec<(&str, Meta)>) -> ModelConfig {
        let mut meta = base_meta(arch);
        meta.retain(|(k, _)| !extra.iter().any(|(e, _)| e == k));
        meta.extend(extra.into_iter().map(|(k, v)| (k.to_owned(), v)));
        ModelConfig::from_gguf(&write_test_gguf(meta, vec![f32_tensor("token_embd.weight", vec![32, 16], &vec![0.0f32; 32 * 16])])).unwrap()
    }

    /// nanochat files of the gpt.py family whose lambda vectors outlive a trimmed layer
    /// count: the authors' GPT builds its scalars from the first `n_layer` entries, so the
    /// engine takes the first `layers` and refuses a vector that is shorter.
    #[test]
    fn nanochat_lambda_vectors_are_taken_at_the_layer_count() {
        let long = vec![0.5f32, 0.25, 0.125, 0.0625];
        let tensors = vec![
            f32_tensor("token_embd.weight", vec![32, 8], &vec![0.0f32; 256]),
            f32_tensor("resid_lambdas.weight", vec![4], &long),
            f32_tensor("x0_lambdas.weight", vec![4], &long),
            f32_tensor("smear_gate.weight", vec![24, 1], &[0.0f32; 24]),
            f32_tensor("smear_lambda.weight", vec![1], &[0.1]),
            f32_tensor("backout_lambda.weight", vec![1], &[0.2]),
        ];
        let cfg = ModelConfig::from_gguf(&write_test_gguf(base_meta("nanochat"), tensors)).unwrap();
        let nc = cfg.nanochat.expect("gpt.py scalar set present");
        assert_eq!(nc.resid, vec![0.5, 0.25]);
        assert_eq!(nc.x0, vec![0.5, 0.25]);
        // a vector shorter than the layer count is refused, not padded
        let short_tensors = vec![
            f32_tensor("token_embd.weight", vec![32, 8], &vec![0.0f32; 256]),
            f32_tensor("resid_lambdas.weight", vec![1], &[0.5]),
            f32_tensor("x0_lambdas.weight", vec![4], &long),
            f32_tensor("smear_gate.weight", vec![24, 1], &[0.0f32; 24]),
            f32_tensor("smear_lambda.weight", vec![1], &[0.1]),
            f32_tensor("backout_lambda.weight", vec![1], &[0.2]),
        ];
        let err = ModelConfig::from_gguf(&write_test_gguf(base_meta("nanochat"), short_tensors)).unwrap_err();
        assert!(err.contains("resid_lambdas"), "unexpected refusal: {err}");
    }

    /// Files of llama.cpp and of this converter use the same names for other rotary pairs and other defaults.
    #[test]
    fn llama_cpp_files_get_llama_cpp_rotary_settings() {
        let marks = || vec![("general.file_type", Meta::U32(15)), ("general.quantization_version", Meta::U32(2))];
        for arch in ["smollm3", "arcee", "granitemoe", "baichuan", "olmo"] {
            let (own, foreign) = (config_of(arch, vec![]), config_of(arch, marks()));
            assert!(own.rope.neox && !foreign.rope.neox, "{arch}");
            assert_eq!((own.rope.base, foreign.rope.base), (1_000_000.0, 10_000.0), "{arch}");
        }
        let (own, foreign) = (config_of("bitnet", vec![]), config_of("bitnet", marks()));
        assert!(!own.rope.neox && foreign.rope.neox);
        assert_eq!((own.activation, foreign.activation), (Activation::ReluSquared, Activation::Silu));
        let mut fork = marks();
        fork.push(("bitnet.hidden_act", Meta::Str("relu2".into())));
        assert_eq!(config_of("bitnet", fork).activation, Activation::ReluSquared);
        // a base named in the file is kept
        let mut named = marks();
        named.push(("smollm3.rope.freq_base", Meta::F32(5e6)));
        assert_eq!(config_of("smollm3", named).rope.base, 5e6);
    }

    /// The output-norm epsilon defaults to the layer epsilon for every family; only a file
    /// that names `attention.output_norm_epsilon` (JetMoE's split) separates them.
    #[test]
    fn output_epsilon_defaults_to_the_layer_epsilon() {
        for arch in ["llama", "flex_olmo", "jetmoe", "nemotron_h", "nemotron_h_moe", "olmo_hybrid", "jamba"] {
            let cfg = config_of(arch, vec![]);
            assert_eq!(cfg.output_eps, cfg.eps, "{arch}: unnamed output epsilon must equal the layer epsilon");
        }
        let doge_extra: Vec<(&str, Meta)> = vec![("doge.attention.keep_window_size", Meta::U32(8))];
        let cfg = config_of("doge", doge_extra);
        assert_eq!(cfg.output_eps, cfg.eps, "doge: unnamed output epsilon must equal the layer epsilon");
        for arch in ["lfm2_moe", "lfm2moe"] {
            let extra: Vec<(&str, Meta)> = vec![
                (Box::leak(format!("{arch}.shortconv.kernel").into_boxed_str()) as &str, Meta::U32(4)),
                (Box::leak(format!("{arch}.shortconv.layer_flags").into_boxed_str()) as &str, Meta::Bools(vec![true, false])),
            ];
            let cfg = config_of(arch, extra);
            assert_eq!(cfg.output_eps, cfg.eps, "{arch}: unnamed output epsilon must equal the layer epsilon");
        }
        let extra = vec![
            ("jetmoe.attention.layer_norm_rms_epsilon", Meta::F32(1e-6)),
            ("jetmoe.attention.output_norm_epsilon", Meta::F32(1e-5)),
        ];
        let cfg = config_of("jetmoe", extra);
        assert_eq!(cfg.eps, 1e-6);
        assert_eq!(cfg.output_eps, 1e-5);
    }

    /// Earlier fLLM conversions of Nemotron-H wrote the config's init-only
    /// `ssm.time_step_min` (0.001) into the clamp slot; those files must load with no
    /// clamp, exactly like a fresh conversion (transformers clamps only to
    /// `time_step_limit`, default (0, inf)).
    #[test]
    fn nemotron_h_ignores_a_stale_time_step_min_in_the_file() {
        let extra = vec![
            ("nemotron_h.ssm.conv_kernel", Meta::U32(4)),
            ("nemotron_h.ssm.inner_size", Meta::U32(32)),
            ("nemotron_h.ssm.state_size", Meta::U32(16)),
            ("nemotron_h.ssm.time_step_rank", Meta::U32(4)),
            ("nemotron_h.ssm.group_count", Meta::U32(2)),
            ("nemotron_h.ssm.norm_groups", Meta::U32(2)),
            ("nemotron_h.ssm.time_step_min", Meta::F32(0.001)),
            ("nemotron_h.ssm.time_step_max", Meta::F32(0.1)),
            ("nemotron_h.ssm.norm_eps", Meta::F32(1e-5)),
        ];
        let cfg = config_of("nemotron_h", extra);
        let m = cfg.mamba.as_ref().expect("nemotron_h carries a mamba config");
        assert_eq!(m.step_min, 0.0, "stale time_step_min is ignored");
        assert_eq!(m.step_max, f32::INFINITY, "stale time_step_max is ignored");
    }

    /// Nemotron-H files of llama.cpp carry no expert_gating_func key; the graph routes with sigmoid.
    #[test]
    fn nemotron_h_without_a_gating_key_routes_with_sigmoid() {
        for arch in ["nemotron_h", "nemotron_h_moe"] {
            let extra = [
                (format!("{arch}.expert_count"), Meta::U32(4)),
                (format!("{arch}.expert_used_count"), Meta::U32(2)),
                (format!("{arch}.expert_weights_norm"), Meta::Bool(true)),
                (format!("{arch}.expert_weights_scale"), Meta::F32(1.5)),
            ];
            let extra: Vec<(&str, Meta)> = extra.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
            let cfg = config_of(arch, extra);
            assert_eq!(cfg.moe.as_ref().unwrap().gating, Gating::Sigmoid, "{arch}");
            assert!(cfg.moe.as_ref().unwrap().normalize, "{arch}: weights_norm=true is honoured");
        }
    }

    /// LFM2-MoE files of llama.cpp carry no expert_weights_norm key; the LFM graph renormalises.
    #[test]
    fn lfm2moe_without_a_norm_key_renormalises_the_expert_weights() {
        let arch = "lfm2moe";
        let extra = [
            (format!("{arch}.expert_count"), Meta::U32(4)),
            (format!("{arch}.expert_used_count"), Meta::U32(2)),
            (format!("{arch}.expert_gating_func"), Meta::U32(2)),
            (format!("{arch}.shortconv.kernel"), Meta::U32(4)),
            (format!("{arch}.shortconv.layer_flags"), Meta::Bools(vec![true, false])),
        ];
        let extra: Vec<(&str, Meta)> = extra.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
        let cfg = config_of(arch, extra);
        assert!(cfg.moe.as_ref().unwrap().normalize, "lfm2moe: missing weights_norm defaults to renormalise");
    }

    /// Jamba files of llama.cpp carry no ssm.dt_b_c_rms_eps; the graph uses the model RMS eps.
    #[test]
    fn jamba_without_dt_bc_rms_eps_uses_the_model_eps_on_llama_cpp_files() {
        let arch = "jamba";
        let base = || {
            vec![
                ("jamba.ssm.conv_kernel", Meta::U32(4)),
                ("jamba.ssm.inner_size", Meta::U32(64)),
                ("jamba.ssm.state_size", Meta::U32(16)),
                ("jamba.ssm.time_step_rank", Meta::U32(8)),
                ("general.quantization_version", Meta::U32(2)),
            ]
        };
        let foreign = config_of(arch, base());
        assert_eq!(foreign.mamba1.as_ref().unwrap().bc_rms_eps, Some(foreign.eps), "llama.cpp file: dt/B/C norms use the model eps");
        let mut named = base();
        named.retain(|(k, _)| *k != "general.quantization_version");
        named.push(("jamba.ssm.dt_b_c_rms_eps", Meta::F32(1e-3)));
        let own = config_of(arch, named);
        assert_eq!(own.mamba1.as_ref().unwrap().bc_rms_eps, Some(1e-3), "an explicit key is kept");
    }

    /// llama.cpp's Baichuan loader runs rotary positions only for the released 7B shape (32
    /// layers) and ALiBi only for the 13B shape (40 layers); any other layer count of a
    /// llama.cpp file gets neither, while files of this converter name the variant explicitly.
    #[test]
    fn baichuan_llama_cpp_files_follow_the_released_layer_counts() {
        let marks = || vec![("general.file_type", Meta::U32(15)), ("general.quantization_version", Meta::U32(2))];
        // 2 layers (the tiny fixture shape): no rotary in a llama.cpp file, rotary in ours.
        let foreign = config_of("baichuan", marks());
        assert!((0..foreign.layers).all(|l| !foreign.layer_rotates(l)), "llama.cpp 2-layer baichuan must not rotate");
        assert_eq!(foreign.alibi_slopes, None);
        let own = config_of("baichuan", vec![]);
        assert!((0..own.layers).all(|l| own.layer_rotates(l)), "own 2-layer baichuan rotates (explicit key in real files)");
        // 32 layers: rotary in a llama.cpp file.
        let mut seven = marks();
        seven.push(("baichuan.block_count", Meta::U32(32)));
        let seven = config_of("baichuan", seven);
        assert!((0..seven.layers).all(|l| seven.layer_rotates(l)), "llama.cpp 32-layer baichuan rotates");
        assert_eq!(seven.alibi_slopes, None);
        // 40 layers with a head count that is no power of two: ALiBi, no rotary.
        let mut thirteen = marks();
        thirteen.push(("baichuan.block_count", Meta::U32(40)));
        thirteen.push(("baichuan.attention.head_count", Meta::U32(6)));
        let thirteen = config_of("baichuan", thirteen);
        assert!((0..thirteen.layers).all(|l| !thirteen.layer_rotates(l)), "llama.cpp 40-layer baichuan must not rotate");
        assert_eq!(thirteen.alibi_slopes, Some(fllm_checkpoint::alibi_slopes(thirteen.heads, 8.0)));
    }

    #[test]
    fn per_layer_sliding_windows_override_the_scalar() {
        // K-EXAONE 2.0 shape: scalar 4096 (the maximum) plus the per-layer list, 0 = full attention
        let cfg = config_of(
            "exaone_moe",
            vec![
                ("exaone_moe.attention.sliding_window", Meta::U32(4096)),
                (
                    "exaone_moe.attention.sliding_windows",
                    Meta::U32s(vec![0, 4096]),
                ),
                (
                    "exaone_moe.attention.sliding_window_pattern",
                    Meta::Bools(vec![false, true]),
                ),
            ],
        );
        assert_eq!(cfg.layer_window(0), None);
        assert_eq!(cfg.layer_window(1), Some(4096));
        // without the list the scalar and flags decide, as before
        let cfg = config_of(
            "exaone_moe",
            vec![
                ("exaone_moe.attention.sliding_window", Meta::U32(128)),
                (
                    "exaone_moe.attention.sliding_window_pattern",
                    Meta::Bools(vec![true, false]),
                ),
            ],
        );
        assert_eq!(cfg.layer_window(0), Some(128));
        assert_eq!(cfg.layer_window(1), None);
    }

    #[test]
    fn granite_files_can_switch_the_rotary_embedding_off() {
        for (value, rotates) in [(Some(false), false), (Some(true), true), (None, true)] {
            let extra = value.map(|v| ("granitemoe.rope.scaling.finetuned", Meta::Bool(v))).into_iter().collect();
            let cfg = config_of("granitemoe", extra);
            assert!((0..cfg.layers).all(|l| cfg.layer_rotates(l) == rotates), "{value:?}");
        }
    }

    #[test]
    fn llama4_file_defaults_chunk_and_temperature_around_8192() {
        // a llama.cpp llama4 file carries none of the chunk/temperature keys: the loader defaults apply
        let cfg = config_of(
            "llama4",
            vec![
                ("llama4.expert_count", Meta::U32(16)),
                ("llama4.expert_used_count", Meta::U32(1)),
            ],
        );
        assert_eq!(cfg.attention_chunk, Some(8192));
        assert_eq!(cfg.attn_temperature, Some((0.1, 8192)));
        assert_eq!(cfg.temperature_offset, 1);
        assert!(cfg.temperature_nope_only);
        // the chunk mask and the temperature scale around the 8192 boundary (llama.cpp llama4 graph):
        // a rotating layer attends within its aligned 8192 chunk; the scale is 1 + 0.1*ln(1 + pos/8192)
        let scale = |pos: f64| 1.0 + cfg.attn_temperature.unwrap().0 as f64 * (1.0 + pos / cfg.attn_temperature.unwrap().1 as f64).ln();
        assert!((scale(0.0) - 1.0).abs() < 1e-12);
        assert!((scale(8191.0) - (1.0 + 0.1 * (1.0f64 + 8191.0 / 8192.0).ln())).abs() < 1e-6);
        assert!((scale(8192.0) - (1.0 + 0.1 * 2f64.ln())).abs() < 1e-6);
        assert!(scale(8192.0) > scale(8191.0));
        // chunk membership: position 8191 and 8192 sit in different chunks, 8192 and 16383 in the same
        let chunk = cfg.attention_chunk.unwrap();
        assert_eq!(8191 / chunk, 0);
        assert_eq!(8192 / chunk, 1);
        assert_eq!(16383 / chunk, 1);
        assert_eq!(16384 / chunk, 2);
    }

    #[test]
    fn phimoe_longrope_factors_reach_the_rope_config() {
        let mut meta = base_meta("phimoe");
        meta.extend([
            ("phimoe.rope.scaling.type".into(), Meta::Str("longrope".into())),
            ("phimoe.rope.scaling.original_context_length".into(), Meta::U32(8)),
            ("phimoe.rope.scaling.attn_factor".into(), Meta::F32(1.2431631)),
            ("phimoe.rope.freq_base".into(), Meta::F32(10000.0)),
        ]);
        let emb = vec![0.0f32; 32 * 16];
        let mapped = write_test_gguf(
            meta,
            vec![
                f32_tensor("token_embd.weight", vec![32, 16], &emb),
                f32_tensor("rope_factors_short.weight", vec![8], &[1.0, 1.05, 1.07, 1.17, 1.35, 1.61, 1.91, 2.42]),
                f32_tensor("rope_factors_long.weight", vec![8], &[1.02, 1.06, 1.49, 12.05, 38.73, 57.49, 63.92, 64.19]),
            ],
        );
        let cfg = ModelConfig::from_gguf(&mapped).unwrap();
        assert_eq!(cfg.rope.dims, 16);
        assert_eq!(cfg.rope.factors, Some(vec![1.0, 1.05, 1.07, 1.17, 1.35, 1.61, 1.91, 2.42]));
        let RopeScaling::LongRope { original_context, attention, long, .. } = &cfg.rope.scaling else {
            panic!("expected longrope scaling, got {:?}", cfg.rope.scaling);
        };
        assert_eq!(*original_context, 8);
        assert!((*attention - 1.2431631).abs() < 1e-6);
        assert_eq!(long, &vec![1.02, 1.06, 1.49, 12.05, 38.73, 57.49, 63.92, 64.19]);
        // past the original context the table rotates with the long factors (lane 3: 0.002624 rad at
        // position 1, scaled by the attention magnitude 1.2431631)
        let tables = crate::rope::build(&cfg.rope, cfg.rope.base, 16);
        assert!((tables.sin[8 + 3] / 1.2431631 - 0.002624f32.sin()).abs() < 1e-6, "{}", tables.sin[8 + 3]);
    }

    #[test]
    fn rope_factors_slices_head_dim_when_rope_dims_is_partial() {
        let mut meta = base_meta("laguna");
        meta.push(("laguna.rope.dimension_count".into(), Meta::U32(8)));
        let emb = vec![0.0f32; 32 * 16];
        let freqs = [1.5f32, 2.0, 2.5, 3.0, 0.0, 0.0, 0.0, 0.0];
        let mapped = write_test_gguf(
            meta,
            vec![
                f32_tensor("token_embd.weight", vec![32, 16], &emb),
                f32_tensor("rope_freqs.weight", vec![8], &freqs),
            ],
        );
        let cfg = ModelConfig::from_gguf(&mapped).unwrap();
        assert_eq!(cfg.rope.dims, 8);
        assert_eq!(cfg.rope.factors, Some(vec![1.5, 2.0, 2.5, 3.0]));
        let tables = crate::rope::build(&cfg.rope, cfg.rope.base, 8);
        assert!(tables.cos.iter().chain(&tables.sin).all(|v| v.is_finite()));

        // A factor tensor that matches neither rope.dims/2 nor head_dim/2 is still rejected.
        let mut bad_meta = base_meta("laguna");
        bad_meta.push(("laguna.rope.dimension_count".into(), Meta::U32(8)));
        let bad = write_test_gguf(
            bad_meta,
            vec![
                f32_tensor("token_embd.weight", vec![32, 16], &emb),
                f32_tensor("rope_freqs.weight", vec![5], &[1.0; 5]),
            ],
        );
        assert!(ModelConfig::from_gguf(&bad).is_err());
    }

    #[test]
    fn moe_swiglu_clamp_and_step35_gate_work_across_layouts() {
        let emb = vec![0.0f32; 32 * 16];
        let mut per_layer_meta = base_meta("step35");
        per_layer_meta.extend([
            ("step35.expert_count".into(), Meta::U32(4)),
            ("step35.expert_used_count".into(), Meta::U32(2)),
            ("step35.swiglu_clamp_exp".into(), Meta::F32s(vec![0.0, 7.0])),
            ("step35.swiglu_clamp_shexp".into(), Meta::F32s(vec![0.0, 5.0])),
        ]);
        let step = write_test_gguf(per_layer_meta, vec![f32_tensor("token_embd.weight", vec![32, 16], &emb)]);
        let cfg = ModelConfig::from_gguf(&step).unwrap();
        assert_eq!(cfg.attn_gate, AttnGate::Sigmoid);
        let moe = cfg.moe.as_ref().unwrap();
        assert_eq!(moe.swiglu_clamp, None);
        assert_eq!(moe.routed_clamp(0), None);
        assert_eq!(moe.routed_clamp(1), Some(7.0));
        assert_eq!(moe.shared_clamp(0), None);
        assert_eq!(moe.shared_clamp(1), Some(5.0));
        // step35 (like bailingmoe3) uses llama.cpp's graph clamp form, not the ggml_swiglu_clamp kernel form
        assert!(cfg.clamp_after_silu);

        let mut bailing_meta = base_meta("bailingmoe3");
        bailing_meta.extend([
            ("bailingmoe3.expert_count".into(), Meta::U32(4)),
            ("bailingmoe3.expert_used_count".into(), Meta::U32(2)),
            ("bailingmoe3.swiglu_clamp_exp".into(), Meta::F32s(vec![0.0, 4.0])),
            ("bailingmoe3.swiglu_clamp_shexp".into(), Meta::F32s(vec![0.0, 5.0])),
        ]);
        let bailing = write_test_gguf(bailing_meta, vec![f32_tensor("token_embd.weight", vec![32, 16], &emb)]);
        let cfg = ModelConfig::from_gguf(&bailing).unwrap();
        assert!(cfg.clamp_after_silu);
        assert_eq!(cfg.moe.as_ref().unwrap().routed_clamp(1), Some(4.0));

        let mut scalar_meta = base_meta("laguna");
        scalar_meta.extend([
            ("laguna.expert_count".into(), Meta::U32(4)),
            ("laguna.expert_used_count".into(), Meta::U32(2)),
            ("laguna.expert_swiglu_clamp".into(), Meta::F32(10.0)),
            ("laguna.expert_swiglu_clamp_shared".into(), Meta::Bool(false)),
        ]);
        let laguna = write_test_gguf(scalar_meta, vec![f32_tensor("token_embd.weight", vec![32, 16], &emb)]);
        let cfg = ModelConfig::from_gguf(&laguna).unwrap();
        assert_eq!(cfg.attn_gate, AttnGate::Softplus(1.0));
        let moe = cfg.moe.as_ref().unwrap();
        assert_eq!(moe.swiglu_clamp, Some(10.0));
        assert!(!moe.swiglu_clamp_shared);
        assert_eq!(moe.routed_clamp(0), Some(10.0));
        assert_eq!(moe.shared_clamp(0), None);
        assert!(!cfg.clamp_after_silu);
    }

    #[test]
    fn a_llama_cpp_gemma_file_keeps_the_fast_gelu_kernels_on_a_device() {
        for arch in ["gemma", "gemma3", "starcoder2"] {
            let foreign = config_of(arch, vec![("general.file_type", Meta::U32(15))]).activation;
            assert_eq!((foreign, foreign.on_device()), (Activation::GeluTanhTable, Activation::GeluTanh), "{arch}");
            assert_eq!(config_of(arch, vec![]).activation, Activation::GeluTanh, "{arch}");
        }
        for a in [Activation::Silu, Activation::GeluTanh, Activation::GeluErf, Activation::Relu, Activation::ReluSquared] {
            assert_eq!(a.on_device(), a);
        }
    }

    #[test]
    fn opt_activation_follows_the_file() {
        // transformers' "gelu" is the exact erf form; "gelu_new" and
        // "gelu_pytorch_tanh" are the tanh approximation; anything else in
        // an OPT file is refused by name at conversion (plan side).
        let gelu = config_of("opt", vec![("opt.hidden_act", Meta::Str("gelu".into()))]).activation;
        assert_eq!(gelu, Activation::GeluErf);
        let tanh = config_of("opt", vec![("opt.hidden_act", Meta::Str("gelu_new".into()))]).activation;
        assert_eq!(tanh, Activation::GeluTanh);
        let relu = config_of("opt", vec![]).activation;
        assert_eq!(relu, Activation::Relu);
    }

    #[test]
    fn alibi_slopes_follow_the_reference_for_every_head_count() {
        // build_alibi_tensor of transformers and ggml's ALiBi mask
        use fllm_checkpoint::alibi_slopes;
        assert_eq!(alibi_slopes(4, 8.0), [0.25, 0.0625, 0.015625, 0.00390625]);
        let twelve = alibi_slopes(12, 8.0);
        assert_eq!(twelve.len(), 12);
        for (h, want) in [(0, 0.5f32), (7, 0.00390625), (8, 0.707_106_77), (9, 0.353_553_38), (11, 0.088_388_346)] {
            assert!((twelve[h] - want).abs() < 1e-6, "head {h}: {} instead of {want}", twelve[h]);
        }
        assert_eq!(alibi_slopes(112, 8.0).len(), 112);
        assert_eq!(config_of("bloom", vec![("bloom.attention.head_count", Meta::U32(12))]).alibi_slopes, Some(twelve.clone()));
        // llama.cpp's MPT files name the maximum bias only
        let mpt = |bias: f32| config_of("mpt", vec![("mpt.attention.head_count", Meta::U32(12)), ("mpt.attention.max_alibi_bias", Meta::F32(bias))]).alibi_slopes;
        assert_eq!((mpt(8.0), mpt(0.0)), (Some(twelve), None));
    }

    #[test]
    fn only_a_block_without_tensors_is_an_empty_draft_block() {
        let emb = vec![0.0f32; 32 * 16];
        let layers = |arch: &str, last_block: bool| {
            let mut meta = base_meta(arch);
            meta.push((format!("{arch}.nextn_predict_layers"), Meta::U32(1)));
            let mut tensors = vec![f32_tensor("token_embd.weight", vec![32, 16], &emb)];
            if last_block {
                tensors.push(f32_tensor("blk.1.attn_norm.weight", vec![32], &emb[..32]));
            }
            ModelConfig::from_gguf(&write_test_gguf(meta, tensors)).unwrap().layers
        };
        for arch in ["qwen35", "glm4moe"] {
            assert_eq!(layers(arch, true), 2, "{arch}: a dense trunk layer is no draft block");
            assert_eq!(layers(arch, false), 1, "{arch}: the counted draft block has no tensors");
        }
    }

    #[test]
    fn the_gated_mamba_norm_runs_over_the_groups_of_the_mixer() {
        for arch in ["mamba2", "granitehybrid", "nemotron_h"] {
            let mut meta = serde_json::Map::new();
            for (k, v) in [("conv_kernel", 4u64), ("inner_size", 64), ("state_size", 16), ("time_step_rank", 8), ("group_count", 8), ("norm_groups", 1)] {
                meta.insert(format!("{arch}.ssm.{k}"), Value::from(v));
            }
            let want = if arch == "nemotron_h" { 1 } else { 8 };
            assert_eq!(parse_mamba(&meta, arch).unwrap().norm_groups, want, "{arch}");
        }
    }

    #[test]
    fn deepseek_group_ranking_follows_the_file_layout_without_an_explicit_key() {
        // llama.cpp's graph ranks expert groups by the sum of their two best scores and
        // its converter stores the MLA projections split; a fused attn_kv_b tensor and an
        // explicit expert_group_top2=false keep the best-score ranking.
        let emb = vec![0.0f32; 32 * 16];
        let meta = |extra: Vec<(String, Meta)>| {
            let mut m = base_meta("deepseek2");
            m.extend([
                ("deepseek2.expert_count".into(), Meta::U32(4)),
                ("deepseek2.expert_used_count".into(), Meta::U32(2)),
                ("deepseek2.expert_group_count".into(), Meta::U32(2)),
                ("deepseek2.expert_group_used_count".into(), Meta::U32(1)),
            ]);
            m.extend(extra);
            m
        };
        let split = write_test_gguf(
            meta(vec![]),
            vec![
                f32_tensor("token_embd.weight", vec![32, 16], &emb),
                f32_tensor("blk.0.attn_k_b.weight", vec![16, 16, 4], &vec![0.0f32; 4 * 16 * 16]),
            ],
        );
        assert!(ModelConfig::from_gguf(&split).unwrap().moe.unwrap().group_top2);
        let fused = write_test_gguf(
            meta(vec![]),
            vec![
                f32_tensor("token_embd.weight", vec![32, 16], &emb),
                f32_tensor("blk.0.attn_kv_b.weight", vec![16, 128], &vec![0.0f32; 16 * 128]),
            ],
        );
        assert!(!ModelConfig::from_gguf(&fused).unwrap().moe.unwrap().group_top2);
        let explicit = write_test_gguf(
            meta(vec![("deepseek2.expert_group_top2".into(), Meta::Bool(false))]),
            vec![
                f32_tensor("token_embd.weight", vec![32, 16], &emb),
                f32_tensor("blk.0.attn_k_b.weight", vec![16, 16, 4], &vec![0.0f32; 4 * 16 * 16]),
            ],
        );
        assert!(!ModelConfig::from_gguf(&explicit).unwrap().moe.unwrap().group_top2);
    }

    #[test]
    fn yarn_log_multiplier_sets_the_rotation_magnitude() {
        let ln = 16.0f32.ln();
        let plain = 1.0 + 0.1 * ln;
        // (log multiplier, explicit factor, extrapolation) -> magnitude of the rotation
        for (m, explicit, extrapolation, want) in [
            (None, None, None, plain),
            (Some(0.0), None, None, plain),
            (Some(1.0), None, None, 1.0),
            (Some(0.5), None, None, plain / (1.0 + 0.05 * ln)),
            // fLLM's converter: the factor is explicit, with 0.1 m (older files) or m beside it
            (Some(0.1), Some(1.0 / plain), None, 1.0),
            (Some(1.0), Some(1.0 / plain), None, 1.0),
            // llama.cpp leaves the rotation alone when the extrapolation is off
            (Some(1.0), None, Some(0.0), 1.0),
        ] {
            let emb = vec![0.0f32; 32 * 16];
            let mut meta = base_meta("llama");
            meta.extend([
                ("llama.rope.dimension_count".into(), Meta::U32(16)),
                ("llama.rope.freq_base".into(), Meta::F32(1_000_000.0)),
                ("llama.rope.scaling.type".into(), Meta::Str("yarn".into())),
                ("llama.rope.scaling.factor".into(), Meta::F32(16.0)),
                ("llama.rope.scaling.original_context_length".into(), Meta::U32(16384)),
            ]);
            for (name, value) in [("yarn_log_multiplier", m), ("yarn_attn_factor", explicit), ("yarn_ext_factor", extrapolation)] {
                if let Some(v) = value {
                    meta.push((format!("llama.rope.scaling.{name}"), Meta::F32(v)));
                }
            }
            let mapped = write_test_gguf(meta, vec![f32_tensor("token_embd.weight", vec![32, 16], &emb)]);
            let cfg = ModelConfig::from_gguf(&mapped).unwrap();
            let tables = crate::rope::build(&cfg.rope, 1_000_000.0, 4);
            let got = tables.cos[0].hypot(tables.sin[0]);
            assert!((got - want).abs() < 1e-6, "m {m:?}, factor {explicit:?}, extrapolation {extrapolation:?}: {got}, want {want}");
        }
    }

    #[test]
    fn yarn_truncate_follows_the_writer_when_the_file_names_it() {
        // llama.cpp's rope op truncates the YaRN correction dims to integers and its graph
        // never reads the file's yarn_truncate key, so a file carrying that writer's marks
        // truncates even when the key says false. A file without the marks keeps its flag.
        let emb = vec![0.0f32; 32 * 16];
        let meta = |marks: bool| {
            let mut m = base_meta("llama");
            if marks {
                m.push(("general.quantization_version".into(), Meta::U32(2)));
            }
            m.extend([
                ("llama.rope.dimension_count".into(), Meta::U32(16)),
                ("llama.rope.freq_base".into(), Meta::F32(150_000.0)),
                ("llama.rope.scaling.type".into(), Meta::Str("yarn".into())),
                ("llama.rope.scaling.factor".into(), Meta::F32(4.0)),
                ("llama.rope.scaling.original_context_length".into(), Meta::U32(64)),
                ("llama.rope.scaling.yarn_truncate".into(), Meta::Bool(false)),
            ]);
            m
        };
        let truncate_of = |marks: bool| {
            let mapped = write_test_gguf(meta(marks), vec![f32_tensor("token_embd.weight", vec![32, 16], &emb)]);
            match ModelConfig::from_gguf(&mapped).unwrap().rope.scaling {
                RopeScaling::Yarn { truncate, .. } => truncate,
                _ => panic!("expected yarn scaling"),
            }
        };
        assert!(truncate_of(true));
        assert!(!truncate_of(false));
    }

    #[test]
    fn looped_nanbeige_config_and_guards() {
        let emb = vec![0.0f32; 32 * 16];
        let mut meta = base_meta("nanbeige");
        meta.extend([
            ("nanbeige.num_loops".into(), Meta::U32(2)),
            ("nanbeige.skip_loop_final_norm".into(), Meta::Bool(false)),
        ]);
        let mapped = write_test_gguf(meta, vec![f32_tensor("token_embd.weight", vec![32, 16], &emb)]);
        let cfg = ModelConfig::from_gguf(&mapped).unwrap();
        assert_eq!(cfg.num_loops, 2);
        assert!(!cfg.skip_loop_final_norm);
        assert!(!cfg.rope.neox);
        assert_eq!(cfg.kv_layers(), 4);

        let mut bad_meta = base_meta("nanbeige");
        bad_meta.retain(|(k, _)| k != "nanbeige.attention.head_count_kv");
        bad_meta.extend([
            ("nanbeige.num_loops".into(), Meta::U32(2)),
            ("nanbeige.attention.head_count_kv".into(), Meta::U32s(vec![2, 1])),
        ]);
        let bad = write_test_gguf(bad_meta, vec![f32_tensor("token_embd.weight", vec![32, 16], &emb)]);
        assert!(ModelConfig::from_gguf(&bad).is_err());
    }
}
