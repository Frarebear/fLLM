//! NemoChonk-Nano (Mistral 5 Nano): Gated DeltaProduct (GDP) and sparse multi-query
//! attention (MQA) mixers with static wide-residual hyper-connections, dense or
//! shortcut latent MoE feed-forwards. Host path only for now; the device gate keeps
//! the whole model on the CPU (see `GPU_PLAN` note at the end of this file).
//!
//! The operations follow llama.cpp `src/models/nemochonk.cpp` and `src/llama-graph.cpp`
//! line by line:
//! * streams: three residual streams per token. A read is the sigmoid-weighted sum of
//!   the streams, RMS-normalised once and multiplied by the block norm weight
//!   (`build_norm`); the shortcut read for the MoE gate uses `ffn_pre_exp_norm`.
//!   A write is `mix @ streams + write * update` (`mix` is diagonal in every real file,
//!   the general 3x3 form is kept and applied in place when it is diagonal).
//! * FFN activation (dense, routed experts, shared expert): `LLM_FFN_RELU_SQR` is
//!   `build_relu_clamp` then the square: `y = clamp * tanh(x / clamp)`, `relu(y)^2`.
//! * GDP: see `cpu_gdp` (fused depthwise conv, per-head softplus decay, R=3 delta
//!   sub-steps over a `k_dim x v_dim` state, `1/sqrt(k_dim)` readout scale, silu gate,
//!   per-head RMS norm with the model eps, output projection).
//! * MQA: 16 query heads over one key/value head (NoPE), sparse selection by the
//!   lightning indexer (keys LayerNormed with bias, queries from the normed input,
//!   weights scaled by `1/sqrt(heads*dim)`, score `sum_h w_h * relu(q_h . k)` with no
//!   extra `1/sqrt(dim)`); top-k runs only past `indexer_top_k` cached keys, ties go to
//!   the lower position, and the kept positions are attended in ascending order.
//! * MoE: routing and the latent down-projection read the shortcut input; the shared
//!   expert reads the ordinary FFN input. Selection follows `router_bias_space`
//!   (bias on the sigmoid scores, or on the logits; weights always on the plain
//!   sigmoid scores), weights are renormalised over the chosen experts and scaled by
//!   `expert_weights_scale`; the routed output is RMS-normed (`ffn_routed_norm`)
//!   and projected back up.
use super::*;

pub(super) struct Gdp {
    q: Linear,
    k: Linear,
    v: Linear,
    gate: Linear,
    alpha: Linear,
    beta: Linear,
    conv: Vec<f32>,
    dt_bias: Vec<f32>,
    a: Vec<f32>,
    norm: Vec<f32>,
}

pub(super) struct Mqa {
    q: Linear,
    k: Linear,
    v: Linear,
    idx_qb: Linear,
    idx_k: Linear,
    idx_proj: Linear,
    idx_qnorm_w: Vec<f32>,
    idx_qnorm_b: Vec<f32>,
    idx_knorm_w: Vec<f32>,
    idx_knorm_b: Vec<f32>,
}

pub(super) struct NemoLayer {
    pub(super) hc_attn_read: Vec<f32>,
    pub(super) hc_attn_write: Vec<f32>,
    pub(super) hc_attn_mix: Vec<f32>,
    pub(super) hc_ffn_read: Option<Vec<f32>>,
    pub(super) hc_ffn_write: Option<Vec<f32>>,
    pub(super) hc_ffn_mix: Option<Vec<f32>>,
    pub(super) hc_moe_read: Option<Vec<f32>>,
    pub(super) mixer: NemoMixer,
    pub(super) out: Linear,
}

pub(super) enum NemoMixer {
    Gdp(Box<Gdp>),
    Mqa(Box<Mqa>),
}

pub(super) struct NemoDense {
    pub(super) up: Linear,
    pub(super) down: Linear,
}

pub(super) struct NemoModel {
    pub(super) layers: Vec<NemoLayer>,
    pub(super) dense: Vec<Option<NemoDense>>,
    pub(super) moe: Vec<Option<Box<Moe>>>,
    pub(super) pre_exp_norm: Vec<Option<Norm>>,
    pub(super) routed_norm: Vec<Option<Vec<f32>>>,
    pub(super) head_read: Vec<f32>,
}

fn vec3(mapping: &MappedGguf, name: &str) -> Result<Vec<f32>, String> {
    vector(mapping, name, 3)
}

fn mat3(mapping: &MappedGguf, name: &str) -> Result<Vec<f32>, String> {
    vector(mapping, name, 9)
}

/// llama.cpp `build_relu_clamp` (llama-graph.cpp:2211) followed by the square of
/// `LLM_FFN_RELU_SQR`: `y = limit * tanh(x / limit)`, then `relu(y)^2`.
/// `limit` is `relu_clamp` (16 for this architecture, the converter checks
/// `squared_relu_tanh_clamp_scale == 16`).
fn relu_sqr_clamped(values: &mut [f32], limit: f32) {
    const PART: usize = 1024;
    crate::cpu_spin::chunks_mut(values, PART, |_, part| crate::cpu_elementwise::relu_sqr_tanh(part, limit));
}

/// llama.cpp's stream read: weighted sum of the streams, one RMS normalisation
/// (`build_norm` with `LLM_NORM_RMS`), then the norm weight when present.
#[allow(clippy::too_many_arguments)]
fn stream_read(streams: &[f32], weights: &[f32], rows: usize, hidden: usize, norm_w: Option<&[f32]>, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * hidden];
    crate::cpu_spin::chunks_mut(&mut out, hidden, |r, row| {
        for (s, &w) in weights.iter().enumerate() {
            if w == 0.0 {
                continue;
            }
            let src = &streams[(r * 3 + s) * hidden..(r * 3 + s + 1) * hidden];
            row.iter_mut().zip(src).for_each(|(o, x)| *o += w * x);
        }
        let inv = (row.iter().map(|x| x * x).sum::<f32>() / hidden as f32 + eps).sqrt().recip();
        match norm_w {
            Some(norm) => row.iter_mut().zip(norm).for_each(|(o, w)| *o *= inv * w),
            None => row.iter_mut().for_each(|o| *o *= inv),
        }
    });
    out
}

/// Best-scoring expert index for one token under llama.cpp's bias spaces
/// (`build_moe_ffn`): score space adds the bias to the sigmoid scores, logit space
/// to the logits; ties go to the lower expert index.
fn router_pick(logits: &[f32], bias: &[f32], on_logits: bool) -> usize {
    let mut best = 0usize;
    let mut best_score = f32::NEG_INFINITY;
    for (i, &l) in logits.iter().enumerate() {
        let score = if on_logits { l + bias.get(i).copied().unwrap_or(0.0) } else { 1.0 / (1.0 + (-l).exp()) + bias.get(i).copied().unwrap_or(0.0) };
        if score > best_score {
            best_score = score;
            best = i;
        }
    }
    best
}


impl NemoModel {
    pub(super) fn load_with_cache(model: &GgufModel, cfg: &ModelConfig, expert_cache: Option<&crate::expert_cache::ExpertCache>) -> Result<Self, String> {
        let mapping = model.mapping();
        let nc = cfg
            .nemochonk
            .as_ref()
            .ok_or("NemoChonk layer without NemoChonk configuration")?;
        // llama.cpp load_arch_hparams refuses these shapes; the fixed-size kernels and the
        // [0.0f32; 256] era assumptions must fail at load with a clear message, not later.
        if nc.gdp_steps != 3 {
            return Err(format!("NemoChonk needs 3 GDP updates (householder steps), got {}", nc.gdp_steps));
        }
        if nc.gdp_kdim == 0 || nc.gdp_vdim == 0 || nc.gdp_vdim > nc.gdp_kdim || nc.gdp_heads == 0 {
            return Err(format!(
                "NemoChonk GDP shape {} heads x {} (key) x {} (value) is unsupported",
                nc.gdp_heads, nc.gdp_kdim, nc.gdp_vdim
            ));
        }
        if nc.conv_kernel != 4 {
            return Err(format!("NemoChonk needs conv_kernel 4, got {}", nc.conv_kernel));
        }
        if nc.streams != 3 {
            return Err(format!("NemoChonk needs 3 residual streams, got {}", nc.streams));
        }
        if nc.indexer_topk == 0 {
            return Err("NemoChonk needs indexer_top_k above zero".into());
        }
        if cfg.moe.as_ref().is_some_and(|m| m.gating != crate::config::Gating::Sigmoid) {
            return Err("NemoChonk needs sigmoid expert gating".into());
        }
        let hidden = cfg.hidden;
        let mut layers = Vec::with_capacity(cfg.layers);
        let mut dense = Vec::with_capacity(cfg.layers);
        let mut moes = Vec::with_capacity(cfg.layers);
        let mut pre_exp_norm = Vec::with_capacity(cfg.layers);
        let mut routed_norm = Vec::with_capacity(cfg.layers);
        for i in 0..cfg.layers {
            let p = format!("blk.{i}");
            let is_gdp = nc.gdp_layers.get(i).copied().unwrap_or(false);
            let mixer = if is_gdp {
                let conv_dim = nc.gdp_heads * nc.gdp_kdim
                    + nc.gdp_steps * (nc.gdp_heads * nc.gdp_kdim + nc.gdp_heads * nc.gdp_vdim);
                let conv = vector(mapping, &format!("{p}.ssm_conv1d.weight"), conv_dim * nc.conv_kernel)?;
                NemoMixer::Gdp(Box::new(Gdp {
                    q: linear(mapping, &format!("{p}.attn_q"), nc.gdp_heads * nc.gdp_kdim, hidden)?,
                    k: linear(mapping, &format!("{p}.attn_k"), nc.gdp_heads * nc.gdp_kdim * nc.gdp_steps, hidden)?,
                    v: linear(mapping, &format!("{p}.attn_v"), nc.gdp_heads * nc.gdp_vdim * nc.gdp_steps, hidden)?,
                    gate: linear(mapping, &format!("{p}.attn_gate"), nc.gdp_heads * nc.gdp_vdim, hidden)?,
                    alpha: linear(mapping, &format!("{p}.ssm_alpha"), nc.gdp_heads, hidden)?,
                    beta: linear(mapping, &format!("{p}.ssm_beta"), nc.gdp_heads * nc.gdp_steps, hidden)?,
                    conv,
                    dt_bias: vector(mapping, &format!("{p}.ssm_dt.bias"), nc.gdp_heads)?,
                    a: vector(mapping, &format!("{p}.ssm_a.weight"), nc.gdp_heads)?,
                    norm: vector(mapping, &format!("{p}.ssm_norm.weight"), nc.gdp_heads * nc.gdp_vdim)?,
                }))
            } else {
                NemoMixer::Mqa(Box::new(Mqa {
                    q: linear(mapping, &format!("{p}.attn_q"), cfg.heads * cfg.head_dim, hidden)?,
                    k: linear(mapping, &format!("{p}.attn_k"), cfg.head_dim, hidden)?,
                    v: linear(mapping, &format!("{p}.attn_v"), cfg.head_dim, hidden)?,
                    idx_qb: linear(mapping, &format!("{p}.indexer.attn_q_b"), nc.indexer_heads * nc.indexer_dim, hidden)?,
                    idx_k: linear(mapping, &format!("{p}.indexer.attn_k"), nc.indexer_dim, hidden)?,
                    idx_proj: linear(mapping, &format!("{p}.indexer.proj"), nc.indexer_heads, hidden)?,
                    idx_qnorm_w: vector(mapping, &format!("{p}.indexer.q_norm.weight"), hidden)?,
                    idx_qnorm_b: vector(mapping, &format!("{p}.indexer.q_norm.bias"), hidden)?,
                    idx_knorm_w: vector(mapping, &format!("{p}.indexer.k_norm.weight"), nc.indexer_dim)?,
                    idx_knorm_b: vector(mapping, &format!("{p}.indexer.k_norm.bias"), nc.indexer_dim)?,
                }))
            };
            let out_cols = if is_gdp {
                nc.gdp_heads * nc.gdp_vdim
            } else {
                cfg.heads * cfg.head_dim
            };
            let has_ffn = has_tensor(mapping, &format!("{p}.ffn_norm.weight"));
            let is_moe = has_tensor(mapping, &format!("{p}.ffn_gate_inp.weight"));
            let (hc_ffn_read, hc_ffn_write, hc_ffn_mix) = if has_ffn {
                (Some(vec3(mapping, &format!("{p}.hc_ffn_read.weight"))?), Some(vec3(mapping, &format!("{p}.hc_ffn_write.weight"))?), Some(mat3(mapping, &format!("{p}.hc_ffn_mix.weight"))?))
            } else {
                (None, None, None)
            };
            layers.push(NemoLayer {
                hc_attn_read: vec3(mapping, &format!("{p}.hc_attn_read.weight"))?,
                hc_attn_write: vec3(mapping, &format!("{p}.hc_attn_write.weight"))?,
                hc_attn_mix: mat3(mapping, &format!("{p}.hc_attn_mix.weight"))?,
                hc_ffn_read,
                hc_ffn_write,
                hc_ffn_mix,
                hc_moe_read: if is_moe {
                    Some(vec3(mapping, &format!("{p}.hc_moe_read.weight"))?)
                } else {
                    None
                },
                mixer,
                out: linear(mapping, &format!("{p}.attn_output"), hidden, out_cols)?,
            });
            if is_moe {
                let moe_cfg = cfg.moe.as_ref().ok_or("NemoChonk MoE layer without MoE configuration")?;
                let latent = moe_cfg.latent.ok_or("NemoChonk MoE needs a latent size")?;
                let expert = |kind: &str, e: usize, rows: usize, cols: usize, suffix: &str| -> Result<Linear, String> {
                    let name = format!("{p}.ffn_{kind}_{suffix}.weight");
                    Linear::load_rows(mapping, &name, None, e * rows, rows, cols).map(|mut l| {
                        l.enable_fast_cpu();
                        l
                    })
                };
                let experts = (0..moe_cfg.experts)
                    .map(|e| {
                        Ok(Expert {
                            gate: None,
                            up: expert("up", e, moe_cfg.expert_ff, latent, "exps")?,
                            down: expert("down", e, latent, moe_cfg.expert_ff, "exps")?,
                        })
                    })
                    .collect::<Result<Vec<_>, String>>()?;
                let shared = if has_tensor(mapping, &format!("{p}.ffn_up_shexp.weight")) {
                    Some((
                        Expert {
                            gate: None,
                            up: linear(mapping, &format!("{p}.ffn_up_shexp"), moe_cfg.shared_ff, hidden)?,
                            down: linear(mapping, &format!("{p}.ffn_down_shexp"), hidden, moe_cfg.shared_ff)?,
                        },
                        None,
                    ))
                } else {
                    None
                };
                let cache = expert_cache.and_then(|c| {
                    let parts: Vec<Vec<fllm_gguf_probe::TensorBytes>> = experts
                        .iter()
                        .map(|e| [Some(&e.up), Some(&e.down)].into_iter().flatten().filter_map(|l| l.packed_storage().map(|(_, bb)| bb.clone())).collect())
                        .collect();
                    c.register_layer(i, moe_cfg.used, &parts)
                });
                moes.push(Some(Box::new(Moe {
                    router: linear(mapping, &format!("{p}.ffn_gate_inp"), moe_cfg.experts, hidden)?,
                    bias: Some(vector(mapping, &format!("{p}.exp_probs_b.bias"), moe_cfg.experts)?),
                    experts,
                    cache,
                    shared,
                    latent: Some((
                        linear(mapping, &format!("{p}.ffn_latent_down"), latent, hidden)?,
                        linear(mapping, &format!("{p}.ffn_latent_up"), hidden, latent)?,
                    )),
                    latent_norm: None,
                    tid2eid: None,
                    post_expert_norm: None,
                    shared_norm: None,
                })));
                dense.push(None);
                pre_exp_norm.push(load_norm(mapping, &format!("{p}.ffn_pre_exp_norm"), hidden)?);
                routed_norm.push(Some(vector(mapping, &format!("{p}.ffn_routed_norm.weight"), latent)?));
            } else if has_tensor(mapping, &format!("{p}.ffn_up.weight")) {
                dense.push(Some(NemoDense {
                    up: linear(mapping, &format!("{p}.ffn_up"), cfg.layer_ff(i), hidden)?,
                    down: linear(mapping, &format!("{p}.ffn_down"), hidden, cfg.layer_ff(i))?,
                }));
                moes.push(None);
                pre_exp_norm.push(None);
                routed_norm.push(None);
            } else {
                dense.push(None);
                moes.push(None);
                pre_exp_norm.push(None);
                routed_norm.push(None);
            }
        }
        Ok(Self {
            layers,
            dense,
            moe: moes,
            pre_exp_norm,
            routed_norm,
            head_read: vec3(mapping, "hc_head_read.weight")?,
        })
    }
}

fn linear(mapping: &MappedGguf, base: &str, rows: usize, cols: usize) -> Result<Linear, String> {
    let mut l = Linear::load(mapping, base, rows, cols)?;
    l.enable_fast_cpu();
    Ok(l)
}


impl RustDecoder {
    /// All layers of the model for a batch. `key`/`value` are the host KV pools (only MQA
    /// layers write there); GDP state lives in `self.states` (conv history + `k_dim x v_dim`
    /// state in `rec`). The norm weight of a read rides in `self.layers[i]` (attn/ffn norm).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn nemo_layers(
        &self,
        x: &[f32],
        positions: &[usize],
        tables: &[i64],
        lengths: &[i64],
        key: &mut [u16],
        value: &mut [u16],
    ) -> Result<Vec<f32>, String> {
        let cfg = &self.cfg;
        let model = self.nemo.as_deref().ok_or("NemoChonk weights missing")?;
        let (rows, hidden) = (positions.len(), cfg.hidden);
        let mut streams = vec![0.0f32; rows * 3 * hidden];
        for r in 0..rows {
            for s in 0..3 {
                streams[(r * 3 + s) * hidden..(r * 3 + s + 1) * hidden].copy_from_slice(&x[r * hidden..(r + 1) * hidden]);
            }
        }
        let mut workspace = compute::ProjectionGroupWorkspace::default();
        for (i, layer) in model.layers.iter().enumerate() {
            let attn_w = self.layers[i].attn_norm.as_ref().map(|n| n.weight.as_slice());
            let (mut cur, shortcut_in) = {
                let _span = crate::cpu_profile::ops::span(crate::cpu_profile::ops::MIX);
                let cur = stream_read(&streams, &layer.hc_attn_read, rows, hidden, attn_w, cfg.eps);
                let shortcut_in = if let (Some(read), Some(norm)) = (&layer.hc_moe_read, &model.pre_exp_norm[i]) {
                    let w = norm.weight.as_slice();
                    Some(stream_read(&streams, read, rows, hidden, Some(w), cfg.eps))
                } else {
                    None
                };
                (cur, shortcut_in)
            };
            if let Some(norm) = &self.layers[i].attn_norm {
                if norm.bias.is_some() {
                    for row in cur.chunks_exact_mut(hidden) {
                        layer_norm(row, &norm.weight, norm.bias.as_deref(), cfg.eps);
                    }
                }
            }
            let branch = match &layer.mixer {
                NemoMixer::Gdp(g) => self.nemo_gdp(g, &layer.out, i, &cur, tables, lengths)?,
                NemoMixer::Mqa(m) => {
                    let _span = crate::cpu_profile::ops::span(crate::cpu_profile::ops::ATTENTION);
                    self.nemo_mqa(m, &layer.out, i, &cur, positions, tables, key, value)?
                }
            };
            Self::nemo_write(&mut streams, &layer.hc_attn_mix, &layer.hc_attn_write, &branch, rows, hidden);
            if let Some(read_w) = &layer.hc_ffn_read {
                let (write_w, mix_w) = (
                    layer.hc_ffn_write.as_ref().ok_or("NemoChonk layer has an FFN read without a write")?,
                    layer.hc_ffn_mix.as_ref().ok_or("NemoChonk layer has an FFN read without a mix")?,
                );
                let ffn_w = self.layers[i].ffn_norm.as_ref().map(|n| n.weight.as_slice());
                let fcur = stream_read(&streams, read_w, rows, hidden, ffn_w, cfg.eps);
                let fout = if let Some(moe) = &model.moe[i] {
                    let routed_in = shortcut_in.as_ref().ok_or("NemoChonk MoE layer without shortcut input")?;
                    self.nemo_moe_forward(i, moe, &fcur, routed_in, &mut workspace)?
                } else if let Some(d) = &model.dense[i] {
                    self.nemo_dense(d, &fcur)?
                } else {
                    return Err(format!("NemoChonk layer {i} has no feed-forward"));
                };
                Self::nemo_write(&mut streams, mix_w, write_w, &fout, rows, hidden);
            }
        }
        let head_w = self.final_norm.as_ref().expect("NemoChonk files carry an output norm").weight.as_slice();
        Ok(stream_read(&streams, &model.head_read, rows, hidden, Some(head_w), cfg.eps))
    }

    /// llama.cpp `write`: `streams = mix @ streams + write[:, None] * update`.
    /// A diagonal mix (every real file) is applied in place; the general case copies once.
    fn nemo_write(streams: &mut [f32], mix: &[f32], write_w: &[f32], block: &[f32], rows: usize, hidden: usize) {
        debug_assert_eq!(streams.len(), rows * 3 * hidden);
        let diagonal = mix.len() == 9 && (1..9).all(|j| j % 4 != 0 && mix[j] == 0.0 || j % 4 == 0);
        if diagonal {
            let diag = [mix[0], mix[4], mix[8]];
            crate::cpu_spin::chunks_mut(streams, 3 * hidden, |r, streams| {
                let b = &block[r * hidden..(r + 1) * hidden];
                for (a, dst) in streams.chunks_exact_mut(hidden).enumerate() {
                    let (d, w) = (diag[a], write_w[a]);
                    for (o, x) in dst.iter_mut().zip(b) {
                        *o = d * *o + w * x;
                    }
                }
            });
            return;
        }
        let old = streams.to_vec();
        for r in 0..rows {
            for a in 0..3 {
                let dst = &mut streams[(r * 3 + a) * hidden..(r * 3 + a + 1) * hidden];
                let b = &block[r * hidden..(r + 1) * hidden];
                for (d, o) in dst.iter_mut().enumerate() {
                    let mixed: f32 = (0..3).map(|j| mix[a * 3 + j] * old[(r * 3 + j) * hidden + d]).sum();
                    *o = mixed + write_w[a] * b[d];
                }
            }
        }
    }

    fn nemo_dense(&self, d: &NemoDense, x: &[f32]) -> Result<Vec<f32>, String> {
        let limit = self.cfg.nemochonk.as_ref().map_or(16.0, |nc| nc.relu_clamp);
        let mut h = d.up.forward(x)?;
        relu_sqr_clamped(&mut h, limit);
        d.down.forward(&h)
    }

    /// Shortcut latent MoE: routing and the latent projection read `routed_in`;
    /// the shared expert reads the ordinary FFN input `x`. Selection honours
    /// `router_bias_space`; weights are the plain sigmoid scores of the chosen
    /// experts, renormalised and scaled (llama.cpp `build_moe_ffn`).
    fn nemo_moe_forward(
        &self,
        layer_idx: usize,
        moe: &Moe,
        x: &[f32],
        routed_in: &[f32],
        workspace: &mut compute::ProjectionGroupWorkspace,
    ) -> Result<Vec<f32>, String> {
        let model = self.nemo.as_deref().ok_or("NemoChonk weights missing")?;
        let nc = self.cfg.nemochonk.as_ref().ok_or("missing NemoChonk configuration")?;
        let moe_cfg = self.cfg.moe.as_ref().ok_or("MoE layer without MoE configuration")?;
        let hidden = self.cfg.hidden;
        let tokens = x.len() / hidden;
        let routed = {
            let _span = crate::cpu_profile::ops::span(crate::cpu_profile::ops::ROUTER);
            self.nemo_route(moe, routed_in, nc.router_bias_on_logits)?
        };
        let (down, up) = moe.latent.as_ref().ok_or("NemoChonk MoE without latent projections")?;
        let latent_in = {
            let _span = crate::cpu_profile::ops::span(crate::cpu_profile::ops::PROJ);
            down.forward(routed_in)?
        };
        let width = moe_cfg.latent.ok_or("NemoChonk MoE without a latent size")?;
        let limit = nc.relu_clamp;
        let mut out = vec![0.0f32; tokens * width];
        // Fused queues first (decode: one token through all active experts; prompt: per-expert
        // rows). The queues need a gate projection, so ungated experts run up/down through the
        // same joined panels by treating the activation as a unary map on the up result.
        let fused_dec = tokens == 1 && {
            let _span = crate::cpu_profile::ops::span(crate::cpu_profile::ops::EXPERTS);
            self.nemo_fused_decode(moe, &routed, &latent_in, &mut out, limit, workspace)
        };
        if !fused_dec {
            // One task per expert, then one per token: a token adds its experts in ascending order.
            let _span = crate::cpu_profile::ops::span(crate::cpu_profile::ops::EXPERTS);
            let active: Vec<usize> = (0..routed.len()).filter(|&e| !routed[e].is_empty()).collect();
            let results = crate::cpu_spin::collect(active.len(), |i| -> Result<Vec<f32>, String> {
                let (expert, assigned) = (&moe.experts[active[i]], &routed[active[i]]);
                let mut gathered = Vec::with_capacity(assigned.len() * width);
                assigned.iter().for_each(|&(t, _)| gathered.extend_from_slice(&latent_in[t * width..(t + 1) * width]));
                let mut h = expert.up.forward(&gathered)?;
                relu_sqr_clamped(&mut h, limit);
                expert.down.forward(&h)
            });
            let results = results.into_iter().collect::<Result<Vec<_>, _>>()?;
            // (result, row, weight) per token
            let mut parts: Vec<Vec<(usize, usize, f32)>> = vec![Vec::new(); tokens];
            for (slot, &e) in active.iter().enumerate() {
                routed[e].iter().enumerate().for_each(|(row, &(t, w))| parts[t].push((slot, row, w)));
            }
            crate::cpu_spin::chunks_mut(&mut out, width, |t, dst| {
                for &(slot, row, w) in &parts[t] {
                    for (d, r) in dst.iter_mut().zip(&results[slot][row * width..(row + 1) * width]) {
                        *d += w * r;
                    }
                }
            });
        }
        if let Some(norm) = model.routed_norm[layer_idx].as_ref() {
            rms(&mut out, norm, self.cfg.eps);
        }
        let mut result = {
            let _span = crate::cpu_profile::ops::span(crate::cpu_profile::ops::PROJ);
            up.forward(&out)?
        };
        if let Some((shared, _)) = &moe.shared {
            let _span = crate::cpu_profile::ops::span(crate::cpu_profile::ops::SHARED);
            let mut h = shared.up.forward(x)?;
            relu_sqr_clamped(&mut h, limit);
            let s = shared.down.forward(&h)?;
            for (d, v) in result.iter_mut().zip(&s) {
                *d += v;
            }
        }
        Ok(result)
    }

    /// One-token fused path for ungated experts: up rows of all active experts in one
    /// joined queue, the activation between, then down rows in a second queue.
    /// Returns false (nothing written) when an expert does not qualify.
    fn nemo_fused_decode(&self, moe: &Moe, routed: &[Vec<(usize, f32)>], latent_in: &[f32], out: &mut [f32], limit: f32, workspace: &mut compute::ProjectionGroupWorkspace) -> bool {
        let width = out.len();
        let mut ups: Vec<&Linear> = Vec::new();
        let mut downs: Vec<&Linear> = Vec::new();
        let mut weights: Vec<f32> = Vec::new();
        for (e, assigned) in moe.experts.iter().zip(routed) {
            let Some(&(_, w)) = assigned.first() else { continue };
            ups.push(&e.up);
            downs.push(&e.down);
            weights.push(w);
        }
        if ups.is_empty() {
            return true;
        }
        let activate = |h: &mut [f32]| crate::cpu_elementwise::relu_sqr_tanh(h, limit);
        let Some(results) = Linear::forward_experts_ungated(&ups, &downs, latent_in, &activate, workspace) else {
            return false;
        };
        if results.iter().any(|r| r.len() != width) {
            return false;
        }
        for (r, &w) in results.iter().zip(&weights) {
            for (d, v) in out.iter_mut().zip(r) {
                *d += w * v;
            }
        }
        true
    }

    /// Routing with the bias in score or logit space (llama.cpp `build_moe_ffn`):
    /// selection on the biased values, weights on the unbiased sigmoid scores,
    /// renormalised over the chosen experts and multiplied by the routed scale.
    fn nemo_route(&self, moe: &Moe, input: &[f32], on_logits: bool) -> Result<Vec<Vec<(usize, f32)>>, String> {
        let cfg = self.cfg.moe.as_ref().ok_or("MoE layer without MoE configuration")?;
        let hidden = self.cfg.hidden;
        let tokens = input.len() / hidden;
        let experts = cfg.experts;
        let logits = moe.router.forward(input)?;
        let bias: &[f32] = moe.bias.as_deref().unwrap_or(&[]);
        let mut routed: Vec<Vec<(usize, f32)>> = vec![Vec::new(); experts];
        for t in 0..tokens {
            let row = &logits[t * experts..(t + 1) * experts];
            let scores: Vec<f32> = row.iter().map(|x| 1.0 / (1.0 + (-*x).exp())).collect();
            let selection: Vec<f32> = row
                .iter()
                .enumerate()
                .map(|(i, &l)| if on_logits { l } else { scores[i] } + bias.get(i).copied().unwrap_or(0.0))
                .collect();
            if cfg.used == 1 {
                let i = router_pick(row, bias, on_logits);
                routed[i].push((t, cfg.weight_scale));
                continue;
            }
            let mut order: Vec<usize> = (0..experts).collect();
            let rank = |&a: &usize, &b: &usize| selection[b].total_cmp(&selection[a]).then(a.cmp(&b));
            if cfg.used < order.len() {
                order.select_nth_unstable_by(cfg.used - 1, rank);
                order[..cfg.used].sort_by(rank);
            } else {
                order.sort_by(rank);
            }
            let total: f32 = order[..cfg.used].iter().map(|&i| scores[i]).sum();
            for &i in &order[..cfg.used] {
                let w = if cfg.normalize { scores[i] / total } else { scores[i] };
                routed[i].push((t, w * cfg.weight_scale));
            }
        }
        if let Some(cache) = &moe.cache {
            let active: Vec<usize> = routed.iter().enumerate().filter(|(_, r)| !r.is_empty()).map(|(e, _)| e).collect();
            cache.on_route(&active, tokens);
        }
        Ok(routed)
    }

    /// GDP mixer: fused projections, depthwise convolution, R delta sub-steps per token
    /// over a `k_dim x v_dim` state per head (see `cpu_gdp`).
    fn nemo_gdp(&self, g: &Gdp, out_proj: &Linear, layer: usize, x: &[f32], tables: &[i64], lengths: &[i64]) -> Result<Vec<f32>, String> {
        let nc = self.cfg.nemochonk.as_ref().ok_or("missing NemoChonk configuration")?;
        let (heads, kd, vd, steps, ksz) = (nc.gdp_heads, nc.gdp_kdim, nc.gdp_vdim, nc.gdp_steps, nc.conv_kernel);
        let rows = lengths.len();
        let inner = heads * vd;
        let qkv_dim = heads * kd + steps * (heads * kd + inner);
        let params = crate::cpu_gdp::Layer {
            heads,
            k_dim: kd,
            v_dim: vd,
            steps,
            conv_kernel: ksz,
            eps: self.cfg.eps,
            decay_min: nc.decay_min,
            conv: &g.conv,
            dt_bias: &g.dt_bias,
            a: &g.a,
            norm: &g.norm,
        };
        // one joined projection group for q/k/v (llama.cpp concatenates the same three)
        let parts = {
            let _span = crate::cpu_profile::ops::span(crate::cpu_profile::ops::PROJ);
            Linear::forward_group(&[&g.q, &g.k, &g.v], x)?
        };
        let (alpha, beta, gate) = {
            let _span = crate::cpu_profile::ops::span(crate::cpu_profile::ops::PROJ);
            let p = Linear::forward_group(&[&g.alpha, &g.beta, &g.gate], x)?;
            let [a, b, c] = p.try_into().map_err(|_| "GDP small-projection group")?;
            (a, b, c)
        };
        let mut out = vec![0.0f32; rows * inner];
        let blank = || LayerState {
            len: 0,
            conv: vec![0.0; qkv_dim * (ksz - 1)],
            rec: vec![0.0; heads * kd * vd],
        };
        self.for_each_run(layer, tables, lengths, &blank, |start, end, state| {
            let _span = crate::cpu_profile::ops::span(crate::cpu_profile::ops::DELTA);
            let n = end - start;
            let part = |i: usize, stride: usize| crate::cpu_kda::Part { data: &parts[i], stride, offset: start * stride };
            crate::cpu_gdp::run(
                &params,
                &mut state.conv,
                &mut state.rec,
                (
                    [part(0, heads * kd), part(1, steps * heads * kd), part(2, steps * inner)],
                    &alpha[start * heads..end * heads],
                    &beta[start * steps * heads..end * steps * heads],
                    &gate[start * inner..end * inner],
                ),
                &mut out[start * inner..end * inner],
                n,
            );
        })?;
        out_proj.forward(&out)
    }

    /// MQA mixer with the lightning indexer over the host KV pools.
    #[allow(clippy::too_many_arguments)]
    fn nemo_mqa(
        &self,
        m: &Mqa,
        out_proj: &Linear,
        layer: usize,
        x: &[f32],
        positions: &[usize],
        tables: &[i64],
        key: &mut [u16],
        value: &mut [u16],
    ) -> Result<Vec<f32>, String> {
        let cfg = &self.cfg;
        let nc = cfg.nemochonk.as_ref().ok_or("missing NemoChonk configuration")?;
        let rows = positions.len();
        let (heads, hd) = (cfg.heads, cfg.head_dim);
        let idx_dim = nc.indexer_dim;
        let (fmt_k, fmt_v) = self.kv_formats();
        let (key_region, value_region) = (self.key_region(layer), self.value_region(layer));
        let slot_of = |r: usize, p: usize| tables[r * self.stride + p / self.block_size] as usize * self.block_size + p % self.block_size;
        let parts = Linear::forward_group(&[&m.q, &m.k, &m.v, &m.idx_k, &m.idx_proj], x)?;
        let (q, k, v) = (&parts[0], &parts[1], &parts[2]);
        // indexer keys (LayerNorm with bias over the key), queries from the normed input
        let mut idx_k = parts[3].clone();
        crate::cpu_spin::chunks_mut(&mut idx_k, idx_dim, |_, row| {
            layer_norm(row, &m.idx_knorm_w, Some(&m.idx_knorm_b), nc.indexer_norm_eps);
        });
        let mut qn = x.to_vec();
        crate::cpu_spin::chunks_mut(&mut qn, cfg.hidden, |_, row| {
            layer_norm(row, &m.idx_qnorm_w, Some(&m.idx_qnorm_b), nc.indexer_norm_eps);
        });
        let iq = m.idx_qb.forward(&qn)?;
        let weights = &parts[4];
        let wscale = 1.0 / ((idx_dim * nc.indexer_heads) as f32).sqrt();
        // store this batch's indexer keys and k/v first: every row may then read them
        let mut store = self.dsa.keys.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if store.len() < cfg.layers {
            store.resize_with(cfg.layers, Vec::new);
        }
        if store[layer].is_empty() {
            store[layer] = vec![0.0; self.pool_blocks * self.block_size * idx_dim];
        }
        for (r, &position) in positions.iter().enumerate() {
            let slot = slot_of(r, position);
            store[layer][slot * idx_dim..(slot + 1) * idx_dim].copy_from_slice(&idx_k[r * idx_dim..(r + 1) * idx_dim]);
            self.write_cache(key, key_region, slot, &k[r * hd..(r + 1) * hd], fmt_k);
            self.write_cache(value, value_region, slot, &v[r * hd..(r + 1) * hd], fmt_v);
        }
        let (key, value, index_keys) = (&*key, &*value, store[layer].as_slice());
        let owner = crate::kv_geometry::KvPoolLayout::owner(cfg, layer);
        // the caches in a format the attention kernels read
        let caches = matches!(self.kv_kind, 1 | 2).then(|| {
            let cache = crate::cpu_attention::Cache {
                data: &key[key_region.0..key_region.0 + self.kvl.key_words[owner]],
                slots: self.pool_blocks * self.block_size,
                kv_heads: 1,
                dim: hd,
                q8: self.kv_kind == 2,
            };
            (cache, crate::cpu_attention::Cache { data: &value[value_region.0..value_region.0 + self.kvl.value_words[owner]], ..cache })
        });
        // The positions a row beyond `indexer_topk` attends to: the best by the score of the lightning indexer, ascending.
        let choose = |r: usize| -> Vec<usize> {
            const PART: usize = 256;
            let mut scored = vec![(0.0f32, 0u32); positions[r] + 1];
            crate::cpu_spin::chunks_mut(&mut scored, PART, |part, scored| {
                for (i, entry) in scored.iter_mut().enumerate() {
                    let p = part * PART + i;
                    let slot = slot_of(r, p);
                    let key_row = &index_keys[slot * idx_dim..(slot + 1) * idx_dim];
                    let mut score = 0.0f32;
                    for h in r * nc.indexer_heads..(r + 1) * nc.indexer_heads {
                        score += compute::dot(&iq[h * idx_dim..(h + 1) * idx_dim], key_row).max(0.0) * weights[h] * wscale;
                    }
                    *entry = (score, p as u32);
                }
            });
            scored.select_nth_unstable_by(nc.indexer_topk - 1, |a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            let mut keep: Vec<usize> = scored[..nc.indexer_topk].iter().map(|&(_, p)| p as usize).collect();
            keep.sort_unstable();
            keep
        };
        // One row against the given slots, for the cache formats without a kernel.
        let decoded = |r: usize, slots: &[usize]| -> Vec<f32> {
            let rows_of = |cache: &[u16], region, format| {
                let mut rows = vec![0.0f32; slots.len() * hd];
                rows.chunks_exact_mut(hd).zip(slots).for_each(|(row, &slot)| self.read_slot(cache, region, slot, format, row));
                rows
            };
            let (keys, values) = (rows_of(key, key_region, fmt_k), rows_of(value, value_region, fmt_v));
            let mut out = vec![0.0f32; heads * hd];
            crate::cpu_spin::chunks_mut(&mut out, hd, |h, out| {
                let query = &q[(r * heads + h) * hd..][..hd];
                let mut scores: Vec<f32> = keys.chunks_exact(hd).map(|k| compute::dot(query, k) / (hd as f32).sqrt()).collect();
                let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let sum = crate::cpu_elementwise::exp_shifted(&mut scores, max);
                for (s, v) in scores.iter().zip(values.chunks_exact(hd)) {
                    let w = s / sum;
                    out.iter_mut().zip(v).for_each(|(o, v)| *o += w * v);
                }
            });
            out
        };
        let row_out = heads * hd;
        let mut attn = Vec::with_capacity(rows * row_out);
        let mut first = 0;
        while first < rows {
            // a run of rows that see everything, or that choose
            let all = positions[first] < nc.indexer_topk;
            let end = (first..rows).find(|&r| (positions[r] < nc.indexer_topk) != all).unwrap_or(rows);
            let whole = || {
                let (keys, values) = caches.filter(|_| all)?;
                let lengths: Vec<i64> = positions[first..end].iter().map(|&p| p as i64 + 1).collect();
                let tables = &tables[first * self.stride..end * self.stride];
                crate::cpu_attention::attention(&q[first * row_out..end * row_out], keys, values, tables, &lengths, heads, self.block_size, self.stride)
            };
            if let Some(out) = whole() {
                attn.extend_from_slice(&out);
                first = end;
                continue;
            }
            let of_rows = crate::cpu_spin::collect(end - first, |i| {
                let r = first + i;
                let positions = if all { (0..=positions[r]).collect() } else { choose(r) };
                let slots: Vec<usize> = positions.into_iter().map(|p| slot_of(r, p)).collect();
                let chosen = caches.and_then(|(keys, values)| {
                    let (k, v) = (keys.gather(&slots), values.gather(&slots));
                    let cache = |data| crate::cpu_attention::Cache { data, slots: slots.len(), ..keys };
                    let q = &q[r * row_out..(r + 1) * row_out];
                    crate::cpu_attention::attention(q, cache(&k), cache(&v), &[0], &[slots.len() as i64], heads, slots.len(), 1)
                });
                chosen.unwrap_or_else(|| decoded(r, &slots))
            });
            of_rows.iter().for_each(|row| attn.extend_from_slice(row));
            first = end;
        }
        drop(store);
        out_proj.forward(&attn)
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu_elementwise::relu_sqr_tanh_value as relu_sqr_clamped;

    /// llama.cpp `build_relu_clamp` (llama-graph.cpp:2211): `16 * tanh(x/16)`, then ReLU, then the
    /// square in `LLM_FFN_RELU_SQR`. The old code took `min(relu(x)^2, 16)`.
    #[test]
    fn relu_sqr_tanh_clamp_matches_llama_cpp() {
        // x = 16: 16*tanh(1) = 12.19, squared = 148.49 (old code: min(256, 16) = 16)
        let v = relu_sqr_clamped(16.0, 16.0);
        assert!((v - 148.49).abs() < 0.05, "got {v}");
        assert_eq!(relu_sqr_clamped(-3.0, 16.0), 0.0);
        // small x: tanh clamp is near-identity, so relu(x)^2 = 4
        assert!((relu_sqr_clamped(2.0, 16.0) - 3.96).abs() < 0.05);
        // large x approaches 16^2 = 256
        assert!((relu_sqr_clamped(1000.0, 16.0) - 256.0).abs() < 0.01);
    }

    /// llama.cpp `build_norm` normalises once (llama-graph.cpp:2053-2056): the stream read is
    /// RMS-normalised and then multiplied by the block norm weight. Normalising twice (the old
    /// `nemo_read` + `self.norm`) is wrong whenever a stream component is zero.
    #[test]
    fn stream_read_is_normalised_once() {
        let streams = vec![3.0f32, 4.0, 0.0, 0.0, 0.0, 0.0];
        let got = stream_read(&streams, &[1.0, 0.0, 0.0], 1, 2, Some(&[1.0, 1.0]), 1e-6);
        let ms = got.iter().map(|v| v * v).sum::<f32>() / 2.0;
        assert!((ms - 1.0).abs() < 1e-4, "mean square {ms}, got {got:?}");
        assert!((got[0] - 0.8485281).abs() < 1e-5 && (got[1] - 1.1313708).abs() < 1e-5, "got {got:?}");
    }

    /// Router bias in score space (llama.cpp `build_moe_ffn`): selection on sigmoid+bias, weights
    /// on the plain sigmoid scores. In logit space: selection on logit+bias, same weights.
    #[test]
    fn router_bias_space_selects_like_llama_cpp() {
        let (logits, bias) = ([2.0f32, 0.0], [0.0f32, 1.5]);
        assert_eq!(router_pick(&logits, &bias, false), 1);
        assert_eq!(router_pick(&logits, &bias, true), 0);
    }

    /// The decay clamp applies only when the metadata carries a negative lower bound
    /// (llama.cpp nemochonk.cpp:404-406); a positive bound must not clamp.
    #[test]
    fn decay_clamp_only_for_negative_bound() {
        use crate::cpu_gdp::decay_value;
        // g = -3 * softplus(-2) = -0.3808: above the -1 bound, so unclamped there...
        let g = decay_value(-2.0, -3.0, None);
        assert!((g + 0.3808).abs() < 1e-4, "got {g}");
        assert_eq!(decay_value(-2.0, -3.0, Some(-1.0)), g);
        // ...a positive bound must not clamp either (llama.cpp clamps only for decay_min < 0)
        assert_eq!(decay_value(-2.0, -3.0, Some(0.5)), g);
        // a bound above g clamps up to it
        assert_eq!(decay_value(-2.0, -3.0, Some(-0.1)), -0.1);
    }
}
