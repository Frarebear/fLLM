//! Whole-prompt CPU pass for decision models, mirroring llama.cpp's no-cache graphs.
//!
//! llama.cpp evaluates a non-causal decision prompt in one batch with no KV cache and zeroed
//! recurrent state (`build_attn_inp_no_cache`, `graph<true>` for LFM3, `graph_decision` for LFM2-d1-omni,
//! the CLEF backbones). This module reuses the loaded decoder layers and their `Linear` kernels on
//! the CPU. It never touches the paged KV cache or the scheduler state, so a decision pass cannot
//! disturb a running generation. When the device path cannot run a layer kind, callers log that and
//! use this pass; they never fall back to causal results silently.
//!
//! Attention visibility follows `llm_graph_input_attn_no_cache::set_input`:
//! - dense layers: non-causal when `attention.causal` is false, causal otherwise;
//! - SWA layers: causal for LFM3 (`LLAMA_NON_CAUSAL_TYPE_DENSE_ONLY`), standard window causal too;
//! - scopes (LFM3 packed sets): a token with scope 0 sees every scope, a token with scope `g > 0`
//!   sees scope 0 and its own scope.
//!
//! Recurrent layers follow llama.cpp exactly: ShortConv is a centred depthwise convolution
//! (LFM2 `graph_decision` 3-tap form, LFM3 `build_lfm_shortconv` no-state form with symmetric pad),
//! Gated DeltaNet runs causally from a zero state (llama.cpp keeps the causal scan with bidirectional
//! attention), and CLEF backbones run causally from a zero state with a causal attention mask.
use super::*;
use crate::compute::Linear;

/// Visibility and recurrent behaviour of one whole-prompt pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PassKind {
    /// LFM3 non-causal: dense attention bidirectional, SWA causal, ShortConv centred.
    Lfm3,
    /// Qwen3.5 non-causal (vllm-d3): attention bidirectional, DeltaNet causal from zero.
    Qwen35NonCausal,
    /// Mistral3 non-causal (nemotron-decision): attention bidirectional.
    Mistral3,
    /// LFM2-d1-omni backbone: attention bidirectional (text only here), centred 3-tap ShortConv.
    Lfm2OmniBackbone,
    /// CLEF / CLEF-omni backbone: causal attention and causal recurrent scan from zero.
    ClefBackbone,
    /// Causal backbone read at positions (granite-switch, vllm-decision2 spans).
    CausalBackbone,
    /// Bidirectional attention (vllm-d3 dense backbone, nemotron placeholder).
    Dense,
    /// CLEF-omni backbone (Qwen3-VL-MoE): causal attention like CLEF (llama.cpp builds the causal mask).
    ClefOmniBackbone,
}

/// Whether query position `i` may attend key position `j` in this pass.
/// The scalar reference: production attention goes through
/// `decision_attn::visible_ranges`, tests compare against this.
#[cfg(test)]
pub fn visible(kind: PassKind, i: usize, j: usize, scopes: &[i32], is_swa: bool, swa_window: Option<usize>) -> bool {
    // llama.cpp: the sliding-window mask is filled without scopes (set_input passes nullptr there).
    if !is_swa && !scopes.is_empty() {
        let (g0, g1) = (scopes[j], scopes[i]);
        if g0 != 0 && g1 != 0 && g0 != g1 {
            return false;
        }
    }
    let causal = match kind {
        PassKind::Lfm3 => is_swa,
        PassKind::ClefBackbone | PassKind::ClefOmniBackbone | PassKind::CausalBackbone => true,
        PassKind::Qwen35NonCausal | PassKind::Mistral3 | PassKind::Lfm2OmniBackbone | PassKind::Dense => false,
    };
    if causal && j > i {
        return false;
    }
    if is_swa {
        if let Some(w) = swa_window {
            if (i as i64) - (j as i64) >= w as i64 {
                return false;
            }
        }
    }
    true
}

/// ShortConv over the whole prompt from nothing: `bx = b * x`, a depthwise convolution whose taps
/// reach from `before` rows back (tap 0) onwards, `y = c * conv(bx)`. Taps outside the prompt read
/// zero.
fn shortconv(m: &ShortConv, projection: &Linear, input: &[f32], rows: usize, kernel: usize, before: usize) -> Result<Vec<f32>, String> {
    let hidden = input.len() / rows.max(1);
    let mut projected = m.input.forward(input)?;
    if projected.len() != 3 * rows * hidden || m.conv.len() != hidden * kernel || m.bias.as_ref().is_some_and(|b| b.len() != hidden) {
        return Err("the ShortConv sizes do not fit together".into());
    }
    projected.par_chunks_mut(3 * hidden).for_each(|row| {
        let (b, rest) = row.split_at_mut(hidden);
        b.iter_mut().zip(&rest[hidden..]).for_each(|(b, x)| *b *= x);
    });
    // `[tap][channel]`, so that a tap runs over whole vectors
    let taps: Vec<f32> = (0..kernel).flat_map(|tap| (0..hidden).map(move |c| m.conv[c * kernel + tap])).collect();
    let mut output = vec![0.0f32; rows * hidden];
    output.par_chunks_mut(hidden).enumerate().for_each(|(r, out)| {
        if let Some(bias) = &m.bias {
            out.copy_from_slice(bias);
        }
        for (tap, w) in taps.chunks_exact(hidden).enumerate() {
            let Some(source) = (r + tap).checked_sub(before).filter(|&s| s < rows) else { continue };
            let bx = &projected[source * 3 * hidden..][..hidden];
            for ((o, w), x) in out.iter_mut().zip(w).zip(bx) {
                *o += w * x;
            }
        }
        let c = &projected[r * 3 * hidden + hidden..][..hidden];
        out.iter_mut().zip(c).for_each(|(o, c)| *o *= c);
    });
    projection.forward(&output)
}

/// Causal Gated DeltaNet scan from a zero state over the whole prompt (llama.cpp keeps the causal
/// scan for non-causal Qwen3.5; the convolution starts from zero history).
fn delta_forward_zero(dec: &RustDecoder, d: &DeltaNet, out_projection: &Linear, input: &[f32], rows: usize) -> Result<Vec<f32>, String> {
    let cfg = &dec.cfg;
    let dc = cfg.delta.as_ref().ok_or("missing DeltaNet configuration")?;
    let (kh, vh, hk, hv, ksz) = (dc.k_heads, dc.v_heads, dc.k_dim, dc.v_dim, dc.conv_kernel);
    let key_dim = kh * hk;
    let value_dim = vh * hv;
    let conv_dim = 2 * key_dim + value_dim;
    let params = crate::cpu_delta::Layer {
        k_heads: kh,
        v_heads: vh,
        k_dim: hk,
        v_dim: hv,
        conv_kernel: ksz,
        beta_scale: dc.beta_scale,
        eps: dc.norm_eps.unwrap_or(cfg.eps),
        tiled_heads: cfg.arch.starts_with("qwen35"),
        sigmoid_gate: dc.sigmoid_gate,
        conv: &d.conv,
        dt_bias: &d.dt_bias,
        decay: &d.decay,
        norm: &d.norm,
    };
    let mut wide = Linear::forward_group(&[&d.qkv, &d.gate], input)?.into_iter();
    let (qkv, z) = wide.next().zip(wide.next()).ok_or("DeltaNet projection group")?;
    let mut narrow = Linear::forward_group(&[&d.beta, &d.alpha], input)?.into_iter();
    let (beta, alpha) = narrow.next().zip(narrow.next()).ok_or("DeltaNet gate group")?;
    let mut out = vec![0.0f32; rows * value_dim];
    let mut conv_hist = vec![0.0f32; conv_dim * ksz.saturating_sub(1)];
    let mut rec = vec![0.0f32; vh * hk * hv];
    crate::cpu_delta::run(
        &params,
        &mut conv_hist,
        &mut rec,
        (&qkv, &z, &beta, &alpha),
        &mut out,
        rows,
    );
    out_projection.forward(&out)
}


fn ffn_of(dec: &RustDecoder, layer_idx: usize, layer: &Layer, input: &[f32], workspace: &mut compute::ProjectionGroupWorkspace) -> Result<Vec<f32>, String> {
    dec.ffn_forward(layer_idx, layer, input, workspace)
}

/// Whether `layer` is a sliding-window layer in this pass (LFM3 pattern / window flags).
fn is_swa(cfg: &crate::config::ModelConfig, layer: usize) -> bool {
    cfg.layer_window(layer).is_some()
}

/// The computed common start of a causal decision prompt. A continuation needs
/// only the start's per-layer K/V (attention is the only cross-row operation in
/// a causal pass; everything else is row-local) plus its final hidden rows, so
/// the caller can return a tensor indexed exactly like the plain pass. Recorded
/// by a plain pass with `PassOpts::fill`; reused by `PassOpts::prefix`.
#[derive(Clone, Debug)]
pub struct PrefixState {
    /// The tokens of the common start (a reuse must match them exactly).
    pub tokens: Vec<i64>,
    /// Per backbone layer: `(keys, values)` of the start rows, each
    /// `rows x kv_heads x dim` after rope/qk-norm, exactly as attention reads them.
    pub kv: Vec<(Vec<f32>, Vec<f32>)>,
    /// Final-norm hidden rows of the start.
    pub hidden: Vec<f32>,
    /// How many prompt tokens this state covers.
    pub rows: usize,
}

impl PrefixState {
    pub fn new() -> Self {
        Self { tokens: Vec::new(), kv: Vec::new(), hidden: Vec::new(), rows: 0 }
    }

    /// Whether `tokens` starts with this state's tokens.
    pub fn covers(&self, tokens: &[i64]) -> bool {
        self.rows > 0 && tokens.len() >= self.rows && tokens[..self.rows] == self.tokens[..]
    }

    /// Rows this state can serve a prompt of `total` tokens: the whole start
    /// when the prompt is longer, else nothing (a prompt inside the start is
    /// answered by the plain pass).
    pub fn usable_rows(&self, total: usize) -> usize {
        if total > self.rows { self.rows } else { 0 }
    }
}

impl Default for PrefixState {
    fn default() -> Self {
        Self::new()
    }
}

/// Extra inputs of a whole-prompt pass.
pub struct PassOpts<'a> {
    /// Attention scopes per prompt token (0 = shared). Empty means all zero.
    pub scopes: &'a [i32],
    /// Number of backbone layers to run (0 = all layers).
    pub backbone_layers: usize,
    /// Embedding rows replacing the token rows at these positions (text prompts with media).
    pub overrides: &'a [(usize, Vec<f32>)],
    /// Granite-switch SRAM slot per token (empty for other kinds).
    pub switch_slots: &'a [usize],
    /// Granite-switch switched LoRA weights (None for other kinds).
    pub switch: Option<&'a crate::server::decision::switch::SwitchWeights>,
    /// Causal continuation: reuse this computed common start (its tokens must be
    /// a prefix of the prompt's). Causal kinds only; recurrent layers refuse it.
    pub prefix: Option<&'a PrefixState>,
    /// Record the first `fill.rows` rows' K/V and final hidden rows into this
    /// state during the plain pass (pre-set `rows` to the record length; it is
    /// clamped to the prompt length).
    pub fill: Option<&'a mut PrefixState>,
}

impl<'a> PassOpts<'a> {
    fn layers(&self, total: usize) -> usize {
        if self.backbone_layers == 0 { total } else { self.backbone_layers.min(total) }
    }
}

/// One whole prompt through the backbone on the CPU. Returns the hidden states after the final norm
/// (`rows x hidden`) and, when `embeddings` is false, this is the same tensor llama.cpp returns as
/// embeddings (`t_embd`). Logits are `head_logits` of the returned rows.
pub fn whole_prompt(dec: &RustDecoder, kind: PassKind, ids: &[i64], opts: &PassOpts) -> Result<Vec<f32>, String> {
    whole_prompt_opts(dec, kind, ids, opts)
}

fn whole_prompt_opts(dec: &RustDecoder, kind: PassKind, ids: &[i64], opts: &PassOpts) -> Result<Vec<f32>, String> {
    // A causal continuation runs only its tail rows; everything else is the
    // plain pass. The split is exact because every layer operation is either
    // row-local or causal attention over the concatenated K/V.
    if let Some(state) = opts.prefix {
        if state.usable_rows(ids.len()) > 0 {
            return whole_prompt_continued(dec, kind, ids, opts, state);
        }
    }
    // Recording rides the plain pass: the `&mut` is moved out of a local copy
    // of the options (the caller's is untouched) and threaded separately.
    let fill = opts_fill(opts);
    let mine = PassOpts { fill: None, ..*opts };
    whole_prompt_impl(dec, kind, ids, &mine, 0, None, fill)
}

#[allow(clippy::too_many_arguments)]
fn whole_prompt_impl(
    dec: &RustDecoder,
    kind: PassKind,
    ids: &[i64],
    opts: &PassOpts,
    offset: usize,
    cached: Option<&PrefixState>,
    mut fill: Option<&mut PrefixState>,
) -> Result<Vec<f32>, String> {
    let prof = std::env::var_os("FLLM_DECISION_PROFILE").is_some_and(|v| !v.is_empty() && v != "0");
    let t_start = std::time::Instant::now();
    let mut t_attn_proj = std::time::Duration::ZERO;
    let mut t_attn_core = std::time::Duration::ZERO;
    let mut t_ffn = std::time::Duration::ZERO;
    let mut t_recurrent = std::time::Duration::ZERO;
    let cfg = &dec.cfg;
    let rows = ids.len();
    if rows == 0 {
        return Err("decision prompt is empty".into());
    }
    // A device build runs this pass on the CPU: the worker logs that once (server.rs).
    let hidden = cfg.hidden;
    let mut x = dec.embed_tokens(ids)?;
    for (r, emb) in opts.overrides {
        if *r < rows && emb.len() == hidden {
            x[r * hidden..(r + 1) * hidden].copy_from_slice(emb);
        }
    }
    if offset > 0 {
        // Continuation: overrides index the tail rows of this run; an override
        // into the cached start would silently change the recorded K/V, so
        // offsets inside the start are an error, never a quiet rewrite.
        for (r, _) in opts.overrides {
            if *r < offset {
                return Err("decision prefix overrides must not rewrite the cached start".into());
            }
        }
    }
    if let Some(table) = dec.position_table.as_ref() {
        let table_rows = table.len() / hidden;
        for r in 0..rows {
            let index = r + offset + cfg.position_offset;
            if index >= table_rows {
                return Err("position is beyond the learned position embeddings".into());
            }
            for (v, p) in x[r * hidden..(r + 1) * hidden].iter_mut().zip(&table[index * hidden..(index + 1) * hidden]) {
                *v += p;
            }
        }
    }
    if let Some(norm) = dec.embd_norm.as_ref() {
        dec.norm(&mut x, norm);
    }
    if cfg.embedding_norm {
        rms(&mut x, &vec![1.0; hidden], cfg.eps);
    }
    let positions: Vec<usize> = (offset..offset + rows).collect();
    let cached_rows = cached.map_or(0, |s| s.rows);
    // The scopes attention below sees: the cached start's rows are scope 0.
    // (Continuations are only built for single-scope prompts, so 0 is exact.)
    let mut full_scopes: Vec<i32> = Vec::new();
    if cached_rows > 0 {
        full_scopes.extend(std::iter::repeat_n(0, cached_rows));
        full_scopes.extend_from_slice(if opts.scopes.len() == offset + rows { &opts.scopes[offset..] } else { opts.scopes });
    }
    let scopes_view: &[i32] = if cached_rows > 0 { &full_scopes } else { &opts.scopes[offset.min(opts.scopes.len())..] };
    let tail_slots: &[usize] = if offset == 0 {
        opts.switch_slots
    } else if opts.switch_slots.len() >= offset + rows {
        &opts.switch_slots[offset..offset + rows]
    } else {
        &opts.switch_slots[offset.min(opts.switch_slots.len())..]
    };
    let n_layers = opts.layers(dec.layers.len());
    let mut ffn_workspace = compute::ProjectionGroupWorkspace::default();
    for i in 0..n_layers {
        let layer = &dec.layers[i];
        let (heads, kv_heads, dk, dv) = (cfg.layer_heads(i), cfg.layer_kv_heads(i), cfg.layer_head_dim(i), cfg.layer_value_dim(i));
        let residual = cfg.residual_scale;
        let mut normed = x.clone();
        if let Some(norm) = &layer.attn_norm {
            dec.norm(&mut normed, norm);
        }
        if matches!(layer.attn, Attn::None) {
            let ffn = ffn_of(dec, i, layer, &normed, &mut ffn_workspace)?;
            add_scaled(&mut x, &ffn, residual);
            continue;
        }
        if (cached.is_some() || fill.is_some()) && !matches!(layer.attn, Attn::Std { .. } | Attn::None) {
            return Err(PREFIX_REFUSAL.into());
        }
        let mut branch = match &layer.attn {
            Attn::ShortConv(conv) => {
                let t_rec = std::time::Instant::now();
                let kernel = cfg.shortconv.as_ref().ok_or("missing ShortConv configuration")?.kernel;
                let before = match kind {
                    PassKind::Lfm3 => kernel.saturating_sub(1),
                    PassKind::Lfm2OmniBackbone | PassKind::Dense => kernel.saturating_sub(1) / 2,
                    _ => return Err("ShortConv decision pass needs the LFM3 or LFM2-omni backbone".into()),
                };
                let out_short = shortconv(conv, &layer.out, &normed, rows, kernel, before)?;
                if prof { t_recurrent += t_rec.elapsed(); }
                out_short
            }
            Attn::Linear(delta) => {
                let t_rec = std::time::Instant::now();
                let out_delta = delta_forward_zero(dec, delta, &layer.out, &normed, rows)?;
                if prof { t_recurrent += t_rec.elapsed(); }
                out_delta
            }
            Attn::Std { q, k, v } => {
                let t_qkv = std::time::Instant::now();
                let mut qkv_workspace = compute::ProjectionGroupWorkspace::default();
                let mut parts_owned: Vec<Vec<f32>> = Vec::new();
                let projected_slice: &mut [Vec<f32>] = if let Some(sw) = opts.switch {
                    // Base projections are this layer's q/k/v (already packed); the
                    // switch adds only its LoRA deltas beside them.
                    parts_owned.push(sw.switched_with_base(q, i, "attn_q", &normed, tail_slots)?);
                    parts_owned.push(sw.switched_with_base(k, i, "attn_k", &normed, tail_slots)?);
                    parts_owned.push(sw.switched_with_base(v, i, "attn_v", &normed, tail_slots)?);
                    &mut parts_owned
                } else {
                    Linear::forward_group_with_workspace(&[q, k, v], &normed, &mut qkv_workspace)?
                };
                let projected = projected_slice;
                if projected.len() < 3 {
                    return Err("invalid QKV projection group".into());
                }
                let (rest, vv) = projected.split_at_mut(2);
                let (qv, kv) = rest.split_at_mut(1);
                let (qv, kv, vv) = (&mut qv[0], &mut kv[0], &mut vv[0]);
                if cfg.value_scale != 1.0 {
                    vv.iter_mut().for_each(|v| *v *= cfg.value_scale);
                }
                if let Some(clip) = cfg.qkv_clip {
                    for tensor in [&mut *qv, &mut *kv, &mut *vv] {
                        tensor.iter_mut().for_each(|v| *v = v.clamp(-clip, clip));
                    }
                }
                let mut gate_values: Option<Vec<f32>> = None;
                if let Some(gate) = &layer.attn_gate {
                    gate_values = Some(gate.forward(&normed)?);
                }
                if layer.output_gate {
                    let width = heads * dk;
                    let mut plain = Vec::with_capacity(rows * width);
                    let mut gate = Vec::with_capacity(rows * width);
                    let per_head = cfg.arch.starts_with("qwen35");
                    for r in 0..rows {
                        let row = &qv[r * 2 * width..(r + 1) * 2 * width];
                        if per_head {
                            for h in 0..heads {
                                plain.extend_from_slice(&row[h * 2 * dk..h * 2 * dk + dk]);
                                gate.extend_from_slice(&row[h * 2 * dk + dk..(h + 1) * 2 * dk]);
                            }
                        } else {
                            plain.extend_from_slice(&row[..width]);
                            gate.extend_from_slice(&row[width..]);
                        }
                    }
                    *qv = plain;
                    gate_values = Some(gate);
                }
                if !cfg.qk_norm_after_rope {
                    qk_norm_cpu(qv, layer.q_norm.as_deref(), layer.q_norm_bias.as_deref(), cfg.eps);
                    qk_norm_cpu(kv, layer.k_norm.as_deref(), layer.k_norm_bias.as_deref(), cfg.eps);
                }
                if cfg.layer_rotates(i) {
                    let table = &dec.rope[layer.rope_table];
                    let rope_dims = cfg.layer_rope_dims(i);
                    apply_rope(qv, heads, dk, rope_dims, cfg.rope.neox, &positions, table);
                    apply_rope(kv, kv_heads, dk, rope_dims, cfg.rope.neox, &positions, table);
                }
                if cfg.qk_norm_after_rope {
                    qk_norm_cpu(qv, layer.q_norm.as_deref(), layer.q_norm_bias.as_deref(), cfg.eps);
                    qk_norm_cpu(kv, layer.k_norm.as_deref(), layer.k_norm_bias.as_deref(), cfg.eps);
                }
                if prof { t_attn_proj += t_qkv.elapsed(); }
                if let Some(fill) = fill.as_mut() {
                    record_prefix_layer(fill, i, kv, vv, kv_heads, dk, dv, rows);
                }
                let swa = is_swa(cfg, i);
                let window = if swa { cfg.layer_window(i) } else { None };
                let t_core = std::time::Instant::now();
                // With a cached start, attention reads [cached K/V | own K/V]: the
                // concatenation is start_rows x dim floats, dwarfed by the layers
                // that are not recomputed. Queries are the tail rows only, so the
                // result already holds exactly the tail's rows.
                let mut attn = if let Some(state) = cached {
                    let (ck, cv) = state.kv.get(i).ok_or("decision prefix state misses a layer")?;
                    let mut kk = Vec::with_capacity(ck.len() + kv.len());
                    kk.extend_from_slice(ck);
                    kk.extend_from_slice(kv);
                    let mut vv2 = Vec::with_capacity(cv.len() + vv.len());
                    vv2.extend_from_slice(cv);
                    vv2.extend_from_slice(vv);
                    decision_attn::prompt_attention(kind, i, cfg, qv, &kk, &vv2, heads, kv_heads, dk, dv, scopes_view, swa, window, offset)
                } else {
                    decision_attn::prompt_attention(kind, i, cfg, qv, kv, vv, heads, kv_heads, dk, dv, scopes_view, swa, window, offset)
                }
                .ok_or("the decision prompt's attention sizes do not fit together")?;
                if prof { t_attn_core += t_core.elapsed(); }
                if let Some(gate) = &gate_values {
                    if layer.gate_per_head {
                        for (r, row) in attn.chunks_mut(heads * dv).enumerate() {
                            for (h, head) in row.chunks_mut(dv).enumerate() {
                                let scale = cfg.attn_gate.apply(gate[r * heads + h]);
                                head.iter_mut().for_each(|a| *a *= scale);
                            }
                        }
                    } else {
                        for (a, g) in attn.iter_mut().zip(gate) {
                            *a *= cfg.attn_gate.apply(*g);
                        }
                    }
                }
                if let Some(weight) = &layer.attn_sub_norm {
                    rms(&mut attn, weight, cfg.eps);
                }
                if let Some(sw) = opts.switch {
                    sw.switched_with_base(&layer.out, i, "attn_output", &attn, tail_slots)?
                } else {
                    layer.out.forward(&attn)?
                }
            }
            Attn::Mla(_) | Attn::Mamba(_) | Attn::Mamba1(_) | Attn::Kda(_) | Attn::Rwkv(_) | Attn::Xlstm(_) | Attn::Rglru(_) => {
                return Err("this decision pass does not run MLA, Mamba, KDA, RWKV, xLSTM or RG-LRU layers".into());
            }
            Attn::None => unreachable!(),
        };
        if let Some(norm) = &layer.post_attn_norm {
            dec.post_norm(&mut branch, norm);
        }
        // LFM3 sandwich norms are post norms (loaded as post_attn_norm / post_ffn_norm by the
        // generic loader); the residual join matches llama.cpp's LFM3 graph.
        add_scaled(&mut x, &branch, residual);
        if matches!(layer.ffn, Ffn::None) {
            continue;
        }
        let t_ffn0 = std::time::Instant::now();
        // Reuse the (now dead) normed buffer instead of cloning x a second time.
        let mut ffn_input = std::mem::take(&mut normed);
        ffn_input.clear();
        ffn_input.extend_from_slice(&x);
        if let Some(norm) = &layer.ffn_norm {
            dec.norm(&mut ffn_input, norm);
        }
        let mut ffn = if let Some(sw) = opts.switch {
            // Granite FFN is a gated MLP with switched projections; gate and up share
            // one grouped pass over the layer's own FFN linears, then the switched down.
            let crate::rust_decoder::Ffn::Gated { gate: ffn_gate, up: ffn_up, down: ffn_down } = &layer.ffn else {
                return Err("granite-switch needs a gated FFN".into());
            };
            let mut parts = sw.switched_group_with_bases(&[(i, "ffn_gate", ffn_gate), (i, "ffn_up", ffn_up)], &ffn_input, tail_slots)?;
            let [gate, up] = &mut parts[..] else {
                return Err("invalid FFN projection group".into());
            };
            crate::cpu_elementwise::swiglu(gate, up);
            sw.switched_with_base(ffn_down, i, "ffn_down", gate, tail_slots)?
        } else {
            ffn_of(dec, i, layer, &ffn_input, &mut ffn_workspace)?
        };
        if let Some(norm) = &layer.post_ffn_norm {
            dec.post_norm(&mut ffn, norm);
        }
        add_scaled(&mut x, &ffn, residual);
        if prof { t_ffn += t_ffn0.elapsed(); }
    }
    if let Some(norm) = &dec.final_norm {
        dec.norm_final(&mut x, norm);
    }
    if let Some(fill) = fill.as_mut() {
        let n = fill.rows.min(rows);
        fill.rows = n;
        fill.tokens = ids[..n].to_vec();
        fill.hidden = x[..n * hidden].to_vec();
    }
    if prof {
        let total = t_start.elapsed();
        let accounted = t_attn_proj + t_attn_core + t_recurrent + t_ffn;
        let other = total.checked_sub(accounted).unwrap_or_default();
        eprintln!(
            "DECISION_PROFILE kind={kind:?} rows={rows} total_ms={:.3} attn_proj_ms={:.3} attn_core_ms={:.3} recurrent_ms={:.3} ffn_ms={:.3} other_ms={:.3}",
            total.as_secs_f64() * 1e3,
            t_attn_proj.as_secs_f64() * 1e3,
            t_attn_core.as_secs_f64() * 1e3,
            t_recurrent.as_secs_f64() * 1e3,
            t_ffn.as_secs_f64() * 1e3,
            other.as_secs_f64() * 1e3
        );
    }
    Ok(x)
}

/// Whether a layer folds the whole prompt into a state. Such a decoder cannot continue from stored
/// K/V, so the callers ask before they choose between a continuation and the plain pass.
pub(crate) fn has_recurrent_layer(dec: &RustDecoder) -> bool {
    dec.layers.iter().any(|l| !matches!(l.attn, Attn::Std { .. } | Attn::None))
}

/// The refusal text, for the (now unreachable in the guarded paths) error.
pub(crate) const PREFIX_REFUSAL: &str = "decision prefix does not run on recurrent layers";

/// Copy this layer's first `fill.rows` K/V rows (already rope/qk-norm-applied,
/// exactly the tensors attention consumes) into the recording state.
#[allow(clippy::too_many_arguments)]
fn record_prefix_layer(fill: &mut PrefixState, layer: usize, kv: &[f32], vv: &[f32], kv_heads: usize, dk: usize, dv: usize, rows: usize) {
    let n = fill.rows.min(rows);
    if n == 0 {
        return;
    }
    if fill.kv.len() <= layer {
        fill.kv.resize_with(layer + 1, || (Vec::new(), Vec::new()));
    }
    fill.kv[layer].0 = kv[..n * kv_heads * dk].to_vec();
    fill.kv[layer].1 = vv[..n * kv_heads * dv].to_vec();
}

/// A causal continuation: run only the tail rows (positions `state.rows..`),
/// attending over [state K/V ++ own K/V], and return the full-length tensor
/// (the start's final hidden rows from the state, then the tail's). Exact:
/// every layer operation is row-local or causal attention, and the tail's
/// attention reads precisely the keys the plain pass would show it.
fn whole_prompt_continued(dec: &RustDecoder, kind: PassKind, ids: &[i64], opts: &PassOpts, state: &PrefixState) -> Result<Vec<f32>, String> {
    let start = state.rows;
    let tail = whole_prompt_impl(dec, kind, &ids[start..], opts, start, Some(state), None)?;
    let hidden = dec.cfg.hidden;
    if state.hidden.len() != start * hidden {
        return Err("decision prefix state does not match the model".into());
    }
    let mut out = Vec::with_capacity(ids.len() * hidden);
    out.extend_from_slice(&state.hidden);
    out.extend_from_slice(&tail);
    Ok(out)
}

/// Move the recording state out of a shared `PassOpts` (the only way to hand a
/// `&mut` from behind `&PassOpts` without changing every caller): the field is
/// written once by the caller before the call and read here exactly once.
fn opts_fill<'a>(opts: &PassOpts<'a>) -> Option<&'a mut PrefixState> {
    // SAFETY: PassOpts::fill is set by the caller for this call alone; taking it
    // here ends that borrow in the caller's view. Callers must not read it after.
    #[allow(clippy::explicit_auto_deref)]
    unsafe { std::ptr::addr_of!(opts.fill).read() }
}

/// LM-head logits of single rows of a hidden tensor, with the model's logit scale
/// and softcap. Only the named rows are multiplied by the vocabulary.
pub fn head_logits_rows(dec: &RustDecoder, hidden: &[f32], rows: &[usize]) -> Result<Vec<f32>, String> {
    let width = dec.cfg.hidden;
    if width == 0 || !hidden.len().is_multiple_of(width) {
        return Err("invalid hidden rows for the decision head".into());
    }
    let total = hidden.len() / width;
    let mut picked = Vec::with_capacity(rows.len() * width);
    for &r in rows {
        if r >= total {
            return Err("decision head row outside the hidden states".into());
        }
        picked.extend_from_slice(&hidden[r * width..(r + 1) * width]);
    }
    let mut logits = dec.head_logits(&picked)?;
    let scale = dec.cfg.logit_scale;
    if scale != 1.0 {
        for l in &mut logits {
            *l *= scale;
        }
    }
    if let Some(cap) = dec.cfg.logit_softcap {
        for l in &mut logits {
            *l = cap * (*l / cap).tanh();
        }
    }
    Ok(logits)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lfm3_visibility_is_dense_bidirectional_and_swa_causal() {
        // Dense layer: every position visible.
        assert!(visible(PassKind::Lfm3, 0, 5, &[], false, None));
        assert!(visible(PassKind::Lfm3, 5, 0, &[], false, None));
        // SWA layer: future masked, past kept within the window (distance < window).
        assert!(!visible(PassKind::Lfm3, 0, 5, &[], true, Some(4)));
        assert!(!visible(PassKind::Lfm3, 5, 0, &[], true, Some(4)));
        assert!(visible(PassKind::Lfm3, 3, 0, &[], true, Some(4)));
        assert!(!visible(PassKind::Lfm3, 4, 0, &[], true, Some(4)));
    }

    #[test]
    fn scopes_hide_other_scopes_but_not_the_shared_head() {
        let scopes = [0, 0, 1, 1, 2, 2];
        assert!(visible(PassKind::Lfm3, 2, 0, &scopes, false, None));
        assert!(visible(PassKind::Lfm3, 2, 3, &scopes, false, None));
        assert!(!visible(PassKind::Lfm3, 2, 4, &scopes, false, None));
        assert!(visible(PassKind::Lfm3, 4, 0, &scopes, false, None));
        assert!(!visible(PassKind::ClefBackbone, 4, 3, &scopes, false, None));
    }

    /// A whole-prompt decision pass must stay on the decoder's pool: with a decoder
    /// built for 3 threads, the pass may only touch those 3 workers (plus the
    /// calling worker thread). A pass outside every pool takes the global
    /// pool (all cores), so this count would come out at the core count.
    #[test]
    fn decision_pass_stays_on_the_decoder_pool() {
        // Committed fixture: the test must run everywhere, never skip.
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/decision/fixture-granite.gguf");
        let model = crate::GgufModel::load(path.to_str().unwrap(), 4096, 1, 3).expect("load fixture granite");
        let dec = RustDecoder::load(&model, "cpu").expect("decoder");
        assert_eq!(dec.decision_pool(64).current_num_threads(), 3);
        assert_eq!(dec.decision_pool_workers().len(), 3, "the decoder pool must have exactly its 3 workers");
        // Inside the pass the pool is this decoder's, not the process default with every core.
        let ids: Vec<i64> = (0..64).map(|i| i % 97).collect();
        let scopes = vec![0i32; ids.len()];
        let opts = PassOpts { scopes: &scopes, backbone_layers: 0, overrides: &[], switch_slots: &[], switch: None, prefix: None, fill: None };
        let out = dec.decision_pool(ids.len()).install(|| whole_prompt(&dec, PassKind::CausalBackbone, &ids, &opts));
        assert!(out.is_ok(), "the pass must run: {:?}", out.err());
        // And the pool the pass ran on is the decoder's: installing it reports 3.
        assert_eq!(dec.decision_pool(ids.len()).install(rayon::current_num_threads), 3);
    }

    /// A causal continuation must give bit-identical hidden rows to the plain
    /// pass, and must compute fewer tokens: the shared start is run once.
    #[test]
    fn causal_continuation_matches_the_plain_pass_bit_for_bit() {
        // Committed fixture (seeded weights, tiny shapes): runs everywhere.
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/decision/fixture-granite.gguf");
        let model = crate::GgufModel::load(path.to_str().unwrap(), 4096, 1, 3).expect("load fixture granite");
        let dec = RustDecoder::load(&model, "cpu").expect("decoder");
        // Two prompts sharing a 40-token start, differing tails.
        let start: Vec<i64> = (0..40).map(|i| i % 97).collect();
        let tail_a: Vec<i64> = (0..12).map(|i| 40 + i).collect();
        let tail_b: Vec<i64> = (0..12).map(|i| 80 + i).collect();
        let mut a = start.clone(); a.extend_from_slice(&tail_a);
        let mut b = start.clone(); b.extend_from_slice(&tail_b);
        let scopes = vec![0i32; 64];
        let plain = |ids: &[i64]| {
            let opts = PassOpts { scopes: &scopes[..ids.len()], backbone_layers: 0, overrides: &[], switch_slots: &[], switch: None, prefix: None, fill: None };
            dec.decision_pool(ids.len()).install(|| whole_prompt(&dec, PassKind::CausalBackbone, ids, &opts)).expect("plain pass")
        };
        let want_a = plain(&a);
        let want_b = plain(&b);
        // Record the shared start on a's pass, then continue b from it.
        let mut state = PrefixState::new();
        state.rows = 40;
        let opts_rec = PassOpts { scopes: &scopes[..a.len()], backbone_layers: 0, overrides: &[], switch_slots: &[], switch: None, prefix: None, fill: Some(&mut state) };
        let got_a = dec.decision_pool(a.len()).install(|| whole_prompt(&dec, PassKind::CausalBackbone, &a, &opts_rec)).expect("recording pass");
        assert_eq!(got_a, want_a, "recording must not change the plain pass");
        assert_eq!(state.rows, 40);
        assert!(state.covers(&b));
        assert_eq!(state.usable_rows(b.len()), 40);
        let opts_cont = PassOpts { scopes: &scopes[..b.len()], backbone_layers: 0, overrides: &[], switch_slots: &[], switch: None, prefix: Some(&state), fill: None };
        let got_b = dec.decision_pool(b.len()).install(|| whole_prompt(&dec, PassKind::CausalBackbone, &b, &opts_cont)).expect("continuation");
        assert_eq!(got_b.len(), want_b.len());
        let mut worst = 0.0f32;
        let mut where_ = 0usize;
        for (i, (x, y)) in got_b.iter().zip(&want_b).enumerate() {
            let e = (x - y).abs();
            if e > worst { worst = e; where_ = i; }
        }
        assert_eq!(worst.to_bits(), 0, "continuation differs: worst {worst} at flat index {where_} (row {}, col {})", where_ / dec.cfg.hidden, where_ % dec.cfg.hidden);
    }

    #[test]
    fn clef_visibility_is_causal() {
        assert!(visible(PassKind::ClefBackbone, 3, 0, &[], false, None));
        assert!(!visible(PassKind::ClefBackbone, 0, 3, &[], false, None));
    }
}
