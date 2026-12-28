//! nanochat of the authors' gpt.py family on the host (see `NanoChatConfig` in
//! `config.rs`): after the embedding norm the previous token's embedding is smeared into
//! the current one through a sigmoid gate over the first 24 channels; each block reads
//! `resid[i] * x + x0[i] * x0` (`x0` is that smeared embedding); the values of a layer with
//! a value embedding gain `3 * sigmoid(ve_gate(x[:channels]))` times the embedding of the
//! current token; after layer `layers / 2` the stream is kept and subtracted scaled by
//! `backout` before the final norm. The transformer-class nanochat (no such tensors) runs
//! the generic decoder.
use super::*;

pub(super) struct NanoModel {
    /// Per layer: the value embedding table (`vocab x kv_dim`) and its gate, when the
    /// layer carries one.
    layers: Vec<Option<(Vec<f32>, Linear)>>,
    smear_gate: Linear,
}

impl NanoModel {
    pub(super) fn load(model: &GgufModel, cfg: &ModelConfig) -> Result<Self, String> {
        let nc = cfg.nanochat.as_ref().ok_or("not a nanochat variant model")?;
        let mapping = model.mapping();
        let kv_dim = cfg.kv_heads * cfg.head_dim;
        let mut layers = Vec::with_capacity(cfg.layers);
        for i in 0..cfg.layers {
            if nc.value_layers[i] {
                let table = vector(mapping, &format!("value_embeds.{i}.weight"), cfg.vocab * kv_dim)?;
                let mut gate = Linear::load(mapping, &format!("blk.{i}.attn_ve_gate"), cfg.kv_heads, nc.ve_gate_channels)?;
                gate.enable_fast_cpu();
                layers.push(Some((table, gate)));
            } else {
                layers.push(None);
            }
        }
        let mut smear_gate = Linear::load(mapping, "smear_gate", 1, 24)?;
        smear_gate.enable_fast_cpu();
        Ok(Self { layers, smear_gate })
    }
}

impl RustDecoder {
    /// The layers of a nanochat variant for a batch of embeddings (rows x hidden, already
    /// embedding-normed); `x` comes back as the stream before the final norm. The smear
    /// predecessor of a row is the previous token's embedding *before* its own smear was
    /// applied (the authors cache `x` into `kv_cache.prev_embedding` before smearing), kept
    /// per sequence in layer 0's recurrent state (`conv` holds that one embedding, `len`
    /// the tokens folded in), so interleaved requests, prefix reuse and rollbacks each see
    /// their own predecessor. `ids` are the batch's tokens.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn nano_layers(
        &self,
        x: &mut [f32],
        ids: &[i64],
        positions: &[usize],
        tables: &[i64],
        lengths: &[i64],
        key: &mut [u16],
        value: &mut [u16],
    ) -> Result<(), String> {
        let (cfg, model) = (&self.cfg, self.nanochat.as_deref().ok_or("nanochat variant weights missing")?);
        let nc = cfg.nanochat.as_ref().ok_or("nanochat variant configuration missing")?;
        let (rows, hidden, eps) = (positions.len(), cfg.hidden, cfg.eps);
        let (heads, kv_heads, hd) = (cfg.heads, cfg.kv_heads, cfg.head_dim);
        let kv_dim = kv_heads * hd;
        let (fmt_k, fmt_v) = self.kv_formats();
        // Sequence runs in this batch (the same grouping the recurrent state uses): rows
        // with the same first table entry and lengths rising by one are one sequence.
        let mut run_start = vec![false; rows];
        let mut start = 0usize;
        while start < rows {
            run_start[start] = true;
            let first = tables[start * self.stride];
            let mut end = start + 1;
            while end < rows && tables[end * self.stride] == first && lengths[end] == lengths[end - 1] + 1 {
                end += 1;
            }
            start = end;
        }
        let is_first: Vec<bool> = (0..rows)
            .map(|r| run_start[r] && lengths[r] <= 1)
            .collect();
        // smear: x[t] += lambda * sigmoid(gate(x[t][:24])) * prev[t-1]; the previous token
        // is the row's earlier entry inside a run and the sequence's saved embedding when
        // a run starts mid-sequence (a decode step). The saved value is the last row of
        // x before this pass smears it.
        let pre_smear_last: Vec<Vec<f32>> = {
            let mut store = self.states.lock().map_err(|_| "recurrent state lock poisoned")?;
            let mut lasts = Vec::with_capacity(rows);
            let mut start = 0usize;
            while start < rows {
                let first = tables[start * self.stride];
                let position = lengths[start] as usize - 1;
                let mut end = start + 1;
                while end < rows && tables[end * self.stride] == first && lengths[end] == lengths[end - 1] + 1 {
                    end += 1;
                }
                store.clock += 1;
                let clock = store.clock;
                if !store.map.contains_key(&first) && store.map.len() >= self.state_capacity {
                    if let Some(oldest) = store.map.iter().min_by_key(|(_, s)| s.used).map(|(k, _)| *k) {
                        store.map.remove(&oldest);
                    }
                }
                let layers = cfg.layers;
                let seq = store.map.entry(first).or_insert_with(|| SeqState { used: clock, layers: (0..layers).map(|_| None).collect() });
                seq.used = clock;
                if position == 0 {
                    seq.layers[0] = None;
                }
                let state = seq.layers[0].get_or_insert_with(|| LayerState { len: 0, conv: vec![0.0; hidden], rec: Vec::new() });
                if state.len != position {
                    return Err(format!("nanochat smear state out of sync (holds {} tokens, got position {position})", state.len));
                }
                // the predecessor of this run's first row is the embedding saved by the
                // previous pass (still in `conv` here); then save this run's last row,
                // before the smear below touches x
                lasts.push(state.conv.clone());
                state.len += end - start;
                state.conv.copy_from_slice(&x[(end - 1) * hidden..end * hidden]);
                start = end;
            }
            lasts
        };
        let prev_rows: Vec<Vec<f32>> = (0..rows)
            .map(|r| {
                if !run_start[r] {
                    x[(r - 1) * hidden..r * hidden].to_vec()
                } else if lengths[r] > 1 {
                    let run_idx = run_start[..r].iter().filter(|b| **b).count();
                    pre_smear_last[run_idx].clone()
                } else {
                    x[r * hidden..(r + 1) * hidden].to_vec()
                }
            })
            .collect();
        {
            let gate_in: Vec<f32> = x.chunks_exact(hidden).flat_map(|row| row[..24].iter()).copied().collect();
            let gates = model.smear_gate.forward(&gate_in)?;
            for (r, row) in x.chunks_mut(hidden).enumerate() {
                if is_first[r] {
                    continue;
                }
                let g = nc.smear_lambda / (1.0 + (-gates[r]).exp());
                for (v, p) in row.iter_mut().zip(&prev_rows[r]) {
                    *v += g * p;
                }
            }
        }
        let x0 = x.to_vec();
        let layer_table = &self.rope[self.layers[0].rope_table];
        let mut backout_snapshot: Option<Vec<f32>> = None;
        let mut workspace = compute::ProjectionGroupWorkspace::default();
        for (i, layer) in self.layers.iter().enumerate() {
            // x = resid[i] * x + x0[i] * x0
            for (v, o) in x.iter_mut().zip(&x0) {
                *v = *v * nc.resid[i] + nc.x0[i] * o;
            }
            let mut normed = x.to_vec();
            if let Some(norm) = &layer.attn_norm {
                self.norm(&mut normed, norm);
            }
            let Attn::Std { q, k, v } = &layer.attn else {
                return Err("nanochat variant layer is not standard attention".into());
            };
            let mut q = q.forward(&normed)?;
            let mut k = k.forward(&normed)?;
            let mut v = v.forward(&normed)?;
            // value residual: v += 3 * sigmoid(gate(normed[:channels])) * value_embeds[i][token]
            if let Some((table, gate)) = &model.layers[i] {
                let gate_in: Vec<f32> = normed
                    .chunks_exact(hidden)
                    .flat_map(|row| row[..nc.ve_gate_channels].iter())
                    .copied()
                    .collect();
                let gates = gate.forward(&gate_in)?;
                for r in 0..rows {
                    let tok = ids[r] as usize;
                    let ve = &table[tok * kv_dim..(tok + 1) * kv_dim];
                    for g in 0..kv_heads {
                        let f = 3.0 / (1.0 + (-gates[r * kv_heads + g]).exp());
                        for d in 0..hd {
                            v[(r * kv_heads + g) * hd + d] += f * ve[g * hd + d];
                        }
                    }
                }
            }
            // rotary (the authors rotate by -theta, `rope.flipped`), then the post-rope
            // qk norms, then their 1.2 sharpening of q and k
            if cfg.layer_rotates(i) {
                apply_rope(&mut q, heads, hd, cfg.layer_rope_dims(i), cfg.rope.neox, positions, layer_table);
                apply_rope(&mut k, kv_heads, hd, cfg.layer_rope_dims(i), cfg.rope.neox, positions, layer_table);
            }
            qk_norm_cpu(&mut q, layer.q_norm.as_deref(), layer.q_norm_bias.as_deref(), eps);
            qk_norm_cpu(&mut k, layer.k_norm.as_deref(), layer.k_norm_bias.as_deref(), eps);
            for tensor in [&mut q, &mut k] {
                for v in tensor.iter_mut() {
                    *v *= 1.2;
                }
            }
            let (key_region, value_region) = (self.key_region(i), self.value_region(i));
            for (r, &position) in positions.iter().enumerate() {
                let block = tables[r * self.stride + position / self.block_size] as usize;
                let slot = block * self.block_size + position % self.block_size;
                self.write_cache(key, key_region, slot, &k[r * kv_dim..(r + 1) * kv_dim], fmt_k);
                self.write_cache(value, value_region, slot, &v[r * kv_dim..(r + 1) * kv_dim], fmt_v);
            }
            let owner = crate::kv_geometry::KvPoolLayout::owner(cfg, i);
            // the tiled kernel reads F16/Q8_0 cache words (kv_kind 1 or 2) and applies
            // no attention soft cap; the generic host path refuses it in both cases too.
            // Smaller head widths than a multiple of 32 also go through the generic
            // host attention.
            let att = if cfg.attention_softcap.is_none() && matches!(self.kv_kind, 1 | 2) {
                crate::cpu_attention::attention_with(
                    &q,
                    crate::cpu_attention::Cache {
                        data: &key[key_region.0..key_region.0 + self.kvl.key_words[owner]],
                        slots: self.pool_blocks * self.block_size,
                        kv_heads,
                        dim: hd,
                        q8: self.kv_kind == 2,
                    },
                    crate::cpu_attention::Cache {
                        data: &value[value_region.0..value_region.0 + self.kvl.value_words[owner]],
                        slots: self.pool_blocks * self.block_size,
                        kv_heads,
                        dim: hd,
                        q8: self.kv_kind == 2,
                    },
                    tables,
                    lengths,
                    heads,
                    self.block_size,
                    self.stride,
                    &crate::cpu_attention::Options {
                        scale: cfg.layer_attention_scale(i),
                        window: layer.window,
                        visible: self.row_visible_lengths().filter(|v| v.len() == rows).as_deref(),
                    },
                )
            } else {
                None
            };
            let att = match att {
                Some(att) => att,
                None => self.attention_selected(i, &q, key, value, tables, lengths, None),
            };
            let projected = layer.out.forward(&att)?;
            for (dst, src) in x.iter_mut().zip(&projected) {
                *dst += src * cfg.residual_scale;
            }
            let mut normed = x.to_vec();
            if let Some(norm) = &layer.ffn_norm {
                self.norm(&mut normed, norm);
            }
            let ffn = self.ffn_forward(i, layer, &normed, &mut workspace)?;
            for (dst, src) in x.iter_mut().zip(&ffn) {
                *dst += src * cfg.residual_scale;
            }
            // the backout snapshot is the stream after the whole block (the authors
            // cache `x` after `block(x, ...)` returns), not midway through it
            if i == cfg.layers / 2 {
                backout_snapshot = Some(x.to_vec());
            }
        }
        if let Some(snap) = &backout_snapshot {
            for (v, s) in x.iter_mut().zip(snap) {
                *v -= nc.backout * s;
            }
        }
        Ok(())
    }
}
