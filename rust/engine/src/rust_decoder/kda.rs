//! Kimi Delta Attention layers in the decoder (host path): weights, state handling and the call into `cpu_kda`.
//!
//! GGUF tensors of a KDA layer `blk.N`: `attn_q`, `attn_k`, `attn_v` (the three projections), `ssm_conv1d_{q,k,v}.weight`
//! (depthwise short convolutions, no bias), `ssm_f_a` / `ssm_f_b` (low-rank forget gate) or `ssm_f` (one projection, Ling-3.0),
//! `ssm_dt.bias`, `ssm_a` (the decay rate per head: `-exp(A_log)` in Kimi and GLM-5-Next files, `exp(A_log)` in Ling files;
//! [`positive_rates`] takes the magnitude either way), `ssm_beta` (write strength), `ssm_g_a` / `ssm_g_b`
//! (low-rank output gate) or `ssm_g` (one projection), `ssm_o_norm.weight` and `attn_output`.
use super::*;

/// The decay rate `exp(A_log)` per head from a stored `ssm_a` tensor.
///
/// Kimi-Linear and GLM-5-Next files (and llama.cpp conversions of them) store `-exp(A_log)`;
/// Ling (`bailingmoe3`) files store `exp(A_log)`. The magnitude is the rate in both conventions,
/// so a Ling file and a Kimi file with the same `A_log` parameters load with identical rates.
/// Both the host kernel and the device kernels take this positive rate (`Kda::rate` is the one
/// field every path uploads from).
pub(super) fn positive_rates(stored: &[f32]) -> Vec<f32> {
    stored.iter().map(|v| v.abs()).collect()
}

pub(super) struct Kda {
    q: Linear,
    k: Linear,
    v: Linear,
    /// `None`: `forget_up` projects the layer input directly.
    forget_down: Option<Linear>,
    forget_up: Linear,
    beta: Linear,
    /// `None`: `gate_up` projects the layer input directly.
    gate_down: Option<Linear>,
    gate_up: Linear,
    /// q, k, v convolution weights one after the other: `3 * heads * head_dim` rows of `kernel` taps.
    conv: Vec<f32>,
    dt_bias: Vec<f32>,
    /// `exp(A_log)` per head.
    rate: Vec<f32>,
    norm: Vec<f32>,
}

impl Kda {
    /// `None` when layer `layer` is not a KDA layer.
    pub(super) fn load(
        cfg: &ModelConfig,
        mapping: &MappedGguf,
        p: &str,
        layer: usize,
        linear: &dyn Fn(&str, usize, usize) -> Result<Linear, String>,
    ) -> Result<Option<Self>, String> {
        let Some(kc) = &cfg.hybrid.kda else { return Ok(None) };
        if !kc.layers.get(layer).copied().unwrap_or(false) {
            return Ok(None);
        }
        let (h, width) = (cfg.hidden, kc.heads * kc.head_dim);
        let mut conv = Vec::with_capacity(3 * width * kc.conv_kernel);
        for part in ["q", "k", "v"] {
            conv.extend(vector(mapping, &format!("{p}.ssm_conv1d_{part}.weight"), width * kc.conv_kernel)?);
        }
        let a = vector(mapping, &format!("{p}.ssm_a"), kc.heads)?;
        // Two-factor (Kimi) when both _a and _b exist; single full projection (Ling) when only _a exists.
        let low_forget = has_tensor(mapping, &format!("{p}.ssm_f_b.weight"));
        let low_gate = has_tensor(mapping, &format!("{p}.ssm_g_b.weight"));
        // Low-rank side width: Kimi projects to head_dim, Ling to heads*head_dim. Read it from the tensor.
        let side_rows = |name: &str| -> Result<usize, String> {
            let info = mapping
                .index()
                .tensors
                .iter()
                .find(|t| t.name == name)
                .ok_or_else(|| format!("missing tensor {name}"))?;
            info.dimensions.get(1).map(|&n| n as usize).ok_or_else(|| format!("invalid dimensions for {name}"))
        };
        Ok(Some(Self {
            q: linear(&format!("{p}.attn_q"), width, h)?,
            k: linear(&format!("{p}.attn_k"), width, h)?,
            v: linear(&format!("{p}.attn_v"), width, h)?,
            forget_down: if low_forget { Some(linear(&format!("{p}.ssm_f_a"), side_rows(&format!("{p}.ssm_f_a.weight"))?, h)?) } else { None },
            forget_up: if low_forget { linear(&format!("{p}.ssm_f_b"), width, side_rows(&format!("{p}.ssm_f_a.weight"))?)? } else if has_tensor(mapping, &format!("{p}.ssm_f_a.weight")) { linear(&format!("{p}.ssm_f_a"), width, h)? } else { linear(&format!("{p}.ssm_f"), width, h)? },
            beta: linear(&format!("{p}.ssm_beta"), kc.heads, h)?,
            gate_down: if low_gate { Some(linear(&format!("{p}.ssm_g_a"), side_rows(&format!("{p}.ssm_g_a.weight"))?, h)?) } else { None },
            gate_up: if low_gate { linear(&format!("{p}.ssm_g_b"), width, side_rows(&format!("{p}.ssm_g_a.weight"))?)? } else if has_tensor(mapping, &format!("{p}.ssm_g_a.weight")) { linear(&format!("{p}.ssm_g_a"), width, h)? } else { linear(&format!("{p}.ssm_g"), width, h)? },
            conv,
            dt_bias: vector(mapping, &format!("{p}.ssm_dt.bias"), width)?,
            rate: positive_rates(&a),
            norm: if has_tensor(mapping, &format!("{p}.ssm_norm.weight")) {
                vector(mapping, &format!("{p}.ssm_norm.weight"), kc.head_dim)?
            } else {
                vector(mapping, &format!("{p}.ssm_o_norm.weight"), kc.head_dim)?
            },
        }))
    }

    pub(super) fn linears_mut(&mut self) -> Vec<&mut Linear> {
        let mut all = vec![&mut self.q, &mut self.k, &mut self.v];
        all.extend(self.forget_down.iter_mut());
        all.extend([&mut self.forget_up, &mut self.beta]);
        all.extend(self.gate_down.iter_mut());
        all.push(&mut self.gate_up);
        all
    }
}

/// Device copy of a KDA layer (projections as device weights, the small tensors as FP32 buffers).
pub(super) struct DeviceKda {
    q: crate::backend::DeviceWeight,
    k: crate::backend::DeviceWeight,
    v: crate::backend::DeviceWeight,
    forget_down: Option<crate::backend::DeviceWeight>,
    forget_up: crate::backend::DeviceWeight,
    beta: crate::backend::DeviceWeight,
    gate_down: Option<crate::backend::DeviceWeight>,
    gate_up: crate::backend::DeviceWeight,
    conv: crate::backend::DeviceBuffer,
    dt_bias: crate::backend::DeviceBuffer,
    rate: crate::backend::DeviceBuffer,
    norm: crate::backend::DeviceBuffer,
    /// Index among the KDA layers (selects the slice of a sequence's state buffer).
    ordinal: usize,
}

impl Kda {
    /// Uploads the layer. `linear` uploads a projection, `vector` a small FP32 vector.
    pub(super) fn upload(
        &self,
        ordinal: usize,
        linear: &dyn Fn(&str, &Linear) -> Result<crate::backend::DeviceWeight, String>,
        vector: &dyn Fn(&[f32]) -> Result<crate::backend::DeviceBuffer, String>,
        name: &str,
    ) -> Result<DeviceKda, String> {
        let part = |tag: &str, l: &Linear| linear(&format!("{name}.{tag}"), l);
        Ok(DeviceKda {
            q: part("q", &self.q)?,
            k: part("k", &self.k)?,
            v: part("v", &self.v)?,
            forget_down: self.forget_down.as_ref().map(|l| part("forget_down", l)).transpose()?,
            forget_up: part("forget_up", &self.forget_up)?,
            beta: part("beta", &self.beta)?,
            gate_down: self.gate_down.as_ref().map(|l| part("gate_down", l)).transpose()?,
            gate_up: part("gate_up", &self.gate_up)?,
            conv: vector(&self.conv)?,
            dt_bias: vector(&self.dt_bias)?,
            rate: vector(&self.rate)?,
            norm: vector(&self.norm)?,
            ordinal,
        })
    }
}

impl RustDecoder {
    /// One KDA layer on the device: the projections (q, k and v are packed into the `[q | k | v]` rows of the kernel), the convolution and recurrence
    /// kernels, the output projection added to the residual stream.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn kda_device(
        &self,
        stream: &mut dyn crate::backend::Stream,
        scratch: &mut crate::backend::BufferPool,
        shape: &crate::backend::KdaShape,
        dk: &DeviceKda,
        dev_layer: &DeviceLayerWeights,
        plan: &[DeltaPlanRun],
        normed: &crate::backend::DeviceBuffer,
        x: &mut crate::backend::DeviceBuffer,
        rows: usize,
    ) -> Result<(), String> {
        let err = |e: crate::backend::BackendError| e.to_string();
        let resets = self.delta_claim(dk.ordinal, plan)?;
        let (width, conv_dim) = (shape.heads * shape.head_dim, shape.conv_dim());
        let project = |stream: &mut dyn crate::backend::Stream,
                       scratch: &mut crate::backend::BufferPool,
                       w: &crate::backend::DeviceWeight,
                       input: &crate::backend::DeviceBuffer|
         -> Result<crate::backend::DeviceBuffer, String> {
            let mut out = scratch.acquire(rows * w.rows * 4).map_err(err)?;
            stream.quantized_linear(&mut out, input, w, w.bias.as_ref()).map_err(err)?;
            Ok(out)
        };
        let mut qkv = scratch.acquire(rows * conv_dim * 4).map_err(err)?;
        for (part, w) in [&dk.q, &dk.k, &dk.v].into_iter().enumerate() {
            let block = project(stream, scratch, w, normed)?;
            stream.copy_columns(&mut qkv, conv_dim, part * width, &block, rows, width).map_err(err)?;
            scratch.recycle(block);
        }
        let low_rank = |stream: &mut dyn crate::backend::Stream,
                        scratch: &mut crate::backend::BufferPool,
                        down: Option<&crate::backend::DeviceWeight>,
                        up: &crate::backend::DeviceWeight|
         -> Result<crate::backend::DeviceBuffer, String> {
            match down {
                Some(down) => {
                    let mid = project(stream, scratch, down, normed)?;
                    let out = project(stream, scratch, up, &mid)?;
                    scratch.recycle(mid);
                    Ok(out)
                }
                None => project(stream, scratch, up, normed),
            }
        };
        let forget = low_rank(stream, scratch, dk.forget_down.as_ref(), &dk.forget_up)?;
        let beta = project(stream, scratch, &dk.beta, normed)?;
        let gate = low_rank(stream, scratch, dk.gate_down.as_ref(), &dk.gate_up)?;
        let mut mixed = scratch.acquire(rows * conv_dim * 4).map_err(err)?;
        let mut out = scratch.acquire(rows * width * 4).map_err(err)?;
        let runs: Vec<crate::backend::DeltaRun<'_>> =
            plan.iter().zip(&resets).map(|(p, &reset)| crate::backend::DeltaRun { state: &p.buf, first_row: p.start, rows: p.n, reset }).collect();
        let weights = crate::backend::KdaWeights { conv: &dk.conv, dt_bias: &dk.dt_bias, rate: &dk.rate, norm: &dk.norm };
        stream
            .kda_layer(shape, &weights, &runs, dk.ordinal * shape.layer_state_bytes(), &qkv, &forget, &beta, &gate, &mut mixed, &mut out)
            .map_err(err)?;
        let residual_scale = self.cfg.residual_scale;
        let out_w = dev_layer.out.as_ref().ok_or("KDA layer without a device output projection")?;
        let fused = dev_layer.post_attn_norm.is_none() && stream.quantized_linear_add(x, &out, out_w, out_w.bias.as_ref(), residual_scale).map_err(err)?;
        if !fused {
            let mut branch = scratch.acquire(rows * self.cfg.hidden * 4).map_err(err)?;
            stream.quantized_linear(&mut branch, &out, out_w, out_w.bias.as_ref()).map_err(err)?;
            device_post_norm_inplace(
                stream,
                scratch,
                self.cfg.norm,
                &mut branch,
                dev_layer.post_attn_norm.as_ref(),
                dev_layer.post_attn_norm_b.as_ref(),
                self.cfg.post_eps,
                self.groups,
            )?;
            stream.residual_add(x, &branch, residual_scale).map_err(err)?;
            scratch.recycle(branch);
        }
        for buf in [qkv, forget, beta, gate, mixed, out] {
            scratch.recycle(buf);
        }
        Ok(())
    }

    /// Walks the runs of consecutive tokens of each sequence in a batch (sequences are identified by their first KV block) and calls
    /// `f(start, end, state)` for each with the layer's recurrent state, which `blank` creates for a sequence that starts here. The
    /// state is checked to hold exactly the tokens before the run and counts the run in.
    pub(super) fn for_each_run(
        &self,
        layer: usize,
        tables: &[i64],
        lengths: &[i64],
        blank: &dyn Fn() -> LayerState,
        mut f: impl FnMut(usize, usize, &mut LayerState),
    ) -> Result<(), String> {
        let rows = lengths.len();
        let mut store = self.states.lock().map_err(|_| "recurrent state lock poisoned")?;
        let mut start = 0;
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
            let layers = self.cfg.layers;
            let seq = store.map.entry(first).or_insert_with(|| SeqState { used: clock, layers: (0..layers).map(|_| None).collect() });
            seq.used = clock;
            if position == 0 {
                seq.layers[layer] = None;
            }
            let state = seq.layers[layer].get_or_insert_with(blank);
            if state.len != position {
                return Err(format!("recurrent state out of sync (holds {} tokens, got position {position})", state.len));
            }
            state.len += end - start;
            f(start, end, state);
            start = end;
        }
        Ok(())
    }

    /// KDA mixer for a batch of tokens; the output projection is applied here.
    pub(super) fn kda_forward(
        &self,
        k: &Kda,
        out_projection: &Linear,
        layer: usize,
        x: &[f32],
        tables: &[i64],
        lengths: &[i64],
    ) -> Result<Vec<f32>, String> {
        let kc = self.cfg.hybrid.kda.as_ref().ok_or("missing KDA configuration")?;
        let rows = lengths.len();
        let width = kc.heads * kc.head_dim;
        let params = crate::cpu_kda::Layer {
            heads: kc.heads,
            k_dim: kc.head_dim,
            v_dim: kc.head_dim,
            conv_kernel: kc.conv_kernel,
            eps: self.cfg.eps,
            lower_bound: kc.lower_bound,
            conv: &k.conv,
            dt_bias: &k.dt_bias,
            rate: &k.rate,
            norm: &k.norm,
        };
        let conv_dim = params.conv_dim();
        let _proj_span = crate::cpu_profile::ops::span(crate::cpu_profile::ops::PROJ);
        let mut parts = Linear::forward_group(&[&k.q, &k.k, &k.v], x)?.into_iter();
        let (q, kk, v) = parts.next().zip(parts.next()).zip(parts.next()).map(|((a, b), c)| (a, b, c)).ok_or("KDA projection group")?;
        let (forget, beta, gate) = match (&k.forget_down, &k.gate_down) {
            (None, None) => {
                // one joined group for the three small projections (single-projection gates)
                let p = Linear::forward_group(&[&k.forget_up, &k.beta, &k.gate_up], x)?;
                let [f, b, g] = p.try_into().map_err(|_| "KDA projection group")?;
                (f, b, g)
            }
            (Some(forget_down), Some(gate_down)) => {
                // the LoRA down-projections and beta share one group (all read x); the two ups
                // then read different activations, so they stay separate
                let downs = Linear::forward_group(&[forget_down, &k.beta, gate_down], x)?;
                let [fd, beta, gd] = downs.try_into().map_err(|_| "KDA down-projection group")?;
                (k.forget_up.forward(&fd)?, beta, k.gate_up.forward(&gd)?)
            }
            _ => {
                let forget = match &k.forget_down {
                    Some(down) => k.forget_up.forward(&down.forward(x)?)?,
                    None => k.forget_up.forward(x)?,
                };
                let beta = k.beta.forward(x)?;
                let gate = match &k.gate_down {
                    Some(down) => k.gate_up.forward(&down.forward(x)?)?,
                    None => k.gate_up.forward(x)?,
                };
                (forget, beta, gate)
            }
        };
        drop(_proj_span);
        let mut out = vec![0.0f32; rows * width];
        let blank = || LayerState { len: 0, conv: vec![0.0; conv_dim * (kc.conv_kernel - 1)], rec: vec![0.0; kc.heads * kc.head_dim * kc.head_dim] };
        self.for_each_run(layer, tables, lengths, &blank, |start, end, state| {
            let n = end - start;
            let _span = crate::cpu_profile::ops::span(crate::cpu_profile::ops::DELTA);
            let part = |data| crate::cpu_kda::Part { data, stride: width, offset: start * width };
            crate::cpu_kda::run_parts(
                &params,
                &mut state.conv,
                &mut state.rec,
                ([part(&q), part(&kk), part(&v)], &forget[start * width..end * width], &beta[start * kc.heads..end * kc.heads], &gate[start * width..end * width]),
                &mut out[start * width..end * width],
                n,
            );
        })?;
        let _out_span = crate::cpu_profile::ops::span(crate::cpu_profile::ops::PROJ);
        out_projection.forward(&out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fllm_checkpoint::gguf::{write_to, Meta, OutTensor};
    use fllm_checkpoint::safetensors::Payload;
    use std::sync::atomic::AtomicU64;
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
        let id = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("fllm_kda_test_{}_{}.gguf", std::process::id(), id));
        {
            let mut file = std::fs::File::create(&path).unwrap();
            write_to(&mut file, &meta, &tensors).unwrap();
        }
        let mapped = MappedGguf::open(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        mapped
    }

    /// One KDA layer (`blk.0`) with the stored `ssm_a` values given; everything else is fixed
    /// pseudo-random filler so the layer output really depends on the rates.
    fn kda_mapping(stored_a: &[f32]) -> (ModelConfig, MappedGguf) {
        let (hidden, heads, dim, kernel) = (16usize, 2usize, 8usize, 4usize);
        let width = heads * dim;
        let meta = vec![
            ("general.architecture".into(), Meta::Str("bailingmoe3".into())),
            ("bailingmoe3.embedding_length".into(), Meta::U32(hidden as u32)),
            ("bailingmoe3.block_count".into(), Meta::U32(2)),
            ("bailingmoe3.attention.head_count".into(), Meta::U32(heads as u32)),
            ("bailingmoe3.attention.head_count_kv".into(), Meta::U32s(vec![0, 1])),
            ("bailingmoe3.attention.key_length".into(), Meta::U32(16)),
            ("bailingmoe3.attention.value_length".into(), Meta::U32(16)),
            ("bailingmoe3.feed_forward_length".into(), Meta::U32(32)),
            ("bailingmoe3.rope.dimension_count".into(), Meta::U32(8)),
            ("bailingmoe3.ssm.conv_kernel".into(), Meta::U32(kernel as u32)),
            ("bailingmoe3.kda.head_dim".into(), Meta::U32(dim as u32)),
            ("bailingmoe3.kda.gate_lower_bound".into(), Meta::F32(-5.0)),
        ];
        let filler = |n: usize, seed: f32| -> Vec<f32> { (0..n).map(|i| 0.1 * ((i as f32 * 0.37 + seed) % 1.0) - 0.05).collect() };
        let mut tensors = vec![
            f32_tensor("token_embd.weight", vec![hidden as u64, 32], &filler(hidden * 32, 0.1)),
            f32_tensor("output_norm.weight", vec![hidden as u64], &vec![1.0; hidden]),
        ];
        for part in ["attn_q", "attn_k", "attn_v"] {
            tensors.push(f32_tensor(&format!("blk.0.{part}.weight"), vec![hidden as u64, width as u64], &filler(width * hidden, 0.2)));
        }
        for part in ["q", "k", "v"] {
            tensors.push(f32_tensor(
                &format!("blk.0.ssm_conv1d_{part}.weight"),
                vec![kernel as u64, 1, width as u64, 1],
                &filler(width * kernel, 0.3),
            ));
        }
        tensors.push(f32_tensor("blk.0.ssm_f_a.weight", vec![hidden as u64, width as u64], &filler(width * hidden, 0.4)));
        tensors.push(f32_tensor("blk.0.ssm_beta.weight", vec![hidden as u64, heads as u64], &filler(heads * hidden, 0.5)));
        tensors.push(f32_tensor("blk.0.ssm_dt.bias", vec![width as u64], &filler(width, 0.6)));
        tensors.push(f32_tensor("blk.0.ssm_g_a.weight", vec![hidden as u64, width as u64], &filler(width * hidden, 0.7)));
        tensors.push(f32_tensor("blk.0.ssm_norm.weight", vec![dim as u64], &vec![1.0; dim]));
        tensors.push(f32_tensor("blk.0.ssm_a", vec![1, heads as u64], stored_a));
        let mapped = write_test_gguf(meta, tensors);
        let cfg = ModelConfig::from_gguf(&mapped).unwrap();
        (cfg, mapped)
    }

    /// Runs the host kernel over `n` tokens with the loaded layer weights but the given rates.
    fn run_kda(k: &Kda, rate: &[f32], qkv: &[f32], forget: &[f32], beta: &[f32], gate: &[f32], n: usize) -> Vec<f32> {
        let (heads, dim, kernel) = (2usize, 8usize, 4usize);
        let width = heads * dim;
        let conv_dim = 3 * width;
        let params = crate::cpu_kda::Layer {
            heads,
            k_dim: dim,
            v_dim: dim,
            conv_kernel: kernel,
            eps: 1e-6,
            lower_bound: Some(-5.0),
            conv: &k.conv,
            dt_bias: &k.dt_bias,
            rate,
            norm: &k.norm,
        };
        let mut history = vec![0.0f32; conv_dim * (kernel - 1)];
        let mut rec = vec![0.0f32; heads * dim * dim];
        let mut out = vec![0.0f32; n * width];
        crate::cpu_kda::run(&params, &mut history, &mut rec, (qkv, forget, beta, gate), &mut out, n);
        out
    }

    /// Ling files store `ssm_a = exp(A_log)`, Kimi and GLM-5-Next files `-exp(A_log)`; the loaded
    /// rate and the layer output must not depend on which sign the file carries.
    #[test]
    fn stored_ssm_a_sign_does_not_change_the_layer() {
        let magnitudes = [0.7f32, 1.9];
        let load = |stored: &[f32]| -> Kda {
            let (cfg, mapped) = kda_mapping(stored);
            let linear = |name: &str, rows: usize, cols: usize| Linear::load(&mapped, name, rows, cols);
            Kda::load(&cfg, &mapped, "blk.0", 0, &linear).unwrap().unwrap()
        };
        let positive = load(&magnitudes);
        let negative = load(&[-magnitudes[0], -magnitudes[1]]);
        assert_eq!(positive.rate, magnitudes);
        assert_eq!(negative.rate, magnitudes);
        // The kernel output over a short run is the same for both storages, and differs from a
        // run with unit rates (so the rates really enter the computation).
        let (heads, dim) = (2usize, 8usize);
        let (width, conv_dim, n) = (heads * dim, 3 * heads * dim, 5usize);
        let filler = |count: usize, seed: f32| -> Vec<f32> { (0..count).map(|i| 0.3 * ((i as f32 * 0.53 + seed) % 1.0) - 0.15).collect() };
        let (qkv, forget, beta, gate) = (
            filler(n * conv_dim, 0.1),
            filler(n * width, 0.2),
            filler(n * heads, 0.3),
            filler(n * width, 0.4),
        );
        let run_with = |k: &Kda| -> Vec<f32> { run_kda(k, &k.rate, &qkv, &forget, &beta, &gate, n) };
        let (a, b) = (run_with(&positive), run_with(&negative));
        assert_eq!(a, b, "the sign of the stored ssm_a must not change the output");
        assert!(a.iter().all(|v| v.is_finite()) && a.iter().any(|v| v.abs() > 1e-6), "output must be finite and nonzero");
        let c = run_kda(&positive, &[1.0, 1.0], &qkv, &forget, &beta, &gate, n);
        let worst = a.iter().zip(&c).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        assert!(worst > 1e-4, "unit rates must give a different output (largest difference {worst})");
    }
}
