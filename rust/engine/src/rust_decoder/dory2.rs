//! Dory 2.0 (`dory2`): looped hybrid of gated-delta-product layers, multi-head attention
//! without rotary embeddings, and squared-ReLU MLPs. The graph follows llama.cpp
//! `src/models/dory2.cpp` (PR 32766).
//!
//! Physical blocks are `input + recurrent + output`. The recurrent span runs `num_loops`
//! times. Loop `k` is conditioned on a sinusoidal embedding of `(k+1)/num_loops` and
//! `min(num_loops, max_loops)/max_loops`. GDP uses `householder` delta sub-steps; only the
//! first sub-step of a token applies the decay. Attention has no RoPE.

use super::*;
use crate::compute::Linear;
use std::collections::HashMap;

use crate::config::Dory2Config;

struct LinearBias {
    linear: Linear,
}

impl LinearBias {
    fn load(mapping: &MappedGguf, base: &str, rows: usize, cols: usize) -> Result<Self, String> {
        let mut linear = Linear::load(mapping, base, rows, cols)?;
        linear.enable_fast_cpu();
        Ok(Self { linear })
    }
}

fn upload_linear(backend: &dyn crate::backend::Backend, linear: &Linear) -> Result<crate::backend::DeviceWeight, String> {
    if let Some((kind, bytes)) = linear.packed_weights() {
        backend
            .upload_weight_scaled(
                "dory2",
                bytes,
                crate::backend::QuantType::from_gguf_type_id(kind),
                linear.rows,
                linear.cols,
                linear.bias.as_deref(),
                linear.scale,
            )
            .map_err(|e| e.to_string())
    } else {
        backend
            .upload_weight(
                "dory2",
                cast_f32_to_u8(&linear.weight.data),
                crate::backend::QuantType::F32,
                linear.rows,
                linear.cols,
                linear.bias.as_deref(),
            )
            .map_err(|e| e.to_string())
    }
}

struct CondHead {
    gamma: LinearBias,
    beta: LinearBias,
    gate: LinearBias,
    adapter_gate: Option<LinearBias>,
    adapter_up: Option<Linear>,
    adapter_down: Option<Linear>,
}

struct GdpMixer {
    q: Linear,
    k: Linear,
    v: Linear,
    gate: Linear,
    alpha: Linear,
    beta: Linear,
    conv: Vec<f32>,
    dt: Vec<f32>,
    a: Vec<f32>,
    norm: Vec<f32>,
    out: Linear,
}

struct AttnMixer {
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
}

struct MlpMixer {
    up: Linear,
    down: Linear,
}

enum Mixer {
    Gdp(Box<GdpMixer>),
    Attn(Box<AttnMixer>),
    Mlp(Box<MlpMixer>),
}

struct PhysLayer {
    attn_norm: Vec<f32>,
    cond: Option<CondHead>,
    mixer: Mixer,
}

pub(super) struct Dory2Model {
    cond_up: LinearBias,
    cond_down: LinearBias,
    entry_norm: Vec<f32>,
    entry_gamma: LinearBias,
    entry_beta: LinearBias,
    exit_gate: LinearBias,
    input_mix: Option<LinearBias>,
    state_update: LinearBias,
    state_alpha: Vec<f32>,
    layers: Vec<PhysLayer>,
    physical: Vec<usize>,
    states: std::sync::Mutex<HashMap<i64, SeqState>>,
    gpu: std::sync::Mutex<Option<GpuProj>>,
}

struct GpuProj {
    backend: std::sync::Arc<dyn crate::backend::Backend>,
    stream: std::sync::Mutex<Box<dyn crate::backend::Stream>>,
    weights: std::sync::Mutex<HashMap<usize, crate::backend::DeviceWeight>>,
}

struct SeqState {
    conv: Vec<Vec<f32>>,
    gdp: Vec<Vec<f32>>,
    key: Vec<Vec<f32>>,
    value: Vec<Vec<f32>>,
}

fn rms(x: &mut [f32], weight: &[f32], eps: f32) {
    let n = x.len() as f32;
    let inv = (x.iter().map(|v| v * v).sum::<f32>() / n + eps).sqrt().recip();
    for (v, w) in x.iter_mut().zip(weight) {
        *v = *v * inv * w;
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn silu_inplace(x: &mut [f32]) {
    for v in x {
        *v = *v / (1.0 + (-*v).exp());
    }
}

fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

fn l2_norm(x: &mut [f32]) {
    let sum: f32 = x.iter().map(|v| v * v).sum::<f32>() + 1e-6;
    let inv = sum.sqrt().recip();
    for v in x {
        *v *= inv;
    }
}

fn load_linear(mapping: &MappedGguf, base: &str, rows: usize, cols: usize) -> Result<Linear, String> {
    let mut linear = Linear::load(mapping, base, rows, cols)?;
    linear.enable_fast_cpu();
    Ok(linear)
}

fn load_vec(mapping: &MappedGguf, name: &str, n: usize) -> Result<Vec<f32>, String> {
    let t = Tensor::load(mapping, name)?;
    if t.data.len() != n {
        return Err(format!("{name} has {} values, expected {n}", t.data.len()));
    }
    Ok(t.data)
}

impl Dory2Model {
    pub(super) fn load(model: &GgufModel, cfg: &ModelConfig) -> Result<Self, String> {
        let d = cfg.dory2.as_ref().ok_or("dory2 config missing")?;
        let mapping = model.mapping();
        let hidden = cfg.hidden;
        let cond_up = LinearBias::load(mapping, "loop_cond_up", d.n_cond, 2 * d.n_cond)?;
        let cond_down = LinearBias::load(mapping, "loop_cond_down", d.n_cond, d.n_cond)?;
        let entry_gamma = LinearBias::load(mapping, "loop_entry_gamma", hidden, d.n_cond)?;
        let entry_beta = LinearBias::load(mapping, "loop_entry_beta", hidden, d.n_cond)?;
        let exit_gate = LinearBias::load(mapping, "loop_exit_gate", hidden, d.n_cond)?;
        let input_mix = if d.input_mixing {
            Some(LinearBias::load(mapping, "loop_input_mix", hidden, d.n_cond)?)
        } else {
            None
        };
        let state_update = LinearBias::load(mapping, "state_update", hidden, hidden)?;
        let entry_norm = load_vec(mapping, "loop_entry_norm.weight", hidden)?;
        let state_alpha = load_vec(mapping, "state_alpha.weight", hidden)?;

        let mut physical = Vec::new();
        for i in 0..d.n_input {
            physical.push(i);
        }
        for _ in 0..d.n_loops {
            for i in 0..d.n_recurrent {
                physical.push(d.n_input + i);
            }
        }
        for i in 0..d.n_output {
            physical.push(d.n_input + d.n_recurrent + i);
        }

        let mut layers = Vec::with_capacity(d.physical());
        for p in 0..d.physical() {
            let prefix = format!("blk.{p}");
            let kind = d.pattern.as_bytes()[p] as char;
            let cond = if p >= d.n_input {
                let (adapter_gate, adapter_up, adapter_down) = if d.adapter_rank > 0 {
                    (
                        Some(LinearBias::load(mapping, &format!("{prefix}.loop_adapter_gate"), d.adapter_rank, d.n_cond)?),
                        Some(load_linear(mapping, &format!("{prefix}.loop_adapter_up"), hidden, d.adapter_rank)?),
                        Some(load_linear(mapping, &format!("{prefix}.loop_adapter_down"), d.adapter_rank, hidden)?),
                    )
                } else {
                    (None, None, None)
                };
                Some(CondHead {
                    gamma: LinearBias::load(mapping, &format!("{prefix}.loop_gamma"), hidden, d.n_cond)?,
                    beta: LinearBias::load(mapping, &format!("{prefix}.loop_beta"), hidden, d.n_cond)?,
                    gate: LinearBias::load(mapping, &format!("{prefix}.loop_gate"), hidden, d.n_cond)?,
                    adapter_gate,
                    adapter_up,
                    adapter_down,
                })
            } else {
                None
            };
            let mixer = match kind {
                'M' => Mixer::Gdp(Box::new(GdpMixer {
                    q: load_linear(mapping, &format!("{prefix}.attn_q"), d.key_dim(), hidden)?,
                    k: load_linear(mapping, &format!("{prefix}.attn_k"), d.householder * d.key_dim(), hidden)?,
                    v: load_linear(mapping, &format!("{prefix}.attn_v"), d.householder * d.value_dim(), hidden)?,
                    gate: load_linear(mapping, &format!("{prefix}.attn_gate"), d.value_dim(), hidden)?,
                    alpha: load_linear(mapping, &format!("{prefix}.ssm_alpha"), d.hv, hidden)?,
                    beta: load_linear(mapping, &format!("{prefix}.ssm_beta"), d.householder * d.hv, hidden)?,
                    conv: load_vec(mapping, &format!("{prefix}.ssm_conv1d.weight"), d.conv_dim() * d.conv_kernel)?,
                    dt: load_vec(mapping, &format!("{prefix}.ssm_dt.bias"), d.hv)?,
                    a: load_vec(mapping, &format!("{prefix}.ssm_a.weight"), d.hv)
                        .or_else(|_| load_vec(mapping, &format!("{prefix}.ssm_a"), d.hv))?,
                    norm: load_vec(mapping, &format!("{prefix}.ssm_norm.weight"), d.value_dim())?,
                    out: load_linear(mapping, &format!("{prefix}.ssm_out"), hidden, d.value_dim())?,
                })),
                '*' => Mixer::Attn(Box::new(AttnMixer {
                    q: load_linear(mapping, &format!("{prefix}.attn_q"), cfg.heads * cfg.head_dim, hidden)?,
                    k: load_linear(mapping, &format!("{prefix}.attn_k"), cfg.kv_heads * cfg.head_dim, hidden)?,
                    v: load_linear(mapping, &format!("{prefix}.attn_v"), cfg.kv_heads * cfg.head_dim, hidden)?,
                    o: load_linear(mapping, &format!("{prefix}.attn_output"), hidden, cfg.heads * cfg.head_dim)?,
                })),
                '-' => Mixer::Mlp(Box::new(MlpMixer {
                    up: load_linear(mapping, &format!("{prefix}.ffn_up"), cfg.ff, hidden)?,
                    down: load_linear(mapping, &format!("{prefix}.ffn_down"), hidden, cfg.ff)?,
                })),
                other => return Err(format!("dory2 layer pattern has unknown kind {other}")),
            };
            layers.push(PhysLayer {
                attn_norm: load_vec(mapping, &format!("{prefix}.attn_norm.weight"), hidden)?,
                cond,
                mixer,
            });
        }
        Ok(Self {
            cond_up,
            cond_down,
            entry_norm,
            entry_gamma,
            entry_beta,
            exit_gate,
            input_mix,
            state_update,
            state_alpha,
            layers,
            physical,
            states: std::sync::Mutex::new(HashMap::new()),
            gpu: std::sync::Mutex::new(None),
        })
    }

    pub(super) fn attach_device(&self, backend: std::sync::Arc<dyn crate::backend::Backend>) -> Result<(), String> {
        let stream = backend.create_stream().map_err(|e| e.to_string())?;
        *self.gpu.lock().map_err(|_| "dory2 gpu lock poisoned")? = Some(GpuProj {
            backend,
            stream: std::sync::Mutex::new(stream),
            weights: std::sync::Mutex::new(HashMap::new()),
        });
        Ok(())
    }

    fn proj(&self, linear: &Linear, x: &[f32]) -> Result<Vec<f32>, String> {
        let gpu = self.gpu.lock().map_err(|_| "dory2 gpu lock poisoned")?;
        let Some(gpu) = gpu.as_ref() else {
            return linear.forward(x);
        };
        let key = linear as *const Linear as usize;
        let mut weights = gpu.weights.lock().map_err(|_| "dory2 weight lock poisoned")?;
        if let std::collections::hash_map::Entry::Vacant(entry) = weights.entry(key) {
            let uploaded = upload_linear(gpu.backend.as_ref(), linear)?;
            entry.insert(uploaded);
        }
        let weight = weights.get(&key).ok_or("dory2 device weight missing")?;
        let mut stream = gpu.stream.lock().map_err(|_| "dory2 stream lock poisoned")?;
        let rows = x.len() / linear.cols.max(1);
        let mut x_dev = gpu.backend.allocate_buffer(x.len() * 4).map_err(|e| e.to_string())?;
        let mut y_dev = gpu.backend.allocate_buffer(rows * linear.rows * 4).map_err(|e| e.to_string())?;
        stream.upload(&mut x_dev, cast_f32_to_u8(x)).map_err(|e| e.to_string())?;
        stream
            .quantized_linear(&mut y_dev, &x_dev, weight, weight.bias.as_ref())
            .map_err(|e| e.to_string())?;
        let mut out = vec![0.0f32; rows * linear.rows];
        stream.download(cast_f32_to_u8_mut(&mut out), &y_dev).map_err(|e| e.to_string())?;
        gpu.backend.free_buffer(x_dev).map_err(|e| e.to_string())?;
        gpu.backend.free_buffer(y_dev).map_err(|e| e.to_string())?;
        Ok(out)
    }

    fn condition(&self, progress: f32, budget: f32) -> Result<Vec<f32>, String> {
        let half = self.cond_down.linear.rows / 2;
        let mut embed = vec![0.0f32; 2 * half * 2];
        let fill = |value: f32, dst: &mut [f32]| {
            for i in 0..half {
                let freq = (-(100.0f32).ln() / half as f32 * i as f32).exp();
                let arg = freq * 100.0 * value;
                dst[i] = arg.cos();
                dst[half + i] = arg.sin();
            }
        };
        fill(progress, &mut embed[..2 * half]);
        fill(budget, &mut embed[2 * half..]);
        let mut up = self.proj(&self.cond_up.linear, &embed)?;
        silu_inplace(&mut up);
        self.proj(&self.cond_down.linear, &up)
    }
}

impl RustDecoder {
    pub(super) fn dory2_layers(
        &self,
        x: &[f32],
        positions: &[usize],
        tables: &[i64],
        lengths: &[i64],
    ) -> Result<Vec<f32>, String> {
        let cfg = &self.cfg;
        let d = cfg.dory2.as_ref().ok_or("dory2 config missing")?;
        let model = self.dory2.as_deref().ok_or("dory2 weights missing")?;
        let rows = positions.len();
        let hidden = cfg.hidden;
        let budget = d.n_loops.min(d.max_loops) as f32 / d.max_loops as f32;
        let mut conditions = Vec::with_capacity(d.n_loops);
        for k in 0..d.n_loops {
            conditions.push(model.condition((k + 1) as f32 / d.n_loops as f32, budget)?);
        }
        let mut alpha = model.state_alpha.clone();
        for v in &mut alpha {
            *v = softplus(*v);
        }

        let mut out = vec![0.0f32; rows * hidden];
        let mut row = 0usize;
        while row < rows {
            let seq = tables[row * self.stride];
            let mut end = row + 1;
            while end < rows && tables[end * self.stride] == seq && lengths[end] == lengths[end - 1] + 1 {
                end += 1;
            }
            let mut store = model.states.lock().map_err(|_| "dory2 state lock poisoned")?;
            let state = store.entry(seq).or_insert_with(|| SeqState::fresh(d, model.physical.len(), cfg));
            if positions[row] == 0 {
                *state = SeqState::fresh(d, model.physical.len(), cfg);
            }
            for r in row..end {
                let token = &x[r * hidden..(r + 1) * hidden];
                let y = model.forward_token(d, cfg, state, token, positions[r], &conditions, &alpha)?;
                out[r * hidden..(r + 1) * hidden].copy_from_slice(&y);
            }
            row = end;
        }
        let norm = self.final_norm.as_ref().ok_or("dory2 has no output norm")?;
        for r in 0..rows {
            rms(&mut out[r * hidden..(r + 1) * hidden], &norm.weight, cfg.eps);
        }
        Ok(out)
    }
}

impl SeqState {
    fn fresh(d: &Dory2Config, virtual_layers: usize, cfg: &ModelConfig) -> Self {
        let mut conv = Vec::with_capacity(virtual_layers);
        let mut gdp = Vec::with_capacity(virtual_layers);
        let mut key = Vec::with_capacity(virtual_layers);
        let mut value = Vec::with_capacity(virtual_layers);
        for _ in 0..virtual_layers {
            conv.push(vec![0.0; d.conv_dim() * (d.conv_kernel - 1)]);
            gdp.push(vec![0.0; d.hv * d.sk * d.sv]);
            key.push(Vec::new());
            value.push(Vec::new());
        }
        let _ = cfg;
        Self { conv, gdp, key, value }
    }
}

impl Dory2Model {
    #[allow(clippy::too_many_arguments)]
    fn forward_token(
        &self,
        d: &Dory2Config,
        cfg: &ModelConfig,
        state: &mut SeqState,
        token: &[f32],
        position: usize,
        conditions: &[Vec<f32>],
        alpha: &[f32],
    ) -> Result<Vec<f32>, String> {
        let hidden = cfg.hidden;
        let mut cur = token.to_vec();
        let mut il = 0usize;
        for _ in 0..d.n_input {
            cur = self.layer(d, cfg, state, il, &cur, None, position)?;
            il += 1;
        }
        let input_h = cur.clone();
        let mut loop_state = cur;
        for (k, c) in conditions.iter().enumerate() {
            let loop_input: Vec<f32> = loop_state.iter().zip(&input_h).map(|(s, h)| s + h).collect();
            cur = loop_input.clone();
            if k > 0 {
                for row in cur.chunks_exact_mut(hidden) {
                    rms(row, &self.entry_norm, cfg.eps);
                }
                let scale = self.proj(&self.entry_gamma.linear, c)?;
                let beta = self.proj(&self.entry_beta.linear, c)?;
                for i in 0..hidden {
                    cur[i] = cur[i] * (1.0 + scale[i]) + beta[i];
                }
                if let Some(mix) = &self.input_mix {
                    let m = self.proj(&mix.linear, c)?;
                    for i in 0..hidden {
                        cur[i] += input_h[i] * m[i];
                    }
                }
            }
            for _ in 0..d.n_recurrent {
                cur = self.layer(d, cfg, state, il, &cur, Some(c), position)?;
                il += 1;
            }
            let upd = self.proj(&self.state_update.linear, &loop_input)?;
            let mut new_state = vec![0.0f32; hidden];
            for i in 0..hidden {
                let beta = sigmoid(upd[i]) * alpha[i];
                new_state[i] = loop_state[i] + beta * (cur[i] - loop_state[i]);
            }
            let gate = self.proj(&self.exit_gate.linear, c)?;
            let bias = if k == 0 { 1.0 } else { 0.0 };
            for i in 0..hidden {
                loop_state[i] += (new_state[i] - loop_state[i]) * (gate[i] + bias);
            }
        }
        cur = loop_state;
        let last = conditions.last().ok_or("dory2 has no loop condition")?;
        for _ in 0..d.n_output {
            cur = self.layer(d, cfg, state, il, &cur, Some(last), position)?;
            il += 1;
        }
        Ok(cur)
    }

    #[allow(clippy::too_many_arguments)]
    fn layer(
        &self,
        d: &Dory2Config,
        cfg: &ModelConfig,
        state: &mut SeqState,
        il: usize,
        input: &[f32],
        condition: Option<&[f32]>,
        position: usize,
    ) -> Result<Vec<f32>, String> {
        let p = self.physical[il];
        let layer = &self.layers[p];
        let hidden = cfg.hidden;
        let mut cur = input.to_vec();
        for row in cur.chunks_exact_mut(hidden) {
            rms(row, &layer.attn_norm, cfg.eps);
        }
        let mut gate = None;
        if let (Some(c), Some(cond)) = (condition, layer.cond.as_ref()) {
            let scale = self.proj(&cond.gamma.linear, c)?;
            let beta = self.proj(&cond.beta.linear, c)?;
            for i in 0..hidden {
                cur[i] = cur[i] * (1.0 + scale[i]) + beta[i];
            }
            let mut g = self.proj(&cond.gate.linear, c)?;
            for v in &mut g {
                *v += 1.0;
            }
            gate = Some(g);
            if let (Some(down), Some(up), Some(ag)) = (&cond.adapter_down, &cond.adapter_up, &cond.adapter_gate) {
                let mut mid = self.proj(down, &cur)?;
                let agate = self.proj(&ag.linear, c)?;
                for (m, a) in mid.iter_mut().zip(agate) {
                    *m *= a;
                }
                let add = self.proj(up, &mid)?;
                for (c, a) in cur.iter_mut().zip(add) {
                    *c += a;
                }
            }
        }
        let mut mixed = match &layer.mixer {
            Mixer::Mlp(m) => {
                let mut h = self.proj(&m.up, &cur)?;
                for v in &mut h {
                    let r = v.max(0.0);
                    *v = r * r;
                }
                self.proj(&m.down, &h)?
            }
            Mixer::Attn(a) => self.attend(cfg, state, il, d, &cur, &a.q, &a.k, &a.v, &a.o, position)?,
            Mixer::Gdp(_) => self.gdp(d, cfg, state, il, &cur, layer)?,
        };
        if let Some(g) = gate {
            for (m, gv) in mixed.iter_mut().zip(g) {
                *m *= gv;
            }
        }
        for (m, r) in mixed.iter_mut().zip(input) {
            *m += r;
        }
        Ok(mixed)
    }

    #[allow(clippy::too_many_arguments)]
    fn attend(
        &self,
        cfg: &ModelConfig,
        state: &mut SeqState,
        il: usize,
        d: &Dory2Config,
        cur: &[f32],
        q: &Linear,
        k: &Linear,
        v: &Linear,
        o: &Linear,
        position: usize,
    ) -> Result<Vec<f32>, String> {
        let cache = if d.last_loop_kv && self.physical[il] >= d.n_input && self.physical[il] < d.n_input + d.n_recurrent {
            self.physical[il]
        } else {
            il
        };
        let qv = self.proj(q, cur)?;
        let kv = self.proj(k, cur)?;
        let vv = self.proj(v, cur)?;
        let hd = cfg.head_dim;
        let heads = cfg.heads;
        let kv_heads = cfg.kv_heads;
        let group = heads / kv_heads;
        state.key[cache].extend_from_slice(&kv);
        state.value[cache].extend_from_slice(&vv);
        let n = position + 1;
        if state.key[cache].len() != n * kv_heads * hd {
            return Err(format!("dory2 attention cache length {} does not match position {position}", state.key[cache].len() / (kv_heads * hd)));
        }
        let scale = 1.0 / (hd as f32).sqrt();
        let mut ctx = vec![0.0f32; heads * hd];
        for h in 0..heads {
            let kvh = h / group;
            let qh = &qv[h * hd..(h + 1) * hd];
            let mut scores = vec![0.0f32; n];
            let mut max = f32::NEG_INFINITY;
            for t in 0..n {
                let kh = &state.key[cache][(t * kv_heads + kvh) * hd..(t * kv_heads + kvh + 1) * hd];
                let mut dot = 0.0;
                for i in 0..hd {
                    dot += qh[i] * kh[i];
                }
                scores[t] = dot * scale;
                max = max.max(scores[t]);
            }
            let mut sum = 0.0;
            for s in &mut scores {
                *s = (*s - max).exp();
                sum += *s;
            }
            let out = &mut ctx[h * hd..(h + 1) * hd];
            for t in 0..n {
                let w = scores[t] / sum;
                let vh = &state.value[cache][(t * kv_heads + kvh) * hd..(t * kv_heads + kvh + 1) * hd];
                for i in 0..hd {
                    out[i] += w * vh[i];
                }
            }
        }
        self.proj(o, &ctx)
    }

    fn gdp(
        &self,
        d: &Dory2Config,
        cfg: &ModelConfig,
        state: &mut SeqState,
        il: usize,
        cur: &[f32],
        layer: &PhysLayer,
    ) -> Result<Vec<f32>, String> {
        let Mixer::Gdp(g) = &layer.mixer else {
            return Err("dory2 GDP mixer missing".into());
        };
        let GdpMixer { q, k, v, gate, alpha, beta, conv, dt, a, norm, out } = g.as_ref();
        let qv = self.proj(q, cur)?;
        let kv = self.proj(k, cur)?;
        let vv = self.proj(v, cur)?;
        let zv = self.proj(gate, cur)?;
        // mixed = concat(v, k, q)
        let mut mixed = Vec::with_capacity(d.conv_dim());
        mixed.extend_from_slice(&vv);
        mixed.extend_from_slice(&kv);
        mixed.extend_from_slice(&qv);
        let hist = d.conv_kernel - 1;
        let mut conv_out = vec![0.0f32; d.conv_dim()];
        let history = &mut state.conv[il];
        for c in 0..d.conv_dim() {
            let w = &conv[c * d.conv_kernel..(c + 1) * d.conv_kernel];
            let mut sum = 0.0;
            for t in 0..hist {
                sum += w[t] * history[c * hist + t];
            }
            sum += w[hist] * mixed[c];
            conv_out[c] = sum / (1.0 + (-sum).exp());
            for t in 0..hist.saturating_sub(1) {
                history[c * hist + t] = history[c * hist + t + 1];
            }
            if hist > 0 {
                history[c * hist + hist - 1] = mixed[c];
            }
        }
        let m = d.householder;
        let vd = d.value_dim();
        let kd = d.key_dim();
        let v_steps = conv_out[..m * vd].to_vec();
        let mut k_steps = conv_out[m * vd..m * vd + m * kd].to_vec();
        let mut q_one = conv_out[m * vd + m * kd..].to_vec();
        for step in 0..m {
            for h in 0..d.hk {
                l2_norm(&mut k_steps[(step * d.hk + h) * d.sk..(step * d.hk + h + 1) * d.sk]);
            }
        }
        for h in 0..d.hk {
            l2_norm(&mut q_one[h * d.sk..(h + 1) * d.sk]);
        }
        let alpha_v = self.proj(alpha, cur)?;
        let beta_v = self.proj(beta, cur)?;
        let mut decay = vec![0.0f32; m * d.hv];
        for h in 0..d.hv {
            decay[h] = a[h] * softplus(alpha_v[h] + dt[h]);
        }
        let mut beta_s = vec![0.0f32; m * d.hv];
        for i in 0..m * d.hv {
            beta_s[i] = sigmoid(beta_v[i]);
        }
        let scale = 1.0 / (d.sk as f32).sqrt();
        let group = d.hv / d.hk;
        let s = &mut state.gdp[il];
        let mut last = vec![0.0f32; vd];
        for step in 0..m {
            for hv in 0..d.hv {
                let hk = hv / group;
                let qh = &q_one[hk * d.sk..(hk + 1) * d.sk];
                let kh = &k_steps[(step * d.hk + hk) * d.sk..(step * d.hk + hk + 1) * d.sk];
                let vh = &v_steps[(step * d.hv + hv) * d.sv..(step * d.hv + hv + 1) * d.sv];
                let st = &mut s[hv * d.sk * d.sv..(hv + 1) * d.sk * d.sv];
                let g = decay[step * d.hv + hv].exp();
                for x in st.iter_mut() {
                    *x *= g;
                }
                let b = beta_s[step * d.hv + hv];
                let mut delta = vec![0.0f32; d.sv];
                for j in 0..d.sv {
                    let mut mem = 0.0;
                    for i in 0..d.sk {
                        mem += st[j * d.sk + i] * kh[i];
                    }
                    delta[j] = (vh[j] - mem) * b;
                }
                for j in 0..d.sv {
                    for i in 0..d.sk {
                        st[j * d.sk + i] += kh[i] * delta[j];
                    }
                }
                if step + 1 == m {
                    for j in 0..d.sv {
                        let mut sum = 0.0;
                        for i in 0..d.sk {
                            sum += st[j * d.sk + i] * qh[i];
                        }
                        last[hv * d.sv + j] = sum * scale;
                    }
                }
            }
        }
        for i in 0..vd {
            last[i] *= zv[i] / (1.0 + (-zv[i]).exp());
        }
        // RMS per key-group of value lanes: reshape (vd/hk, hk)
        let width = vd / d.hk;
        for h in 0..d.hk {
            let row = &mut last[h * width..(h + 1) * width];
            let inv = (row.iter().map(|v| v * v).sum::<f32>() / width as f32 + cfg.eps).sqrt().recip();
            for v in row.iter_mut() {
                *v *= inv;
            }
        }
        for (v, w) in last.iter_mut().zip(norm) {
            *v *= w;
        }
        self.proj(out, &last)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::GgufModel;

    fn put_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    struct Rng(u64);
    impl Rng {
        fn f(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((self.0 >> 40) as i32 - 8_388_608) as f32 / 8_388_608.0 * 0.05
        }
        fn vec(&mut self, n: usize) -> Vec<f32> {
            (0..n).map(|_| self.f()).collect()
        }
    }

    fn tensor(name: &str, dims: &[u64], vals: &[f32]) -> (String, Vec<u64>, Vec<u8>) {
        let mut data = Vec::with_capacity(vals.len() * 4);
        for v in vals {
            data.extend_from_slice(&v.to_le_bytes());
        }
        (name.to_owned(), dims.to_vec(), data)
    }

    pub(crate) fn write_tiny(path: &std::path::Path) {
        let hidden = 32usize;
        let heads = 2usize;
        let kv = 2usize;
        let hd = 16usize;
        let ff = 48usize;
        let vocab = 259usize;
        let n_input = 1usize;
        let n_rec = 3usize;
        let n_out = 1usize;
        let loops = 2usize;
        let cond = 16usize;
        let rank = 8usize;
        let hk = 2usize;
        let hv = 4usize;
        let sk = 8usize;
        let sv = 8usize;
        let m = 3usize;
        let pattern = "MM*--";
        let mut rng = Rng(7);
        let mut kvs: Vec<(&str, u32, Vec<u8>)> = Vec::new();
        let u32v = |v: u32| v.to_le_bytes().to_vec();
        let f32v = |v: f32| v.to_le_bytes().to_vec();
        let strv = |s: &str| {
            let mut b = (s.len() as u64).to_le_bytes().to_vec();
            b.extend_from_slice(s.as_bytes());
            b
        };
        kvs.push(("general.architecture", 8, strv("dory2")));
        kvs.push(("dory2.block_count", 4, u32v(5)));
        kvs.push(("dory2.embedding_length", 4, u32v(hidden as u32)));
        kvs.push(("dory2.feed_forward_length", 4, u32v(ff as u32)));
        kvs.push(("dory2.attention.head_count", 4, u32v(heads as u32)));
        kvs.push(("dory2.attention.head_count_kv", 4, u32v(kv as u32)));
        kvs.push(("dory2.attention.key_length", 4, u32v(hd as u32)));
        kvs.push(("dory2.attention.value_length", 4, u32v(hd as u32)));
        kvs.push(("dory2.attention.layer_norm_rms_epsilon", 6, f32v(1e-5)));
        kvs.push(("dory2.input_layer_count", 4, u32v(n_input as u32)));
        kvs.push(("dory2.recurrent_layer_count", 4, u32v(n_rec as u32)));
        kvs.push(("dory2.output_layer_count", 4, u32v(n_out as u32)));
        kvs.push(("dory2.num_loops", 4, u32v(loops as u32)));
        kvs.push(("dory2.layer_pattern", 8, strv(pattern)));
        kvs.push(("dory2.recurrent_kv_cache_mode", 8, strv("per_loop")));
        kvs.push(("dory2.loop_conditioning.hidden_size", 4, u32v(cond as u32)));
        kvs.push(("dory2.loop_conditioning.max_loops", 4, u32v(4)));
        kvs.push(("dory2.loop_adapter_rank", 4, u32v(rank as u32)));
        kvs.push(("dory2.loop_input_mixing", 7, vec![1]));
        kvs.push(("dory2.ssm.conv_kernel", 4, u32v(4)));
        kvs.push(("dory2.ssm.inner_size", 4, u32v((hv * sv) as u32)));
        kvs.push(("dory2.ssm.state_size", 4, u32v(sk as u32)));
        kvs.push(("dory2.ssm.time_step_rank", 4, u32v(hv as u32)));
        kvs.push(("dory2.ssm.group_count", 4, u32v(hk as u32)));
        kvs.push(("dory2.ssm.householder_count", 4, u32v(m as u32)));
        kvs.push(("dory2.context_length", 4, u32v(64)));
        kvs.push(("tokenizer.ggml.model", 8, strv("llama")));
        kvs.push(("tokenizer.ggml.bos_token_id", 4, u32v(1)));
        kvs.push(("tokenizer.ggml.eos_token_id", 4, u32v(2)));
        let mut tokens = Vec::new();
        tokens.extend_from_slice(&8u32.to_le_bytes());
        tokens.extend_from_slice(&(vocab as u64).to_le_bytes());
        for i in 0..vocab {
            let name = match i {
                0 => "<unk>".to_owned(),
                1 => "<s>".to_owned(),
                2 => "</s>".to_owned(),
                _ => format!("<0x{:02X}>", i - 3),
            };
            tokens.extend_from_slice(&(name.len() as u64).to_le_bytes());
            tokens.extend_from_slice(name.as_bytes());
        }
        kvs.push(("tokenizer.ggml.tokens", 9, tokens));
        let mut scores = Vec::new();
        scores.extend_from_slice(&6u32.to_le_bytes());
        scores.extend_from_slice(&(vocab as u64).to_le_bytes());
        for _ in 0..vocab {
            scores.extend_from_slice(&0f32.to_le_bytes());
        }
        kvs.push(("tokenizer.ggml.scores", 9, scores));
        let mut types = Vec::new();
        types.extend_from_slice(&5u32.to_le_bytes());
        types.extend_from_slice(&(vocab as u64).to_le_bytes());
        for i in 0..vocab {
            types.extend_from_slice(&(if i < 3 { 3i32 } else { 6i32 }).to_le_bytes());
        }
        kvs.push(("tokenizer.ggml.token_type", 9, types));

        let mut tensors = Vec::new();
        let add = |tensors: &mut Vec<(String, Vec<u64>, Vec<u8>)>, name: String, dims: Vec<u64>, n: usize, rng: &mut Rng| {
            tensors.push(tensor(&name, &dims, &rng.vec(n)));
        };
        tensors.push(tensor("token_embd.weight", &[hidden as u64, vocab as u64], &rng.vec(hidden * vocab)));
        tensors.push(tensor("output.weight", &[hidden as u64, vocab as u64], &rng.vec(hidden * vocab)));
        tensors.push(tensor("output_norm.weight", &[hidden as u64], &vec![1.0; hidden]));
        add(&mut tensors, "loop_cond_up.weight".into(), vec![(2 * cond) as u64, cond as u64], 2 * cond * cond, &mut rng);
        tensors.push(tensor("loop_cond_up.bias", &[cond as u64], &rng.vec(cond)));
        add(&mut tensors, "loop_cond_down.weight".into(), vec![cond as u64, cond as u64], cond * cond, &mut rng);
        tensors.push(tensor("loop_cond_down.bias", &[cond as u64], &rng.vec(cond)));
        tensors.push(tensor("loop_entry_norm.weight", &[hidden as u64], &vec![1.0; hidden]));
        for name in ["loop_entry_gamma", "loop_entry_beta", "loop_exit_gate", "loop_input_mix"] {
            add(&mut tensors, format!("{name}.weight"), vec![cond as u64, hidden as u64], cond * hidden, &mut rng);
            tensors.push(tensor(&format!("{name}.bias"), &[hidden as u64], &rng.vec(hidden)));
        }
        add(&mut tensors, "state_update.weight".into(), vec![hidden as u64, hidden as u64], hidden * hidden, &mut rng);
        tensors.push(tensor("state_update.bias", &[hidden as u64], &rng.vec(hidden)));
        tensors.push(tensor("state_alpha.weight", &[hidden as u64], &rng.vec(hidden)));
        let kd = hk * sk;
        let vd = hv * sv;
        let cd = m * vd + (m + 1) * kd;
        for (p, kind) in pattern.chars().enumerate() {
            let b = format!("blk.{p}");
            tensors.push(tensor(&format!("{b}.attn_norm.weight"), &[hidden as u64], &vec![1.0; hidden]));
            if p >= n_input {
                for name in ["loop_gamma", "loop_beta", "loop_gate"] {
                    add(&mut tensors, format!("{b}.{name}.weight"), vec![cond as u64, hidden as u64], cond * hidden, &mut rng);
                    tensors.push(tensor(&format!("{b}.{name}.bias"), &[hidden as u64], &rng.vec(hidden)));
                }
                add(&mut tensors, format!("{b}.loop_adapter_gate.weight"), vec![cond as u64, rank as u64], cond * rank, &mut rng);
                tensors.push(tensor(&format!("{b}.loop_adapter_gate.bias"), &[rank as u64], &rng.vec(rank)));
                add(&mut tensors, format!("{b}.loop_adapter_up.weight"), vec![rank as u64, hidden as u64], rank * hidden, &mut rng);
                add(&mut tensors, format!("{b}.loop_adapter_down.weight"), vec![hidden as u64, rank as u64], hidden * rank, &mut rng);
            }
            match kind {
                'M' => {
                    add(&mut tensors, format!("{b}.attn_q.weight"), vec![hidden as u64, kd as u64], hidden * kd, &mut rng);
                    add(&mut tensors, format!("{b}.attn_k.weight"), vec![hidden as u64, (m * kd) as u64], hidden * m * kd, &mut rng);
                    add(&mut tensors, format!("{b}.attn_v.weight"), vec![hidden as u64, (m * vd) as u64], hidden * m * vd, &mut rng);
                    add(&mut tensors, format!("{b}.attn_gate.weight"), vec![hidden as u64, vd as u64], hidden * vd, &mut rng);
                    add(&mut tensors, format!("{b}.ssm_alpha.weight"), vec![hidden as u64, hv as u64], hidden * hv, &mut rng);
                    add(&mut tensors, format!("{b}.ssm_beta.weight"), vec![hidden as u64, (m * hv) as u64], hidden * m * hv, &mut rng);
                    tensors.push(tensor(&format!("{b}.ssm_a"), &[hv as u64], &vec![-0.5; hv]));
                    tensors.push(tensor(&format!("{b}.ssm_dt.bias"), &[hv as u64], &rng.vec(hv)));
                    tensors.push(tensor(&format!("{b}.ssm_conv1d.weight"), &[4, cd as u64], &rng.vec(4 * cd)));
                    tensors.push(tensor(&format!("{b}.ssm_norm.weight"), &[vd as u64], &vec![1.0; vd]));
                    add(&mut tensors, format!("{b}.ssm_out.weight"), vec![vd as u64, hidden as u64], vd * hidden, &mut rng);
                }
                '*' => {
                    add(&mut tensors, format!("{b}.attn_q.weight"), vec![hidden as u64, (heads * hd) as u64], hidden * heads * hd, &mut rng);
                    add(&mut tensors, format!("{b}.attn_k.weight"), vec![hidden as u64, (kv * hd) as u64], hidden * kv * hd, &mut rng);
                    add(&mut tensors, format!("{b}.attn_v.weight"), vec![hidden as u64, (kv * hd) as u64], hidden * kv * hd, &mut rng);
                    add(&mut tensors, format!("{b}.attn_output.weight"), vec![(heads * hd) as u64, hidden as u64], heads * hd * hidden, &mut rng);
                }
                '-' => {
                    add(&mut tensors, format!("{b}.ffn_up.weight"), vec![hidden as u64, ff as u64], hidden * ff, &mut rng);
                    add(&mut tensors, format!("{b}.ffn_down.weight"), vec![ff as u64, hidden as u64], ff * hidden, &mut rng);
                }
                _ => {}
            }
        }
        let mut hdr = Vec::new();
        hdr.extend_from_slice(b"GGUF");
        hdr.extend_from_slice(&3u32.to_le_bytes());
        hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        hdr.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
        for (k, ty, val) in &kvs {
            put_str(&mut hdr, k);
            hdr.extend_from_slice(&ty.to_le_bytes());
            hdr.extend_from_slice(val);
        }
        let mut data = Vec::new();
        for (name, dims, bytes) in &tensors {
            put_str(&mut hdr, name);
            hdr.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for d in dims {
                hdr.extend_from_slice(&d.to_le_bytes());
            }
            hdr.extend_from_slice(&0u32.to_le_bytes());
            while !data.len().is_multiple_of(32) {
                data.push(0);
            }
            hdr.extend_from_slice(&(data.len() as u64).to_le_bytes());
            data.extend_from_slice(bytes);
        }
        while !hdr.len().is_multiple_of(32) {
            hdr.push(0);
        }
        hdr.extend_from_slice(&data);
        std::fs::write(path, hdr).unwrap();
    }

    #[test]
    fn dory2_tiny_forward_is_finite_and_deterministic() {
        let dir = std::env::temp_dir().join(format!("fllm-dory2-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("dory2.gguf");
        write_tiny(&path);
        let _ = std::fs::copy(&path, "/tmp/dory2-tiny.gguf");
        let gguf = GgufModel::load(path.to_str().unwrap(), 64, 2, 1).unwrap();
        assert_eq!(gguf.config().arch, "dory2");
        let dec = RustDecoder::load(&gguf, "cpu").unwrap();
        let ids = [1i64, 2, 3];
        let lengths = [1i64, 2, 3];
        let stride = dec.stride;
        let tables = vec![0i64; 3 * stride];
        let mut key = vec![0u16; dec.kvl.key_total.max(1)];
        let mut value = vec![0u16; dec.kvl.value_total.max(1)];
        let a = dec.forward(&ids, &lengths, &tables, &mut key, &mut value, &[2], false).unwrap();
        let b = {
            let dec = RustDecoder::load(&gguf, "cpu").unwrap();
            let mut key = vec![0u16; dec.kvl.key_total.max(1)];
            let mut value = vec![0u16; dec.kvl.value_total.max(1)];
            dec.forward(&ids, &lengths, &tables, &mut key, &mut value, &[2], false).unwrap()
        };
        assert_eq!(a.len(), gguf.config().vocab);
        assert!(a.iter().all(|v| v.is_finite()), "dory2 logits must be finite");
        assert_eq!(a, b);

        // Greedy ids from llama.cpp on this same file (prompt "A" -> tokens 1,229,153,132,68).
        let prompt = [1i64, 229, 153, 132, 68];
        let mut seq = prompt.to_vec();
        let mut generated = Vec::new();
        let dec = RustDecoder::load(&gguf, "cpu").unwrap();
        let stride = dec.stride;
        for step in 0..6 {
            let n = seq.len();
            let lengths: Vec<i64> = (1..=n as i64).collect();
            let tables = vec![0i64; n * stride];
            let mut key = vec![0u16; dec.kvl.key_total.max(1)];
            let mut value = vec![0u16; dec.kvl.value_total.max(1)];
            let logits = dec.forward(&seq, &lengths, &tables, &mut key, &mut value, &[n - 1], false).unwrap();
            let best = logits.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0 as i64;
            generated.push(best);
            seq.push(best);
            let _ = step;
        }
        assert_eq!(generated, vec![252, 155, 150, 18, 237, 22], "dory2 greedy tokens differ from llama.cpp");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
