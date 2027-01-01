//! Dory 2.0, following llama.cpp src/models/dory2.cpp (MIT).
//! Weights belong to physical blocks. Convolution and delta state belong to
//! virtual blocks, even when attention shares its cache across passes.
use super::*;
use fllm_gguf_probe::MappedGguf;
use std::collections::HashMap;

pub(crate) struct Layout {
    pub order: Vec<usize>,
    pub pattern: Vec<u8>,
    input: usize,
    body: usize,
    loops: usize,
    cond: usize,
    max: usize,
    rank: usize,
    mix: bool,
    shared: bool,
    heads: usize,
    groups: usize,
    kd: usize,
    inner: usize,
    taps: usize,
    steps: usize,
}
impl Layout {
    pub(crate) fn read(m: &MappedGguf, c: &ModelConfig) -> Result<Self, String> {
        let meta = &m.index().metadata;
        let get = |name: &str| {
            meta.get(&format!("dory2.{name}"))
                .ok_or_else(|| format!("missing dory2.{name}"))
        };
        let n = |name: &str| {
            get(name)?
                .as_u64()
                .filter(|v| *v <= 1 << 20)
                .map(|v| v as usize)
                .ok_or_else(|| format!("invalid dory2.{name}"))
        };
        let (input, body, tail, loops) = (
            n("input_layer_count")?,
            n("recurrent_layer_count")?,
            n("output_layer_count")?,
            n("num_loops")?,
        );
        let pattern = get("layer_pattern")?
            .as_str()
            .unwrap_or_default()
            .as_bytes()
            .to_vec();
        let shared = match get("recurrent_kv_cache_mode")?.as_str() {
            Some("last_loop") => true,
            Some("per_loop") => false,
            _ => return Err("invalid Dory cache mode".into()),
        };
        let mix = get("loop_input_mixing")?
            .as_bool()
            .ok_or("invalid Dory input mixing")?;
        let (cond, max, rank) = (
            n("loop_conditioning.hidden_size")?,
            n("loop_conditioning.max_loops")?,
            n("loop_adapter_rank")?,
        );
        let (heads, groups, kd, inner, taps, steps) = (
            n("ssm.time_step_rank")?,
            n("ssm.group_count")?,
            n("ssm.state_size")?,
            n("ssm.inner_size")?,
            n("ssm.conv_kernel")?,
            n("ssm.householder_count")?,
        );
        if body == 0
            || loops == 0
            || input + body + tail != pattern.len()
            || pattern.len() != n("block_count")?
            || input + loops * body + tail > 1024
            || pattern.iter().any(|b| !b"M*-".contains(b))
            || max == 0
            || cond == 0
            || cond % 2 != 0
            || cond > c.hidden
            || rank > c.hidden
            || c.head_dim != c.value_dim
            || heads == 0
            || groups == 0
            || heads % groups != 0
            || inner == 0
            || inner % heads != 0
            || kd == 0
            || taps < 2
            || !(1..=16).contains(&steps)
            || inner * kd > 1 << 27
            || (steps * inner + (steps + 1) * groups * kd) * taps > 1 << 27
        {
            return Err("invalid Dory dimensions".into());
        }
        let order = (0..input)
            .chain((input..input + body).cycle().take(loops * body))
            .chain(input + body..pattern.len())
            .collect();
        Ok(Self {
            order,
            pattern,
            input,
            body,
            loops,
            cond,
            max,
            rank,
            mix,
            shared,
            heads,
            groups,
            kd,
            inner,
            taps,
            steps,
        })
    }
    fn cache(&self, i: usize) -> usize {
        if self.shared && (self.input..self.input + self.loops * self.body).contains(&i) {
            self.order[i]
        } else {
            i
        }
    }
}
// Keep quantized projections on the device. Host-side recurrence uses the
// same sequence store on both paths. A download completes the stream before
// the corresponding scratch buffers are reused.
struct Projections {
    weights: HashMap<String, crate::backend::DeviceWeight>,
    stream: std::sync::Mutex<Box<dyn crate::backend::Stream>>,
    backend: Arc<dyn crate::backend::Backend>,
}
impl Projections {
    fn new(
        backend: Arc<dyn crate::backend::Backend>,
        matrices: &HashMap<String, Linear>,
    ) -> Result<Self, String> {
        let mut weights = HashMap::new();
        for (name, w) in matrices {
            // Conditioning uses tiny matrices with fixed inputs. Avoid a device
            // round trip for those.
            if w.cols < 1024 {
                continue;
            }
            let (kind, raw) = w
                .packed_weights()
                .unwrap_or_else(|| (0, cast_f32_to_u8(&w.weight.data)));
            let quant = crate::backend::QuantType::from_gguf_type_id(kind);
            let weight = backend
                .upload_linear_weight(name, raw, quant, w.rows, w.cols, w.bias.as_deref())
                .map_err(|e| format!("Dory {name}: {e}"))?;
            weights.insert(name.clone(), weight);
        }
        let stream = std::sync::Mutex::new(backend.create_stream().map_err(|e| e.to_string())?);
        Ok(Self {
            weights,
            stream,
            backend,
        })
    }
    fn run(&self, w: &crate::backend::DeviceWeight, x: &[f32]) -> Result<Vec<f32>, String> {
        let mut stream = self.stream.lock().map_err(|_| "Dory stream poisoned")?;
        let mut y = vec![0.; x.len() / w.cols * w.rows];
        let mut input = self
            .backend
            .allocate_buffer(std::mem::size_of_val(x))
            .map_err(|e| e.to_string())?;
        let mut output = self
            .backend
            .allocate_buffer(y.len() * 4)
            .map_err(|e| e.to_string())?;
        stream
            .upload(&mut input, cast_f32_to_u8(x))
            .map_err(|e| e.to_string())?;
        stream
            .quantized_linear(&mut output, &input, w, w.bias.as_ref())
            .map_err(|e| e.to_string())?;
        stream
            .download(cast_f32_to_u8_mut(&mut y), &output)
            .map_err(|e| e.to_string())?;
        Ok(y)
    }
}

pub(super) struct Model {
    device: Option<Projections>,
    l: Layout,
    matrices: HashMap<String, Linear>,
    vectors: HashMap<String, Vec<f32>>,
}
fn sigmoid(x: f32) -> f32 {
    1. / (1. + (-x).exp())
}
fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}
fn condition_features(n: usize, progress: f32, budget: f32) -> Vec<f32> {
    let half = n / 2;
    let mut v = Vec::with_capacity(2 * n);
    for t in [progress, budget] {
        let angles = (0..half).map(|i| 100. * t * (-100f32.ln() * i as f32 / half as f32).exp());
        v.extend(angles.clone().map(f32::cos));
        v.extend(angles.map(f32::sin));
    }
    v
}
impl Model {
    pub(super) fn load(model: &GgufModel, c: &ModelConfig) -> Result<Self, String> {
        let m = model.mapping();
        let l = Layout::read(m, c)?;
        let mut matrices = HashMap::new();
        let mut vectors = HashMap::new();
        let mut mat = |name: &str, r: usize, k: usize| -> Result<(), String> {
            let mut w = Linear::load(m, name, r, k)?;
            w.enable_fast_cpu();
            matrices.insert(name.to_owned(), w);
            Ok(())
        };
        let mut vec = |name: &str, len: usize| -> Result<(), String> {
            vectors.insert(name.to_owned(), vector(m, name, len)?);
            Ok(())
        };
        let (h, d) = (c.hidden, l.cond);
        mat("loop_cond_up", d, 2 * d)?;
        mat("loop_cond_down", d, d)?;
        for s in ["loop_entry_gamma", "loop_entry_beta", "loop_exit_gate"] {
            mat(s, h, d)?
        }
        if l.mix {
            mat("loop_input_mix", h, d)?
        }
        mat("state_update", h, h)?;
        vec("state_alpha.weight", h)?;
        vec("loop_entry_norm.weight", h)?;
        for (p, kind) in l.pattern.iter().enumerate() {
            let a = |s: &str| format!("blk.{p}.{s}");
            vec(&a("attn_norm.weight"), h)?;
            if p >= l.input {
                for s in ["loop_gamma", "loop_beta", "loop_gate"] {
                    mat(&a(s), h, d)?
                }
                if l.rank > 0 {
                    mat(&a("loop_adapter_gate"), l.rank, d)?;
                    mat(&a("loop_adapter_down"), l.rank, h)?;
                    mat(&a("loop_adapter_up"), h, l.rank)?
                }
            }
            match kind {
                b'-' => {
                    mat(&a("ffn_up"), c.ff, h)?;
                    mat(&a("ffn_down"), h, c.ff)?;
                }
                b'*' => {
                    mat(&a("attn_q"), c.heads * c.head_dim, h)?;
                    for s in ["attn_k", "attn_v"] {
                        mat(&a(s), c.kv_heads * c.head_dim, h)?
                    }
                    mat(&a("attn_output"), h, c.heads * c.head_dim)?;
                }
                _ => {
                    let k = l.groups * l.kd;
                    let v = l.inner;
                    let t = l.steps;
                    for (s, r) in [
                        ("attn_q", k),
                        ("attn_k", t * k),
                        ("attn_v", t * v),
                        ("attn_gate", v),
                        ("ssm_alpha", l.heads),
                        ("ssm_beta", t * l.heads),
                    ] {
                        mat(&a(s), r, h)?
                    }
                    mat(&a("ssm_out"), h, v)?;
                    vec(&a("ssm_a"), l.heads)?;
                    vec(&a("ssm_dt.bias"), l.heads)?;
                    vec(&a("ssm_norm.weight"), v)?;
                    vec(&a("ssm_conv1d.weight"), l.taps * (t * v + (t + 1) * k))?;
                }
            }
        }
        Ok(Self {
            l,
            device: None,
            matrices,
            vectors,
        })
    }
    pub(super) fn attach(
        &mut self,
        backend: Arc<dyn crate::backend::Backend>,
    ) -> Result<(), String> {
        self.device = Some(Projections::new(backend, &self.matrices)?);
        Ok(())
    }
    pub(super) fn accelerated(&self) -> bool {
        self.device.is_some()
    }
    fn project(&self, name: &str, x: &[f32]) -> Result<Vec<f32>, String> {
        if let Some(device) = &self.device {
            if let Some(w) = device.weights.get(name) {
                return device.run(w, x);
            }
        }
        self.matrices[name].forward(x)
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward(
        &self,
        dec: &RustDecoder,
        mut x: Vec<f32>,
        positions: &[usize],
        tables: &[i64],
        lengths: &[i64],
        key: &mut [u16],
        value: &mut [u16],
    ) -> Result<Vec<f32>, String> {
        let l = &self.l;
        let cfg = &dec.cfg;
        let h = cfg.hidden;
        let mut layer = |i: usize, x: &mut Vec<f32>, cond: Option<&[f32]>| -> Result<(), String> {
            let p = l.order[i];
            let name = |s: &str| format!("blk.{p}.{s}");
            let proj = |s: &str, x: &[f32]| self.project(&name(s), x);
            let v = |s: &str| self.vectors[&name(s)].as_slice();
            let mut y = x.clone();
            rms(&mut y, v("attn_norm.weight"), cfg.eps);
            let mut gate = vec![0.; h];
            if let Some(c) = cond {
                let gamma = proj("loop_gamma", c)?;
                let beta = proj("loop_beta", c)?;
                gate = proj("loop_gate", c)?;
                for (j, w) in y.iter_mut().enumerate() {
                    *w = *w * (1. + gamma[j % h]) + beta[j % h]
                }
                if l.rank > 0 {
                    let mut a = proj("loop_adapter_down", &y)?;
                    let g = proj("loop_adapter_gate", c)?;
                    for (w, b) in a.iter_mut().zip(g.iter().cycle()) {
                        *w *= b
                    }
                    add_scaled(&mut y, &proj("loop_adapter_up", &a)?, 1.);
                }
            }
            let out = match l.pattern[p] {
                b'-' => {
                    let mut z = proj("ffn_up", &y)?;
                    for w in &mut z {
                        *w = w.max(0.).powi(2)
                    }
                    proj("ffn_down", &z)?
                }
                b'*' => {
                    let (q, k, v) = (
                        proj("attn_q", &y)?,
                        proj("attn_k", &y)?,
                        proj("attn_v", &y)?,
                    );
                    let cache = l.cache(i);
                    let width = cfg.kv_heads * cfg.head_dim;
                    let (fk, fv) = dec.kv_formats();
                    for (r, &pos) in positions.iter().enumerate() {
                        let block = tables[r * dec.stride + pos / dec.block_size] as usize;
                        let slot = block * dec.block_size + pos % dec.block_size;
                        dec.write_cache(
                            key,
                            dec.key_region(cache),
                            slot,
                            &k[r * width..][..width],
                            fk,
                        );
                        dec.write_cache(
                            value,
                            dec.value_region(cache),
                            slot,
                            &v[r * width..][..width],
                            fv,
                        );
                    }
                    proj(
                        "attn_output",
                        &dec.attention_selected(cache, &q, key, value, tables, lengths, None),
                    )?
                }
                _ => {
                    let mut joined = Vec::new();
                    for s in ["attn_v", "attn_k", "attn_q"] {
                        joined.push(proj(s, &y)?)
                    }
                    let a = proj("ssm_alpha", &y)?;
                    let b = proj("ssm_beta", &y)?;
                    let z = proj("attn_gate", &y)?;
                    let conv = v("ssm_conv1d.weight");
                    let channels = conv.len() / l.taps;
                    let mut o = vec![0.; lengths.len() * l.inner];
                    let blank = || LayerState {
                        len: 0,
                        conv: vec![0.; channels * (l.taps - 1)],
                        rec: vec![0.; l.inner * l.kd],
                    };
                    dec.for_each_run(i, tables, lengths, &blank, |start, end, state| {
                        let mut mixed = vec![0.; channels];
                        for r in start..end {
                            let mut at = 0;
                            for part in &joined {
                                let stride = part.len() / lengths.len();
                                for &w in &part[r * stride..][..stride] {
                                    let past = &mut state.conv[at * (l.taps - 1)..][..l.taps - 1];
                                    let weights = &conv[at * l.taps..][..l.taps];
                                    mixed[at] = silu(
                                        past.iter().zip(weights).map(|(s, t)| s * t).sum::<f32>()
                                            + w * weights[l.taps - 1],
                                    );
                                    past.rotate_left(1);
                                    past[l.taps - 2] = w;
                                    at += 1;
                                }
                            }
                            let row = &mut o[r * l.inner..][..l.inner];
                            l.delta(
                                &mut state.rec,
                                &mut mixed,
                                &a[r * l.heads..],
                                &b[r * l.steps * l.heads..],
                                v("ssm_a"),
                                v("ssm_dt.bias"),
                                row,
                            );
                            for (w, g) in row.iter_mut().zip(&z[r * l.inner..]) {
                                *w *= silu(*g)
                            }
                            let group = l.inner / l.groups;
                            for (chunk, norm) in row
                                .chunks_mut(group)
                                .zip(v("ssm_norm.weight").chunks(group))
                            {
                                rms(chunk, norm, cfg.eps)
                            }
                        }
                    })?;
                    proj("ssm_out", &o)?
                }
            };
            for (j, (w, b)) in x.iter_mut().zip(out).enumerate() {
                *w += b * (1. + gate[j % h])
            }
            Ok(())
        };
        for i in 0..l.input {
            layer(i, &mut x, None)?
        }
        let input = x.clone();
        let mut cond = Vec::new();
        for k in 0..l.loops {
            let features = condition_features(
                l.cond,
                (k + 1) as f32 / l.loops as f32,
                l.loops.min(l.max) as f32 / l.max as f32,
            );
            let mut up = self.project("loop_cond_up", &features)?;
            up.iter_mut().for_each(|w| *w = silu(*w));
            cond = self.project("loop_cond_down", &up)?;
            let mut y = x.clone();
            add_scaled(&mut y, &input, 1.);
            let update = self.project("state_update", &y)?;
            if k > 0 {
                rms(&mut y, &self.vectors["loop_entry_norm.weight"], cfg.eps);
                let gamma = self.project("loop_entry_gamma", &cond)?;
                let beta = self.project("loop_entry_beta", &cond)?;
                let mix = if l.mix {
                    self.project("loop_input_mix", &cond)?
                } else {
                    vec![0.; h]
                };
                for (j, w) in y.iter_mut().enumerate() {
                    *w = *w * (1. + gamma[j % h]) + beta[j % h] + input[j] * mix[j % h]
                }
            }
            for i in 0..l.body {
                layer(l.input + k * l.body + i, &mut y, Some(&cond))?
            }
            let gate = self.project("loop_exit_gate", &cond)?;
            let alpha = &self.vectors["state_alpha.weight"];
            for (j, w) in x.iter_mut().enumerate() {
                let beta = sigmoid(update[j]) * crate::cpu_gdp::softplus(alpha[j % h]);
                let next = *w + beta * (y[j] - *w);
                *w += (next - *w) * (gate[j % h] + if k == 0 { 1. } else { 0. });
            }
        }
        for i in l.input + l.body * l.loops..l.order.len() {
            layer(i, &mut x, Some(&cond))?
        }
        Ok(x)
    }
}
impl Layout {
    #[allow(clippy::too_many_arguments)]
    fn delta(
        &self,
        state: &mut [f32],
        mixed: &mut [f32],
        alpha: &[f32],
        beta: &[f32],
        a: &[f32],
        dt: &[f32],
        out: &mut [f32],
    ) {
        let (kd, vd) = (self.kd, self.inner / self.heads);
        let (values, keys) = mixed.split_at_mut(self.steps * self.inner);
        for row in keys.chunks_exact_mut(kd) {
            crate::cpu_kda::normalise(row, 1.)
        }
        let (keys, q) = keys.split_at(self.steps * self.groups * kd);
        for (h, (s, o)) in state
            .chunks_exact_mut(kd * vd)
            .zip(out.chunks_exact_mut(vd))
            .enumerate()
        {
            let offset = h / (self.heads / self.groups) * kd;
            let decay = (crate::cpu_gdp::softplus(alpha[h] + dt[h]) * a[h]).exp();
            for t in 0..self.steps {
                let k = &keys[t * self.groups * kd + offset..][..kd];
                let v = &values[t * self.inner + h * vd..][..vd];
                let scalars = (
                    if t == 0 { decay } else { 1. },
                    sigmoid(beta[t * self.heads + h]),
                );
                // SAFETY: one exclusive kd by vd state and vd output, with matching contiguous inputs.
                unsafe {
                    crate::cpu_delta::step(
                        s.as_mut_ptr(),
                        (kd, vd),
                        (k, &q[offset..][..kd], v),
                        scalars,
                        o.as_mut_ptr(),
                    )
                };
            }
            for w in o {
                *w /= (kd as f32).sqrt()
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn tiny() -> Layout {
        Layout {
            order: vec![0, 1, 2, 1, 2, 3],
            pattern: b"M*-*".to_vec(),
            input: 1,
            body: 2,
            loops: 2,
            cond: 4,
            max: 2,
            rank: 0,
            mix: false,
            shared: false,
            heads: 2,
            groups: 1,
            kd: 1,
            inner: 2,
            taps: 2,
            steps: 2,
        }
    }
    #[test]
    fn only_body_attention_reuses_first_pass_slots() {
        let mut l = tiny();
        assert_eq!(l.cache(3), 3);
        l.shared = true;
        assert_eq!(l.cache(3), 1);
        assert_eq!(l.cache(5), 5);
    }
    #[test]
    fn progress_then_budget_each_cos_then_sin() {
        let v = condition_features(4, 0., 1.);
        assert_eq!(&v[..4], &[1., 1., 0., 0.]);
        for (x, y) in v[4..]
            .iter()
            .zip([100f32.cos(), 10f32.cos(), 100f32.sin(), 10f32.sin()])
        {
            assert!((x - y).abs() < 1e-5)
        }
    }
    #[test]
    fn grouped_heads_decay_once_and_read_after_last_step() {
        let mut state = [4., 8.];
        let mut out = [0.; 2];
        // With alpha=0 and A=-1 the first decay is 1/2. Each step interpolates halfway.
        tiny().delta(
            &mut state,
            &mut [2., 6., 8., 1., 1., 1., 1.],
            &[0.; 2],
            &[0.; 4],
            &[-1.; 2],
            &[0.; 2],
            &mut out,
        );
        for (x, y) in out.iter().zip([5., 3.]) {
            assert!((x - y).abs() < 1e-4, "{out:?}")
        }
    }
}

#[cfg(all(test, feature = "cuda"))]
#[test]
#[ignore = "requires an NVIDIA GPU"]
fn cuda_projection_matches_host_with_bias() {
    let w = Linear::from_parts(
        crate::compute::Tensor {
            shape: vec![1024, 32],
            data: vec![0.125; 1024 * 32],
        },
        32,
        1024,
        Some(vec![1.; 32]),
    )
    .unwrap();
    let matrices = HashMap::from([("state_update".to_owned(), w)]);
    let (backend, _) = open_accelerator_backend("cuda", 0).unwrap();
    let projections = Projections::new(backend, &matrices).unwrap();
    for rows in [1, 3] {
        let x = vec![0.25; rows * 1024];
        let y = projections
            .run(&projections.weights["state_update"], &x)
            .unwrap();
        assert_eq!(y, matrices["state_update"].forward(&x).unwrap());
    }
}
