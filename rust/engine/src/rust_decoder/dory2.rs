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
// Keep quantized projections on the device. A download completes the stream before
// the corresponding scratch buffers are reused.
struct Workspace {
    recurrent: Option<crate::backend::DeviceBuffer>,
    stream: Box<dyn crate::backend::Stream>,
    buffers: Option<(crate::backend::DeviceBuffer, crate::backend::DeviceBuffer)>,
}
struct Projections {
    kv: Option<crate::backend::DeviceKvCache>,
    kv_layers: HashMap<usize, usize>,
    adapter_gates: HashMap<usize, crate::backend::DeviceBuffer>,
    conv: HashMap<usize, crate::backend::DeviceBuffer>,
    weights: HashMap<String, crate::backend::DeviceWeight>,
    workspace: std::sync::Mutex<Workspace>,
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
            if w.cols < 1024 && !name.starts_with("blk.") {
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
        let stream = backend.create_stream().map_err(|e| e.to_string())?;
        Ok(Self {
            kv: None,
            kv_layers: HashMap::new(),
            conv: HashMap::new(),
            adapter_gates: HashMap::new(),
            weights,
            workspace: std::sync::Mutex::new(Workspace {
                stream,
                recurrent: None,
                buffers: None,
            }),
            backend,
        })
    }
    fn run(&self, w: &crate::backend::DeviceWeight, x: &[f32]) -> Result<Vec<f32>, String> {
        let mut workspace = self.workspace.lock().map_err(|_| "Dory stream poisoned")?;
        let Workspace {
            stream, buffers, ..
        } = &mut *workspace;
        let mut y = vec![0.; x.len() / w.cols * w.rows];
        let (nx, ny) = (std::mem::size_of_val(x), y.len() * 4);
        if buffers
            .as_ref()
            .is_none_or(|(i, o)| i.size < nx || o.size < ny)
        {
            let (ix, oy) = buffers
                .as_ref()
                .map_or((nx, ny), |(i, o)| (nx.max(i.size), ny.max(o.size)));
            let allocate = |n| self.backend.allocate_buffer(n).map_err(|e| e.to_string());
            *buffers = Some((allocate(ix)?, allocate(oy)?));
        }
        let (i, o) = buffers
            .as_ref()
            .ok_or("Dory projection workspace missing")?;
        let mut input = i.slice(0, nx).map_err(|e| e.to_string())?;
        let mut output = o.slice(0, ny).map_err(|e| e.to_string())?;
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
    conditions: Vec<HashMap<String, Vec<f32>>>,
}
// GGML CPU accumulates the rounded F32 squares in double precision.
// A small difference here can change the next Q8_K activation block.
fn rms_scale(x: &[f32], eps: f32) -> f32 {
    let ss = x.iter().map(|v| f64::from(v * v)).sum::<f64>();
    ((ss / x.len() as f64) as f32 + eps).sqrt().recip()
}
fn rms(x: &mut [f32], weight: &[f32], eps: f32) {
    for row in x.chunks_exact_mut(weight.len()) {
        let scale = rms_scale(row, eps);
        for (v, w) in row.iter_mut().zip(weight) {
            *v = *v * scale * w;
        }
    }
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
        // Loop features depend only on GGUF metadata. Project each vector
        // once per visit, not once per generated token.
        let mut conditions = Vec::new();
        for k in 0..l.loops {
            let features = condition_features(
                l.cond,
                (k + 1) as f32 / l.loops as f32,
                l.loops.min(l.max) as f32 / l.max as f32,
            );
            let mut up = matrices["loop_cond_up"].forward(&features)?;
            up.iter_mut().for_each(|x| *x = silu(*x));
            let c = matrices["loop_cond_down"].forward(&up)?;
            let mut values = HashMap::new();
            for name in [
                "loop_entry_gamma",
                "loop_entry_beta",
                "loop_input_mix",
                "loop_exit_gate",
            ] {
                if let Some(m) = matrices.get(name) {
                    values.insert(name.to_string(), m.forward(&c)?);
                }
            }
            let end = if k + 1 == l.loops {
                l.pattern.len()
            } else {
                l.input + l.body
            };
            for p in l.input..end {
                for suffix in ["loop_gamma", "loop_beta", "loop_gate", "loop_adapter_gate"] {
                    let name = format!("blk.{p}.{suffix}");
                    if let Some(m) = matrices.get(&name) {
                        values.insert(name, m.forward(&c)?);
                    }
                }
            }
            conditions.push(values);
        }
        Ok(Self {
            l,
            device: None,
            matrices,
            vectors,
            conditions,
        })
    }
    pub(super) fn attach(
        &mut self,
        backend: Arc<dyn crate::backend::Backend>,
        head: &Linear,
        cfg: &ModelConfig,
        blocks: usize,
        block_size: usize,
        kv_kind: i32,
    ) -> Result<(), String> {
        let mut device = Projections::new(backend, &self.matrices)?;
        let mut stream = device.backend.create_stream().map_err(|e| e.to_string())?;
        if self.l.kd <= 256 {
            for (p, &kind) in self.l.pattern.iter().enumerate() {
                if kind != b'M' {
                    continue;
                }
                let mut data = Vec::new();
                for s in [
                    "ssm_conv1d.weight",
                    "ssm_a",
                    "ssm_dt.bias",
                    "ssm_norm.weight",
                ] {
                    data.extend_from_slice(&self.vectors[&format!("blk.{p}.{s}")]);
                }
                let mut buf = device
                    .backend
                    .allocate_buffer(data.len() * 4)
                    .map_err(|e| e.to_string())?;
                stream
                    .upload(&mut buf, cast_f32_to_u8(&data))
                    .map_err(|e| e.to_string())?;
                device.conv.insert(p, buf);
            }
            // Compact virtual attention layers only. Repeated body passes may
            // share one cache, but the tail must always get separate slots.
            for (i, &p) in self.l.order.iter().enumerate() {
                if self.l.pattern[p] == b'*' {
                    let next = device.kv_layers.len();
                    device.kv_layers.entry(self.l.cache(i)).or_insert(next);
                }
            }
            if !device.kv_layers.is_empty() && matches!(kv_kind, 1 | 2) {
                device.kv = Some(
                    device
                        .backend
                        .allocate_kv_cache(
                            device.kv_layers.len(),
                            blocks,
                            block_size,
                            cfg.kv_heads,
                            cfg.head_dim,
                            cfg.value_dim,
                            kv_kind,
                        )
                        .map_err(|e| e.to_string())?,
                );
            }
            if self.l.rank > 0 {
                for (i, &p) in self.l.order.iter().enumerate().skip(self.l.input) {
                    if self.l.pattern[p] == b'*' && device.kv.is_none() {
                        continue;
                    }
                    let k = ((i - self.l.input) / self.l.body).min(self.l.loops - 1);
                    let gate = &self.conditions[k][&format!("blk.{p}.loop_adapter_gate")];
                    let mut buf = device
                        .backend
                        .allocate_buffer(gate.len() * 4)
                        .map_err(|e| e.to_string())?;
                    stream
                        .upload(&mut buf, cast_f32_to_u8(gate))
                        .map_err(|e| e.to_string())?;
                    device.adapter_gates.insert(i, buf);
                }
            }
            stream.synchronize().map_err(|e| e.to_string())?;
        }
        let (kind, raw) = head
            .packed_weights()
            .unwrap_or_else(|| (0, cast_f32_to_u8(&head.weight.data)));
        let output = device
            .backend
            .upload_linear_weight(
                "output_head",
                raw,
                crate::backend::QuantType::from_gguf_type_id(kind),
                head.rows,
                head.cols,
                head.bias.as_deref(),
            )
            .map_err(|e| e.to_string())?;
        device.weights.insert("output_head".into(), output);
        self.device = Some(device);
        Ok(())
    }
    pub(super) fn state_backend(&self) -> Option<&Arc<dyn crate::backend::Backend>> {
        self.device.as_ref().map(|d| &d.backend)
    }

    // Execute adapters and the entire mixer or feed-forward block together.
    // Only the normalized input and residual cross the device boundary.
    #[allow(clippy::too_many_arguments)]
    fn device_block(
        &self,
        dec: &RustDecoder,
        device: &Projections,
        plan: &[DeltaPlanRun],
        slots: &[usize],
        tables: &[i64],
        lengths: &[i64],
        ordinal: usize,
        i: usize,
        y: &[f32],
    ) -> Result<Vec<f32>, String> {
        let l = &self.l;
        let p = l.order[i];
        let rows = y.len() / dec.cfg.hidden;
        let width = l.steps * l.inner + (l.steps + 1) * l.groups * l.kd;
        let cols = width + (l.steps + 1) * l.heads + l.inner;
        let layer_bytes = (width * (l.taps - 1) + l.inner * l.kd) * 4;
        let recurrent = l.pattern[p] == b'M';
        let resets = if recurrent {
            dec.delta_claim(ordinal, plan)?
        } else {
            Vec::new()
        };
        let mut stream = dec
            .backend_stream
            .as_ref()
            .ok_or("no Dory stream")?
            .lock()
            .map_err(|_| "Dory stream poisoned")?;
        let mut workspace = device
            .workspace
            .lock()
            .map_err(|_| "Dory workspace poisoned")?;
        let cfg = &dec.cfg;
        let qbytes = rows * cfg.heads * cfg.head_dim * 4;
        let kbytes = rows * cfg.kv_heads * cfg.head_dim * 4;
        let spare = (cols + width + l.inner)
            .max(2 * dec.cfg.ff)
            .max(2 * (cfg.heads + cfg.kv_heads) * cfg.head_dim)
            .max(l.rank + dec.cfg.hidden);
        let size = (dec.cfg.hidden + spare) * rows * 4;
        let err = |e: crate::backend::BackendError| e.to_string();
        if workspace.recurrent.as_ref().is_none_or(|b| b.size < size) {
            workspace.recurrent = Some(device.backend.allocate_buffer(size).map_err(err)?);
        }
        let buf = workspace.recurrent.as_ref().ok_or("missing Dory scratch")?;
        let mut x = buf.slice(0, y.len() * 4).map_err(err)?;
        let weight = |s: &str| {
            device
                .weights
                .get(&format!("blk.{p}.{s}"))
                .ok_or_else(|| format!("missing Dory projection {s}"))
        };
        stream.upload(&mut x, cast_f32_to_u8(y)).map_err(err)?;
        let linear = |stream: &mut dyn crate::backend::Stream,
                      name: &str,
                      dst: &mut crate::backend::DeviceBuffer,
                      src: &crate::backend::DeviceBuffer| {
            let w = weight(name)?;
            stream
                .quantized_linear(dst, src, w, w.bias.as_ref())
                .map_err(err)
        };
        if let Some(gate) = device.adapter_gates.get(&i) {
            let mut a = buf.slice(x.size, rows * l.rank * 4).map_err(err)?;
            let mut b = buf.slice(x.size + a.size, x.size).map_err(err)?;
            linear(&mut **stream, "loop_adapter_down", &mut a, &x)?;
            stream
                .channel_scale(&mut a, gate, rows, l.rank)
                .map_err(err)?;
            linear(&mut **stream, "loop_adapter_up", &mut b, &a)?;
            stream.residual_add(&mut x, &b, 1.).map_err(err)?;
        }
        if l.pattern[p] == b'*' {
            let kv = device.kv.as_ref().ok_or("missing Dory KV")?;
            let cache = l.cache(i);
            let layer = device.kv_layers[&cache];
            let mut q = buf.slice(x.size, qbytes).map_err(err)?;
            let mut k = buf.slice(x.size + qbytes, kbytes).map_err(err)?;
            let mut v = buf.slice(x.size + qbytes + kbytes, kbytes).map_err(err)?;
            let mut out = buf
                .slice(x.size + qbytes + 2 * kbytes, qbytes)
                .map_err(err)?;
            linear(&mut **stream, "attn_q", &mut q, &x)?;
            linear(&mut **stream, "attn_k", &mut k, &x)?;
            linear(&mut **stream, "attn_v", &mut v, &x)?;
            stream
                .kv_cache_write(kv, layer, slots, &k, &v)
                .map_err(err)?;
            let params = crate::backend::AttentionParams {
                num_heads: cfg.heads,
                num_kv_heads: cfg.kv_heads,
                head_dim: cfg.head_dim,
                value_dim: cfg.value_dim,
                stride: dec.stride,
                block_size: dec.block_size,
                scale: cfg
                    .layer_attention_scale(cache)
                    .unwrap_or(1. / (cfg.head_dim as f32).sqrt()),
                softcap: cfg.attention_softcap,
                window: dec.layers[cache].window,
                chunk: dec.layers[cache].chunk,
                sinks: None,
                alibi_slopes: None,
                prefix_unresident: false,
            };
            stream
                .attention_paged(&mut out, &q, kv, tables, lengths, layer, &params)
                .map_err(err)?;
            linear(&mut **stream, "attn_output", &mut x, &out)?;
        } else if !recurrent {
            let mut a = buf.slice(x.size, rows * dec.cfg.ff * 4).map_err(err)?;
            let mut b = buf.slice(x.size + a.size, a.size).map_err(err)?;
            linear(&mut **stream, "ffn_up", &mut a, &x)?;
            stream.activation(&mut b, &a, 4).map_err(err)?;
            linear(&mut **stream, "ffn_down", &mut x, &b)?;
        } else {
            let input = buf.slice(x.size, rows * cols * 4).map_err(err)?;
            let mut mixed = buf
                .slice(x.size + input.size, rows * width * 4)
                .map_err(err)?;
            let mut out = buf
                .slice(x.size + input.size + mixed.size, rows * l.inner * 4)
                .map_err(err)?;
            let mut off = 0;
            for s in [
                "attn_v",
                "attn_k",
                "attn_q",
                "ssm_alpha",
                "ssm_beta",
                "attn_gate",
            ] {
                let w = weight(s)?;
                let mut dst = input.slice(off, rows * w.rows * 4).map_err(err)?;
                stream
                    .quantized_linear(&mut dst, &x, w, w.bias.as_ref())
                    .map_err(err)?;
                off += dst.size;
            }
            for (run, reset) in plan.iter().zip(resets) {
                let mut state = run
                    .buf
                    .slice(ordinal * layer_bytes, layer_bytes)
                    .map_err(err)?;
                stream
                    .dory_run(
                        [rows, l.heads, l.groups, l.kd, l.inner, l.steps, l.taps],
                        dec.cfg.eps,
                        &input,
                        &device.conv[&p],
                        &mut state,
                        &mut mixed,
                        &mut out,
                        run.start..run.start + run.n,
                        reset,
                    )
                    .map_err(err)?;
            }
            let w = weight("ssm_out")?;
            stream
                .quantized_linear(&mut x, &out, w, w.bias.as_ref())
                .map_err(err)?;
        }
        let mut result = vec![0.; y.len()];
        stream
            .download(cast_f32_to_u8_mut(&mut result), &x)
            .map_err(err)?;
        Ok(result)
    }
    pub(super) fn logits(&self, x: &[f32]) -> Result<Vec<f32>, String> {
        self.project("output_head", x)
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
        let gpu = self.device.as_ref().filter(|d| !d.conv.is_empty());
        let device_attention = gpu.is_some_and(|d| d.kv.is_some());
        let mut slots = Vec::new();
        let visible = dec
            .row_visible_lengths()
            .map(|v| v.into_iter().map(|n| n as i64).collect::<Vec<_>>());
        if device_attention {
            if dec.tree_mask.is_some() {
                return Err("Dory CUDA attention does not support tree masks".into());
            }
            for (r, &pos) in positions.iter().enumerate() {
                let block = tables[r * dec.stride + pos / dec.block_size] as usize;
                slots.push(block * dec.block_size + pos % dec.block_size);
            }
        }
        let mut ordinal = 0;
        let plan = if gpu.is_some() {
            let count = l.order.iter().filter(|&&p| l.pattern[p] == b'M').count();
            let width = l.steps * l.inner + (l.steps + 1) * l.groups * l.kd;
            dec.state_plan(
                count,
                (width * (l.taps - 1) + l.inner * l.kd) * 4,
                tables,
                lengths,
            )?
        } else {
            Vec::new()
        };
        let mut layer = |i: usize,
                         x: &mut Vec<f32>,
                         cond: Option<&HashMap<String, Vec<f32>>>|
         -> Result<(), String> {
            let p = l.order[i];
            let name = |s: &str| format!("blk.{p}.{s}");
            let proj = |s: &str, x: &[f32]| self.project(&name(s), x);
            let v = |s: &str| self.vectors[&name(s)].as_slice();
            let mut y = x.clone();
            rms(&mut y, v("attn_norm.weight"), cfg.eps);
            let mut gate = None;
            if let Some(c) = cond {
                let gamma = c[&name("loop_gamma")].as_slice();
                let beta = c[&name("loop_beta")].as_slice();
                gate = Some(c[&name("loop_gate")].as_slice());
                for (j, w) in y.iter_mut().enumerate() {
                    *w = *w * (1. + gamma[j % h]) + beta[j % h]
                }
                if l.rank > 0 && (gpu.is_none() || (l.pattern[p] == b'*' && !device_attention)) {
                    let mut a = proj("loop_adapter_down", &y)?;
                    let g = c[&name("loop_adapter_gate")].as_slice();
                    for (w, b) in a.iter_mut().zip(g.iter().cycle()) {
                        *w *= b
                    }
                    add_scaled(&mut y, &proj("loop_adapter_up", &a)?, 1.);
                }
            }
            let out = match (l.pattern[p], gpu) {
                (kind, Some(device)) if kind != b'*' || device_attention => {
                    let result = self.device_block(
                        dec,
                        device,
                        &plan,
                        &slots,
                        tables,
                        visible.as_deref().unwrap_or(lengths),
                        ordinal,
                        i,
                        &y,
                    )?;
                    ordinal += usize::from(kind == b'M');
                    result
                }
                (b'-', _) => {
                    let mut z = proj("ffn_up", &y)?;
                    for w in &mut z {
                        *w = w.max(0.).powi(2)
                    }
                    proj("ffn_down", &z)?
                }
                (b'*', _) => {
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
                    let tiled =
                        if gpu.is_some() && matches!(dec.kv_kind, 1 | 2) && dec.tree_mask.is_none()
                        {
                            let owner = crate::kv_geometry::KvPoolLayout::owner(cfg, cache);
                            let k0 = dec.key_region(cache).0;
                            let v0 = dec.value_region(cache).0;
                            let kc = crate::cpu_attention::Cache {
                                data: &key[k0..][..dec.kvl.key_words[owner]],
                                slots: dec.pool_blocks * dec.block_size,
                                kv_heads: cfg.kv_heads,
                                dim: cfg.head_dim,
                                q8: dec.kv_kind == 2,
                            };
                            let vc = crate::cpu_attention::Cache {
                                data: &value[v0..][..dec.kvl.value_words[owner]],
                                ..kc
                            };
                            let visible = dec.row_visible_lengths();
                            crate::cpu_attention::attention_with(
                                &q,
                                kc,
                                vc,
                                tables,
                                lengths,
                                cfg.heads,
                                dec.block_size,
                                dec.stride,
                                &crate::cpu_attention::Options {
                                    scale: cfg.layer_attention_scale(cache),
                                    window: dec.layers[cache].window,
                                    visible: visible.as_deref(),
                                },
                            )
                        } else {
                            None
                        };
                    let attention = tiled.unwrap_or_else(|| {
                        dec.attention_selected(cache, &q, key, value, tables, lengths, None)
                    });
                    proj("attn_output", &attention)?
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
                *w += b * (1. + gate.map_or(0., |g| g[j % h]))
            }
            Ok(())
        };
        for i in 0..l.input {
            layer(i, &mut x, None)?
        }
        let input = x.clone();
        for (k, cond) in self.conditions.iter().enumerate() {
            let mut y = x.clone();
            add_scaled(&mut y, &input, 1.);
            let update = self.project("state_update", &y)?;
            if k > 0 {
                rms(&mut y, &self.vectors["loop_entry_norm.weight"], cfg.eps);
                let gamma = &cond["loop_entry_gamma"];
                let beta = &cond["loop_entry_beta"];
                let mix = if l.mix {
                    &cond["loop_input_mix"]
                } else {
                    &vec![0.; h]
                };
                for (j, w) in y.iter_mut().enumerate() {
                    *w = *w * (1. + gamma[j % h]) + beta[j % h] + input[j] * mix[j % h]
                }
            }
            for i in 0..l.body {
                layer(l.input + k * l.body + i, &mut y, Some(cond))?
            }
            let gate = &cond["loop_exit_gate"];
            let alpha = &self.vectors["state_alpha.weight"];
            for (j, w) in x.iter_mut().enumerate() {
                let beta = sigmoid(update[j]) * crate::cpu_gdp::softplus(alpha[j % h]);
                let next = *w + beta * (y[j] - *w);
                *w += (next - *w) * (gate[j % h] + if k == 0 { 1. } else { 0. });
            }
        }
        for i in l.input + l.body * l.loops..l.order.len() {
            layer(i, &mut x, self.conditions.last())?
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
            let scale = rms_scale(row, 1e-6 / kd as f32);
            for v in row {
                *v = *v * scale * (kd as f32).sqrt().recip();
            }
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
    for rows in [1, 3, 1] {
        let x = vec![0.25; rows * 1024];
        let y = projections
            .run(&projections.weights["state_update"], &x)
            .unwrap();
        assert_eq!(y, matrices["state_update"].forward(&x).unwrap());
    }
}

// Synthetic GGUF and reference IDs from Frarebear/fLLM PR #2 (4d7f3326).
#[cfg(test)]
mod parity {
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
        let add = |tensors: &mut Vec<(String, Vec<u64>, Vec<u8>)>,
                   name: String,
                   dims: Vec<u64>,
                   n: usize,
                   rng: &mut Rng| {
            tensors.push(tensor(&name, &dims, &rng.vec(n)));
        };
        tensors.push(tensor(
            "token_embd.weight",
            &[hidden as u64, vocab as u64],
            &rng.vec(hidden * vocab),
        ));
        tensors.push(tensor(
            "output.weight",
            &[hidden as u64, vocab as u64],
            &rng.vec(hidden * vocab),
        ));
        tensors.push(tensor(
            "output_norm.weight",
            &[hidden as u64],
            &vec![1.0; hidden],
        ));
        add(
            &mut tensors,
            "loop_cond_up.weight".into(),
            vec![(2 * cond) as u64, cond as u64],
            2 * cond * cond,
            &mut rng,
        );
        tensors.push(tensor("loop_cond_up.bias", &[cond as u64], &rng.vec(cond)));
        add(
            &mut tensors,
            "loop_cond_down.weight".into(),
            vec![cond as u64, cond as u64],
            cond * cond,
            &mut rng,
        );
        tensors.push(tensor(
            "loop_cond_down.bias",
            &[cond as u64],
            &rng.vec(cond),
        ));
        tensors.push(tensor(
            "loop_entry_norm.weight",
            &[hidden as u64],
            &vec![1.0; hidden],
        ));
        for name in [
            "loop_entry_gamma",
            "loop_entry_beta",
            "loop_exit_gate",
            "loop_input_mix",
        ] {
            add(
                &mut tensors,
                format!("{name}.weight"),
                vec![cond as u64, hidden as u64],
                cond * hidden,
                &mut rng,
            );
            tensors.push(tensor(
                &format!("{name}.bias"),
                &[hidden as u64],
                &rng.vec(hidden),
            ));
        }
        add(
            &mut tensors,
            "state_update.weight".into(),
            vec![hidden as u64, hidden as u64],
            hidden * hidden,
            &mut rng,
        );
        tensors.push(tensor(
            "state_update.bias",
            &[hidden as u64],
            &rng.vec(hidden),
        ));
        tensors.push(tensor(
            "state_alpha.weight",
            &[hidden as u64],
            &rng.vec(hidden),
        ));
        let kd = hk * sk;
        let vd = hv * sv;
        let cd = m * vd + (m + 1) * kd;
        for (p, kind) in pattern.chars().enumerate() {
            let b = format!("blk.{p}");
            tensors.push(tensor(
                &format!("{b}.attn_norm.weight"),
                &[hidden as u64],
                &vec![1.0; hidden],
            ));
            if p >= n_input {
                for name in ["loop_gamma", "loop_beta", "loop_gate"] {
                    add(
                        &mut tensors,
                        format!("{b}.{name}.weight"),
                        vec![cond as u64, hidden as u64],
                        cond * hidden,
                        &mut rng,
                    );
                    tensors.push(tensor(
                        &format!("{b}.{name}.bias"),
                        &[hidden as u64],
                        &rng.vec(hidden),
                    ));
                }
                add(
                    &mut tensors,
                    format!("{b}.loop_adapter_gate.weight"),
                    vec![cond as u64, rank as u64],
                    cond * rank,
                    &mut rng,
                );
                tensors.push(tensor(
                    &format!("{b}.loop_adapter_gate.bias"),
                    &[rank as u64],
                    &rng.vec(rank),
                ));
                add(
                    &mut tensors,
                    format!("{b}.loop_adapter_up.weight"),
                    vec![rank as u64, hidden as u64],
                    rank * hidden,
                    &mut rng,
                );
                add(
                    &mut tensors,
                    format!("{b}.loop_adapter_down.weight"),
                    vec![hidden as u64, rank as u64],
                    hidden * rank,
                    &mut rng,
                );
            }
            match kind {
                'M' => {
                    add(
                        &mut tensors,
                        format!("{b}.attn_q.weight"),
                        vec![hidden as u64, kd as u64],
                        hidden * kd,
                        &mut rng,
                    );
                    add(
                        &mut tensors,
                        format!("{b}.attn_k.weight"),
                        vec![hidden as u64, (m * kd) as u64],
                        hidden * m * kd,
                        &mut rng,
                    );
                    add(
                        &mut tensors,
                        format!("{b}.attn_v.weight"),
                        vec![hidden as u64, (m * vd) as u64],
                        hidden * m * vd,
                        &mut rng,
                    );
                    add(
                        &mut tensors,
                        format!("{b}.attn_gate.weight"),
                        vec![hidden as u64, vd as u64],
                        hidden * vd,
                        &mut rng,
                    );
                    add(
                        &mut tensors,
                        format!("{b}.ssm_alpha.weight"),
                        vec![hidden as u64, hv as u64],
                        hidden * hv,
                        &mut rng,
                    );
                    add(
                        &mut tensors,
                        format!("{b}.ssm_beta.weight"),
                        vec![hidden as u64, (m * hv) as u64],
                        hidden * m * hv,
                        &mut rng,
                    );
                    tensors.push(tensor(&format!("{b}.ssm_a"), &[hv as u64], &vec![-0.5; hv]));
                    tensors.push(tensor(
                        &format!("{b}.ssm_dt.bias"),
                        &[hv as u64],
                        &rng.vec(hv),
                    ));
                    tensors.push(tensor(
                        &format!("{b}.ssm_conv1d.weight"),
                        &[4, cd as u64],
                        &rng.vec(4 * cd),
                    ));
                    tensors.push(tensor(
                        &format!("{b}.ssm_norm.weight"),
                        &[vd as u64],
                        &vec![1.0; vd],
                    ));
                    add(
                        &mut tensors,
                        format!("{b}.ssm_out.weight"),
                        vec![vd as u64, hidden as u64],
                        vd * hidden,
                        &mut rng,
                    );
                }
                '*' => {
                    add(
                        &mut tensors,
                        format!("{b}.attn_q.weight"),
                        vec![hidden as u64, (heads * hd) as u64],
                        hidden * heads * hd,
                        &mut rng,
                    );
                    add(
                        &mut tensors,
                        format!("{b}.attn_k.weight"),
                        vec![hidden as u64, (kv * hd) as u64],
                        hidden * kv * hd,
                        &mut rng,
                    );
                    add(
                        &mut tensors,
                        format!("{b}.attn_v.weight"),
                        vec![hidden as u64, (kv * hd) as u64],
                        hidden * kv * hd,
                        &mut rng,
                    );
                    add(
                        &mut tensors,
                        format!("{b}.attn_output.weight"),
                        vec![(heads * hd) as u64, hidden as u64],
                        heads * hd * hidden,
                        &mut rng,
                    );
                }
                '-' => {
                    add(
                        &mut tensors,
                        format!("{b}.ffn_up.weight"),
                        vec![hidden as u64, ff as u64],
                        hidden * ff,
                        &mut rng,
                    );
                    add(
                        &mut tensors,
                        format!("{b}.ffn_down.weight"),
                        vec![ff as u64, hidden as u64],
                        ff * hidden,
                        &mut rng,
                    );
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

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires CUDA"]
    fn cuda_dory2_recurrence_matches_llama_and_resets() {
        let dir = std::env::temp_dir().join(format!("fllm-dory2-gpu-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.gguf");
        write_tiny(&path);
        let model = GgufModel::load(path.to_str().unwrap(), 64, 2, 1).unwrap();
        let dec = RustDecoder::load(&model, "cuda:0").unwrap();
        assert!(!dec
            .dory
            .as_ref()
            .unwrap()
            .device
            .as_ref()
            .unwrap()
            .conv
            .is_empty());
        let model_weights = dec.dory.as_ref().unwrap();
        assert!(model_weights.device.as_ref().unwrap().kv.is_some());
        let gates = &model_weights.device.as_ref().unwrap().adapter_gates;
        for (i, &p) in model_weights.l.order.iter().enumerate() {
            assert_eq!(gates.contains_key(&i), p >= model_weights.l.input);
        }
        for _ in 0..2 {
            let generated =
                crate::tiny_models::decode(&dec, &model, &[1, 229, 153, 132, 68], 6, None).unwrap();
            assert_eq!(generated.tokens, vec![252, 155, 150, 18, 237, 22]);
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn dory2_tiny_forward_is_finite_and_deterministic() {
        let dir = std::env::temp_dir().join(format!("fllm-dory2-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("dory2.gguf");
        write_tiny(&path);
        let gguf = GgufModel::load(path.to_str().unwrap(), 64, 2, 1).unwrap();
        assert_eq!(gguf.config().arch, "dory2");
        let dec = RustDecoder::load(&gguf, "cpu").unwrap();
        let ids = [1i64, 2, 3];
        let lengths = [1i64, 2, 3];
        let stride = dec.stride;
        let tables = vec![0i64; 3 * stride];
        let mut key = vec![0u16; dec.kvl.key_total.max(1)];
        let mut value = vec![0u16; dec.kvl.value_total.max(1)];
        let a = dec
            .forward(&ids, &lengths, &tables, &mut key, &mut value, &[2], false)
            .unwrap();
        let b = {
            let dec = RustDecoder::load(&gguf, "cpu").unwrap();
            let mut key = vec![0u16; dec.kvl.key_total.max(1)];
            let mut value = vec![0u16; dec.kvl.value_total.max(1)];
            dec.forward(&ids, &lengths, &tables, &mut key, &mut value, &[2], false)
                .unwrap()
        };
        assert_eq!(a.len(), gguf.config().vocab);
        assert!(
            a.iter().all(|v| v.is_finite()),
            "dory2 logits must be finite"
        );
        assert_eq!(a, b);

        // Greedy ids from llama.cpp on this same file (prompt "A" -> tokens 1,229,153,132,68).
        let prompt = [1i64, 229, 153, 132, 68];
        let generated = crate::tiny_models::decode(&dec, &gguf, &prompt, 6, None)
            .unwrap()
            .tokens;
        assert_eq!(
            generated,
            vec![252, 155, 150, 18, 237, 22],
            "dory2 greedy tokens differ from llama.cpp"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
