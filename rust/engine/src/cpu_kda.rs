//! Kimi Delta Attention (KDA) for a run of consecutive tokens of one sequence: the gated delta rule of `cpu_delta` with a
//! decay per key channel instead of one per head (Kimi-Linear, Ling 3.0, Kimi K3 and the linear layers of GLM-5.3).
//!
//! For every head with state `S` (`k_dim x v_dim`), after the short convolution and the L2 normalisation of `q` and `k`
//! (`x / sqrt(sum x^2 + 1e-6)`, `q` additionally scaled by `1/sqrt(k_dim)`):
//!
//! ```text
//! S[i][:] *= exp(g[i])                      per key channel i, g <= 0
//! delta   = beta * (v - S^T k)
//! S      += k (x) delta
//! o       = S^T q
//! ```
//!
//! followed by `rms_norm(o) * weight * sigmoid(out_gate)` per head. The log decay is
//! `g = -exp(A_log) * softplus(f + dt_bias)` (Kimi) or `lower_bound * sigmoid(exp(A_log) * (f + dt_bias))` (GLM-5, "safe
//! gate"). Reference: `fla.ops.kda.naive_recurrent_kda`, `transformers` `KimiLinearDeltaAttention`; the vectors in
//! `testdata/kda_reference.json` come from fla (see `scripts/gen_kda_reference.py`).
//!
//! The recurrence is evaluated token by token. The chunked form of the kernels is an exact reformulation of it (the reference
//! generator checks the two against each other), and on the CPU the sequential form costs about `4 * k_dim * v_dim` flops per
//! head and token, small next to the projections of the layer as long as the heads run in parallel.
#![allow(clippy::needless_range_loop)]

/// Static shape and weights of a KDA layer.
pub(crate) struct Layer<'a> {
    pub heads: usize,
    pub k_dim: usize,
    pub v_dim: usize,
    pub conv_kernel: usize,
    /// Epsilon of the output RMS norm.
    pub eps: f32,
    /// GLM-5 style bounded gate (`None`: Kimi's softplus gate).
    pub lower_bound: Option<f32>,
    /// `conv_dim x kernel`, rows ordered q, k, v.
    pub conv: &'a [f32],
    /// `heads * k_dim`
    pub dt_bias: &'a [f32],
    /// `exp(A_log)` per head.
    pub rate: &'a [f32],
    /// Output norm weight, `v_dim`.
    pub norm: &'a [f32],
}

impl Layer<'_> {
    pub(crate) fn conv_dim(&self) -> usize {
        2 * self.heads * self.k_dim + self.heads * self.v_dim
    }
}

/// Output pointer the head tasks write to at disjoint offsets.
#[derive(Clone, Copy)]
pub(crate) struct Shared(pub(crate) *mut f32);
// SAFETY: every task writes only the state, history and output lanes of its own head.
unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}
impl Shared {
    /// # Safety
    /// `at + len` is in range and no other task uses these values.
    #[allow(clippy::mut_from_ref)]
    pub(crate) unsafe fn slice(&self, at: usize, len: usize) -> &mut [f32] {
        std::slice::from_raw_parts_mut(self.0.add(at), len)
    }
}

/// One projection of the q, k, v group: value `c` of token `t` is `data[t * stride + offset + c]`.
#[derive(Clone, Copy)]
pub(crate) struct Part<'a> {
    pub data: &'a [f32],
    pub stride: usize,
    pub offset: usize,
}

/// Tokens a head takes through all of its steps before it goes on: the intermediate rows stay in the second-level cache.
pub(crate) const TOKENS: usize = 64;

/// Causal depthwise convolution with SiLU over `n` tokens for some channels, which are the columns `column..` of `input`. `weights` is
/// `width x kernel`. `history` holds the last `kernel - 1` inputs per channel, oldest first, and is updated. `out` is
/// `n x width`, `taps` scratch.
#[allow(clippy::too_many_arguments)]
pub(crate) fn convolve(weights: &[f32], ksz: usize, history: &mut [f32], input: Part<'_>, column: usize, n: usize, out: &mut [f32], taps: &mut Vec<f32>) {
    let hist = ksz - 1;
    let width = history.len() / hist;
    assert_eq!(weights.len(), width * ksz);
    // weights and the past, turned to `[tap][channel]` so that a tap is one pass over a row
    taps.resize((ksz + hist) * width, 0.0);
    let (turned, past) = taps.split_at_mut(ksz * width);
    for (c, w) in weights.chunks_exact(ksz).enumerate() {
        for (k, &w) in w.iter().enumerate() {
            turned[k * width + c] = w;
        }
    }
    for (c, h) in history.chunks_exact(hist).enumerate() {
        for (k, &h) in h.iter().enumerate() {
            past[k * width + c] = h;
        }
    }
    let row_of = |t: usize| &input.data[t * input.stride + input.offset + column..][..width];
    // input `i` of the channels: the past followed by the new tokens
    let at = |i: usize| if i < hist { &past[i * width..(i + 1) * width] } else { row_of(i - hist) };
    for (t, row) in out.chunks_exact_mut(width).enumerate().take(n) {
        row.fill(0.0);
        for (k, w) in turned.chunks_exact(width).enumerate() {
            for ((y, &w), &x) in row.iter_mut().zip(w).zip(at(t + k)) {
                *y += w * x;
            }
        }
        silu(row);
    }
    for (c, h) in history.chunks_exact_mut(hist).enumerate() {
        for (k, h) in h.iter_mut().enumerate() {
            *h = at(n + k)[c];
        }
    }
}

/// `x * sigmoid(x)` for every value.
pub(crate) fn silu(row: &mut [f32]) {
    let mut gate = [0.0f32; 64];
    for part in row.chunks_mut(64) {
        let gate = &mut gate[..part.len()];
        gate.copy_from_slice(part);
        crate::cpu_elementwise::sigmoid(gate);
        for (x, g) in part.iter_mut().zip(gate) {
            *x *= *g;
        }
    }
}

/// One token of one head: the state `s` (`k_dim x v_dim`) decays per key channel, takes the delta-rule update and is read out.
/// `k` and `q` are the normalised key and query, `decay` the factors `exp(g)`.
fn token(s: &mut [f32], (k, q, decay): (&[f32], &[f32], &[f32]), v: &[f32], strength: f32, out: &mut [f32]) {
    let (k_dim, v_dim) = (k.len(), v.len());
    assert!(s.len() == k_dim * v_dim && q.len() == k_dim && decay.len() == k_dim && out.len() == v_dim);
    #[cfg(target_arch = "x86_64")]
    if v_dim.is_multiple_of(32) && crate::cpu_kernels::isa() != "scalar" {
        // SAFETY: `isa()` confirmed AVX2 and FMA, the lengths were checked above.
        unsafe { token_avx2(s, (k, q, decay), v, strength, out) };
        return;
    }
    out.fill(0.0);
    for ((row, &k), &decay) in s.chunks_exact_mut(v_dim).zip(k).zip(decay) {
        for (m, x) in out.iter_mut().zip(row) {
            *x *= decay;
            *m += *x * k;
        }
    }
    let delta: Vec<f32> = v.iter().zip(out.iter()).map(|(v, m)| (v - m) * strength).collect();
    out.fill(0.0);
    for ((row, &k), &q) in s.chunks_exact_mut(v_dim).zip(k).zip(q) {
        for ((x, d), r) in row.iter_mut().zip(&delta).zip(out.iter_mut()) {
            *x += k * d;
            *r += *x * q;
        }
    }
}

/// [`token`] for 32 columns at a time: the sums stay in registers and the second pass finds the block in the first-level cache.
///
/// # Safety
/// AVX2 and FMA; the lengths fit together as [`token`] checks and `v.len()` is a multiple of 32.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn token_avx2(s: &mut [f32], (k, q, decay): (&[f32], &[f32], &[f32]), v: &[f32], strength: f32, out: &mut [f32]) {
    use std::arch::x86_64::*;
    let v_dim = v.len();
    let strength = _mm256_set1_ps(strength);
    for c in (0..v_dim).step_by(32) {
        let base = s.as_mut_ptr().add(c);
        let mut sum = [_mm256_setzero_ps(); 4];
        for (i, (&k, &decay)) in k.iter().zip(decay).enumerate() {
            let (k, decay, row) = (_mm256_set1_ps(k), _mm256_set1_ps(decay), base.add(i * v_dim));
            for (j, m) in sum.iter_mut().enumerate() {
                let x = _mm256_mul_ps(_mm256_loadu_ps(row.add(8 * j)), decay);
                _mm256_storeu_ps(row.add(8 * j), x);
                *m = _mm256_fmadd_ps(x, k, *m);
            }
        }
        let delta: [__m256; 4] = std::array::from_fn(|j| _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(v.as_ptr().add(c + 8 * j)), sum[j]), strength));
        let mut sum = [_mm256_setzero_ps(); 4];
        for (i, (&k, &q)) in k.iter().zip(q).enumerate() {
            let (k, q, row) = (_mm256_set1_ps(k), _mm256_set1_ps(q), base.add(i * v_dim));
            for (j, r) in sum.iter_mut().enumerate() {
                let x = _mm256_fmadd_ps(k, delta[j], _mm256_loadu_ps(row.add(8 * j)));
                _mm256_storeu_ps(row.add(8 * j), x);
                *r = _mm256_fmadd_ps(x, q, *r);
            }
        }
        for (j, r) in sum.into_iter().enumerate() {
            _mm256_storeu_ps(out.as_mut_ptr().add(c + 8 * j), r);
        }
    }
}

/// `x * scale / sqrt(sum x^2 + 1e-6)`
pub(crate) fn normalise(x: &mut [f32], scale: f32) {
    let factor = (x.iter().map(|a| a * a).sum::<f32>() + 1e-6).sqrt().recip() * scale;
    x.iter_mut().for_each(|x| *x *= factor);
}

/// Runs `n` consecutive tokens. `qkv` are the q, k and v projections, `forget` is `n x (heads * k_dim)`
/// (the forget-gate projection before `dt_bias`), `beta` `n x heads` (before the sigmoid), `out_gate` `n x (heads * v_dim)`
/// (the output-gate projection). `out` (`n x (heads * v_dim)`) receives the normalised, gated head outputs. `history` is
/// `conv_dim x (kernel - 1)`, oldest first, `rec` the state `heads x k_dim x v_dim`; both are updated.
///
/// One task per head does everything from the convolution to the gated output, so a token costs one dispatch per layer. A token gets the
/// same bits however the tokens are split into runs.
pub(crate) fn run_parts(
    l: &Layer<'_>,
    history: &mut [f32],
    rec: &mut [f32],
    (qkv, forget, beta, out_gate): ([Part<'_>; 3], &[f32], &[f32], &[f32]),
    out: &mut [f32],
    n: usize,
) {
    let (heads, hk, hv) = (l.heads, l.k_dim, l.v_dim);
    let (key_dim, value_dim) = (heads * hk, heads * hv);
    assert!(l.conv_kernel >= 2, "the KDA convolution needs a kernel of at least two taps");
    let hist = l.conv_kernel - 1;
    assert_eq!(history.len(), l.conv_dim() * hist);
    assert_eq!(rec.len(), key_dim * hv);
    assert!(out.len() >= n * value_dim && forget.len() >= n * key_dim && beta.len() >= n * heads && out_gate.len() >= n * value_dim);
    let (past, state, sink) = (Shared(history.as_mut_ptr()), Shared(rec.as_mut_ptr()), Shared(out.as_mut_ptr()));
    let query_scale = (hk as f32).powf(-0.5);
    crate::cpu_spin::for_each(heads, |h| {
        let mut taps = Vec::new();
        let block = n.min(TOKENS);
        let (mut q, mut k, mut v) = (vec![0.0f32; block * hk], vec![0.0f32; block * hk], vec![0.0f32; block * hv]);
        let (mut decay, mut gate) = (vec![0.0f32; hk], vec![0.0f32; hv]);
        // SAFETY: the state of head `h` belongs to this task.
        let s = unsafe { state.slice(h * hk * hv, hk * hv) };
        for from in (0..n).step_by(TOKENS) {
            let count = (n - from).min(TOKENS);
            for (part, (rows, width, first)) in qkv.iter().zip([(&mut q, hk, 0), (&mut k, hk, key_dim), (&mut v, hv, 2 * key_dim)]) {
                let part = Part { offset: part.offset + from * part.stride, ..*part };
                // SAFETY: the history of the channels of head `h` belongs to this task.
                let past = unsafe { past.slice((first + h * width) * hist, width * hist) };
                let weights = &l.conv[(first + h * width) * l.conv_kernel..][..width * l.conv_kernel];
                convolve(weights, l.conv_kernel, past, part, h * width, count, rows, &mut taps);
            }
            for t in 0..count {
                let at = from + t;
                let (q, k) = (&mut q[t * hk..(t + 1) * hk], &mut k[t * hk..(t + 1) * hk]);
                normalise(q, query_scale);
                normalise(k, 1.0);
                // log decay g <= 0, then exp(g)
                let raw = forget[at * key_dim + h * hk..][..hk].iter().zip(&l.dt_bias[h * hk..]).map(|(f, b)| f + b);
                match l.lower_bound {
                    Some(bound) => {
                        decay.iter_mut().zip(raw).for_each(|(d, raw)| *d = l.rate[h] * raw);
                        crate::cpu_elementwise::sigmoid(&mut decay);
                        decay.iter_mut().for_each(|d| *d *= bound);
                    }
                    None => decay.iter_mut().zip(raw).for_each(|(d, raw)| *d = -l.rate[h] * if raw > 20.0 { raw } else { raw.exp().ln_1p() }),
                }
                crate::cpu_elementwise::exp_shifted(&mut decay, 0.0);
                let strength = 1.0 / (1.0 + (-beta[at * heads + h]).exp());
                // SAFETY: these output lanes belong to head `h`.
                let o = unsafe { sink.slice(at * value_dim + h * hv, hv) };
                token(s, (k, q, &decay), &v[t * hv..(t + 1) * hv], strength, o);
                // rms_norm(o) * weight * sigmoid(gate)
                let inv = (o.iter().map(|x| x * x).sum::<f32>() / hv as f32 + l.eps).sqrt().recip();
                gate.copy_from_slice(&out_gate[at * value_dim + h * hv..][..hv]);
                crate::cpu_elementwise::sigmoid(&mut gate);
                for ((x, w), g) in o.iter_mut().zip(l.norm).zip(&gate) {
                    *x *= inv * w * g;
                }
            }
        }
    });
}

/// [`run_parts`] with the three projections side by side (`n x conv_dim`).
pub(crate) fn run(
    l: &Layer<'_>,
    history: &mut [f32],
    rec: &mut [f32],
    (qkv, forget, beta, out_gate): (&[f32], &[f32], &[f32], &[f32]),
    out: &mut [f32],
    n: usize,
) {
    let (stride, key_dim) = (l.conv_dim(), l.heads * l.k_dim);
    let part = |offset: usize| Part { data: qkv, stride, offset };
    run_parts(l, history, rec, ([part(0), part(key_dim), part(2 * key_dim)], forget, beta, out_gate), out, n);
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    /// The recurrence on already convolved inputs in the layout of the reference vectors: `q`, `k`, `g` are `n x (heads * k_dim)`, `v` is
    /// `n x (heads * v_dim)`, `beta` the write strength `n x heads`.
    #[allow(clippy::type_complexity)]
    fn recurrence((heads, hk, hv): (usize, usize, usize), (q, k, v, g, beta): (&[f32], &[f32], &[f32], &[f32], &[f32]), state: &mut [f32], out: &mut [f32], n: usize) {
        for t in 0..n {
            for h in 0..heads {
                let key = |x: &[f32]| x[(t * heads + h) * hk..][..hk].to_vec();
                let (mut q, mut k, mut decay) = (key(q), key(k), key(g));
                normalise(&mut q, (hk as f32).powf(-0.5));
                normalise(&mut k, 1.0);
                decay.iter_mut().for_each(|g| *g = g.exp());
                let at = (t * heads + h) * hv;
                token(&mut state[h * hk * hv..(h + 1) * hk * hv], (&k, &q, &decay), &v[at..at + hv], beta[t * heads + h], &mut out[at..at + hv]);
            }
        }
    }

    fn floats(doc: &Value, key: &str) -> Vec<f32> {
        doc[key].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect()
    }

    fn close(got: &[f32], want: &[f32], what: &str) {
        assert_eq!(got.len(), want.len(), "{what}: length");
        let (mut worst, mut at) = (0f32, 0);
        for (i, (a, b)) in got.iter().zip(want).enumerate() {
            let d = (a - b).abs();
            if d > worst {
                (worst, at) = (d, i);
            }
        }
        assert!(worst < 2e-5, "{what}: largest difference {worst} at element {at} (got {}, want {})", got[at], want[at]);
    }

    #[test]
    fn recurrence_matches_the_fla_reference_vectors() {
        let doc: Value = serde_json::from_str(include_str!("../testdata/kda_reference.json")).unwrap();
        let (n, h, kd, vd) = (
            doc["tokens"].as_u64().unwrap() as usize,
            doc["heads"].as_u64().unwrap() as usize,
            doc["k_dim"].as_u64().unwrap() as usize,
            doc["v_dim"].as_u64().unwrap() as usize,
        );
        let (q, k, v, g, beta) = (floats(&doc, "q"), floats(&doc, "k"), floats(&doc, "v"), floats(&doc, "g"), floats(&doc, "beta"));
        // the reference holds state as [head][k][v]
        let mut state = vec![0.0f32; h * kd * vd];
        let mut out = vec![0.0f32; n * h * vd];
        recurrence((h, kd, vd), (&q, &k, &v, &g, &beta), &mut state, &mut out, n);
        close(&out, &floats(&doc, "out"), "outputs");
        close(&state, &floats(&doc, "state"), "final state");

        // the same tokens as two runs, the second continuing from the first one's state
        let split = doc["split"].as_u64().unwrap() as usize;
        let mut state = vec![0.0f32; h * kd * vd];
        let mut head = vec![0.0f32; split * h * vd];
        recurrence((h, kd, vd), (&q[..split * h * kd], &k[..split * h * kd], &v[..split * h * vd], &g[..split * h * kd], &beta[..split * h]), &mut state, &mut head, split);
        close(&state, &floats(&doc, "state_at_split"), "state at the split");
        let mut tail = vec![0.0f32; (n - split) * h * vd];
        recurrence((h, kd, vd), (&q[split * h * kd..], &k[split * h * kd..], &v[split * h * vd..], &g[split * h * kd..], &beta[split * h..]), &mut state, &mut tail, n - split);
        let want = floats(&doc, "out");
        close(&head, &want[..split * h * vd], "first run");
        close(&tail, &want[split * h * vd..], "second run");
        close(&state, &floats(&doc, "state"), "state after the second run");
    }

    #[test]
    fn convolution_history_carries_over_between_runs() {
        let (heads, hk, hv, ksz) = (2usize, 4usize, 4usize, 3usize);
        let dim = 2 * heads * hk + heads * hv;
        let mut seed = 99u32;
        let mut rnd = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / (1 << 24) as f32 - 0.5
        };
        let conv: Vec<f32> = (0..dim * ksz).map(|_| rnd()).collect();
        let n = 7;
        let qkv: Vec<f32> = (0..n * dim).map(|_| rnd()).collect();
        let run = |history: &mut [f32], tokens: &[f32]| {
            let n = tokens.len() / dim;
            let mut out = vec![0.0f32; n * dim];
            convolve(&conv, ksz, history, Part { data: tokens, stride: dim, offset: 0 }, 0, n, &mut out, &mut Vec::new());
            out
        };
        let mut whole_history = vec![0.0f32; dim * (ksz - 1)];
        let whole = run(&mut whole_history, &qkv);
        let mut history = vec![0.0f32; dim * (ksz - 1)];
        let mut parts = run(&mut history, &qkv[..3 * dim]);
        parts.extend(run(&mut history, &qkv[3 * dim..]));
        close(&parts, &whole, "split convolution");
        close(&history, &whole_history, "history");
    }

    /// The whole layer against the formulas of the module written out in f64, for widths with and without a vector kernel, and the same
    /// bits for every split of the tokens and every thread count.
    #[test]
    fn the_layer_follows_its_formulas_and_does_not_depend_on_the_split() {
        for (heads, hk, hv, bound) in [(3usize, 8usize, 8usize, None), (4, 32, 32, Some(-5.0f32)), (2, 64, 64, None), (5, 16, 48, Some(-3.0))] {
            let (ksz, n, eps) = (4usize, 70usize, 1e-6f32);
            let dim = 2 * heads * hk + heads * hv;
            let mut seed = 7u32;
            let mut random = |len: usize, scale: f32| -> Vec<f32> {
                (0..len)
                    .map(|_| {
                        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                        ((seed >> 8) as f32 / (1 << 24) as f32 - 0.5) * scale
                    })
                    .collect()
            };
            let (conv, dt_bias, norm) = (random(dim * ksz, 2.0), random(heads * hk, 1.0), random(hv, 2.0));
            let rate: Vec<f32> = random(heads, 1.0).iter().map(|r| r + 1.0).collect();
            let l = Layer { heads, k_dim: hk, v_dim: hv, conv_kernel: ksz, eps, lower_bound: bound, conv: &conv, dt_bias: &dt_bias, rate: &rate, norm: &norm };
            let (qkv, forget, beta, gate) = (random(n * dim, 3.0), random(n * heads * hk, 4.0), random(n * heads, 4.0), random(n * heads * hv, 4.0));
            // the reference
            let sigmoid = |x: f64| 1.0 / (1.0 + (-x).exp());
            let mixed = |t: usize, c: usize| {
                let sum: f64 = (0..ksz).filter(|k| t + k >= ksz - 1).map(|k| f64::from(conv[c * ksz + k]) * f64::from(qkv[(t + k + 1 - ksz) * dim + c])).sum();
                sum * sigmoid(sum)
            };
            let mut want = vec![0.0f32; n * heads * hv];
            for h in 0..heads {
                let mut s = vec![0.0f64; hk * hv];
                for t in 0..n {
                    let unit = |x: Vec<f64>| {
                        let norm = (x.iter().map(|a| a * a).sum::<f64>() + 1e-6).sqrt();
                        x.into_iter().map(|a| a / norm).collect::<Vec<_>>()
                    };
                    let q = unit((0..hk).map(|i| mixed(t, h * hk + i)).collect());
                    let k = unit((0..hk).map(|i| mixed(t, (heads + h) * hk + i)).collect());
                    let strength = sigmoid(f64::from(beta[t * heads + h]));
                    for i in 0..hk {
                        let raw = f64::from(forget[(t * heads + h) * hk + i] + dt_bias[h * hk + i]);
                        let rate = f64::from(rate[h]);
                        let g = bound.map_or(-rate * raw.exp().ln_1p(), |b| f64::from(b) * sigmoid(rate * raw));
                        (0..hv).for_each(|j| s[i * hv + j] *= g.exp());
                    }
                    let mut o = vec![0.0f64; hv];
                    for j in 0..hv {
                        let delta = (mixed(t, 2 * heads * hk + h * hv + j) - (0..hk).map(|i| s[i * hv + j] * k[i]).sum::<f64>()) * strength;
                        for i in 0..hk {
                            s[i * hv + j] += k[i] * delta;
                            o[j] += s[i * hv + j] * q[i] / (hk as f64).sqrt();
                        }
                    }
                    let rms = (o.iter().map(|x| x * x).sum::<f64>() / hv as f64 + f64::from(eps)).sqrt();
                    for j in 0..hv {
                        let at = (t * heads + h) * hv + j;
                        want[at] = (o[j] / rms * f64::from(norm[j]) * sigmoid(f64::from(gate[at]))) as f32;
                    }
                }
            }
            let mut first: Option<Vec<f32>> = None;
            for threads in [1usize, 4] {
                let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
                for step in [n, 1, 3, 64, 69] {
                    let (mut history, mut rec, mut have) = (vec![0.0f32; dim * (ksz - 1)], vec![0.0f32; heads * hk * hv], vec![0.0f32; n * heads * hv]);
                    for from in (0..n).step_by(step) {
                        let to = (from + step).min(n);
                        let rows = |x: &'_ [f32], width: usize| x[from * width..to * width].to_vec();
                        let (a, b, c, d) = (rows(&qkv, dim), rows(&forget, heads * hk), rows(&beta, heads), rows(&gate, heads * hv));
                        pool.install(|| run(&l, &mut history, &mut rec, (&a, &b, &c, &d), &mut have[from * heads * hv..to * heads * hv], to - from));
                    }
                    close(&have, &want, "layer against its formulas");
                    let first = first.get_or_insert_with(|| have.clone());
                    assert!(first.iter().zip(&have).all(|(a, b)| a.to_bits() == b.to_bits()), "{threads} threads, {step} tokens at a time");
                }
            }
        }
    }
}
