//! NemoChonk GDP (gated delta product) for a run of consecutive tokens of one sequence.
//!
//! One token carries `steps` (R = 3) delta sub-steps per head. Per head `h` with key width `kd`
//! and value width `vd` (`vd <= kd`; the state is `kd x vd`, the trailing `kd - vd` columns of
//! llama.cpp's square state are always zero):
//!
//! ```text
//! g[t][h]   = a[h] * softplus(alpha[t][h] + dt_bias[h])   (clamped to [decay_min, 0] only when
//!             the metadata carries a decay_min < 0, as in llama.cpp nemochonk.cpp:404)
//! decay     = exp(g) on the first sub-step only
//! k_s       = k[t][s][h] / sqrt(sum k^2 + 1e-6),  q likewise (build_gdn_l2_norm: rms_norm with
//!             eps/width, scaled by 1/sqrt(width), i.e. x / sqrt(sum x^2 + eps))
//! mem       = S^T k_s
//! delta     = sigmoid(beta[t][s][h]) * (v[t][s][h] - mem)  (beta is stored [step][head])
//! S        += k_s (x) delta
//! o         = S^T q,  scaled by 1/sqrt(kd) (the ggml gated-delta-net kernel's readout scale)
//! ```
//!
//! The readout is taken after the last sub-step on a copy of the head output lanes, then the
//! caller applies `rms_norm(o * silu(gate)) * norm` (llama.cpp nemochonk.cpp:424-426). The
//! convolution (depthwise, SiLU) runs before this module and produces `mixed`.
//!
//! The per-sub-step update reuses the gated-delta step of `cpu_delta`/`cpu_arm::delta`/
//! `cpu_avx512::delta` with the state transposed to `kd x vd` rows: decay, memory, write and
//! readout in one pass over the state per sub-step, columns in SIMD lanes, heads in parallel.
use crate::cpu_kda::{convolve, normalise, silu, Part, Shared, TOKENS};

/// Static shape and weights of a GDP layer.
pub(crate) struct Layer<'a> {
    pub heads: usize,
    pub k_dim: usize,
    pub v_dim: usize,
    pub steps: usize,
    pub conv_kernel: usize,
    /// Epsilon of the output RMS norm (`f_norm_rms_eps`).
    pub eps: f32,
    /// Decay lower bound; clamped only when negative (llama.cpp writes it only then).
    pub decay_min: Option<f32>,
    /// `conv_dim x kernel`, rows ordered q, k (steps), v (steps).
    pub conv: &'a [f32],
    /// `heads`
    pub dt_bias: &'a [f32],
    /// `heads` (`-exp(A_log)` after conversion)
    pub a: &'a [f32],
    /// `heads x v_dim`
    pub norm: &'a [f32],
}

impl Layer<'_> {
    pub(crate) fn conv_dim(&self) -> usize {
        self.heads * self.k_dim + self.steps * (self.heads * self.k_dim + self.heads * self.v_dim)
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// llama.cpp `ggml_compute_softplus_f32`: `log1p(exp(x))`, or `x` above 20 (no overflow).
pub(crate) fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}

/// One head and token of the decay: `a * softplus(alpha + dt_bias)`, clamped to
/// `[decay_min, 0]` only when `decay_min` is negative.
pub(crate) fn decay_value(raw: f32, a: f32, decay_min: Option<f32>) -> f32 {
    let g = a * softplus(raw);
    match decay_min {
        Some(lo) if lo < 0.0 => g.clamp(lo, 0.0),
        _ => g,
    }
}

/// Runs `n` consecutive tokens. `qkv` are the q, k and v projections (`n x (heads x k_dim)`, `n x (steps x heads x k_dim)`,
/// `n x (steps x heads x v_dim)`), `alpha` is `n x heads`, `beta` `n x steps x heads`, `out_gate` `n x (heads x v_dim)`. `out` receives
/// the finished head outputs (gated and normed, before the output projection). `history` (`conv_dim x (kernel - 1)`, oldest first) and
/// `state` (`heads x k_dim x v_dim`) are updated.
///
/// One task per head does everything from the convolution to the gated output, so a token costs one dispatch per layer. A token gets the
/// same bits however the tokens are split into runs.
pub(crate) fn run(
    l: &Layer<'_>,
    history: &mut [f32],
    state: &mut [f32],
    (qkv, alpha, beta, out_gate): ([Part<'_>; 3], &[f32], &[f32], &[f32]),
    out: &mut [f32],
    n: usize,
) {
    let (heads, kd, vd, steps, ksz) = (l.heads, l.k_dim, l.v_dim, l.steps, l.conv_kernel);
    let (key_dim, inner) = (heads * kd, heads * vd);
    assert!(ksz >= 2, "the GDP convolution needs a kernel of at least two taps");
    let hist = ksz - 1;
    assert_eq!(history.len(), l.conv_dim() * hist);
    assert_eq!(l.conv.len(), l.conv_dim() * ksz);
    assert_eq!(state.len(), key_dim * vd);
    assert!(out.len() >= n * inner && alpha.len() >= n * heads && beta.len() >= n * steps * heads && out_gate.len() >= n * inner);
    let read_scale = 1.0 / (kd as f32).sqrt();
    let (past, states, sink) = (Shared(history.as_mut_ptr()), Shared(state.as_mut_ptr()), Shared(out.as_mut_ptr()));
    crate::cpu_spin::for_each(heads, |h| {
        let mut taps = Vec::new();
        let block = n.min(TOKENS);
        // q, then k and v of every step
        let mut q = vec![0.0f32; block * kd];
        let (mut k, mut v) = (vec![0.0f32; steps * block * kd], vec![0.0f32; steps * block * vd]);
        let mut gate = vec![0.0f32; vd];
        // SAFETY: the state of head `h` belongs to this task.
        let s = unsafe { states.slice(h * kd * vd, kd * vd) };
        for from in (0..n).step_by(TOKENS) {
            let count = (n - from).min(TOKENS);
            // the channels `first..first + width` of the layer, columns `column..` of their projection
            let mut channels = |part: Part<'_>, first: usize, column: usize, width: usize, rows: &mut [f32]| {
                let part = Part { offset: part.offset + from * part.stride, ..part };
                // SAFETY: the history of the channels of head `h` belongs to this task.
                let past = unsafe { past.slice((first + column) * hist, width * hist) };
                convolve(&l.conv[(first + column) * ksz..][..width * ksz], ksz, past, part, column, count, rows, &mut taps);
            };
            channels(qkv[0], 0, h * kd, kd, &mut q);
            for step in 0..steps {
                channels(qkv[1], key_dim, (step * heads + h) * kd, kd, &mut k[step * block * kd..][..block * kd]);
                channels(qkv[2], (1 + steps) * key_dim, (step * heads + h) * vd, vd, &mut v[step * block * vd..][..block * vd]);
            }
            for t in 0..count {
                let at = from + t;
                let q = &mut q[t * kd..(t + 1) * kd];
                normalise(q, 1.0);
                let forget = decay_value(alpha[at * heads + h] + l.dt_bias[h], l.a[h], l.decay_min).exp();
                // SAFETY: these output lanes belong to head `h`.
                let o = unsafe { sink.slice(at * inner + h * vd, vd) };
                for step in 0..steps {
                    let k = &mut k[(step * block + t) * kd..][..kd];
                    normalise(k, 1.0);
                    let v = &v[(step * block + t) * vd..][..vd];
                    let scalars = (if step == 0 { forget } else { 1.0 }, sigmoid(beta[(at * steps + step) * heads + h]));
                    // SAFETY: `s` is `kd x vd` and owned by this task, `o` and `v` hold `vd` values.
                    unsafe { crate::cpu_delta::step(s.as_mut_ptr(), (kd, vd), (k, q, v), scalars, o.as_mut_ptr()) };
                }
                // silu(gate) first, then the RMS norm of the head (llama.cpp nemochonk.cpp:424-426)
                gate.copy_from_slice(&out_gate[at * inner + h * vd..][..vd]);
                silu(&mut gate);
                o.iter_mut().zip(&gate).for_each(|(o, g)| *o *= read_scale * g);
                let inv = (o.iter().map(|x| x * x).sum::<f32>() / vd as f32 + l.eps).sqrt().recip();
                o.iter_mut().zip(&l.norm[h * vd..]).for_each(|(o, w)| *o *= inv * w);
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(got: &[f32], want: &[f32], what: &str) {
        assert_eq!(got.len(), want.len(), "{what}: length");
        let (mut worst, mut at) = (0f32, 0);
        for (i, (a, b)) in got.iter().zip(want).enumerate() {
            let d = (*a - *b).abs();
            if d > worst {
                (worst, at) = (d, i);
            }
        }
        assert!(worst < 2e-5, "{what}: largest difference {worst} at {at} (got {}, want {})", got[at], want[at]);
    }

    /// Reference recurrence in f64, following llama.cpp graph + kernel literally:
    /// first sub-step decays, the readout `1/sqrt(kd)` applies after the last sub-step,
    /// then `silu(gate)`, RMS norm, weight.
    #[allow(clippy::too_many_arguments)]
    fn reference(
        heads: usize,
        kd: usize,
        vd: usize,
        steps: usize,
        mixed: &[f32],
        alpha: &[f32],
        a: &[f64],
        dt_bias: &[f32],
        beta_raw: &[f32],
        gate: &[f32],
        norm: &[f32],
        eps: f64,
        decay_min: Option<f32>,
        state: &mut [f64],
        n: usize,
        out: &mut [f32],
    ) {
        let dim = heads * kd + steps * (heads * kd + heads * vd);
        let unit = |row: &[f64]| (row.iter().map(|x| x * x).sum::<f64>() + 1e-6).sqrt();
        for t in 0..n {
            let mrow = &mixed[t * dim..(t + 1) * dim];
            for h in 0..heads {
                let qraw: Vec<f64> = mrow[h * kd..(h + 1) * kd].iter().map(|&x| x as f64).collect();
                let nq = unit(&qraw);
                let q: Vec<f64> = qraw.iter().map(|x| x / nq).collect();
                let raw = alpha[t * heads + h] as f64 + dt_bias[h] as f64;
                let sp = if raw > 20.0 { raw } else { raw.exp().ln_1p() };
                let mut gv = a[h] * sp;
                if let Some(lo) = decay_min {
                    if lo < 0.0 {
                        gv = gv.clamp(lo as f64, 0.0);
                    }
                }
                let sbase = h * kd * vd;
                let mut o = vec![0.0f64; vd];
                for s in 0..steps {
                    let kraw: Vec<f64> = mrow[heads * kd + (s * heads + h) * kd..heads * kd + (s * heads + h + 1) * kd]
                        .iter()
                        .map(|&x| x as f64)
                        .collect();
                    let nk = unit(&kraw);
                    let k: Vec<f64> = kraw.iter().map(|x| x / nk).collect();
                    let v: Vec<f64> = mrow[heads * kd + steps * heads * kd + (s * heads + h) * vd
                        ..heads * kd + steps * heads * kd + (s * heads + h + 1) * vd]
                        .iter()
                        .map(|&x| x as f64)
                        .collect();
                    if s == 0 {
                        for x in &mut state[sbase..sbase + kd * vd] {
                            *x *= gv.exp();
                        }
                    }
                    let mut delta = vec![0.0f64; vd];
                    for j in 0..vd {
                        let mem: f64 = (0..kd).map(|i| state[sbase + i * vd + j] * k[i]).sum();
                        let beta = 1.0 / (1.0 + (-beta_raw[(t * steps + s) * heads + h] as f64).exp());
                        delta[j] = beta * (v[j] - mem);
                    }
                    for i in 0..kd {
                        for j in 0..vd {
                            state[sbase + i * vd + j] += k[i] * delta[j];
                        }
                    }
                    if s == steps - 1 {
                        for j in 0..vd {
                            o[j] = (0..kd).map(|i| state[sbase + i * vd + j] * q[i]).sum::<f64>() / (kd as f64).sqrt();
                        }
                    }
                }
                for j in 0..vd {
                    let g = gate[t * heads * vd + h * vd + j] as f64;
                    let sil = g / (1.0 + (-g).exp());
                    o[j] *= sil;
                }
                let ms = o.iter().map(|x| x * x).sum::<f64>() / vd as f64;
                let inv = (ms + eps).sqrt();
                for j in 0..vd {
                    out[t * heads * vd + h * vd + j] = (o[j] / inv * norm[h * vd + j] as f64) as f32;
                }
            }
        }
    }

    /// The whole layer against convolution and recurrence written out in f64, for widths with and without a vector kernel, and the same bits
    /// for every split of the tokens and every thread count.
    #[test]
    fn the_layer_matches_an_f64_reference_and_does_not_depend_on_the_split() {
        for (heads, kd, vd, decay_min) in [(3usize, 8usize, 4usize, Some(-0.5f32)), (5, 32, 16, None), (4, 128, 64, Some(0.5))] {
            let (steps, n, ksz, eps) = (3usize, 70usize, 4usize, 1e-5f32);
            let dim = heads * kd + steps * (heads * kd + heads * vd);
            let mut seed = 777u32;
            let mut random = |len: usize, scale: f32, add: f32| -> Vec<f32> {
                (0..len)
                    .map(|_| {
                        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                        ((seed >> 8) as f32 / (1 << 24) as f32 - 0.5) * scale + add
                    })
                    .collect()
            };
            let (conv, qkv) = (random(dim * ksz, 2.0, 0.0), random(n * dim, 3.0, 0.0));
            let (alpha, beta, gate) = (random(n * heads, 1.0, 0.0), random(n * steps * heads, 4.0, 0.0), random(n * heads * vd, 2.0, 0.0));
            let (a, dt_bias, norm) = (random(heads, 0.5, -0.4), random(heads, 1.0, 0.0), random(heads * vd, 0.5, 0.8));
            let mixed: Vec<f32> = (0..n * dim)
                .map(|i| {
                    let (t, c) = (i / dim, i % dim);
                    let x: f64 = (0..ksz).filter(|k| t + k + 1 >= ksz).map(|k| f64::from(conv[c * ksz + k]) * f64::from(qkv[(t + k + 1 - ksz) * dim + c])).sum();
                    (x / (1.0 + (-x).exp())) as f32
                })
                .collect();
            let a64: Vec<f64> = a.iter().map(|&x| f64::from(x)).collect();
            let (mut want_state, mut want) = (vec![0.0f64; heads * kd * vd], vec![0.0f32; n * heads * vd]);
            reference(heads, kd, vd, steps, &mixed, &alpha, &a64, &dt_bias, &beta, &gate, &norm, f64::from(eps), decay_min, &mut want_state, n, &mut want);
            let want_state: Vec<f32> = want_state.iter().map(|&x| x as f32).collect();
            let layer = Layer { heads, k_dim: kd, v_dim: vd, steps, conv_kernel: ksz, eps, decay_min, conv: &conv, dt_bias: &dt_bias, a: &a, norm: &norm };
            let mut first: Option<Vec<f32>> = None;
            for threads in [1usize, 4] {
                let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
                for step in [n, 1, 3, 64, 69] {
                    let (mut history, mut state, mut have) = (vec![0.0f32; dim * (ksz - 1)], vec![0.0f32; heads * kd * vd], vec![0.0f32; n * heads * vd]);
                    for from in (0..n).step_by(step) {
                        let to = (from + step).min(n);
                        let part = |offset: usize| Part { data: &qkv, stride: dim, offset: from * dim + offset };
                        let parts = [part(0), part(heads * kd), part((1 + steps) * heads * kd)];
                        let rest = (parts, &alpha[from * heads..], &beta[from * steps * heads..], &gate[from * heads * vd..]);
                        pool.install(|| run(&layer, &mut history, &mut state, rest, &mut have[from * heads * vd..], to - from));
                    }
                    close(&have, &want, "outputs");
                    close(&state, &want_state, "state");
                    let first = first.get_or_insert_with(|| have.clone());
                    assert!(first.iter().zip(&have).all(|(a, b)| a.to_bits() == b.to_bits()), "{threads} threads, {step} tokens at a time");
                }
            }
        }
    }
}
