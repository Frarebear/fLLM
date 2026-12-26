//! Softmax attention of the whole-prompt decision passes: decoder passes, the LAYA/ModernBERT
//! encoder, the CLEF head and the decision head blocks.
//!
//! A tile of query rows runs against blocks of keys. Per block and head:
//!
//! - scores: the queries of a strip lie transposed (`dk x R`, R = two vectors), a group of keys
//!   keeps `2 x G` accumulators in registers while `d` runs, with `K[j][d]` broadcast;
//! - weights: maximum, exp and sum run down the keys, R rows at once;
//! - mix: a group of rows keeps its value accumulators in registers over all keys of the block.
//!
//! The softmax is computed online: when a block raises a row's maximum, the row's sums are scaled
//! by `exp(old - new)`. Blocks begin at multiples of [`K_BLOCK`] whatever the tile looks at, and
//! hidden keys get the weight zero, so a row has the same bits in every tile. A causal pass that
//! continues from stored K/V therefore equals the plain pass exactly.
//!
//! Visibility comes as key ranges per row. Keys that no row of the tile sees are not scored; the
//! few that only some rows see (the causal diagonal, window edges) are cleared one by one.
use rayon::prelude::*;

/// Query rows per task.
const Q_TILE: usize = 32;
/// Keys per block: 128 KiB of K and as much of V at head dim 128.
const K_BLOCK: usize = 256;
/// Value rows are padded to whole vectors of the widest kernel.
const V_PAD: usize = 16;

/// Key and value rows of one KV head, contiguous.
pub(crate) struct HeadKv {
    k: Vec<f32>,
    /// `keys x dv` rounded up to [`V_PAD`].
    v: Vec<f32>,
    keys: usize,
}

/// Split `k` and `v` (`keys x kv_heads x dim`) by head. `None` when a slice is too short.
pub(crate) fn pack_kv(k: &[f32], v: &[f32], keys: usize, kv_heads: usize, dk: usize, dv: usize) -> Option<Vec<HeadKv>> {
    if keys == 0 || kv_heads == 0 || dk == 0 || dv == 0 || k.len() < keys * kv_heads * dk || v.len() < keys * kv_heads * dv {
        return None;
    }
    let vs = dv.next_multiple_of(V_PAD);
    let split = |h: usize| {
        let mut pk = Vec::with_capacity(keys * dk);
        let mut pv = Vec::with_capacity(keys * vs);
        for j in 0..keys {
            let at = j * kv_heads + h;
            pk.extend_from_slice(&k[at * dk..(at + 1) * dk]);
            pv.extend_from_slice(&v[at * dv..(at + 1) * dv]);
            pv.resize((j + 1) * vs, 0.0);
        }
        HeadKv { k: pk, v: pv, keys }
    };
    Some((0..kv_heads).into_par_iter().map(split).collect())
}

/// Sizes of one attention call. Queries and output are `rows x heads x dim`.
#[derive(Clone, Copy)]
pub(crate) struct Shape {
    pub rows: usize,
    pub heads: usize,
    pub dk: usize,
    pub dv: usize,
    pub scale: f32,
}

/// Value added to the score of (row, head, key), for ALiBi.
pub(crate) type Bias<'a> = &'a (dyn Fn(usize, usize, usize) -> f32 + Sync);

#[derive(Clone, Copy, Debug, PartialEq)]
enum Isa {
    #[cfg(target_arch = "x86_64")]
    Avx512,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    Portable,
}

impl Isa {
    /// The kernels this machine runs, best first.
    fn available() -> Vec<Isa> {
        [
            #[cfg(target_arch = "x86_64")]
            crate::cpu_kernels::avx512().map(|_| Isa::Avx512),
            #[cfg(target_arch = "x86_64")]
            (crate::cpu_kernels::isa() != "scalar").then_some(Isa::Avx2),
            Some(Isa::Portable),
        ]
        .into_iter()
        .flatten()
        .collect()
    }

    /// Query rows per strip.
    fn strip(self) -> usize {
        match self {
            #[cfg(target_arch = "x86_64")]
            Isa::Avx512 => avx512::R,
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2 => avx2::R,
            Isa::Portable => portable::R,
        }
    }
}

/// Attention on the enclosing pool. `ranges_of(row)` gives the visible keys of a row as sorted
/// ranges without overlap, `head_map(head)` its KV head. Rows that see nothing give zeros.
pub(crate) fn attention(shape: Shape, kv: &[HeadKv], q: &[f32], ranges_of: impl Fn(usize) -> Vec<(usize, usize)> + Sync, head_map: impl Fn(usize) -> usize + Sync, bias: Option<Bias>) -> Vec<f32> {
    attention_on(Isa::available()[0], shape, kv, q, ranges_of, head_map, bias)
}

fn attention_on(isa: Isa, shape: Shape, kv: &[HeadKv], q: &[f32], ranges_of: impl Fn(usize) -> Vec<(usize, usize)> + Sync, head_map: impl Fn(usize) -> usize + Sync, bias: Option<Bias>) -> Vec<f32> {
    let Shape { rows, heads, dk, dv, .. } = shape;
    assert!(q.len() >= rows * heads * dk, "attention: {} query values for {rows} x {heads} x {dk}", q.len());
    let mut out = vec![0.0f32; rows * heads * dv];
    if out.is_empty() || kv.is_empty() {
        return out;
    }
    let strip = isa.strip();
    out.par_chunks_mut(Q_TILE * heads * dv).enumerate().for_each(|(tile, out)| {
        // The flag belongs to the thread, so it is set inside the task.
        crate::cpu_spin::serial(|| {
            let mut scratch = Scratch::default();
            for (s, out) in out.chunks_mut(strip * heads * dv).enumerate() {
                let start = tile * Q_TILE + s * strip;
                let plan = Plan::new((start..start + out.len() / (heads * dv)).map(&ranges_of).collect(), kv[0].keys);
                for h in 0..heads {
                    strip_head(isa, shape, &kv[head_map(h)], q, start, h, &plan, bias, &mut scratch, out);
                }
            }
        });
    });
    out
}

/// What a strip of rows sees.
struct Plan {
    rows: usize,
    /// Keys that at least one row sees.
    seen: Vec<(usize, usize)>,
    /// (row, from, to): keys inside `seen` that this row does not see.
    holes: Vec<(usize, usize, usize)>,
}

impl Plan {
    fn new(ranges: Vec<Vec<(usize, usize)>>, keys: usize) -> Plan {
        let mut all: Vec<(usize, usize)> = ranges.iter().flatten().map(|&(a, b)| (a, b.min(keys))).filter(|r| r.0 < r.1).collect();
        all.sort_unstable();
        let mut seen: Vec<(usize, usize)> = Vec::new();
        for (a, b) in all {
            match seen.last_mut() {
                Some(last) if a <= last.1 => last.1 = last.1.max(b),
                _ => seen.push((a, b)),
            }
        }
        let mut holes = Vec::new();
        for (row, own) in ranges.iter().enumerate() {
            for &(a, b) in &seen {
                let mut at = a;
                for &(lo, hi) in own.iter().filter(|r| r.0 < b && r.1 > a) {
                    if lo > at {
                        holes.push((row, at, lo));
                    }
                    at = at.max(hi);
                }
                if at < b {
                    holes.push((row, at, b));
                }
            }
        }
        Plan { rows: ranges.len(), seen, holes }
    }
}

#[derive(Default)]
struct Scratch {
    /// Scaled queries, `dk x R`.
    q: Vec<f32>,
    /// Scores, then weights, `keys x R`.
    w: Vec<f32>,
    /// `R x` padded `dv`.
    acc: Vec<f32>,
}

#[allow(clippy::too_many_arguments)]
fn strip_head(isa: Isa, shape: Shape, kv: &HeadKv, q: &[f32], start: usize, head: usize, plan: &Plan, bias: Option<Bias>, scratch: &mut Scratch, out: &mut [f32]) {
    let Shape { heads, dk, dv, scale, .. } = shape;
    let r = isa.strip();
    let vs = dv.next_multiple_of(V_PAD);
    let Scratch { q: tq, w, acc } = scratch;
    tq.clear();
    tq.resize(dk * r, 0.0);
    for i in 0..plan.rows {
        let at = ((start + i) * heads + head) * dk;
        for (d, &x) in q[at..at + dk].iter().enumerate() {
            tq[d * r + i] = x * scale;
        }
    }
    w.resize(K_BLOCK * r, 0.0);
    acc.clear();
    acc.resize(r * vs, 0.0);
    // Below every finite score, and finite itself: the first difference is no NaN.
    let mut top = [f32::MIN; Q_TILE];
    let mut sum = [0.0f32; Q_TILE];
    let mut parts: Vec<(usize, usize)> = Vec::new();
    let last = plan.seen.last().map_or(0, |s| s.1);
    let mut block = plan.seen.first().map_or(0, |s| s.0 / K_BLOCK * K_BLOCK);
    while block < last {
        let end = block + K_BLOCK;
        parts.clear();
        parts.extend(plan.seen.iter().map(|&(a, b)| (a.max(block), b.min(end))).filter(|p| p.0 < p.1));
        let mut n = 0;
        for &(a, b) in &parts {
            let w = &mut w[n * r..(n + b - a) * r];
            score(isa, tq, &kv.k[a * dk..b * dk], dk, w);
            if let Some(bias) = bias {
                for (j, row) in (a..b).zip(w.chunks_exact_mut(r)) {
                    for (i, s) in row[..plan.rows].iter_mut().enumerate() {
                        *s += bias(start + i, head, j);
                    }
                }
            }
            for &(i, lo, hi) in &plan.holes {
                for j in lo.max(a)..hi.min(b) {
                    w[(j - a) * r + i] = f32::NEG_INFINITY;
                }
            }
            n += b - a;
        }
        if n > 0 {
            weights(isa, &mut w[..n * r], &mut top[..r], &mut sum[..r], acc);
            let mut at = 0;
            for &(a, b) in &parts {
                mix(isa, &w[at * r..(at + b - a) * r], &kv.v[a * vs..b * vs], vs, plan.rows, acc);
                at += b - a;
            }
        }
        block = end;
    }
    for i in 0..plan.rows {
        // Written so that a NaN reaches the output.
        if sum[i] == 0.0 {
            continue;
        }
        let f = 1.0 / sum[i];
        let at = (i * heads + head) * dv;
        for (o, a) in out[at..at + dv].iter_mut().zip(&acc[i * vs..]) {
            *o = a * f;
        }
    }
}

/// `w[j][i] = sum over d of k[j][d] * q[d][i]`.
fn score(isa: Isa, q: &[f32], k: &[f32], dk: usize, w: &mut [f32]) {
    let r = isa.strip();
    let keys = w.len() / r;
    assert!(q.len() >= dk * r && k.len() >= keys * dk);
    match isa {
        // SAFETY: `available` detected the features; the lengths are checked above.
        #[cfg(target_arch = "x86_64")]
        Isa::Avx512 => unsafe { avx512::score(q.as_ptr(), k.as_ptr(), dk, keys, w.as_mut_ptr()) },
        // SAFETY: as above.
        #[cfg(target_arch = "x86_64")]
        Isa::Avx2 => unsafe { avx2::score(q.as_ptr(), k.as_ptr(), dk, keys, w.as_mut_ptr()) },
        Isa::Portable => portable::score(q, k, dk, w),
    }
}

/// Turn the scores of a block into weights against the new maxima and scale the rows' sums.
fn weights(isa: Isa, w: &mut [f32], top: &mut [f32], sum: &mut [f32], acc: &mut [f32]) {
    let r = isa.strip();
    assert!(top.len() == r && sum.len() == r);
    let mut f = [0.0f32; Q_TILE];
    match isa {
        // SAFETY: `available` detected the features; `top`, `sum` and `f` hold R values.
        #[cfg(target_arch = "x86_64")]
        Isa::Avx512 => unsafe { avx512::weights(w.as_mut_ptr(), w.len() / r, top.as_mut_ptr(), sum.as_mut_ptr(), f.as_mut_ptr()) },
        // SAFETY: as above.
        #[cfg(target_arch = "x86_64")]
        Isa::Avx2 => unsafe { avx2::weights(w.as_mut_ptr(), w.len() / r, top.as_mut_ptr(), sum.as_mut_ptr(), f.as_mut_ptr()) },
        Isa::Portable => portable::weights(w, top, sum, &mut f),
    }
    let vs = acc.len() / r;
    for (row, f) in acc.chunks_exact_mut(vs).zip(f) {
        if f != 1.0 {
            row.iter_mut().for_each(|a| *a *= f);
        }
    }
}

/// `acc[i] += sum over j of w[j][i] * v[j]` for the first `rows` rows.
fn mix(isa: Isa, w: &[f32], v: &[f32], vs: usize, rows: usize, acc: &mut [f32]) {
    let r = isa.strip();
    let keys = w.len() / r;
    assert!(rows <= r && vs.is_multiple_of(V_PAD) && v.len() >= keys * vs && acc.len() >= r * vs);
    match isa {
        // SAFETY: `available` detected the features; the lengths are checked above.
        #[cfg(target_arch = "x86_64")]
        Isa::Avx512 => unsafe { avx512::mix(w.as_ptr(), v.as_ptr(), vs, keys, rows, acc.as_mut_ptr()) },
        // SAFETY: as above.
        #[cfg(target_arch = "x86_64")]
        Isa::Avx2 => unsafe { avx2::mix(w.as_ptr(), v.as_ptr(), vs, keys, rows, acc.as_mut_ptr()) },
        Isa::Portable => portable::mix(w, v, vs, rows, acc),
    }
}

/// The three kernels for one vector width. `$keys` keys by two vectors and `$rows` rows by three
/// vectors fill the registers of the width.
#[cfg(target_arch = "x86_64")]
macro_rules! x86_kernels {
    ($name:ident, $feature:literal, $lanes:literal, $keys:literal, $rows:literal, $exp:path,
     $load:ident, $store:ident, $set1:ident, $zero:ident, $fma:ident, $mul:ident, $add:ident, $sub:ident, $max:ident) => {
        mod $name {
            use std::arch::x86_64::*;
            pub(super) const R: usize = 2 * $lanes;

            #[inline]
            #[target_feature(enable = $feature)]
            unsafe fn score_keys<const G: usize>(q: *const f32, k: *const f32, dk: usize, w: *mut f32) {
                let mut a = [[$zero(); 2]; G];
                for d in 0..dk {
                    let (q0, q1) = ($load(q.add(d * R)), $load(q.add(d * R + $lanes)));
                    for (g, a) in a.iter_mut().enumerate() {
                        let x = $set1(*k.add(g * dk + d));
                        a[0] = $fma(x, q0, a[0]);
                        a[1] = $fma(x, q1, a[1]);
                    }
                }
                for (g, a) in a.iter().enumerate() {
                    $store(w.add(g * R), a[0]);
                    $store(w.add(g * R + $lanes), a[1]);
                }
            }

            /// `q` holds `dk x R` values, `k` `keys x dk`, `w` `keys x R`.
            #[target_feature(enable = $feature)]
            pub(super) unsafe fn score(q: *const f32, k: *const f32, dk: usize, keys: usize, w: *mut f32) {
                let mut j = 0;
                while j + $keys <= keys {
                    score_keys::<$keys>(q, k.add(j * dk), dk, w.add(j * R));
                    j += $keys;
                }
                while j + 4 <= keys {
                    score_keys::<4>(q, k.add(j * dk), dk, w.add(j * R));
                    j += 4;
                }
                while j < keys {
                    score_keys::<1>(q, k.add(j * dk), dk, w.add(j * R));
                    j += 1;
                }
            }

            /// `w` holds `keys x R` values; `top`, `sum` and `scaled` hold R.
            #[target_feature(enable = $feature)]
            pub(super) unsafe fn weights(w: *mut f32, keys: usize, top: *mut f32, sum: *mut f32, scaled: *mut f32) {
                for l in [0, $lanes] {
                    let old = $load(top.add(l));
                    let mut new = old;
                    for j in 0..keys {
                        new = $max(new, $load(w.add(j * R + l)));
                    }
                    let f = $exp($sub(old, new));
                    let mut s = $mul($load(sum.add(l)), f);
                    for j in 0..keys {
                        let at = w.add(j * R + l);
                        let x = $exp($sub($load(at), new));
                        $store(at, x);
                        s = $add(s, x);
                    }
                    $store(top.add(l), new);
                    $store(sum.add(l), s);
                    $store(scaled.add(l), f);
                }
            }

            #[inline]
            #[target_feature(enable = $feature)]
            unsafe fn mix_rows<const C: usize>(w: *const f32, v: *const f32, vs: usize, keys: usize, acc: *mut f32) {
                let mut a = [[$zero(); C]; $rows];
                for (i, a) in a.iter_mut().enumerate() {
                    for (c, a) in a.iter_mut().enumerate() {
                        *a = $load(acc.add(i * vs + c * $lanes));
                    }
                }
                for j in 0..keys {
                    let mut x = [$zero(); C];
                    for (c, x) in x.iter_mut().enumerate() {
                        *x = $load(v.add(j * vs + c * $lanes));
                    }
                    for (i, a) in a.iter_mut().enumerate() {
                        let f = $set1(*w.add(j * R + i));
                        for (a, x) in a.iter_mut().zip(x) {
                            *a = $fma(f, x, *a);
                        }
                    }
                }
                for (i, a) in a.iter().enumerate() {
                    for (c, a) in a.iter().enumerate() {
                        $store(acc.add(i * vs + c * $lanes), *a);
                    }
                }
            }

            /// `w` holds `keys x R` values, `v` `keys x vs`, `acc` `R x vs`; `vs` is a multiple of
            /// the vector width and `rows <= R`.
            #[target_feature(enable = $feature)]
            pub(super) unsafe fn mix(w: *const f32, v: *const f32, vs: usize, keys: usize, rows: usize, acc: *mut f32) {
                for i in (0..rows).step_by($rows) {
                    let mut d = 0;
                    while d < vs {
                        let (w, v, acc) = (w.add(i), v.add(d), acc.add(i * vs + d));
                        let c = ((vs - d) / $lanes).min(3);
                        match c {
                            3 => mix_rows::<3>(w, v, vs, keys, acc),
                            2 => mix_rows::<2>(w, v, vs, keys, acc),
                            _ => mix_rows::<1>(w, v, vs, keys, acc),
                        }
                        d += c * $lanes;
                    }
                }
            }
        }
    };
}

#[cfg(target_arch = "x86_64")]
x86_kernels!(avx512, "avx512f,avx2,fma", 16, 12, 8, crate::cpu_elementwise::x86::exp512,
    _mm512_loadu_ps, _mm512_storeu_ps, _mm512_set1_ps, _mm512_setzero_ps, _mm512_fmadd_ps, _mm512_mul_ps, _mm512_add_ps, _mm512_sub_ps, _mm512_max_ps);
#[cfg(target_arch = "x86_64")]
x86_kernels!(avx2, "avx2,fma", 8, 6, 4, crate::cpu_elementwise::x86::exp,
    _mm256_loadu_ps, _mm256_storeu_ps, _mm256_set1_ps, _mm256_setzero_ps, _mm256_fmadd_ps, _mm256_mul_ps, _mm256_add_ps, _mm256_sub_ps, _mm256_max_ps);

/// Plain loops of fixed width, which the compiler turns into NEON or SSE.
mod portable {
    pub(super) const R: usize = 16;

    #[inline(always)]
    fn madd(a: f32, b: f32, c: f32) -> f32 {
        // Every aarch64 has the fused form; on x86 without FMA it would be a library call.
        if cfg!(target_arch = "aarch64") {
            a.mul_add(b, c)
        } else {
            a * b + c
        }
    }

    fn score_keys<const G: usize>(q: &[f32], k: &[f32], dk: usize, w: &mut [f32]) {
        let mut a = [[0.0f32; R]; G];
        for (d, q) in q.as_chunks::<R>().0.iter().take(dk).enumerate() {
            for (g, a) in a.iter_mut().enumerate() {
                let x = k[g * dk + d];
                for (a, &q) in a.iter_mut().zip(q) {
                    *a = madd(x, q, *a);
                }
            }
        }
        for (w, a) in w.as_chunks_mut::<R>().0.iter_mut().zip(&a) {
            *w = *a;
        }
    }

    pub(super) fn score(q: &[f32], k: &[f32], dk: usize, w: &mut [f32]) {
        let whole = w.len() / (4 * R) * 4;
        let (head, tail) = w.split_at_mut(whole * R);
        for (w, k) in head.as_chunks_mut::<{ 4 * R }>().0.iter_mut().zip(k.chunks_exact(4 * dk)) {
            score_keys::<4>(q, k, dk, w);
        }
        for (w, k) in tail.as_chunks_mut::<R>().0.iter_mut().zip(k[whole * dk..].chunks_exact(dk)) {
            score_keys::<1>(q, k, dk, w);
        }
    }

    pub(super) fn weights(w: &mut [f32], top: &mut [f32], sum: &mut [f32], scaled: &mut [f32]) {
        let mut new = [0.0f32; R];
        new.copy_from_slice(top);
        for row in w.as_chunks::<R>().0 {
            for (n, &s) in new.iter_mut().zip(row) {
                *n = if s > *n { s } else { *n };
            }
        }
        for i in 0..R {
            scaled[i] = exp(top[i] - new[i]);
            sum[i] *= scaled[i];
        }
        top.copy_from_slice(&new);
        for row in w.as_chunks_mut::<R>().0 {
            let mut raw = [0.0f32; R];
            for i in 0..R {
                raw[i] = row[i] - new[i];
            }
            row.copy_from_slice(&raw);
            crate::cpu_elementwise::exp_shifted(row, 0.0);
            for i in 0..R {
                // `exp_shifted` stops at -80 and drops a NaN; a hidden key has to weigh nothing.
                row[i] = if raw[i] < -80.0 {
                    0.0
                } else if raw[i].is_nan() {
                    raw[i]
                } else {
                    row[i]
                };
                sum[i] += row[i];
            }
        }
    }

    fn exp(x: f32) -> f32 {
        if x < -80.0 { 0.0 } else { x.exp() }
    }

    pub(super) fn mix(w: &[f32], v: &[f32], vs: usize, rows: usize, acc: &mut [f32]) {
        for (i, acc) in acc.chunks_exact_mut(vs).take(rows).enumerate() {
            for (d, acc) in acc.as_chunks_mut::<{ super::V_PAD }>().0.iter_mut().enumerate() {
                let mut a = *acc;
                for (w, v) in w.as_chunks::<R>().0.iter().zip(v.chunks_exact(vs)) {
                    let v = &v[d * super::V_PAD..(d + 1) * super::V_PAD];
                    for (a, &v) in a.iter_mut().zip(v) {
                        *a = madd(w[i], v, *a);
                    }
                }
                *acc = a;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn random(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((s >> 40) as f32 / (1u64 << 24) as f32) * 4.0 - 2.0
            })
            .collect()
    }

    type Ranges = Vec<(usize, usize)>;
    type Form = (&'static str, Box<dyn Fn(usize) -> Ranges + Sync>);

    /// Visibility forms of the callers, for `row` of `keys`.
    fn forms(keys: usize) -> Vec<Form> {
        let third = keys / 3;
        vec![
            ("dense", Box::new(move |_| vec![(0, keys)])),
            ("causal", Box::new(move |r| vec![(0, (r + 1).min(keys))])),
            ("window", Box::new(move |r| vec![(r.saturating_sub(5).min(keys - 1), (r + 6).min(keys))])),
            ("shared head and own part", Box::new(move |r| if r % 40 < 20 { vec![(0, third)] } else { vec![(0, third), (2 * third, keys)] })),
            ("some rows see nothing", Box::new(move |r| if r % 3 == 0 { Vec::new() } else { vec![(third, keys)] })),
        ]
    }

    #[allow(clippy::too_many_arguments)]
    fn reference(shape: Shape, kv_heads: usize, keys: usize, q: &[f32], k: &[f32], v: &[f32], ranges_of: &dyn Fn(usize) -> Ranges, bias: Option<Bias>) -> Vec<f64> {
        let Shape { rows, heads, dk, dv, scale } = shape;
        let mut out = vec![0.0f64; rows * heads * dv];
        for i in 0..rows {
            let seen: Vec<usize> = ranges_of(i).into_iter().flat_map(|(a, b)| a..b.min(keys)).collect();
            for h in 0..heads {
                let kh = h * kv_heads / heads;
                let scores: Vec<f64> = seen
                    .iter()
                    .map(|&j| {
                        let dot: f64 = (0..dk).map(|d| f64::from(q[(i * heads + h) * dk + d]) * f64::from(k[(j * kv_heads + kh) * dk + d])).sum();
                        dot * f64::from(scale) + bias.map_or(0.0, |b| f64::from(b(i, h, j)))
                    })
                    .collect();
                let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let sum: f64 = scores.iter().map(|s| (s - top).exp()).sum();
                for (&j, s) in seen.iter().zip(&scores) {
                    for d in 0..dv {
                        out[(i * heads + h) * dv + d] += (s - top).exp() / sum * f64::from(v[(j * kv_heads + kh) * dv + d]);
                    }
                }
            }
        }
        out
    }

    #[test]
    fn every_kernel_matches_the_reference_for_every_visibility() {
        let slope = |i: usize, h: usize, j: usize| -(h as f32 + 1.0) * 0.01 * (i as f32 - j as f32).abs();
        for (rows, keys, heads, kv_heads, dk, dv) in [(1, 1, 1, 1, 8, 8), (33, 257, 2, 1, 16, 16), (70, 300, 3, 3, 24, 40), (31, 600, 2, 2, 64, 64), (17, 255, 1, 1, 7, 5), (40, 40, 4, 2, 128, 48)] {
            let shape = Shape { rows, heads, dk, dv, scale: 1.0 / (dk as f32).sqrt() };
            let (q, k, v) = (random(rows * heads * dk, 1), random(keys * kv_heads * dk, 2), random(keys * kv_heads * dv, 3));
            let kv = pack_kv(&k, &v, keys, kv_heads, dk, dv).unwrap();
            for (name, ranges_of) in forms(keys) {
                for bias in [None, Some(&slope as Bias)] {
                    let want = reference(shape, kv_heads, keys, &q, &k, &v, &ranges_of, bias);
                    for isa in Isa::available() {
                        let got = attention_on(isa, shape, &kv, &q, &ranges_of, |h| h * kv_heads / heads, bias);
                        let worst = want.iter().zip(&got).map(|(w, g)| (w - f64::from(*g)).abs()).fold(0.0, f64::max);
                        assert!(worst < 3e-6, "{isa:?} {name} rows {rows} keys {keys} dk {dk} dv {dv} bias {}: {worst}", bias.is_some());
                    }
                }
            }
        }
    }

    #[test]
    fn a_row_has_the_same_bits_in_every_tile() {
        let (rows, dk) = (530, 24);
        let shape = Shape { rows, heads: 2, dk, dv: dk, scale: 0.3 };
        let (q, k, v) = (random(rows * 2 * dk, 4), random(rows * 2 * dk, 5), random(rows * 2 * dk, 6));
        let kv = pack_kv(&k, &v, rows, 2, dk, dk).unwrap();
        for isa in Isa::available() {
            for (name, ranges_of) in forms(rows) {
                let plain = attention_on(isa, shape, &kv, &q, &ranges_of, |h| h, None);
                for from in [1, 31, 100, 257, 529] {
                    let part = attention_on(isa, Shape { rows: rows - from, ..shape }, &kv, &q[from * 2 * dk..], |r| ranges_of(from + r), |h| h, None);
                    assert!(plain[from * 2 * dk..] == part[..], "{isa:?} {name} from row {from}");
                }
            }
        }
    }

    #[test]
    fn short_rows_are_refused() {
        assert!(pack_kv(&[0.0; 31], &[0.0; 32], 4, 1, 8, 8).is_none());
        assert!(pack_kv(&[0.0; 32], &[0.0; 31], 4, 1, 8, 8).is_none());
    }

    #[test]
    fn a_nan_reaches_the_output() {
        let mut k = random(40 * 16, 7);
        k[5 * 16 + 3] = f32::NAN;
        let kv = pack_kv(&k, &random(40 * 16, 8), 40, 1, 16, 16).unwrap();
        for isa in Isa::available() {
            let got = attention_on(isa, Shape { rows: 3, heads: 1, dk: 16, dv: 16, scale: 0.25 }, &kv, &random(48, 9), |_| vec![(0, 40)], |_| 0, None);
            assert!(got.iter().all(|x| x.is_nan()), "{isa:?}");
        }
    }

    /// A kernel inside a tile must not spread over the pool again.
    #[test]
    fn tiles_share_the_pool_and_run_serial() {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        let seen = std::sync::Mutex::new(Vec::new());
        let rows = 64 * Q_TILE;
        let kv = pack_kv(&vec![0.5; 512 * 16], &vec![0.5; 512 * 16], 512, 1, 16, 16).unwrap();
        pool.install(|| {
            attention(Shape { rows, heads: 1, dk: 16, dv: 16, scale: 0.25 }, &kv, &vec![0.5; rows * 16], |r| {
                if r % Q_TILE == 0 {
                    std::thread::sleep(std::time::Duration::from_micros(200));
                }
                seen.lock().unwrap().push((crate::cpu_spin::is_serial(), rayon::current_thread_index()));
                vec![(0, 512)]
            }, |_| 0, None)
        });
        let seen = seen.into_inner().unwrap();
        assert_eq!(seen.len(), rows);
        assert!(seen.iter().all(|s| s.0), "a tile ran without the serial flag");
        assert!(seen.iter().map(|s| s.1).collect::<std::collections::HashSet<_>>().len() > 1, "one thread ran every tile");
    }

    /// Rate of every kernel: `cargo test --release kernel_rate -- --ignored --nocapture`.
    #[test]
    #[ignore = "a measurement"]
    fn kernel_rate() {
        for threads in [1, 4] {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            for isa in Isa::available() {
                for dk in [16, 64, 128] {
                    for (rows, causal) in [(512, false), (512, true), (2048, false), (2048, true)] {
                        let kv = pack_kv(&random(rows * dk, 1), &random(rows * dk, 2), rows, 1, dk, dk).unwrap();
                        let q = random(rows * dk, 3);
                        let shape = Shape { rows, heads: 1, dk, dv: dk, scale: 0.1 };
                        let mut best = f64::MAX;
                        for _ in 0..12 {
                            let t = std::time::Instant::now();
                            pool.install(|| std::hint::black_box(attention_on(isa, shape, &kv, &q, |r| vec![(0, if causal { r + 1 } else { rows })], |_| 0, None)));
                            best = best.min(t.elapsed().as_secs_f64());
                        }
                        let pairs = if causal { rows * (rows + 1) / 2 } else { rows * rows };
                        println!("{threads} threads {isa:?} dk {dk:3} rows {rows:4} causal {causal:5}: {:6.1} GFLOP/s, {:.3} ms", (pairs * 4 * dk) as f64 / best / 1e9, best * 1e3);
                    }
                }
            }
        }
    }
}
