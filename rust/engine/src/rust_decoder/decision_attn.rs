//! Whole-prompt attention of the decision passes: which keys a row sees, as ranges, on the shared
//! kernel (`crate::decision_attn_kernel`).

/// Visible key range `[lo, hi)` of query row `i` before scopes are applied.
fn range_of(kind: super::decision_pass::PassKind, i: usize, rows: usize, is_swa: bool, swa_window: Option<usize>) -> (usize, usize) {
    use super::decision_pass::PassKind;
    let causal = match kind {
        PassKind::Lfm3 => is_swa,
        PassKind::ClefBackbone | PassKind::ClefOmniBackbone | PassKind::CausalBackbone => true,
        PassKind::Qwen35NonCausal | PassKind::Mistral3 | PassKind::Lfm2OmniBackbone | PassKind::Dense => false,
    };
    let hi = if causal { i + 1 } else { rows };
    let lo = if is_swa {
        swa_window.map_or(0, |w| i.saturating_sub(w.saturating_sub(1)))
    } else {
        0
    };
    (lo, hi.min(rows))
}

/// Visible key ranges of query row `abs_i` (absolute position) inside
/// `[0, krows)`: the causal/SWA range clipped by the scope runs that row
/// can see. Scope runs: a row with scope `g > 0` sees scope-0 keys and its
/// own scope; a row with scope 0 sees every scope (the packed-set rule).
/// Ranges are sorted and non-overlapping; computing them costs O(runs) per
/// row, paid once per layer, never per pair.
pub(crate) fn visible_ranges(kind: super::decision_pass::PassKind, abs_i: usize, krows: usize, scopes: &[i32], is_swa: bool, swa_window: Option<usize>) -> Vec<(usize, usize)> {
    let (lo0, hi0) = range_of(kind, abs_i, krows, is_swa, swa_window);
    if scopes.is_empty() || is_swa || hi0 <= lo0 {
        return if hi0 > lo0 { vec![(lo0, hi0)] } else { Vec::new() };
    }
    let gi = if abs_i < scopes.len() { scopes[abs_i] } else { 0 };
    if gi == 0 {
        return vec![(lo0, hi0)];
    }
    // Own-scope and scope-0 runs inside [lo0, hi0), merged in order.
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut j = lo0;
    let hi_c = hi0.min(scopes.len());
    while j < hi_c {
        let g = scopes[j];
        let mut e = j + 1;
        while e < hi_c && scopes[e] == g {
            e += 1;
        }
        if g == 0 || g == gi {
            if let Some(last) = runs.last_mut() {
                if last.1 == j {
                    last.1 = e;
                    j = e;
                    continue;
                }
            }
            runs.push((j, e));
        }
        j = e;
    }
    if hi0 > scopes.len() && gi != 0 {
        // Keys beyond the scope table: scope_visible treats them as scope 0.
        let a = hi0.min(krows).max(scopes.len());
        let b = hi0.min(krows);
        if b > a {
            if let Some(last) = runs.last_mut() {
                if last.1 == a {
                    last.1 = b;
                    return runs;
                }
            }
            runs.push((a, b));
        }
    }
    runs
}

/// Attention of the prompt's query rows over its key rows. `offset` is the position of the first
/// query row: keys before it come from a cached start. `None` when the sizes do not fit together.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prompt_attention(
    kind: super::decision_pass::PassKind,
    layer: usize,
    cfg: &crate::config::ModelConfig,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    heads: usize,
    kv_heads: usize,
    dk: usize,
    dv: usize,
    scopes: &[i32],
    is_swa: bool,
    swa_window: Option<usize>,
    offset: usize,
) -> Option<Vec<f32>> {
    use crate::decision_attn_kernel::{attention, pack_kv, Bias, Shape};
    if dk == 0 || heads == 0 || kv_heads == 0 || !heads.is_multiple_of(kv_heads) {
        return None;
    }
    let (rows, keys) = (q.len() / (heads * dk), k.len() / (kv_heads * dk));
    let kv = pack_kv(k, v, keys, kv_heads, dk, dv)?;
    let scale = cfg.layer_attention_scale(layer).unwrap_or_else(|| 1.0 / (dk as f32).sqrt());
    let alibi = cfg.alibi_slopes.as_ref().map(|slopes| {
        move |row: usize, head: usize, key: usize| -slopes[head.min(slopes.len() - 1)] * (offset + row).abs_diff(key) as f32
    });
    let ranges_of = |row: usize| visible_ranges(kind, offset + row, keys, scopes, is_swa, swa_window);
    Some(attention(Shape { rows, heads, dk, dv, scale }, &kv, q, ranges_of, |h| h / (heads / kv_heads), alibi.as_ref().map(|b| b as Bias)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compute::dot;
    use crate::rust_decoder::decision_pass::{visible, PassKind};

    #[allow(clippy::too_many_arguments)]
    fn scalar_row(kind: PassKind, h: usize, q: &[f32], k: &[f32], v: &[f32], heads: usize, kv_heads: usize, dk: usize, dv: usize, i: usize, scale: f32) -> Vec<f32> {
        let group = heads / kv_heads.max(1);
        let kh = h / group.max(1);
        let qrow = &q[(i * heads + h) * dk..(i * heads + h) * dk + dk];
        let rows = q.len() / (heads * dk);
        let mut m = f32::NEG_INFINITY;
        let mut sum = 0.0f32;
        let mut acc = vec![0.0f32; dv];
        for j in 0..rows {
            if !visible(kind, i, j, &[], false, None) {
                continue;
            }
            let krow = &k[(j * kv_heads + kh) * dk..(j * kv_heads + kh) * dk + dk];
            let s = dot(qrow, krow) * scale;
            if s > m {
                let f = if m == f32::NEG_INFINITY { 0.0 } else { (m - s).exp() };
                for a in &mut acc {
                    *a *= f;
                }
                sum *= f;
                m = s;
            }
            let w = (s - m).exp();
            sum += w;
            let vrow = &v[(j * kv_heads + kh) * dv..(j * kv_heads + kh) * dv + dv];
            for d in 0..dv {
                acc[d] += w * vrow[d];
            }
        }
        if sum > 0.0 {
            for a in &mut acc {
                *a /= sum;
            }
        }
        acc
    }

    #[test]
    fn blocked_matches_the_scalar_row_loop() {
        // Deterministic pseudo-random Q/K/V.
        let (rows, heads, kv_heads, dk, dv) = (70usize, 4usize, 2usize, 16usize, 16usize);
        let mut seed = 0x1234_5678u32;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed % 2000) as f32 / 1000.0 - 1.0
        };
        let q: Vec<f32> = (0..rows * heads * dk).map(|_| next()).collect();
        let k: Vec<f32> = (0..rows * kv_heads * dk).map(|_| next()).collect();
        let v: Vec<f32> = (0..rows * kv_heads * dv).map(|_| next()).collect();
        let cfg = crate::config::tests_support::minimal();
        for kind in [PassKind::Dense, PassKind::CausalBackbone, PassKind::Lfm3] {
            let got = prompt_attention(kind, 0, &cfg, &q, &k, &v, heads, kv_heads, dk, dv, &[], false, None, 0).expect("blocked");
            let scale = 1.0 / (dk as f32).sqrt();
            let mut worst = 0.0f32;
            for i in 0..rows {
                for h in 0..heads {
                    let want = scalar_row(kind, h, &q, &k, &v, heads, kv_heads, dk, dv, i, scale);
                    let have = &got[(i * heads + h) * dv..(i * heads + h) * dv + dv];
                    for (a, b) in want.iter().zip(have) {
                        worst = worst.max((a - b).abs());
                    }
                }
            }
            assert!(worst < 1e-4, "{kind:?}: worst {worst}");
        }
    }

    #[test]
    fn blocked_matches_with_packed_scopes() {
        use crate::rust_decoder::decision_pass::PassKind;
        let (rows, heads, kv_heads, dk, dv) = (40usize, 2usize, 1usize, 16usize, 16usize);
        let mut seed = 0x9e37_79b9u32;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed % 2000) as f32 / 1000.0 - 1.0
        };
        let q: Vec<f32> = (0..rows * heads * dk).map(|_| next()).collect();
        let k: Vec<f32> = (0..rows * kv_heads * dk).map(|_| next()).collect();
        let v: Vec<f32> = (0..rows * kv_heads * dv).map(|_| next()).collect();
        // prompt 0: rows 0..20 scope 0 (shared head), prompt 1: rows 20..40 scope 1.
        let scopes: Vec<i32> = [vec![0i32; 20], vec![1i32; 20]].concat();
        let cfg = crate::config::tests_support::minimal();
        let got = prompt_attention(PassKind::Lfm3, 0, &cfg, &q, &k, &v, heads, kv_heads, dk, dv, &scopes, false, None, 0).expect("blocked");
        // Oracle: row i in scope 1 sees scopes 0 and 1; row in scope 0 sees all.
        let scale = 1.0 / (dk as f32).sqrt();
        let mut worst = 0.0f32;
        for i in 0..rows {
            for h in 0..heads {
                let qrow = &q[(i * heads + h) * dk..(i * heads + h) * dk + dk];
                let mut m = f32::NEG_INFINITY;
                let mut sum = 0.0f32;
                let mut acc = vec![0.0f32; dv];
                for j in 0..rows {
                    let (g0, g1) = (scopes[j], scopes[i]);
                    if g0 != 0 && g1 != 0 && g0 != g1 {
                        continue;
                    }
                    let krow = &k[(j * kv_heads) * dk..(j * kv_heads) * dk + dk];
                    let s = dot(qrow, krow) * scale;
                    if s > m {
                        let f = if m == f32::NEG_INFINITY { 0.0 } else { (m - s).exp() };
                        for a in &mut acc { *a *= f; }
                        sum *= f;
                        m = s;
                    }
                    let w = (s - m).exp();
                    sum += w;
                    let vrow = &v[(j * kv_heads) * dv..(j * kv_heads) * dv + dv];
                    for d in 0..dv { acc[d] += w * vrow[d]; }
                }
                if sum > 0.0 { for a in &mut acc { *a /= sum; } }
                let have = &got[(i * heads + h) * dv..(i * heads + h) * dv + dv];
                for (a, b) in acc.iter().zip(have) { worst = worst.max((a - b).abs()); }
            }
        }
        assert!(worst < 1e-4, "packed scopes: worst {worst}");
    }

    #[test]
    fn blocked_swa_ignores_scopes_like_llama_cpp() {
        use crate::rust_decoder::decision_pass::PassKind;
        let (rows, heads, kv_heads, dk, dv) = (30usize, 2usize, 1usize, 16usize, 16usize);
        let mut seed = 0x51ab_3c9du32;
        let mut next = move || {
            seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
            (seed % 2000) as f32 / 1000.0 - 1.0
        };
        let q: Vec<f32> = (0..rows * heads * dk).map(|_| next()).collect();
        let k: Vec<f32> = (0..rows * kv_heads * dk).map(|_| next()).collect();
        let v: Vec<f32> = (0..rows * kv_heads * dv).map(|_| next()).collect();
        let scopes: Vec<i32> = [vec![0i32; 10], vec![1i32; 10], vec![2i32; 10]].concat();
        let cfg = crate::config::tests_support::minimal();
        let window = 5usize;
        let got = prompt_attention(PassKind::Lfm3, 0, &cfg, &q, &k, &v, heads, kv_heads, dk, dv, &scopes, true, Some(window), 0).expect("blocked");
        let scale = 1.0 / (dk as f32).sqrt();
        let mut worst = 0.0f32;
        for i in 0..rows {
            for h in 0..heads {
                let qrow = &q[(i * heads + h) * dk..(i * heads + h) * dk + dk];
                let lo = i.saturating_sub(window - 1);
                let mut m = f32::NEG_INFINITY; let mut sum = 0.0f32; let mut acc = vec![0.0f32; dv];
                for j in lo..=i.min(rows - 1) {
                    // SWA: causal window only, scopes ignored.
                    let krow = &k[(j * kv_heads) * dk..(j * kv_heads) * dk + dk];
                    let sc = dot(qrow, krow) * scale;
                    if sc > m { let f = if m == f32::NEG_INFINITY { 0.0 } else { (m - sc).exp() }; for a in &mut acc { *a *= f; } sum *= f; m = sc; }
                    let w = (sc - m).exp(); sum += w;
                    let vrow = &v[(j * kv_heads) * dv..(j * kv_heads) * dv + dv];
                    for d in 0..dv { acc[d] += w * vrow[d]; }
                }
                if sum > 0.0 { for a in &mut acc { *a /= sum; } }
                let have = &got[(i * heads + h) * dv..(i * heads + h) * dv + dv];
                for (a, b) in acc.iter().zip(have) { worst = worst.max((a - b).abs()); }
            }
        }
        assert!(worst < 1e-4, "swa scopes ignored: worst {worst}");
    }
}
