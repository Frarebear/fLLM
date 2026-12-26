//! Bidirectional attention of the LAYA/ModernBERT encoder on the shared kernel
//! (`crate::decision_attn_kernel`): the symmetric window of the local layers, or everything for the
//! global ones. The general encoder keeps its row loop, because its positions can have gaps
//! (media rows).

/// Scoped bidirectional attention: rows attend only within their own prompt
/// (`scopes[i] == scopes[j]`) and, for local layers, within the sliding window
/// of local positions. `positions[i]` is the position inside its prompt.
#[allow(clippy::too_many_arguments)]
pub(crate) fn blocked_scoped_attention(q: &[f32], k: &[f32], v: &[f32], positions: &[usize], scopes: &[usize], hidden: usize, heads: usize, kv_heads: usize, global: bool, sliding_half: usize) -> Option<Vec<f32>> {
    use crate::decision_attn_kernel::{attention, pack_kv, Shape};
    if heads == 0 || hidden == 0 || !hidden.is_multiple_of(heads) {
        return None;
    }
    let dim = hidden / heads;
    if dim == 0 {
        return None;
    }
    let kv_width = kv_heads * dim;
    if kv_heads == 0 || kv_heads > heads {
        return None;
    }
    let group = (heads / kv_heads).max(1);
    let count = q.len() / hidden;
    if count == 0 || k.len() < count * kv_width || v.len() < count * kv_width || positions.len() != count || scopes.len() != count {
        return None;
    }
    let scale = 1.0 / (dim as f32).sqrt();
    // Scope runs: contiguous runs of equal scope. A row sees its own run
    // (clipped by the local window when not global).
    let mut runs: Vec<(usize, usize, usize)> = Vec::new();
    {
        let mut j = 0usize;
        while j < count {
            let mut e = j + 1;
            while e < count && scopes[e] == scopes[j] {
                e += 1;
            }
            runs.push((scopes[j], j, e));
            j = e;
        }
    }
    let run_of = |row: usize| -> (usize, usize) {
        runs.iter().find(|&&(s, a, b)| s == scopes[row] && row >= a && row < b).map(|&(_, a, b)| (a, b)).unwrap_or((0, 0))
    };
    let ranges_of = |row: usize| -> Vec<(usize, usize)> {
        let (a, b) = run_of(row);
        if global {
            vec![(a, b)]
        } else {
            let p = positions[row];
            // Keys in the run whose local position is within sliding_half.
            // Positions are non-decreasing inside a prompt (the caller pads
            // or packs one prompt per run), so the visible set is one run.
            let mut lo = a;
            while lo < b && positions[lo] + sliding_half < p {
                lo += 1;
            }
            let mut hi = b;
            while hi > lo && positions[hi - 1] > p + sliding_half {
                hi -= 1;
            }
            if hi > lo { vec![(lo, hi)] } else { Vec::new() }
        }
    };
    let kv = pack_kv(k, v, count, kv_heads, dim, dim)?;
    let head_map = |h: usize| (h / group).min(kv_heads - 1);
    Some(attention(Shape { rows: count, heads, dk: dim, dv: dim, scale }, &kv, q, ranges_of, head_map, None))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compute::dot;

    #[test]
    fn blocked_modern_matches_the_row_loop() {
        let (count, hidden, heads) = (50usize, 32usize, 2usize);
        let dim = hidden / heads;
        let mut seed = 0x8765_4321u32;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed % 2000) as f32 / 1000.0 - 1.0
        };
        let q: Vec<f32> = (0..count * hidden).map(|_| next()).collect();
        let k: Vec<f32> = (0..count * hidden).map(|_| next()).collect();
        let v: Vec<f32> = (0..count * hidden).map(|_| next()).collect();
        let scale = 1.0 / (dim as f32).sqrt();
        for (global, half) in [(true, 0usize), (false, 4usize), (false, 1000usize)] {
            let pos: Vec<usize> = (0..count).collect();
            let got = blocked_scoped_attention(&q, &k, &v, &pos, &vec![0usize; count], hidden, heads, heads, global, half).expect("blocked");
            let mut worst = 0.0f32;
            for i in 0..count {
                for h in 0..heads {
                    let base = h * dim;
                    let (lo, hi) = if global { (0, count) } else { (i.saturating_sub(half), (i + half + 1).min(count)) };
                    let mut m = f32::NEG_INFINITY;
                    let mut sum = 0.0f32;
                    let mut acc = vec![0.0f32; dim];
                    for j in lo..hi {
                        let s = dot(&q[i * hidden + base..i * hidden + base + dim], &k[j * hidden + base..j * hidden + base + dim]) * scale;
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
                        for d in 0..dim {
                            acc[d] += w * v[j * hidden + base + d];
                        }
                    }
                    for d in 0..dim {
                        let want = if sum > 0.0 { acc[d] / sum } else { 0.0 };
                        worst = worst.max((want - got[i * hidden + base + d]).abs());
                    }
                }
            }
            assert!(worst < 1e-4, "global={global} half={half}: worst {worst}");
        }
        // Scoped prompts: two packed prompts must not see each other.
        {
            let pos: Vec<usize> = [0..25, 0..25].into_iter().flatten().collect();
            let scopes: Vec<usize> = [vec![0usize; 25], vec![1usize; 25]].concat();
            let got = blocked_scoped_attention(&q, &k, &v, &pos, &scopes, hidden, heads, heads, false, 4).expect("blocked");
            let mut worst = 0.0f32;
            for i in 0..count {
                for h in 0..heads {
                    let base = h * dim;
                    let lo = pos[i].saturating_sub(4);
                    let hi = (pos[i] + 5).min(25);
                    let start_row = scopes[i] * 25;
                    let mut m = f32::NEG_INFINITY;
                    let mut sum = 0.0f32;
                    let mut acc = vec![0.0f32; dim];
                    for j in start_row + lo..start_row + hi {
                        let s = dot(&q[i * hidden + base..i * hidden + base + dim], &k[j * hidden + base..j * hidden + base + dim]) * scale;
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
                        for d in 0..dim {
                            acc[d] += w * v[j * hidden + base + d];
                        }
                    }
                    for d in 0..dim {
                        let want = if sum > 0.0 { acc[d] / sum } else { 0.0 };
                        worst = worst.max((want - got[i * hidden + base + d]).abs());
                    }
                }
            }
            assert!(worst < 1e-4, "scoped: worst {worst}");
        }
    }

    /// Grouped KV heads: query heads share KV heads (h / group), as llama.cpp repeats them.
    #[test]
    fn blocked_scoped_attention_groups_kv_heads() {
        let (count, hidden, heads, kv_heads) = (40usize, 64usize, 4usize, 2usize);
        let dim = hidden / heads;
        let kv_width = kv_heads * dim;
        let group = heads / kv_heads;
        let mut seed = 0x1357_9bdfu32;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed % 2000) as f32 / 1000.0 - 1.0
        };
        let q: Vec<f32> = (0..count * hidden).map(|_| next()).collect();
        let k: Vec<f32> = (0..count * kv_width).map(|_| next()).collect();
        let v: Vec<f32> = (0..count * kv_width).map(|_| next()).collect();
        let pos: Vec<usize> = (0..count).collect();
        let got = blocked_scoped_attention(&q, &k, &v, &pos, &vec![0usize; count], hidden, heads, kv_heads, true, 0).expect("blocked");
        let scale = 1.0 / (dim as f32).sqrt();
        let mut worst = 0.0f32;
        for i in 0..count {
            for h in 0..heads {
                let kh = (h / group).min(kv_heads - 1);
                let base = h * dim;
                let kbase = kh * dim;
                let mut m = f32::NEG_INFINITY;
                let mut sum = 0.0f32;
                let mut acc = vec![0.0f32; dim];
                for j in 0..count {
                    let s = dot(&q[i * hidden + base..i * hidden + base + dim], &k[j * kv_width + kbase..j * kv_width + kbase + dim]) * scale;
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
                    for d in 0..dim {
                        acc[d] += w * v[j * kv_width + kbase + d];
                    }
                }
                for d in 0..dim {
                    let want = if sum > 0.0 { acc[d] / sum } else { 0.0 };
                    worst = worst.max((want - got[i * hidden + base + d]).abs());
                }
            }
        }
        assert!(worst < 1e-4, "grouped kv: worst {worst}");
    }
}
