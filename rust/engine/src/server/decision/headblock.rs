//! The plain pre-norm transformer block and scorer shared by the LAYA and LFM2-d1-omni heads.
use super::common::{has_tensor, rows_of, tensor, HeadNorm};
use crate::compute::Linear;
use fllm_gguf_probe::MappedGguf;

/// One plain pre-norm transformer block of a decision head (biases everywhere, no rotary).
pub struct HeadBlock {
    pub attn_norm: HeadNorm,
    pub qkv: Linear,
    pub out: Linear,
    pub ffn_norm: HeadNorm,
    pub up: Linear,
    pub down: Linear,
    pub heads: usize,
    pub kv_heads: usize,
}

impl HeadBlock {
    pub fn load(mapping: &MappedGguf, layer: usize, hidden: usize, ff: usize, heads: usize, kv_heads: usize, eps: f32) -> Result<Self, String> {
        let p = format!("blk.{layer}");
        let attn_norm = HeadNorm::load(mapping, &format!("{p}.attn_norm"), hidden, eps)?;
        let ffn_norm = HeadNorm::load(mapping, &format!("{p}.ffn_norm"), hidden, eps)?;
        let qkv_rows = rows_of(mapping, &format!("{p}.attn_qkv.weight")).ok_or_else(|| format!("missing {p}.attn_qkv.weight"))?;
        let qkv = Linear::load(mapping, &format!("{p}.attn_qkv"), qkv_rows, hidden)?.fast();
        let out = Linear::load(mapping, &format!("{p}.attn_output"), hidden, heads * (hidden / heads.max(1)))?.fast();
        let up = Linear::load(mapping, &format!("{p}.ffn_up"), ff, hidden)?.fast();
        let down = Linear::load(mapping, &format!("{p}.ffn_down"), hidden, ff)?.fast();
        Ok(Self { attn_norm, qkv, out, ffn_norm, up, down, heads, kv_heads })
    }

    /// Run the block over `x` (`rows x hidden`), full attention without rotary.
    pub fn forward(&self, x: &[f32]) -> Result<Vec<f32>, String> {
        let hidden = self.attn_norm.weight.len();
        let rows = x.len() / hidden;
        let head_dim = hidden / self.heads.max(1);
        let mut h = x.to_vec();
        self.attn_norm.apply(&mut h);
        let qkv = self.qkv.forward(&h)?;
        let q_n = self.heads * head_dim;
        let kv_n = self.kv_heads * head_dim;
        // The fused tensor may be wider than q + k + v (a real checkpoint stores exactly
        // that many rows; a padded one carries extra rows llama.cpp never reads). The row
        // stride is the tensor's own width, so rows after the first stay aligned.
        let stride = self.qkv.rows;
        if stride < q_n + 2 * kv_n {
            return Err("decision head attn_qkv is narrower than its head geometry".into());
        }
        let scale = 1.0 / (head_dim as f32).sqrt();
        let heads = self.heads;
        let kv_heads = self.kv_heads;
        let attn = {
            // Blocked form when the head dim fits: same visibility (full), same math.
            let blocked = (head_dim.is_multiple_of(8) && rows > 1).then(|| {
                let q_all: Vec<f32> = (0..rows).flat_map(|r| qkv[r * stride..r * stride + q_n].to_vec()).collect();
                let k_all: Vec<f32> = (0..rows).flat_map(|r| qkv[r * stride + q_n..r * stride + q_n + kv_n].to_vec()).collect();
                let v_all: Vec<f32> = (0..rows).flat_map(|r| qkv[r * stride + q_n + kv_n..r * stride + q_n + 2 * kv_n].to_vec()).collect();
                blocked_head_attention(&q_all, &k_all, &v_all, heads, kv_heads, head_dim, scale)
            });
            match blocked {
                Some(Some(a)) => a,
                _ => {
            use rayon::prelude::*;
            // Inside the pool install the rows are already shared between its workers:
            // a nested collector would only contend with them.
            (0..rows)
                .into_par_iter()
                .map(|r| crate::cpu_spin::serial(|| {
                    let mut orow = vec![0.0f32; q_n];
                    let qrow = &qkv[r * stride..r * stride + q_n];
                    for head in 0..heads {
                        let kh = (head * kv_heads / heads.max(1)).min(kv_heads.saturating_sub(1));
                        let qh = &qrow[head * head_dim..(head + 1) * head_dim];
                        let dest = &mut orow[head * head_dim..(head + 1) * head_dim];
                        // Online softmax in one pass (no score vector).
                        let mut m = f32::NEG_INFINITY;
                        let mut sum = 0.0f32;
                        let mut acc = vec![0.0f32; head_dim];
                        for j in 0..rows {
                            let base = j * stride;
                            let score = crate::compute::dot(qh, &qkv[base + q_n + kh * head_dim..base + q_n + (kh + 1) * head_dim]) * scale;
                            if score > m {
                                let rescale = if m == f32::NEG_INFINITY { 0.0 } else { (m - score).exp() };
                                for a in &mut acc {
                                    *a *= rescale;
                                }
                                sum *= rescale;
                                m = score;
                            }
                            let w = (score - m).exp();
                            sum += w;
                            let vrow = &qkv[base + q_n + kv_n + kh * head_dim..base + q_n + kv_n + (kh + 1) * head_dim];
                            for d in 0..head_dim {
                                acc[d] += w * vrow[d];
                            }
                        }
                        if sum > 0.0 {
                            for d in 0..head_dim {
                                dest[d] = acc[d] / sum;
                            }
                        }
                    }
                    orow
                }))
                .collect::<Vec<_>>()
                .concat()
                }
            }
        };
        let mut y = x.to_vec();
        let o = self.out.forward(&attn)?;
        crate::compute::add(&mut y, &o);
        let mut m = y.clone();
        self.ffn_norm.apply(&mut m);
        let up = self.up.forward(&m)?;
        let mut gated = Vec::with_capacity(up.len());
        for v in up {
            gated.push(v.max(0.0));
        }
        let d = self.down.forward(&gated)?;
        crate::compute::add(&mut y, &d);
        Ok(y)
    }
}

/// Scorer of a decision head: `LN -> cls -> gelu-erf -> cls.output`.
pub struct Scorer {
    pub norm: HeadNorm,
    pub dense: Linear,
    pub out: Linear,
    pub out_bias: Vec<f32>,
    /// Bias lives inside `out` when it was loaded with `Linear::load` (multi-output files).
    pub out_has_bias: bool,
    pub outputs: usize,
}

impl Scorer {
    pub fn load(mapping: &MappedGguf, hidden: usize, eps: f32) -> Result<Self, String> {
        let norm = HeadNorm::load(mapping, "cls.norm", hidden, eps)?;
        let dense = Linear::load(mapping, "cls", hidden, hidden)?.fast();
        tensor(mapping, "cls.bias")?;
        // `cls.output.weight` is `[hidden]` for one output and `[hidden, 3]` for three.
        let out_info = mapping.index().tensors.iter().find(|t| t.name == "cls.output.weight").ok_or("missing cls.output.weight")?;
        let outputs = if out_info.dimensions.len() == 1 {
            1
        } else {
            usize::try_from(*out_info.dimensions.get(1).ok_or("invalid cls.output dimensions")?)
                .map_err(|_| "invalid cls.output dimensions".to_string())?
        };
        let (out, out_has_bias) = if out_info.dimensions.len() == 1 {
            let w = tensor(mapping, "cls.output.weight")?;
            if w.len() != hidden {
                return Err("invalid cls.output dimensions".into());
            }
            (Linear::from_parts(crate::compute::Tensor { shape: vec![hidden, 1], data: w }, 1, hidden, None)?.fast(), false)
        } else {
            (Linear::load(mapping, "cls.output", outputs, hidden)?.fast(), true)
        };
        let out_bias = if has_tensor(mapping, "cls.output.bias") { tensor(mapping, "cls.output.bias")? } else { vec![0.0; outputs] };
        if out_bias.len() != outputs {
            return Err("invalid decision scorer dimensions".into());
        }
        Ok(Self { norm, dense, out, out_bias, out_has_bias, outputs })
    }

    pub fn forward(&self, x: &[f32]) -> Result<Vec<f32>, String> {
        let mut h = x.to_vec();
        self.norm.apply(&mut h);
        let mut d = self.dense.forward(&h)?;
        for v in &mut d {
            *v = crate::rust_decoder::gelu_erf_pub(*v);
        }
        let mut o = self.out.forward(&d)?;
        if !self.out_has_bias {
            for (v, b) in o.iter_mut().zip(self.out_bias.iter()) {
                *v += b;
            }
        }
        Ok(o)
    }
}

/// A loaded decision head (LAYA or LFM2-d1-omni): blocks plus scorer plus token-type rows.
pub struct DecisionHead {
    pub blocks: Vec<HeadBlock>,
    pub scorer: Scorer,
    /// Token-type embedding rows (`hidden x n_types`), row-major by type.
    pub token_types: Vec<f32>,
    pub hidden: usize,
    pub outputs: usize,
    /// The process decision pool the head runs on (see `cpu_threads::decision_pool`).
    pub pool: std::sync::Arc<rayon::ThreadPool>,
}

impl DecisionHead {
    pub fn load(mapping: &MappedGguf, first_layer: usize, layers: usize, hidden: usize, heads: usize, kv_heads: usize, eps: f32) -> Result<Self, String> {
        let mut blocks = Vec::with_capacity(layers);
        for k in 0..layers {
            let layer = first_layer + k;
            let ff_up_rows = rows_of(mapping, &format!("blk.{layer}.ffn_up.weight")).ok_or_else(|| format!("missing blk.{layer}.ffn_up.weight"))?;
            blocks.push(HeadBlock::load(mapping, layer, hidden, ff_up_rows, heads, kv_heads, eps)?);
        }
        let scorer = Scorer::load(mapping, hidden, eps)?;
        let outputs = scorer.outputs;
        let token_types = if has_tensor(mapping, "token_types.weight") {
            tensor(mapping, "token_types.weight")?
        } else {
            Vec::new()
        };
        let pool = crate::cpu_threads::decision_pool()?;
        Ok(Self { blocks, scorer, token_types, hidden, outputs, pool })
    }

    /// Run the head for question type `column` (0 = choice, 1 = score, 2 = noul in llama.cpp order):
    /// add the type row, run the blocks, score. Returns `rows x outputs`.
    /// Runs on the process decision pool, so the thread choice holds here too.
    pub fn forward_type(&self, hidden_rows: &[f32], column: usize) -> Result<Vec<f32>, String> {
        self.pool.install(|| self.forward_type_pooled(hidden_rows, column))
    }

    fn forward_type_pooled(&self, hidden_rows: &[f32], column: usize) -> Result<Vec<f32>, String> {
        let rows = hidden_rows.len() / self.hidden;
        let mut x = hidden_rows.to_vec();
        if !self.token_types.is_empty() {
            let n_types = self.token_types.len() / self.hidden;
            if column >= n_types {
                return Err("decision question type outside the token-type table".into());
            }
            let row = &self.token_types[column * self.hidden..(column + 1) * self.hidden];
            for r in 0..rows {
                for d in 0..self.hidden {
                    x[r * self.hidden + d] += row[d];
                }
            }
        }
        for block in &self.blocks {
            x = block.forward(&x)?;
        }
        self.scorer.forward(&x)
    }
}


/// Full (non-causal, no rotary) blocked attention of one decision-head block
/// on the shared kernel (`crate::decision_attn_kernel`): K/V packed once per
/// KV head, every key visible to every row (one range per row).
/// `q` is `rows x heads*dim`, `k`/`v` are `rows x kv_heads*dim`.
pub(crate) fn blocked_head_attention(q: &[f32], k: &[f32], v: &[f32], heads: usize, kv_heads: usize, dim: usize, scale: f32) -> Option<Vec<f32>> {
    use crate::decision_attn_kernel::{attention, pack_kv, Shape};
    if heads == 0 || kv_heads == 0 || dim == 0 {
        return None;
    }
    let rows = q.len() / (heads * dim);
    if rows == 0 || k.len() < rows * kv_heads * dim || v.len() < rows * kv_heads * dim {
        return None;
    }
    let kv = pack_kv(k, v, rows, kv_heads, dim, dim)?;
    // The head-to-kv-head map of llama.cpp: proportional and clamped, equal to `h / group` only
    // when the head counts divide.
    let head_map = |h: usize| (h * kv_heads / heads).min(kv_heads - 1);
    Some(attention(Shape { rows, heads, dk: dim, dv: dim, scale }, &kv, q, |_| vec![(0, rows)], head_map, None))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compute::dot;

    /// The blocked head attention must equal the scalar row loop of
    /// `HeadBlock::forward`, including the proportional head-to-kv-head map for
    /// head counts that do not divide evenly (llama.cpp's repeat map).
    #[test]
    fn blocked_head_attention_matches_the_scalar_loop() {
        for (heads, kv_heads) in [(4usize, 2usize), (4, 4), (3, 2), (5, 2), (2, 1)] {
            let (rows, dim) = (37usize, 16usize);
            let mut seed = 0x2545_u32 + (heads * 31 + kv_heads) as u32;
            let mut next = move || {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                (seed % 2000) as f32 / 1000.0 - 1.0
            };
            let q: Vec<f32> = (0..rows * heads * dim).map(|_| next()).collect();
            let k: Vec<f32> = (0..rows * kv_heads * dim).map(|_| next()).collect();
            let v: Vec<f32> = (0..rows * kv_heads * dim).map(|_| next()).collect();
            let scale = 1.0 / (dim as f32).sqrt();
            let got = blocked_head_attention(&q, &k, &v, heads, kv_heads, dim, scale).expect("blocked");
            let mut worst = 0.0f32;
            for r in 0..rows {
                for head in 0..heads {
                    let kh = (head * kv_heads / heads.max(1)).min(kv_heads.saturating_sub(1));
                    let qh = &q[r * heads * dim + head * dim..r * heads * dim + head * dim + dim];
                    let mut m = f32::NEG_INFINITY;
                    let mut sum = 0.0f32;
                    let mut acc = vec![0.0f32; dim];
                    for j in 0..rows {
                        let s = dot(qh, &k[j * kv_heads * dim + kh * dim..j * kv_heads * dim + kh * dim + dim]) * scale;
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
                            acc[d] += w * v[j * kv_heads * dim + kh * dim + d];
                        }
                    }
                    for d in 0..dim {
                        let want = if sum > 0.0 { acc[d] / sum } else { 0.0 };
                        worst = worst.max((want - got[r * heads * dim + head * dim + d]).abs());
                    }
                }
            }
            assert!(worst < 1e-4, "heads={heads} kv={kv_heads}: worst {worst}");
        }
    }
}

    /// A fused `attn_qkv` wider than q + k + v (extra rows llama.cpp never reads) must
    /// not shift the rows after the first: the stride is the tensor width.
    #[test]
    fn head_block_reads_qkv_with_the_tensor_stride() {
        let hidden = 32usize;
        let heads = 4usize;
        let kv_heads = 2usize;
        let head_dim = 8usize;
        let ff = 64usize;
        let eps = 1e-5f32;
        let mut seed = 0x9e37_u32;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed % 2000) as f32 / 1000.0 - 1.0
        };
        let mut norm = |w: &mut Vec<f32>, b: &mut Vec<f32>| {
            for _ in 0..hidden {
                w.push(1.0 + next() * 0.1);
                b.push(next() * 0.05);
            }
        };
        let (mut aw, mut ab, mut fw, mut fb) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        norm(&mut aw, &mut ab);
        norm(&mut fw, &mut fb);
        let qkv_wide = 96usize;
        let qkv_weights: Vec<f32> = (0..qkv_wide * hidden).map(|_| next() * 0.3).collect();
        let qkv_bias: Vec<f32> = (0..qkv_wide).map(|_| next() * 0.1).collect();
        let out_weights: Vec<f32> = (0..hidden * hidden).map(|_| next() * 0.3).collect();
        let out_bias: Vec<f32> = (0..hidden).map(|_| next() * 0.1).collect();
        let up_weights: Vec<f32> = (0..ff * hidden).map(|_| next() * 0.3).collect();
        let up_bias: Vec<f32> = (0..ff).map(|_| next() * 0.1).collect();
        let down_weights: Vec<f32> = (0..hidden * ff).map(|_| next() * 0.3).collect();
        let down_bias: Vec<f32> = (0..hidden).map(|_| next() * 0.1).collect();
        let mk = |rows: usize, cols: usize, data: Vec<f32>, bias: Vec<f32>| {
            Linear::from_parts(crate::compute::Tensor { shape: vec![cols, rows], data }, rows, cols, Some(bias)).expect("linear")
        };
        let block = HeadBlock {
            attn_norm: HeadNorm { weight: aw, bias: ab, eps },
            qkv: mk(qkv_wide, hidden, qkv_weights.clone(), qkv_bias.clone()),
            out: mk(hidden, hidden, out_weights, out_bias),
            ffn_norm: HeadNorm { weight: fw, bias: fb, eps },
            up: mk(ff, hidden, up_weights, up_bias),
            down: mk(hidden, ff, down_weights, down_bias),
            heads,
            kv_heads,
        };
        let rows = 5usize;
        let x: Vec<f32> = (0..rows * hidden).map(|_| next() * 0.5).collect();
        let got = block.forward(&x).expect("forward");
        // Reference: the same block with the tensor cut to its used width (64 rows).
        let used = heads * head_dim + 2 * kv_heads * head_dim;
        let cut = |data: &[f32]| data[..used * hidden].to_vec();
        let block_cut = HeadBlock {
            attn_norm: HeadNorm { weight: block.attn_norm.weight.clone(), bias: block.attn_norm.bias.clone(), eps },
            qkv: mk(used, hidden, cut(&qkv_weights), qkv_bias[..used].to_vec()),
            out: mk(hidden, hidden, block.out.weight.data.clone(), block.out.bias.clone().unwrap()),
            ffn_norm: HeadNorm { weight: block.ffn_norm.weight.clone(), bias: block.ffn_norm.bias.clone(), eps },
            up: mk(ff, hidden, block.up.weight.data.clone(), block.up.bias.clone().unwrap()),
            down: mk(hidden, ff, block.down.weight.data.clone(), block.down.bias.clone().unwrap()),
            heads,
            kv_heads,
        };
        let want = block_cut.forward(&x).expect("forward cut");
        let worst = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(worst < 1e-5, "wide fused qkv shifts later rows: worst {worst}");
    }
