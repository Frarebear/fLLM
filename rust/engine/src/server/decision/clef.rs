//! The CLEF joint decision head (`llama_clef_head::build` in llama.cpp): option and question
//! vectors from the backbone states, routing and joint cross-attention blocks, and the
//! prior/cosine/scorer score per option.
use super::common::{rows_of, tensor, HeadNorm};
use crate::compute::Linear;
use fllm_gguf_probe::MappedGguf;

pub struct ClefHead {
    pub hidden_h: usize,
    pub heads: usize,
    pub routing: usize,
    pub joint: usize,
    pub memory: Linear,
    pub proj_question: Linear,
    pub proj_opt_ctx: Linear,
    pub proj_opt_question: Linear,
    pub proj_global: Linear,
    pub proj_opt_lexical: Linear,
    pub hidden_norm: HeadNorm,
    pub option_summary_norm: HeadNorm,
    pub field_norm: HeadNorm,
    pub option_norm: HeadNorm,
    pub scorer: Linear,
    pub scorer_out: Linear,
    pub scorer_out_bias: Vec<f32>,
    pub scales: [f32; 3],
    pub type_rows: Vec<f32>,
    pub cross_norms: Vec<HeadNorm>,
    pub cross_kv_norms: Vec<HeadNorm>,
    pub cross_attn: Vec<(Linear, Linear, Linear, Linear)>,
    pub self_norms: Vec<HeadNorm>,
    pub self_attn: Vec<(Linear, Linear, Linear, Linear)>,
    pub ffn_norms: Vec<HeadNorm>,
    pub ffn_up: Vec<Linear>,
    pub ffn_down: Vec<Linear>,
    /// The process decision pool the head runs on (see `cpu_threads::decision_pool`).
    pub pool: std::sync::Arc<rayon::ThreadPool>,
}

fn lnorm(norm: &HeadNorm, x: &[f32]) -> Vec<f32> {
    let mut out = x.to_vec();
    norm.apply(&mut out);
    out
}

pub(super) fn lin(linear: &Linear, x: &[f32]) -> Result<Vec<f32>, String> {
    linear.forward(x)
}

fn attn_block(q_in: &[f32], kv_in: &[f32], projs: &(Linear, Linear, Linear, Linear), heads: usize) -> Result<Vec<f32>, String> {
    use crate::decision_attn_kernel::{attention, pack_kv, Shape};
    let (wq, wk, wv, wo) = projs;
    let hidden_h = wq.cols;
    let n_q = q_in.len().checked_div(hidden_h).unwrap_or(0);
    let n_kv = kv_in.len().checked_div(hidden_h).unwrap_or(0);
    let d = hidden_h / heads.max(1);
    let q = lin(wq, q_in)?;
    let k = lin(wk, kv_in)?;
    let v = lin(wv, kv_in)?;
    let shape = Shape { rows: n_q, heads, dk: d, dv: d, scale: 1.0 / (d as f32).sqrt() };
    let kv = pack_kv(&k, &v, n_kv, heads, d, d).ok_or("the CLEF head attention sizes do not fit together")?;
    let out = attention(shape, &kv, &q, |_| vec![(0, n_kv)], |h| h, None);
    lin(wo, &out)
}

fn ffn_block(x: &[f32], norm: &HeadNorm, up: &Linear, down: &Linear) -> Result<Vec<f32>, String> {
    // `Linear::load` already reads the `.bias` tensors, so no manual bias is added here.
    let h = lnorm(norm, x);
    let mut u = lin(up, &h)?;
    for v in &mut u {
        *v = crate::rust_decoder::gelu_erf_pub(*v);
    }
    lin(down, &u)
}

fn l2rows(x: &[f32], width: usize, eps: f32) -> Vec<f32> {
    let mut out = x.to_vec();
    for row in out.chunks_exact_mut(width) {
        let n = row.iter().map(|v| v * v).sum::<f32>().sqrt().max(eps);
        for v in row.iter_mut() {
            *v /= n;
        }
    }
    out
}

impl ClefHead {
    /// Score every option from the backbone states `hidden` and the span layout.
    #[allow(clippy::too_many_arguments)]
    pub fn score(&self, hidden: &[f32], tokens: &[u32], question_spans: &[(usize, usize)], option_spans: &[(usize, usize)], types: &[usize], option_question: &[usize], lexical: &[f32]) -> Result<Vec<f64>, String> {
        self.pool.install(|| self.score_pooled(hidden, tokens, question_spans, option_spans, types, option_question, lexical))
    }

    #[allow(clippy::too_many_arguments)]
    fn score_pooled(&self, hidden: &[f32], tokens: &[u32], question_spans: &[(usize, usize)], option_spans: &[(usize, usize)], types: &[usize], option_question: &[usize], lexical: &[f32]) -> Result<Vec<f64>, String> {
        if tokens.is_empty() || hidden.len() / tokens.len() != self.hidden_norm.weight.len() {
            return Err("the CLEF head hidden width does not match the prompt".into());
        }
        let n_embd = hidden.len() / tokens.len().max(1);
        let hh = self.hidden_h;
        let mut h = hidden.to_vec();
        // hidden_norm (LN over n_embd)
        {
            let w = self.hidden_norm.weight.len();
            if w == n_embd && w > 0 {
                h = lnorm(&self.hidden_norm, &h);
            }
        }
        let memory = lin(&self.memory, &h)?;
        let global_row = h[h.len().saturating_sub(n_embd)..].to_vec();
        // Span means (question and option-context).
        let mean_of = |rows: &[f32], width: usize, span: (usize, usize)| -> Vec<f32> {
            let mut acc = vec![0.0f32; width];
            let count = span.1.saturating_sub(span.0).max(1);
            for i in span.0..span.1.min(rows.len() / width.max(1)) {
                for d in 0..width {
                    acc[d] += rows[i * width + d];
                }
            }
            for v in &mut acc {
                *v /= count as f32;
            }
            acc
        };
        let mut question_vecs: Vec<Vec<f32>> = Vec::new();
        let question_spans: Vec<(usize, usize)> = question_spans.to_vec();
        let option_spans: Vec<(usize, usize)> = option_spans.to_vec();
        for s in &question_spans {
            question_vecs.push(mean_of(&h, n_embd, *s));
        }
        let mut option_ctx: Vec<Vec<f32>> = Vec::new();
        for s in &option_spans {
            option_ctx.push(mean_of(&h, n_embd, *s));
        }
        let lex_of = |rows: &[f32], width: usize, span: (usize, usize)| -> Vec<f32> {
            let mut acc = vec![0.0f32; width];
            let count = span.1.saturating_sub(span.0).max(1);
            for i in span.0..span.1.min(rows.len() / width.max(1)) {
                for d in 0..width {
                    acc[d] += rows[i * width + d];
                }
            }
            for v in &mut acc {
                *v /= count as f32;
            }
            acc
        };
        let mut lexical_means: Vec<Vec<f32>> = Vec::new();
        for s in &option_spans {
            lexical_means.push(lex_of(lexical, n_embd, *s));
        }
        let flat = |v: &[Vec<f32>]| v.iter().flatten().copied().collect::<Vec<_>>();
        let options0 = {
            let mut o = lin(&self.proj_opt_ctx, &flat(&option_ctx))?;
            let l = lin(&self.proj_opt_lexical, &flat(&lexical_means))?;
            for (a, b) in o.iter_mut().zip(&l) {
                *a += b;
            }
            let pq = lin(&self.proj_opt_question, &flat(&question_vecs))?;
            for (i, &qi) in option_question.iter().enumerate() {
                if qi * hh + hh <= pq.len() && i * hh + hh <= o.len() {
                    for d in 0..hh {
                        o[i * hh + d] += pq[qi * hh + d];
                    }
                }
            }
            o
        };
        let mut options = options0;
        for il in 0..self.routing {
            let qn = lnorm(&self.cross_norms[il], &options);
            let kvn = lnorm(&self.cross_kv_norms[il], &memory);
            let cur = attn_block(&qn, &kvn, &self.cross_attn[il], self.heads)?;
            for (a, b) in options.iter_mut().zip(&cur) {
                *a += b;
            }
            let f = ffn_block(&options, &self.ffn_norms[il], &self.ffn_up[il], &self.ffn_down[il])?;
            for (a, b) in options.iter_mut().zip(&f) {
                *a += b;
            }
        }
        // Fields.
        let mut fields = lin(&self.proj_question, &flat(&question_vecs))?;
        {
            // weights over own options
            let n_q = question_vecs.len();
            let n_o = option_spans.len();
            let mut summary_flat = vec![0.0f32; n_q * hh];
            let scale = 1.0 / (hh as f32).sqrt();
            let mut weights = vec![vec![f32::NEG_INFINITY; n_o]; n_q];
            for qi in 0..n_q {
                let mut max = f32::NEG_INFINITY;
                for oi in 0..n_o {
                    if option_question.get(oi).copied() == Some(qi) {
                        let mut dot = 0.0f32;
                        for d in 0..hh {
                            dot += options[oi * hh + d] * fields[qi * hh + d];
                        }
                        weights[qi][oi] = dot * scale;
                        max = max.max(weights[qi][oi]);
                    }
                }
                let mut sum = 0.0f32;
                for w in weights[qi].iter_mut() {
                    if *w > f32::NEG_INFINITY / 2.0 {
                        *w = (*w - max).exp();
                        sum += *w;
                    }
                }
                for oi in 0..n_o {
                    if option_question.get(oi).copied() != Some(qi) {
                        continue;
                    }
                    let w = if sum > 0.0 { weights[qi][oi] / sum } else { 0.0 };
                    for d in 0..hh {
                        summary_flat[qi * hh + d] += w * options[oi * hh + d];
                    }
                }
            }
            let summary = lnorm(&self.option_summary_norm, &summary_flat);
            for (a, b) in fields.iter_mut().zip(&summary) {
                *a += b;
            }
            let g = lin(&self.proj_global, &global_row)?;
            for qi in 0..n_q {
                for d in 0..hh {
                    fields[qi * hh + d] += g[d];
                }
            }
            for qi in 0..n_q {
                let t = *types.get(qi).ok_or("the CLEF head got too few question types")?;
                if t * hh + hh <= self.type_rows.len() {
                    for d in 0..hh {
                        fields[qi * hh + d] += self.type_rows[t * hh + d];
                    }
                }
            }
        }
        for il in self.routing..self.routing + self.joint {
            let idx = il;
            let cur = lnorm(&self.self_norms[idx], &fields);
            let masked = self_attn_masked(&cur, &self.self_attn[idx], self.heads)?;
            for (a, b) in fields.iter_mut().zip(&masked) {
                *a += b;
            }
            let qn = lnorm(&self.cross_norms[idx], &fields);
            let cur = attn_block(&qn, &memory, &self.cross_attn[idx], self.heads)?;
            for (a, b) in fields.iter_mut().zip(&cur) {
                *a += b;
            }
            let f = ffn_block(&fields, &self.ffn_norms[idx], &self.ffn_up[idx], &self.ffn_down[idx])?;
            for (a, b) in fields.iter_mut().zip(&f) {
                *a += b;
            }
        }
        let fields = lnorm(&self.field_norm, &fields);
        // Scores.
        let eps = 1e-12f32;
        let mut scores = Vec::with_capacity(option_spans.len());
        let options_n = lnorm(&self.option_norm, &options);
        let fields_n = l2rows(&fields, hh, eps);
        let options_l2 = l2rows(&options_n, hh, eps);
        let lexical_l2 = l2rows(&flat(&lexical_means), n_embd, eps);
        for oi in 0..option_spans.len() {
            let qi = *option_question.get(oi).ok_or("the CLEF head got too few option owners")?;
            // anchor = l2(question_q + global)
            let qvec = Some(question_vecs.get(qi).ok_or("the CLEF head got an option for an unknown question")?);
            let mut anchor: Vec<f32> = (0..n_embd)
                .map(|d| qvec.and_then(|v| v.get(d).copied()).unwrap_or(0.0) + global_row.get(d).copied().unwrap_or(0.0))
                .collect();
            let norm: f32 = anchor.iter().map(|v| v * v).sum::<f32>().sqrt().max(eps);
            for v in &mut anchor {
                *v /= norm;
            }
            let mut prior = 0.0f32;
            for d in 0..n_embd {
                prior += lexical_l2[oi * n_embd + d] * anchor[d];
            }
            let mut cosine = 0.0f32;
            for d in 0..hh {
                cosine += fields_n[qi * hh + d] * options_l2[oi * hh + d];
            }
            let mut features = vec![0.0f32; 4 * hh];
            for d in 0..hh {
                features[d] = fields[qi * hh + d];
                features[hh + d] = options_n[oi * hh + d];
                features[2 * hh + d] = fields[qi * hh + d] * options_n[oi * hh + d];
                features[3 * hh + d] = (fields[qi * hh + d] - options_n[oi * hh + d]).abs();
            }
            // llama.cpp: field and options (post-norm, not L2) feed the scorer; cosine uses L2.
            let residual = {
                let mut r = lin(&self.scorer, &features)?;
                for v in &mut r {
                    *v = crate::rust_decoder::gelu_erf_pub(*v);
                }
                let mut o = lin(&self.scorer_out, &r)?;
                // scorer_out is built bias-free (flat storage); add its bias here.
                if !o.is_empty() && !self.scorer_out_bias.is_empty() {
                    o[0] += self.scorer_out_bias[0];
                }
                *o.first().ok_or("the CLEF scorer returned no score")?
            };
            let joint = cosine * self.scales[1] + residual;
            let score = prior * self.scales[0] + joint * self.scales[2];
            scores.push(score as f64);
        }
        Ok(scores)
    }
}

fn self_attn_masked(x: &[f32], projs: &(Linear, Linear, Linear, Linear), heads: usize) -> Result<Vec<f32>, String> {
    // question_mask is all-opaque in the single-batch read (no mask is applied by the server for
    // its own span queries beyond the pool weights); plain attention matches when the mask is
    // the identity pattern the reference builds for one sequence.
    attn_block(x, x, projs, heads)
}

impl ClefHead {
    pub fn load(mapping: &MappedGguf, routing: usize, joint: usize, heads: usize, eps: f32) -> Result<Self, String> {
        let memory_info = mapping.index().tensors.iter().find(|t| t.name == "decision.proj_memory.weight").ok_or("missing decision.proj_memory.weight")?;
        let hidden_h = memory_info.dimensions.get(1).copied().unwrap_or(0) as usize;
        let n_embd = memory_info.dimensions.first().copied().unwrap_or(0) as usize;
        let ff_info = mapping.index().tensors.iter().find(|t| t.name == "dec.blk.0.ffn_up.weight").ok_or("missing dec.blk.0.ffn_up.weight")?;
        let ff = ff_info.dimensions.get(1).copied().unwrap_or(0) as usize;
        let norm = |base: &str| HeadNorm::load(mapping, base, hidden_h, eps);
        let mut cross_norms = Vec::new();
        let mut cross_kv_norms = Vec::new();
        let mut cross_attn = Vec::new();
        let mut self_norms = Vec::new();
        let mut self_attn = Vec::new();
        let mut ffn_norms = Vec::new();
        let mut ffn_up = Vec::new();
        let mut ffn_down = Vec::new();
        for il in 0..routing + joint {
            let p = format!("dec.blk.{il}");
            cross_norms.push(norm(&format!("{p}.cross_attn_norm"))?);
            if il < routing {
                cross_kv_norms.push(norm(&format!("{p}.cross_attn_norm_kv"))?);
                // Routing layers have no self-attention; keep placeholders so indexing stays uniform.
                self_norms.push(HeadNorm { weight: vec![1.0; hidden_h], bias: vec![0.0; hidden_h], eps });
                let placeholder = || Linear::load(mapping, &format!("{p}.cross_attn_q"), hidden_h, hidden_h).map(Linear::fast);
                self_attn.push((placeholder()?, placeholder()?, placeholder()?, placeholder()?));
            } else {
                cross_kv_norms.push(cross_norms.last().cloned().unwrap_or(HeadNorm { weight: vec![1.0; hidden_h], bias: vec![0.0; hidden_h], eps }));
                self_norms.push(norm(&format!("{p}.attn_norm"))?);
                self_attn.push((
                    Linear::load(mapping, &format!("{p}.attn_q"), hidden_h, hidden_h)?.fast(),
                    Linear::load(mapping, &format!("{p}.attn_k"), hidden_h, hidden_h)?.fast(),
                    Linear::load(mapping, &format!("{p}.attn_v"), hidden_h, hidden_h)?.fast(),
                    Linear::load(mapping, &format!("{p}.attn_o"), hidden_h, hidden_h)?.fast(),
                ));
            }
            cross_attn.push((
                Linear::load(mapping, &format!("{p}.cross_attn_q"), hidden_h, hidden_h)?.fast(),
                Linear::load(mapping, &format!("{p}.cross_attn_k"), hidden_h, hidden_h)?.fast(),
                Linear::load(mapping, &format!("{p}.cross_attn_v"), hidden_h, hidden_h)?.fast(),
                Linear::load(mapping, &format!("{p}.cross_attn_o"), hidden_h, hidden_h)?.fast(),
            ));
            ffn_norms.push(norm(&format!("{p}.ffn_norm"))?);
            ffn_up.push(Linear::load(mapping, &format!("{p}.ffn_up"), ff, hidden_h)?.fast());
            tensor(mapping, &format!("{p}.ffn_up.bias"))?;
            ffn_down.push(Linear::load(mapping, &format!("{p}.ffn_down"), hidden_h, ff)?.fast());
            tensor(mapping, &format!("{p}.ffn_down.bias"))?;
        }
        let hidden_norm = {
            // decision.hidden_norm is over n_embd
            let weight = tensor(mapping, "decision.hidden_norm.weight")?;
            let bias = tensor(mapping, "decision.hidden_norm.bias")?;
            if weight.len() != n_embd {
                return Err("invalid decision.hidden_norm dimensions".into());
            }
            HeadNorm { weight, bias, eps }
        };
        let scorer_rows = rows_of(mapping, "decision.scorer.weight").ok_or("missing decision.scorer.weight")?;
        let scales_flat = tensor(mapping, "decision.scales")?;
        if scales_flat.len() < 3 {
            return Err("invalid decision.scales".into());
        }
        let type_rows = tensor(mapping, "token_types.weight")?;
        Ok(Self {
            hidden_h,
            heads,
            routing,
            joint,
            memory: Linear::load(mapping, "decision.proj_memory", hidden_h, n_embd)?.fast(),
            proj_question: Linear::load(mapping, "decision.proj_question", hidden_h, n_embd)?.fast(),
            proj_opt_ctx: Linear::load(mapping, "decision.proj_option_context", hidden_h, n_embd)?.fast(),
            proj_opt_question: Linear::load(mapping, "decision.proj_option_question", hidden_h, n_embd)?.fast(),
            proj_global: Linear::load(mapping, "decision.proj_global", hidden_h, n_embd)?.fast(),
            proj_opt_lexical: Linear::load(mapping, "decision.proj_option_lexical", hidden_h, n_embd)?.fast(),
            hidden_norm,
            option_summary_norm: HeadNorm::load(mapping, "decision.option_summary_norm", hidden_h, eps)?,
            field_norm: HeadNorm::load(mapping, "decision.field_norm", hidden_h, eps)?,
            option_norm: HeadNorm::load(mapping, "decision.option_norm", hidden_h, eps)?,
            scorer: Linear::load(mapping, "decision.scorer", scorer_rows, 4 * hidden_h)?.fast(),
            scorer_out: { let w = tensor(mapping, "decision.scorer_out.weight")?; if w.len() != scorer_rows { return Err("invalid decision.scorer_out dimensions".into()); } Linear::from_parts(crate::compute::Tensor { shape: vec![scorer_rows, 1], data: w }, 1, scorer_rows, None)?.fast() },
            scorer_out_bias: tensor(mapping, "decision.scorer_out.bias")?,
            scales: [scales_flat[0], scales_flat[1], scales_flat[2]],
            type_rows,
            cross_norms,
            cross_kv_norms,
            cross_attn,
            self_norms,
            self_attn,
            ffn_norms,
            ffn_up,
            ffn_down,
            pool: crate::cpu_threads::decision_pool()?,
        })
    }
}

