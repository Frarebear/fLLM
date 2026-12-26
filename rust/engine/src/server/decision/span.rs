//! The vllm-decision2 span head (`build_head` in llama.cpp `vllm-decision2.cpp`) and the joint
//! prompt layout shared with CLEF (`fill_task_joint`): pieces split at the separator, each
//! tokenised on its own, recorded as question/option spans.
use super::clef::lin;
use super::common::{tensor, HeadNorm};
use crate::compute::Linear;
use fllm_gguf_probe::MappedGguf;

/// vllm-decision2 span head (`build_head` in llama.cpp `vllm-decision2.cpp`).
pub struct SpanHead {
    pub query: Linear,
    pub query_mlp: Linear,
    pub query_norm: HeadNorm,
    pub key: Linear,
    pub option_mlp: Linear,
    pub option_norm: HeadNorm,
    pub scorer_out: Linear,
    pub head_width: usize,
    /// The process decision pool the head runs on (see `cpu_threads::decision_pool`).
    pub pool: std::sync::Arc<rayon::ThreadPool>,
}

impl SpanHead {
    pub fn load(mapping: &MappedGguf, hidden: usize, eps: f32) -> Result<Self, String> {
        let info = mapping.index().tensors.iter().find(|t| t.name == "decision.key.weight").ok_or("missing decision.key.weight")?;
        let head_width = info.dimensions.get(1).copied().unwrap_or(0) as usize;
        if head_width == 0 {
            return Err("invalid decision.key.weight dimensions".into());
        }
        Ok(Self {
            query: Linear::load(mapping, "decision.query", head_width, hidden)?.fast(),
            query_mlp: Linear::load(mapping, "decision.query_mlp", head_width, hidden)?.fast(),
            query_norm: HeadNorm::load(mapping, "decision.query_norm", hidden, eps)?,
            key: Linear::load(mapping, "decision.key", head_width, hidden)?.fast(),
            option_mlp: Linear::load(mapping, "decision.option_mlp", head_width, hidden)?.fast(),
            option_norm: HeadNorm::load(mapping, "decision.option_norm", hidden, eps)?,
            scorer_out: { let w = tensor(mapping, "decision.scorer_out.weight")?; if w.len() != head_width { return Err("invalid decision.scorer_out dimensions".into()); } Linear::from_parts(crate::compute::Tensor { shape: vec![head_width, 1], data: w }, 1, head_width, None)?.fast() },
            head_width,
            pool: crate::cpu_threads::decision_pool()?,
        })
    }

    /// Score each option row against the query row.
    /// Runs on the process decision pool, so the thread choice holds here too.
    pub fn score_rows(&self, query_row: &[f32], option_rows: &[Vec<f32>]) -> Result<Vec<f64>, String> {
        self.pool.install(|| self.score_rows_pooled(query_row, option_rows))
    }

    fn score_rows_pooled(&self, query_row: &[f32], option_rows: &[Vec<f32>]) -> Result<Vec<f64>, String> {
        let mut q = query_row.to_vec();
        self.query_norm.apply(&mut q);
        let qk = lin(&self.query, &q)?;
        let qm = lin(&self.query_mlp, &q)?;
        let scale = 1.0 / (self.head_width as f32).sqrt();
        let mut out = Vec::with_capacity(option_rows.len());
        for opt in option_rows {
            let mut o = opt.clone();
            self.option_norm.apply(&mut o);
            let k = lin(&self.key, &o)?;
            let mut bilinear = 0.0f32;
            for (a, b) in k.iter().zip(&qk) {
                bilinear += a * b;
            }
            bilinear *= scale;
            let mut mlp = lin(&self.option_mlp, &o)?;
            for (a, b) in mlp.iter_mut().zip(&qm) {
                *a += b;
            }
            for v in &mut mlp {
                *v = crate::rust_decoder::gelu_erf_pub(*v);
            }
            let nonlinear = *lin(&self.scorer_out, &mlp)?.first().ok_or("the span scorer returned no score")?;
            out.push(f64::from(bilinear + nonlinear));
        }
        Ok(out)
    }
}

/// The pieces of a joint (clef / decision2) prompt split at the separator text.
pub struct JointLayout {
    pub tokens: Vec<u32>,
    /// Span of every question (start, end) in token indices.
    pub questions: Vec<(usize, usize)>,
    /// Span of every option.
    pub options: Vec<(usize, usize)>,
    /// Question index of every option.
    pub option_question: Vec<usize>,
}

/// Split a rendered joint prompt at `sep` the way llama.cpp `fill_task_joint` does: the text is
/// split at the separator, each piece is tokenised on its own, and question/option pieces are
/// recorded as spans with their question index.
pub fn joint_layout(tokens: &[u32], sep_text: &str, tokenizer: &crate::tokenizer::TokenizerBundle) -> Result<JointLayout, String> {
    let text = tokenizer.decode(tokens, false).map_err(|e| e.to_string())?;
    let mut out = JointLayout { tokens: Vec::new(), questions: Vec::new(), options: Vec::new(), option_question: Vec::new() };
    let mut current_q: Option<usize> = None;
    // Options seen before the first question marker belong to that (next) question: the
    // vllm-decision2 template writes its options before "<<clef:question>>" by design, and
    // llama.cpp's span readout assigns spans in prompt order (question index by counting
    // question spans only for the head's question vectors). Record a placeholder and fix
    // the indices up once every question span is known; an option with no question at all
    // in the prompt is a layout error caught by the final counts below.
    let mut pending_options = 0usize;
    for piece in text.split(sep_text) {
        let (span_kind, body) = if let Some(rest) = piece.strip_prefix("<<clef:question>>") {
            (1usize, rest)
        } else if let Some(rest) = piece.strip_prefix("<<clef:option>>") {
            (2usize, rest)
        } else {
            (0usize, piece)
        };
        let piece_tokens: Vec<u32> = tokenizer.encode_without_bos(body).map_err(|e| e.to_string())?;
        let start = out.tokens.len();
        out.tokens.extend_from_slice(&piece_tokens);
        let end = out.tokens.len();
        match span_kind {
            1 => {
                out.questions.push((start, end));
                current_q = Some(out.questions.len() - 1);
                // Options written before this question belong to it.
                let from = out.option_question.len() - pending_options;
                for slot in out.option_question.iter_mut().skip(from) {
                    *slot = current_q.unwrap();
                }
                pending_options = 0;
            }
            2 => {
                out.options.push((start, end));
                match current_q {
                    Some(qi) => out.option_question.push(qi),
                    None => {
                        out.option_question.push(usize::MAX);
                        pending_options += 1;
                    }
                }
            }
            _ => {}
        }
    }
    if pending_options > 0 || out.questions.is_empty() || out.options.is_empty() {
        return Err("unexpected layout of the decision prompt".into());
    }
    Ok(out)
}

