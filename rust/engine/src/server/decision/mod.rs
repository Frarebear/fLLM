//! Decision models ("System One"): `POST /v1/systemone` answers typed questions about a `state` with probabilities
//! instead of text. The request and the answer have the shape of the TypeSafe API, as in llama.cpp.
//!
//! Label-logit kinds become ordinary scheduler requests that read the logits of their label tokens at the end of
//! the prompt, so their questions are batched and a shared state is read once (prefix cache). Whole-prompt kinds
//! (non-causal, span and encoder heads) run through `WorkerCommand::DecisionPass` on the CPU (see
//! `rust_decoder::decision_pass`); see `typed` (lfm3-d1), `answers`/`clef`/`span`/`laya`/`headblock`
//! (joint and span heads), `nemotron` and `switch` (granite-switch) for the per-kind routes.
//!
//! The kind of model comes from the GGUF: `<arch>.decision.type`, the `systemone` template, the temperatures and the labels.
pub(super) mod answers;
pub(super) mod clef;
pub(super) mod common;
pub(crate) mod headblock;
pub(super) mod laya;
pub(super) mod span;
pub(super) mod nemotron;
pub mod switch;
pub(super) mod typed;
pub(super) mod parsing;
pub(super) mod prompts;
pub(super) mod passes;

use super::*;
use fllm_gguf_probe::MappedGguf;
use serde_json::Map;
use std::collections::BTreeMap;

/// A `state` that is shared by several questions is computed by the first of them alone when it has at least this many
/// tokens; below that, waiting for the first question costs more than reading the state again.
const SHARED_STATE_TOKENS: usize = 256;
const MAX_QUESTIONS: usize = 512;
/// h2o-lightning: a longer state keeps its head and its tail.
const H2O_MAX_STATE_TOKENS: usize = 32_000;
/// lev reads a yes/no question from a rating scale: 0 = certainly no, 8 = certainly yes.
const LEV_RATINGS: usize = 9;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    OpenJev,
    Lev,
    Nimble,
    PplxDecider,
    Lfm2D1,
    H2oLightning,
    /// The state at the last token is compared with the state at the end of every option.
    Kev,
    /// LAYA: ModernBERT encoder plus a transformer decision head, marker tokens.
    Laya,
    /// vllm-d3: Qwen3.5 without causal attention, entropy confidence, canonical legend.
    VllmD3,
    /// lfm3-d1: LFM3 without causal attention (dense layers), typed questions.
    Lfm3D1,
    /// lfm3-d1-omni: like lfm3-d1 with text input.
    Lfm3D1Omni,
    /// nvidia-nemotron-decision: Mistral3 without causal attention, final mask token.
    Nemotron,
    /// clef: all questions in one prompt, joint decision head with cross attention.
    Clef,
    /// cloudflare-clef-omni: like clef with text input.
    ClefOmni,
    /// vllm-decision2: span head over a causal Qwen3 backbone.
    VllmDecision2,
    /// granite-switch: activated LoRA for the decision part.
    GraniteSwitch,
    /// lfm2-d1-omni: LFM2 backbone plus a transformer decision head, marker tokens.
    Lfm2D1Omni,
    /// openbmb-minicpm-ocr-jev: pooled `cls.output` readout, the answer is
    /// one binary consistency score at the sequence embedding.
    MiniCpmOcrJev,
}

impl Kind {
    fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "openjev" => Self::OpenJev,
            "lev" => Self::Lev,
            "nimble" => Self::Nimble,
            "pplx-decider" => Self::PplxDecider,
            "lfm2-d1" => Self::Lfm2D1,
            "h2o-lightning" => Self::H2oLightning,
            "kev" => Self::Kev,
            "laya" => Self::Laya,
            "vllm-d3" => Self::VllmD3,
            "lfm3-d1" => Self::Lfm3D1,
            "lfm3-d1-omni" => Self::Lfm3D1Omni,
            "nvidia-nemotron-decision" => Self::Nemotron,
            "clef" => Self::Clef,
            "cloudflare-clef-omni" => Self::ClefOmni,
            "vllm-decision2" => Self::VllmDecision2,
            "granite-switch" => Self::GraniteSwitch,
            "lfm2-d1-omni" => Self::Lfm2D1Omni,
            "openbmb-minicpm-ocr-jev" => Self::MiniCpmOcrJev,
            _ => return None,
        })
    }

    /// "yes" is the first option of a yes/no question.
    fn true_first(self) -> bool {
        matches!(
            self,
            Self::OpenJev
                | Self::Lfm2D1
                | Self::H2oLightning
                | Self::GraniteSwitch
                | Self::Lfm3D1
                | Self::Lfm3D1Omni
                | Self::Clef
                | Self::ClefOmni
        )
    }

    pub(super) fn is_lfm3(self) -> bool {
        matches!(self, Self::Lfm3D1 | Self::Lfm3D1Omni)
    }

    /// Entropy confidence (vllm-decision2, vllm-d3) instead of the TypeSafe formulas.
    pub(super) fn entropy_confidence(self) -> bool {
        matches!(self, Self::VllmDecision2 | Self::VllmD3)
    }

    /// Non-string score descriptions are returned as canonical JSON text (vllm-d3, vllm-decision2).
    pub(super) fn canonical_legend(self) -> bool {
        matches!(self, Self::VllmDecision2 | Self::VllmD3)
    }

    /// Decision-only models refuse text generation (llama.cpp `can_generate`).
    pub(super) fn can_generate(self) -> bool {
        matches!(self, Self::GraniteSwitch)
    }
}

/// What the GGUF says about its decision head.
#[derive(Clone, Debug)]
pub struct DecisionSpec {
    /// `<arch>.decision.type` as written in the file.
    pub type_name: String,
    template: String,
    temperatures: BTreeMap<String, f64>,
    /// Added to the logit of a level: number of levels -> one offset per level.
    score_bias: BTreeMap<usize, Vec<f64>>,
    labels: Vec<String>,
    head: Option<Projection>,
    /// lfm3-d1 calibration tables: name -> `(raw, calibrated)` knots.
    pub calibration: BTreeMap<String, Vec<(f64, f64)>>,
    /// `<arch>.decision.max_head_tokens` (laya).
    pub max_head_tokens: usize,
    /// `<arch>.decision.block_count` (laya, lfm2-d1-omni head layers).
    pub decision_blocks: usize,
    /// `<arch>.decision.state_end_token_id` (nemotron-decision).
    pub state_end_token: Option<u32>,
    /// Whether the arch reads attention non-causally (`<arch>.attention.causal = false`).
    pub non_causal: bool,
    /// Extra decision numbers (clef: routing_block_count, head_count).
    pub extra_decision: BTreeMap<String, usize>,
    /// Architecture as written in the file (before aliasing).
    pub arch: String,
}

/// `cls.output`: a linear layer over a hidden state.
#[derive(Clone, Debug)]
struct Projection {
    weight: Vec<f32>,
    bias: Vec<f32>,
    inputs: usize,
}

impl Projection {
    fn from_gguf(mapping: &MappedGguf) -> Option<Self> {
        let find = |name: &str| mapping.index().tensors.iter().find(|t| t.name == name);
        let read = |name: &str| -> Option<Vec<f32>> {
            let info = find(name)?;
            let count = usize::try_from(info.dimensions.iter().product::<u64>()).ok()?;
            crate::compute::dequantize(mapping.tensor_bytes(name).ok()?, info.type_id, count).ok()
        };
        let inputs = usize::try_from(*find("cls.output.weight")?.dimensions.first()?).ok().filter(|n| *n > 0)?;
        let weight = read("cls.output.weight")?;
        let bias = read("cls.output.bias").unwrap_or_else(|| vec![0.0; weight.len() / inputs]);
        (bias.len() * inputs == weight.len()).then_some(Self { weight, bias, inputs })
    }

    fn apply(&self, x: &[f32]) -> Vec<f32> {
        self.weight.chunks_exact(self.inputs).zip(&self.bias).map(|(row, b)| row.iter().zip(x).map(|(w, x)| w * x).sum::<f32>() + b).collect()
    }
}

impl DecisionSpec {
    pub(super) fn from_gguf(mapping: &MappedGguf) -> Option<Self> {
        let mut spec = Self::from_lookup(mapping.index().metadata.iter().map(|(k, v)| (k.as_str(), v)))?;
        spec.head = Projection::from_gguf(mapping);
        Some(spec)
    }

    #[cfg(test)]
    pub(super) fn from_json(metadata: &Value) -> Option<Self> {
        Self::from_lookup(metadata.as_object()?.iter().map(|(k, v)| (k.as_str(), v)))
    }

    fn from_lookup<'a>(entries: impl Iterator<Item = (&'a str, &'a Value)>) -> Option<Self> {
        let mut spec = Self {
            type_name: String::new(),
            template: String::new(),
            temperatures: BTreeMap::new(),
            score_bias: BTreeMap::new(),
            labels: Vec::new(),
            head: None,
            calibration: BTreeMap::new(),
            max_head_tokens: 0,
            decision_blocks: 0,
            state_end_token: None,
            non_causal: false,
            arch: String::new(),
            extra_decision: BTreeMap::new(),
        };
        for (key, value) in entries {
            if key == "tokenizer.chat_template.systemone" {
                spec.template = crate::chat_template::normalize(value.as_str().unwrap_or_default());
                continue;
            }
            if key == "general.architecture" {
                spec.arch = value.as_str().unwrap_or_default().to_owned();
                continue;
            }
            if key.ends_with(".attention.causal") && value.as_bool() == Some(false) {
                spec.non_causal = true;
                continue;
            }
            let Some((_, name)) = key.split_once(".decision.") else { continue };
            if name == "type" {
                spec.type_name = value.as_str().unwrap_or_default().to_owned();
            } else if name == "max_head_tokens" {
                spec.max_head_tokens = value.as_u64().unwrap_or(0) as usize;
            } else if name == "block_count" {
                spec.decision_blocks = value.as_u64().unwrap_or(0) as usize;
            } else if name == "routing_block_count" || name == "head_count" {
                if let Some(n) = value.as_u64() {
                    spec.extra_decision.insert(name.to_owned(), n as usize);
                }
            } else if name == "state_end_token_id" {
                spec.state_end_token = value.as_u64().and_then(|n| u32::try_from(n).ok());
            } else if let Some(table) = name.strip_prefix("calibration.") {
                let flat: Vec<f64> = value.as_array().map(|a| a.iter().filter_map(Value::as_f64).collect()).unwrap_or_default();
                let knots: Vec<(f64, f64)> = flat.chunks(2).map(|c| (c[0], c.get(1).copied().unwrap_or(0.0))).collect();
                if knots.len() * 2 == flat.len() && !knots.is_empty() {
                    spec.calibration.insert(table.to_owned(), knots);
                }
            } else if name == "labels" {
                spec.labels = value.as_array().into_iter().flatten().filter_map(Value::as_str).map(str::to_owned).collect();
            } else if let Some(bucket) = name.strip_prefix("temperature.") {
                if let Some(t) = value.as_f64().filter(|t| *t > 0.0) {
                    spec.temperatures.insert(bucket.to_owned(), t);
                }
            } else if let Some((levels, level)) = name.strip_prefix("score_bias.").and_then(|r| r.split_once('.')) {
                if let (Ok(levels), Ok(level), Some(bias)) = (levels.parse::<usize>(), level.parse::<usize>(), value.as_f64()) {
                    if (2..=255).contains(&levels) && level < levels {
                        spec.score_bias.entry(levels).or_insert_with(|| vec![0.0; levels])[level] = bias;
                    }
                }
            }
        }
        (!spec.type_name.is_empty()).then_some(spec)
    }
}

/// The decision head of the loaded model, ready to answer.
pub struct DecisionModel {
    spec: DecisionSpec,
    kind: Kind,
    /// One token per option and its text (empty for lfm2-d1, whose labels depend on the question).
    labels: Vec<(u32, String)>,
    max_options: usize,
    /// h2o-lightning: the special tokens that are quoted in the input, longest first.
    quoted: Vec<String>,
    /// kev: the token that ends an option.
    option_end: Option<u32>,
    /// laya / lfm2-d1-omni: the mask token read at the options.
    marker: Option<u32>,
    /// laya: the separator token.
    sep: Option<u32>,
    /// granite-switch: activated LoRA for the decision part (empty for other kinds), kept with this model.
    pub(super) switch: Option<std::sync::Arc<switch::SwitchWeights>>,
    /// lfm3-d1 box-edge grid: values and label tokens per value.
    edge_values: usize,
    edge_groups: Vec<Vec<u32>>,
    edge_codes: Vec<String>,
    /// lfm3-d1 prompt pieces derived from a lone noul render.
    d1_noul_tail: String,
    d1_lead: String,
    /// LAYA encoder plus decision head (loaded for laya models).
    pub(super) laya: Option<std::sync::Arc<crate::encoder_laya::LayaModel>>,
    /// LFM2-d1-omni decision head (loaded for lfm2-d1-omni models).
    pub(super) lfm2_head: Option<headblock::DecisionHead>,
    /// CLEF joint decision head (clef / clef-omni).
    pub(super) clef_head: Option<clef::ClefHead>,
    /// vllm-decision2 span head.
    pub(super) span_head: Option<span::SpanHead>,
    /// The opened GGUF mapping (for lexical rows and head loading on demand).
    mapping: Option<Arc<MappedGguf>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum QuestionType {
    Choice,
    Score,
    Noul,
    Number,
    Box,
    Boxes,
}

impl QuestionType {
    fn name(self) -> &'static str {
        match self {
            Self::Choice => "choice",
            Self::Score => "score",
            Self::Noul => "noul",
            Self::Number => "number",
            Self::Box => "box",
            Self::Boxes => "boxes",
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Question {
    id: String,
    kind: QuestionType,
    instructions: Value,
    /// Key and description (null when the request gives none).
    options: Vec<(String, Value)>,
    /// lfm3-d1: choice where each option is its own yes/no.
    multiple: bool,
    /// lfm3-d1 number grid.
    low: f64,
    high: f64,
    n_values: usize,
    /// lfm3-d1 number unit (null or text).
    unit: Value,
    /// lfm3-d1 boxes: most instances read.
    n_blocks: usize,
    /// Set when this question's codes follow the lfm3 A..Z, AA.. rule.
    is_typed_lfm3_codes: bool,
}

impl Question {
    fn is_typed(&self) -> bool {
        self.multiple
            || matches!(self.kind, QuestionType::Number | QuestionType::Box | QuestionType::Boxes)
    }
}

/// Request options of lfm3-d1 (`score_readout`, `abstain_below`, `set_size`).
#[derive(Clone, Debug)]
pub(crate) struct DecisionParams {
    score_readout: String,
    abstain_below: f64,
    set_size: usize,
}

impl Default for DecisionParams {
    fn default() -> Self {
        Self { score_readout: "median".to_owned(), abstain_below: 0.0, set_size: 0 }
    }
}

/// One prompt and the tokens its answer is read from. The score of an output is the largest logit of its group.
struct Read {
    prompt: Vec<i64>,
    groups: Vec<Vec<u32>>,
    /// kev: the end of every option; the question itself is read at the last token.
    options: Vec<usize>,
}

pub(super) use passes::{decision_logits_rows, decision_pass, decision_pass_layers, decision_pass_switch_prefix, group_scores_compact, systemone};
pub(crate) use passes::laya_answers;
