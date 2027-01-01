//! Layout differences between GGUF files of llama.cpp and files written by this crate's converter, for the architectures where
//! the two disagree although the architecture name is the same.
//!
//! The rotary embedding turns pairs of head values. Hugging Face models pair `(i, i + dims/2)`. llama.cpp reorders the Q/K rows
//! of its Llama-like models so that the pairs are adjacent, `(2i, 2i + 1)`; this converter does the same for fewer models. A file
//! read with the wrong pairs gives fluent-looking nonsense, not an error, so the choice depends on who wrote the file.
use serde_json::{Map, Value};

/// Whether the file has the marks every llama.cpp tool leaves in the header. The converter of this crate writes neither key.
pub fn written_by_llama_cpp(meta: &Map<String, Value>) -> bool {
    meta.contains_key("general.file_type") || meta.contains_key("general.quantization_version")
}

/// Rotary pairs of an architecture, and where the proof for the llama.cpp side lives. The loader
/// (`split_rotary_pairs`) and the converter both read this table; adding an architecture to the
/// supported list without a row here fails the engine's table test.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RotaryPairs {
    /// `(i, i + dims/2)` in files of both writers.
    Split,
    /// `(2i, 2i + 1)` in files of both writers.
    Adjacent,
    /// Adjacent only in llama.cpp files; this converter keeps the Hugging Face order.
    AdjacentOnlyInLlamaCpp,
    /// Adjacent only in this converter's files; llama.cpp keeps the Hugging Face order.
    AdjacentOnlyHere,
    /// No rotary embedding (learned positions, ALiBi, or a state-space mixer).
    NoRotary,
}

/// One architecture of the supported list: its rotary pairs in llama.cpp files and the proof
/// (`fixture:<layout>` for a committed llama.cpp-converted test file, else the reason none exists).
pub struct ArchLayout {
    pub name: &'static str,
    pub pairs: RotaryPairs,
    pub proof: &'static str,
}

use RotaryPairs::*;

/// Every architecture the loader accepts, with the rotary pairs its llama.cpp files carry. Names are
/// the canonical ones after aliasing (`mistral3` files load as `ministral3`, `cohere2moe` as
/// `cohere2_moe`); `exaone` and `bamba` ride along because the pair decision is taken under those
/// names for their files.
pub static ARCH_LAYOUTS: &[ArchLayout] = &[
    ArchLayout { name: "dbrx", pairs: Split, proof: "fixture:dbrx" },
    ArchLayout { name: "lfm2", pairs: Split, proof: "llama.cpp LFM2 converter needs a 3-D conv fixture (conv kernel dim mismatch)" },
    ArchLayout { name: "lfm2moe", pairs: Split, proof: "no transformers config class for the tiny fixture" },
    ArchLayout { name: "qwen3", pairs: Split, proof: "fixture:qwen3" },
    ArchLayout { name: "qwen2", pairs: Split, proof: "llama.cpp graph shares the qwen3 layout (split pairs)" },
    ArchLayout { name: "qwen", pairs: Split, proof: "remote-code model; no fixture built" },
    ArchLayout { name: "baichuan", pairs: AdjacentOnlyInLlamaCpp, proof: "fixture:baichuan" },
    ArchLayout { name: "baichuan_m1", pairs: Split, proof: "per-layer head counts and sliding flags; rotary over the whole per-layer head in split order; no llama.cpp converter" },
    ArchLayout { name: "llama", pairs: Adjacent, proof: "fixture:llama" },
    ArchLayout { name: "mistral", pairs: Adjacent, proof: "llama.cpp writes Mistral as llama (adjacent pairs)" },
    ArchLayout { name: "gemma", pairs: Split, proof: "llama.cpp graph rotates half-split pairs; tokenizer probe needs a real SPM fixture" },
    ArchLayout { name: "gemma2", pairs: Split, proof: "llama.cpp graph rotates half-split pairs; tokenizer probe needs a real SPM fixture" },
    ArchLayout { name: "gemma3", pairs: Split, proof: "audited by scripts/gguf_audit.py (no committed fixture)" },
    ArchLayout { name: "gemma4", pairs: Split, proof: "no tiny transformers fixture builds (multimodal config)" },
    ArchLayout { name: "laguna", pairs: Split, proof: "audited by scripts/gguf_audit.py against llama.cpp's converter (see docs/model-coverage.md); no committed fixture" },
    ArchLayout { name: "mimo_v2", pairs: Split, proof: "llama.cpp writes mimo2 (alias); Xiaomi remote config, no fixture built" },
    ArchLayout { name: "gemma3n", pairs: Split, proof: "no tiny transformers fixture builds (multimodal config)" },
    ArchLayout { name: "vaultgemma", pairs: Split, proof: "no llama.cpp converter (vaultgemma has no conversion class)" },
    ArchLayout { name: "xverse_moe", pairs: Split, proof: "no llama.cpp arch or graph for xverse_moe (dense xverse converter cannot map mlp.experts tensors); own files audited against the authors modeling_xverse.py reimplementation in scripts/hf_golden.py (2e-6)" },
    ArchLayout { name: "muse-glimmer", pairs: Adjacent, proof: "proprietary remote config; no fixture built" },
    ArchLayout { name: "olmo2", pairs: Split, proof: "audited by scripts/gguf_audit.py (no committed fixture)" },
    ArchLayout { name: "granite", pairs: Adjacent, proof: "audited by scripts/gguf_audit.py against llama.cpp's converter (see docs/model-coverage.md); no committed fixture" },
    ArchLayout { name: "phi3", pairs: Split, proof: "llama.cpp Phi-3 converter needs a tokenizer.model the fixture synthesizes only approximately" },
    ArchLayout { name: "phimoe", pairs: Split, proof: "committed fixture phimoe-f32.gguf in tests/fixtures/llama-cpp (rule 1 vs llama.cpp, rule 2 1.7e-6)" },
    ArchLayout { name: "granitehybrid", pairs: AdjacentOnlyInLlamaCpp, proof: "audited by scripts/gguf_audit.py: bamba's llama.cpp file carries general.architecture granitehybrid and matches (see docs/model-coverage.md); no committed fixture" },
    ArchLayout { name: "bamba", pairs: Split, proof: "llama.cpp writes Bamba as granitehybrid (conversion/granite.py:426 registers BambaForCausalLM) whose rope type is NORM (llama-model.cpp:3505) but the loader decision runs under granitehybrid for those files; under the name bamba main behaviour (Split) is kept, unproven" },
    ArchLayout { name: "mamba", pairs: NoRotary, proof: "state-space mixer, no rotary embedding" },
    ArchLayout { name: "cohere2", pairs: Adjacent, proof: "audited by scripts/gguf_audit.py against llama.cpp's converter (see docs/model-coverage.md); no committed fixture" },
    ArchLayout { name: "cohere2_moe", pairs: Adjacent, proof: "llama.cpp writes cohere2moe; graph shares the cohere2 rotary placement" },
    ArchLayout { name: "granitemoe", pairs: AdjacentOnlyInLlamaCpp, proof: "audited by scripts/gguf_audit.py (no committed fixture)" },
    ArchLayout { name: "stablelm", pairs: Split, proof: "llama.cpp server returns no probabilities for the tiny fixture" },
    ArchLayout { name: "olmo", pairs: AdjacentOnlyInLlamaCpp, proof: "fixture:olmo" },
    ArchLayout { name: "persimmon", pairs: Split, proof: "llama.cpp has no Persimmon converter" },
    ArchLayout { name: "phi", pairs: Split, proof: "llama.cpp refuses the tiny phi2 fixture shapes" },
    ArchLayout { name: "gpt2", pairs: NoRotary, proof: "audited by scripts/gguf_audit.py against llama.cpp's converter (see docs/model-coverage.md); no committed fixture" },
    ArchLayout { name: "starcoder", pairs: NoRotary, proof: "learned positions (llama.cpp rope type none); no tiny fixture built" },
    ArchLayout { name: "gpt_neo", pairs: Split, proof: "llama.cpp has no GPT-Neo converter" },
    ArchLayout { name: "gptj", pairs: Adjacent, proof: "main behaviour kept: transformers gptj rotate_every_two pairs adjacent (modeling_gptj.py:72); llama.cpp has no GPT-J graph or converter, its NONE rope type (llama-model.cpp:3447) means not implemented; own converter writes rope.dimension_count and rotates (classic.rs:150)" },
    ArchLayout { name: "opt", pairs: NoRotary, proof: "llama.cpp has no OPT converter" },
    ArchLayout { name: "falcon", pairs: Split, proof: "fixture:falcon" },
    ArchLayout { name: "bloom", pairs: NoRotary, proof: "fixture:bloom" },
    ArchLayout { name: "mpt", pairs: NoRotary, proof: "llama.cpp has no MPT converter" },
    ArchLayout { name: "olmo_hybrid", pairs: Split, proof: "llama.cpp has no OlmoHybrid converter" },
    ArchLayout { name: "llama4", pairs: Adjacent, proof: "audited by scripts/gguf_audit.py (no committed fixture)" },
    ArchLayout { name: "minicpm", pairs: Adjacent, proof: "llama.cpp MiniCPM has no converter in this checkout" },
    ArchLayout { name: "minicpm3", pairs: Split, proof: "llama.cpp llama_model_rope_type: NEOX (llama-model.cpp:3593); transformers minicpm3 rotate_half splits halves (modeling_minicpm3.py:179)" },
    ArchLayout { name: "apertus", pairs: Split, proof: "audited by scripts/gguf_audit.py against llama.cpp's converter (see docs/model-coverage.md); no committed fixture" },
    ArchLayout { name: "hy_v3", pairs: Split, proof: "no tiny transformers fixture builds" },
    ArchLayout { name: "exaone_moe", pairs: Split, proof: "llama.cpp writes exaone-moe; its own server rejects the file (missing gating key)" },
    ArchLayout { name: "exaone-moe", pairs: Split, proof: "llama.cpp spelling of exaone_moe (aliased in model.rs); committed fixture exaone-moe-f32.gguf in tests/fixtures/llama-cpp (rule 1 1.5e-6, rule 2 1.2e-6)" },
    ArchLayout { name: "afmoe", pairs: Split, proof: "audited by scripts/gguf_audit.py (no committed fixture)" },
    ArchLayout { name: "kolibri1", pairs: Split, proof: "llama.cpp converter needs the remote Kolibri config; no fixture built" },
    ArchLayout { name: "ergo", pairs: AdjacentOnlyInLlamaCpp, proof: "no tiny transformers fixture builds" },
    ArchLayout { name: "cwm", pairs: Split, proof: "llama.cpp has no CWM converter" },
    ArchLayout { name: "nanbeige", pairs: Adjacent, proof: "no tiny transformers fixture builds" },
    ArchLayout { name: "hyperclovax", pairs: Split, proof: "llama.cpp has no HyperCLOVAX converter" },
    ArchLayout { name: "flex_olmo", pairs: Split, proof: "llama.cpp has no FlexOlmo converter" },
    ArchLayout { name: "nanochat", pairs: Split, proof: "llama.cpp has no NanoChat converter" },
    ArchLayout { name: "jais2", pairs: Split, proof: "audited by scripts/gguf_audit.py (no committed fixture)" },
    ArchLayout { name: "nemotron", pairs: Split, proof: "audited by scripts/gguf_audit.py (no committed fixture)" },
    ArchLayout { name: "internlm2", pairs: Adjacent, proof: "remote-code fixture package not present in this environment" },
    ArchLayout { name: "nemotron_h", pairs: NoRotary, proof: "llama.cpp Nemotron-H attention carries no rotary embedding" },
    ArchLayout { name: "nemotron_h_moe", pairs: NoRotary, proof: "llama.cpp refuses the tiny nemotron_h fixture tensors" },
    ArchLayout { name: "falcon-h1", pairs: Split, proof: "llama.cpp Falcon-H1 converter shape mismatch on the tiny fixture" },
    ArchLayout { name: "jamba", pairs: NoRotary, proof: "llama.cpp Jamba Mamba layers carry no rotary embedding; attention layers untested (fixture tokenizer)" },
    ArchLayout { name: "zamba2", pairs: Split, proof: "llama.cpp has no Zamba2 converter or graph (no Zamba2ForCausalLM in conversion/); rule 2 against transformers in rust/engine/tests/recurrent_families.rs" },
    ArchLayout { name: "kimi-linear", pairs: Adjacent, proof: "llama.cpp Kimi-Linear converter needs the remote config; no fixture built" },
    ArchLayout { name: "mamba2", pairs: NoRotary, proof: "fixture:mamba2" },
    ArchLayout { name: "rwkv6", pairs: NoRotary, proof: "fixture:rwkv6" },
    ArchLayout { name: "rwkv6qwen2", pairs: NoRotary, proof: "llama.cpp converter rejects the tiny fixture (its BPE pre-tokenizer check); direct checkpoint checked in rust/engine/tests/recurrent_families.rs" },
    ArchLayout { name: "rwkv7", pairs: NoRotary, proof: "fixture:rwkv7" },
    ArchLayout { name: "qwen3next", pairs: Split, proof: "llama.cpp converter rejects the tiny fixture (delta-net shapes)" },
    ArchLayout { name: "qwen35", pairs: Split, proof: "llama.cpp converter rejects the tiny fixture (delta-net shapes)" },
    ArchLayout { name: "qwen35moe", pairs: Split, proof: "llama.cpp converter rejects the tiny fixture (delta-net shapes)" },
    ArchLayout { name: "gpt-oss", pairs: Split, proof: "fixture:gptoss" },
    ArchLayout { name: "glm4moe", pairs: Split, proof: "llama.cpp llama_model_rope_type: NEOX unless M-RoPE sections (llama-model.cpp:3660); transformers glm4_moe rotate_half splits halves (modeling_glm4_moe.py:131); llama.cpp converter does not permute (conversion/glm.py:201)" },
    ArchLayout { name: "dots1", pairs: Split, proof: "committed fixture dots1-f32.gguf in tests/fixtures/llama-cpp (kv heads = heads, head_dim 64; rule 1 1.5e-6, rule 2 1.4e-6)" },
    ArchLayout { name: "minimax-m2", pairs: Split, proof: "no tiny transformers fixture builds" },
    ArchLayout { name: "ernie4_5moe", pairs: Adjacent, proof: "llama.cpp writes ernie4_5-moe; committed fixture ernie4_5moe-f32.gguf in tests/fixtures/llama-cpp (rule 1 1.1e-6, rule 2 1.0e-6)" },
    ArchLayout { name: "hunyuan-moe", pairs: Split, proof: "llama.cpp writes hunyuan-moe (alias); qk norms follow rotary there" },
    ArchLayout { name: "glm", pairs: Adjacent, proof: "main behaviour kept, unproven: transformers glm rotate_half takes 0::2/1::2 (modeling_glm.py:158) so own files are Adjacent; llama.cpp has no glm graph (chatglm is the graph)" },
    ArchLayout { name: "glm4", pairs: Adjacent, proof: "llama.cpp GLM-4 converter shares the chatglm vocabulary path" },
    ArchLayout { name: "chatglm", pairs: Adjacent, proof: "remote-code fixture package not present in this environment" },
    ArchLayout { name: "seed_oss", pairs: Split, proof: "audited by scripts/gguf_audit.py against llama.cpp's converter (see docs/model-coverage.md); no committed fixture" },
    ArchLayout { name: "smollm3", pairs: AdjacentOnlyInLlamaCpp, proof: "fixture:smollm3" },
    ArchLayout { name: "arcee", pairs: AdjacentOnlyInLlamaCpp, proof: "audited by scripts/gguf_audit.py (no committed fixture)" },
    ArchLayout { name: "ministral3", pairs: AdjacentOnlyInLlamaCpp, proof: "fixture:ministral3" },
    ArchLayout { name: "mistral3", pairs: AdjacentOnlyInLlamaCpp, proof: "llama.cpp spelling of ministral3" },
    ArchLayout { name: "exaone", pairs: AdjacentOnlyHere, proof: "llama.cpp EXAONE files keep the Hugging Face row order" },
    ArchLayout { name: "ernie4_5", pairs: Adjacent, proof: "audited by scripts/gguf_audit.py against llama.cpp's converter (see docs/model-coverage.md); no committed fixture" },
    ArchLayout { name: "helium", pairs: Adjacent, proof: "llama.cpp has no Helium converter" },
    ArchLayout { name: "bitnet", pairs: AdjacentOnlyHere, proof: "llama.cpp BitNet converter needs tied embeddings; fixture untied" },
    ArchLayout { name: "hunyuan-dense", pairs: Split, proof: "audited by scripts/gguf_audit.py against llama.cpp's converter (see docs/model-coverage.md); no committed fixture" },
    ArchLayout { name: "exaone4", pairs: Split, proof: "audited by scripts/gguf_audit.py against llama.cpp's converter (see docs/model-coverage.md); no committed fixture" },
    ArchLayout { name: "olmo3", pairs: Split, proof: "llama.cpp writes OLMo3 as olmo2" },
    ArchLayout { name: "command-r", pairs: Adjacent, proof: "llama.cpp Command-R shares the cohere2 placement" },
    ArchLayout { name: "starcoder2", pairs: Split, proof: "audited by scripts/gguf_audit.py against llama.cpp's converter (see docs/model-coverage.md); no committed fixture" },
    ArchLayout { name: "gptneox", pairs: Split, proof: "llama.cpp GPT-NeoX rotates half-split pairs (NeoX style in their naming)" },
    ArchLayout { name: "qwen2moe", pairs: Split, proof: "audited by scripts/gguf_audit.py against llama.cpp's converter (see docs/model-coverage.md); no committed fixture" },
    ArchLayout { name: "qwen3moe", pairs: Split, proof: "fixture:qwen3moe" },
    ArchLayout { name: "olmoe", pairs: Split, proof: "llama.cpp server refuses the tiny olmoe fixture shapes" },
    ArchLayout { name: "deepseek", pairs: Adjacent, proof: "remote-code fixture package not present in this environment" },
    ArchLayout { name: "deepseek2", pairs: Adjacent, proof: "fixture:deepseek2" },
    ArchLayout { name: "deepseek4", pairs: Adjacent, proof: "llama.cpp llama_model_rope_type: NORM (llama-model.cpp:3496); transformers deepseek_v4 rotate_half takes 0::2/1::2 (modeling_deepseek_v4.py:179) - kept, proof added" },
    ArchLayout { name: "hy4", pairs: Split, proof: "no tiny transformers fixture builds" },
    ArchLayout { name: "longcat-flash", pairs: Adjacent, proof: "no tiny transformers fixture builds" },
    ArchLayout { name: "inkling", pairs: Split, proof: "llama.cpp has no Inkling converter" },
    ArchLayout { name: "inkling2", pairs: Split, proof: "llama.cpp Inkling2 converter needs the remote config; no fixture built" },
    ArchLayout { name: "inkling2_loop", pairs: Split, proof: "no tiny transformers fixture builds" },
    ArchLayout { name: "minimax3", pairs: Split, proof: "no tiny transformers fixture builds" },
    ArchLayout { name: "k2_horizon", pairs: Split, proof: "remote-code fixture package not present in this environment" },
    ArchLayout { name: "k2-horizon", pairs: Split, proof: "llama.cpp spelling of k2_horizon" },
    ArchLayout { name: "k2horizon", pairs: Split, proof: "spelling variant of k2_horizon" },
    ArchLayout { name: "k2", pairs: Split, proof: "spelling variant of k2_horizon" },
    ArchLayout { name: "g9v3", pairs: Split, proof: "remote-code fixture package not present in this environment" },
    ArchLayout { name: "bailing_moe", pairs: Split, proof: "unproven, main behaviour kept: llama.cpp writes bailingmoe (NORM, llama-model.cpp:3509) and bailingmoe2 (NEOX, llama-model.cpp:3594) under other names; no decision runs under bailing_moe for llama.cpp files; own files stay Split as on main" },
    ArchLayout { name: "ax", pairs: Split, proof: "no tiny transformers fixture builds" },
    ArchLayout { name: "deepseek_moe", pairs: Split, proof: "unproven, main behaviour kept: no llama.cpp arch deepseek_moe; own converter writes deepseek_moe from deepseek_moe configs (plan.rs) without row permutation" },
    ArchLayout { name: "gigachat", pairs: Split, proof: "no tiny transformers fixture builds" },
    ArchLayout { name: "grok", pairs: Split, proof: "no tiny transformers fixture builds" },
    ArchLayout { name: "hrm", pairs: Split, proof: "no tiny transformers fixture builds" },
    ArchLayout { name: "jetmoe", pairs: Split, proof: "no llama.cpp converter for the tiny fixture" },
    ArchLayout { name: "step3", pairs: Split, proof: "remote-code fixture package not present in this environment" },
    ArchLayout { name: "pangu", pairs: Split, proof: "llama.cpp writes pangu-embedded; no tiny fixture built" },
    ArchLayout { name: "param2_moe", pairs: Split, proof: "no tiny transformers fixture builds" },
    ArchLayout { name: "plamo", pairs: Split, proof: "no tiny transformers fixture builds" },
    ArchLayout { name: "step1", pairs: Split, proof: "no tiny transformers fixture builds" },
    ArchLayout { name: "telechat", pairs: Split, proof: "no tiny transformers fixture builds" },
    ArchLayout { name: "zaya1", pairs: Split, proof: "llama.cpp ZayaForCausalLM writes zaya1 with one rope base for all layers; the loader maps it onto zaya (llamacpp_gguf.rs). Rule 1 fixture zaya in rust/engine/tests/recurrent_families.rs" },
    ArchLayout { name: "recurrent_gemma", pairs: Split, proof: "llama.cpp has no RecurrentGemma converter or graph; rule 2 against transformers in rust/engine/tests/recurrent_families.rs" },
    ArchLayout { name: "diffllama", pairs: Split, proof: "no tiny transformers fixture builds" },
    ArchLayout { name: "doge", pairs: Split, proof: "no tiny transformers fixture builds" },
    ArchLayout { name: "zaya", pairs: Split, proof: "direct safetensors and own GGUF against transformers (rust/engine/tests/recurrent_families.rs); llama.cpp files arrive as zaya1 (see zaya1)" },
    ArchLayout { name: "xlstm", pairs: Split, proof: "llama.cpp has no xLSTM converter or graph; no rotary embedding in the mLSTM path; rule 2 against transformers in rust/engine/tests/recurrent_families.rs" },
    ArchLayout { name: "dspine", pairs: Split, proof: "draft-model layout; no tiny fixture built" },
    ArchLayout { name: "dflash", pairs: Split, proof: "draft-model layout; no tiny fixture built" },
    ArchLayout { name: "nemotron_labs_diffusion", pairs: Split, proof: "diffusion layout (dream alias); causal audit not applicable" },
    ArchLayout { name: "sdar", pairs: Split, proof: "no tiny transformers fixture builds" },
    ArchLayout { name: "sdar_moe", pairs: Split, proof: "no tiny transformers fixture builds" },
    ArchLayout { name: "ernie4_5-moe", pairs: Adjacent, proof: "llama.cpp llama_model_rope_type: NORM (llama-model.cpp:3514) under the name ernie4_5-moe BEFORE the alias to ernie4_5moe (model.rs ARCHITECTURE_ALIASES) - the alias branch reads the table under ernie4_5moe which is also Adjacent; transformers ernie4_5_moe rotate_half takes 0::2/1::2 (modeling_ernie4_5_moe.py:131)" },
    ArchLayout { name: "phi2", pairs: Split, proof: "llama.cpp spelling of phi" },
    ArchLayout { name: "vllm-decision2", pairs: Split, proof: "decision model on a Qwen3 backbone (server/decision); the backbone rows are qwen3's, aliased in model.rs before any rotary decision" },
    ArchLayout { name: "graniteswitch", pairs: Adjacent, proof: "llama.cpp spelling of granite (aliased in model.rs); granite rows are adjacent (llama.cpp graph)" },
    ArchLayout { name: "clef", pairs: Split, proof: "decision model on a Qwen3.5 backbone (server/decision); aliased to qwen35 in model.rs before any rotary decision" },
    ArchLayout { name: "clef-omni", pairs: Split, proof: "decision model on a Qwen3-MoE backbone (server/decision); aliased to qwen3moe in model.rs before any rotary decision" },
    ArchLayout { name: "qwen3vl", pairs: Split, proof: "vision-language alias of qwen3 (mrope sections decide the axes)" },
    ArchLayout { name: "qwen3vlmoe", pairs: Split, proof: "vision-language alias of qwen3moe (mrope sections decide the axes)" },
    ArchLayout { name: "qwen2vl", pairs: Split, proof: "vision-language alias of qwen2 (mrope sections decide the axes)" },
    ArchLayout { name: "deepseek32", pairs: Adjacent, proof: "llama.cpp llama_model_rope_type: NORM (llama-model.cpp:3495) under the name deepseek32 BEFORE the alias to deepseek2 (model.rs); both writers keep rows (conversion/deepseek.py DeepseekV32Model does not permute) - kept, proof added" },
    ArchLayout { name: "glm-dsa", pairs: Adjacent, proof: "llama.cpp llama_model_rope_type: NORM (llama-model.cpp:3521) under the name glm-dsa BEFORE the alias to deepseek2 (model.rs); converter does not permute (conversion/glm.py GlmMoeDsaModel) - kept, proof added" },
    ArchLayout { name: "bitnet-b1.58", pairs: AdjacentOnlyHere, proof: "unproven, main behaviour kept: no llama.cpp arch bitnet-b1.58 in this checkout (llama-arch.cpp lists only bitnet); the alias branch in model.rs forces rope.neox true, so the table value does not decide these files" },
    ArchLayout { name: "lfm3", pairs: Split, proof: "llama.cpp spelling of lfm2" },
    ArchLayout { name: "minicpm5_moe", pairs: Split, proof: "llama.cpp llama_model_rope_type: NEOX (llama-model.cpp:3616); alias reaches the loader as glm4moe, whose rows are Split (see glm4moe)" },
    ArchLayout { name: "mimo2", pairs: Split, proof: "llama.cpp spelling of mimo_v2" },
    ArchLayout { name: "cohere2moe", pairs: Adjacent, proof: "llama.cpp llama_model_rope_type: NORM (llama-model.cpp:3489) under the name cohere2moe BEFORE the alias to cohere2_moe (model.rs) - kept, proof added" },
    ArchLayout { name: "xverse", pairs: Adjacent, proof: "llama.cpp llama_model_rope_type: NORM (llama-model.cpp:3486) under the name xverse BEFORE the alias to llama (model.rs); llama.cpp converter permutes (conversion/xverse.py:72) - kept, proof added" },
    ArchLayout { name: "bailingmoe3", pairs: Split, proof: "llama.cpp llama_model_rope_type: MROPE with dimension sections, NORM without (llama-model.cpp:3532); split_rotary_pairs follows the sections in the file (wave4 rule)" },
    ArchLayout { name: "nemochonk", pairs: NoRotary, proof: "llama.cpp llama_model_rope_type: NONE (llama-model.cpp:3463); src/models/nemochonk.cpp applies no rotary embedding" },
    ArchLayout { name: "dory2", pairs: NoRotary, proof: "llama.cpp llama_model_rope_type: NONE (llama-model.cpp:3457); src/models/dory2.cpp applies no rotary embedding" },
];

/// Whether the two writers use different rotary pairs for `arch`.
pub(crate) fn writers_differ(arch: &str) -> bool {
    matches!(rotary_pairs_of(arch), Some(AdjacentOnlyInLlamaCpp | AdjacentOnlyHere))
}

/// The rotary pairs `arch` carries in llama.cpp files, from the table.
pub fn rotary_pairs_of(arch: &str) -> Option<RotaryPairs> {
    ARCH_LAYOUTS.iter().find(|l| l.name == arch).map(|l| l.pairs)
}

/// `true`: the rotary pairs are `(i, i + dims/2)`; `false`: they are `(2i, 2i + 1)`. The key `<arch>.rope.neox` decides when the
/// file has it, otherwise the writer of the file and the architecture.
pub fn split_rotary_pairs(meta: &Map<String, Value>, arch: &str) -> bool {
    if let Some(explicit) = meta.get(&format!("{arch}.rope.neox")).or_else(|| meta.get("rope.neox")).and_then(Value::as_bool) {
        return explicit;
    }
    if arch == "bailingmoe3" {
        // llama.cpp reads text files with adjacent pairs (NORM) and VL files with section lanes
        // (MROPE, split pairs); both writers store the checkpoint rows unchanged, so the
        // dimension sections in the file decide (`use_mrope` in llama.cpp: first two entries > 0)
        let sections = meta.get("bailingmoe3.rope.dimension_sections").and_then(Value::as_array);
        return sections.is_some_and(|a| a.iter().take(2).all(|v| v.as_u64().is_some_and(|n| n > 0)));
    }
    let foreign = written_by_llama_cpp(meta);
    match rotary_pairs_of(arch) {
        Some(AdjacentOnlyInLlamaCpp) => !foreign,
        Some(AdjacentOnlyHere) => foreign,
        Some(Adjacent) => false,
        Some(Split | NoRotary) => true,
        // an architecture without a table row keeps the historical default: the llama.cpp
        // writer's adjacent-only list and the adjacent list below; the engine's table test
        // fails until such a row is added
        None => {
            !matches!(
                arch,
                "llama" | "nanbeige" | "bitnet" | "exaone" | "muse-glimmer" | "mistral" | "deepseek" | "deepseek2" | "kimi-linear"
                    | "longcat-flash" | "ernie4_5" | "helium" | "ernie4_5moe" | "llama4" | "glm" | "glm4" | "chatglm" | "granite"
                    | "minicpm" | "gptj" | "internlm2" | "command-r" | "cohere2" | "cohere2_moe" | "cohere"
            )
        }
    }
}

/// The architecture whose `row_permutation` turns Q/K rows in Hugging Face order (a LoRA adapter) into the row order of this file;
/// `None` when the file keeps the Hugging Face order.
pub(crate) fn adapter_row_order<'a>(meta: &Map<String, Value>, arch: &'a str) -> Option<&'a str> {
    match arch {
        "qwen3next" | "g9v3" => Some(arch),
        "llama" | "nanbeige" | "mistral" | "granite" | "muse-glimmer" | "deepseek" | "exaone" | "minicpm" | "bitnet" | "arcee" | "granitehybrid"
        | "granitemoe" | "olmo" | "smollm3"
            if !split_rotary_pairs(meta, arch) =>
        {
            Some("llama")
        }
        _ => None,
    }
}

/// Base of the rotary embedding when the file does not name one: llama.cpp leaves the key out when the model configuration has no
/// `rope_theta` and then uses 10000; files of this converter without the key mean 1000000.
pub fn default_rope_base(meta: &Map<String, Value>) -> f32 {
    if written_by_llama_cpp(meta) {
        10_000.0
    } else {
        1_000_000.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn meta(v: Value) -> Map<String, Value> {
        v.as_object().unwrap().clone()
    }

    #[test]
    fn the_writer_of_the_file_decides_the_rotary_pairs() {
        let own = meta(json!({"general.alignment": 32}));
        for mark in ["general.file_type", "general.quantization_version"] {
            let foreign = meta(json!({mark: 2}));
            for arch in ["arcee", "baichuan", "ergo", "granitehybrid", "granitemoe", "ministral3", "mistral3", "olmo", "smollm3"] {
                assert!(split_rotary_pairs(&own, arch), "{arch}: own file");
                assert!(!split_rotary_pairs(&foreign, arch), "{arch}: llama.cpp file");
            }
            for arch in ["bitnet", "exaone"] {
                assert!(!split_rotary_pairs(&own, arch), "{arch}: own file");
                assert!(split_rotary_pairs(&foreign, arch), "{arch}: llama.cpp file");
            }
            for (arch, split) in [("llama", false), ("granite", false), ("qwen2", true), ("olmo2", true)] {
                assert_eq!((split_rotary_pairs(&own, arch), split_rotary_pairs(&foreign, arch)), (split, split), "{arch}");
            }
        }
    }

    #[test]
    fn the_key_in_the_file_wins() {
        let m = meta(json!({"general.file_type": 7, "smollm3.rope.neox": true, "llama.rope.neox": true}));
        assert!(split_rotary_pairs(&m, "smollm3") && split_rotary_pairs(&m, "llama"));
        assert_eq!(adapter_row_order(&m, "smollm3"), None);
        assert_eq!(adapter_row_order(&m, "llama"), None);
    }

    #[test]
    fn bailingmoe3_pairs_follow_the_dimension_sections() {
        // text files (no sections) read with adjacent pairs by both writers' readers
        for m in [meta(json!({})), meta(json!({"general.file_type": 7})), meta(json!({"bailingmoe3.rope.dimension_sections": [8, 0, 0, 0]}))] {
            assert!(!split_rotary_pairs(&m, "bailingmoe3"));
        }
        // VL files carry sections whose first two entries are positive
        let vl = meta(json!({"bailingmoe3.rope.dimension_sections": [8, 12, 12, 0]}));
        assert!(split_rotary_pairs(&vl, "bailingmoe3"));
        // an explicit key still wins
        let m = meta(json!({"bailingmoe3.rope.dimension_sections": [8, 12, 12, 0], "bailingmoe3.rope.neox": false}));
        assert!(!split_rotary_pairs(&m, "bailingmoe3"));
    }

    #[test]
    fn adapters_follow_the_rows_of_the_file() {
        let (own, foreign) = (meta(json!({})), meta(json!({"general.file_type": 7})));
        assert_eq!((adapter_row_order(&own, "smollm3"), adapter_row_order(&foreign, "smollm3")), (None, Some("llama")));
        assert_eq!((adapter_row_order(&own, "bitnet"), adapter_row_order(&foreign, "bitnet")), (Some("llama"), None));
        assert_eq!((adapter_row_order(&own, "llama"), adapter_row_order(&foreign, "llama")), (Some("llama"), Some("llama")));
        assert_eq!((adapter_row_order(&own, "qwen3"), adapter_row_order(&foreign, "glm4")), (None, None));
    }
}
