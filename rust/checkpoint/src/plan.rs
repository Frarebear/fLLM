//! Architecture plans: how a Hugging Face `config.json` and tensor names become GGUF metadata and
//! tensor names (llama.cpp conventions, so the files also load elsewhere).
use crate::gguf::Meta;
use serde_json::Value;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Family {
    Llama,
    Qwen,
    Gemma,
    Olmo2,
    Phi3,
    Deepseek,
    Cohere,
    Starcoder2,
    Neox,
    Glm,
    GptOss,
    Qwen3Next,
    Mamba,
    Nemotron,
    NemoChonk,
    Classic,
}

/// Result of mapping one Hugging Face tensor name.
#[derive(Debug, PartialEq)]
pub(crate) enum Mapped {
    /// Not needed (rotary caches and similar buffers).
    Skip,
    Tensor {
        name: String,
        /// Constant added to every element (Gemma stores `1 + weight` for its RMS norms).
        add: f32,
    },
    /// A whole-layer fused expert tensor (GPT-OSS) that the converter splits itself.
    Fused { layer: u64, part: String },
    /// A matrix stored `[in, out]` (GPT-2's Conv1D) that is written `[out, in]`.
    Transposed { name: String },
    /// One expert's matrix; all experts of a layer are stacked into `name` in index order.
    Expert { name: String, index: usize },
    /// QRWKV `time_maa_w1`/`time_maa_w2`: stacks in r,k,v,w,g order that the converter writes in
    /// the shared RWKV-6 kernel's w,k,v,r,g order (and transposed, like the plain RWKV-6 adapters).
    Rwkv6qwen2W2 { layer: String },
    Rwkv6qwen2W1 { layer: String },
}

pub(crate) struct Plan {
    pub arch: String,
    pub family: Family,
    pub meta: Vec<(String, Meta)>,
    pub norm_add: f32,
    pub layers: u64,
    /// Mixture-of-experts feed-forward layers.
    pub moe: bool,
    /// Gate and up projections (false: a single up projection).
    pub gated: bool,
    /// Which layers use experts (the others keep a dense feed-forward).
    pub moe_layers: Vec<bool>,
    /// DeepSeek: queries go through a low-rank bottleneck.
    pub q_lora: bool,
    /// Expert tensors use the Mixtral `w1/w2/w3` names.
    pub(crate) mixtral_names: bool,
    /// Synthesised tensors: name, f32 values.
    pub synthesized: Vec<(String, Vec<f32>)>,
    /// Gated DeltaNet layers (Qwen3-Next / Qwen3.5).
    pub linear: Option<LinearDims>,
    /// Nemotron-H layer kinds: `M` Mamba, `*` attention, `-` MLP, `E` experts.
    pub kinds: Vec<u8>,
    /// Older families with their own tensor names (GPT-2, Falcon, BLOOM, ...).
    pub classic: Option<crate::classic::Classic>,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct LinearDims {
    pub k_heads: usize,
    pub v_heads: usize,
    pub k_dim: usize,
    pub v_dim: usize,
}

fn num(v: &Value, k: &str) -> Option<u64> {
    v.get(k).and_then(Value::as_u64)
}
/// Scalar config value that may also be a uniform per-layer list (Hunyuan-MoE: `moe_topk`, `moe_intermediate_size`, `num_shared_expert`).
/// A list whose entries differ is an error naming the key: per-layer widths are not implemented for these fields.
fn num1(v: &Value, k: &str) -> Result<Option<u64>, String> {
    match v.get(k) {
        Some(Value::Number(n)) => Ok(n.as_u64()),
        Some(Value::Array(list)) => {
            let Some(first) = list.first().and_then(Value::as_u64) else {
                return Err(format!("{k} list is empty or non-integer"));
            };
            if list.iter().all(|x| x.as_u64() == Some(first)) {
                Ok(Some(first))
            } else {
                Err(format!("{k} list is not uniform: {:?}", list.iter().filter_map(Value::as_u64).collect::<Vec<_>>()))
            }
        }
        _ => Ok(None),
    }
}
fn flt(v: &Value, k: &str) -> Option<f64> {
    v.get(k).and_then(Value::as_f64)
}

/// RoPE settings for one layer kind, from either `rope_parameters` (transformers 5) or the older
/// `rope_theta` / `rope_scaling` pair.
pub(crate) struct RopeParams {
    pub theta: Option<f64>,
    pub kind: String,
    pub raw: Value,
}

pub(crate) fn rope_params(cfg: &Value, layer_type: Option<&str>) -> RopeParams {
    let mut raw = Value::Null;
    if let Some(p) = cfg.get("rope_parameters").filter(|v| v.is_object()) {
        raw = match layer_type.and_then(|t| p.get(t)).filter(|v| v.is_object()) {
            Some(per_layer) => per_layer.clone(),
            None if p.get("rope_type").is_some() || p.get("rope_theta").is_some() => p.clone(),
            None => p
                .as_object()
                .and_then(|m| m.values().find(|v| v.is_object()))
                .cloned()
                .unwrap_or(Value::Null),
        };
    }
    if raw.is_null() {
        raw = cfg
            .get("rope_scaling")
            .filter(|v| v.is_object())
            .cloned()
            .unwrap_or(Value::Null);
    }
    let kind = raw
        .get("rope_type")
        .or_else(|| raw.get("type"))
        .and_then(Value::as_str)
        .unwrap_or("default")
        .to_ascii_lowercase();
    let named = layer_type.is_some_and(|t| cfg.get("rope_parameters").and_then(|p| p.get(t)).is_some_and(Value::is_object));
    let shared = || flt(&raw, "rope_theta").or_else(|| flt(cfg, "rope_theta"));
    let theta = if layer_type == Some("sliding_attention") && !named {
        // The older spelling names the base of the sliding layers beside `rope_theta`, which belongs
        // to the global layers only: `rope_local_base_freq` in Gemma 3, `swa_rope_theta` in MiMo-V2.
        // Gemma 3 without the key has a default of its own (the caller's), never the global base.
        let gemma3 = cfg.get("model_type").and_then(Value::as_str).is_some_and(|m| m.starts_with("gemma3"));
        flt(cfg, "rope_local_base_freq")
            .or_else(|| flt(cfg, "swa_rope_theta"))
            .or_else(|| if gemma3 { None } else { shared() })
    } else {
        shared()
    };
    RopeParams { theta, kind, raw }
}

/// Which Llama-4 layers apply rotary embeddings (the others are NoPE layers).
fn llama4_rope_flags(cfg: &Value, layers: u64) -> Vec<bool> {
    match cfg.get("no_rope_layers").and_then(Value::as_array) {
        Some(list) if list.len() == layers as usize => {
            list.iter().map(|v| v.as_u64() != Some(0)).collect()
        }
        _ => {
            let interval = num(cfg, "no_rope_layer_interval").unwrap_or(4).max(1);
            (0..layers).map(|i| (i + 1) % interval != 0).collect()
        }
    }
}

/// Replace the metadata entry `key` (or add it).
fn set_meta(meta: &mut Vec<(String, Meta)>, key: &str, value: Meta) {
    match meta.iter_mut().find(|(k, _)| k == key) {
        Some(entry) => entry.1 = value,
        None => meta.push((key.to_owned(), value)),
    }
}

/// Baichuan positions and head, from the nine released repositories (first generation against
/// Baichuan2, checked against each repository's `modeling_baichuan.py`): the 7B shapes carry
/// `max_position_embeddings` and use rotary positions, the 13B shapes carry only
/// `model_max_length` and use ALiBi. The generations are the tokenizers: the first generation
/// (vocab 64000: Baichuan-7B, Baichuan-13B-Base/Chat) uses a plain linear head in both shapes;
/// Baichuan2 (vocab 125696) uses a `NormHead` in both. The architecture name does not separate
/// the generations (both 13B generations declare `BaichuanForCausalLM`), and no other config
/// key does either (`z_loss_weight` and `tokenizer_class` appear on only some Baichuan2
/// configs), so the rule is: plain head exactly for the 64k generation. The tiny-random
/// repositories carry the same keys at 2 layers, so neither the layer count nor the name is
/// part of the rule. A config with neither length key is refused: its positions cannot be
/// told apart.
pub(crate) fn baichuan_variant(cfg: &Value) -> Result<BaichuanVariant, String> {
    let has_rope_len = cfg.get("max_position_embeddings").and_then(Value::as_u64).is_some();
    let has_model_len = cfg.get("model_max_length").and_then(Value::as_u64).is_some();
    // Baichuan2 normalizes the head rows on its first evaluation forward pass; the first
    // generation (the 64000 tokenizer) keeps the plain linear head.
    let norm_head = num(cfg, "vocab_size") != Some(64000);
    match (has_rope_len, has_model_len) {
        (true, _) => Ok(BaichuanVariant::Rope { norm_head }),
        (false, true) => Ok(BaichuanVariant::Alibi { norm_head }),
        (false, false) => Err(
            "baichuan config carries neither max_position_embeddings (7B rotary shape) nor model_max_length (13B ALiBi shape); the variant cannot be told apart".into(),
        ),
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum BaichuanVariant {
    Rope { norm_head: bool },
    Alibi { norm_head: bool },
}

pub(crate) fn baichuan_norm_head(cfg: &Value) -> bool {
    match baichuan_variant(cfg) {
        Ok(BaichuanVariant::Rope { norm_head } | BaichuanVariant::Alibi { norm_head }) => norm_head,
        Err(_) => false,
    }
}

fn baichuan_alibi(cfg: &Value) -> bool {
    matches!(baichuan_variant(cfg), Ok(BaichuanVariant::Alibi { .. }))
}

fn family_for(model_type: &str) -> Option<(Family, &'static str)> {
    Some(match model_type {
        "llama" => (Family::Llama, "llama"),
        "nanbeige" => (Family::Llama, "nanbeige"),
        "mistral" => (Family::Llama, "mistral"),
        // Ministral 8B: Mistral with a sliding/full attention pattern per layer (`layer_types`)
        "ministral" => (Family::Llama, "mistral"),
        "mixtral" => (Family::Llama, "llama"),
        "qwen2_moe" => (Family::Qwen, "qwen2moe"),
        "qwen3_moe" => (Family::Qwen, "qwen3moe"),
        "olmoe" => (Family::Qwen, "olmoe"),
        "qwen2" => (Family::Qwen, "qwen2"),
        "qwen3" => (Family::Qwen, "qwen3"),
        "k2_horizon" => (Family::Llama, "k2_horizon"),
        "g9v3" => (Family::Llama, "g9v3"),
        "gemma" => (Family::Gemma, "gemma"),
        "gemma2" => (Family::Gemma, "gemma2"),
        "gemma3_text" | "gemma3" => (Family::Gemma, "gemma3"),
        "gemma4_text" | "gemma4" => (Family::Gemma, "gemma4"),
        "gemma3n_text" | "gemma3n" => (Family::Gemma, "gemma3n"),
        "muse_glimmer" | "muse_glimmer_text" => (Family::Gemma, "muse-glimmer"),
        "vaultgemma" => (Family::Gemma, "vaultgemma"),
        "olmo2" => (Family::Olmo2, "olmo2"),
        "phi3" => (Family::Phi3, "phi3"),
        "phimoe" => (Family::Llama, "phimoe"),
        "granite" => (Family::Llama, "granite"),
        "granite_swa" => (Family::Llama, "granite"),
        "granitemoe_swa" => (Family::Llama, "granitemoe"),
        "deepseek_v2" | "deepseek_v3" | "kimi_k2" | "glm4_moe_lite" | "bailing_moe" | "bailing_hybrid" | "sarvam_mla" => (Family::Deepseek, "deepseek2"),
        // DeepSeek-V3.2 / GLM-5: MLA + MoE with a lightning indexer (sparse attention). The indexer tensors are dropped and attention is
        // dense, which equals the sparse result while the context is not longer than `index_topk`.
        "deepseek_v32" | "glm_moe_dsa" => (Family::Deepseek, "deepseek2"),
        "sarvam_moe" => (Family::Qwen, "qwen2moe"),
        "trinity" => (Family::Llama, "afmoe"),
        "mistral_large" => (Family::Llama, "mistral"),
        // Mistral Large 3 is a DeepSeek-V3-style model (MLA + MoE), not dense Llama.
        "mistral_large_3" => (Family::Deepseek, "deepseek2"),
        "internlm3" => (Family::Llama, "llama"),
        "mimo" => (Family::Qwen, "qwen2"),
        "solar" => (Family::Llama, "llama"),
        "orion" => (Family::Llama, "llama"),
        "iquestcoder" => (Family::Llama, "llama"),
        "xverse" => (Family::Llama, "llama"),
        "persimmon" => (Family::Llama, "persimmon"),
        "intellect" | "intellect_3" => (Family::Llama, "llama"),
        "cohere" => (Family::Cohere, "command-r"),
        "cohere2" => (Family::Cohere, "cohere2"),
        "starcoder2" => (Family::Starcoder2, "starcoder2"),
        "gpt_neox" => (Family::Neox, "gptneox"),
        "glm" => (Family::Glm, "glm"),
        "glm4" => (Family::Glm, "glm4"),
        "seed_oss" => (Family::Llama, "seed_oss"),
        "smollm3" => (Family::Llama, "smollm3"),
        "arcee" => (Family::Llama, "arcee"),
        "ministral3" => (Family::Llama, "ministral3"),
        "ernie4_5" => (Family::Llama, "ernie4_5"),
        "helium" => (Family::Llama, "helium"),
        "bitnet" => (Family::Llama, "bitnet"),
        "hunyuan_v1_dense" => (Family::Llama, "hunyuan-dense"),
        "exaone4" => (Family::Olmo2, "exaone4"),
        "olmo3" => (Family::Olmo2, "olmo3"),
        "gpt_oss" => (Family::GptOss, "gpt-oss"),
        "qwen3_next" => (Family::Qwen3Next, "qwen3next"),
        "mamba2" => (Family::Mamba, "mamba2"),
        "mamba" | "falcon_mamba" => (Family::Mamba, "mamba"),
        "nemotron_h" => (Family::Nemotron, "nemotron_h"),
        "granitemoehybrid" | "granite4" | "granite_4" => (Family::Llama, "granitehybrid"),
        "jetnemotron" => (Family::Nemotron, "nemotron_h"),
        "bamba" => (Family::Llama, "bamba"),
        "rwkv6" | "rwkv_6" => (Family::Mamba, "rwkv6"),
        "rwkv6qwen2" => (Family::Mamba, "rwkv6qwen2"),
        "rwkv7" | "rwkv_7" => (Family::Mamba, "rwkv7"),
        "xlstm" | "xlstm_lm" => (Family::Mamba, "xlstm"),
        "hrm_text" | "hrm" => (Family::Llama, "hrm"),
        "zaya1" => (Family::Llama, "zaya1"),
        "falcon_h1" => (Family::Llama, "falcon-h1"),
        "jamba" => (Family::Llama, "jamba"),
        "solar_open" => (Family::Qwen, "glm4moe"),
        "jais2" => (Family::Llama, "jais2"),
        "nemotron" => (Family::Llama, "nemotron"),
        "sdar" => (Family::Qwen, "sdar"),
        "sdar_moe" => (Family::Qwen, "sdar_moe"),
        "internlm2" => (Family::Llama, "internlm2"),
        "cwm" => (Family::Llama, "cwm"),
        "hy_v3" => (Family::Llama, "hy_v3"),
        "minicpm3" | "minicpm_sala" => (Family::Deepseek, "minicpm3"),
        "kimi_linear" | "kimi_k3" => (Family::Deepseek, "kimi-linear"),
        "bailing_moe_v3" | "bailingmoev3" | "ling3" | "ling" => (Family::Deepseek, "kimi-linear"),
        "glm5_flash" | "glm_5_3_flash" | "glm5_next" => (Family::Deepseek, "kimi-linear"),
        "apertus" => (Family::Llama, "apertus"),
        "llama4_text" | "llama4" => (Family::Llama, "llama4"),
        "olmo_hybrid" => (Family::Llama, "olmo_hybrid"),
        "stablelm" => (Family::Llama, "stablelm"),
        "granitemoe" | "granitemoeshared" => (Family::Llama, "granitemoe"),
        "glm4v_text" => (Family::Glm, "glm4"),
        "glm4v_moe_text" => (Family::Qwen, "glm4moe"),
        "olmo" => (Family::Llama, "olmo"),
        "phi" => (Family::Llama, "phi"),
        "exaone_moe" => (Family::Qwen, "exaone_moe"),
        "afmoe" => (Family::Llama, "afmoe"),
        "kolibri1" => (Family::Llama, "kolibri1"),
        "ergo" => (Family::Llama, "ergo"),
        "hyperclovax" => (Family::Llama, "hyperclovax"),
        "flex_olmo" => (Family::Olmo2, "flex_olmo"),
        "nanochat" => (Family::Llama, "nanochat"),
        "youtu" | "youtu_llm" => (Family::Deepseek, "deepseek2"),
        "mistral4" => (Family::Deepseek, "deepseek2"),
        "qwen2_vl_text" | "qwen2_5_vl_text" => (Family::Qwen, "qwen2"),
        "qwen3_vl_text" => (Family::Qwen, "qwen3"),
        "qwen3_vl_moe_text" => (Family::Qwen, "qwen3moe"),
        "qwen2_5_omni_text" => (Family::Qwen, "qwen2"),
        "qwen3_omni_moe_text" => (Family::Qwen, "qwen3moe"),
        "qwen3_5" | "qwen3_5_text" | "qwen3_5_moe" | "qwen3_5_moe_text" => (Family::Qwen3Next, "qwen3next"),
        "glm4_moe" | "minicpm5_moe" => (Family::Qwen, "glm4moe"),
        "dots1" => (Family::Qwen, "dots1"),
        "minimax_m2" => (Family::Qwen, "minimax-m2"),
        "ernie4_5_moe" => (Family::Llama, "ernie4_5moe"),
        "hunyuan_v1_moe" => (Family::Llama, "hunyuan-moe"),
        "deepseek" => (Family::Llama, "deepseek"),
        "deepseek_moe" => (Family::Qwen, "deepseek_moe"),
        "baichuan" | "baichuan2" => (Family::Llama, "baichuan"),
        "baichuan_m1" => (Family::Llama, "baichuan_m1"),
        "qwen" => (Family::Qwen, "qwen"),
        "exaone" | "exaone3" => (Family::Llama, "exaone"),
        "chatglm" => (Family::Glm, "chatglm"),
        "minicpm" => (Family::Llama, "minicpm"),
        "telechat" | "telechat2" | "teleflm" => (Family::Llama, "telechat"),
        "step1" => (Family::Llama, "step1"),
        "step3" | "step3_moe" => (Family::Qwen, "step3"),
        "plamo" | "plamo3" | "plamo_3" => (Family::Llama, "plamo"),
        "grok" | "grok1" | "grok_1" | "grok-1" => (Family::Llama, "grok"),
        "xverse_moe" => (Family::Llama, "xverse_moe"),
        "cohere2_moe" => (Family::Cohere, "cohere2_moe"),
        "jetmoe" => (Family::Qwen, "jetmoe"),
        "gigachat" | "gigachat3_5" => (Family::Llama, "gigachat"),
        "ax_k1" | "ax_k2" | "a_x" => (Family::Llama, "ax"),
        "hy_v4" => (Family::Llama, "hy_v4"),
        "pangu" => (Family::Llama, "pangu"),
        "param2_moe" => (Family::Qwen, "param2_moe"),
        "ling_moe" | "bailing" | "bailing_v2" => (Family::Deepseek, "deepseek2"),
        "mellum" => (Family::Qwen, "qwen3moe"),
        "laguna" => (Family::Qwen, "laguna"),
        "mimo_v2_flash" => (Family::Qwen, "mimo_v2"),
        _ => return None,
    })
}

/// DBRX nests its attention/expert dimensions and uses different top-level names.
pub(crate) fn dbrx_config(cfg: &Value) -> Result<Value, String> {
    let mut out = cfg.clone();
    for (target, source) in [
        ("hidden_size", "d_model"),
        ("num_hidden_layers", "n_layers"),
        ("num_attention_heads", "n_heads"),
        ("max_position_embeddings", "max_seq_len"),
    ] {
        out[target] = cfg
            .get(source)
            .cloned()
            .ok_or_else(|| format!("DBRX config requires {source}"))?;
    }
    let attn = cfg
        .get("attn_config")
        .ok_or("DBRX config requires attn_config")?;
    let ffn = cfg
        .get("ffn_config")
        .ok_or("DBRX config requires ffn_config")?;
    for (target, source) in [
        ("intermediate_size", "ffn_hidden_size"),
        ("num_experts", "moe_num_experts"),
        ("num_experts_per_tok", "moe_top_k"),
    ] {
        out[target] = ffn
            .get(source)
            .cloned()
            .ok_or_else(|| format!("DBRX ffn_config requires {source}"))?;
    }
    out["num_key_value_heads"] = attn.get("kv_n_heads").cloned().unwrap_or(1.into());
    out["hidden_act"] = ffn
        .get("ffn_act_fn")
        .and_then(|v| v.get("name"))
        .cloned()
        .unwrap_or("silu".into());
    // All three torch.nn.LayerNorm modules use the PyTorch default epsilon.
    out["layer_norm_eps"] = 1e-5.into();
    out["rope_theta"] = attn.get("rope_theta").cloned().unwrap_or(10000.0.into());
    Ok(out)
}

/// LFM2 adjusts the dense FFN width before creating its projections.
pub(crate) fn lfm2_config(cfg: &Value) -> Result<Value, String> {
    let mut out = cfg.clone();
    let width = cfg
        .get("block_ff_dim")
        .or_else(|| cfg.get("intermediate_size"))
        .and_then(Value::as_u64)
        .ok_or("LFM2 requires intermediate_size")?;
    let mut width = width;
    if !matches!(
        cfg.get("model_type").and_then(Value::as_str),
        Some("lfm2_moe" | "lfm3")
    ) && cfg.get("block_auto_adjust_ff_dim").and_then(Value::as_bool) != Some(false)
    {
        width = width.checked_mul(2).ok_or("LFM2 FFN width overflow")? / 3;
        let multiplier = cfg.get("block_ffn_dim_multiplier");
        if multiplier.is_none_or(|v| !v.is_null()) {
            let multiplier = multiplier.and_then(Value::as_f64).unwrap_or(1.0);
            if !multiplier.is_finite() || multiplier <= 0.0 {
                return Err("LFM2 block_ffn_dim_multiplier must be finite and positive".into());
            }
            let adjusted = multiplier * width as f64;
            if adjusted >= u32::MAX as f64 {
                return Err("LFM2 FFN width exceeds u32".into());
            }
            width = adjusted as u64;
            let multiple = num(cfg, "block_multiple_of").unwrap_or(256);
            if multiple == 0 {
                return Err("LFM2 block_multiple_of must be positive".into());
            }
            width = width
                .checked_add(multiple - 1)
                .ok_or("LFM2 FFN width overflow")?
                / multiple
                * multiple;
        }
    }
    if width == 0 || width > u32::MAX as u64 {
        return Err("invalid LFM2 FFN width".into());
    }
    out["intermediate_size"] = width.into();
    out["rms_norm_eps"] = cfg.get("norm_eps").cloned().unwrap_or(1e-5.into());
    out["tie_word_embeddings"] = cfg
        .get("tie_embedding")
        .or_else(|| cfg.get("tie_word_embeddings"))
        .cloned()
        .unwrap_or(true.into());
    Ok(out)
}

impl Plan {
    fn from_lfm2(cfg: &Value) -> Result<Self, String> {
        let mut normalized = lfm2_config(cfg)?;
        let moe = cfg.get("model_type").and_then(Value::as_str) == Some("lfm2_moe");
        let is_lfm3 = cfg.get("model_type").and_then(Value::as_str) == Some("lfm3");
        let (family_arch, arch) = if moe {
            ("qwen3moe", "lfm2moe")
        } else {
            ("qwen2", "lfm2")
        };
        normalized["model_type"] = if moe { "qwen3_moe" } else { "qwen2" }.into();
        if moe {
            normalized["norm_topk_prob"] =
                cfg.get("norm_topk_prob").cloned().unwrap_or(true.into());
            if cfg.get("layer_types").and_then(Value::as_array).is_none() {
                return Err("LFM2-MoE requires an explicit layer_types list".into());
            }
        }
        let mut plan = Self::from_config(&normalized)?;
        plan.arch = arch.into();
        for (key, value) in &mut plan.meta {
            *key = key.replace(&format!("{family_arch}."), &format!("{arch}."));
            if key == "general.architecture"
                || (key == "general.name" && cfg.get("_name_or_path").is_none())
            {
                *value = Meta::Str(arch.into());
            }
        }
        let kinds = if let Some(types) = cfg.get("layer_types").and_then(Value::as_array) {
            if types.len() != plan.layers as usize {
                return Err("LFM2 layer_types length differs from num_hidden_layers".into());
            }
            types
                .iter()
                .map(|kind| match kind.as_str() {
                    Some("full_attention") => Ok(b'A'),
                    Some("sliding_attention") => Ok(b'S'),
                    Some("conv") => Ok(b'C'),
                    _ => Err(format!("unsupported LFM2 layer type {kind}")),
                })
                .collect::<Result<Vec<_>, _>>()?
        } else {
            let indices = cfg.get("full_attn_idxs").and_then(Value::as_array);
            if let Some(indices) = indices {
                if indices
                    .iter()
                    .any(|i| i.as_u64().is_none_or(|n| n >= plan.layers))
                {
                    return Err("LFM2 full_attn_idxs contains an invalid layer index".into());
                }
            }
            (0..plan.layers)
                .map(|i| {
                    if indices.is_none_or(|list| list.iter().any(|v| v.as_u64() == Some(i))) {
                        b'A'
                    } else {
                        b'C'
                    }
                })
                .collect()
        };
        if let (Some(window), true) = (num(cfg, "sliding_window").filter(|&w| w > 0), kinds.contains(&b'S')) {
            let swa_flags: Vec<bool> = kinds.iter().map(|&k| k == b'S').collect();
            set_meta(&mut plan.meta, &format!("{arch}.attention.sliding_window"), Meta::U32(window as u32));
            set_meta(&mut plan.meta, &format!("{arch}.attention.sliding_window_pattern"), Meta::Bools(swa_flags));
        }
        if is_lfm3 {
            let hidden = num(cfg, "hidden_size").unwrap_or(0);
            let heads = num(cfg, "num_attention_heads").unwrap_or(1).max(1);
            let head_dim = num(cfg, "head_dim").unwrap_or(hidden / heads);
            let global = rope_params(cfg, Some("full_attention"));
            let local = rope_params(cfg, Some("sliding_attention"));
            if let Some(theta) = local.theta {
                set_meta(&mut plan.meta, &format!("{arch}.rope.freq_base_swa"), Meta::F32(theta as f32));
                let local_dims = (head_dim as f64 * flt(&local.raw, "partial_rotary_factor").unwrap_or(1.0)).round() as u64;
                set_meta(&mut plan.meta, &format!("{arch}.rope.dimension_count_swa"), Meta::U32(local_dims as u32));
            }
            if let Some(p) = flt(&global.raw, "partial_rotary_factor").filter(|p| *p > 0.0 && (*p - 1.0).abs() > 1e-9) {
                let angles = ((head_dim as f64 * p) / 2.0).round() as usize;
                let half = (head_dim / 2) as usize;
                if angles > 0 && angles < half {
                    set_meta(&mut plan.meta, &format!("{arch}.rope.dimension_count"), Meta::U32(head_dim as u32));
                    let mut divisors = vec![1.0f32; angles];
                    divisors.resize(half, 1.0e30);
                    plan.synthesized.push(("rope_freqs.weight".to_owned(), divisors));
                }
            }
        }
        let kernel = num(cfg, "conv_L_cache").unwrap_or(3);
        if kernel == 0 || kernel > u32::MAX as u64 {
            return Err("LFM2 conv_L_cache must be a positive u32".into());
        }
        plan.meta
            .push((format!("{arch}.shortconv.kernel"), Meta::U32(kernel as u32)));
        plan.meta.push((
            format!("{arch}.shortconv.layer_flags"),
            Meta::Bools(kinds.iter().map(|&k| k == b'C').collect()),
        ));
        plan.kinds = kinds;
        if moe {
            let dense = num(cfg, "num_dense_layers").unwrap_or(2);
            if dense > plan.layers {
                return Err("LFM2-MoE num_dense_layers exceeds num_hidden_layers".into());
            }
            let scale = flt(cfg, "routed_scaling_factor").unwrap_or(1.0);
            if !scale.is_finite() {
                return Err("LFM2-MoE routed_scaling_factor must be finite".into());
            }
            plan.moe_layers = (0..plan.layers).map(|i| i >= dense).collect();
            plan.meta.push((
                format!("{arch}.leading_dense_block_count"),
                Meta::U32(dense as u32),
            ));
            plan.meta
                .push((format!("{arch}.expert_gating_func"), Meta::U32(2)));
            plan.meta.push((
                format!("{arch}.expert_weights_scale"),
                Meta::F32(scale as f32),
            ));
        }
        Ok(plan)
    }

    /// Nemotron-H: every layer is one mixer (Mamba-2, attention, MLP or experts).
    fn from_nemotron(cfg: &Value, arch: &str) -> Result<Self, String> {
        let get = |k: &str| num(cfg, k).ok_or_else(|| format!("config.json requires {k}"));
        let hidden = get("hidden_size")?;
        let kinds: Vec<u8> = if let Some(list) =
            cfg.get("layers_block_type").and_then(Value::as_array)
        {
            list.iter()
                .map(|v| match v.as_str() {
                    Some("linear_attention" | "mamba") => Ok(b'M'),
                    Some("full_attention" | "attention") => Ok(b'*'),
                    Some("mlp") => Ok(b'-'),
                    Some("moe") => Ok(b'E'),
                    other => Err(format!("unsupported Nemotron-H layer type {other:?}")),
                })
                .collect::<Result<_, _>>()?
        } else if let Some(pattern) = cfg.get("hybrid_override_pattern").and_then(Value::as_str) {
            pattern.bytes().collect()
        } else {
            return Err(
                "Nemotron-H config needs layers_block_type or hybrid_override_pattern".into(),
            );
        };
        let layers = kinds.len() as u64;
        // llama.cpp names the expert variants (Nemotron 3 Nano/Super/Ultra) `nemotron_h_moe`
        let arch = if kinds.contains(&b'E') { "nemotron_h_moe" } else { arch };
        let heads = get("num_attention_heads")?;
        let kv = num(cfg, "num_key_value_heads").or_else(|| num(cfg, "multi_query_group_num")).unwrap_or(heads);
        let head_dim = num(cfg, "head_dim").or_else(|| num(cfg, "kv_channels")).unwrap_or(hidden / heads.max(1));
        let (m_heads, m_dim) = (get("mamba_num_heads")?, get("mamba_head_dim")?);
        let eps = flt(cfg, "layer_norm_epsilon").unwrap_or(1e-5) as f32;
        let u = |k: &str, v: u64| (format!("{arch}.{k}"), Meta::U32(v as u32));
        let mut meta = vec![
            ("general.architecture".to_owned(), Meta::Str(arch.into())),
            ("general.name".to_owned(), Meta::Str(arch.into())),
            ("general.alignment".to_owned(), Meta::U32(32)),
            u(
                "context_length",
                num(cfg, "max_position_embeddings").unwrap_or(1 << 20),
            ),
            u("embedding_length", hidden),
            u("block_count", layers),
            u(
                "feed_forward_length",
                num(cfg, "intermediate_size").unwrap_or(0),
            ),
            u("attention.head_count", heads),
            u("attention.head_count_kv", kv),
            u("attention.key_length", head_dim),
            u("attention.value_length", head_dim),
            (
                format!("{arch}.attention.layer_norm_rms_epsilon"),
                Meta::F32(eps),
            ),
            (
                format!("{arch}.rope.layer_flags"),
                Meta::Bools(vec![false; layers as usize]),
            ),
            u("ssm.conv_kernel", num(cfg, "conv_kernel").unwrap_or(4)),
            u("ssm.inner_size", m_heads * m_dim),
            u("ssm.state_size", get("ssm_state_size")?),
            u("ssm.time_step_rank", m_heads),
            u("ssm.group_count", num(cfg, "n_groups").unwrap_or(1)),
            u("ssm.norm_groups", num(cfg, "n_groups").unwrap_or(1)),
        ];
        // The dt clamp follows transformers: only `time_step_limit` (default (0, inf)) bounds
        // dt; `time_step_min`/`time_step_max` in the config only seed the dt bias init.
        let dt_limit: [f64; 2] = cfg
            .get("time_step_limit")
            .and_then(Value::as_array)
            .map(|a| {
                [
                    a.first().and_then(Value::as_f64).unwrap_or(0.0),
                    a.get(1).and_then(Value::as_f64).unwrap_or(f64::INFINITY),
                ]
            })
            .unwrap_or([0.0, f64::INFINITY]);
        meta.push((format!("{arch}.ssm.time_step_min"), Meta::F32(dt_limit[0] as f32)));
        if dt_limit[1].is_finite() {
            meta.push((format!("{arch}.ssm.time_step_max"), Meta::F32(dt_limit[1] as f32)));
        }
        if let Some(nextn) = num(cfg, "num_nextn_predict_layers").or_else(|| num(cfg, "num_mtp_layers")).filter(|&n| n > 0) {
            meta.push(u("nextn_predict_layers", nextn));
        }
        let moe = kinds.contains(&b'E');
        if moe {
            meta.push(u("expert_count", get("n_routed_experts")?));
            meta.push(u("expert_used_count", get("num_experts_per_tok")?));
            if let Some(latent) = num(cfg, "moe_latent_size").filter(|&n| n > 0) {
                meta.push(u("moe_latent_size", latent));
            }
            meta.push(u(
                "expert_feed_forward_length",
                get("moe_intermediate_size")?,
            ));
            meta.push(u(
                "expert_shared_feed_forward_length",
                num(cfg, "moe_shared_expert_intermediate_size").unwrap_or(0),
            ));
            meta.push(u("expert_gating_func", 2));
            if let Some(g) = num(cfg, "n_group").filter(|&g| g > 1) {
                meta.push(u("expert_group_count", g));
                meta.push(u(
                    "expert_group_used_count",
                    num(cfg, "topk_group").unwrap_or(g),
                ));
            }
            meta.push((
                format!("{arch}.expert_weights_scale"),
                Meta::F32(flt(cfg, "routed_scaling_factor").unwrap_or(1.0) as f32),
            ));
            meta.push((
                format!("{arch}.expert_weights_norm"),
                Meta::Bool(
                    cfg.get("norm_topk_prob")
                        .and_then(Value::as_bool)
                        .unwrap_or(true),
                ),
            ));
        }
        Ok(Self {
            arch: arch.to_owned(),
            family: Family::Nemotron,
            meta,
            norm_add: 0.0,
            layers,
            moe,
            gated: false,
            moe_layers: kinds.iter().map(|&k| k == b'E').collect(),
            q_lora: false,
            mixtral_names: false,
            synthesized: Vec::new(),
            linear: Some(LinearDims {
                k_heads: 1,
                v_heads: 1,
                k_dim: 1,
                v_dim: 1,
            }),
            kinds,
            classic: None,
        })
    }

    /// RWKV-6 ("Finch") and RWKV-7 ("Goose"): time-mix and channel-mix blocks with a matrix-valued state per head. The metadata
    /// keys are the ones llama.cpp writes (`wkv.head_size`, `rescale_every_n_layers`) plus `attention.group_norm_epsilon`.
    fn from_rwkv(cfg: &Value, arch: &str) -> Result<Self, String> {
        let get = |k: &str| num(cfg, k).ok_or_else(|| format!("config.json requires {k}"));
        let hidden = get("hidden_size")?;
        let layers = get("num_hidden_layers")?;
        let v7 = arch == "rwkv7";
        let qr = arch == "rwkv6qwen2";
        let head = if v7 {
            num(cfg, "head_dim").or_else(|| num(cfg, "num_heads").filter(|&h| h > 0).map(|h| hidden / h)).unwrap_or(64)
        } else if qr {
            // QRWKV heads follow the Qwen2 configuration: head size is hidden / num_attention_heads.
            let heads = get("num_attention_heads")?;
            if heads == 0 || hidden % heads != 0 {
                return Err(format!("RWKV6Qwen2 hidden size {hidden} is not a multiple of the head count {heads}"));
            }
            hidden / heads
        } else {
            num(cfg, "head_size").unwrap_or(64)
        };
        if head == 0 || hidden % head != 0 {
            return Err(format!("RWKV hidden size {hidden} is not a multiple of the head size {head}"));
        }
        let ff = match num(cfg, "intermediate_size") {
            Some(n) if n > 0 => n,
            _ if v7 => (flt(cfg, "hidden_ratio").unwrap_or(4.0) * hidden as f64) as u64,
            _ => (hidden as f64 * 3.5) as u64 / 32 * 32,
        };
        let eps = flt(cfg, if v7 { "norm_eps" } else if qr { "rms_norm_eps" } else { "layer_norm_epsilon" }).unwrap_or(1e-5) as f32;
        // RWKV-7 (flash-linear-attention) normalises each head with eps = head_dim * norm_eps; RWKV-6 with 1e-5 * head_size_divisor^2
        let group_eps = if v7 { head as f32 * eps } else { 1e-5 * (flt(cfg, "head_size_divisor").unwrap_or(8.0) as f32).powi(2) };
        let u = |k: &str, v: u64| (format!("{arch}.{k}"), Meta::U32(v as u32));
        // RWKV-6 checkpoints carry `rescale_every` (class default 6). On main this converter wrote
        // no rescale key and the decoder never halved, which matched the checkpoint math exactly.
        // The reference model divides the output/value weights by 2^(layer/n) for inference and
        // halves the activations; llama.cpp files hold the divided weights and name the halving
        // `rescale_every_n_layers`. Our files keep the weights unscaled and write 0 (no halving),
        // the same inference math either way.
        let rescale = 0u64;
        // QRWKV specifics (released recursal configs): GQA key/value head count, balance_state
        // scaling of the keys, and whether the time-mix output group norm exists at all.
        let kv_heads = if qr { num(cfg, "num_key_value_heads").unwrap_or(0) } else { 0 };
        let mut meta = vec![
            ("general.architecture".to_owned(), Meta::Str(arch.into())),
            ("general.name".to_owned(), Meta::Str(arch.into())),
            ("general.alignment".to_owned(), Meta::U32(32)),
            u("context_length", 1 << 20),
            u("embedding_length", hidden),
            u("block_count", layers),
            u("feed_forward_length", ff),
            u("wkv.head_size", head),
            u("rescale_every_n_layers", rescale),
            u("attention.head_count", 0),
            (format!("{arch}.attention.layer_norm_epsilon"), Meta::F32(eps)),
            (format!("{arch}.attention.group_norm_epsilon"), Meta::F32(group_eps)),
        ];
        if qr {
            meta.push(u("attention.head_count_kv", kv_heads));
            meta.push((
                format!("{arch}.rwkv.balance_state"),
                Meta::Bool(cfg.get("balance_state").and_then(Value::as_bool).unwrap_or(false)),
            ));
            meta.push((
                format!("{arch}.rwkv.groupnorm_att"),
                Meta::Bool(cfg.get("groupnorm_att").and_then(Value::as_bool).unwrap_or(false)),
            ));
            meta.push((
                format!("{arch}.rwkv.gated"),
                Meta::Bool(num(cfg, "gate_rank_type").is_some_and(|g| g != 0)),
            ));
        }
        Ok(Self {
            arch: arch.to_owned(),
            family: Family::Mamba,
            meta,
            norm_add: 0.0,
            layers,
            moe: false,
            gated: false,
            moe_layers: vec![false; layers as usize],
            q_lora: false,
            mixtral_names: false,
            synthesized: Vec::new(),
            linear: Some(LinearDims { k_heads: 1, v_heads: 1, k_dim: 1, v_dim: 1 }),
            kinds: Vec::new(),
            classic: None,
        })
    }

    /// Authors' original per-layer names (`blocks.N.…`, BlinkDL .pth files) for RWKV-6 and RWKV-7.
    /// `None` when the name is not in that layout. Projections come back transposed: the files store
    /// them [in, out] and the convert step transposes them into this program's layout.
    fn map_rwkv_authors(&self, n: &str) -> Option<Result<Mapped, String>> {
        let rest = n.strip_prefix("blocks.")?;
        let (i, suf) = rest.split_once('.')?;
        if i.parse::<u64>().map_or(true, |i| i >= self.layers) {
            return Some(Err(format!("tensor {n:?} refers to an invalid layer")));
        }
        let plain = |name: &str| Ok(Mapped::Tensor { name: format!("blk.{i}.{name}"), add: 0.0 });
        let transposed = |name: &str| Ok(Mapped::Transposed { name: format!("blk.{i}.{name}") });
        let v7 = self.arch == "rwkv7";
        let mapped: Result<Mapped, String> = (|| {
            if suf == "ln0.weight" || suf == "ln0.bias" {
                let kind = suf.rsplit('.').next().unwrap();
                return Ok(Mapped::Tensor { name: format!("token_embd_norm.{kind}"), add: 0.0 });
            }
            if let Some(kind) = suf.strip_prefix("ln1.") {
                return plain(&format!("attn_norm.{kind}"));
            }
            if let Some(kind) = suf.strip_prefix("ln2.") {
                return plain(&format!("attn_norm_2.{kind}"));
            }
            if v7 {
                return match suf {
                    s if s.starts_with("att.ln_x.") => plain(&format!("time_mix_ln.{}", s.rsplit('.').next().unwrap())),
                    "att.key.weight" => plain("time_mix_key.weight"),
                    "att.value.weight" => plain("time_mix_value.weight"),
                    "att.receptance.weight" => plain("time_mix_receptance.weight"),
                    "att.output.weight" => plain("time_mix_output.weight"),
                    "att.w0" => plain("time_mix_w0.weight"),
                    "att.w1" => transposed("time_mix_w1.weight"),
                    "att.w2" => transposed("time_mix_w2.weight"),
                    "att.a0" => plain("time_mix_a0.weight"),
                    "att.a1" => transposed("time_mix_a1.weight"),
                    "att.a2" => transposed("time_mix_a2.weight"),
                    "att.v0" => plain("time_mix_v0.weight"),
                    "att.v1" => transposed("time_mix_v1.weight"),
                    "att.v2" => transposed("time_mix_v2.weight"),
                    "att.g1" => transposed("time_mix_g1.weight"),
                    "att.g2" => transposed("time_mix_g2.weight"),
                    "att.x_r" => plain("time_mix_lerp_r.weight"),
                    "att.x_w" => plain("time_mix_lerp_w.weight"),
                    "att.x_k" => plain("time_mix_lerp_k.weight"),
                    "att.x_v" => plain("time_mix_lerp_v.weight"),
                    "att.x_a" => plain("time_mix_lerp_a.weight"),
                    "att.x_g" => plain("time_mix_lerp_g.weight"),
                    "att.k_k" => plain("time_mix_k_k.weight"),
                    "att.k_a" => plain("time_mix_k_a.weight"),
                    "att.r_k" => plain("time_mix_r_k.weight"),
                    "ffn.key.weight" => plain("channel_mix_key.weight"),
                    "ffn.value.weight" => plain("channel_mix_value.weight"),
                    "ffn.x_k" => plain("channel_mix_lerp_k.weight"),
                    _ => Err(format!("unsupported forward-affecting layer tensor {n:?}")),
                };
            }
            match suf {
                s if s.starts_with("att.ln_x.") => plain(&format!("time_mix_ln.{}", s.rsplit('.').next().unwrap())),
                "att.key.weight" => transposed("time_mix_key.weight"),
                "att.value.weight" => transposed("time_mix_value.weight"),
                "att.receptance.weight" => transposed("time_mix_receptance.weight"),
                "att.gate.weight" => transposed("time_mix_gate.weight"),
                "att.output.weight" => transposed("time_mix_output.weight"),
                "att.time_maa_x" => plain("time_mix_lerp_x.weight"),
                "att.time_maa_w" => plain("time_mix_lerp_w.weight"),
                "att.time_maa_k" => plain("time_mix_lerp_k.weight"),
                "att.time_maa_v" => plain("time_mix_lerp_v.weight"),
                "att.time_maa_r" => plain("time_mix_lerp_r.weight"),
                "att.time_maa_g" => plain("time_mix_lerp_g.weight"),
                "att.time_maa_w1" => transposed("time_mix_w1.weight"),
                "att.time_maa_w2" => transposed("time_mix_w2.weight"),
                "att.time_decay" => plain("time_mix_decay.weight"),
                "att.time_decay_w1" => transposed("time_mix_decay_w1.weight"),
                "att.time_decay_w2" => transposed("time_mix_decay_w2.weight"),
                "att.time_first" | "att.time_faaaa" => plain("time_mix_first.weight"),
                "ffn.key.weight" => plain("channel_mix_key.weight"),
                "ffn.receptance.weight" => transposed("channel_mix_receptance.weight"),
                "ffn.value.weight" => plain("channel_mix_value.weight"),
                "ffn.time_mix_k" | "ffn.time_maa_k" => plain("channel_mix_lerp_k.weight"),
                "ffn.time_mix_r" | "ffn.time_maa_r" => plain("channel_mix_lerp_r.weight"),
                _ => Err(format!("unsupported forward-affecting layer tensor {n:?}")),
            }
        })();
        Some(mapped)
    }

    /// QRWKV (`RWKV6Qwen2ForCausalLM`): Qwen2 wrapper names over the RWKV-6 time-mix tensors.
    /// `q_proj` is the receptance, `k/v_proj` feed the GQA-width key/value, `gate.weight` is the
    /// full output gate, and the MLP is Qwen2's silu/gate/up block. The mixing-vector adapter
    /// holds its five vectors in r,k,v,w,g order (the reference unbinds r,k,v,w,g); the shared
    /// RWKV-6 kernel reads w,k,v,r,g, so the w2 stack is permuted at convert time.
    fn map_rwkv6qwen2(&self, n: &str) -> Result<Mapped, String> {
        let plain = |name: String| Ok(Mapped::Tensor { name, add: 0.0 });
        match n {
            "model.embed_tokens.weight" => return plain("token_embd.weight".into()),
            "lm_head.weight" => return plain("output.weight".into()),
            "model.norm.weight" => return plain("output_norm.weight".into()),
            _ => {}
        }
        let rest = n
            .strip_prefix("model.layers.")
            .ok_or_else(|| format!("unrecognized checkpoint tensor {n:?}"))?;
        let (i, suf) = rest.split_once('.').ok_or_else(|| format!("malformed layer tensor name {n:?}"))?;
        if i.parse::<u64>().map_or(true, |i| i >= self.layers) {
            return Err(format!("tensor {n:?} refers to an invalid layer"));
        }
        let to = |name: &str| plain(format!("blk.{i}.{name}"));
        let permute_w2 = Mapped::Rwkv6qwen2W2 { layer: i.to_owned() };
        match suf {
            "input_layernorm.weight" => to("attn_norm.weight"),
            "post_attention_layernorm.weight" => to("ffn_norm.weight"),
            "self_attn.q_proj.weight" => to("time_mix_receptance.weight"),
            "self_attn.q_proj.bias" => to("time_mix_receptance.bias"),
            "self_attn.k_proj.weight" => to("time_mix_key.weight"),
            "self_attn.k_proj.bias" => to("time_mix_key.bias"),
            "self_attn.v_proj.weight" => to("time_mix_value.weight"),
            "self_attn.v_proj.bias" => to("time_mix_value.bias"),
            "self_attn.o_proj.weight" => to("time_mix_output.weight"),
            "self_attn.gate.weight" => to("time_mix_gate.weight"),
            "self_attn.time_decay" => to("time_mix_decay.weight"),
            "self_attn.time_decay_w1" => Ok(Mapped::Transposed { name: format!("blk.{i}.time_mix_decay_w1.weight") }),
            "self_attn.time_decay_w2" => Ok(Mapped::Transposed { name: format!("blk.{i}.time_mix_decay_w2.weight") }),
            "self_attn.time_first" => to("time_mix_first.weight"),
            "self_attn.time_maa_x" => to("time_mix_lerp_x.weight"),
            "self_attn.time_maa_r" => to("time_mix_lerp_r.weight"),
            "self_attn.time_maa_k" => to("time_mix_lerp_k.weight"),
            "self_attn.time_maa_v" => to("time_mix_lerp_v.weight"),
            "self_attn.time_maa_w" => to("time_mix_lerp_w.weight"),
            "self_attn.time_maa_g" => to("time_mix_lerp_g.weight"),
            "self_attn.time_maa_w1" => Ok(Mapped::Rwkv6qwen2W1 { layer: i.to_owned() }),
            "self_attn.time_maa_w2" => Ok(permute_w2),
            "mlp.gate_proj.weight" => to("ffn_gate.weight"),
            "mlp.up_proj.weight" => to("ffn_up.weight"),
            "mlp.down_proj.weight" => to("ffn_down.weight"),
            _ => Err(format!("unsupported forward-affecting layer tensor {n:?}")),
        }
    }

    /// Tensor names of an RWKV-7 (flash-linear-attention layout) or RWKV-6 (`Rwkv6ForCausalLM` layout) checkpoint.
    fn map_rwkv(&self, n: &str) -> Result<Mapped, String> {
        let plain = |name: String| Ok(Mapped::Tensor { name, add: 0.0 });
        let v7 = self.arch == "rwkv7";
        // the embedding, final norm, head and the norm in front of layer 0 (applied to the embeddings)
        let (emb, out_norm, head, pre) = if v7 {
            ("model.embeddings.weight", "model.norm", "lm_head.weight", "model.layers.0.pre_norm")
        } else {
            ("rwkv.embeddings.weight", "rwkv.ln_out", "head.weight", "rwkv.blocks.0.pre_ln")
        };
        if n == emb || n == "emb.weight" {
            return plain("token_embd.weight".into());
        }
        if n == head {
            return plain("output.weight".into());
        }
        // Authors' original layout (BlinkDL .pth repos): ln_out is the final norm, head.weight the head.
        if n == "head.weight" {
            return plain("output.weight".into());
        }
        for (prefix, target) in [(out_norm, "output_norm"), (pre, "token_embd_norm"), ("ln_out", "output_norm")] {
            if let Some(kind) = n.strip_prefix(prefix).and_then(|r| r.strip_prefix('.')) {
                if matches!(kind, "weight" | "bias") {
                    return plain(format!("{target}.{kind}"));
                }
            }
        }
        // Authors' per-layer names (`blocks.N.…`) for both generations; projections are stored
        // transposed ([in, out]) and the convert step transposes them back.
        if let Some(authors) = self.map_rwkv_authors(n) {
            return authors;
        }
        let rest = n
            .strip_prefix(if v7 { "model.layers." } else { "rwkv.blocks." })
            .ok_or_else(|| format!("unrecognized checkpoint tensor {n:?}"))?;
        let (i, suf) = rest.split_once('.').ok_or_else(|| format!("malformed layer tensor name {n:?}"))?;
        if i.parse::<u64>().map_or(true, |i| i >= self.layers) {
            return Err(format!("tensor {n:?} refers to an invalid layer"));
        }
        let to = |name: &str| plain(format!("blk.{i}.{name}"));
        let transposed = |name: &str| Ok(Mapped::Transposed { name: format!("blk.{i}.{name}") });
        let (stem, kind) = suf.rsplit_once('.').unwrap_or((suf, ""));
        let norm = |base: &str| to(&format!("{base}.{kind}"));
        if v7 {
            return match stem {
                "attn_norm" => norm("attn_norm"),
                "ffn_norm" => norm("attn_norm_2"),
                "attn.g_norm" => norm("time_mix_ln"),
                "attn.r_proj" if kind == "weight" => to("time_mix_receptance.weight"),
                "attn.k_proj" if kind == "weight" => to("time_mix_key.weight"),
                "attn.v_proj" if kind == "weight" => to("time_mix_value.weight"),
                "attn.o_proj" if kind == "weight" => to("time_mix_output.weight"),
                "ffn.key" if kind == "weight" => to("channel_mix_key.weight"),
                "ffn.value" if kind == "weight" => to("channel_mix_value.weight"),
                _ => {
                    let fixed = match suf {
                        "attn.k_k" => "time_mix_k_k.weight",
                        "attn.k_a" => "time_mix_k_a.weight",
                        "attn.r_k" => "time_mix_r_k.weight",
                        "ffn.x_k" => "channel_mix_lerp_k.weight",
                        "attn.x_r" => "time_mix_lerp_r.weight",
                        "attn.x_w" => "time_mix_lerp_w.weight",
                        "attn.x_k" => "time_mix_lerp_k.weight",
                        "attn.x_v" => "time_mix_lerp_v.weight",
                        "attn.x_a" => "time_mix_lerp_a.weight",
                        "attn.x_g" => "time_mix_lerp_g.weight",
                        _ => "",
                    };
                    if !fixed.is_empty() {
                        return to(fixed);
                    }
                    // low-rank adapters: lora.0 is the down projection, lora.2 the up projection, its bias the constant term
                    for lora in ["w", "a", "v", "g"] {
                        if let Some(r) = suf.strip_prefix(format!("attn.{lora}_lora.lora.").as_str()) {
                            return match r {
                                "0.weight" => to(&format!("time_mix_{lora}1.weight")),
                                "2.weight" => to(&format!("time_mix_{lora}2.weight")),
                                "2.bias" => to(&format!("time_mix_{lora}0.weight")),
                                _ => Err(format!("unsupported forward-affecting layer tensor {n:?}")),
                            };
                        }
                    }
                    Err(format!("unsupported forward-affecting layer tensor {n:?}"))
                }
            };
        }
        match stem {
            "ln1" => norm("attn_norm"),
            "ln2" => norm("attn_norm_2"),
            "attention.ln_x" => norm("time_mix_ln"),
            "attention.receptance" if kind == "weight" => to("time_mix_receptance.weight"),
            "attention.key" if kind == "weight" => to("time_mix_key.weight"),
            "attention.value" if kind == "weight" => to("time_mix_value.weight"),
            "attention.gate" if kind == "weight" => to("time_mix_gate.weight"),
            "attention.output" if kind == "weight" => to("time_mix_output.weight"),
            "feed_forward.key" if kind == "weight" => to("channel_mix_key.weight"),
            "feed_forward.receptance" if kind == "weight" => to("channel_mix_receptance.weight"),
            "feed_forward.value" if kind == "weight" => to("channel_mix_value.weight"),
            _ => match suf {
                "attention.time_maa_x" => to("time_mix_lerp_x.weight"),
                "attention.time_maa_w" => to("time_mix_lerp_w.weight"),
                "attention.time_maa_k" => to("time_mix_lerp_k.weight"),
                "attention.time_maa_v" => to("time_mix_lerp_v.weight"),
                "attention.time_maa_r" => to("time_mix_lerp_r.weight"),
                "attention.time_maa_g" => to("time_mix_lerp_g.weight"),
                "attention.time_maa_w1" => transposed("time_mix_w1.weight"),
                "attention.time_maa_w2" => transposed("time_mix_w2.weight"),
                "attention.time_decay" => to("time_mix_decay.weight"),
                "attention.time_decay_w1" => transposed("time_mix_decay_w1.weight"),
                "attention.time_decay_w2" => transposed("time_mix_decay_w2.weight"),
                "attention.time_faaaa" => to("time_mix_first.weight"),
                "feed_forward.time_maa_k" => to("channel_mix_lerp_k.weight"),
                "feed_forward.time_maa_r" => to("channel_mix_lerp_r.weight"),
                _ => Err(format!("unsupported forward-affecting layer tensor {n:?}")),
            },
        }
    }

    /// Pure Mamba-2 stacks: no attention, no feed-forward.
    /// Mamba-1 (and Falcon-Mamba): per-channel state, low-rank time step.
    fn from_mamba1(cfg: &Value, arch: &str) -> Result<Self, String> {
        let get = |k: &str| num(cfg, k).ok_or_else(|| format!("config.json requires {k}"));
        let hidden = get("hidden_size")?;
        let layers = get("num_hidden_layers")?;
        let inner =
            num(cfg, "intermediate_size").unwrap_or(hidden * num(cfg, "expand").unwrap_or(2));
        let rank = num(cfg, "time_step_rank").unwrap_or(hidden.div_ceil(16));
        let eps = flt(cfg, "layer_norm_epsilon").unwrap_or(1e-5) as f32;
        let u = |k: &str, v: u64| (format!("{arch}.{k}"), Meta::U32(v as u32));
        let mut meta = vec![
            ("general.architecture".to_owned(), Meta::Str(arch.into())),
            ("general.name".to_owned(), Meta::Str(arch.into())),
            ("general.alignment".to_owned(), Meta::U32(32)),
            u("context_length", 1 << 20),
            u("embedding_length", hidden),
            u("block_count", layers),
            u("feed_forward_length", 0),
            u("ssm.conv_kernel", num(cfg, "conv_kernel").unwrap_or(4)),
            u("ssm.inner_size", inner),
            u("ssm.state_size", get("state_size")?),
            u("ssm.time_step_rank", rank),
            (
                format!("{arch}.attention.layer_norm_rms_epsilon"),
                Meta::F32(eps),
            ),
        ];
        if cfg.get("mixer_rms_eps").is_some() {
            // Falcon-Mamba normalises the time step, B and C
            meta.push((
                format!("{arch}.ssm.dt_b_c_rms_eps"),
                Meta::F32(flt(cfg, "mixer_rms_eps").unwrap_or(1e-6) as f32),
            ));
        }
        Ok(Self {
            arch: arch.to_owned(),
            family: Family::Mamba,
            meta,
            norm_add: 0.0,
            layers,
            moe: false,
            gated: false,
            moe_layers: vec![false; layers as usize],
            q_lora: false,
            mixtral_names: false,
            synthesized: Vec::new(),
            linear: Some(LinearDims {
                k_heads: 1,
                v_heads: 1,
                k_dim: 1,
                v_dim: 1,
            }),
            kinds: Vec::new(),
            classic: None,
        })
    }

    fn from_mamba(cfg: &Value, arch: &str) -> Result<Self, String> {
        if arch == "mamba" {
            return Self::from_mamba1(cfg, arch);
        }
        if matches!(arch, "rwkv6" | "rwkv7" | "rwkv6qwen2") {
            return Self::from_rwkv(cfg, arch);
        }
        let get = |k: &str| num(cfg, k).ok_or_else(|| format!("config.json requires {k}"));
        let hidden = get("hidden_size")?;
        let layers = get("num_hidden_layers")?;
        let heads = get("num_heads")?;
        let head_dim = get("head_dim")?;
        let expand = num(cfg, "expand").unwrap_or(2);
        if hidden * expand != heads * head_dim {
            return Err("inconsistent Mamba-2 dimensions".into());
        }
        let eps = flt(cfg, "layer_norm_epsilon").unwrap_or(1e-5) as f32;
        let u = |k: &str, v: u64| (format!("{arch}.{k}"), Meta::U32(v as u32));
        let meta = vec![
            ("general.architecture".to_owned(), Meta::Str(arch.into())),
            ("general.name".to_owned(), Meta::Str(arch.into())),
            ("general.alignment".to_owned(), Meta::U32(32)),
            u("context_length", 1 << 20),
            u("embedding_length", hidden),
            u("block_count", layers),
            u("feed_forward_length", 0),
            u("ssm.conv_kernel", num(cfg, "conv_kernel").unwrap_or(4)),
            u("ssm.inner_size", heads * head_dim),
            u("ssm.state_size", get("state_size")?),
            u("ssm.time_step_rank", heads),
            u("ssm.group_count", num(cfg, "n_groups").unwrap_or(1)),
            // the gated RMS norm runs per group (`group_size = inner / n_groups` in the reference)
            u("ssm.norm_groups", num(cfg, "n_groups").unwrap_or(1)),
            (
                format!("{arch}.attention.layer_norm_rms_epsilon"),
                Meta::F32(eps),
            ),
        ];
        Ok(Self {
            arch: arch.to_owned(),
            family: Family::Mamba,
            meta,
            norm_add: 0.0,
            layers,
            moe: false,
            gated: false,
            moe_layers: vec![false; layers as usize],
            q_lora: false,
            mixtral_names: false,
            synthesized: Vec::new(),
            linear: Some(LinearDims {
                k_heads: 1,
                v_heads: 1,
                k_dim: 1,
                v_dim: 1,
            }),
            kinds: Vec::new(),
            classic: None,
        })
    }

    pub(crate) fn from_config(cfg: &Value) -> Result<Self, String> {
        if crate::dspine::is_dspine_or_dflash(cfg) {
            return crate::dspine::plan(cfg);
        }
        let raw = cfg
            .get("model_type")
            .and_then(Value::as_str)
            .ok_or("config.json requires model_type")?
            .to_ascii_lowercase();
        if matches!(raw.as_str(), "lfm2" | "lfm2_moe" | "lfm3") {
            return Self::from_lfm2(cfg);
        }
        if raw == "recurrent_gemma" {
            return crate::recurrent_gemma::plan(cfg);
        }
        if raw == "diffllama" {
            return crate::diffllama::plan(cfg);
        }
        if raw == "doge" {
            return crate::doge::plan(cfg);
        }
        if raw == "zaya" {
            return crate::zaya::plan(cfg);
        }
        if raw == "step3_text" || raw == "step3" {
            return crate::step3::plan(cfg);
        }
        if raw == "axk2" {
            return crate::axk2::plan(cfg);
        }
        if raw == "xlstm" {
            return crate::xlstm::plan(cfg);
        }
        if raw == "jetmoe" {
            return crate::jetmoe::plan(cfg);
        }
        if raw == "dbrx" {
            let mut normalized = dbrx_config(cfg)?;
            normalized["model_type"] = "qwen3_moe".into();
            normalized["norm_topk_prob"] = false.into();
            let mut plan = Self::from_config(&normalized)?;
            plan.arch = "dbrx".into();
            for (key, value) in &mut plan.meta {
                *key = key.replace("qwen3moe.", "dbrx.");
                if key == "general.architecture"
                    || (key == "general.name" && cfg.get("_name_or_path").is_none())
                {
                    *value = Meta::Str("dbrx".into());
                }
            }
            if let Some(clip) = flt(&cfg["attn_config"], "clip_qkv") {
                if !clip.is_finite() || clip <= 0.0 {
                    return Err("DBRX clip_qkv must be finite and positive".into());
                }
                plan.meta
                    .push(("dbrx.attention.clip_qkv".into(), Meta::F32(clip as f32)));
            }
            let p = cfg["ffn_config"].get("moe_normalize_expert_weights");
            if let Some(p) = p.filter(|v| !v.is_null()) {
                let p = p
                    .as_f64()
                    .ok_or("DBRX router p-norm must be numeric or null")?;
                if !p.is_finite() || p <= 0.0 {
                    return Err("DBRX router p-norm must be finite and positive".into());
                }
                plan.meta
                    .push(("dbrx.expert_weights_norm_p".into(), Meta::F32(p as f32)));
            } else if p.is_none() {
                plan.meta
                    .push(("dbrx.expert_weights_norm_p".into(), Meta::F32(1.0)));
            }
            return Ok(plan);
        }
        if raw == "zamba2" {
            return crate::zamba2::plan(cfg);
        }
        if matches!(raw.as_str(), "deepseek_v4" | "deepseek_v41" | "deepseek_v41_text") {
            return crate::deepseek4::plan(cfg);
        }
        if raw == "hy_v4" {
            return crate::hy4::plan(cfg);
        }
        if raw == "longcat_flash" || raw == "longcat_flash_ngram" {
            return crate::longcat::plan(cfg);
        }
        if raw.starts_with("qwen4_exp") || matches!(raw.as_str(), "qwen4" | "qwen4_text" | "qwen4_moe" | "qwen4_moe_text") {
            return crate::qwen4_exp::plan(cfg);
        }
        if matches!(raw.as_str(), "minimax_m3_vl_text" | "minimax_m3_text" | "minimax_m3") {
            return crate::minimax3::plan(cfg);
        }
        if matches!(raw.as_str(), "inkling" | "inkling_text") {
            return crate::inkling::plan(cfg);
        }
        if raw == "bailing_hybrid" {
            return crate::kimi_linear::plan(cfg);
        }
        if matches!(raw.as_str(), "nemochonk" | "nemochonk_text") {
            return crate::nemochonk::plan(cfg);
        }
        let glm5next = matches!(raw.as_str(), "glm5_next" | "glm5_next_text");
        let ling_hybrid = glm5next || raw == "bailing_hybrid" && cfg.get("layer_types").and_then(Value::as_array).is_some_and(|t| t.iter().any(|v| v.as_str() == Some("linear_attention")));
        if ling_hybrid || matches!(raw.as_str(), "kimi_linear" | "kimi_k3" | "bailing_moe_v3" | "bailingmoev3" | "bailing_moe_v3_vl" | "ling3" | "ling" | "ling32" | "glm5_flash" | "glm_5_3_flash" | "glm5_next") {
            return crate::kimi_linear::plan(cfg);
        }
        if matches!(raw.as_str(), "step3p5" | "step3p7_text") {
            // Step-3.5 / 3.7 text: the Laguna layer with `weight - 1` norms
            let mut plan = Self::from_config(&crate::step3p5::config(cfg)?)?;
            plan.norm_add = 1.0;
            plan.meta.push((format!("{}.attention.gate_sigmoid", plan.arch), Meta::Bool(true)));
            return Ok(plan);
        }
        if let Some(plan) = crate::classic::plan_for(&raw, cfg)? {
            return Ok(plan);
        }
        if raw == "nemotron_labs_diffusion" {
            return crate::diffusion_lm::plan_nemotron(cfg);
        }
        if raw == "diffusion_gemma" {
            return crate::diffusion_lm::plan_diffusion_gemma(cfg);
        }
        if matches!(raw.as_str(), "gemma4" | "gemma4_text") {
            return crate::gemma::plan(cfg);
        }
        if matches!(raw.as_str(), "gemma3n" | "gemma3n_text") {
            return crate::gemma3n::plan(cfg);
        }
        if raw == "nanbeige" {
            for flag in ["enable_double_loop_split", "loop_share_kv", "enable_depth_attention"] {
                if cfg.get(flag).and_then(Value::as_bool) == Some(true) {
                    return Err(format!("nanbeige {flag}=true is not yet supported"));
                }
            }
        }
        if matches!(raw.as_str(), "baichuan" | "baichuan2") {
            baichuan_variant(cfg)?;
        }
        let (family, arch) = if matches!(raw.as_str(), "bailing_moe" | "bailing_hybrid" | "ling" | "ling_moe" | "bailing" | "bailing_v2") && num(cfg, "kv_lora_rank").is_none() {
            (Family::Qwen, "bailing_moe")
        } else if raw == "xverse" && num(cfg, "num_experts").unwrap_or(0) > 0 {
            (Family::Llama, "xverse_moe")
        } else {
            family_for(&raw).ok_or_else(|| {
                format!("unsupported model_type {raw:?}; refusing fallback architecture mapping")
            })?
        };
        if family == Family::Mamba {
            return Self::from_mamba(cfg, arch);
        }
        if family == Family::Nemotron {
            return Self::from_nemotron(cfg, arch);
        }
        let experts = [
            "num_experts",
            "num_local_experts",
            "n_routed_experts",
            "moe_num_experts",
        ]
        .iter()
        .find_map(|k| num(cfg, k))
        .unwrap_or(0);
        let moe = experts > 0;
        let known_moe = matches!(
                    raw.as_str(),
                    "mixtral"
                        | "qwen2_moe"
                        | "qwen3_moe"
                        | "olmoe"
                        | "deepseek_v2"
                        | "deepseek_v3"
                        | "kimi_k2"
                        | "glm4_moe_lite"
                        | "deepseek_v32"
                        | "glm_moe_dsa"
                        | "bailing_moe"
                        | "bailing_hybrid"
                        | "sarvam_mla"
                        | "sarvam_moe"
                        | "trinity"
                        | "glm4_moe"
                        | "minicpm5_moe"
                        | "dots1"
                        | "minimax_m2"
                        | "ernie4_5_moe"
                        | "hunyuan_v1_moe"
                        | "mellum"
                        | "laguna"
                        | "mimo_v2_flash"
                        | "gpt_oss"
                        | "qwen3_next"
                        | "qwen3_5_moe"
                        | "qwen3_5_moe_text"
                        | "cohere2_moe"
                        | "xverse_moe"
                        | "sdar_moe"
                        | "solar_open"
                        | "hy_v3"
                        | "exaone_moe"
                        | "afmoe"
                        | "kolibri1"
                        | "ergo"
                        | "flex_olmo"
                        | "llama4_text"
                        | "llama4"
                        | "granitemoe"
                        | "granitemoeshared"
                        | "granitemoe_swa"
                        | "glm4v_moe_text"
                        | "mistral4"
                        | "qwen3_vl_moe_text"
                        | "qwen3_omni_moe_text"
                        | "phimoe"
                        | "k2_horizon"
                        | "g9v3"
                        | "deepseek_moe"
                        | "step3"
                        | "step3_moe"
                        | "grok"
                        | "grok1"
                        | "grok_1"
                        | "grok-1"
                                                | "jetmoe"
                        | "param2_moe"
                        | "ling_moe"
                        | "jamba"
                ) || (matches!(raw.as_str(), "deepseek" | "xverse") && moe);
        if raw != "granitemoehybrid" && raw != "k2_horizon" && moe != known_moe {
            return Err(format!(
                "{raw}: expert configuration does not match the architecture"
            ));
        }
        if moe
            && raw != "k2_horizon"
            && raw != "deepseek"
            && (num(cfg, "decoder_sparse_step").unwrap_or(1) != 1
                || cfg
                    .get("mlp_only_layers")
                    .and_then(Value::as_array)
                    .is_some_and(|l| !l.is_empty()))
        {
            return Err("MoE models with dense layers mixed in are unsupported".into());
        }
        // the authors' nanochat spellings (`n_embd`, `n_head`, `n_layer`, `n_kv_head`)
        let hidden = num(cfg, "hidden_size")
            .or_else(|| num(cfg, "n_embd"))
            .ok_or("config.json requires valid hidden_size")?;
        let heads = num(cfg, "num_attention_heads")
            .or_else(|| num(cfg, "n_head"))
            .ok_or("config.json requires valid num_attention_heads")?;
        let layers = num(cfg, "num_hidden_layers")
            .or_else(|| num(cfg, "num_layers"))
            .or_else(|| num(cfg, "n_layer"))
            .ok_or("config.json requires valid num_hidden_layers")?;
        let inter = num(cfg, "intermediate_size")
            .or_else(|| num(cfg, "ffn_hidden_size"))
            .or_else(|| num(cfg, "first_dense_intermediate_size"))
            .or_else(|| moe.then(|| num(cfg, "moe_intermediate_size")).flatten())
            .ok_or("config.json requires valid intermediate_size")?;
        let inter = if arch == "qwen" { inter / 2 } else { inter };
        // Persimmon is multi-head only: the HF reference ignores `num_key_value_heads`.
        let kv_heads = if raw == "persimmon" {
            heads
        } else {
            num(cfg, "num_key_value_heads")
                .or_else(|| num(cfg, "multi_query_group_num"))
                .or_else(|| num(cfg, "n_kv_head"))
                .unwrap_or(heads)
        };
        let ctx = num(cfg, "max_position_embeddings")
            .or_else(|| num(cfg, "seq_length"))
            .or_else(|| num(cfg, "sequence_len"))
            .unwrap_or(40960);
        let (nope, rope_dims, value_dim) = (
            num(cfg, "qk_nope_head_dim").unwrap_or(0),
            num(cfg, "qk_rope_head_dim").unwrap_or(0),
            num(cfg, "v_head_dim")
                .filter(|&v| v > 0)
                .unwrap_or(num(cfg, "qk_nope_head_dim").unwrap_or(0)),
        );
        let mla = family == Family::Deepseek;
        if mla
            && (nope == 0 || rope_dims == 0 || value_dim == 0 || num(cfg, "kv_lora_rank").is_none())
        {
            return Err("DeepSeek config requires qk_nope_head_dim, qk_rope_head_dim, v_head_dim and kv_lora_rank".into());
        }
        let head_dim = if mla {
            nope + rope_dims
        } else {
            num(cfg, "head_dim").or_else(|| num(cfg, "kv_channels")).unwrap_or(hidden / heads.max(1))
        };
        let value_dim = if mla { value_dim } else { head_dim };
        if hidden == 0 || heads == 0 || layers == 0 || inter == 0 || kv_heads == 0 {
            return Err("invalid or inconsistent model dimensions in config.json".into());
        }
        if !mla && num(cfg, "head_dim").is_none() && !hidden.is_multiple_of(heads) {
            return Err("invalid or inconsistent model dimensions in config.json".into());
        }
        for (key, value) in [
            ("hidden_size", hidden),
            ("num_attention_heads", heads),
            ("num_hidden_layers", layers),
            ("intermediate_size", inter),
            ("num_key_value_heads", kv_heads),
            ("max_position_embeddings", ctx),
            ("head_dim", head_dim),
        ] {
            if value > u64::from(u32::MAX) {
                return Err(format!(
                    "config dimension {key} exceeds GGUF's u32 metadata range"
                ));
            }
        }
        heads
            .checked_mul(head_dim)
            .ok_or("attention head dimension overflow")?;
        kv_heads
            .checked_mul(head_dim)
            .ok_or("key/value head dimension overflow")?;
        let activation = cfg
            .get(if family == Family::Gemma {
                "hidden_activation"
            } else {
                "hidden_act"
            })
            .or_else(|| cfg.get("hidden_act"))
            .and_then(Value::as_str)
            .unwrap_or(match family {
                _ if matches!(arch, "arcee" | "bitnet") => "relu2",
                _ if matches!(arch, "jais2" | "nanochat" | "nemotron") => "relu2",
                _ if matches!(arch, "persimmon" | "ergo") => "relu2",
                _ if arch == "apertus" => "xielu",
                _ if arch == "phi" => "gelu_new",
                _ if arch == "muse-glimmer" => "silu",
                Family::Gemma | Family::Starcoder2 => "gelu_pytorch_tanh",
                Family::Neox => "gelu",
                _ => "silu",
            })
            .to_ascii_lowercase();
        let wanted: &[&str] = match family {
            _ if matches!(arch, "arcee" | "bitnet" | "jais2" | "nanochat" | "nemotron" | "persimmon" | "ergo") => {
                &["relu2"]
            }
            // Original 1bitLLM checkpoints: model_type "llama" with the
            // BitnetForCausalLM architecture and relu2 in the config.
            _ if arch == "llama" && cfg.get("hidden_act").and_then(Value::as_str) == Some("relu2") => {
                &["relu2"]
            }
            _ if arch == "apertus" => &["xielu"],
            _ if arch == "phi" => &["gelu_new", "gelu_pytorch_tanh", "gelu_fast", "gelu"],
            _ if arch == "muse-glimmer" => &["silu"],
            // transformers' CwmMLP takes ACT2FN[config.hidden_act]: the tiny-random repo
            // names gelu, the released checkpoints name silu
            _ if arch == "cwm" => &["silu", "gelu"],
            Family::Gemma if cfg.get("_recurrent_gemma_activation").is_some() => &["gelu_pytorch_tanh", "gelu_new", "gelu_fast", "gelu", "silu"],
            Family::Gemma => &["gelu_pytorch_tanh", "gelu_new", "gelu_fast", "gelu"],
            Family::Starcoder2 => &["gelu_pytorch_tanh", "gelu_new", "gelu_fast"],
            Family::Neox => &["gelu"],
            _ => &["silu", "swish"],
        };
        if !wanted.contains(&activation.as_str()) {
            return Err(format!(
                "unsupported activation {activation:?}; {arch} uses {}",
                wanted[0]
            ));
        }

        let mut meta: Vec<(String, Meta)> = vec![
            ("general.architecture".into(), Meta::Str(arch.into())),
            (
                "general.name".into(),
                Meta::Str(
                    cfg.get("_name_or_path")
                        .and_then(Value::as_str)
                        .unwrap_or(arch)
                        .into(),
                ),
            ),
            ("general.alignment".into(), Meta::U32(32)),
        ];
        macro_rules! u {
            ($k:expr, $v:expr) => {
                meta.push((format!("{arch}.{}", $k), Meta::U32($v as u32)))
            };
        }
        macro_rules! f {
            ($k:expr, $v:expr) => {
                meta.push((format!("{arch}.{}", $k), Meta::F32($v as f32)))
            };
        }
        u!("context_length", ctx);
        u!("embedding_length", hidden);
        u!("block_count", layers);
        if let Some(nextn) = num(cfg, "num_nextn_predict_layers").or_else(|| num(cfg, "num_mtp_layers")).filter(|&n| n > 0 && raw != "mimo") {
            u!("nextn_predict_layers", nextn);
        }
        u!("feed_forward_length", inter);
        u!("attention.head_count", heads);
        u!("attention.head_count_kv", kv_heads);
        u!("attention.key_length", head_dim);
        u!("attention.value_length", value_dim);
        if mla {
            u!("attention.key_length_mla", head_dim);
            u!("attention.value_length_mla", value_dim);
            u!(
                "attention.kv_lora_rank",
                num(cfg, "kv_lora_rank").unwrap_or(0)
            );
            if let Some(rank) = num(cfg, "q_lora_rank").filter(|&r| r > 0) {
                u!("attention.q_lora_rank", rank);
            }
            u!("rope.dimension_count", rope_dims);
            // DeepSeek sparse attention (DeepSeek-V3.2, GLM-5): the lightning indexer of the layers
            if let (Some(h), Some(d), Some(k)) = (num(cfg, "index_n_heads"), num(cfg, "index_head_dim"), num(cfg, "index_topk")) {
                u!("attention.indexer.head_count", h);
                u!("attention.indexer.key_length", d);
                u!("attention.indexer.top_k", k);
                // DeepSeek-V3.2 rotates half-split pairs in the indexer, GLM-5 interleaved pairs
                meta.push((format!("{arch}.attention.indexer.rope_neox"), Meta::Bool(raw == "deepseek_v32")));
            }
        }
        let eps = [
            "rms_norm_eps",
            "layer_norm_eps",
            "norm_epsilon",
            "layer_norm_epsilon",
            "norm_eps",
            "layernorm_epsilon",
        ]
        .iter()
        .find_map(|k| flt(cfg, k))
        .unwrap_or(if arch == "olmo" { 1e-5 } else { 1e-6 });
        if !eps.is_finite() {
            return Err("invalid rms_norm_eps".into());
        }
        f!("attention.layer_norm_rms_epsilon", eps);
        if activation == "relu2" {
            meta.push((format!("{arch}.hidden_act"), Meta::Str("relu2".into())));
        }
        // Original 1bitLLM checkpoints ship `input_bits`; their BitLinear
        // rounds every activation to 8 bits per token at inference.
        if cfg.get("input_bits").is_some() {
            meta.push((format!("{arch}.bitnet_activation_quant"), Meta::Bool(true)));
        }

        // sliding window attention
        let layer_types: Vec<String> = cfg
            .get("layer_types")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_owned)
                    .collect()
            })
            .unwrap_or_default();
        let window = num(cfg, "sliding_window")
            .or_else(|| {
                (raw == "ergo").then(|| num(cfg, "local_attention_window").unwrap_or(512))
            })
            .filter(|&w| w > 0);
        let use_window = cfg.get("use_sliding_window").and_then(Value::as_bool) != Some(false)
            // Solar-pro carries a `sliding_window` key for compatibility but attends
            // densely, so the window pattern must not be applied.
            && raw != "solar"
            // Baichuan-M1 names its sliding layers in `sliding_window_layers`; the M1
            // block below writes the pattern (it has no `layer_types` to derive from).
            && raw != "baichuan_m1";
        let mut sliding_layers: Option<Vec<bool>> = None;
        // Per-layer windows (`sliding_windows`, K-EXAONE 2.0): one entry per layer, 0 on full-attention
        // layers (vLLM exaone_moe.py: full layers ignore the list, sliding layers take their entry).
        // transformers 5.27 has no such key and reads only the scalar, so the scalar path below stays for older configs.
        if use_window {
            if let Some(list) = cfg.get("sliding_windows") {
                let list = list
                    .as_array()
                    .ok_or_else(|| "sliding_windows must be an array".to_owned())?;
                if list.len() != layers as usize {
                    return Err(format!(
                        "sliding_windows has {} entries for {layers} layers",
                        list.len()
                    ));
                }
                let mut windows: Vec<u32> = Vec::with_capacity(list.len());
                for (i, w) in list.iter().enumerate() {
                    let v = w
                        .as_u64()
                        .ok_or_else(|| format!("sliding_windows[{i}] is not an unsigned integer"))?;
                    let full = layer_types.get(i).map(|t| t == "full_attention").unwrap_or(false);
                    windows.push(if full { 0 } else { v as u32 });
                }
                if windows.iter().any(|&w| w > 0) {
                    let scalar = *windows.iter().max().unwrap();
                    u!("attention.sliding_window", scalar);
                    set_meta(
                        &mut meta,
                        &format!("{arch}.attention.sliding_windows"),
                        Meta::U32s(windows.clone()),
                    );
                    sliding_layers = Some(windows.iter().map(|&w| w > 0).collect());
                }
            }
        }
        if sliding_layers.is_none() {
            if let (Some(window), true) = (window, use_window) {
            if matches!(raw.as_str(), "qwen2" | "qwen3") {
                // Qwen keeps the key for compatibility but only uses it when asked to.
                if cfg.get("use_sliding_window").and_then(Value::as_bool) == Some(true) {
                    return Err(
                        "Qwen sliding-window layers (max_window_layers) are unsupported".into(),
                    );
                }
            } else {
                let flags: Vec<bool> = if layer_types.len() == layers as usize {
                    layer_types
                        .iter()
                        .map(|t| t == "sliding_attention")
                        .collect()
                } else if raw == "gemma2" {
                    (0..layers).map(|i| i % 2 == 0).collect()
                } else if raw.starts_with("gemma3") {
                    let pattern = num(cfg, "sliding_window_pattern")
                        .or_else(|| num(cfg, "_sliding_window_pattern"))
                        .unwrap_or(6);
                    (0..layers).map(|i| i % pattern < pattern - 1).collect()
                } else if raw == "kolibri1" {
                    (0..layers).map(|i| (i + 1) % 5 != 0).collect()
                } else if raw == "ergo" {
                    let global_every = num(cfg, "global_attention_every_n_layers").unwrap_or(4).max(1);
                    (0..layers).map(|i| (i + 1) % global_every != 0).collect()
                } else {
                    vec![true; layers as usize]
                };
                if flags.iter().any(|&f| f) {
                    u!("attention.sliding_window", window);
                    sliding_layers = Some(flags);
                }
            }
            }
        }
        if let Some(flags) = &sliding_layers {
            meta.push((
                format!("{arch}.attention.sliding_window_pattern"),
                Meta::Bools(flags.clone()),
            ));
        }

        // layers that skip rotary embeddings (true = rotates)
        let rope_flags: Option<Vec<bool>> = match arch {
            "smollm3" => cfg
                .get("no_rope_layers")
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .map(|v| v.as_u64() != Some(0) && v.as_bool() != Some(false))
                        .collect()
                }),
            "exaone4" | "exaone_moe" | "cohere2" | "cohere2_moe" => sliding_layers.clone(),
            "muse-glimmer" => cfg
                .get("layer_rope_theta")
                .and_then(Value::as_array)
                .map(|a| a.iter().map(|v| v.as_f64().is_some_and(|t| t != 0.0)).collect())
                .or_else(|| sliding_layers.clone()),
            "llama4" => Some(llama4_rope_flags(cfg, layers)),
            "afmoe" => sliding_layers.clone(),
            "kolibri1" => Some(sliding_layers.clone().unwrap_or_else(|| {
                if layer_types.len() == layers as usize {
                    layer_types.iter().map(|t| t == "sliding_attention").collect()
                } else {
                    (0..layers).map(|i| (i + 1) % 5 != 0).collect()
                }
            })),
            "ergo" => Some(sliding_layers.clone().unwrap_or_else(|| {
                if layer_types.len() == layers as usize {
                    layer_types.iter().map(|t| t == "sliding_attention").collect()
                } else {
                    let global_every = num(cfg, "global_attention_every_n_layers").unwrap_or(4).max(1);
                    (0..layers).map(|i| (i + 1) % global_every != 0).collect()
                }
            })),
            _ => None,
        };
        if let Some(flags) = rope_flags.filter(|f| f.len() == layers as usize) {
            meta.push((format!("{arch}.rope.layer_flags"), Meta::Bools(flags)));
        }
        if raw == "ergo" {
            if let Some(scale) = flt(cfg, "global_attention_scale") {
                f!("attention.global_scale", scale);
            }
        }
        if matches!(arch, "sdar" | "sdar_moe") {
            // SDAR mask token: the published tokenizer's <|MASK|> is 151669; configs may carry their own.
            let mask = num(cfg, "mask_token_id").unwrap_or(151669);
            meta.push(("sdar.mask_token_id".into(), Meta::U32(mask as u32)));
            meta.push(("diffusion.mask_token_id".into(), Meta::U32(mask as u32)));
        }
        if matches!(arch, "hunyuan-dense" | "hunyuan-moe") {
            meta.push((
                format!("{arch}.attention.qk_norm_after_rope"),
                Meta::Bool(true),
            ));
        }
        if arch == "baichuan_m1" {
            // Baichuan-M1: sliding layers carry their own head counts (the released config
            // names both geometries), positions are rotary, the head is a NormHead, and
            // every layer convolves its K and V projections with a window-2 kernel.
            let swa = cfg.get("sliding_window_layers").and_then(Value::as_array);
            let flags: Vec<bool> = (0..layers)
                .map(|i| swa.is_some_and(|l| l.iter().any(|v| v.as_u64() == Some(i))))
                .collect();
            let swa_heads = num(cfg, "num_swa_attention_heads").unwrap_or(heads);
            let swa_kv = num(cfg, "num_swa_key_value_heads").unwrap_or(kv_heads);
            set_meta(
                &mut meta,
                &format!("{arch}.attention.head_count"),
                Meta::U32s(flags.iter().map(|&s| if s { swa_heads } else { heads } as u32).collect()),
            );
            set_meta(
                &mut meta,
                &format!("{arch}.attention.head_count_kv"),
                Meta::U32s(flags.iter().map(|&s| if s { swa_kv } else { kv_heads } as u32).collect()),
            );
            meta.push((
                format!("{arch}.attention.key_length_swa"),
                Meta::U32((hidden / swa_heads.max(1)) as u32),
            ));
            // the sliding layers rotate their whole (narrower) head, so their rotary
            // width is the swa key length, not the global one; naming the swa base
            // (the same theta) gives them their own table of that width
            meta.push((
                format!("{arch}.rope.dimension_count_swa"),
                Meta::U32((hidden / swa_heads.max(1)) as u32),
            ));
            if let Some(theta) = flt(cfg, "rope_theta").or_else(|| cfg.get("rope_parameters").and_then(|p| p.get("rope_theta")).and_then(Value::as_f64)) {
                meta.push((format!("{arch}.rope.freq_base_swa"), Meta::F32(theta as f32)));
            }
            set_meta(
                &mut meta,
                &format!("{arch}.attention.sliding_window_pattern"),
                Meta::Bools(flags),
            );
            u!("attention.sliding_window", num(cfg, "sliding_window").unwrap_or(0));
            if let Some(w) = num(cfg, "conv_window") {
                if w != 2 {
                    return Err(format!("baichuan_m1 conv_window {w} is unsupported (the reference asserts 2)"));
                }
                u!("attention.conv_window", w);
            }
            meta.push((format!("{arch}.output.norm_rows"), Meta::Bool(true)));
        }
        if arch == "baichuan" && baichuan_alibi(cfg) {
            // Baichuan 13B has no rotary embedding: its reference model adds an ALiBi mask with the
            // interleave slopes (classic::alibi_slopes, the one formula for a non-power-of-two head
            // count). No rope.freq_base is written below for this variant.
            meta.push((
                format!("{arch}.attention.alibi_slopes"),
                Meta::F32s(crate::classic::alibi_slopes(heads as usize, 8.0)),
            ));
            meta.push((
                format!("{arch}.rope.layer_flags"),
                Meta::Bools(vec![false; layers as usize]),
            ));
        }

        // rotary embeddings
        let global = rope_params(cfg, Some("full_attention"));
        let local = rope_params(cfg, Some("sliding_attention"));
        let default_theta = if matches!(
            raw.as_str(),
            "llama" | "mistral" | "granite" | "phi3" | "gpt_neox" | "xverse" | "xverse_moe" | "minicpm" | "kolibri1" | "baichuan" | "baichuan2"
        ) {
            10_000.0
        } else if raw == "chatglm" {
            10_000.0 * flt(cfg, "rope_ratio").unwrap_or(1.0)
        } else {
            1_000_000.0
        };
        let mut theta = global
            .theta
            .or_else(|| flt(cfg, "rotary_emb_base"))
            .unwrap_or(default_theta);
        if let (true, Some(alpha)) = (global.kind == "dynamic", flt(&global.raw, "alpha")) {
            // NTK-aware base used by Hunyuan
            let dim = head_dim as f64;
            theta *= alpha.powf(dim / (dim - 2.0));
        }
        if !(arch == "baichuan" && baichuan_alibi(cfg)) {
            f!("rope.freq_base", theta);
        }
        if arch == "olmo3" || raw == "mellum" {
            f!("rope.freq_base_swa", local.theta.unwrap_or(theta));
        }
        if let Some(beta) = flt(&global.raw, "llama_4_scaling_beta") {
            f!("attention.temperature_beta", beta);
            u!(
                "attention.temperature_context",
                num(&global.raw, "original_max_position_embeddings").unwrap_or(ctx)
            );
        }
        if raw.starts_with("gemma3") {
            let base = local
                .theta
                .or_else(|| flt(cfg, "rope_local_base_freq"))
                .unwrap_or(10_000.0);
            f!("rope.freq_base_swa", base);
        }
        let partial = flt(&global.raw, "partial_rotary_factor")
            .or_else(|| flt(cfg, "partial_rotary_factor"))
            .or_else(|| num(cfg, "rope_head_dim").map(|d| d as f64 / head_dim as f64))
            .or_else(|| num(cfg, "rotary_dim").map(|d| d as f64 / head_dim as f64))
            .or_else(|| (arch == "chatglm").then_some(0.5))
            .or_else(|| flt(cfg, "rotary_pct"))
            .filter(|_| !mla && !matches!(arch, "cohere2" | "cohere2_moe")); // MLA states its rotary width explicitly; Cohere2 rotates the full head (its rotary_pct names the old checkpoint's partial width, which the reference model ignores)
        if let Some(p) = partial.filter(|p| (*p - 1.0).abs() > 1e-9) {
            let dims = (head_dim as f64 * p).round() as u64;
            u!("rope.dimension_count", dims);
        }
        let mut synthesized = Vec::new();
        match global.kind.as_str() {
            "default" | "mrope" => {}
            "dynamic" if flt(&global.raw, "alpha").is_some() => {}
            // InternLM2/3: dynamic NTK scaling is the identity up to max_position_embeddings
            "dynamic" if arch == "internlm2" || raw == "internlm3" => {}
            "dynamic" | "dynamic-ntk" | "dynamic_ntk" => {
                meta.push((
                    format!("{arch}.rope.scaling.type"),
                    Meta::Str("dynamic".into()),
                ));
                if let Some(factor) = flt(&global.raw, "factor") {
                    f!("rope.scaling.factor", factor);
                }
                if let Some(orig) = num(&global.raw, "original_max_position_embeddings")
                    .or_else(|| num(cfg, "original_max_position_embeddings"))
                {
                    u!("rope.scaling.original_context_length", orig);
                }
            }
            "llama4" => {
                meta.push((
                    format!("{arch}.rope.scaling.type"),
                    Meta::Str("llama4".into()),
                ));
                if let Some(factor) = flt(&global.raw, "factor") {
                    f!("rope.scaling.factor", factor);
                }
                if let Some(orig) = num(&global.raw, "original_max_position_embeddings")
                    .or_else(|| num(cfg, "original_max_position_embeddings"))
                {
                    u!("rope.scaling.original_context_length", orig);
                }
                if let Some(beta) = flt(&global.raw, "llama_4_scaling_beta").or_else(|| flt(&global.raw, "beta")) {
                    f!("attention.temperature_beta", beta);
                }
            }
            "proportional" => {
                meta.push((
                    format!("{arch}.rope.scaling.type"),
                    Meta::Str("proportional".into()),
                ));
                if let Some(factor) = flt(&global.raw, "factor") {
                    f!("rope.scaling.factor", factor);
                }
                if let Some(orig) = num(&global.raw, "original_max_position_embeddings")
                    .or_else(|| num(cfg, "original_max_position_embeddings"))
                {
                    u!("rope.scaling.original_context_length", orig);
                }
            }
            "linear" => {
                let factor =
                    flt(&global.raw, "factor").ok_or("linear rope_scaling requires factor")?;
                meta.push((
                    format!("{arch}.rope.scaling.type"),
                    Meta::Str("linear".into()),
                ));
                f!("rope.scaling.factor", factor);
            }
            "yarn" => {
                let factor =
                    flt(&global.raw, "factor").ok_or("yarn rope_scaling requires factor")?;
                let original = num(&global.raw, "original_max_position_embeddings")
                    .or_else(|| num(cfg, "original_max_position_embeddings"))
                    .ok_or("yarn rope_scaling requires original_max_position_embeddings")?;
                meta.push((
                    format!("{arch}.rope.scaling.type"),
                    Meta::Str("yarn".into()),
                ));
                f!("rope.scaling.factor", factor);
                u!("rope.scaling.original_context_length", original);
                if global.raw.get("truncate").and_then(Value::as_bool) == Some(false) {
                    meta.push((
                        format!("{arch}.rope.scaling.yarn_truncate"),
                        Meta::Bool(false),
                    ));
                }
                if let Some(m) = flt(&global.raw, "mscale_all_dim") {
                    // llama.cpp stores 0.1 m for the DeepSeek family and m for Ministral 3
                    let stored = if arch == "ministral3" { m } else { 0.1 * m };
                    f!("rope.scaling.yarn_log_multiplier", stored);
                }
                // transformers' attention factor replaces ggml's built-in 1 + 0.1 ln(factor)
                let magnitude = |m: f64| 0.1 * m * factor.ln() + 1.0;
                let hf_factor = flt(&global.raw, "attention_factor").or_else(|| {
                    match (
                        flt(&global.raw, "mscale"),
                        flt(&global.raw, "mscale_all_dim"),
                    ) {
                        (Some(a), Some(b)) => Some(magnitude(a) / magnitude(b)),
                        _ => None,
                    }
                });
                if let Some(h) = hf_factor {
                    f!("rope.scaling.yarn_attn_factor", h / magnitude(1.0));
                }
                for (src, dst) in [
                    ("beta_fast", "rope.scaling.yarn_beta_fast"),
                    ("beta_slow", "rope.scaling.yarn_beta_slow"),
                    ("extrapolation_factor", "rope.scaling.yarn_ext_factor"),
                ] {
                    if let Some(v) = flt(&global.raw, src) {
                        f!(dst, v);
                    }
                }
            }
            "llama3" => {
                let theta = global.theta.unwrap_or(default_theta);
                let factor =
                    flt(&global.raw, "factor").ok_or("llama3 rope_scaling requires factor")?;
                let low = flt(&global.raw, "low_freq_factor").unwrap_or(1.0);
                let high = flt(&global.raw, "high_freq_factor").unwrap_or(4.0);
                let original = flt(&global.raw, "original_max_position_embeddings")
                    .ok_or("llama3 rope_scaling requires original_max_position_embeddings")?;
                let dims =
                    partial.map_or(head_dim, |p| (head_dim as f64 * p).round() as u64) as usize;
                let low_wavelength = original / low;
                let high_wavelength = original / high;
                let factors = (0..dims / 2)
                    .map(|i| {
                        let frequency = 1.0 / theta.powf((2 * i) as f64 / dims as f64);
                        let wavelength = 2.0 * std::f64::consts::PI / frequency;
                        let scale = if wavelength < high_wavelength {
                            1.0
                        } else if wavelength > low_wavelength {
                            factor
                        } else {
                            let smooth = (original / wavelength - low) / (high - low);
                            1.0 / ((1.0 - smooth) / factor + smooth)
                        };
                        scale as f32
                    })
                    .collect::<Vec<_>>();
                synthesized.push(("rope_freqs.weight".to_owned(), factors));
            }
            "longrope" | "su" => {
                let list = |key: &str| -> Result<Vec<f32>, String> {
                    global
                        .raw
                        .get(key)
                        .and_then(Value::as_array)
                        .map(|a| {
                            a.iter()
                                .filter_map(Value::as_f64)
                                .map(|v| v as f32)
                                .collect()
                        })
                        .ok_or_else(|| format!("longrope scaling requires {key}"))
                };
                let (short, long) = (list("short_factor")?, list("long_factor")?);
                let dims = if mla {
                    rope_dims as usize / 2
                } else {
                    partial.map_or(head_dim, |p| (head_dim as f64 * p).round() as u64) as usize / 2
                };
                if short.len() != dims || long.len() != dims {
                    return Err(format!("longrope factors must have {dims} entries"));
                }
                let original = num(&global.raw, "original_max_position_embeddings")
                    .or_else(|| num(cfg, "original_max_position_embeddings"))
                    .unwrap_or(ctx);
                // transformers' PhiMoE rotary recomputes its frequencies from the config on every
                // forward (the dynamic length update writes a buffer its forward never reads), so it
                // always rotates with the short factors; its cos/sin scale is the long/short mscale
                // by sequence length. Phi-3's forward uses the swapped buffer and the yarn factor.
                // The engine ties factor and magnitude selection to one threshold, so for PhiMoE the
                // threshold is the full context: short factors throughout, short mscale as the scale
                // (the released mscales are equal, so the long-sequence scale agrees as well).
                let phimoe_tf = arch == "phimoe";
                let written_original = if phimoe_tf { ctx } else { original };
                let scale = ctx as f64 / original as f64;
                let yarn_attention = if scale > 1.0 {
                    (1.0 + scale.ln() / (original as f64).ln()).sqrt()
                } else {
                    1.0
                };
                let attention = if phimoe_tf {
                    flt(&global.raw, "short_mscale").unwrap_or(yarn_attention)
                } else {
                    flt(&global.raw, "attention_factor").unwrap_or(yarn_attention)
                };
                let attention_short = if phimoe_tf {
                    flt(&global.raw, "short_mscale").filter(|s| (*s - attention).abs() > 1e-12)
                } else {
                    None
                };
                meta.push((
                    format!("{arch}.rope.scaling.type"),
                    Meta::Str("longrope".into()),
                ));
                u!("rope.scaling.original_context_length", written_original);
                f!("rope.scaling.attn_factor", attention);
                if let Some(short) = attention_short {
                    f!("rope.scaling.attn_factor_short", short);
                }
                synthesized.push(("rope_factors_short.weight".to_owned(), short));
                synthesized.push(("rope_factors_long.weight".to_owned(), long));
            }
            other => return Err(format!("unsupported rope_scaling type {other:?}")),
        }

        if moe {
            let used = match num(cfg, "num_experts_per_tok") {
                Some(v) => Some(v),
                None => match num1(cfg, "moe_topk")? {
                    Some(v) => Some(v),
                    None => num1(cfg, "moe_top_k")?,
                },
            }
            .or_else(|| num(cfg, "moe_k"))
            .ok_or("MoE config requires num_experts_per_tok")?;
            if used == 0 || used > experts {
                return Err("invalid num_experts_per_tok".into());
            }
            u!("expert_count", experts);
            u!("expert_used_count", used);
            u!(
                "expert_feed_forward_length",
                num1(cfg, "moe_intermediate_size")?.unwrap_or(inter)
            );
            if let Some(shared) = num(cfg, "shared_expert_intermediate_size")
                .or_else(|| num(cfg, "moe_shared_expert_intermediate_size"))
                .or_else(|| (raw == "ergo").then(|| num(cfg, "shared_intermediate_size")).flatten())
                .filter(|&s| s > 0)
            {
                u!("expert_shared_feed_forward_length", shared);
            }
            if raw == "ergo" {
                u!("expert_gating_func", 2);
                f!(
                    "expert_weights_scale",
                    flt(cfg, "moe_routed_scaling_factor").unwrap_or((used as f64).sqrt())
                );
                let dense_ff = num(cfg, "first_dense_intermediate_size").unwrap_or(inter);
                let moe_ff = num(cfg, "moe_intermediate_size").unwrap_or(inter);
                let is_sparse = |i: u64| {
                    cfg.get("mlp_layer_types")
                        .and_then(Value::as_array)
                        .and_then(|a| a.get(i as usize))
                        .and_then(Value::as_str)
                        .map_or(i >= num(cfg, "num_dense_blocks").unwrap_or(1), |t| t == "sparse")
                };
                let ff_per_layer: Vec<u32> = (0..layers)
                    .map(|i| if is_sparse(i) { moe_ff } else { dense_ff } as u32)
                    .collect();
                set_meta(
                    &mut meta,
                    &format!("{arch}.feed_forward_length"),
                    Meta::U32s(ff_per_layer),
                );
                let leading_dense = (0..layers).take_while(|&i| !is_sparse(i)).count() as u64;
                if leading_dense > 0 {
                    u!("leading_dense_block_count", leading_dense);
                }
            }
            if matches!(raw.as_str(), "minimax_m2") {
                u!("expert_gating_func", 2);
            }
            if raw == "phimoe" {
                u!("expert_gating_func", 3);
                f!(
                    "expert_router_jitter_noise",
                    flt(cfg, "router_jitter_noise").unwrap_or(0.01)
                );
            }
            if raw == "hunyuan_v1_moe" {
                // per-layer list in the released config; the shared expert runs at the dense width
                if let Some(n) = num1(cfg, "num_shared_expert")?.filter(|&n| n > 0) {
                    u!("expert_shared_count", n);
                    u!("expert_shared_feed_forward_length", inter);
                }
            }
            if raw == "gpt_oss" {
                f!(
                    "expert_swiglu_alpha",
                    flt(cfg, "swiglu_alpha").unwrap_or(1.702)
                );
                f!(
                    "expert_swiglu_limit",
                    flt(cfg, "swiglu_limit").unwrap_or(7.0)
                );
            }
            if matches!(raw.as_str(), "hy_v3" | "afmoe" | "kolibri1") {
                // sigmoid router with selection bias, renormalised and scaled
                u!("expert_gating_func", 2);
                f!(
                    "expert_weights_scale",
                    flt(cfg, "router_scaling_factor")
                        .or_else(|| flt(cfg, "route_scale"))
                        .unwrap_or(1.0)
                );
            }
            if mla
                || arch == "bailing_moe"
                || matches!(
                    raw.as_str(),
                    "glm4_moe" | "minicpm5_moe" | "dots1" | "solar_open" | "exaone_moe" | "g9v3" | "deepseek" | "xverse_moe" | "xverse"
                )
            {
                let per = num(cfg, "moe_intermediate_size").unwrap_or(inter);
                if let Some(n) = num(cfg, "n_shared_experts").or_else(|| num(cfg, "num_shared_experts")).filter(|&n| n > 0) {
                    u!("expert_shared_count", n);
                    u!("expert_shared_feed_forward_length", n * per);
                }
                if let Some(d) = num(cfg, "first_k_dense_replace") {
                    u!("leading_dense_block_count", d);
                }
                if let Some(s) = flt(cfg, "routed_scaling_factor") {
                    f!("expert_weights_scale", s);
                }
                // V3 and Kimi routers are always sigmoid-scored
                let gating = match cfg.get("scoring_func").and_then(Value::as_str) {
                    Some("sigmoid") => 2,
                    Some(_) => 1,
                    None if !matches!(raw.as_str(), "deepseek_v2" | "mistral4" | "deepseek" | "xverse_moe" | "xverse") && arch != "bailing_moe" => 2,
                    None => 1,
                };
                u!("expert_gating_func", gating);
                if raw == "mistral4" {
                    meta.push((format!("{arch}.expert_group_top2"), Meta::Bool(true)));
                }
                // DeepSeek-V2 ranks expert groups by their best score, V3/V3.2 by the sum of
                // the two best; write the ranking this file asks for, so the engine does not
                // have to infer it from the tensor layout.
                match raw.as_str() {
                    // deepseek (V2) keeps its best-score ranking; deepseek_v2 is the same family
                    "deepseek" | "deepseek_v2" => meta.push((format!("{arch}.expert_group_top2"), Meta::Bool(false))),
                    "deepseek_v3" | "deepseek_v32" => {
                        meta.push((format!("{arch}.expert_group_top2"), Meta::Bool(true)))
                    }
                    _ => {}
                }
                if let Some(g) = num(cfg, "n_group").filter(|&g| g > 1) {
                    u!("expert_group_count", g);
                    u!(
                        "expert_group_used_count",
                        num(cfg, "topk_group").unwrap_or(g)
                    );
                }
            }
            if raw == "k2_horizon" {
                if num(cfg, "decoder_sparse_step").unwrap_or(1) != 1 {
                    return Err("K2 Horizon decoder_sparse_step other than 1 is unsupported".into());
                }
                let only: Vec<u64> = cfg
                    .get("mlp_only_layers")
                    .and_then(Value::as_array)
                    .map(|a| a.iter().filter_map(Value::as_u64).collect())
                    .unwrap_or_default();
                let mut dense = 0u64;
                while only.contains(&dense) {
                    dense += 1;
                }
                if only.iter().any(|&l| l >= dense) {
                    return Err("K2 Horizon mlp_only_layers must be a leading prefix".into());
                }
                u!("leading_dense_block_count", dense);
                u!(
                    "expert_gating_func",
                    if cfg.get("router_score_func").and_then(Value::as_str) == Some("softmax") {
                        1
                    } else {
                        2
                    }
                );
                f!("expert_weights_scale", flt(cfg, "router_scaling_factor").unwrap_or(1.0));
                let per = num(cfg, "moe_intermediate_size").unwrap_or(inter);
                if let Some(n) = num(cfg, "num_shared_experts").filter(|&n| n > 0) {
                    u!("expert_shared_count", n);
                    u!("expert_shared_feed_forward_length", n * per);
                }
            }
            let normalize = match cfg.get("norm_topk_prob").and_then(Value::as_bool) {
                Some(b) => b,
                None => matches!(
                    raw.as_str(),
                    "mixtral"
                        | "hy_v3"
                        | "afmoe"
                        | "minimax_m2"
                        | "ernie4_5_moe"
                        | "hunyuan_v1_moe"
                        | "laguna"
                        | "gpt_oss"
                        | "granitemoe"
                        | "granitemoeshared"
                        | "granitemoe_swa"
                        | "granitemoehybrid"
                        | "qwen3_5_moe"
                        | "qwen3_5_moe_text"
                        | "qwen3_moe"
                        | "cohere2_moe"
                        | "xverse_moe"
                        | "xverse"
                        | "ergo"
                ) || (arch == "bailing_moe"
                    && cfg.get("scoring_func").and_then(Value::as_str) == Some("sigmoid")),
            };
            meta.push((format!("{arch}.expert_weights_norm"), Meta::Bool(normalize)));
        }

        if raw == "k2_horizon" {
            u!("attention.group_norm_groups", num(cfg, "layernorm_num_groups").unwrap_or(1));
            if cfg.get("query_key_norm").and_then(Value::as_bool).unwrap_or(true) {
                return Err("K2 Horizon query_key_norm is unsupported".into());
            }
            if num(cfg, "rope_head_dim").is_some_and(|d| d != head_dim) {
                return Err("K2 Horizon rope_head_dim narrower than head_dim is unsupported".into());
            }
            match cfg.get("attention_gate_func").and_then(Value::as_str) {
                None | Some("softplus") => {}
                Some(other) => return Err(format!("K2 Horizon attention_gate_func {other:?} is unsupported")),
            }
            let value_experts = num(cfg, "mova_num_experts").unwrap_or(0);
            if value_experts > 0 {
                u!("attention.value_expert_count", value_experts);
                u!("attention.value_expert_used_count", num(cfg, "mova_num_experts_per_tok").unwrap_or(1));
            }
        }
        if matches!(arch, "granitehybrid" | "bamba") {
            let get = |k: &str| num(cfg, k).unwrap_or(0);
            u!("ssm.conv_kernel", get("mamba_d_conv"));
            u!("ssm.state_size", get("mamba_d_state"));
            u!("ssm.group_count", get("mamba_n_groups"));
            u!("ssm.time_step_rank", get("mamba_n_heads"));
            u!("ssm.inner_size", get("mamba_expand") * hidden);
            // the gated RMS norm runs per group, as in the Mamba2 reference
            u!("ssm.norm_groups", get("mamba_n_groups"));
            if let (Some(shared), "granitehybrid") = (num(cfg, "shared_intermediate_size"), arch) {
                if moe {
                    u!("expert_shared_feed_forward_length", shared);
                }
                if !moe {
                    if let Some(entry) = meta
                        .iter_mut()
                        .find(|(k, _)| k.ends_with(".feed_forward_length"))
                    {
                        entry.1 = Meta::U32(shared as u32);
                    }
                }
            }
            // the attention layers only rotate when asked to
            if arch == "granitehybrid"
                && cfg.get("position_embedding_type").and_then(Value::as_str) != Some("rope")
            {
                meta.push((
                    format!("{arch}.rope.layer_flags"),
                    Meta::Bools(vec![false; layers as usize]),
                ));
            }
        }
        if arch == "falcon-h1" {
            crate::hybrid::falcon_h1_meta(cfg, hidden, &mut meta)?;
        }
        if arch == "jamba" {
            crate::hybrid::jamba_meta(cfg, hidden, layers, &mut meta)?;
        }
        if family == Family::Qwen3Next || arch == "olmo_hybrid" {
            if arch == "olmo_hybrid" {
                // transformers builds no rotary embedding when the config names no theta
                // (the released checkpoints set rope_theta to None): no layer rotates then.
                let theta_named = rope_params(cfg, None).theta.is_some();
                if !theta_named {
                    set_meta(
                        &mut meta,
                        &format!("{arch}.rope.layer_flags"),
                        Meta::Bools(vec![false; layers as usize]),
                    );
                }
                f!(
                    "ssm.beta_scale",
                    if cfg.get("linear_allow_neg_eigval").and_then(Value::as_bool) == Some(true) {
                        2.0
                    } else {
                        1.0
                    }
                );
                f!("ssm.norm_eps", 1e-5);
            }
            let get = |k: &str| num(cfg, k).unwrap_or(0);
            u!("ssm.conv_kernel", get("linear_conv_kernel_dim"));
            u!("ssm.state_size", get("linear_key_head_dim"));
            u!("ssm.group_count", get("linear_num_key_heads"));
            u!("ssm.time_step_rank", get("linear_num_value_heads"));
            u!(
                "ssm.inner_size",
                get("linear_num_value_heads") * get("linear_value_head_dim")
            );
        }

        // family specifics
        match arch {
            "cwm" => {
                // the feed-forward activation is the config's choice (gelu or silu)
                meta.push((
                    format!("{arch}.hidden_act"),
                    Meta::Str(activation.clone()),
                ));
            }
            "command-r" | "cohere2" | "cohere2_moe" => {
                if cfg.get("use_qk_norm").and_then(Value::as_bool) == Some(true) {
                    return Err("Cohere models with use_qk_norm are unsupported".into());
                }
                f!("logit_scale", flt(cfg, "logit_scale").unwrap_or(1.0));
            }
            "gptneox" => {
                let parallel = cfg
                    .get("use_parallel_residual")
                    .and_then(Value::as_bool)
                    .unwrap_or(true);
                meta.push((
                    format!("{arch}.use_parallel_residual"),
                    Meta::Bool(parallel),
                ));
            }
            "muse-glimmer" => {
                // weightless RMS norm on the embeddings, qk norms without learned weights (queries
                // are scaled by qk_scale_factor), logits scaled before the tanh soft cap
                meta.push((format!("{arch}.embedding_norm"), Meta::Bool(true)));
                f!("attention.layer_norm_post_epsilon", flt(cfg, "post_norm_eps").unwrap_or(1e-8));
                if let Some(cap) = flt(cfg, "final_logit_softcapping") {
                    f!("final_logit_softcapping", cap);
                }
                f!("logit_scale", flt(cfg, "output_multiplier").unwrap_or(1.0));
                let q_scale = flt(cfg, "qk_scale_factor").unwrap_or(3.87) as f32;
                for i in 0..layers {
                    synthesized.push((format!("blk.{i}.attn_q_norm.weight"), vec![q_scale; head_dim as usize]));
                    synthesized.push((format!("blk.{i}.attn_k_norm.weight"), vec![1.0; head_dim as usize]));
                }
            }
            "gemma" | "gemma2" | "gemma3" | "vaultgemma" => {
                f!("embedding_scale", (hidden as f64).sqrt());
                if arch != "gemma" {
                    let scalar = flt(cfg, "query_pre_attn_scalar").unwrap_or(head_dim as f64);
                    f!("attention.scale", 1.0 / scalar.sqrt());
                }
                for (src, dst) in [
                    ("attn_logit_softcapping", "attn_logit_softcapping"),
                    ("final_logit_softcapping", "final_logit_softcapping"),
                ] {
                    if let Some(v) = flt(cfg, src) {
                        f!(dst, v);
                    }
                }
            }
            "mimo_v2" => {
                let swa = |l: usize| layer_types.get(l).map(String::as_str) == Some("sliding_attention");
                let kv_per_layer: Vec<u32> = (0..layers as usize).map(|l| (kv_heads * if swa(l) { 2 } else { 1 }) as u32).collect();
                set_meta(&mut meta, &format!("{arch}.attention.head_count_kv"), Meta::U32s(kv_per_layer));
                let v_dim = num(cfg, "v_head_dim").unwrap_or(128);
                set_meta(&mut meta, &format!("{arch}.attention.value_length"), Meta::U32(v_dim as u32));
                let rotary = |raw: &Value| (head_dim as f64 * flt(raw, "partial_rotary_factor").unwrap_or(0.334)).floor() as u32;
                set_meta(&mut meta, &format!("{arch}.rope.dimension_count"), Meta::U32(rotary(&global.raw)));
                set_meta(&mut meta, &format!("{arch}.rope.dimension_count_swa"), Meta::U32(rotary(&local.raw)));
                f!("rope.freq_base_swa", local.theta.unwrap_or(10_000.0));
                f!("attention.value_scale", flt(cfg, "attention_value_scale").unwrap_or(1.0));
                u!("expert_gating_func", 2);
                f!("expert_weights_scale", flt(cfg, "routed_scaling_factor").unwrap_or(1.0));
                if let Some(g) = num(cfg, "n_group").filter(|&g| g > 1) {
                    u!("expert_group_count", g);
                    u!("expert_group_used_count", num(cfg, "topk_group").unwrap_or(g));
                }
            }
            "laguna" => {
                if cfg.get("moe_apply_router_weight_on_input").and_then(Value::as_bool) == Some(true) {
                    return Err("Laguna with moe_apply_router_weight_on_input is unsupported".into());
                }
                let per_layer: Vec<u32> = match cfg.get("num_attention_heads_per_layer").and_then(Value::as_array) {
                    Some(list) if list.len() == layers as usize => list.iter().map(|v| v.as_u64().unwrap_or(heads) as u32).collect(),
                    Some(_) => return Err("num_attention_heads_per_layer does not match num_hidden_layers".into()),
                    None => vec![heads as u32; layers as usize],
                };
                if let Some(entry) = meta.iter_mut().find(|(k, _)| k.ends_with(".attention.head_count")) {
                    entry.1 = Meta::U32s(per_layer);
                }
                u!("rope.dimension_count_swa", (head_dim as f64 * flt(&local.raw, "partial_rotary_factor").unwrap_or(1.0)).round() as u64);
                f!("rope.freq_base_swa", local.theta.unwrap_or(10_000.0));
                u!("expert_gating_func", 2);
                f!("expert_weights_scale", flt(cfg, "moe_routed_scaling_factor").unwrap_or(1.0));
                let cap = flt(cfg, "moe_router_logit_softcapping").unwrap_or(0.0);
                if cap > 0.0 {
                    f!("router_logit_softcapping", cap);
                }
                let clamp_list = |key: &str| -> Option<Vec<f32>> {
                    match cfg.get(key)? {
                        Value::Array(list) => {
                            let vals: Vec<f32> = (0..layers as usize)
                                .map(|i| list.get(i).and_then(Value::as_f64).filter(|f| f.is_finite() && *f > 0.0).unwrap_or(0.0) as f32)
                                .collect();
                            vals.iter().any(|&v| v > 0.0).then_some(vals)
                        }
                        Value::Number(n) => n.as_f64().filter(|f| f.is_finite() && *f > 0.0).map(|f| vec![f as f32; layers as usize]),
                        _ => None,
                    }
                };
                if let Some(limits) = clamp_list("swiglu_limits") {
                    meta.push((format!("{arch}.expert_swiglu_clamp"), Meta::F32s(limits)));
                }
                if let Some(limits) = clamp_list("swiglu_limits_shared") {
                    meta.push((format!("{arch}.expert_swiglu_clamp_shared"), Meta::F32s(limits)));
                }
                match cfg.get("gating") {
                    Some(Value::String(s)) if s == "per-element" => meta.push((format!("{arch}.attention.gate_per_element"), Meta::Bool(true))),
                    _ => {}
                }
            }
            "minicpm" | "minicpm3" => {
                f!("embedding_scale", flt(cfg, "scale_emb").unwrap_or(1.0));
                f!(
                    "residual_scale",
                    flt(cfg, "scale_depth").unwrap_or(1.0) / (layers as f64).sqrt()
                );
                f!(
                    "logit_scale",
                    flt(cfg, "dim_model_base").unwrap_or(hidden as f64) / hidden as f64
                );
            }
            "llama4" => {
                if let Some(chunk) = num(cfg, "attention_chunk_size") {
                    u!("attention.chunk_size", chunk);
                }
                if cfg.get("attn_temperature_tuning").and_then(Value::as_bool) != Some(false) {
                    f!(
                        "attention.temperature_beta",
                        flt(cfg, "attn_scale").unwrap_or(0.1)
                    );
                    u!(
                        "attention.temperature_context",
                        num(cfg, "floor_scale").unwrap_or(8192)
                    );
                    meta.push((
                        format!("{arch}.attention.temperature_nope_only"),
                        Meta::Bool(true),
                    ));
                    u!("attention.temperature_offset", 1);
                }
                meta.push((
                    format!("{arch}.expert_weights_apply_to_input"),
                    Meta::Bool(true),
                ));
                u!("expert_gating_func", 2);
                if cfg.get("use_qk_norm").and_then(Value::as_bool) == Some(false) {
                    meta.push((
                        format!("{arch}.attention.qk_norm_after_rope"),
                        Meta::Bool(false),
                    ));
                }
                if cfg.get("use_qk_norm").and_then(Value::as_bool) != Some(false) {
                    // weightless L2 norm after the rotary embedding on the layers that rotate
                    meta.push((
                        format!("{arch}.attention.qk_norm_after_rope"),
                        Meta::Bool(true),
                    ));
                    for (i, rotates) in llama4_rope_flags(cfg, layers).into_iter().enumerate() {
                        if rotates {
                            synthesized.push((
                                format!("blk.{i}.attn_q_norm.weight"),
                                vec![1.0; head_dim as usize],
                            ));
                            synthesized.push((
                                format!("blk.{i}.attn_k_norm.weight"),
                                vec![1.0; head_dim as usize],
                            ));
                        }
                    }
                }
                if let Some(entry) = meta
                    .iter_mut()
                    .find(|(k, _)| k.ends_with(".feed_forward_length"))
                {
                    entry.1 = Meta::U32(num(cfg, "intermediate_size_mlp").unwrap_or(inter) as u32);
                }
            }
            "afmoe" => {
                if cfg.get("mup_enabled").and_then(Value::as_bool) == Some(true) {
                    f!("embedding_scale", (hidden as f64).sqrt());
                }
            }
            "phi" | "stablelm" | "olmo" => {
                if cfg.get("qk_layernorm").and_then(Value::as_bool) == Some(true) {
                    return Err(format!("{arch} models with qk_layernorm are unsupported"));
                }
                let parallel = arch == "phi"
                    || cfg.get("use_parallel_residual").and_then(Value::as_bool) == Some(true);
                if parallel {
                    meta.push((format!("{arch}.use_parallel_residual"), Meta::Bool(true)));
                }
                if let Some(clip) = flt(cfg, "clip_qkv") {
                    f!("attention.clip_qkv", clip);
                }
                if arch == "olmo" {
                    // non-parametric LayerNorm: identity weights keep the generic decoder
                    synthesized.push(("output_norm.weight".to_owned(), vec![1.0; hidden as usize]));
                    for i in 0..layers {
                        synthesized.push((
                            format!("blk.{i}.attn_norm.weight"),
                            vec![1.0; hidden as usize],
                        ));
                        synthesized.push((
                            format!("blk.{i}.ffn_norm.weight"),
                            vec![1.0; hidden as usize],
                        ));
                    }
                }
            }
            "nanochat" => {
                // transformers NanoChatConfig defaults the final logit soft cap to 15.0;
                // released checkpoints spell it `final_logit_softcapping` or
                // `logits_soft_cap`, or omit it. An explicit null in either spelling means
                // no cap; the transformers spelling wins when both name a value.
                let cap = match cfg.get("final_logit_softcapping") {
                    Some(Value::Null) => None,
                    Some(v) => v.as_f64(),
                    None => match cfg.get("logits_soft_cap") {
                        Some(Value::Null) => None,
                        Some(v) => v.as_f64(),
                        None => Some(15.0),
                    },
                };
                if let Some(cap) = cap {
                    f!("final_logit_softcapping", cap);
                }
                meta.push((
                    format!("{arch}.attention.qk_norm_after_rope"),
                    Meta::Bool(true),
                ));
                meta.push((format!("{arch}.rope.flipped"), Meta::Bool(true)));
                meta.push((format!("{arch}.embedding_norm"), Meta::Bool(true)));
                // The newer nanochat checkpoints (the authors' gpt.py family) add learned
                // per-layer residual scalars and value embeddings. Their presence is decided
                // by the tensors, so the plan only names the window pattern here: the config
                // reads the tensors themselves and refuses a partial set.
                if let Some(pattern) = cfg.get("window_pattern").and_then(Value::as_str) {
                    meta.push((
                        format!("{arch}.attention.window_pattern"),
                        Meta::Str(pattern.to_owned()),
                    ));
                }
                // parameter-free RMS norms: identity weights keep the generic decoder
                let ones = |n: u64| vec![1.0f32; n as usize];
                synthesized.push(("output_norm.weight".to_owned(), ones(hidden)));
                for i in 0..layers {
                    synthesized.push((format!("blk.{i}.attn_norm.weight"), ones(hidden)));
                    synthesized.push((format!("blk.{i}.ffn_norm.weight"), ones(hidden)));
                    synthesized.push((format!("blk.{i}.attn_q_norm.weight"), ones(head_dim)));
                    synthesized.push((format!("blk.{i}.attn_k_norm.weight"), ones(head_dim)));
                }
            }
            "granite" | "granitehybrid" | "granitemoe" | "hyperclovax" if matches!(raw.as_str(), "granite_swa" | "granitemoe_swa") => {
                // every layer has its own rotary base; 0 means no position encoding
                if let Some(list) = cfg.get("layer_rope_theta").and_then(Value::as_array).filter(|l| l.len() == layers as usize) {
                    let bases: Vec<f32> = list.iter().map(|v| v.as_f64().unwrap_or(0.0) as f32).collect();
                    meta.push((format!("{arch}.rope.layer_flags"), Meta::Bools(bases.iter().map(|b| *b != 0.0).collect())));
                    meta.push((format!("{arch}.rope.layer_bases"), Meta::F32s(bases)));
                }
                for (src, dst) in [
                    ("embedding_multiplier", "embedding_scale"),
                    ("attention_multiplier", "attention.scale"),
                    ("residual_multiplier", "residual_scale"),
                    ("logits_scaling", "logit_scale"),
                ] {
                    if let Some(v) = flt(cfg, src) {
                        f!(dst, v);
                    }
                }
            }
            "granite" | "granitehybrid" | "granitemoe" | "hyperclovax" => {
                for (src, dst) in [
                    ("embedding_multiplier", "embedding_scale"),
                    ("attention_multiplier", "attention.scale"),
                    ("residual_multiplier", "residual_scale"),
                    ("logits_scaling", "logit_scale"),
                ] {
                    if let Some(v) = flt(cfg, src) {
                        f!(dst, v);
                    }
                }
            }
            _ => {}
        }
        if let Some(blocks) = cfg.get("block_configs").and_then(Value::as_array) {
            if blocks.len() == layers as usize {
                let mut heads_l = Vec::with_capacity(blocks.len());
                let mut kv_l = Vec::with_capacity(blocks.len());
                let mut ff_l = Vec::with_capacity(blocks.len());
                for b in blocks {
                    let h = num(b, "attention_heads").or_else(|| num(b, "num_attention_heads")).unwrap_or(heads);
                    let k = num(b, "kv_heads").or_else(|| num(b, "num_key_value_heads")).unwrap_or(kv_heads);
                    let f = num(b, "ffn_hidden_size").or_else(|| num(b, "intermediate_size")).unwrap_or(inter);
                    heads_l.push(h as u32);
                    kv_l.push(k as u32);
                    ff_l.push(f as u32);
                }
                set_meta(&mut meta, &format!("{arch}.attention.head_count"), Meta::U32s(heads_l));
                set_meta(&mut meta, &format!("{arch}.attention.head_count_kv"), Meta::U32s(kv_l));
                set_meta(&mut meta, &format!("{arch}.feed_forward_length"), Meta::U32s(ff_l));
            }
        }
        if let Some(list) = cfg.get("num_attention_heads_per_layer").and_then(Value::as_array) {
            let heads_l: Vec<u32> = list.iter().map(|v| v.as_u64().unwrap_or(heads) as u32).collect();
            if heads_l.len() == layers as usize {
                set_meta(&mut meta, &format!("{arch}.attention.head_count"), Meta::U32s(heads_l));
            }
        }
        let loop_loss_len = cfg
            .get("loop_loss_weights")
            .and_then(Value::as_array)
            .filter(|a| !a.is_empty())
            .map(|a| a.len() as u64 + 1);
        if let Some(nl) = loop_loss_len.or_else(|| num(cfg, "num_loops")) {
            meta.push((format!("{arch}.num_loops"), Meta::U32(nl as u32)));
        }
        if let Some(skip) = cfg.get("skip_loop_final_norm").and_then(Value::as_bool) {
            meta.push((format!("{arch}.skip_loop_final_norm"), Meta::Bool(skip)));
        }
        if let Some(bs) = num(cfg, "blocksparse_block_size") {
            meta.push((format!("{arch}.blocksparse_block_size"), Meta::U32(bs as u32)));
        }
        Ok(Self {
            arch: arch.to_owned(),
            family,
            meta,
            // Nemotron's LayerNorm1p computes layer_norm(x, weight + 1, bias)
            norm_add: if matches!(family, Family::Gemma | Family::Qwen3Next) || arch == "nemotron" {
                1.0
            } else {
                0.0
            },
            classic: None,
            kinds: if arch == "olmo_hybrid" {
                cfg.get("layer_types")
                    .and_then(Value::as_array)
                    .map(|a| {
                        a.iter()
                            .map(|v| {
                                if v.as_str() == Some("linear_attention") {
                                    b'L'
                                } else {
                                    b'A'
                                }
                            })
                            .collect()
                    })
                    .unwrap_or_default()
            } else {
                Vec::new()
            },
            linear: if family == Family::Qwen3Next || arch == "olmo_hybrid" {
                let get = |k: &str| num(cfg, k).filter(|&v| v > 0).map(|v| v as usize);
                Some(LinearDims {
                    k_heads: get("linear_num_key_heads").ok_or("missing linear_num_key_heads")?,
                    v_heads: get("linear_num_value_heads")
                        .ok_or("missing linear_num_value_heads")?,
                    k_dim: get("linear_key_head_dim").ok_or("missing linear_key_head_dim")?,
                    v_dim: get("linear_value_head_dim").ok_or("missing linear_value_head_dim")?,
                })
            } else {
                None
            },
            layers,
            moe,
            gated: !matches!(
                family,
                Family::Starcoder2 | Family::Neox | Family::Phi3 | Family::Glm
            ) && !matches!(arch, "arcee" | "jais2" | "nanochat" | "nemotron" | "apertus" | "phi" | "persimmon" | "ergo"),
            moe_layers: (0..layers)
                .map(|i| match raw.as_str() {
                    "deepseek_v2" | "deepseek_v3" | "kimi_k2" | "glm4_moe" | "dots1"
                    | "mistral4" | "g9v3" | "deepseek" | "bailing_moe" | "bailing_hybrid" => i >= num(cfg, "first_k_dense_replace").unwrap_or(0),
                    "hy_v3" | "exaone_moe" | "glm4_moe_lite" | "minicpm5_moe" | "deepseek_v32" | "glm_moe_dsa" | "mellum" | "laguna" | "mimo_v2_flash" => cfg
                        .get("mlp_layer_types")
                        .and_then(Value::as_array)
                        .and_then(|a| a.get(i as usize))
                        .and_then(Value::as_str)
                        .map_or(i >= num(cfg, "first_k_dense_replace").unwrap_or(u64::from(matches!(raw.as_str(), "laguna" | "mimo_v2_flash"))), |t| {
                            t == "sparse"
                        }),
                    "ergo" => cfg
                        .get("mlp_layer_types")
                        .and_then(Value::as_array)
                        .and_then(|a| a.get(i as usize))
                        .and_then(Value::as_str)
                        .map_or(i >= num(cfg, "num_dense_blocks").unwrap_or(1), |t| {
                            t == "sparse"
                        }),
                    "afmoe" => i >= num(cfg, "num_dense_layers").unwrap_or(1),
                    "k2_horizon" => !cfg
                        .get("mlp_only_layers")
                        .and_then(Value::as_array)
                        .is_some_and(|a| a.iter().any(|v| v.as_u64() == Some(i))),
                    "llama4_text" | "llama4" => {
                        match cfg.get("moe_layers").and_then(Value::as_array) {
                            Some(list) => list.iter().any(|v| v.as_u64() == Some(i)),
                            None => {
                                let step =
                                    num(cfg, "interleave_moe_layer_step").unwrap_or(1).max(1);
                                i % step == step - 1
                            }
                        }
                    }
                    "jamba" => crate::hybrid::jamba_expert_layer(cfg, i),
                    "ernie4_5_moe" => {
                        let interval = num(cfg, "moe_layer_interval").unwrap_or(1).max(1);
                        (i + 1) % interval == 0
                            && i >= num(cfg, "moe_layer_start_index").unwrap_or(0)
                            && i <= num(cfg, "moe_layer_end_index").unwrap_or(u64::MAX)
                    }
                    _ => true,
                })
                .collect(),
            q_lora: mla && num(cfg, "q_lora_rank").is_some_and(|r| r > 0),
            mixtral_names: matches!(raw.as_str(), "mixtral" | "minimax_m2" | "phimoe"),
            synthesized,
        })
    }

    fn map_moe(&self, layer: &str, suf: &str) -> Option<Mapped> {
        let (router, experts) = if self.mixtral_names {
            ("block_sparse_moe.gate.weight", "block_sparse_moe.experts.")
        } else {
            ("mlp.gate.weight", "mlp.experts.")
        };
        let plain = |name: &str| {
            Some(Mapped::Tensor {
                name: format!("blk.{layer}.{name}"),
                add: 0.0,
            })
        };
        if self.arch == "k2_horizon" {
            match suf {
                "mlp.gate.bias" => return plain("exp_probs_b.bias"),
                "mlp.shared_experts.gate_proj.weight" => return plain("ffn_gate_shexp.weight"),
                "mlp.shared_experts.up_proj.weight" => return plain("ffn_up_shexp.weight"),
                "mlp.shared_experts.down_proj.weight" => return plain("ffn_down_shexp.weight"),
                _ => {}
            }
        }
        if suf == router || matches!(suf, "mlp.gate.wg.weight" | "mlp.router.gate.weight" | "mlp.router.weight" | "moe.gate.weight") {
            return plain("ffn_gate_inp.weight");
        }
        // experts stored as two fused tensors (newer transformers layouts)
        let fused = |part: &str| {
            Some(Mapped::Fused {
                layer: layer.parse().unwrap_or(0),
                part: part.to_owned(),
            })
        };
        if self.arch == "ergo" {
            match suf {
                "mlp.gate.linear.weight" => return plain("ffn_gate_inp.weight"),
                "mlp.experts.up_proj" | "mlp.experts.up_proj.weight" => return fused("experts_up_t"),
                "mlp.experts.down_proj" | "mlp.experts.down_proj.weight" => return fused("experts_output_t"),
                "mlp.experts.post_expert_norm.weight" => return plain("ffn_post_exp_norm.weight"),
                "mlp.shared_experts.norm.weight" => return plain("ffn_shexp_norm.weight"),
                _ => {}
            }
        }
        // Step-3.5 Hub files: stacked experts `moe.{gate,up,down}_proj.weight` ([E, F, H], [E, F, H], [E, H, F]) and `share_expert.*`
        if self.arch == "laguna" {
            match suf {
                "moe.router_bias" => return plain("exp_probs_b.bias"),
                "moe.gate_proj.weight" => return fused("experts_gate"),
                "moe.up_proj.weight" => return fused("experts_up"),
                "moe.down_proj.weight" => return fused("experts_output"),
                "share_expert.gate_proj.weight" => return plain("ffn_gate_shexp.weight"),
                "share_expert.up_proj.weight" => return plain("ffn_up_shexp.weight"),
                "share_expert.down_proj.weight" => return plain("ffn_down_shexp.weight"),
                _ => {}
            }
        }
        match suf {
            "mlp.experts.gate_up_proj" => return fused("experts_input"),
            "mlp.experts.down_proj" => return fused("experts_output"),
            _ => {}
        }
        if suf == "mlp.experts.e_score_correction_bias" {
            return plain("exp_probs_b.bias");
        }
        if let Some(rest) = suf.strip_prefix(experts) {
            let (index, kind) = rest.split_once('.')?;
            let index = index.parse().ok()?;
            let kind = match kind {
                "w1.weight" | "gate_proj.weight" => "gate",
                "w3.weight" | "up_proj.weight" => "up",
                "w2.weight" | "down_proj.weight" => "down",
                _ => return None,
            };
            return Some(Mapped::Expert {
                name: format!("blk.{layer}.ffn_{kind}_exps.weight"),
                index,
            });
        }
        match suf {
            "mlp.shared_experts.gate_proj.weight" => plain("ffn_gate_shexp.weight"),
            "mlp.shared_experts.up_proj.weight" => plain("ffn_up_shexp.weight"),
            "mlp.shared_experts.down_proj.weight" => plain("ffn_down_shexp.weight"),
            "mlp.gate.e_score_correction_bias"
            | "mlp.gate.expert_bias"
            | "mlp.router.expert_bias"
            | "mlp.moe.router.expert_bias"
            | "mlp.expert_bias"
            | "mlp.e_score_correction_bias"
            | "mlp.experts.e_score_correction_bias"
            | "mlp.moe_statics.e_score_correction_bias"
            | "block_sparse_moe.e_score_correction_bias" => plain("exp_probs_b.bias"),
            "mlp.shared_mlp.gate_proj.weight" => plain("ffn_gate_shexp.weight"),
            "mlp.shared_mlp.up_proj.weight" => plain("ffn_up_shexp.weight"),
            "mlp.shared_mlp.down_proj.weight" => plain("ffn_down_shexp.weight"),
            "mlp.shared_expert.gate_proj.weight" => plain("ffn_gate_shexp.weight"),
            "mlp.shared_expert.up_proj.weight" => plain("ffn_up_shexp.weight"),
            "mlp.shared_expert.down_proj.weight" => plain("ffn_down_shexp.weight"),
            "mlp.shared_expert_gate.weight" => plain("ffn_gate_inp_shexp.weight"),
            _ => None,
        }
    }

    fn map_hybrid(&self, layer: &str, suf: &str) -> Option<Mapped> {
        let plain = |name: &str| {
            Some(Mapped::Tensor {
                name: format!("blk.{layer}.{name}"),
                add: 0.0,
            })
        };
        let fused = |part: &str| {
            Some(Mapped::Fused {
                layer: layer.parse().unwrap_or(0),
                part: part.to_owned(),
            })
        };
        match suf {
            "feed_forward.router.weight" => plain("ffn_gate_inp.weight"),
            "feed_forward.experts.gate_up_proj" => fused("experts_input_t"),
            "feed_forward.experts.down_proj" => fused("experts_output_t"),
            "feed_forward.shared_expert.gate_proj.weight" => plain("ffn_gate_shexp.weight"),
            "feed_forward.shared_expert.up_proj.weight" => plain("ffn_up_shexp.weight"),
            "feed_forward.shared_expert.down_proj.weight" => plain("ffn_down_shexp.weight"),
            "feed_forward.gate_proj.weight" => plain("ffn_gate.weight"),
            "feed_forward.up_proj.weight" => plain("ffn_up.weight"),
            "feed_forward.down_proj.weight" => plain("ffn_down.weight"),
            "feed_forward.gate_proj.bias" => plain("ffn_gate.bias"),
            "feed_forward.up_proj.bias" => plain("ffn_up.bias"),
            "feed_forward.down_proj.bias" => plain("ffn_down.bias"),
            "pre_ff_layernorm.weight" => plain("ffn_norm.weight"),
            "block_sparse_moe.router.layer.weight" => plain("ffn_gate_inp.weight"),
            "block_sparse_moe.router.weight" => plain("ffn_gate_inp.weight"),
            "block_sparse_moe.experts.gate_up_proj" => fused("experts_input"),
            "block_sparse_moe.experts.down_proj" => fused("experts_output"),
            "block_sparse_moe.input_linear.weight" => fused("experts_input"),
            "block_sparse_moe.output_linear.weight" => fused("experts_output"),
            "shared_mlp.input_linear.weight" => fused(if self.moe {
                "shared_input"
            } else {
                "dense_input"
            }),
            "shared_mlp.output_linear.weight" => plain(if self.moe {
                "ffn_down_shexp.weight"
            } else {
                "ffn_down.weight"
            }),
            "mamba.in_proj.weight" => plain("ssm_in.weight"),
            "mamba.in_proj.bias" => plain("ssm_in.bias"),
            "mamba.out_proj.bias" => plain("ssm_out.bias"),
            "mamba.conv1d.weight" => plain("ssm_conv1d.weight"),
            "mamba.conv1d.bias" => plain("ssm_conv1d.bias"),
            "mamba.dt_bias" => plain("ssm_dt.bias"),
            "mamba.D" => plain("ssm_d"),
            "mamba.norm.weight" => plain("ssm_norm.weight"),
            "mamba.out_proj.weight" => plain("ssm_out.weight"),
            "mamba.A_log" => fused("A_log"),
            _ => None,
        }
    }

    fn map_olmo_hybrid(&self, layer: &str, suf: &str, linear: bool) -> Option<Mapped> {
        let plain = |name: &str| {
            Some(Mapped::Tensor {
                name: format!("blk.{layer}.{name}"),
                add: 0.0,
            })
        };
        let fused = |part: &str| {
            Some(Mapped::Fused {
                layer: layer.parse().unwrap_or(0),
                part: part.to_owned(),
            })
        };
        match (linear, suf) {
            (true, "linear_attn.q_proj.weight") => fused("lin_q"),
            (true, "linear_attn.k_proj.weight") => fused("lin_k"),
            (true, "linear_attn.v_proj.weight") => fused("lin_v"),
            (true, "linear_attn.a_proj.weight") => plain("ssm_alpha.weight"),
            (true, "linear_attn.b_proj.weight") => plain("ssm_beta.weight"),
            (true, "linear_attn.g_proj.weight") => plain("attn_gate.weight"),
            (true, "linear_attn.o_proj.weight") => plain("ssm_out.weight"),
            (true, "linear_attn.conv1d.weight") => plain("ssm_conv1d.weight"),
            (true, "linear_attn.q_conv1d.weight") => fused("conv_q"),
            (true, "linear_attn.k_conv1d.weight") => fused("conv_k"),
            (true, "linear_attn.v_conv1d.weight") => fused("conv_v"),
            (true, "attention_layer_norm.weight") => plain("attn_norm.weight"),
            (true, "feedforward_layer_norm.weight") => plain("ffn_norm.weight"),
            // the hub names the norm applied after attention "feedforward_layer_norm"
            (false, "feedforward_layer_norm.weight") => plain("post_attention_norm.weight"),
            (true, "linear_attn.dt_bias") => plain("ssm_dt.bias"),
            (true, "linear_attn.o_norm.weight") => plain("ssm_norm.weight"),
            (true, "linear_attn.A_log") => fused("A_log"),
            (true, "post_attention_layernorm.weight") => plain("ffn_norm.weight"),
            (false, "post_attention_layernorm.weight") => plain("post_attention_norm.weight"),
            _ => None,
        }
    }

    fn map_linear(&self, layer: &str, suf: &str) -> Option<Mapped> {
        let plain = |name: &str, add: f32| {
            Some(Mapped::Tensor {
                name: format!("blk.{layer}.{name}"),
                add,
            })
        };
        let rest = suf.strip_prefix("linear_attn.")?;
        match rest {
            "in_proj_qkv.weight" => plain("attn_qkv.weight", 0.0),
            "in_proj_z.weight" => plain("attn_gate.weight", 0.0),
            "in_proj_b.weight" => plain("ssm_beta.weight", 0.0),
            "in_proj_a.weight" => plain("ssm_alpha.weight", 0.0),
            "conv1d.weight" => plain("ssm_conv1d.weight", 0.0),
            "dt_bias" => plain("ssm_dt.bias", 0.0),
            "norm.weight" => plain("ssm_norm.weight", 0.0),
            "out_proj.weight" => plain("ssm_out.weight", 0.0),
            "in_proj_qkvz.weight" | "in_proj_ba.weight" | "A_log" => Some(Mapped::Fused {
                layer: layer.parse().unwrap_or(0),
                part: rest.to_owned(),
            }),
            _ => None,
        }
    }

    fn map_gptoss(&self, layer: &str, suf: &str) -> Option<Mapped> {
        let plain = |name: &str| {
            Some(Mapped::Tensor {
                name: format!("blk.{layer}.{name}"),
                add: 0.0,
            })
        };
        match suf {
            "mlp.router.weight" => plain("ffn_gate_inp.weight"),
            "mlp.router.bias" => plain("ffn_gate_inp.bias"),
            "self_attn.sinks" => plain("attn_sinks.weight"),
            _ => suf.strip_prefix("mlp.experts.").map(|part| Mapped::Fused {
                layer: layer.parse().unwrap_or(0),
                part: part.to_owned(),
            }),
        }
    }

    /// Attention, MLP and expert mixers of Nemotron-H (the Mamba mixer shares `map_mamba`).
    fn map_nemotron(&self, layer: &str, suf: &str) -> Option<Mapped> {
        let plain = |name: &str| {
            Some(Mapped::Tensor {
                name: format!("blk.{layer}.{name}"),
                add: 0.0,
            })
        };
        let rest = suf.strip_prefix("mixer.")?;
        if let Some(expert) = rest.strip_prefix("experts.") {
            let (index, kind) = expert.split_once('.')?;
            let name = match kind {
                "up_proj.weight" => "ffn_up_exps.weight",
                "down_proj.weight" => "ffn_down_exps.weight",
                _ => return None,
            };
            return Some(Mapped::Expert {
                name: format!("blk.{layer}.{name}"),
                index: index.parse().ok()?,
            });
        }
        match rest {
            "q_proj.weight" => plain("attn_q.weight"),
            "k_proj.weight" => plain("attn_k.weight"),
            "v_proj.weight" => plain("attn_v.weight"),
            "o_proj.weight" => plain("attn_output.weight"),
            "up_proj.weight" => plain("ffn_up.weight"),
            "down_proj.weight" => plain("ffn_down.weight"),
            "gate.weight" => plain("ffn_gate_inp.weight"),
            "gate.e_score_correction_bias" => plain("exp_probs_b.bias"),
            "fc1_latent_proj.weight" => plain("ffn_latent_down.weight"),
            "fc2_latent_proj.weight" => plain("ffn_latent_up.weight"),
            "shared_experts.up_proj.weight" => plain("ffn_up_shexp.weight"),
            "shared_experts.down_proj.weight" => plain("ffn_down_shexp.weight"),
            _ => None,
        }
    }

    fn map_mamba(&self, n: &str) -> Result<Mapped, String> {
        let plain = |name: String| Ok(Mapped::Tensor { name, add: 0.0 });
        match n {
            "backbone.embeddings.weight"
            | "backbone.embedding.weight"
            | "model.embeddings.weight" => return plain("token_embd.weight".into()),
            "backbone.norm_f.weight" | "model.norm_f.weight" => {
                return plain("output_norm.weight".into())
            }
            "lm_head.weight" => return plain("output.weight".into()),
            _ => {}
        }
        let rest = n
            .strip_prefix("backbone.layers.")
            .or_else(|| n.strip_prefix("model.layers."))
            .ok_or_else(|| format!("unrecognized checkpoint tensor {n:?}"))?;
        let (i, suf) = rest
            .split_once('.')
            .ok_or_else(|| format!("malformed layer tensor name {n:?}"))?;
        if i.parse::<u64>().map_or(true, |i| i >= self.layers) {
            return Err(format!("tensor {n:?} refers to an invalid layer"));
        }
        if self.family == Family::Nemotron {
            if let Some(m) = self.map_nemotron(i, suf) {
                return Ok(m);
            }
        }
        let mapped = match suf {
            "norm.weight" => "attn_norm.weight",
            "mixer.in_proj.weight" => "ssm_in.weight",
            "mixer.conv1d.weight" => "ssm_conv1d.weight",
            "mixer.conv1d.bias" => "ssm_conv1d.bias",
            "mixer.dt_bias" => "ssm_dt.bias",
            "mixer.D" => "ssm_d",
            "mixer.x_proj.weight" => "ssm_x.weight",
            "mixer.dt_proj.weight" => "ssm_dt.weight",
            "mixer.dt_proj.bias" => "ssm_dt.bias",
            "mixer.norm.weight" => "ssm_norm.weight",
            "mixer.out_proj.weight" => "ssm_out.weight",
            "mixer.A_log" => {
                return Ok(Mapped::Fused {
                    layer: i.parse().unwrap_or(0),
                    part: "A_log".into(),
                })
            }
            _ => return Err(format!("unsupported forward-affecting layer tensor {n:?}")),
        };
        plain(format!("blk.{i}.{mapped}"))
    }

    /// Persimmon (`PersimmonForCausalLM`): a Llama-style block with LayerNorm instead of RMSNorm,
    /// a fused `query_key_value` projection with per-head `q_layernorm`/`k_layernorm` and a
    /// `relu2` (squared ReLU) feed-forward. Tensor names follow the GPT-NeoX/Llama mix used by the
    /// HF reference implementation.
    fn map_persimmon(&self, n: &str) -> Result<Mapped, String> {
        let plain = |name: String| Ok(Mapped::Tensor { name, add: 0.0 });
        match n {
            "model.embed_tokens.weight" => return plain("token_embd.weight".into()),
            "model.final_layernorm.weight" => return plain("output_norm.weight".into()),
            "model.final_layernorm.bias" => return plain("output_norm.bias".into()),
            "lm_head.weight" => return plain("output.weight".into()),
            _ => {}
        }
        let rest = n
            .strip_prefix("model.layers.")
            .ok_or_else(|| format!("unrecognized Persimmon tensor {n:?}"))?;
        let (i, suf) = rest
            .split_once('.')
            .ok_or_else(|| format!("malformed Persimmon tensor {n:?}"))?;
        let idx = i
            .parse::<u64>()
            .map_err(|_| format!("invalid Persimmon layer in {n:?}"))?;
        if idx >= self.layers {
            return Err(format!("Persimmon tensor {n:?} refers to out-of-range layer {idx}"));
        }
        let mapped = match suf {
            "input_layernorm.weight" => "attn_norm.weight",
            "input_layernorm.bias" => "attn_norm.bias",
            "post_attention_layernorm.weight" => "ffn_norm.weight",
            "post_attention_layernorm.bias" => "ffn_norm.bias",
            "self_attn.query_key_value.weight" => "attn_qkv.weight",
            "self_attn.query_key_value.bias" => "attn_qkv.bias",
            "self_attn.dense.weight" => "attn_output.weight",
            "self_attn.dense.bias" => "attn_output.bias",
            "self_attn.q_layernorm.weight" => "attn_q_norm.weight",
            "self_attn.q_layernorm.bias" => "attn_q_norm.bias",
            "self_attn.k_layernorm.weight" => "attn_k_norm.weight",
            "self_attn.k_layernorm.bias" => "attn_k_norm.bias",
            "mlp.dense_h_to_4h.weight" => "ffn_up.weight",
            "mlp.dense_h_to_4h.bias" => "ffn_up.bias",
            "mlp.dense_4h_to_h.weight" => "ffn_down.weight",
            "mlp.dense_4h_to_h.bias" => "ffn_down.bias",
            _ => return Err(format!("unrecognized Persimmon tensor {n:?}")),
        };
        plain(format!("blk.{idx}.{mapped}"))
    }

    fn map_neox(&self, n: &str) -> Result<Mapped, String> {
        let plain = |name: String| Ok(Mapped::Tensor { name, add: 0.0 });
        match n {
            "gpt_neox.embed_in.weight" => return plain("token_embd.weight".into()),
            "gpt_neox.final_layer_norm.weight" => return plain("output_norm.weight".into()),
            "gpt_neox.final_layer_norm.bias" => return plain("output_norm.bias".into()),
            "embed_out.weight" => return plain("output.weight".into()),
            _ => {}
        }
        let rest = n
            .strip_prefix("gpt_neox.layers.")
            .ok_or_else(|| format!("unrecognized checkpoint tensor {n:?}"))?;
        let (i, suf) = rest
            .split_once('.')
            .ok_or_else(|| format!("malformed layer tensor name {n:?}"))?;
        let idx = i
            .parse::<u64>()
            .map_err(|_| format!("invalid layer index in tensor {n:?}"))?;
        if idx >= self.layers {
            return Err(format!("tensor {n:?} refers to out-of-range layer {idx}"));
        }
        let mapped = match suf {
            "input_layernorm.weight" => "attn_norm.weight",
            "input_layernorm.bias" => "attn_norm.bias",
            "post_attention_layernorm.weight" => "ffn_norm.weight",
            "post_attention_layernorm.bias" => "ffn_norm.bias",
            "attention.query_key_value.weight" => "attn_qkv.weight",
            "attention.query_key_value.bias" => "attn_qkv.bias",
            "attention.dense.weight" => "attn_output.weight",
            "attention.dense.bias" => "attn_output.bias",
            "mlp.dense_h_to_4h.weight" => "ffn_up.weight",
            "mlp.dense_h_to_4h.bias" => "ffn_up.bias",
            "mlp.dense_4h_to_h.weight" => "ffn_down.weight",
            "mlp.dense_4h_to_h.bias" => "ffn_down.bias",
            "attention.rotary_emb.inv_freq" | "attention.bias" | "attention.masked_bias" => {
                return Ok(Mapped::Skip)
            }
            _ => return Err(format!("unsupported forward-affecting layer tensor {n:?}")),
        };
        plain(format!("blk.{i}.{mapped}"))
    }

    fn map_mtp(&self, rest: &str) -> Result<Mapped, String> {
        let (idx, suf) = if let Some(stripped) = rest.strip_prefix("layers.") {
            let (i, s) = stripped
                .split_once('.')
                .ok_or_else(|| format!("malformed mtp layer tensor {rest:?}"))?;
            (
                i.parse::<u64>()
                    .map_err(|_| format!("invalid mtp layer index {i:?}"))?,
                s,
            )
        } else if let Some((i, s)) = rest.split_once('.') {
            if let Ok(parsed) = i.parse::<u64>() {
                (parsed, s)
            } else {
                (0, rest)
            }
        } else {
            (0, rest)
        };
        let suf = suf.strip_prefix("mtp_block.").or_else(|| suf.strip_prefix("transformer_block.")).unwrap_or(suf);
        if self.layers > 0 && (suf.starts_with("self_attn.") || suf.starts_with("mlp.") || suf.starts_with("input_layernorm.") || suf.starts_with("post_attention_layernorm.")) {
            let mapped = self.map(&format!("model.layers.0.{suf}"))?;
            let rename = |name: String| -> Result<String, String> {
                let suffix = name.strip_prefix("blk.0.").ok_or("invalid MTP transformer mapping")?;
                Ok(format!("blk.{idx}.nextn.{suffix}"))
            };
            return match mapped {
                Mapped::Tensor { name, add } => Ok(Mapped::Tensor { name: rename(name)?, add }),
                Mapped::Expert { name, index } => Ok(Mapped::Expert { name: rename(name)?, index }),
                Mapped::Skip => Ok(Mapped::Skip),
                _ => Err(format!("unsupported fused/transposed MTP tensor {rest}")),
            };
        }
        let target = match suf {
            "eh_proj.weight" | "fc.weight" | "nextn.eh_proj.weight" => "eh_proj.weight",
            "enorm.weight" | "pre_fc_norm_embedding.weight" | "nextn.enorm.weight" => "enorm.weight",
            "hnorm.weight" | "pre_fc_norm_hidden.weight" | "nextn.hnorm.weight" => "hnorm.weight",
            "shared_head_norm.weight" | "shared_head.norm.weight" | "post_norm.weight" | "norm.weight" | "nextn.shared_head_norm.weight" => "shared_head_norm.weight",
            "shared_head_head.weight" | "shared_head.head.weight" | "head.weight" | "nextn.shared_head_head.weight" => "shared_head_head.weight",
            "embed_tokens.weight" | "nextn.embed_tokens.weight" => "embed_tokens.weight",
            other => {
                if let Some(s) = other.strip_prefix("nextn.") {
                    s
                } else {
                    other
                }
            }
        };
        // The block's RMS norms are the trunk norm family: where the trunk stores `1 + w`
        // (Qwen3Next/Gemma), enorm/hnorm/shared_head_norm must carry the same offset, or the
        // block reads centred-around-zero multipliers and never accepts a draft.
        let add = if matches!(target, "enorm.weight" | "hnorm.weight" | "shared_head_norm.weight") {
            self.norm_add
        } else {
            0.0
        };
        Ok(Mapped::Tensor {
            name: format!("blk.{idx}.nextn.{target}"),
            add,
        })
    }

    /// Map a Hugging Face tensor name to its GGUF name.
    /// InternLM2 names: `wqkv` is one fused tensor (rows grouped per KV head as
    /// `[q .. q, k, v]`, reordered by `row_permutation`), the MLP is `w1` (gate), `w3` (up), `w2` (down).
    fn map_internlm2(&self, n: &str) -> Result<Mapped, String> {
        let plain = |name: String| Mapped::Tensor { name, add: 0.0 };
        match n {
            "model.tok_embeddings.weight" => return Ok(plain("token_embd.weight".into())),
            "model.norm.weight" => return Ok(plain("output_norm.weight".into())),
            "output.weight" => return Ok(plain("output.weight".into())),
            _ => {}
        }
        let rest = n
            .strip_prefix("model.layers.")
            .ok_or_else(|| format!("unrecognized InternLM2 tensor {n:?}"))?;
        let (i, suf) = rest
            .split_once('.')
            .ok_or_else(|| format!("malformed layer tensor name {n:?}"))?;
        let mapped = match suf {
            "attention.wqkv.weight" => "attn_qkv.weight",
            "attention.wqkv.bias" => "attn_qkv.bias",
            "attention.wo.weight" => "attn_output.weight",
            "attention.wo.bias" => "attn_output.bias",
            "attention_norm.weight" => "attn_norm.weight",
            "ffn_norm.weight" => "ffn_norm.weight",
            "feed_forward.w1.weight" => "ffn_gate.weight",
            "feed_forward.w3.weight" => "ffn_up.weight",
            "feed_forward.w2.weight" => "ffn_down.weight",
            "attention.rotary_emb.inv_freq" => return Ok(Mapped::Skip),
            _ => return Err(format!("unrecognized InternLM2 tensor {n:?}")),
        };
        Ok(plain(format!("blk.{i}.{mapped}")))
    }

    pub(crate) fn map(&self, n: &str) -> Result<Mapped, String> {
        let norm = |name: &str| Mapped::Tensor {
            name: name.to_owned(),
            add: self.norm_add,
        };
        let plain = |name: &str| Mapped::Tensor {
            name: name.to_owned(),
            add: 0.0,
        };
        // multimodal / omni checkpoints nest the language model; vision, audio and speech towers are not imported
        let renamed;
        let n = if let Some(rest) = n.strip_prefix("model.language_model.") {
            renamed = format!("model.{rest}");
            renamed.as_str()
        } else if let Some(rest) = n.strip_prefix("language_model.") {
            renamed = if rest.starts_with("model.") || rest.starts_with("lm_head.") {
                rest.to_owned()
            } else {
                format!("model.{rest}")
            };
            renamed.as_str()
        } else if let Some(rest) = n.strip_prefix("thinker.") {
            renamed = if rest.starts_with("model.")
                || rest.starts_with("lm_head.")
                || rest.starts_with("visual.")
                || rest.starts_with("audio_tower.")
                || rest.starts_with("multi_modal_projector.")
            {
                rest.to_owned()
            } else {
                format!("model.{rest}")
            };
            renamed.as_str()
        } else {
            n
        };
        if n.starts_with("model.visual.")
            || n.starts_with("visual.")
            || n.starts_with("vision_tower.")
            || n.starts_with("model.vision_tower.")
            || n.starts_with("multi_modal_projector.")
            || n.starts_with("model.multi_modal_projector.")
            || n.starts_with("linear_proj.")
            || n.starts_with("model.linear_proj.")
            || n.starts_with("model.vision_")
            || n.starts_with("vision_model.")
            || n.starts_with("vit_large_projector.")
            || n.starts_with("model.vit_large_projector.")
            || n.starts_with("model.vit_downsampler.")
            || n.starts_with("vit_downsampler.")
            || n.starts_with("model.vit_downsampler2.")
            || n.starts_with("vit_downsampler2.")
            || n.starts_with("audio_tower.")
            || n.starts_with("model.audio_tower.")
            || n.starts_with("talker.")
            || n.starts_with("token2wav.")
        {
            return Ok(Mapped::Skip);
        }
        if crate::dspine::is_dspine_arch(&self.arch) {
            return crate::dspine::map(n);
        }
        if self.arch == "deepseek4" {
            return crate::deepseek4::map(self, n);
        }
        if self.arch == "longcat-flash" {
            return crate::longcat::map(self, n);
        }
        if self.arch == "inkling" {
            return crate::inkling::map(self, n);
        }
        if self.arch == "minimax3" {
            return crate::minimax3::map(self, n);
        }
        if self.arch == "nemochonk" {
            return crate::nemochonk::map(self, n);
        }
        if self.arch == "qwen3next" && crate::qwen4_exp::is_plan(self) {
            if let Some(m) = crate::qwen4_exp::map(n) {
                return Ok(m);
            }
        }
        let ling_renamed;
        let n = if matches!(self.arch.as_str(), "kimi-linear" | "bailingmoe3") {
            if let Some(m) = crate::kimi_linear::map_global(n) {
                return Ok(m);
            }
            match crate::kimi_linear::normalize(n) {
                Some(r) => {
                    ling_renamed = r;
                    ling_renamed.as_str()
                }
                None => n,
            }
        } else {
            n
        };
        let hy_renamed;
        let n = if self.arch == "hy4" {
            if let Some(m) = crate::hy4::map_hc(n) {
                return Ok(m);
            }
            match crate::hy4::rename(n) {
                Some(r) => {
                    hy_renamed = r;
                    hy_renamed.as_str()
                }
                None => n,
            }
        } else {
            n
        };
        if self.arch == "gemma4" {
            return crate::gemma::map(self, n);
        }
        if matches!(self.arch.as_str(), "nemotron_labs_diffusion" | "diffusion-gemma" | "diffusion_gemma") {
            return crate::diffusion_lm::map(self, n);
        }
        if self.arch == "gemma3n" {
            return crate::gemma3n::map(self, n);
        }
        if let Some(rest) = n.strip_prefix("mtp.") {
            return self.map_mtp(rest);
        }
        // MiMo keeps its NextN/MTP prediction block on a `model.mtp_layers.N.` module
        // (a separate multi-token head). It is unused by the main single-token
        // forward pass, so these tensors are dropped.
        if n.starts_with("model.mtp_layers.") {
            return Ok(Mapped::Skip);
        }
        if self.arch == "dbrx" {
            let global = match n {
                "transformer.wte.weight" => Some("token_embd.weight"),
                "transformer.norm_f.weight" => Some("output_norm.weight"),
                "lm_head.weight" => Some("output.weight"),
                _ => None,
            };
            if let Some(name) = global {
                return Ok(plain(name));
            }
            if let Some(rest) = n.strip_prefix("transformer.blocks.") {
                let (i, suffix) = rest
                    .split_once('.')
                    .ok_or_else(|| format!("malformed DBRX tensor {n}"))?;
                let layer: u64 = i
                    .parse()
                    .map_err(|_| format!("invalid DBRX layer in {n}"))?;
                if layer >= self.layers {
                    return Err(format!("DBRX layer out of range: {n}"));
                }
                let name = match suffix {
                    "norm_attn_norm.norm_1.weight" => "attn_norm.weight",
                    "norm_attn_norm.norm_2.weight" => "ffn_norm.weight",
                    "norm_attn_norm.attn.Wqkv.weight" => "attn_qkv.weight",
                    "norm_attn_norm.attn.out_proj.weight" => "attn_output.weight",
                    "ffn.router.layer.weight" => "ffn_gate_inp.weight",
                    "ffn.experts.mlp.w1" => "ffn_gate_exps.weight",
                    "ffn.experts.mlp.v1" => "ffn_up_exps.weight",
                    "ffn.experts.mlp.w2" => {
                        return Ok(Mapped::Fused {
                            layer,
                            part: "experts_output_t".into(),
                        })
                    }
                    _ => return Err(format!("unrecognized DBRX tensor {n}")),
                };
                return Ok(plain(&format!("blk.{layer}.{name}")));
            }
            return Err(format!("unrecognized DBRX tensor {n}"));
        }
        if self.family == Family::Classic {
            return crate::classic::map(self, n);
        }
        if self.arch == "zamba2" {
            return crate::zamba2::map(self, n);
        }
        if self.arch == "internlm2" {
            return self.map_internlm2(n);
        }
        if self.arch == "persimmon" {
            return self.map_persimmon(n);
        }
        if self.family == Family::Neox {
            return self.map_neox(n);
        }
        if matches!(self.arch.as_str(), "rwkv6" | "rwkv7") {
            return self.map_rwkv(n);
        }
        if self.arch == "rwkv6qwen2" {
            return self.map_rwkv6qwen2(n);
        }
        if matches!(self.family, Family::Mamba | Family::Nemotron) {
            return self.map_mamba(n);
        }
        if self.arch == "xlstm" {
            return crate::xlstm::map_any(n).ok_or_else(|| format!("unexpected xLSTM tensor {n:?}"));
        }
        if self.arch == "zaya" {
            if let Some(m) = crate::zaya::map_global(n) {
                return Ok(m);
            }
        }
        match n {
            "model.embedding_norm.weight" if matches!(self.arch.as_str(), "lfm2" | "lfm2moe") => {
                return Ok(plain("output_norm.weight"))
            }
            // nanochat scalars of the newer checkpoints: per-layer residual scales, the smear
            // gate and the backout scalar (bare names in the GPT-2 layout, `model.`-prefixed
            // in the transformers layout)
            "resid_lambdas" | "model.resid_lambdas" if self.arch == "nanochat" => {
                return Ok(plain("resid_lambdas.weight"))
            }
            "x0_lambdas" | "model.x0_lambdas" if self.arch == "nanochat" => {
                return Ok(plain("x0_lambdas.weight"))
            }
            "smear_gate.weight" | "model.smear_gate.weight" if self.arch == "nanochat" => {
                return Ok(plain("smear_gate.weight"))
            }
            "smear_lambda" | "model.smear_lambda" if self.arch == "nanochat" => {
                return Ok(plain("smear_lambda.weight"))
            }
            "backout_lambda" | "model.backout_lambda" if self.arch == "nanochat" => {
                return Ok(plain("backout_lambda.weight"))
            }
            "model.final_norm.weight" if self.arch == "recurrent_gemma" => return Ok(norm("output_norm.weight")),
            "model.embed_tokens.weight"
            | "model.word_embed.weight"
            | "model.word_embeddings.weight"
            | "transformer.wte.weight"
            | "transformer.embedding.word_embeddings.weight" => return Ok(plain("token_embd.weight")),
            "model.norm.weight" if self.arch == "muse-glimmer" => return Ok(plain("output_norm.weight")),
            "model.norm.weight"
            | "transformer.ln_f.weight"
            | "transformer.final_layernorm.weight"
            | "transformer.encoder.final_layernorm.weight" => return Ok(norm("output_norm.weight")),
            "model.norm.bias"
            | "transformer.ln_f.bias"
            | "transformer.encoder.final_layernorm.bias" => return Ok(plain("output_norm.bias")),
            "model.final_layernorm.weight" => return Ok(plain("output_norm.weight")),
            "model.final_layernorm.bias" => return Ok(plain("output_norm.bias")),
            "lm_head.bias" => return Ok(plain("output.bias")),
            "lm_head.weight" | "transformer.output_layer.weight" => return Ok(plain("output.weight")),
            "transformer.rotary_pos_emb.inv_freq" => return Ok(Mapped::Skip),
            _ => {}
        }
        // nanochat value embeddings: one embedding table per layer with a gated value
        // residual, named by layer index at the top level
        if self.arch == "nanochat" {
            if let Some(rest) = n
                .strip_prefix("value_embeds.")
                .or_else(|| n.strip_prefix("model.value_embeds."))
            {
                if let Some(index) = rest.strip_suffix(".weight").and_then(|i| i.parse::<u64>().ok()) {
                    return Ok(plain(&format!("value_embeds.{index}.weight")));
                }
                return Err(format!("malformed nanochat value embedding tensor {n:?}"));
            }
        }
        let layer_rest = n.strip_prefix("model.layers.")
            .or_else(|| n.strip_prefix("transformer.layers."))
            .or_else(|| n.strip_prefix("transformer.encoder.layers."))
            .or_else(|| n.strip_prefix("transformer.h."));
        if let Some(rest) = layer_rest {
            let (i, suf) = rest
                .split_once('.')
                .ok_or_else(|| format!("malformed layer tensor name {n:?}"))?;
            let idx = i
                .parse::<u64>()
                .map_err(|_| format!("invalid layer index in tensor {n:?}"))?;
            if let Some(tensor) = suf.strip_prefix("self_attn.indexer.") {
                // DeepSeek sparse attention indexer (DeepSeek-V3.2, GLM-5). The appended NextN block keeps no indexer: it attends densely.
                let name = match tensor {
                    "wq_b.weight" => "attn_q_b.weight",
                    "wk.weight" => "attn_k.weight",
                    "k_norm.weight" => "k_norm.weight",
                    "k_norm.bias" => "k_norm.bias",
                    "weights_proj.weight" => "proj.weight",
                    "index_kpool_compress_ape" => "pool_ape.weight",
                    "index_kpool_compress_gate" => "pool_gate.weight",
                    _ => return Ok(Mapped::Skip),
                };
                if idx >= self.layers {
                    return Ok(Mapped::Skip);
                }
                return Ok(Mapped::Tensor { name: format!("blk.{idx}.indexer.{name}"), add: 0.0 });
            }
            if idx >= self.layers && self.arch == "laguna" {
                // the multi-token-prediction blocks of Step-3.5 are not imported
                return Ok(Mapped::Skip);
            }
            if idx >= self.layers {
                let mtp_idx = idx - self.layers;
                return self.map_mtp(&format!("{mtp_idx}.{suf}"));
            }
            if self.arch == "jetmoe" {
                return crate::jetmoe::map(idx, suf).ok_or_else(|| format!("unexpected JetMoE tensor {n:?}"));
            }
            if let Some(m) = crate::axk2::map(idx, suf) {
                return Ok(m);
            }
            if self.arch == "step3" {
                return crate::step3::map(idx, suf).ok_or_else(|| format!("unexpected Step-3 tensor {n:?}"));
            }
            if self.arch == "zaya" {
                return crate::zaya::map(idx, suf).ok_or_else(|| format!("unexpected ZAYA tensor {n:?}"));
            }
            if self.arch == "doge" {
                if let Some(m) = crate::doge::map(idx, suf) {
                    return Ok(m);
                }
            }
            if self.arch == "diffllama" {
                if let Some(m) = crate::diffllama::map(idx, suf) {
                    return Ok(m);
                }
            }
            if self.arch == "recurrent_gemma" {
                return crate::recurrent_gemma::map(idx, suf, self.norm_add).ok_or_else(|| format!("unexpected RecurrentGemma tensor {n:?}"));
            }
            if matches!(self.arch.as_str(), "lfm2" | "lfm2moe") {
                match suf {
                    "feed_forward.experts.gate_up_proj" | "feed_forward.experts.down_proj"
                        if self.arch == "lfm2moe" =>
                    {
                        return Ok(Mapped::Fused {
                            layer: idx,
                            part: if suf.ends_with("gate_up_proj") {
                                "experts_input"
                            } else {
                                "experts_output"
                            }
                            .into(),
                        });
                    }
                    _ => {}
                }
                // Checkpoints saved by transformers (and the hub files) keep one tensor per expert:
                // feed_forward.experts.<n>.w1 (gate), w3 (up), w2 (down).
                if self.arch == "lfm2moe" {
                    if let Some(rest) = suf.strip_prefix("feed_forward.experts.") {
                        if let Some((index, kind)) = rest.split_once('.') {
                            if let Ok(index) = index.parse::<usize>() {
                                let kind = match kind {
                                    "w1.weight" => "gate",
                                    "w3.weight" => "up",
                                    "w2.weight" => "down",
                                    _ => "",
                                };
                                if !kind.is_empty() {
                                    return Ok(Mapped::Expert {
                                        name: format!("blk.{i}.ffn_{kind}_exps.weight"),
                                        index,
                                    });
                                }
                            }
                        }
                    }
                }
                let name = match suf {
                    "feed_forward.gate.weight" if self.arch == "lfm2moe" => "ffn_gate_inp.weight",
                    "feed_forward.expert_bias" if self.arch == "lfm2moe" => "exp_probs_b.bias",
                    "operator_norm.weight" => "attn_norm.weight",
                    "post_operator_norm.weight" => "post_attention_norm.weight",
                    "ffn_norm.weight" => "ffn_norm.weight",
                    "post_ffn_norm.weight" => "post_ffw_norm.weight",
                    "self_attn.q_layernorm.weight" => "attn_q_norm.weight",
                    "self_attn.k_layernorm.weight" => "attn_k_norm.weight",
                    "self_attn.gate_proj.weight" => "attn_gate.weight",
                    "self_attn.out_proj.weight" => "attn_output.weight",
                    "conv.in_proj.weight" => "shortconv_in.weight",
                    "conv.in_proj.bias" => "shortconv_in.bias",
                    "conv.out_proj.weight" => "shortconv_out.weight",
                    "conv.out_proj.bias" => "shortconv_out.bias",
                    "conv.conv.weight" => "shortconv_conv.weight",
                    "conv.conv.bias" => "shortconv_conv.bias",
                    "feed_forward.w1.weight" => "ffn_gate.weight",
                    "feed_forward.w3.weight" => "ffn_up.weight",
                    "feed_forward.w2.weight" => "ffn_down.weight",
                    _ => "",
                };
                if !name.is_empty() {
                    return Ok(plain(&format!("blk.{i}.{name}")));
                }
            }
            if self.arch == "jamba" {
                if let Some(m) = crate::hybrid::map_jamba(i, suf) {
                    return Ok(m);
                }
            }
            if matches!(self.arch.as_str(), "kimi-linear" | "bailingmoe3") {
                if let Some(m) = crate::kimi_linear::map(i, suf, self.kinds.get(idx as usize) == Some(&b'K'), self.arch == "bailingmoe3") {
                    return Ok(m);
                }
            }
            let sandwich = matches!(self.family, Family::Gemma) && self.arch != "gemma" && self.arch != "vaultgemma";
            let post_norm_family = sandwich || self.family == Family::Olmo2 || matches!(self.arch.as_str(), "afmoe" | "ergo");
            if matches!(
                self.arch.as_str(),
                "granitehybrid" | "bamba" | "llama4" | "granitemoe" | "falcon-h1" | "jamba"
            ) {
                if let Some(m) = self.map_hybrid(i, suf) {
                    return Ok(m);
                }
            }
            if self.arch == "olmo_hybrid" {
                let linear = self.kinds.get(idx as usize) == Some(&b'L');
                if let Some(m) = self.map_olmo_hybrid(i, suf, linear) {
                    return Ok(m);
                }
            }
            if self.family == Family::Qwen3Next {
                if let Some(m) = self.map_linear(i, suf) {
                    return Ok(m);
                }
            }
            if let Some(param) = suf.strip_prefix("mlp.act_fn.") {
                // xIELU parameters are folded into one tensor per layer
                return Ok(Mapped::Fused {
                    layer: idx,
                    part: format!("xielu.{param}"),
                });
            }
            if self.family == Family::GptOss {
                if let Some(m) = self.map_gptoss(i, suf) {
                    return Ok(m);
                }
            }
            if self.arch == "k2_horizon" {
                match suf {
                    "self_attn.v_router.weight" => return Ok(plain(&format!("blk.{i}.attn_v_gate.weight"))),
                    "self_attn.v_router.bias" => return Ok(plain(&format!("blk.{i}.attn_v_gate.bias"))),
                    _ => {
                        if let Some(rest) = suf.strip_prefix("self_attn.v_experts.") {
                            if let Some(index) = rest.strip_suffix(".weight").and_then(|r| r.parse().ok()) {
                                return Ok(Mapped::Expert {
                                    name: format!("blk.{i}.attn_v_exps.weight"),
                                    index,
                                });
                            }
                        }
                    }
                }
            }
            if self.moe {
                if let Some(m) = self.map_moe(i, suf) {
                    return Ok(m);
                }
            }
            let mapped = match suf {
                "input_layernorm.weight" => Some(("attn_norm.weight", true)),
                "post_attention_layernorm.weight" if post_norm_family => {
                    Some(("post_attention_norm.weight", true))
                }
                "post_attention_layernorm.weight" => Some(("ffn_norm.weight", true)),
                "pre_feedforward_layernorm.weight" => Some(("ffn_norm.weight", true)),
                "post_feedforward_layernorm.weight" => Some(("post_ffw_norm.weight", true)),
                "self_attn.W_pack.weight" => Some(("attn_qkv.weight", false)),
                "self_attn.conv_k" => Some(("attn_conv_k.weight", false)),
                "self_attn.conv_v" => Some(("attn_conv_v.weight", false)),
                "self_attn.W_pack.bias" => Some(("attn_qkv.bias", false)),
                "attn.c_attn.weight" => Some(("attn_qkv.weight", false)),
                "attn.c_attn.bias" => Some(("attn_qkv.bias", false)),
                // the released nanochat checkpoints (Karpathy's GPT-2-style layout) name the
                // separate query/key/value projections c_q/c_k/c_v
                "attn.ve_gate.weight" => Some(("attn_ve_gate.weight", false)),
                "attn.c_q.weight" => Some(("attn_q.weight", false)),
                "attn.c_k.weight" => Some(("attn_k.weight", false)),
                "attn.c_v.weight" => Some(("attn_v.weight", false)),
                "attn.c_q.bias" => Some(("attn_q.bias", false)),
                "attn.c_k.bias" => Some(("attn_k.bias", false)),
                "attn.c_v.bias" => Some(("attn_v.bias", false)),
                "attn.c_proj.weight" => Some(("attn_output.weight", false)),
                "attn.c_proj.bias" => Some(("attn_output.bias", false)),
                "ln_1.weight" => Some(("attn_norm.weight", true)),
                "ln_1.bias" => Some(("attn_norm.bias", false)),
                "ln_2.weight" => Some(("ffn_norm.weight", true)),
                "ln_2.bias" => Some(("ffn_norm.bias", false)),
                "attn.attention.q_proj.weight" | "attn.q_proj.weight" => Some(("attn_q.weight", false)),
                "attn.attention.k_proj.weight" | "attn.k_proj.weight" => Some(("attn_k.weight", false)),
                "attn.attention.v_proj.weight" | "attn.v_proj.weight" => Some(("attn_v.weight", false)),
                "attn.attention.out_proj.weight" | "attn.out_proj.weight" => Some(("attn_output.weight", false)),
                "mlp.c_fc_0.weight" => Some(("ffn_gate.weight", false)),
                "mlp.c_fc_1.weight" => Some(("ffn_up.weight", false)),
                "attn.attention.q_proj.bias" | "attn.q_proj.bias" => Some(("attn_q.bias", false)),
                "attn.attention.k_proj.bias" | "attn.k_proj.bias" => Some(("attn_k.bias", false)),
                "attn.attention.v_proj.bias" | "attn.v_proj.bias" => Some(("attn_v.bias", false)),
                "attn.attention.out_proj.bias" | "attn.out_proj.bias" => Some(("attn_output.bias", false)),
                "mlp.c_fc_0.bias" => Some(("ffn_gate.bias", false)),
                "mlp.c_fc_1.bias" => Some(("ffn_up.bias", false)),
                "mlp.w1.weight" => Some(("ffn_up.weight", false)),
                "mlp.w1.bias" => Some(("ffn_up.bias", false)),
                "mlp.w2.weight" => Some(("ffn_gate.weight", false)),
                "mlp.w2.bias" => Some(("ffn_gate.bias", false)),
                "attention.query_key_value.weight" | "self_attention.query_key_value.weight" => Some(("attn_qkv.weight", false)),
                "attention.query_key_value.bias" | "self_attention.query_key_value.bias" => Some(("attn_qkv.bias", false)),
                "attention.dense.weight" | "self_attention.dense.weight" => Some(("attn_output.weight", false)),
                "attention.dense.bias" | "self_attention.dense.bias" => Some(("attn_output.bias", false)),
                "mlp.dense_h_to_4h.weight" => Some(("ffn_up.weight", false)),
                "mlp.dense_4h_to_h.weight" => Some(("ffn_down.weight", false)),
                "self_attn.q_proj.weight" => Some(("attn_q.weight", false)),
                "self_attn.k_proj.weight" => Some(("attn_k.weight", false)),
                "self_attn.v_proj.weight" => Some(("attn_v.weight", false)),
                "self_attn.o_proj.weight" => Some(("attn_output.weight", false)),
                "self_attn.qkv_proj.weight" => Some(("attn_qkv.weight", false)),
                "input_layernorm.bias" => Some(("attn_norm.bias", false)),
                "post_attention_layernorm.bias" => Some(("ffn_norm.bias", false)),
                "mlp.c_fc.weight" => Some(("ffn_up.weight", false)),
                "mlp.c_fc.bias" => Some(("ffn_up.bias", false)),
                "mlp.c_proj.weight" => Some(("ffn_down.weight", false)),
                "mlp.c_proj.bias" => Some(("ffn_down.bias", false)),
                "self_attn.query_layernorm.weight" | "attention.query_layernorm.weight" => {
                    Some(("attn_q_norm.weight", false))
                }
                "self_attn.key_layernorm.weight" | "attention.key_layernorm.weight" => {
                    Some(("attn_k_norm.weight", false))
                }
                "post_self_attn_layernorm.weight" | "post_attn_norm.weight" => {
                    Some(("post_attention_norm.weight", true))
                }
                "pre_mlp_layernorm.weight" => Some(("ffn_norm.weight", false)),
                "attention_layernorm.weight" => Some(("attn_norm.weight", true)),
                "feedforward_layernorm.weight" => Some(("ffn_norm.weight", true)),
                "post_mlp_layernorm.weight" if self.arch == "afmoe" => {
                    Some(("post_ffw_norm.weight", false))
                }
                "post_ffn_norm.weight" => Some(("post_ffw_norm.weight", true)),
                "attention_residual_gate.weight" => Some(("attn_res_gate.weight", false)),
                "feedforward_residual_gate.weight" => Some(("ffn_res_gate.weight", false)),
                "self_attn.attn_sub_norm.weight" => Some(("attn_sub_norm.weight", false)),
                "mlp.ffn_sub_norm.weight" => Some(("ffn_sub_norm.weight", false)),
                // 1bitLLM original checkpoints name the sub-norms after the modules
                "self_attn.inner_attn_ln.weight" => Some(("attn_sub_norm.weight", false)),
                "mlp.ffn_layernorm.weight" => Some(("ffn_sub_norm.weight", false)),
                "self_attn.gate_proj.weight" | "self_attn.g_proj.weight" => Some(("attn_gate.weight", false)),
                "self_attn.sinks" | "self_attn.attention_sink_bias" => Some(("attn_sinks.weight", false)),
                "post_norm1.weight" => Some(("post_attention_norm.weight", false)),
                "post_norm2.weight" => Some(("post_ffw_norm.weight", false)),
                "mlp.fc1.weight" => Some(("ffn_up.weight", false)),
                "mlp.fc2.weight" => Some(("ffn_down.weight", false)),
                "post_mlp_layernorm.weight" => Some(("post_ffw_norm.weight", false)),
                "self_attn.q_a_proj.weight" => Some(("attn_q_a.weight", false)),
                "self_attn.q_a_layernorm.weight" => Some(("attn_q_a_norm.weight", false)),
                "self_attn.q_b_proj.weight" => Some(("attn_q_b.weight", false)),
                "self_attn.kv_a_proj_with_mqa.weight" => Some(("attn_kv_a_mqa.weight", false)),
                "self_attn.kv_a_layernorm.weight" => Some(("attn_kv_a_norm.weight", false)),
                "self_attn.kv_b_proj.weight" => Some(("attn_kv_b.weight", false)),
                "mlp.gate_up_proj.weight" => Some(("ffn_up.weight", false)),
                "self_attn.q_norm.weight" => Some(("attn_q_norm.weight", true)),
                "self_attn.k_norm.weight" => Some(("attn_k_norm.weight", true)),
                "mlp.gate_proj.weight" => Some(("ffn_gate.weight", false)),
                "mlp.up_proj.weight" => Some(("ffn_up.weight", false)),
                "mlp.down_proj.weight" => Some(("ffn_down.weight", false)),
                "self_attn.q_proj.bias" => Some(("attn_q.bias", false)),
                "self_attn.k_proj.bias" => Some(("attn_k.bias", false)),
                "self_attn.v_proj.bias" => Some(("attn_v.bias", false)),
                "self_attn.o_proj.bias" => Some(("attn_output.bias", false)),
                "self_attn.dense.weight" => Some(("attn_output.weight", false)),
                "self_attn.dense.bias" => Some(("attn_output.bias", false)),
                "mlp.fc1.bias" => Some(("ffn_up.bias", false)),
                "mlp.fc2.bias" => Some(("ffn_down.bias", false)),
                "mlp.gate_proj.bias" => Some(("ffn_gate.bias", false)),
                "mlp.up_proj.bias" => Some(("ffn_up.bias", false)),
                "mlp.down_proj.bias" => Some(("ffn_down.bias", false)),
                _ => None,
            };
            if let Some((mapped, is_norm)) = mapped {
                return Ok(Mapped::Tensor {
                    name: format!("blk.{i}.{mapped}"),
                    add: if is_norm { self.norm_add } else { 0.0 },
                });
            }
            if matches!(
                suf,
                "self_attn.rotary_emb.inv_freq"
                    | "self_attn.rotary_emb.cos_cached"
                    | "self_attn.rotary_emb.sin_cached"
            ) {
                return Ok(Mapped::Skip);
            }
            if suf.ends_with(".weight")
                || suf.ends_with(".bias")
                || suf.contains("qweight")
                || suf.contains("scales")
                || suf.contains("zeros")
            {
                return Err(format!("unsupported forward-affecting layer tensor {n:?}"));
            }
            return Err(format!("unrecognized layer tensor {n:?}"));
        }
        if matches!(
            n,
            "model.rotary_emb.inv_freq"
                | "model.rotary_emb.cos_cached"
                | "model.rotary_emb.sin_cached"
        ) {
            return Ok(Mapped::Skip);
        }
        if n.ends_with(".weight")
            || n.ends_with(".bias")
            || n.contains("qweight")
            || n.contains("scales")
            || n.contains("zeros")
        {
            return Err(format!("unsupported forward-affecting tensor {n:?}"));
        }
        Err(format!("unrecognized checkpoint tensor {n:?}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn base(model_type: &str) -> Value {
        json!({"model_type": model_type, "hidden_size": 32, "num_attention_heads": 4,
               "num_hidden_layers": 4, "intermediate_size": 64, "num_key_value_heads": 2})
    }

    #[test]
    fn cwm_activation_follows_the_config() {
        // transformers' CwmMLP uses ACT2FN[config.hidden_act]: the tiny-random repo names
        // gelu, the released checkpoints name silu. Both must load.
        let mut gelu = base("cwm");
        gelu["hidden_act"] = json!("gelu");
        let plan = Plan::from_config(&gelu).expect("cwm with gelu must load");
        assert!(
            matches!(plan.meta.iter().find(|(k, _)| k == "cwm.hidden_act"), Some((_, Meta::Str(s))) if s == "gelu"),
            "gelu must ride in the metadata"
        );
        let mut silu = base("cwm");
        silu["hidden_act"] = json!("silu");
        let plan = Plan::from_config(&silu).expect("cwm with silu must load");
        assert!(
            matches!(plan.meta.iter().find(|(k, _)| k == "cwm.hidden_act"), Some((_, Meta::Str(s))) if s == "silu"),
            "silu must ride in the metadata"
        );
    }

    #[test]
    fn nanochat_softcap_defaults_to_15_and_reads_both_spellings() {
        // transformers NanoChatConfig defaults final_logit_softcapping to 15.0; released
        // checkpoints spell it `final_logit_softcapping` (Nekochu), `logits_soft_cap`
        // (nanochat-students/d20) or omit it (dnakov/d20). Null means no cap.
        let cap_of = |cfg: &Value| {
            let plan = Plan::from_config(cfg).unwrap();
            plan.meta
                .iter()
                .find(|(k, _)| k == "nanochat.final_logit_softcapping")
                .map(|(_, v)| v.clone())
        };
        let mut missing = base("nanochat");
        assert!(matches!(cap_of(&missing), Some(Meta::F32(v)) if v == 15.0), "absent key must default to 15.0");
        missing["logits_soft_cap"] = json!(15.0);
        assert!(matches!(cap_of(&missing), Some(Meta::F32(v)) if v == 15.0), "logits_soft_cap spelling");
        let mut explicit = base("nanochat");
        explicit["final_logit_softcapping"] = json!(30.0);
        assert!(matches!(cap_of(&explicit), Some(Meta::F32(v)) if v == 30.0), "explicit value wins");
        let mut none = base("nanochat");
        none["final_logit_softcapping"] = Value::Null;
        assert!(cap_of(&none).is_none(), "null means no cap");
        let mut none2 = base("nanochat");
        none2["logits_soft_cap"] = Value::Null;
        none2["final_logit_softcapping"] = Value::Null;
        assert!(cap_of(&none2).is_none(), "null in both spellings means no cap");
    }

    #[test]
    fn nanochat_released_gpt2_layout_maps_to_the_same_tensors() {
        // The released nanochat checkpoints (Karpathy's d20/d32 and mirrors) ship GPT-2 tensor
        // names under a `nanochat` config: `transformer.h.N.attn.c_q/c_k/c_v` and
        // `mlp.c_fc/c_proj`, with no norm tensors (the norms are parameter-free). The plan must
        // map those names, or every released nanochat file is refused as unrecognized.
        let plan = Plan::from_config(&base("nanochat")).unwrap();
        assert_eq!(plan.arch, "nanochat");
        for (src, dst) in [
            ("attn.c_q.weight", "attn_q.weight"),
            ("attn.c_k.weight", "attn_k.weight"),
            ("attn.c_v.weight", "attn_v.weight"),
            ("attn.c_proj.weight", "attn_output.weight"),
            // the released MLP has a single projection before the squared ReLU, like the
            // transformers layout's fc1, which the generic arm maps to ffn_up
            ("mlp.c_fc.weight", "ffn_up.weight"),
            ("mlp.c_proj.weight", "ffn_down.weight"),
        ] {
            assert_eq!(
                plan.map(&format!("transformer.h.0.{src}")).unwrap(),
                Mapped::Tensor { name: format!("blk.0.{dst}"), add: 0.0 },
                "{src}"
            );
        }
        // the transformers layout keeps working beside it
        assert_eq!(
            plan.map("model.layers.0.self_attn.q_proj.weight").unwrap(),
            Mapped::Tensor { name: "blk.0.attn_q.weight".into(), add: 0.0 }
        );
        assert_eq!(
            plan.map("model.layers.0.mlp.gate_proj.weight").unwrap(),
            Mapped::Tensor { name: "blk.0.ffn_gate.weight".into(), add: 0.0 }
        );
    }

    #[test]
    fn nanochat_newer_variant_tensors_map_and_drive_the_meta() {
        // The newer checkpoints (Karpathy's gpt.py family, e.g. Nekochu/nanochat-d24) add
        // per-layer scalars and value embeddings. They must map to tensors, and the plan must
        // carry the lambdas, the smear/backout scalars and the window pattern as metadata;
        // silently dropping them would answer with a different model.
        let plan = Plan::from_config(&base("nanochat")).unwrap();
        for (src, dst) in [
            ("resid_lambdas", "resid_lambdas.weight"),
            ("x0_lambdas", "x0_lambdas.weight"),
            ("smear_gate.weight", "smear_gate.weight"),
            ("smear_lambda", "smear_lambda.weight"),
            ("backout_lambda", "backout_lambda.weight"),
            ("value_embeds.0.weight", "value_embeds.0.weight"),
            ("value_embeds.2.weight", "value_embeds.2.weight"),
        ] {
            assert_eq!(
                plan.map(src).unwrap(),
                Mapped::Tensor { name: dst.into(), add: 0.0 },
                "{src}"
            );
        }
        assert_eq!(
            plan.map("transformer.h.0.attn.ve_gate.weight").unwrap(),
            Mapped::Tensor { name: "blk.0.attn_ve_gate.weight".into(), add: 0.0 }
        );
        // the transformers spelling of the value embeddings maps to the same tensors
        assert_eq!(
            plan.map("model.value_embeds.0.weight").unwrap(),
            Mapped::Tensor { name: "value_embeds.0.weight".into(), add: 0.0 }
        );
    }

    #[test]
    fn dsa_models_convert_as_mla_and_keep_the_indexer() {
        for model_type in ["deepseek_v32", "glm_moe_dsa"] {
            let mut cfg = base(model_type);
            cfg["n_routed_experts"] = json!(4);
            cfg["num_experts_per_tok"] = json!(2);
            cfg["moe_intermediate_size"] = json!(16);
            cfg["first_k_dense_replace"] = json!(1);
            cfg["kv_lora_rank"] = json!(8);
            cfg["q_lora_rank"] = json!(8);
            cfg["qk_nope_head_dim"] = json!(8);
            cfg["qk_rope_head_dim"] = json!(4);
            cfg["v_head_dim"] = json!(8);
            cfg["index_n_heads"] = json!(2);
            cfg["index_head_dim"] = json!(8);
            cfg["index_topk"] = json!(16);
            let plan = Plan::from_config(&cfg).unwrap();
            assert_eq!(plan.arch, "deepseek2");
            let meta = |key: &str| plan.meta.iter().find(|(k, _)| k == key).map(|(_, v)| v);
            assert!(matches!(meta("deepseek2.attention.indexer.head_count"), Some(Meta::U32(2))));
            assert!(matches!(meta("deepseek2.attention.indexer.key_length"), Some(Meta::U32(8))));
            assert!(matches!(meta("deepseek2.attention.indexer.top_k"), Some(Meta::U32(16))));
            // DeepSeek-V3.2 rotates half-split pairs in the indexer, GLM-5 interleaved pairs
            assert!(matches!(
                meta("deepseek2.attention.indexer.rope_neox"),
                Some(Meta::Bool(neox)) if *neox == (model_type == "deepseek_v32")
            ));
            for (name, gguf) in [
                ("model.layers.1.self_attn.indexer.wq_b.weight", "blk.1.indexer.attn_q_b.weight"),
                ("model.layers.3.self_attn.indexer.wk.weight", "blk.3.indexer.attn_k.weight"),
                ("model.layers.0.self_attn.indexer.k_norm.bias", "blk.0.indexer.k_norm.bias"),
                ("model.layers.2.self_attn.indexer.weights_proj.weight", "blk.2.indexer.proj.weight"),
            ] {
                assert_eq!(plan.map(name).unwrap(), Mapped::Tensor { name: gguf.into(), add: 0.0 }, "{model_type} {name}");
            }
            // the NextN block (index == layer count) keeps no indexer
            assert_eq!(plan.map("model.layers.4.self_attn.indexer.wk.weight").unwrap(), Mapped::Skip);
            assert_eq!(
                plan.map("model.layers.1.self_attn.q_b_proj.weight").unwrap(),
                Mapped::Tensor { name: "blk.1.attn_q_b.weight".into(), add: 0.0 }
            );
        }
    }

    #[test]
    fn nextn_maps_attention_and_shared_head_for_appended_and_separate_blocks() {
        let mut config = base("glm4_moe");
        config["n_routed_experts"] = json!(4);
        config["num_experts_per_tok"] = json!(2);
        config["moe_intermediate_size"] = json!(16);
        config["first_k_dense_replace"] = json!(1);
        let plan = Plan::from_config(&config).unwrap();
        for source in ["model.layers.4.self_attn.q_proj.weight", "mtp.layers.0.self_attn.q_proj.weight"] {
            assert_eq!(plan.map(source).unwrap(), Mapped::Tensor { name:"blk.0.nextn.attn_q.weight".into(), add:0.0 });
        }
        assert_eq!(plan.map("model.layers.4.shared_head.norm.weight").unwrap(), Mapped::Tensor { name:"blk.0.nextn.shared_head_norm.weight".into(), add:0.0 });
    }

    /// The NextN block's RMS norms (enorm, hnorm, shared_head_norm) are the same norm family as the
    /// trunk's: where the trunk applies the `+1` weight offset (Qwen3Next/Gemma), the block's norms
    /// must carry it too, or the block's input projection and head read centred-around-zero weights
    /// and no draft is ever accepted (measured on a converted real Qwen3.5-0.8B checkpoint).
    #[test]
    fn nextn_norms_carry_the_trunk_norm_offset() {
        for arch in ["qwen3_5"] {
            let mut config = base(arch);
            // The Qwen3Next plan reads the linear-attention geometry.
            config["linear_key_head_dim"] = json!(16);
            config["linear_value_head_dim"] = json!(16);
            config["linear_num_key_heads"] = json!(2);
            config["linear_num_value_heads"] = json!(2);
            config["linear_conv_kernel_dim"] = json!(4);
            config["ssm_state_size"] = json!(8);
            let plan = Plan::from_config(&config).unwrap();
            assert_eq!(plan.norm_add, 1.0, "{arch} trunk norms carry +1");
            for (source, target) in [
                ("mtp.pre_fc_norm_embedding.weight", "blk.0.nextn.enorm.weight"),
                ("mtp.pre_fc_norm_hidden.weight", "blk.0.nextn.hnorm.weight"),
                ("mtp.norm.weight", "blk.0.nextn.shared_head_norm.weight"),
            ] {
                assert_eq!(
                    plan.map(source).unwrap(),
                    Mapped::Tensor { name: target.into(), add: 1.0 },
                    "{arch}: {source} must carry the +1 norm offset like the trunk norms"
                );
            }
        }
    }

    #[test]
    fn gemma_norms_get_the_offset_and_sandwich_names() {
        let plan = Plan::from_config(&base("gemma2")).unwrap();
        assert_eq!(
            plan.map("model.layers.1.pre_feedforward_layernorm.weight")
                .unwrap(),
            Mapped::Tensor {
                name: "blk.1.ffn_norm.weight".into(),
                add: 1.0
            }
        );
        assert_eq!(
            plan.map("model.layers.1.post_attention_layernorm.weight")
                .unwrap(),
            Mapped::Tensor {
                name: "blk.1.post_attention_norm.weight".into(),
                add: 1.0
            }
        );
        assert_eq!(
            plan.map("model.layers.1.self_attn.q_proj.weight").unwrap(),
            Mapped::Tensor {
                name: "blk.1.attn_q.weight".into(),
                add: 0.0
            }
        );
    }

    /// transformers' OlmoHybrid model builds no rotary embedding when the config names no
    /// theta ("Released ckpt don't use any ROPE") — the released checkpoints set it to None,
    /// so their attention layers must not rotate.
    #[test]
    fn olmo_hybrid_without_a_theta_does_not_rotate() {
        let mut cfg = base("olmo_hybrid");
        cfg["layer_types"] = json!(["linear_attention", "linear_attention", "linear_attention", "full_attention"]);
        cfg["linear_num_key_heads"] = json!(4);
        cfg["linear_num_value_heads"] = json!(4);
        cfg["linear_key_head_dim"] = json!(8);
        cfg["linear_value_head_dim"] = json!(8);
        cfg["linear_conv_kernel_dim"] = json!(4);
        cfg["rope_parameters"] = json!({"rope_theta": null, "rope_type": "default"});
        let flags = |cfg: &Value| {
            let plan = Plan::from_config(cfg).unwrap();
            plan.meta
                .iter()
                .find(|(k, _)| k == "olmo_hybrid.rope.layer_flags")
                .map(|(_, v)| v.clone())
        };
        assert!(
            matches!(flags(&cfg), Some(Meta::Bools(f)) if !f.is_empty() && f.iter().all(|v| !*v)),
            "no theta must switch rotation off for every layer"
        );
        cfg["rope_parameters"] = json!({"rope_theta": 500000.0, "rope_type": "default"});
        assert!(
            !matches!(flags(&cfg), Some(Meta::Bools(f)) if f.iter().all(|v| !*v)),
            "a named theta must keep rotation on"
        );
        // the older top-level spelling, as a float and as an integer, must also count
        cfg.as_object_mut().unwrap().remove("rope_parameters");
        cfg["rope_theta"] = json!(500000.0);
        assert!(
            !matches!(flags(&cfg), Some(Meta::Bools(f)) if f.iter().all(|v| !*v)),
            "a top-level float rope_theta must keep rotation on"
        );
        cfg["rope_theta"] = json!(500000);
        assert!(
            !matches!(flags(&cfg), Some(Meta::Bools(f)) if f.iter().all(|v| !*v)),
            "a top-level integer rope_theta must keep rotation on"
        );
        cfg["rope_theta"] = Value::Null;
        assert!(
            matches!(flags(&cfg), Some(Meta::Bools(f)) if !f.is_empty() && f.iter().all(|v| !*v)),
            "a null top-level rope_theta must switch rotation off"
        );
        cfg.as_object_mut().unwrap().remove("rope_theta");
        assert!(
            matches!(flags(&cfg), Some(Meta::Bools(f)) if !f.is_empty() && f.iter().all(|v| !*v)),
            "an absent rope_theta must switch rotation off"
        );
    }

    /// transformers' Nemotron-H clamps dt only to `time_step_limit` (default (0, inf));
    /// `time_step_min`/`time_step_max` in the config only seed the dt bias init.
    #[test]
    fn nemotron_h_dt_clamp_comes_from_time_step_limit_not_min_max() {
        let mut cfg = base("nemotron_h");
        cfg["mamba_num_heads"] = json!(4);
        cfg["mamba_head_dim"] = json!(8);
        cfg["ssm_state_size"] = json!(16);
        cfg["n_groups"] = json!(2);
        cfg["hybrid_override_pattern"] = json!("M");
        cfg["time_step_min"] = json!(0.001);
        cfg["time_step_max"] = json!(0.1);
        let find = |cfg: &Value, key: &str| {
            let plan = Plan::from_config(cfg).unwrap();
            plan.meta.iter().find(|(k, _)| k == key).map(|(_, v)| v.clone())
        };
        assert!(
            !matches!(find(&cfg, "nemotron_h.ssm.time_step_min"), Some(Meta::F32(v)) if v > 0.0),
            "time_step_min is init-only and must not become the dt floor"
        );
        assert!(
            find(&cfg, "nemotron_h.ssm.time_step_max").is_none(),
            "time_step_max is init-only and must not become the dt ceiling"
        );
        cfg["time_step_limit"] = json!([0.001, 0.1]);
        assert!(matches!(find(&cfg, "nemotron_h.ssm.time_step_min"), Some(Meta::F32(v)) if v == 0.001_f32));
        assert!(matches!(find(&cfg, "nemotron_h.ssm.time_step_max"), Some(Meta::F32(v)) if v == 0.1_f32));
    }

    #[test]
    fn rope_parameters_follow_layer_kinds_and_legacy_keys() {
        let mut cfg = base("gemma3_text");
        cfg["rope_parameters"] = json!({
            "full_attention": {"rope_theta": 1.0e6, "rope_type": "linear", "factor": 8.0},
            "sliding_attention": {"rope_theta": 1.0e4, "rope_type": "default"}
        });
        let plan = Plan::from_config(&cfg).unwrap();
        let find = |key: &str| {
            plan.meta
                .iter()
                .find(|(k, _)| k == key)
                .map(|(_, v)| v.clone())
        };
        assert!(matches!(find("gemma3.rope.freq_base"), Some(Meta::F32(v)) if v == 1.0e6));
        assert!(matches!(find("gemma3.rope.freq_base_swa"), Some(Meta::F32(v)) if v == 1.0e4));
        assert!(matches!(find("gemma3.rope.scaling.factor"), Some(Meta::F32(v)) if v == 8.0));
        let mut legacy = base("llama");
        legacy["rope_theta"] = json!(500000.0);
        let plan = Plan::from_config(&legacy).unwrap();
        assert!(plan.meta.iter().any(
            |(k, v)| k == "llama.rope.freq_base" && matches!(v, Meta::F32(x) if *x == 500000.0)
        ));
    }

    /// Gemma 3 as transformers 4 wrote it names the base of its sliding layers beside `rope_theta`.
    #[test]
    fn sliding_layers_keep_their_own_rotary_base_in_the_older_spelling() {
        let base_of = |cfg: &Value, key: &str| {
            let plan = Plan::from_config(cfg).unwrap();
            plan.meta.iter().find(|(k, _)| k == key).and_then(|(_, v)| if let Meta::F32(x) = v { Some(*x) } else { None })
        };
        let mut old = base("gemma3_text");
        old["rope_theta"] = json!(1.0e6);
        old["rope_local_base_freq"] = json!(20_000.0);
        old["rope_scaling"] = json!({"rope_type": "linear", "factor": 8.0});
        assert_eq!(base_of(&old, "gemma3.rope.freq_base"), Some(1.0e6));
        assert_eq!(base_of(&old, "gemma3.rope.freq_base_swa"), Some(20_000.0));
        // both spellings of one model give the same file
        let mut new = base("gemma3_text");
        new["rope_parameters"] = json!({
            "full_attention": {"rope_theta": 1.0e6, "rope_type": "linear", "factor": 8.0},
            "sliding_attention": {"rope_theta": 20_000.0, "rope_type": "default"}
        });
        for key in ["gemma3.rope.freq_base", "gemma3.rope.freq_base_swa", "gemma3.rope.scaling.factor"] {
            assert!(base_of(&old, key).is_some(), "{key}");
            assert_eq!(base_of(&old, key), base_of(&new, key), "{key}");
        }
        // the default of the class, not the base of the global layers
        old.as_object_mut().unwrap().remove("rope_local_base_freq");
        assert_eq!(base_of(&old, "gemma3.rope.freq_base_swa"), Some(10_000.0));
        // MiMo-V2 has its own name for it; a family without a second base keeps the one it has
        let mimo = json!({"model_type": "mimo_v2_flash", "rope_theta": 5.0e6, "swa_rope_theta": 10_000});
        assert_eq!(rope_params(&mimo, Some("sliding_attention")).theta, Some(10_000.0));
        assert_eq!(rope_params(&mimo, Some("full_attention")).theta, Some(5.0e6));
        let olmo = json!({"model_type": "olmo3", "rope_theta": 500_000.0});
        assert_eq!(rope_params(&olmo, Some("sliding_attention")).theta, Some(500_000.0));
    }

    /// Gemma 3 as transformers 4 wrote it names the base of its sliding layers beside `rope_theta`.
    #[test]
    fn llama3_scaling_is_written_as_per_frequency_divisors() {
        let mut cfg = base("llama");
        cfg["head_dim"] = json!(16);
        cfg["rope_theta"] = json!(500000.0);
        cfg["rope_scaling"] = json!({"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0,
            "high_freq_factor": 4.0, "original_max_position_embeddings": 8192});
        let plan = Plan::from_config(&cfg).unwrap();
        let (name, factors) = &plan.synthesized[0];
        assert_eq!(name, "rope_freqs.weight");
        assert_eq!(factors.len(), 8);
        assert_eq!(factors[0], 1.0);
        assert_eq!(factors[7], 8.0);
    }

    #[test]
    fn muse_glimmer_norms_gates_and_synthesized_qk_norms() {
        let mut cfg = base("muse_glimmer_text");
        cfg["head_dim"] = json!(16);
        cfg["layer_types"] = json!(["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"]);
        cfg["layer_rope_theta"] = json!([1.0e5, 1.0e5, 1.0e5, 0]);
        cfg["sliding_window"] = json!(8);
        cfg["hidden_activation"] = json!("silu");
        cfg["qk_scale_factor"] = json!(3.0);
        cfg["output_multiplier"] = json!(0.5);
        let plan = Plan::from_config(&cfg).unwrap();
        assert_eq!(plan.arch, "muse-glimmer");
        // centred norms store 1 + w, the final norm and the gate projection are plain
        assert_eq!(
            plan.map("model.language_model.layers.0.input_layernorm.weight").unwrap(),
            Mapped::Tensor { name: "blk.0.attn_norm.weight".into(), add: 1.0 }
        );
        assert_eq!(
            plan.map("model.language_model.norm.weight").unwrap(),
            Mapped::Tensor { name: "output_norm.weight".into(), add: 0.0 }
        );
        assert_eq!(
            plan.map("model.language_model.layers.2.self_attn.gate_proj.weight").unwrap(),
            Mapped::Tensor { name: "blk.2.attn_gate.weight".into(), add: 0.0 }
        );
        assert_eq!(plan.map("model.vision_projection.weight").unwrap(), Mapped::Skip);
        let q = plan.synthesized.iter().find(|(n, _)| n == "blk.1.attn_q_norm.weight").unwrap();
        assert!(q.1.iter().all(|&v| v == 3.0) && q.1.len() == 16);
        let flags = plan.meta.iter().find(|(k, _)| k == "muse-glimmer.rope.layer_flags").unwrap();
        assert!(matches!(&flags.1, Meta::Bools(f) if f == &vec![true, true, true, false]));
    }

    #[test]
    fn nemotron_latent_moe_keeps_projections_and_uses_the_moe_architecture_name() {
        let mut cfg = base("nemotron_h");
        cfg["layers_block_type"] = json!(["mamba", "moe", "attention", "moe"]);
        cfg["mamba_num_heads"] = json!(4);
        cfg["mamba_head_dim"] = json!(8);
        cfg["ssm_state_size"] = json!(8);
        cfg["n_routed_experts"] = json!(4);
        cfg["num_experts_per_tok"] = json!(2);
        cfg["moe_intermediate_size"] = json!(16);
        cfg["moe_latent_size"] = json!(12);
        let plan = Plan::from_config(&cfg).unwrap();
        assert_eq!(plan.arch, "nemotron_h_moe");
        assert!(plan.meta.iter().any(|(k, v)| k == "nemotron_h_moe.moe_latent_size" && matches!(v, Meta::U32(12))));
        assert_eq!(
            plan.map("backbone.layers.1.mixer.fc1_latent_proj.weight").unwrap(),
            Mapped::Tensor { name: "blk.1.ffn_latent_down.weight".into(), add: 0.0 }
        );
    }

    #[test]
    fn k2_horizon_value_experts_map_to_stacked_tensors() {
        let mut cfg = base("k2_horizon");
        cfg["head_dim"] = json!(8);
        cfg["num_experts"] = json!(4);
        cfg["num_experts_per_tok"] = json!(2);
        cfg["moe_intermediate_size"] = json!(16);
        cfg["mlp_only_layers"] = json!([0]);
        cfg["num_shared_experts"] = json!(1);
        cfg["query_key_norm"] = json!(false);
        cfg["mova_num_experts"] = json!(5);
        cfg["mova_num_experts_per_tok"] = json!(2);
        cfg["layernorm_num_groups"] = json!(2);
        let plan = Plan::from_config(&cfg).unwrap();
        assert!(plan.meta.iter().any(|(k, v)| k == "k2_horizon.attention.value_expert_count" && matches!(v, Meta::U32(5))));
        assert!(plan.meta.iter().any(|(k, v)| k == "k2_horizon.attention.group_norm_groups" && matches!(v, Meta::U32(2))));
        assert!(plan.meta.iter().any(|(k, v)| k == "k2_horizon.leading_dense_block_count" && matches!(v, Meta::U32(1))));
        assert_eq!(
            plan.map("model.layers.2.self_attn.v_experts.3.weight").unwrap(),
            Mapped::Expert { name: "blk.2.attn_v_exps.weight".into(), index: 3 }
        );
        assert_eq!(
            plan.map("model.layers.2.self_attn.v_router.bias").unwrap(),
            Mapped::Tensor { name: "blk.2.attn_v_gate.bias".into(), add: 0.0 }
        );
        assert_eq!(plan.moe_layers, vec![false, true, true, true]);
    }

    #[test]
    fn bailing_moe_gqa_vs_mla_mapping() {
        // GQA variant (no kv_lora_rank) maps to Qwen family (bailing_moe)
        let mut cfg_gqa = base("bailing_moe");
        cfg_gqa["num_experts"] = json!(8);
        cfg_gqa["num_experts_per_tok"] = json!(2);
        let plan_gqa = Plan::from_config(&cfg_gqa).unwrap();
        assert_eq!(plan_gqa.family, Family::Qwen);
        assert_eq!(plan_gqa.arch, "bailing_moe");

        // MLA variant (with kv_lora_rank) maps to Deepseek family
        let mut cfg_mla = base("bailing_moe");
        cfg_mla["num_experts"] = json!(8);
        cfg_mla["num_experts_per_tok"] = json!(2);
        cfg_mla["kv_lora_rank"] = json!(32);
        cfg_mla["qk_nope_head_dim"] = json!(16);
        cfg_mla["qk_rope_head_dim"] = json!(16);
        cfg_mla["v_head_dim"] = json!(16);
        let plan_mla = Plan::from_config(&cfg_mla).unwrap();
        assert_eq!(plan_mla.family, Family::Deepseek);
        assert_eq!(plan_mla.arch, "deepseek2");
    }

    #[test]
    fn baichuan_qwen_chatglm_tensor_mappings() {
        let mut baichuan_cfg = base("baichuan2");
        baichuan_cfg["max_position_embeddings"] = json!(4096);
        let baichuan = Plan::from_config(&baichuan_cfg).unwrap();
        assert_eq!(
            baichuan.map("model.layers.0.self_attn.W_pack.weight").unwrap(),
            Mapped::Tensor { name: "blk.0.attn_qkv.weight".into(), add: 0.0 }
        );

        let qwen = Plan::from_config(&base("qwen")).unwrap();
        assert_eq!(
            qwen.map("transformer.h.0.attn.c_attn.weight").unwrap(),
            Mapped::Tensor { name: "blk.0.attn_qkv.weight".into(), add: 0.0 }
        );
        assert_eq!(
            qwen.map("transformer.h.0.attn.c_proj.weight").unwrap(),
            Mapped::Tensor { name: "blk.0.attn_output.weight".into(), add: 0.0 }
        );
        assert_eq!(
            qwen.map("transformer.wte.weight").unwrap(),
            Mapped::Tensor { name: "token_embd.weight".into(), add: 0.0 }
        );

        let chatglm = Plan::from_config(&base("chatglm")).unwrap();
        assert_eq!(
            chatglm.map("transformer.layers.0.attention.query_key_value.weight").unwrap(),
            Mapped::Tensor { name: "blk.0.attn_qkv.weight".into(), add: 0.0 }
        );
        assert_eq!(
            chatglm.map("transformer.output_layer.weight").unwrap(),
            Mapped::Tensor { name: "output.weight".into(), add: 0.0 }
        );
        assert_eq!(
            chatglm.map("transformer.encoder.layers.0.self_attention.query_key_value.weight").unwrap(),
            Mapped::Tensor { name: "blk.0.attn_qkv.weight".into(), add: 0.0 }
        );
        assert_eq!(
            chatglm.map("transformer.encoder.layers.0.mlp.dense_h_to_4h.weight").unwrap(),
            Mapped::Tensor { name: "blk.0.ffn_up.weight".into(), add: 0.0 }
        );
        assert_eq!(
            chatglm.map("transformer.encoder.final_layernorm.weight").unwrap(),
            Mapped::Tensor { name: "output_norm.weight".into(), add: 0.0 }
        );
        assert_eq!(
            chatglm.map("transformer.rotary_pos_emb.inv_freq").unwrap(),
            Mapped::Skip
        );
    }

    /// Baichuan positions and head, from the nine released repositories (configs read from the Hub,
    /// heads read in each repository's `modeling_baichuan.py`): the first generation (vocab 64000,
    /// plain `nn.Linear` head) against Baichuan2 (vocab 125696, `NormHead`), crossed with the 7B
    /// rotary shape (`max_position_embeddings`) against the 13B ALiBi shape (`model_max_length`
    /// only). The tiny-random repositories carry the same keys at 2 layers, so the rule must not
    /// need the released layer count.
    #[test]
    fn baichuan_m1_plan_carries_geometry_window_and_conv() {
        // baichuan-inc/Baichuan-M1-14B-Instruct (model_type baichuan_m1): sliding layers
        // carry their own head counts, every layer convolves its K and V projections with
        // a window-2 kernel, positions are rotary (theta 1e6), the head is a NormHead.
        let cfg = json!({
            "model_type": "baichuan_m1", "architectures": ["BaichuanM1ForCausalLM"],
            "hidden_size": 5120, "num_attention_heads": 20, "num_key_value_heads": 2,
            "num_swa_attention_heads": 40, "num_swa_key_value_heads": 8,
            "num_hidden_layers": 4, "intermediate_size": 17408, "vocab_size": 133120,
            "max_position_embeddings": 32768, "rms_norm_eps": 1e-6, "rope_theta": 1000000.0,
            "sliding_window": 8192, "sliding_window_layers": [1, 3], "conv_window": 2,
            "tie_word_embeddings": false, "hidden_act": "silu"
        });
        let plan = Plan::from_config(&cfg).expect("baichuan_m1 must load");
        assert_eq!(plan.arch, "baichuan_m1");
        let find = |name: &str| plan.meta.iter().find(|(k, _)| k == name).map(|(_, v)| v.clone());
        // per-layer head counts: global 20/2, swa 40/8, global, swa
        assert!(matches!(find("baichuan_m1.attention.head_count"), Some(Meta::U32s(v)) if v == vec![20, 40, 20, 40]), "head counts");
        assert!(matches!(find("baichuan_m1.attention.head_count_kv"), Some(Meta::U32s(v)) if v == vec![2, 8, 2, 8]), "kv head counts");
        assert!(matches!(find("baichuan_m1.attention.key_length_swa"), Some(Meta::U32(128))), "swa key length 5120/40");
        assert!(matches!(find("baichuan_m1.attention.sliding_window_pattern"), Some(Meta::Bools(v)) if v == vec![false, true, false, true]), "window pattern");
        assert!(matches!(find("baichuan_m1.attention.conv_window"), Some(Meta::U32(2))), "conv window");
        assert!(matches!(find("baichuan_m1.output.norm_rows"), Some(Meta::Bool(true))), "NormHead rides");
        // tensor mappings: W_pack fused QKV and the conv kernels
        assert_eq!(
            plan.map("model.layers.0.self_attn.W_pack.weight").unwrap(),
            Mapped::Tensor { name: "blk.0.attn_qkv.weight".into(), add: 0.0 }
        );
        assert_eq!(
            plan.map("model.layers.1.self_attn.conv_k").unwrap(),
            Mapped::Tensor { name: "blk.1.attn_conv_k.weight".into(), add: 0.0 }
        );
        assert_eq!(
            plan.map("model.layers.0.self_attn.conv_v").unwrap(),
            Mapped::Tensor { name: "blk.0.attn_conv_v.weight".into(), add: 0.0 }
        );
    }

    #[test]
    fn baichuan_variants_follow_the_released_configs() {
        // (config, positions, norm_head) with the real field values of each released repository.
        let cases: Vec<(Value, BaichuanVariant)> = vec![
            // baichuan-inc/Baichuan-7B: rotary, plain head
            (json!({"model_type": "baichuan", "architectures": ["BaiChuanForCausalLM"], "vocab_size": 64000,
                    "hidden_size": 4096, "num_hidden_layers": 32, "num_attention_heads": 32, "intermediate_size": 11008,
                    "max_position_embeddings": 4096, "rms_norm_eps": 1e-6, "tie_word_embeddings": false}),
             BaichuanVariant::Rope { norm_head: false }),
            // baichuan-inc/Baichuan-13B-Base and Baichuan-13B-Chat: ALiBi, plain head
            (json!({"model_type": "baichuan", "architectures": ["BaichuanForCausalLM"], "vocab_size": 64000,
                    "hidden_size": 5120, "num_hidden_layers": 40, "num_attention_heads": 40, "intermediate_size": 13696,
                    "model_max_length": 4096, "rms_norm_eps": 1e-6, "tie_word_embeddings": false}),
             BaichuanVariant::Alibi { norm_head: false }),
            // baichuan-inc/Baichuan2-7B-Base, Baichuan2-7B-Chat, Baichuan2-7B-Chat-4bits: rotary, NormHead
            (json!({"model_type": "baichuan", "architectures": ["BaichuanForCausalLM"], "vocab_size": 125696,
                    "hidden_size": 4096, "num_hidden_layers": 32, "num_attention_heads": 32, "intermediate_size": 11008,
                    "max_position_embeddings": 4096, "model_max_length": 4096, "rms_norm_eps": 1e-6, "tie_word_embeddings": false}),
             BaichuanVariant::Rope { norm_head: true }),
            // baichuan-inc/Baichuan2-13B-Base, Baichuan2-13B-Chat, Baichuan2-13B-Chat-4bits: ALiBi, NormHead
            (json!({"model_type": "baichuan", "architectures": ["BaichuanForCausalLM"], "vocab_size": 125696,
                    "hidden_size": 5120, "num_hidden_layers": 40, "num_attention_heads": 40, "intermediate_size": 13696,
                    "model_max_length": 4096, "rms_norm_eps": 1e-6, "tie_word_embeddings": false}),
             BaichuanVariant::Alibi { norm_head: true }),
            // optimum-intel-internal-testing/tiny-random-baichuan2-13b: 2 layers, ALiBi, NormHead
            (json!({"model_type": "baichuan", "architectures": ["BaichuanForCausalLM"], "vocab_size": 125696,
                    "hidden_size": 64, "num_hidden_layers": 2, "num_attention_heads": 2, "intermediate_size": 214,
                    "model_max_length": 4096, "rms_norm_eps": 1e-6, "tie_word_embeddings": false}),
             BaichuanVariant::Alibi { norm_head: true }),
            // optimum-intel-internal-testing/tiny-random-baichuan2: 2 layers, rotary, NormHead
            (json!({"model_type": "baichuan", "architectures": ["BaichuanForCausalLM"], "vocab_size": 125696,
                    "hidden_size": 128, "num_hidden_layers": 2, "num_attention_heads": 2, "intermediate_size": 668,
                    "max_position_embeddings": 4096, "model_max_length": 4096, "rms_norm_eps": 1e-6, "tie_word_embeddings": false}),
             BaichuanVariant::Rope { norm_head: true }),
        ];
        for (cfg, want) in &cases {
            assert_eq!(&baichuan_variant(cfg).unwrap(), want, "config {cfg}");
            assert!(Plan::from_config(cfg).is_ok(), "plan refused {cfg}");
        }
        // a config with neither length key is refused: the positions cannot be told apart
        let mut bare = cases[0].0.clone();
        bare.as_object_mut().unwrap().remove("max_position_embeddings");
        assert!(baichuan_variant(&bare).is_err());
    }

    #[test]
    fn baichuan_variants_write_rope_or_alibi_metadata() {
        // Released Baichuan2-7B shape: both length keys, rotary positions, NormHead.
        let mut rope_cfg = base("baichuan2");
        rope_cfg["architectures"] = json!(["BaichuanForCausalLM"]);
        rope_cfg["vocab_size"] = json!(125696);
        rope_cfg["max_position_embeddings"] = json!(4096);
        rope_cfg["model_max_length"] = json!(4096);
        let rope_plan = Plan::from_config(&rope_cfg).unwrap();
        assert_eq!(
            baichuan_variant(&rope_cfg).unwrap(),
            BaichuanVariant::Rope { norm_head: true }
        );
        assert!(baichuan_norm_head(&rope_cfg));
        assert!(rope_plan.meta.iter().any(|(k, _)| k == "baichuan.rope.freq_base"));
        assert!(!rope_plan.meta.iter().any(|(k, _)| k == "baichuan.attention.alibi_slopes"));
        assert!(!rope_plan.meta.iter().any(|(k, _)| k == "baichuan.rope.layer_flags"));

        // First-generation Baichuan-7B shape: rotary positions, plain linear head.
        let mut plain_cfg = base("baichuan2");
        plain_cfg["architectures"] = json!(["BaiChuanForCausalLM"]);
        plain_cfg["vocab_size"] = json!(64000);
        plain_cfg["max_position_embeddings"] = json!(4096);
        assert_eq!(
            baichuan_variant(&plain_cfg).unwrap(),
            BaichuanVariant::Rope { norm_head: false }
        );
        assert!(!baichuan_norm_head(&plain_cfg));

        // Released 13B shape: model_max_length only, ALiBi with the interleave slopes
        // for a head count that is no power of two (40 heads in the release; 6 here keep the
        // fixture tiny; the variant rule needs no layer count).
        let mut alibi_cfg = base("baichuan2");
        alibi_cfg["architectures"] = json!(["BaichuanForCausalLM"]);
        alibi_cfg["vocab_size"] = json!(125696);
        alibi_cfg["model_max_length"] = json!(4096);
        alibi_cfg["num_hidden_layers"] = json!(40);
        alibi_cfg["num_attention_heads"] = json!(6);
        alibi_cfg["hidden_size"] = json!(48);
        let alibi_plan = Plan::from_config(&alibi_cfg).unwrap();
        assert_eq!(
            baichuan_variant(&alibi_cfg).unwrap(),
            BaichuanVariant::Alibi { norm_head: true }
        );
        assert!(baichuan_norm_head(&alibi_cfg));
        assert!(!alibi_plan.meta.iter().any(|(k, _)| k == "baichuan.rope.freq_base"));
        let slopes = alibi_plan
            .meta
            .iter()
            .find(|(k, _)| k == "baichuan.attention.alibi_slopes")
            .map(|(_, v)| v.clone());
        assert!(matches!(slopes, Some(Meta::F32s(ref s)) if *s == crate::classic::alibi_slopes(6, 8.0)));
        let flags = alibi_plan
            .meta
            .iter()
            .find(|(k, _)| k == "baichuan.rope.layer_flags")
            .map(|(_, v)| v.clone());
        assert!(matches!(flags, Some(Meta::Bools(ref s)) if *s == vec![false; 40]));

        // No length key at all: refused (the variant cannot be told apart).
        let unknown_cfg = base("baichuan2");
        assert!(baichuan_variant(&unknown_cfg).is_err());
        assert!(Plan::from_config(&unknown_cfg).is_err());
    }

    #[test]
    fn chatglm_plan() {
        let cfg = json!({
            "model_type": "chatglm",
            "hidden_size": 64,
            "num_attention_heads": 4,
            "num_layers": 2,
            "ffn_hidden_size": 128,
            "multi_query_group_num": 2,
            "kv_channels": 16,
            "seq_length": 2048,
            "layernorm_epsilon": 1e-5,
            "rope_ratio": 1
        });
        let plan = Plan::from_config(&cfg).unwrap();
        assert_eq!(plan.arch, "chatglm");
        assert_eq!(plan.layers, 2);
        assert_eq!(plan.family, Family::Glm);
        assert!(plan.meta.iter().any(|(k, v)| k == "chatglm.feed_forward_length" && matches!(v, Meta::U32(128))));
        assert!(plan.meta.iter().any(|(k, v)| k == "chatglm.attention.head_count_kv" && matches!(v, Meta::U32(2))));
        assert!(plan.meta.iter().any(|(k, v)| k == "chatglm.rope.dimension_count" && matches!(v, Meta::U32(8))));
        assert!(plan.meta.iter().any(|(k, v)| k == "chatglm.attention.layer_norm_rms_epsilon" && matches!(v, Meta::F32(e) if (*e - 1e-5).abs() < 1e-8)));
    }

    #[test]
    fn rope_extensions_dynamic_llama4_proportional() {
        let mut cfg_dyn = base("llama");
        cfg_dyn["rope_scaling"] = json!({"rope_type": "dynamic", "factor": 4.0, "original_max_position_embeddings": 2048});
        let plan_dyn = Plan::from_config(&cfg_dyn).unwrap();
        assert!(plan_dyn.meta.iter().any(|(k, v)| k == "llama.rope.scaling.type" && matches!(v, Meta::Str(s) if s == "dynamic")));
        assert!(plan_dyn.meta.iter().any(|(k, v)| k == "llama.rope.scaling.factor" && matches!(v, Meta::F32(f) if *f == 4.0)));

        let mut cfg_l4 = base("llama");
        cfg_l4["rope_scaling"] = json!({"rope_type": "llama4", "factor": 8.0, "beta": 0.25});
        let plan_l4 = Plan::from_config(&cfg_l4).unwrap();
        assert!(plan_l4.meta.iter().any(|(k, v)| k == "llama.rope.scaling.type" && matches!(v, Meta::Str(s) if s == "llama4")));
        assert!(plan_l4.meta.iter().any(|(k, v)| k == "llama.attention.temperature_beta" && matches!(v, Meta::F32(f) if *f == 0.25)));

        let mut cfg_prop = base("llama");
        cfg_prop["rope_scaling"] = json!({"rope_type": "proportional", "factor": 2.0});
        let plan_prop = Plan::from_config(&cfg_prop).unwrap();
        assert!(plan_prop.meta.iter().any(|(k, v)| k == "llama.rope.scaling.type" && matches!(v, Meta::Str(s) if s == "proportional")));

        // Partial rotary via rope_head_dim < head_dim
        let mut cfg_part = base("llama");
        cfg_part["head_dim"] = json!(128);
        cfg_part["rope_head_dim"] = json!(64);
        let plan_part = Plan::from_config(&cfg_part).unwrap();
        assert!(plan_part.meta.iter().any(|(k, v)| k == "llama.rope.dimension_count" && matches!(v, Meta::U32(64))));
    }

    #[test]
    fn deepseek_v1_moe_plan() {
        let mut config = base("deepseek");
        config["n_routed_experts"] = json!(4);
        config["num_experts_per_tok"] = json!(2);
        config["n_shared_experts"] = json!(1);
        config["moe_intermediate_size"] = json!(16);
        config["first_k_dense_replace"] = json!(1);
        let plan = Plan::from_config(&config).unwrap();
        assert_eq!(plan.family, Family::Llama);
        assert_eq!(plan.arch, "deepseek");
        assert_eq!(plan.moe_layers, vec![false, true, true, true]);
        assert_eq!(
            plan.map("model.layers.0.mlp.gate_proj.weight").unwrap(),
            Mapped::Tensor { name: "blk.0.ffn_gate.weight".into(), add: 0.0 }
        );
        assert_eq!(
            plan.map("model.layers.1.mlp.gate.weight").unwrap(),
            Mapped::Tensor { name: "blk.1.ffn_gate_inp.weight".into(), add: 0.0 }
        );
        assert_eq!(
            plan.map("model.layers.1.mlp.experts.0.gate_proj.weight").unwrap(),
            Mapped::Expert { name: "blk.1.ffn_gate_exps.weight".into(), index: 0 }
        );
        assert_eq!(
            plan.map("model.layers.1.mlp.shared_experts.gate_proj.weight").unwrap(),
            Mapped::Tensor { name: "blk.1.ffn_gate_shexp.weight".into(), add: 0.0 }
        );
        assert!(plan.meta.iter().any(|(k, v)| k == "deepseek.expert_count" && matches!(v, Meta::U32(4))));
        assert!(plan.meta.iter().any(|(k, v)| k == "deepseek.expert_used_count" && matches!(v, Meta::U32(2))));
        assert!(plan.meta.iter().any(|(k, v)| k == "deepseek.expert_shared_count" && matches!(v, Meta::U32(1))));
        assert!(plan.meta.iter().any(|(k, v)| k == "deepseek.leading_dense_block_count" && matches!(v, Meta::U32(1))));
        assert!(plan.meta.iter().any(|(k, v)| k == "deepseek.expert_gating_func" && matches!(v, Meta::U32(1))));
    }

    #[test]
    fn exaone_3_plan() {
        let config = json!({
            "model_type": "exaone",
            "hidden_size": 32,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "num_layers": 4,
            "intermediate_size": 64,
            "activation_function": "silu",
            "layer_norm_epsilon": 1e-5,
            "rope_theta": 10000.0,
        });
        let plan = Plan::from_config(&config).unwrap();
        assert_eq!(plan.family, Family::Llama);
        assert_eq!(plan.arch, "exaone");
        assert_eq!(
            plan.map("transformer.wte.weight").unwrap(),
            Mapped::Tensor { name: "token_embd.weight".into(), add: 0.0 }
        );
        assert_eq!(
            plan.map("transformer.ln_f.weight").unwrap(),
            Mapped::Tensor { name: "output_norm.weight".into(), add: 0.0 }
        );
        assert_eq!(
            plan.map("lm_head.weight").unwrap(),
            Mapped::Tensor { name: "output.weight".into(), add: 0.0 }
        );
        assert_eq!(
            plan.map("transformer.h.0.ln_1.weight").unwrap(),
            Mapped::Tensor { name: "blk.0.attn_norm.weight".into(), add: 0.0 }
        );
        assert_eq!(
            plan.map("transformer.h.0.attn.attention.q_proj.weight").unwrap(),
            Mapped::Tensor { name: "blk.0.attn_q.weight".into(), add: 0.0 }
        );
        assert_eq!(
            plan.map("transformer.h.0.attn.attention.k_proj.weight").unwrap(),
            Mapped::Tensor { name: "blk.0.attn_k.weight".into(), add: 0.0 }
        );
        assert_eq!(
            plan.map("transformer.h.0.attn.attention.v_proj.weight").unwrap(),
            Mapped::Tensor { name: "blk.0.attn_v.weight".into(), add: 0.0 }
        );
        assert_eq!(
            plan.map("transformer.h.0.attn.attention.out_proj.weight").unwrap(),
            Mapped::Tensor { name: "blk.0.attn_output.weight".into(), add: 0.0 }
        );
        assert_eq!(
            plan.map("transformer.h.0.ln_2.weight").unwrap(),
            Mapped::Tensor { name: "blk.0.ffn_norm.weight".into(), add: 0.0 }
        );
        assert_eq!(
            plan.map("transformer.h.0.mlp.c_fc_0.weight").unwrap(),
            Mapped::Tensor { name: "blk.0.ffn_gate.weight".into(), add: 0.0 }
        );
        assert_eq!(
            plan.map("transformer.h.0.mlp.c_fc_1.weight").unwrap(),
            Mapped::Tensor { name: "blk.0.ffn_up.weight".into(), add: 0.0 }
        );
        assert_eq!(
            plan.map("transformer.h.0.mlp.c_proj.weight").unwrap(),
            Mapped::Tensor { name: "blk.0.ffn_down.weight".into(), add: 0.0 }
        );
    }

    #[test]
    fn rwkv_tensors_map_to_the_llama_cpp_names() {
        let t = |name: &str| Mapped::Tensor { name: name.to_owned(), add: 0.0 };
        let v7 = Plan::from_config(&json!({"model_type": "rwkv7", "hidden_size": 64, "num_hidden_layers": 2, "head_dim": 16, "intermediate_size": 256, "norm_eps": 1e-5})).unwrap();
        assert_eq!(v7.arch, "rwkv7");
        for (hf, gguf) in [
            ("model.embeddings.weight", "token_embd.weight"),
            ("model.layers.0.pre_norm.bias", "token_embd_norm.bias"),
            ("model.norm.weight", "output_norm.weight"),
            ("lm_head.weight", "output.weight"),
            ("model.layers.1.attn_norm.weight", "blk.1.attn_norm.weight"),
            ("model.layers.1.ffn_norm.bias", "blk.1.attn_norm_2.bias"),
            ("model.layers.1.attn.x_a", "blk.1.time_mix_lerp_a.weight"),
            ("model.layers.1.attn.w_lora.lora.0.weight", "blk.1.time_mix_w1.weight"),
            ("model.layers.1.attn.w_lora.lora.2.weight", "blk.1.time_mix_w2.weight"),
            ("model.layers.1.attn.w_lora.lora.2.bias", "blk.1.time_mix_w0.weight"),
            ("model.layers.1.attn.g_lora.lora.2.weight", "blk.1.time_mix_g2.weight"),
            ("model.layers.1.attn.r_k", "blk.1.time_mix_r_k.weight"),
            ("model.layers.1.attn.g_norm.weight", "blk.1.time_mix_ln.weight"),
            ("model.layers.1.attn.o_proj.weight", "blk.1.time_mix_output.weight"),
            ("model.layers.1.ffn.x_k", "blk.1.channel_mix_lerp_k.weight"),
            ("model.layers.1.ffn.value.weight", "blk.1.channel_mix_value.weight"),
        ] {
            assert_eq!(v7.map(hf).unwrap(), t(gguf), "{hf}");
        }
        assert!(v7.map("model.layers.1.attn.unknown").is_err());
        assert!(v7.map("model.layers.9.attn.k_k").is_err());
        let v6 = Plan::from_config(&json!({"model_type": "rwkv6", "hidden_size": 64, "num_hidden_layers": 2, "head_size": 16, "intermediate_size": null})).unwrap();
        assert_eq!(v6.arch, "rwkv6");
        assert_eq!(v6.map("rwkv.blocks.0.pre_ln.weight").unwrap(), t("token_embd_norm.weight"));
        assert_eq!(v6.map("rwkv.blocks.1.attention.time_maa_r").unwrap(), t("blk.1.time_mix_lerp_r.weight"));
        assert_eq!(v6.map("rwkv.blocks.1.attention.time_faaaa").unwrap(), t("blk.1.time_mix_first.weight"));
        assert_eq!(v6.map("rwkv.blocks.1.attention.time_maa_w2").unwrap(), Mapped::Transposed { name: "blk.1.time_mix_w2.weight".into() });
        assert_eq!(v6.map("rwkv.blocks.1.feed_forward.receptance.weight").unwrap(), t("blk.1.channel_mix_receptance.weight"));
        assert_eq!(v6.map("head.weight").unwrap(), t("output.weight"));
        // Authors' original .pth layout (BlinkDL repos, no config.json): same GGUF names.
        let v7p = Plan::from_config(&json!({"model_type": "rwkv7", "hidden_size": 768, "num_hidden_layers": 12, "head_dim": 64, "intermediate_size": 3072})).unwrap();
        for (hf, gguf) in [
            ("emb.weight", "token_embd.weight"),
            ("ln_out.weight", "output_norm.weight"),
            ("head.weight", "output.weight"),
            ("blocks.0.ln0.weight", "token_embd_norm.weight"),
            ("blocks.1.ln1.bias", "blk.1.attn_norm.bias"),
            ("blocks.1.ln2.weight", "blk.1.attn_norm_2.weight"),
            ("blocks.1.att.ln_x.weight", "blk.1.time_mix_ln.weight"),
            ("blocks.1.att.w0", "blk.1.time_mix_w0.weight"),
            ("blocks.1.att.x_r", "blk.1.time_mix_lerp_r.weight"),
            ("blocks.1.att.r_k", "blk.1.time_mix_r_k.weight"),
            ("blocks.1.ffn.x_k", "blk.1.channel_mix_lerp_k.weight"),
        ] {
            assert_eq!(v7p.map(hf).unwrap(), t(gguf), "{hf}");
        }
        // authors projections are stored transposed ([in, out]); the convert step transposes them back
        assert_eq!(v7p.map("blocks.1.att.w1").unwrap(), Mapped::Transposed { name: "blk.1.time_mix_w1.weight".into() });
        assert_eq!(v7p.map("blocks.1.att.key.weight").unwrap(), t("blk.1.time_mix_key.weight"));
        assert_eq!(v7p.map("blocks.1.att.output.weight").unwrap(), t("blk.1.time_mix_output.weight"));
        assert_eq!(v7p.map("blocks.1.ffn.key.weight").unwrap(), t("blk.1.channel_mix_key.weight"));
        assert_eq!(v7p.map("blocks.1.ffn.value.weight").unwrap(), t("blk.1.channel_mix_value.weight"));
        let v6p = Plan::from_config(&json!({"model_type": "rwkv6", "hidden_size": 2048, "num_hidden_layers": 24, "head_size": 64, "rescale_every": 6})).unwrap();
        for (hf, gguf) in [
            ("emb.weight", "token_embd.weight"),
            ("blocks.0.ln0.weight", "token_embd_norm.weight"),
            ("blocks.1.ln1.weight", "blk.1.attn_norm.weight"),
            ("blocks.1.att.time_maa_r", "blk.1.time_mix_lerp_r.weight"),
            ("blocks.1.att.time_decay", "blk.1.time_mix_decay.weight"),
            ("blocks.1.att.time_first", "blk.1.time_mix_first.weight"),
            ("blocks.1.att.time_faaaa", "blk.1.time_mix_first.weight"),
            ("blocks.1.ffn.time_mix_k", "blk.1.channel_mix_lerp_k.weight"),
        ] {
            assert_eq!(v6p.map(hf).unwrap(), t(gguf), "{hf}");
        }
        // Values, not names: the released RWKV-6 configs decide these.
        let u32_of = |plan: &Plan, k: &str| match plan.meta.iter().find(|(n, _)| n == k).map(|(_, v)| v) {
            Some(Meta::U32(v)) => Some(*v),
            _ => None,
        };
        assert_eq!(u32_of(&v6, "rwkv6.rescale_every_n_layers"), Some(0), "own files keep checkpoint weights unscaled (no halving); llama.cpp files carry 6");
        assert_eq!(u32_of(&v6, "rwkv6.wkv.head_size"), Some(16));
        assert_eq!(u32_of(&v7, "rwkv7.rescale_every_n_layers"), Some(0), "RWKV-7 has no rescale");
        let v6_real = Plan::from_config(&json!({"model_type": "rwkv6", "hidden_size": 2048, "num_hidden_layers": 24, "head_size": 64, "head_size_divisor": 8, "rescale_every": 6, "layer_norm_epsilon": 1e-5})).unwrap();
        assert_eq!(u32_of(&v6_real, "rwkv6.rescale_every_n_layers"), Some(0));
        assert_eq!(u32_of(&v6_real, "rwkv6.feed_forward_length"), Some(7168), "3.5 * hidden rounded to 32 (llama.cpp converter rule)");
    }

    #[test]
    fn bailing_moe_gqa_shared_dense_and_tensor_names() {
        let mut cfg = base("bailing_moe");
        cfg["num_hidden_layers"] = json!(3);
        cfg["num_experts"] = json!(8);
        cfg["num_experts_per_tok"] = json!(2);
        cfg["num_shared_experts"] = json!(1);
        cfg["first_k_dense_replace"] = json!(1);
        cfg["routed_scaling_factor"] = json!(2.5);
        cfg["scoring_func"] = json!("sigmoid");
        let plan = Plan::from_config(&cfg).unwrap();
        assert_eq!(plan.arch, "bailing_moe");
        assert_eq!(plan.moe_layers, vec![false, true, true]);
        assert!(matches!(
            plan.meta.iter().find(|(k, _)| k == "bailing_moe.leading_dense_block_count"),
            Some((_, Meta::U32(1)))
        ));
        assert!(matches!(
            plan.meta.iter().find(|(k, _)| k == "bailing_moe.expert_gating_func"),
            Some((_, Meta::U32(2)))
        ));
        assert_eq!(
            plan.map("model.word_embeddings.weight").unwrap(),
            Mapped::Tensor { name: "token_embd.weight".into(), add: 0.0 }
        );
        assert_eq!(
            plan.map("model.layers.0.attention.query_key_value.weight").unwrap(),
            Mapped::Tensor { name: "blk.0.attn_qkv.weight".into(), add: 0.0 }
        );
        assert_eq!(
            plan.map("model.layers.0.attention.query_layernorm.weight").unwrap(),
            Mapped::Tensor { name: "blk.0.attn_q_norm.weight".into(), add: 0.0 }
        );
        assert_eq!(
            plan.map("model.layers.1.mlp.gate.expert_bias").unwrap(),
            Mapped::Tensor { name: "blk.1.exp_probs_b.bias".into(), add: 0.0 }
        );
    }

    #[test]
    fn qwen_omni_thinker_and_dspine_plan_mapping() {
        let mut omni = base("qwen3_omni_moe_text");
        omni["num_experts"] = json!(4);
        omni["num_experts_per_tok"] = json!(2);
        let omni_plan = Plan::from_config(&omni).unwrap();
        assert_eq!(omni_plan.arch, "qwen3moe");
        assert_eq!(
            omni_plan.map("thinker.model.embed_tokens.weight").unwrap(),
            Mapped::Tensor { name: "token_embd.weight".into(), add: 0.0 }
        );
        assert_eq!(
            omni_plan.map("thinker.lm_head.weight").unwrap(),
            Mapped::Tensor { name: "output.weight".into(), add: 0.0 }
        );
        assert_eq!(omni_plan.map("talker.model.embed_tokens.weight").unwrap(), Mapped::Skip);
        assert_eq!(omni_plan.map("token2wav.flow.weight").unwrap(), Mapped::Skip);
        assert_eq!(omni_plan.map("thinker.audio_tower.conv1.weight").unwrap(), Mapped::Skip);

        let dspine_cfg = json!({
            "architectures": ["DSpineDraftModel"],
            "model_type": "qwen3",
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "vocab_size": 100,
            "block_size": 8,
            "num_target_layers": 4,
            "sliding_window": 32,
            "code_bridge_second_pass": { "mode": "serial_table", "first_exact": 1, "head_topk": 4 },
            "dflash_config": {
                "mask_token_id": 99,
                "target_layer_ids": [0, 3],
                "draft_block_causal": true,
                "selected_prefix_terminal": false,
                "selected_prefix_feature_writes": true,
                "selected_prefix_feature_write_mode": "independent",
                "selected_prefix_feature_layers": [1, 2],
                "selected_prefix_code_bridge": { "code_size": 16, "rank": 8, "eps": 1e-6 }
            }
        });
        let dp = Plan::from_config(&dspine_cfg).unwrap();
        assert_eq!(dp.arch, "dspine");
        assert_eq!(dp.map("fc.weight").unwrap(), Mapped::Tensor { name: "dspine.fc.weight".into(), add: 0.0 });
        assert_eq!(dp.map("selected_prefix_bridge.codebook").unwrap(), Mapped::Tensor { name: "dspine.bridge.codebook".into(), add: 0.0 });
        assert_eq!(dp.map("draft_block_causal_version").unwrap(), Mapped::Skip);
    }

    #[test]
    fn rwkv6qwen2_plan_maps_qrkv_tensors() {
        // QRWKV (recursal/QRWKV6-7B-Base shape): RWKV-6 time mixing over GQA key/value widths,
        // a full gate projection, and a Qwen2-style silu/gate/up MLP.
        let cfg = json!({
            "model_type": "rwkv6qwen2", "hidden_size": 128, "num_hidden_layers": 2,
            "num_attention_heads": 4, "num_key_value_heads": 1, "intermediate_size": 256,
            "rms_norm_eps": 1e-6, "vocab_size": 1000, "attention_bias": true,
            "lora_rank_tokenshift": 32, "lora_rank_decay": 64, "gate_rank_type": 1,
            "balance_state": true, "groupnorm_att": false, "hidden_act": "silu",
        });
        let p = Plan::from_config(&cfg).unwrap();
        assert_eq!(p.arch, "rwkv6qwen2");
        let t = |n: &str| Mapped::Tensor { name: n.into(), add: 0.0 };
        for (hf, gguf) in [
            ("model.embed_tokens.weight", "token_embd.weight"),
            ("model.norm.weight", "output_norm.weight"),
            ("lm_head.weight", "output.weight"),
            ("model.layers.1.input_layernorm.weight", "blk.1.attn_norm.weight"),
            ("model.layers.1.post_attention_layernorm.weight", "blk.1.ffn_norm.weight"),
            ("model.layers.1.self_attn.q_proj.weight", "blk.1.time_mix_receptance.weight"),
            ("model.layers.1.self_attn.k_proj.weight", "blk.1.time_mix_key.weight"),
            ("model.layers.1.self_attn.v_proj.weight", "blk.1.time_mix_value.weight"),
            ("model.layers.1.self_attn.gate.weight", "blk.1.time_mix_gate.weight"),
            ("model.layers.1.self_attn.time_maa_r", "blk.1.time_mix_lerp_r.weight"),
            ("model.layers.1.self_attn.time_decay", "blk.1.time_mix_decay.weight"),
            ("model.layers.1.mlp.gate_proj.weight", "blk.1.ffn_gate.weight"),
            ("model.layers.1.mlp.up_proj.weight", "blk.1.ffn_up.weight"),
            ("model.layers.1.mlp.down_proj.weight", "blk.1.ffn_down.weight"),
            ("model.layers.1.self_attn.time_first", "blk.1.time_mix_first.weight"),
        ] {
            assert_eq!(p.map(hf).unwrap(), t(gguf), "{hf}");
        }
        // values, not names: kv width, head size and balance flag follow the released config
        let u32_of = |k: &str| match p.meta.iter().find(|(n, _)| n == k).map(|(_, v)| v) {
            Some(Meta::U32(v)) => Some(*v),
            _ => None,
        };
        assert_eq!(u32_of("rwkv6qwen2.attention.head_count_kv"), Some(1));
        assert_eq!(u32_of("rwkv6qwen2.wkv.head_size"), Some(32));
        assert!(p.meta.iter().any(|(k, v)| k == "rwkv6qwen2.rwkv.balance_state" && matches!(v, Meta::Bool(true))));
    }


    #[test]
    fn lfm3_minicpm5_nanbeige_and_nemotron35_plans_are_supported() {
        let lfm3 = json!({
            "model_type": "lfm3",
            "hidden_size": 128,
            "intermediate_size": 384,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "vocab_size": 1000,
            "conv_L_cache": 7,
            "conv_bias": false,
            "sliding_window": 256,
            "use_sandwich_norm": true,
            "layer_types": ["conv", "full_attention", "sliding_attention", "conv"],
            "rope_parameters": {
                "full_attention": {"rope_type": "default", "rope_theta": 1_000_000.0, "partial_rotary_factor": 0.5},
                "sliding_attention": {"rope_type": "default", "rope_theta": 10_000.0}
            }
        });
        let p_lfm3 = Plan::from_config(&lfm3).unwrap();
        assert_eq!(p_lfm3.arch, "lfm2");
        assert_eq!(p_lfm3.kinds, b"CASC");
        let meta_lfm3 = |k: &str| p_lfm3.meta.iter().find(|(n, _)| n == k).map(|(_, v)| v);
        assert!(matches!(meta_lfm3("lfm2.feed_forward_length"), Some(Meta::U32(384))));
        assert!(matches!(meta_lfm3("lfm2.shortconv.kernel"), Some(Meta::U32(7))));
        assert!(matches!(meta_lfm3("lfm2.attention.sliding_window"), Some(Meta::U32(256))));
        assert!(matches!(meta_lfm3("lfm2.rope.freq_base_swa"), Some(Meta::F32(v)) if (*v - 10_000.0).abs() < 1e-3));
        assert!(matches!(meta_lfm3("lfm2.rope.dimension_count"), Some(Meta::U32(32))));
        assert!(matches!(meta_lfm3("lfm2.rope.dimension_count_swa"), Some(Meta::U32(32))));
        assert!(p_lfm3.synthesized.iter().any(|(n, v)| n == "rope_freqs.weight" && v.len() == 16 && v[0] == 1.0 && v[8] > 1e20));
        assert_eq!(p_lfm3.map("model.layers.1.post_operator_norm.weight").unwrap(), Mapped::Tensor { name: "blk.1.post_attention_norm.weight".into(), add: 0.0 });
        assert_eq!(p_lfm3.map("model.layers.1.post_ffn_norm.weight").unwrap(), Mapped::Tensor { name: "blk.1.post_ffw_norm.weight".into(), add: 0.0 });
        assert_eq!(p_lfm3.map("model.layers.1.self_attn.gate_proj.weight").unwrap(), Mapped::Tensor { name: "blk.1.attn_gate.weight".into(), add: 0.0 });

        let minicpm5 = json!({
            "model_type": "minicpm5_moe",
            "hidden_size": 128,
            "intermediate_size": 512,
            "moe_intermediate_size": 64,
            "num_hidden_layers": 3,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "vocab_size": 1000,
            "n_routed_experts": 8,
            "n_shared_experts": 1,
            "num_experts_per_tok": 2,
            "first_k_dense_replace": 1,
            "routed_scaling_factor": 3.66,
            "norm_topk_prob": true,
            "use_gated_attention": true,
            "rope_theta": 5_000_000.0,
            "tie_word_embeddings": false
        });
        let p_mcpm5 = Plan::from_config(&minicpm5).unwrap();
        assert_eq!(p_mcpm5.arch, "glm4moe");
        assert_eq!(p_mcpm5.moe_layers, vec![false, true, true]);
        assert!(p_mcpm5.meta.iter().any(|(n, v)| n == "glm4moe.expert_gating_func" && matches!(v, Meta::U32(2))));
        assert!(p_mcpm5.meta.iter().any(|(n, v)| n == "glm4moe.expert_shared_count" && matches!(v, Meta::U32(1))));
        assert_eq!(p_mcpm5.map("model.layers.0.mlp.gate_proj.weight").unwrap(), Mapped::Tensor { name: "blk.0.ffn_gate.weight".into(), add: 0.0 });
        assert_eq!(p_mcpm5.map("model.layers.1.mlp.gate.e_score_correction_bias").unwrap(), Mapped::Tensor { name: "blk.1.exp_probs_b.bias".into(), add: 0.0 });

        let nanbeige = json!({
            "model_type": "llama",
            "hidden_size": 256,
            "intermediate_size": 512,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "kv_channels": 64,
            "vocab_size": 1000,
            "max_position_embeddings": 524288
        });
        let p_nb = Plan::from_config(&nanbeige).unwrap();
        assert_eq!(p_nb.arch, "llama");

        let nemotron35 = json!({
            "model_type": "nemotron_h",
            "hidden_size": 128,
            "intermediate_size": 256,
            "moe_intermediate_size": 64,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "mamba_num_heads": 4,
            "mamba_head_dim": 32,
            "ssm_state_size": 16,
            "n_routed_experts": 8,
            "num_experts_per_tok": 2,
            "moe_shared_expert_intermediate_size": 64,
            "num_nextn_predict_layers": 1,
            "vocab_size": 1000,
            "layers_block_type": ["mamba", "moe", "attention", "moe"],
            "mtp_layers_block_type": ["attention"]
        });
        let p_nem = Plan::from_config(&nemotron35).unwrap();
        assert_eq!(p_nem.arch, "nemotron_h_moe");
        assert_eq!(p_nem.kinds, b"ME*E");
    }

    /// The released Nemotron-H repositories (fetched configs, December 2026): the plan must
    /// derive the same block kinds, architecture name and head geometry from each config.
    /// Three gated repositories (Nemotron-H-8B/47B/56B) could not be fetched anonymously.
    #[test]
    #[allow(clippy::type_complexity)]
    fn released_nemotron_h_configs_plan_with_their_real_values() {
        // (repo, pattern, arch, heads, kv, head_dim, mamba_num_heads, mamba_head_dim, experts, per_tok)
        // (repo, pattern, arch, heads, kv, head_dim, mamba_num_heads, mamba_head_dim, experts, per_tok,
        //  hidden, intermediate, moe_intermediate, moe_shared_intermediate)
        let cases: &[(&str, &str, &str, u64, u64, u64, u64, u64, u64, u64, u64, u64, Option<u64>, Option<u64>)] = &[
            (
                "NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
                "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME",
                "nemotron_h_moe", 32, 2, 128, 64, 64, 128, 6, 2688, 1856, Some(1856), Some(3712),
            ),
            (
                "NVIDIA-Nemotron-3-Super-120B-A12B-BF16",
                "MEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEMEM*EMEMEMEM*EMEMEMEMEM*EMEMEMEMEM*EMEMEMEMEM*EMEMEMEM*EMEMEMEME",
                "nemotron_h_moe", 32, 2, 128, 128, 64, 512, 22, 4096, 2688, Some(2688), Some(5376),
            ),
            (
                "NVIDIA-Nemotron-Nano-9B-v2",
                "M-M-M-MM-M-M-M*-M-M-M*-M-M-M-M*-M-M-M-M*-M-MM-M-M-M-M-M-",
                "nemotron_h", 40, 8, 128, 128, 80, 0, 0, 4480, 15680, None, None,
            ),
        ];
        for (repo, pattern, arch, heads, kv, head_dim, m_heads, m_dim, experts, per_tok, hidden, intermediate, moe_ff, moe_shared_ff) in cases {
            let mut cfg = json!({
                "model_type": "nemotron_h",
                "hidden_size": hidden,
                "intermediate_size": intermediate,
                "num_attention_heads": heads,
                "num_key_value_heads": kv,
                "head_dim": head_dim,
                "mamba_num_heads": m_heads,
                "mamba_head_dim": m_dim,
                "ssm_state_size": 128,
                "n_routed_experts": experts,
                "num_experts_per_tok": per_tok,
                "vocab_size": 131072,
                "hybrid_override_pattern": pattern,
            });
            if let Some(v) = moe_ff {
                cfg["moe_intermediate_size"] = json!(v);
            }
            if let Some(v) = moe_shared_ff {
                cfg["moe_shared_expert_intermediate_size"] = json!(v);
            }
            let plan = Plan::from_config(&cfg).unwrap_or_else(|e| panic!("{repo}: {e}"));
            assert_eq!(plan.arch, *arch, "{repo}");
            assert_eq!(&plan.kinds, pattern.as_bytes(), "{repo}: block kinds");
            let get = |k: &str| {
                plan.meta
                    .iter()
                    .find(|(n, _)| n == k)
                    .map(|(_, v)| v.clone())
                    .unwrap_or_else(|| panic!("{repo}: missing {k}"))
            };
            assert!(matches!(get(&format!("{arch}.attention.head_count")), Meta::U32(v) if v as u64 == *heads), "{repo}");
            assert!(matches!(get(&format!("{arch}.attention.head_count_kv")), Meta::U32(v) if v as u64 == *kv), "{repo}");
            assert!(matches!(get(&format!("{arch}.attention.key_length")), Meta::U32(v) if v as u64 == *head_dim), "{repo}");
        }
        // NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4 names the blocks in layers_block_type.
        let lightning = json!({
            "model_type": "nemotron_h",
            "hidden_size": 2688,
            "intermediate_size": 1856,
            "num_attention_heads": 32,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "mamba_num_heads": 64,
            "mamba_head_dim": 64,
            "ssm_state_size": 128,
            "n_routed_experts": 128,
            "num_experts_per_tok": 6,
            "moe_intermediate_size": 1856,
            "moe_shared_expert_intermediate_size": 1856,
            "vocab_size": 131072,
            "layers_block_type": ["mamba", "moe", "mamba", "moe", "mamba", "attention", "moe"],
        });
        let plan = Plan::from_config(&lightning).unwrap();
        assert_eq!(plan.arch, "nemotron_h_moe");
        assert_eq!(plan.kinds, b"MEMEM*E");
    }

    #[test]
    fn nanbeige43_3b_looped_and_deepseek_v41_plans_are_supported() {
        let nb3b = json!({
            "architectures": ["NanbeigeForCausalLM"],
            "model_type": "nanbeige",
            "hidden_size": 256,
            "intermediate_size": 512,
            "num_hidden_layers": 22,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "vocab_size": 1000,
            "max_position_embeddings": 524288,
            "num_loops": 2,
            "skip_loop_final_norm": false,
            "loop_loss_weights": []
        });
        let p_nb = Plan::from_config(&nb3b).unwrap();
        assert_eq!(p_nb.arch, "nanbeige");
        assert!(p_nb.meta.iter().any(|(k, v)| k == "nanbeige.num_loops" && matches!(v, Meta::U32(2))));
        assert!(p_nb.meta.iter().any(|(k, v)| k == "nanbeige.skip_loop_final_norm" && matches!(v, Meta::Bool(false))));

        let unsupported = json!({
            "model_type": "nanbeige",
            "hidden_size": 256,
            "intermediate_size": 512,
            "num_hidden_layers": 22,
            "num_attention_heads": 4,
            "loop_share_kv": true,
            "vocab_size": 1000
        });
        assert!(Plan::from_config(&unsupported).is_err());

        let v41 = json!({
            "model_type": "deepseek_v41_text",
            "hidden_size": 32,
            "num_attention_heads": 4,
            "num_hidden_layers": 3,
            "head_dim": 16,
            "vocab_size": 1000,
            "moe_intermediate_size": 16,
            "n_routed_experts": 4,
            "num_experts_per_tok": 2,
            "scoring_func": "sqrtsoftplus",
            "hc_mult": 4,
            "engram_layer_ids": [1],
            "compress_ratios": [128, 4, 128]
        });
        let p_v41 = Plan::from_config(&v41).unwrap();
        assert_eq!(p_v41.arch, "deepseek4");
    }

    #[test]
    fn kolibri1_and_youtu_llm_plans_and_tensors() {
        let youtu = json!({
            "model_type": "youtu_llm",
            "hidden_size": 32,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "num_hidden_layers": 2,
            "intermediate_size": 64,
            "kv_lora_rank": 8,
            "qk_nope_head_dim": 8,
            "qk_rope_head_dim": 4,
            "v_head_dim": 8,
            "vocab_size": 1000
        });
        let p_youtu = Plan::from_config(&youtu).unwrap();
        assert_eq!(p_youtu.arch, "deepseek2");
        assert_eq!(
            p_youtu.map("model.layers.0.self_attn.kv_a_proj_with_mqa.weight").unwrap(),
            Mapped::Tensor { name: "blk.0.attn_kv_a_mqa.weight".into(), add: 0.0 }
        );

        let kolibri = json!({
            "architectures": ["Kolibri1ForCausalLM"],
            "model_type": "kolibri1",
            "hidden_size": 64,
            "num_hidden_layers": 5,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "rms_norm_eps": 1e-6,
            "vocab_size": 1000,
            "rope_theta": 10000.0,
            "num_experts": 8,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 32,
            "shared_expert_intermediate_size": 32,
            "norm_topk_prob": false,
            "sliding_window": 513,
            "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
            "tie_word_embeddings": false
        });
        let p_k = Plan::from_config(&kolibri).unwrap();
        assert_eq!(p_k.arch, "kolibri1");
        let meta = |key: &str| p_k.meta.iter().find(|(k, _)| k == key).map(|(_, v)| v);
        assert!(matches!(meta("kolibri1.attention.sliding_window"), Some(Meta::U32(513))));
        assert!(matches!(meta("kolibri1.expert_gating_func"), Some(Meta::U32(2))));
        assert!(matches!(meta("kolibri1.expert_weights_norm"), Some(Meta::Bool(false))));
        assert!(matches!(
            meta("kolibri1.rope.layer_flags"),
            Some(Meta::Bools(flags)) if flags == &[true, true, true, true, false]
        ));
        assert_eq!(
            p_k.map("model.layers.0.post_attn_norm.weight").unwrap(),
            Mapped::Tensor { name: "blk.0.post_attention_norm.weight".into(), add: 0.0 }
        );
        assert_eq!(
            p_k.map("model.layers.0.post_attention_layernorm.weight").unwrap(),
            Mapped::Tensor { name: "blk.0.ffn_norm.weight".into(), add: 0.0 }
        );
        assert_eq!(
            p_k.map("model.layers.0.post_ffn_norm.weight").unwrap(),
            Mapped::Tensor { name: "blk.0.post_ffw_norm.weight".into(), add: 0.0 }
        );
        assert_eq!(
            p_k.map("model.layers.0.mlp.expert_bias").unwrap(),
            Mapped::Tensor { name: "blk.0.exp_probs_b.bias".into(), add: 0.0 }
        );
        assert_eq!(
            p_k.map("model.layers.0.mlp.shared_experts.up_proj.weight").unwrap(),
            Mapped::Tensor { name: "blk.0.ffn_up_shexp.weight".into(), add: 0.0 }
        );
    }

    #[test]
    fn released_moe_configs_plan() {
        // the exact config.json of every released variant checkpoint of these families
        // (rust/engine/testdata/real_configs, found by Hub search `filter=<model_type>` sorted by
        // downloads plus the open unsloth copy of the gated Maverick): the plan must accept each,
        // name the right GGUF arch, and carry the values that decide the result. Expectations are
        // taken from the config fields and the authors'/transformers' routing rules, not from the plan.
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../engine/testdata/real_configs");
        let families: &[(&str, &str, u32, Option<f64>)] = &[
            // (file, arch, gating func (1 softmax, 2 sigmoid, 3 SparseMixer), routed scale if the config names one)
            ("dots1.json", "dots1", 2, Some(2.5)),
            ("dots1-base.json", "dots1", 2, Some(2.5)),
            ("ernie4_5_moe.json", "ernie4_5moe", 1, None),
            ("ernie-300B.json", "ernie4_5moe", 1, None),
            ("ernie-thinking.json", "ernie4_5moe", 1, None),
            ("exaone_moe.json", "exaone_moe", 2, Some(2.5)),
            ("exaone-750b.json", "exaone_moe", 2, None),
            ("exaone-dummy.json", "exaone_moe", 2, None),
            ("hunyuan_v1_moe.json", "hunyuan-moe", 1, None),
            ("llama4.json", "llama4", 2, None),
            ("llama4-maverick.json", "llama4", 2, None),
            ("phimoe.json", "phimoe", 3, None),
            ("phimoe-tiny.json", "phimoe", 3, None),
            ("phimoe-mini.json", "phimoe", 3, None),
            ("xverse_moe.json", "xverse_moe", 1, None),
            ("xverse-a36b.json", "xverse_moe", 1, None),
        ];
        for (file, arch, gating, scale) in families {
            let text = std::fs::read_to_string(dir.join(file)).unwrap_or_else(|e| panic!("{file}: {e}"));
            let cfg: Value = serde_json::from_str(&text).unwrap();
            // the native entry flattens a multimodal wrapper to its text_config first (convert.rs flatten_text_config)
            let cfg = cfg.get("text_config").cloned().unwrap_or(cfg);
            let plan = Plan::from_config(&cfg).unwrap_or_else(|e| panic!("{file}: {e}"));
            assert_eq!(plan.arch, *arch, "{file}: arch");
            let m = |key: &str| plan.meta.iter().find(|(k, _)| k == key).map(|(_, v)| v);
            let u = |key: &str| match m(key) {
                Some(Meta::U32(v)) => Some(*v as u64),
                _ => None,
            };
            let cnum = |k: &str| cfg.get(k).and_then(Value::as_u64);
            let chead_dim = cnum("head_dim").unwrap_or_else(|| {
                cfg["hidden_size"].as_u64().unwrap() / cfg["num_attention_heads"].as_u64().unwrap()
            });
            assert_eq!(u(&format!("{arch}.attention.head_count")), cnum("num_attention_heads"), "{file}: heads");
            assert_eq!(
                u(&format!("{arch}.attention.head_count_kv")),
                Some(cnum("num_key_value_heads").unwrap_or_else(|| cfg["num_attention_heads"].as_u64().unwrap())),
                "{file}: kv heads"
            );
            assert_eq!(u(&format!("{arch}.attention.key_length")), Some(chead_dim), "{file}: head_dim");
            let experts = cnum("num_experts")
                .or_else(|| cnum("num_local_experts"))
                .or_else(|| cnum("n_routed_experts"))
                .or_else(|| cnum("moe_num_experts"))
                .unwrap();
            assert_eq!(u(&format!("{arch}.expert_count")), Some(experts), "{file}: experts");
            // gating: phimoe writes SparseMixer (3); softmax families write 1 or nothing (loader default is softmax)
            match gating {
                3 => assert!(matches!(m(&format!("{arch}.expert_gating_func")), Some(Meta::U32(3))), "{file}: gating"),
                g => assert!(
                    matches!(m(&format!("{arch}.expert_gating_func")), Some(Meta::U32(v)) if v == g) || (g == &1 && m(&format!("{arch}.expert_gating_func")).is_none()),
                    "{file}: gating"
                ),
            }
            if let Some(s) = scale {
                assert!(
                    matches!(m(&format!("{arch}.expert_weights_scale")), Some(Meta::F32(v)) if (*v as f64 - s).abs() < 1e-6),
                    "{file}: routed scale"
                );
            }
            // per-layer sliding windows (K-EXAONE 2.0): full-attention layers are 0, sliding layers carry their window
            if let Some(windows) = cfg.get("sliding_windows").and_then(Value::as_array) {
                let types: Vec<&str> = cfg["layer_types"].as_array().unwrap().iter().filter_map(Value::as_str).collect();
                let want: Vec<u32> = windows
                    .iter()
                    .enumerate()
                    .map(|(i, w)| if types.get(i) == Some(&"full_attention") { 0 } else { w.as_u64().unwrap() as u32 })
                    .collect();
                assert!(
                    matches!(m(&format!("{arch}.attention.sliding_windows")), Some(Meta::U32s(v)) if *v == want),
                    "{file}: sliding_windows"
                );
            }
            // llama4 chunk + temperature + QK norm follow the text config fields
            if *arch == "llama4" {
                assert_eq!(u("llama4.attention.chunk_size"), cnum("attention_chunk_size"), "{file}: chunk");
                assert!(
                    matches!(m("llama4.attention.temperature_beta"), Some(Meta::F32(v)) if (*v as f64 - cfg["attn_scale"].as_f64().unwrap()).abs() < 1e-6),
                    "{file}: temperature beta"
                );
                assert_eq!(u("llama4.attention.temperature_context"), cnum("floor_scale"), "{file}: temperature context");
                assert!(
                    matches!(m("llama4.attention.qk_norm_after_rope"), Some(Meta::Bool(b)) if *b == cfg["use_qk_norm"].as_bool().unwrap()),
                    "{file}: qk norm"
                );
            }
        }
    }

    #[test]
    fn hunyuan_moe_per_layer_list_config() {
        // the released Hunyuan-A13B config carries moe_topk / moe_intermediate_size / num_shared_expert as uniform per-layer lists
        let cfg = json!({
            "architectures": ["HunYuanMoEV1ForCausalLM"],
            "model_type": "hunyuan_v1_moe",
            "hidden_size": 512,
            "num_hidden_layers": 3,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "intermediate_size": 256,
            "moe_intermediate_size": [256, 256, 256],
            "num_experts": 8,
            "moe_topk": [2, 2, 2],
            "num_shared_expert": [1, 1, 1],
            "rms_norm_eps": 1e-5,
            "vocab_size": 1000,
            "use_qk_norm": true,
            "tie_word_embeddings": true
        });
        let plan = Plan::from_config(&cfg).unwrap();
        assert_eq!(plan.arch, "hunyuan-moe");
        let meta = |key: &str| plan.meta.iter().find(|(k, _)| k == key).map(|(_, v)| v);
        assert!(matches!(meta("hunyuan-moe.expert_used_count"), Some(Meta::U32(2))));
        assert!(matches!(meta("hunyuan-moe.expert_feed_forward_length"), Some(Meta::U32(256))));
        assert!(matches!(meta("hunyuan-moe.expert_shared_count"), Some(Meta::U32(1))));
        assert!(matches!(meta("hunyuan-moe.expert_shared_feed_forward_length"), Some(Meta::U32(256))));
        // a non-uniform per-layer list is refused by name instead of silently falling back
        let mut bad = cfg.clone();
        bad["moe_topk"] = json!([2, 3, 2]);
        let err = match Plan::from_config(&bad) { Ok(_) => panic!("non-uniform moe_topk must be refused"), Err(e) => e };
        assert!(err.contains("moe_topk"), "{err}");
    }

    #[test]
    fn ergo_plan_and_tensors() {
        let ergo = json!({
            "architectures": ["ErgoForCausalLM"],
            "model_type": "ergo",
            "hidden_size": 32,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "first_dense_intermediate_size": 48,
            "num_dense_blocks": 1,
            "moe_intermediate_size": 16,
            "shared_intermediate_size": 24,
            "num_experts": 8,
            "num_experts_per_tok": 2,
            "moe_routed_scaling_factor": 2.5,
            "rms_norm_eps": 1e-12,
            "rope_theta": 1_000_000.0,
            "sliding_window": 512,
            "global_attention_every_n_layers": 4,
            "global_attention_scale": 1.5,
            "vocab_size": 1000
        });
        let p = Plan::from_config(&ergo).unwrap();
        assert_eq!(p.arch, "ergo");
        assert!(!p.gated);
        assert_eq!(p.moe_layers, vec![false, true, true, true]);
        let meta = |key: &str| p.meta.iter().find(|(k, _)| k == key).map(|(_, v)| v);
        assert!(matches!(
            meta("ergo.feed_forward_length"),
            Some(Meta::U32s(v)) if v == &[48, 16, 16, 16]
        ));
        assert!(matches!(
            meta("ergo.rope.layer_flags"),
            Some(Meta::Bools(flags)) if flags == &[true, true, true, false]
        ));
        assert!(matches!(
            meta("ergo.attention.sliding_window_pattern"),
            Some(Meta::Bools(flags)) if flags == &[true, true, true, false]
        ));
        assert!(matches!(meta("ergo.attention.global_scale"), Some(Meta::F32(s)) if (*s - 1.5).abs() < 1e-6));
        assert!(matches!(meta("ergo.expert_gating_func"), Some(Meta::U32(2))));
        assert!(matches!(meta("ergo.expert_weights_norm"), Some(Meta::Bool(true))));
        assert!(matches!(meta("ergo.expert_weights_scale"), Some(Meta::F32(s)) if (*s - 2.5).abs() < 1e-6));
        assert!(matches!(meta("ergo.expert_shared_feed_forward_length"), Some(Meta::U32(24))));

        for (src, dst) in [
            ("model.layers.0.self_attn.qkv_proj.weight", "blk.0.attn_qkv.weight"),
            ("model.layers.0.post_attention_layernorm.weight", "blk.0.post_attention_norm.weight"),
            ("model.layers.0.pre_feedforward_layernorm.weight", "blk.0.ffn_norm.weight"),
            ("model.layers.0.post_feedforward_layernorm.weight", "blk.0.post_ffw_norm.weight"),
            ("model.layers.0.attention_residual_gate.weight", "blk.0.attn_res_gate.weight"),
            ("model.layers.0.feedforward_residual_gate.weight", "blk.0.ffn_res_gate.weight"),
            ("model.layers.1.mlp.gate.linear.weight", "blk.1.ffn_gate_inp.weight"),
            ("model.layers.1.mlp.gate.e_score_correction_bias", "blk.1.exp_probs_b.bias"),
            ("model.layers.1.mlp.experts.post_expert_norm.weight", "blk.1.ffn_post_exp_norm.weight"),
            ("model.layers.1.mlp.shared_experts.norm.weight", "blk.1.ffn_shexp_norm.weight"),
        ] {
            assert_eq!(p.map(src).unwrap(), Mapped::Tensor { name: dst.into(), add: 0.0 }, "{src}");
        }
        assert_eq!(
            p.map("model.layers.1.mlp.experts.up_proj").unwrap(),
            Mapped::Fused { layer: 1, part: "experts_up_t".into() }
        );
        assert_eq!(
            p.map("model.layers.1.mlp.experts.down_proj").unwrap(),
            Mapped::Fused { layer: 1, part: "experts_output_t".into() }
        );
    }
}
