//! Configuration of a Qwen3-TTS checkpoint, parsed from its `config.json`.
//!
//! The kind of a checkpoint is recognised from `config.json` alone:
//! `model_type == "qwen3_tts"` together with a `talker_config` object. Every
//! other file (an ordinary text checkpoint, a GGUF) is not a TTS model and the
//! engine starts it exactly as before; `recognise` answers `None` for those.

use serde_json::Value;
use std::collections::BTreeMap;

/// Which of the three Qwen3-TTS variants a checkpoint is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TtsKind {
    /// Preset speakers, optional instruction (1.7B only; 0.6B ignores it).
    CustomVoice,
    /// Voice design from a text instruction, no preset speaker.
    VoiceDesign,
    /// Voice cloning from a reference clip plus transcript (Base).
    Base,
}

impl TtsKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            TtsKind::CustomVoice => "custom_voice",
            TtsKind::Base => "base",
            TtsKind::VoiceDesign => "voice_design",
        }
    }
}

/// Talker transformer dimensions (`talker_config`).
#[derive(Clone, Debug)]
pub struct TalkerConfig {
    pub hidden: usize,
    pub intermediate: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub eps: f32,
    pub rope_theta: f64,
    /// M-RoPE section split of the head dimension, e.g. [24, 20, 20].
    pub mrope_section: [usize; 3],
    pub text_hidden: usize,
    pub text_vocab: usize,
    /// Codec embedding rows: the 2048 codebooks plus the special codec ids.
    pub vocab: usize,
    pub num_code_groups: usize,
    /// Text positions advance by this many units per second of audio in the
    /// reference (kept for parity; generation uses unit steps, see `prompt`).
    pub position_id_per_seconds: usize,
    pub codec_bos: u32,
    pub codec_eos: u32,
    pub codec_pad: u32,
    pub codec_think: u32,
    pub codec_nothink: u32,
    pub codec_think_bos: u32,
    pub codec_think_eos: u32,
    /// Language name (lowercase) to codec language id.
    pub languages: BTreeMap<String, u32>,
    /// Preset speaker name (lowercase) to codec embedding row.
    pub speakers: BTreeMap<String, u32>,
    /// Speakers restricted to a dialect language id (empty/false in most).
    pub speaker_dialects: BTreeMap<String, String>,
}

/// Code predictor dimensions (`talker_config.code_predictor_config`).
#[derive(Clone, Debug)]
pub struct PredictorConfig {
    pub hidden: usize,
    pub intermediate: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub eps: f32,
    pub rope_theta: f64,
    pub vocab: usize,
    pub num_code_groups: usize,
}

/// Sampling settings of one generation, talker and predictor separately.
/// Defaults are the reference ones (`generation_config.json` of the Hub
/// checkpoints, matching `Qwen3TTSModel._merge_generate_kwargs` hard defaults).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SampleSettings {
    pub do_sample: bool,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub repetition_penalty: f32,
    /// Suppress every code id in `[vocab-1024, vocab)` except EOS, as the
    /// reference generate does. Talker only.
    pub suppress_special: bool,
}

impl Default for SampleSettings {
    fn default() -> Self {
        SampleSettings {
            do_sample: true,
            temperature: 0.9,
            top_k: 50,
            top_p: 1.0,
            repetition_penalty: 1.05,
            suppress_special: true,
        }
    }
}

impl SampleSettings {
    /// Greedy choice (argmax), still applying suppression and the repetition
    /// penalty exactly as sampled generation would.
    pub fn greedy() -> Self {
        SampleSettings { do_sample: false, ..Self::default() }
    }
}

/// Full TTS configuration of one checkpoint directory.
#[derive(Clone, Debug)]
pub struct TtsConfig {
    pub kind: TtsKind,
    /// `"0b6"` or `"1b7"` (from `tts_model_size`); "" when absent.
    pub model_size: String,
    pub tts_bos: u32,
    pub tts_eos: u32,
    pub tts_pad: u32,
    pub im_start: u32,
    pub im_end: u32,
    pub assistant: u32,
    pub talker: TalkerConfig,
    pub predictor: PredictorConfig,
    /// Speaker encoder output width (Base only; 0 otherwise).
    pub speaker_enc_dim: usize,
    pub speaker_sample_rate: u32,
    /// Sampling defaults from `generation_config.json` when present.
    pub talker_defaults: SampleSettings,
    pub predictor_defaults: SampleSettings,
    /// `max_new_tokens` default (reference: 2048, Hub generation_config: 8192;
    /// the file wins when present).
    pub max_new_tokens: usize,
}

fn u64(v: &Value, k: &str, d: u64) -> u64 {
    v.get(k).and_then(|x| x.as_u64()).unwrap_or(d)
}
fn f64v(v: &Value, k: &str, d: f64) -> f64 {
    v.get(k).and_then(|x| x.as_f64()).unwrap_or(d)
}

fn parse_map(v: &Value, k: &str) -> BTreeMap<String, u32> {
    let mut out = BTreeMap::new();
    if let Some(o) = v.get(k).and_then(|x| x.as_object()) {
        for (name, id) in o {
            if let Some(id) = id.as_u64() {
                out.insert(name.to_lowercase(), id as u32);
            }
        }
    }
    out
}

/// Recognises a Qwen3-TTS checkpoint from its parsed `config.json`. Returns
/// `None` for every other model (the caller then loads it as before).
pub fn recognise(root: &Value) -> Option<TtsConfig> {
    if root.get("model_type").and_then(|v| v.as_str()) != Some("qwen3_tts") {
        return None;
    }
    let t = root.get("talker_config")?;
    let kind = match root.get("tts_model_type").and_then(|v| v.as_str()) {
        Some("base") => TtsKind::Base,
        Some("voice_design") => TtsKind::VoiceDesign,
        Some("custom_voice") => TtsKind::CustomVoice,
        _ => return None,
    };
    let cp = t.get("code_predictor_config").cloned().unwrap_or_else(|| serde_json::json!({}));
    let section = t
        .get("rope_scaling")
        .and_then(|r| r.get("mrope_section"))
        .and_then(|a| a.as_array())
        .map(|a| {
            let mut s = [0usize; 3];
            for (i, x) in a.iter().take(3).enumerate() {
                s[i] = x.as_u64().unwrap_or(0) as usize;
            }
            s
        })
        .unwrap_or([24, 20, 20]);
    let languages = parse_map(t, "codec_language_id");
    let mut speaker_dialects = BTreeMap::new();
    if let Some(o) = t.get("spk_is_dialect").and_then(|v| v.as_object()) {
        for (name, d) in o {
            if let Some(d) = d.as_str() {
                if !d.is_empty() && d != "false" {
                    speaker_dialects.insert(name.to_lowercase(), d.to_string());
                }
            }
        }
    }
    let speaker = root.get("speaker_encoder_config").cloned().unwrap_or_else(|| serde_json::json!({}));
    Some(TtsConfig {
        kind,
        model_size: root.get("tts_model_size").and_then(|v| v.as_str()).unwrap_or_default().to_string(),
        tts_bos: u64(root, "tts_bos_token_id", 151672) as u32,
        tts_eos: u64(root, "tts_eos_token_id", 151673) as u32,
        tts_pad: u64(root, "tts_pad_token_id", 151671) as u32,
        im_start: u64(root, "im_start_token_id", 151644) as u32,
        im_end: u64(root, "im_end_token_id", 151645) as u32,
        assistant: u64(root, "assistant_token_id", 77091) as u32,
        talker: TalkerConfig {
            hidden: u64(t, "hidden_size", 1024) as usize,
            intermediate: u64(t, "intermediate_size", 3072) as usize,
            layers: u64(t, "num_hidden_layers", 28) as usize,
            heads: u64(t, "num_attention_heads", 16) as usize,
            kv_heads: u64(t, "num_key_value_heads", 8) as usize,
            head_dim: u64(t, "head_dim", 128) as usize,
            eps: f64v(t, "rms_norm_eps", 1e-6) as f32,
            rope_theta: f64v(t, "rope_theta", 1_000_000.0),
            mrope_section: section,
            text_hidden: u64(t, "text_hidden_size", 2048) as usize,
            text_vocab: u64(t, "text_vocab_size", 151936) as usize,
            vocab: u64(t, "vocab_size", 3072) as usize,
            num_code_groups: u64(t, "num_code_groups", 16) as usize,
            position_id_per_seconds: u64(t, "position_id_per_seconds", 13) as usize,
            codec_bos: u64(t, "codec_bos_id", 2149) as u32,
            codec_eos: u64(t, "codec_eos_token_id", 2150) as u32,
            codec_pad: u64(t, "codec_pad_id", 2148) as u32,
            codec_think: u64(t, "codec_think_id", 2154) as u32,
            codec_nothink: u64(t, "codec_nothink_id", 2155) as u32,
            codec_think_bos: u64(t, "codec_think_bos_id", 2156) as u32,
            codec_think_eos: u64(t, "codec_think_eos_id", 2157) as u32,
            languages,
            speakers: parse_map(t, "spk_id"),
            speaker_dialects,
        },
        predictor: PredictorConfig {
            hidden: u64(&cp, "hidden_size", 1024) as usize,
            intermediate: u64(&cp, "intermediate_size", 3072) as usize,
            layers: u64(&cp, "num_hidden_layers", 5) as usize,
            heads: u64(&cp, "num_attention_heads", 16) as usize,
            kv_heads: u64(&cp, "num_key_value_heads", 8) as usize,
            head_dim: u64(&cp, "head_dim", 128) as usize,
            eps: f64v(&cp, "rms_norm_eps", 1e-6) as f32,
            rope_theta: f64v(&cp, "rope_theta", 1_000_000.0),
            vocab: u64(&cp, "vocab_size", 2048) as usize,
            num_code_groups: u64(&cp, "num_code_groups", 16) as usize,
        },
        speaker_enc_dim: u64(&speaker, "enc_dim", 0) as usize,
        speaker_sample_rate: u64(&speaker, "sample_rate", 24000) as u32,
        talker_defaults: SampleSettings::default(),
        predictor_defaults: SampleSettings { repetition_penalty: 1.0, suppress_special: false, ..SampleSettings::default() },
        max_new_tokens: 2048,
    })
}

/// Applies a Hub `generation_config.json` object over the defaults, exactly as
/// the reference wrapper does (user value, else file, else hard default).
pub fn apply_generation_config(cfg: &mut TtsConfig, gen: &Value) {
    let pick = |dst: &mut SampleSettings, key: &str, sub: &str| {
        if let Some(v) = gen.get(sub).or_else(|| gen.get(key)) {
            if let Some(f) = v.as_f64() {
                if sub == "temperature" || sub == "top_p" || sub == "repetition_penalty" {
                    match sub {
                        "temperature" => dst.temperature = f as f32,
                        "top_p" => dst.top_p = f as f32,
                        _ => dst.repetition_penalty = f as f32,
                    }
                }
            }
            if let Some(b) = v.as_bool() {
                dst.do_sample = b;
            }
            if let Some(n) = v.as_u64() {
                if sub == "top_k" {
                    dst.top_k = n as usize;
                }
            }
        }
    };
    pick(&mut cfg.talker_defaults, "temperature", "temperature");
    pick(&mut cfg.talker_defaults, "top_p", "top_p");
    pick(&mut cfg.talker_defaults, "top_k", "top_k");
    pick(&mut cfg.talker_defaults, "repetition_penalty", "repetition_penalty");
    if let Some(b) = gen.get("do_sample").and_then(|v| v.as_bool()) {
        cfg.talker_defaults.do_sample = b;
    }
    pick(&mut cfg.predictor_defaults, "subtalker_temperature", "temperature");
    // Predictor keys carry their own names in the file; handle them directly.
    if let Some(f) = gen.get("subtalker_temperature").and_then(|v| v.as_f64()) {
        cfg.predictor_defaults.temperature = f as f32;
    }
    if let Some(f) = gen.get("subtalker_top_p").and_then(|v| v.as_f64()) {
        cfg.predictor_defaults.top_p = f as f32;
    }
    if let Some(n) = gen.get("subtalker_top_k").and_then(|v| v.as_u64()) {
        cfg.predictor_defaults.top_k = n as usize;
    }
    if let Some(b) = gen.get("subtalker_dosample").and_then(|v| v.as_bool()) {
        cfg.predictor_defaults.do_sample = b;
    }
    if let Some(n) = gen.get("max_new_tokens").and_then(|v| v.as_u64()) {
        cfg.max_new_tokens = n as usize;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cv() -> Value {
        serde_json::json!({
            "model_type": "qwen3_tts", "tts_model_type": "custom_voice", "tts_model_size": "0b6",
            "tts_bos_token_id": 151672, "tts_eos_token_id": 151673, "tts_pad_token_id": 151671,
            "im_start_token_id": 151644, "im_end_token_id": 151645, "assistant_token_id": 77091,
            "talker_config": {
                "hidden_size": 1024, "intermediate_size": 3072, "num_hidden_layers": 28,
                "num_attention_heads": 16, "num_key_value_heads": 8, "head_dim": 128,
                "text_hidden_size": 2048, "text_vocab_size": 151936, "vocab_size": 3072,
                "num_code_groups": 16, "position_id_per_seconds": 13, "rope_theta": 1000000,
                "rope_scaling": {"mrope_section": [24,20,20]},
                "codec_bos_id": 2149, "codec_eos_token_id": 2150, "codec_pad_id": 2148,
                "codec_think_id": 2154, "codec_nothink_id": 2155,
                "codec_think_bos_id": 2156, "codec_think_eos_id": 2157,
                "codec_language_id": {"german": 2053, "english": 2050},
                "spk_id": {"serena": 3066},
                "spk_is_dialect": {"serena": false, "eric": "sichuan_dialect"},
                "code_predictor_config": {"hidden_size": 1024, "vocab_size": 2048}
            }
        })
    }

    #[test]
    fn recognises_real_shape_and_ignores_other_models() {
        let c = recognise(&cv()).expect("qwen3_tts must be recognised");
        assert_eq!(c.kind, TtsKind::CustomVoice);
        assert_eq!(c.talker.hidden, 1024);
        assert_eq!(c.talker.languages["german"], 2053);
        assert_eq!(c.talker.speakers["serena"], 3066);
        assert_eq!(c.talker.speaker_dialects["eric"], "sichuan_dialect");
        assert!(!c.talker.speaker_dialects.contains_key("serena"));
        // An ordinary text checkpoint and a GGUF metadata object are not TTS.
        assert!(recognise(&serde_json::json!({"model_type":"qwen3","talker_config":{}})).is_none());
        assert!(recognise(&serde_json::json!({"general.architecture":"qwen2"})).is_none());
        assert!(recognise(&serde_json::json!({"model_type":"qwen3_tts"})).is_none());
    }

    #[test]
    fn generation_config_overrides_match_reference_merge() {
        let mut c = recognise(&cv()).unwrap();
        apply_generation_config(&mut c, &serde_json::json!({"temperature":0.7,"subtalker_top_k":10,"max_new_tokens":8192}));
        assert_eq!(c.talker_defaults.temperature, 0.7);
        assert_eq!(c.predictor_defaults.top_k, 10);
        assert_eq!(c.max_new_tokens, 8192);
    }
}
