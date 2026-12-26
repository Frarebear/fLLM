//! Loading a Qwen3-TTS checkpoint directory (or a Hub reference to one):
//! `config.json` decides the kind, the talker weights come from the
//! safetensors file(s) of the directory, the speech codec from
//! `speech_tokenizer/`, and the text tokenizer from `tokenizer.json`
//! (falling back to `vocab.json` + `merges.txt`).
//!
//! Only the few lines in `serve.rs` hook this in: when the startup path is a
//! directory whose `config.json` recognises as `qwen3_tts`, the server builds
//! a [`crate::tts::TtsModel`] and serves `/v1/audio/speech` from it. Every
//! other model starts exactly as before.

use super::config::{apply_generation_config, recognise, TtsConfig};
use super::speaker::SpeakerWeights;
use super::{codec_config_from_json, talker, TtsModel};
use fllm_audio::codec::{CodecConfig, CodecWeights};
use serde_json::Value;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Threads the codec should use (host rows). 0 = let the engine decide later;
/// callers pass the serve `--threads` value.
/// Codec worker threads within the `--threads` budget: the decode
/// thread plus one pool worker (2) when there are at least 3 threads,
/// matching the split in `talker::tts_pool`.
pub fn codec_threads(requested: usize) -> usize {
    if requested == 0 {
        4
    } else if requested >= 3 {
        2
    } else {
        requested.max(1)
    }
}

/// True when `dir/config.json` exists and recognises as a Qwen3-TTS model.
/// Used at serve startup before any heavy loading; a plain read, so ordinary
/// checkpoints pay one small file read.
pub fn is_tts_dir(dir: &Path) -> bool {
    let Ok(text) = std::fs::read_to_string(dir.join("config.json")) else { return false };
    let Ok(v) = serde_json::from_str::<Value>(&text) else { return false };
    recognise(&v).is_some()
}

/// True when a Hub reference names a Qwen3-TTS checkpoint. Fetches only
/// `config.json` (a few KB through the Hub cache); anything that is not a
/// plain `owner/repo` reference, or cannot be probed, answers false so the
/// text-model start path runs exactly as before.
pub fn is_tts_reference(reference: &str, revision: Option<&str>, offline: bool) -> bool {
    let p = Path::new(reference);
    if p.is_dir() {
        return is_tts_dir(p);
    }
    let reference = crate::hub::normalize_reference(reference);
    let Ok(parsed) = crate::hub::parse_reference(&reference) else { return false };
    let Ok(session) = crate::hub::RepoSession::open(&parsed, revision.unwrap_or("main"), offline) else { return false };
    if session.size_of("config.json").is_none() {
        return false;
    }
    if session.download("config.json").is_err() {
        return false;
    }
    let Ok(text) = std::fs::read_to_string(session.snapshot.join("config.json")) else { return false };
    let Ok(v) = serde_json::from_str::<Value>(&text) else { return false };
    recognise(&v).is_some()
}

/// Resolves a local directory, or downloads the checkpoint (config, weights,
/// tokenizer files and the bundled `speech_tokenizer/`) through the engine's
/// Hub cache, then loads it. An `hf://owner/repo` reference works like it does
/// for text models.
pub fn load_tts(reference: &str, revision: Option<&str>, offline: bool, threads: usize, kind: super::talker::LinKind) -> Result<TtsModel, String> {
    let dir = resolve_tts_dir(reference, revision, offline)?;
    load_tts_dir(&dir, threads, kind)
}

/// Local directory for `reference`: itself when it is a folder, else the Hub
/// snapshot folder with the TTS files fetched into it.
pub fn resolve_tts_dir(reference: &str, revision: Option<&str>, offline: bool) -> Result<PathBuf, String> {
    let p = Path::new(reference);
    if p.is_dir() {
        return Ok(p.to_path_buf());
    }
    let reference = crate::hub::normalize_reference(reference);
    let parsed = crate::hub::parse_reference(&reference)?;
    let session = crate::hub::RepoSession::open(&parsed, revision.unwrap_or("main"), offline)?;
    for name in [
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
        "model.safetensors",
        "speech_tokenizer/config.json",
        "speech_tokenizer/model.safetensors",
    ] {
        if session.size_of(name).is_some() {
            session.download(name)?;
        }
    }
    // Sharded checkpoints (an index file) fetch their shards too.
    if session.size_of("model.safetensors.index.json").is_some() {
        session.download("model.safetensors.index.json")?;
        let idx: Value = serde_json::from_slice(&std::fs::read(session.snapshot.join("model.safetensors.index.json")).map_err(|e| e.to_string())?)
            .map_err(|e| format!("invalid model.safetensors.index.json: {e}"))?;
        let mut shards = std::collections::BTreeSet::new();
        if let Some(wm) = idx.get("weight_map").and_then(|v| v.as_object()) {
            for f in wm.values() {
                if let Some(f) = f.as_str() {
                    shards.insert(f.to_string());
                }
            }
        }
        for f in shards {
            session.download(&f)?;
        }
    }
    session.record_revision()?;
    Ok(session.snapshot.clone())
}

/// Loads a TTS checkpoint from a local directory. Errors name the missing
/// file or tensor; nothing silently falls back.
pub fn load_tts_dir(dir: &Path, threads: usize, kind: super::talker::LinKind) -> Result<TtsModel, String> {
    load_tts_dir_kinds(dir, threads, kind, kind)
}

/// Loads a checkpoint with separate talker and predictor precisions
/// (the Q8 attribution experiment: which part costs the words when the
/// predictor traffic is halved).
pub fn load_tts_dir_kinds(dir: &Path, threads: usize, talker_kind: super::talker::LinKind, pred_kind: super::talker::LinKind) -> Result<TtsModel, String> {
    // The packed CPU kernels size their dispatch from the rayon global
    // pool; build it here so talker parallelism follows --threads even
    // when the caller never touched rayon (embedders, the bench example).
    let cfg_text = std::fs::read_to_string(dir.join("config.json"))
        .map_err(|e| format!("{}: cannot read config.json: {e}", dir.display()))?;
    let cfg_json: Value = serde_json::from_str(&cfg_text).map_err(|e| format!("invalid config.json: {e}"))?;
    let mut config = recognise(&cfg_json)
        .ok_or_else(|| format!("{}: config.json does not describe a Qwen3-TTS model (model_type is not qwen3_tts)", dir.display()))?;
    if let Ok(gen) = std::fs::read_to_string(dir.join("generation_config.json")) {
        if let Ok(gen) = serde_json::from_str::<Value>(&gen) {
            apply_generation_config(&mut config, &gen);
        }
    }
    let tensors = load_safetensors_dir(dir)?;
    let talker = talker::TalkerWeights::from_tensors(&config.talker, &tensors, talker_kind)?;
    let predictor = talker::PredictorWeights::from_tensors(&config.predictor, &tensors, pred_kind)?;
    let speaker = if config.kind == super::config::TtsKind::Base {
        SpeakerWeights::from_tensors(&tensors)?
    } else {
        SpeakerWeights::default()
    };
    drop(tensors);

    // The speech codec that belongs to the checkpoint.
    let st_dir = dir.join("speech_tokenizer");
    let st_cfg_path = st_dir.join("config.json");
    let st_cfg_text = std::fs::read_to_string(&st_cfg_path)
        .map_err(|e| format!("speech codec config {}: {e} (a Qwen3-TTS checkpoint ships speech_tokenizer/config.json)", st_cfg_path.display()))?;
    let st_cfg_json: Value = serde_json::from_str(&st_cfg_text).map_err(|e| format!("invalid speech_tokenizer/config.json: {e}"))?;
    let mut codec_cfg: CodecConfig = codec_config_from_json(&st_cfg_json)?;
    codec_cfg.threads = codec_threads(threads);
    let codec_file = st_dir.join("model.safetensors");
    if !codec_file.is_file() {
        return Err(format!("speech codec weights {} are missing", codec_file.display()));
    }
    let codec = CodecWeights::load(codec_file.to_str().ok_or("codec path is not UTF-8")?, codec_cfg)
        .map_err(|e| e.to_string())?;

    let tokenizer = load_tokenizer(dir)?;
    Ok(TtsModel { config, talker: Arc::new(talker), predictor: Arc::new(predictor), speaker, codec: Arc::new(codec), tokenizer: Arc::new(tokenizer), threads: threads.max(1) })
}

/// Reads and converts every `.safetensors` file of a checkpoint directory
/// (one file, or the shards an index names) to FP32 tensors by name.
pub fn load_safetensors_dir(dir: &Path) -> Result<HashMap<String, Vec<f32>>, String> {
    let mut files = Vec::new();
    let single = dir.join("model.safetensors");
    let index = dir.join("model.safetensors.index.json");
    if index.is_file() {
        let idx: Value = serde_json::from_slice(&std::fs::read(&index).map_err(|e| e.to_string())?)
            .map_err(|e| format!("invalid model.safetensors.index.json: {e}"))?;
        let mut shards = std::collections::BTreeSet::new();
        if let Some(wm) = idx.get("weight_map").and_then(|v| v.as_object()) {
            for f in wm.values() {
                if let Some(f) = f.as_str() {
                    shards.insert(f.to_string());
                }
            }
        }
        for f in shards {
            files.push(dir.join(f));
        }
    } else if single.is_file() {
        files.push(single);
    } else {
        return Err(format!("{}: no model.safetensors (or index) found", dir.display()));
    }
    let mut out = HashMap::new();
    for f in &files {
        let st = fllm_audio::codec::safetensors::Safetensors::from_file(f.to_str().ok_or("model path is not UTF-8")?)
            .map_err(|e| format!("{}: {e}", f.display()))?;
        for k in st.keys() {
            if let Some(info) = st.info(&k) {
                if matches!(info.dtype.as_str(), "F32" | "BF16" | "F16") {
                    out.insert(k.clone(), st.get_f32(&k).map_err(|e| e.to_string())?);
                }
            }
        }
    }
    Ok(out)
}

fn load_tokenizer(dir: &Path) -> Result<crate::tokenizer::TokenizerBundle, String> {
    // tokenizer.json (the fast tokenizer file) is what the processor uses.
    let tj = dir.join("tokenizer.json");
    if tj.is_file() {
        let bytes = std::fs::read(&tj).map_err(|e| format!("tokenizer.json: {e}"))?;
        return crate::tokenizer::TokenizerBundle::from_hf_json_bytes(&bytes)
            .ok_or_else(|| "tokenizer.json could not be built into a tokenizer".to_string());
    }
    // Fallback: vocab.json + merges.txt (slow tokenizer files the Hub repos ship).
    let vocab_path = dir.join("vocab.json");
    let merges_path = dir.join("merges.txt");
    if vocab_path.is_file() && merges_path.is_file() {
        let vocab_text = std::fs::read_to_string(&vocab_path).map_err(|e| e.to_string())?;
        let vocab: Value = serde_json::from_str(&vocab_text).map_err(|e| format!("invalid vocab.json: {e}"))?;
        let obj = vocab.as_object().ok_or("vocab.json is not an object")?;
        let mut tokens = vec![String::new(); obj.len()];
        for (tok, id) in obj {
            let id = id.as_u64().ok_or("vocab.json id is not a number")? as usize;
            if id >= tokens.len() {
                return Err("vocab.json id out of range".into());
            }
            tokens[id] = tok.clone();
        }
        let merges_text = std::fs::read_to_string(&merges_path).map_err(|e| e.to_string())?;
        let merges: Vec<String> = merges_text.lines().filter(|l| !l.starts_with("#version")).map(str::to_string).collect();
        // vocab.json has only the ordinary tokens; `<|im_start|>` and the other markers are listed in the config
        let config_path = dir.join("tokenizer_config.json");
        let config = std::fs::read_to_string(&config_path).map_err(|e| format!("{}: {e}", config_path.display()))?;
        let config: Value = serde_json::from_str(&config).map_err(|e| format!("invalid tokenizer_config.json: {e}"))?;
        let added = config["added_tokens_decoder"].as_object().ok_or("tokenizer_config.json has no added_tokens_decoder")?;
        let added: Vec<(String, u32)> = added.iter().filter_map(|(id, t)| Some((t["content"].as_str()?.to_string(), id.parse().ok()?))).collect();
        return crate::tokenizer::TokenizerBundle::from_qwen2_files(&tokens, &merges, added);
    }
    Err(format!("{}: no tokenizer.json and no vocab.json/merges.txt pair", dir.display()))
}

/// Splits a checkpoint directory into (config, tensor names) without loading
/// weights; used by tests and diagnostics. `None` when not a TTS directory.
pub fn inspect_dir(dir: &Path) -> Option<(TtsConfig, Vec<String>)> {
    let text = std::fs::read_to_string(dir.join("config.json")).ok()?;
    let cfg = recognise(&serde_json::from_str::<Value>(&text).ok()?)?;
    let tensors = load_safetensors_dir(dir).ok()?;
    let mut names: Vec<String> = tensors.keys().cloned().collect();
    names.sort();
    Some((cfg, names))
}
