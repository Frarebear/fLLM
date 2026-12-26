//! Qwen3-TTS 12 Hz speech output: the talker (text to codes) and the code
//! predictor (codes of one frame) running natively in the Rust engine, paired
//! with the finished speech codec in `fllm-audio` (codes to 24 kHz sound).
//!
//! The reference is `QwenLM/Qwen3-TTS` (`modeling_qwen3_tts.py`, Apache-2.0):
//! a Qwen3-shaped talker transformer whose per-frame input is the sum of the
//! code embeddings of the previous frame's 16 codebooks plus the next text
//! token's projected embedding, followed by the 5-layer code predictor that
//! fills codebooks 1..16 of a frame one by one. This module mirrors that
//! computation step for step in FP32 on the host (the engine's packed GEMM
//! kernels), with an optional device-backend path for the matrix products
//! when a backend is configured; the CPU path is always available and is the
//! default, so a TTS checkpoint runs wherever the engine itself runs.
//!
//! Prompt construction follows the reference `generate` exactly (see
//! [`prompt`]): a `<|im_start|>assistant` prefix taken from the text, the
//! codec think/language/speaker tags, and the dual-track text/code layout
//! that lets generation start while text is still arriving. Streaming mode
//! (the reference default for incremental input) is the layout implemented
//! here: the first code frame is produced after the first speakable text
//! piece, the voice (speaker + language tags) is fixed for the whole job,
//! and the codec runs in its streaming form so pieces join without clicks.

pub mod config;
pub mod encoders;
pub mod loader;
pub mod numbers;
pub mod prompt;
pub mod realtime;
pub mod speaker;
pub mod stream;
pub mod talker;
pub mod textprep;
#[cfg(test)]
pub(crate) mod tests;

use fllm_audio::codec::{CodecConfig, CodecWeights, StreamingDecoder};
use std::sync::Arc;
use talker::{PredictorWeights, TalkerWeights};

/// All weights of one Qwen3-TTS checkpoint plus its speech codec, ready to
/// synthesize. Built by [`loader::load_tts_dir`].
pub struct TtsModel {
    pub config: config::TtsConfig,
    pub talker: Arc<TalkerWeights>,
    /// Code predictor weights; empty when the checkpoint has none (error at
    /// generation time naming the missing tensor).
    pub predictor: Arc<PredictorWeights>,
    /// Speaker encoder weights (Base models only).
    pub speaker: speaker::SpeakerWeights,
    /// The speech codec that belongs to the checkpoint (decoder + encoder).
    pub codec: Arc<CodecWeights>,
    /// Text tokenizer (Qwen3 BPE) loaded from the checkpoint directory.
    pub tokenizer: Arc<crate::tokenizer::TokenizerBundle>,
    /// Worker threads for the talker/predictor kernels (`--threads`).
    pub threads: usize,
}

impl TtsModel {
    /// A streaming codec decoder over this model's codec weights.
    pub fn codec_stream(&self) -> StreamingDecoder {
        // Shared weights (Arc): no per-request deep copy of the codec.
        StreamingDecoder::new(self.codec.clone())
    }
    pub fn talker_arc(&self) -> Arc<TalkerWeights> {
        self.talker.clone()
    }
    /// The `<|im_start|>assistant\n` ids of this checkpoint's tokenizer
    /// (the first three ids of the tokenised chat text, as the reference
    /// slices them).
    pub fn role_ids(&self) -> Result<[u32; 3], String> {
        prompt::role_ids_of(&self.config, &self.tokenizer)
    }
    pub fn predictor_arc(&self) -> Arc<PredictorWeights> {
        self.predictor.clone()
    }
}

/// Codec configuration from a `speech_tokenizer/config.json` object.
pub fn codec_config_from_json(root: &serde_json::Value) -> Result<CodecConfig, String> {
    let get = |v: &serde_json::Value, k: &str, d: u64| v.get(k).and_then(|x| x.as_u64()).unwrap_or(d) as usize;
    let dec = root.get("decoder_config").cloned().unwrap_or(serde_json::json!({}));
    let enc = root.get("encoder_config").cloned().unwrap_or(serde_json::json!({}));
    let arr = |v: &serde_json::Value, k: &str, d: Vec<usize>| {
        v.get(k).and_then(|x| x.as_array()).map(|a| a.iter().filter_map(|x| x.as_u64().map(|n| n as usize)).collect()).unwrap_or(d)
    };
    let hidden = get(&dec, "hidden_size", 512);
    let num_heads = get(&dec, "num_attention_heads", 16);
    let head_dim = get(&dec, "head_dim", 64);
    Ok(CodecConfig {
        codebook_dim: get(&dec, "codebook_dim", 512),
        vq_dim: get(&dec, "vector_quantization_hidden_dimension", 512) / 2,
        codebook_size: get(&dec, "codebook_size", 2048),
        num_quantizers: get(&dec, "num_quantizers", 16),
        num_semantic: get(&dec, "num_semantic_quantizers", 1),
        latent_dim: get(&dec, "latent_dim", 1024),
        hidden_size: hidden,
        intermediate_size: get(&dec, "intermediate_size", 1024),
        dec_layers: get(&dec, "num_hidden_layers", 8),
        dec_heads: num_heads,
        dec_kv_heads: get(&dec, "num_key_value_heads", 16),
        head_dim,
        sliding_window: get(&dec, "sliding_window", 72),
        decoder_dim: get(&dec, "decoder_dim", 1536),
        upsample_rates: arr(&dec, "upsample_rates", vec![8, 5, 4, 3]),
        upsampling_ratios: arr(&dec, "upsampling_ratios", vec![2, 2]),
        rms_eps: dec.get("rms_norm_eps").and_then(|x| x.as_f64()).unwrap_or(1e-5) as f32,
        threads: 1,
        enc_num_filters: get(&enc, "num_filters", 64),
        enc_hidden: get(&enc, "hidden_size", 512),
        enc_inter: get(&enc, "intermediate_size", 2048),
        enc_layers: get(&enc, "num_hidden_layers", 8),
        enc_heads: get(&enc, "num_attention_heads", 8),
        enc_kv_heads: get(&enc, "num_key_value_heads", 8),
        enc_head_dim: get(&enc, "head_dim", 64),
        enc_window: get(&enc, "sliding_window", 250),
        enc_upsampling: arr(&enc, "upsampling_ratios", vec![8, 6, 5, 4]),
        enc_codebook_dim: get(&enc, "codebook_dim", 256),
        enc_num_quantizers: get(&enc, "num_quantizers", 32),
    })
}
