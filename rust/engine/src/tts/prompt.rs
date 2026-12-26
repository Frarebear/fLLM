//! Prompt construction, exactly as the reference `generate` builds it.
//!
//! The reference takes `input_ids` = tokenised
//! `<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n` and
//! builds, per sample (batch of one here):
//!
//! 1. optional instruct prefix: `text_projection(text_embedding(instruct_ids))`
//!    where `instruct_ids` is `<|im_start|>user\n{instruct}<|im_end|>\n`;
//! 2. the role prefix: the first three text ids (`<|im_start|>assistant\n`)
//!    projected;
//! 3. the codec-tag block: `tts_pad` embeddings plus the codec embeddings of
//!    `[think|nothink, think_bos, (language_id), think_eos, (speaker), pad,
//!    bos]` — note the last two positions overlap the first text token and
//!    the frame-0 input (see the streaming layout below);
//! 4. streaming text/code dual track: at frame `g` the talker input is
//!    `sum(code embeddings of frame g) + text_hidden[g]`, where
//!    `text_hidden` is the projected text tokens from the first real text
//!    token onward, followed by the `tts_eos` embedding, followed by
//!    `tts_pad` embeddings. Non-streaming mode instead lays the whole text
//!    block next to `codec_pad` embeddings before the `codec_bos` frame; it
//!    produces the same codes, only the prompt layout differs, and this
//!    module implements the streaming layout because text arrives in pieces.
//!
//! Positions are plain `0, 1, 2, ...` (the reference M-RoPE with equal grids
//! for text-only input; `get_rope_index` collapses to the same sequence when
//! there is no padding).
//!
//! Voice (speaker + language) is fixed for a whole job: the tag embeds are
//! part of the prompt block computed once in [`Prompt::begin`].

use super::config::TtsConfig;
use super::talker::TalkerWeights;

/// Everything that is fixed before the first frame: the prompt embedding
/// block (instruct + role + codec tags) and the text/codec special embeds.
#[derive(Clone)]
pub struct Prompt {
    /// Instruct prefix embeddings (empty when no instruction).
    pub instruct: Vec<f32>,
    /// `[role(3) + codec tags + first-frame overlap]` block, row-major
    /// `[rows][hidden]`. The last row is the one the first text token
    /// overlaps: frame 0's input is `text_hidden[0] + codec_bos embed`, and
    /// prefill runs the block *without* that last row (the reference puts
    /// the first text token there instead of pre-filling it).
    pub prefill: Vec<f32>,
    pub rows: usize,
    /// `tts_pad` projected embedding (one row).
    pub tts_pad: Vec<f32>,
    /// `tts_eos` projected embedding (one row).
    pub tts_eos: Vec<f32>,
    /// `codec_bos` codec embedding row (frame 0's code part).
    pub codec_bos_embed: Vec<f32>,
}

impl Prompt {
    /// Builds the fixed prompt for one voice/language/instruction choice.
    /// `speaker_embed` is the codec-embedding row of the preset speaker, or
    /// the speaker-encoder vector for a clone; `None` for voice design.
    /// `language` is a lowercase language name, `"auto"`, or `None`.
    #[allow(clippy::too_many_arguments)]
    pub fn begin(
        cfg: &TtsConfig,
        talker: &TalkerWeights,
        instruct_ids: &[u32],
        speaker_embed: Option<&[f32]>,
        language: Option<&str>,
        use_dialect_language: bool,
        role_ids: [u32; 3],
        sc: &mut super::talker::Scratch,
    ) -> Result<Prompt, String> {
        let hidden = cfg.talker.hidden;
        // Special text embeds, projected.
        let mut proj = |ids: &[u32]| -> Vec<f32> {
            let mut x = Vec::with_capacity(ids.len() * cfg.talker.text_hidden);
            for &id in ids {
                x.extend_from_slice(talker.text_embed(id));
            }
            talker.project(&x, ids.len(), sc)
        };
        let tts_pad = proj(&[cfg.tts_pad]);
        let tts_eos = proj(&[cfg.tts_eos]);
        let _tts_bos = proj(&[cfg.tts_bos]);

        // Codec tags (codec embeddings).
        let lang_id: Option<u32> = match language {
            None | Some("auto") => None,
            Some(name) => {
                let key = name.to_lowercase();
                cfg.talker.languages.get(&key).copied().ok_or_else(|| {
                    let list: Vec<&str> = cfg.talker.languages.keys().map(|s| s.as_str()).collect();
                    format!("language {name:?} is not supported by this checkpoint (supported: auto, {list:?})")
                }).map(Some).unwrap_or(None)
            }
        };
        let _ = use_dialect_language;
        let mut tags: Vec<u32> = Vec::new();
        if let Some(lang_id) = lang_id {
            tags.push(cfg.talker.codec_think);
            tags.push(cfg.talker.codec_think_bos);
            tags.push(lang_id);
            tags.push(cfg.talker.codec_think_eos);
        } else {
            tags.push(cfg.talker.codec_nothink);
            tags.push(cfg.talker.codec_think_bos);
            tags.push(cfg.talker.codec_think_eos);
        }
        // codec_input_embedding_0 = tags; then (speaker?) + [pad, bos].
        let mut codec_rows: Vec<Vec<f32>> = Vec::new();
        for &id in &tags {
            codec_rows.push(talker.codec_embed(id).to_vec());
        }
        if let Some(spk) = speaker_embed {
            codec_rows.push(spk.to_vec());
        }
        codec_rows.push(talker.codec_embed(cfg.talker.codec_pad).to_vec());
        codec_rows.push(talker.codec_embed(cfg.talker.codec_bos).to_vec());
        let codec_bos_embed = codec_rows.last().cloned().unwrap_or_else(|| vec![0.0; hidden]);

        // Role prefix: <|im_start|>assistant\n (first three ids of the chat
        // text, resolved from the checkpoint tokenizer by the caller).
        let role = proj(&role_ids);

        // _talker_input_embed = [tts_pad * (codec_len-2), tts_bos] + codec_rows[:-1]
        let n_codec = codec_rows.len();
        let mut block: Vec<f32> = Vec::new();
        for r in role.chunks_exact(hidden) {
            block.extend_from_slice(r);
        }
        for row in codec_rows.iter().take(n_codec.saturating_sub(2)) {
            for d in 0..hidden {
                block.push(tts_pad[d] + row[d]);
            }
        }
        // tts_bos row + codec_rows[n-2] (the pad row); the bos row is added at frame 0.
        let bos_plus_pad: Vec<f32> = (0..hidden).map(|d| _tts_bos[d] + codec_rows[n_codec - 2][d]).collect();
        block.extend_from_slice(&bos_plus_pad);
        // The codec_bos row is NOT part of prefill: frame 0 = text[0] + codec_bos.
        let rows = block.len() / hidden;
        let mut instruct = Vec::new();
        if !instruct_ids.is_empty() {
            instruct = proj(instruct_ids);
        }
        Ok(Prompt { instruct, prefill: block, rows, tts_pad, tts_eos, codec_bos_embed })
    }

    /// Prefill rows in order: instruct block, then the role/tag block.
    pub fn prefill_rows(&self) -> Vec<f32> {
        let mut out = self.instruct.clone();
        out.extend_from_slice(&self.prefill);
        out
    }
    pub fn prefill_len(&self) -> usize {
        (self.instruct.len() + self.prefill.len()) / self.tts_pad.len().max(1)
    }
}

/// The `<|im_start|>assistant\n` ids as the reference slices them
/// (`input_id[:, :3]` of the tokenised chat text): the `<|im_start|>` id,
/// the `assistant` token id, and the byte-level newline token (`Ċ`) id,
/// looked up by token string in the vocabulary. Encoding the literal
/// prefix text instead would depend on merge rules being present and
/// complete; the vocabulary lookup is exact.
pub fn role_ids_of(cfg: &TtsConfig, tokenizer: &crate::tokenizer::TokenizerBundle) -> Result<[u32; 3], String> {
    let find = |tok: &str| -> Option<u32> { tokenizer.token_id_of(tok) };
    // The checkpoint config carries the authoritative im_start/assistant
    // ids; the vocabulary lookup is the cross-check and the source for the
    // newline token (the Hub vocab.json omits the special tokens, which
    // live in tokenizer_config.json's added_tokens_decoder).
    let a = find("<|im_start|>").unwrap_or(cfg.im_start);
    let b = find("assistant").unwrap_or(cfg.assistant);
    let c = match find("\u{10a}") {
        Some(id) => id,
        None => {
            let ids = tokenizer.encode_plain("\n")?;
            *ids.last().ok_or("tokenizer encodes a newline to nothing")?
        }
    };
    Ok([a, b, c])
}

#[cfg(test)]
mod tests {
    use super::super::config::recognise;

    #[test]
    fn role_prefix_shape() {
        let cfg = recognise(&serde_json::json!({"model_type":"qwen3_tts","tts_model_type":"custom_voice","talker_config":{}})).unwrap();
        assert_eq!(cfg.im_start, 151644);
        assert_eq!(cfg.assistant, 77091);
    }
}
