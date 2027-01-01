use fllm_gguf_probe::MappedGguf;
use serde_json::Value;
use std::collections::HashSet;
use tokenizers::decoders::byte_fallback::ByteFallback;
use tokenizers::decoders::byte_level::ByteLevel as ByteLevelDecoder;
use tokenizers::decoders::fuse::Fuse;
use tokenizers::decoders::metaspace::Metaspace as MetaspaceDecoder;
use tokenizers::decoders::sequence::Sequence as DecoderSequence;
use tokenizers::models::bpe::BPE;
use tokenizers::models::unigram::Unigram;
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::pre_tokenizers::metaspace::{Metaspace, PrependScheme};
use tokenizers::pre_tokenizers::sequence::Sequence;
use tokenizers::pre_tokenizers::split::{Split, SplitPattern};
use tokenizers::SplitDelimiterBehavior;
use tokenizers::{AddedVocabulary, Model, OffsetType, PreTokenizer, Tokenizer};

/// One special (added) token and the whitespace/word flags its tokenizer declares for it
/// (`tokenizer.json` `added_tokens` entries; for llama.cpp GGUF files the flags llama.cpp derives by model name).
#[derive(Clone, Debug)]
pub struct SpecialTok {
    pub lit: String,
    pub id: u32,
    pub lstrip: bool,
    pub rstrip: bool,
    pub single_word: bool,
}

pub struct TokenizerBundle {
    tokenizer: Tokenizer,
    special: Vec<SpecialTok>,
    skipped_special_ids: HashSet<u32>,
    vocab_size: usize,
    eos_ids: Vec<u32>,
    eot_ids: Vec<u32>,
    bos_ids: Vec<u32>,
    pub chat_template: String,
    mask: Option<u32>,
    sep: Option<u32>,
    add_bos: bool,
    add_eos: bool,
    grammar_bytes: Vec<Vec<u8>>,
    sentencepiece: Option<SentencePieceOptions>,
    /// llama.cpp's SentencePiece (bigram merge) encoder for `tokenizer.ggml.model == "llama"`.
    spm: Option<Box<SpmEncoder>>,
    /// The RWKV world vocabulary (`tokenizer.ggml.model == "rwkv"`): greedy longest match over byte strings.
    rwkv: Option<Box<crate::tokenizer_rwkv::RwkvVocab>>,
    /// Every special this bundle splits on is an added token of the library tokenizer
    /// (decided once at load; the library splits only at added tokens, so a vocab-only
    /// control token must keep the manual split).
    whole_text: bool,
    /// The added tokens of `tokenizer` with the special ones switched off, for [`encode_plain`](Self::encode_plain): a typed marker stays
    /// text there. The library has no switch per call; this list is small, a second tokenizer would hold the vocabulary twice.
    plain_added: AddedVocabulary,
    fim: Option<Box<Fim>>,
}

/// Fill-in-the-middle control tokens of a code model, as llama.cpp reads them from the GGUF
/// metadata keys `tokenizer.ggml.fim_*_token_id` or looks up their literals in the vocabulary.
#[derive(Clone, Copy)]
pub struct Fim {
    pub prefix: u32,
    pub suffix: u32,
    pub middle: u32,
    pub pad: Option<u32>,
    pub rep: Option<u32>,
    pub sep: Option<u32>,
    pub family: FimFamily,
}

/// Prompt layout a FIM family expects (llama.cpp `llama_fim_*`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FimFamily {
    /// Qwen2.5-Coder, CodeGemma: `<|fim_prefix|>`, `<|fim_suffix|>`, `<|fim_middle|>`.
    Qwen,
    /// StarCoder, StarCoder2, Granite code: `<fim_prefix>`, `<fim_suffix>`, `<fim_middle>`.
    StarCoder,
    /// CodeLlama: `<PRE>`, `<SUF>`, `<MID>`, with a space after `<PRE>`, before `<SUF>` and before `<MID>`.
    CodeLlama,
    /// DeepSeek-Coder: `<｜fim▁begin｜>`, `<｜fim▁hole｜>`, `<｜fim▁end｜>` (or the prefix/suffix/middle spelling).
    DeepSeek,
    /// Codestral: `[SUFFIX]suffix[PREFIX]prefix`, the model continues after the prefix.
    Codestral,
}

/// Control-token literals of the known FIM families, in prefix/suffix/middle order.
const FIM_LITERALS: [(FimFamily, [&str; 3]); 6] = [
    (
        FimFamily::Qwen,
        ["<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>"],
    ),
    (FimFamily::StarCoder, ["<fim_prefix>", "<fim_suffix>", "<fim_middle>"]),
    (FimFamily::CodeLlama, ["<PRE>", "<SUF>", "<MID>"]),
    (
        FimFamily::DeepSeek,
        [
            "<｜fim▁begin｜>",
            "<｜fim▁hole｜>",
            "<｜fim▁end｜>",
        ],
    ),
    (
        FimFamily::DeepSeek,
        [
            "<｜fim▁prefix｜>",
            "<｜fim▁suffix｜>",
            "<｜fim▁middle｜>",
        ],
    ),
    (FimFamily::Codestral, ["[PREFIX]", "[SUFFIX]", "[MIDDLE]"]),
];

#[derive(Clone, Copy)]
struct SentencePieceOptions {
    add_space_prefix: bool,
    remove_extra_whitespaces: bool,
}

/// Control tokens that end an assistant turn in common chat formats.
const END_OF_GENERATION_TOKENS: [&str; 10] = [
    "<|im_end|>",
    "<|eot_id|>",
    "<|eom_id|>",
    "<|end|>",
    "<|return|>",
    "<|endoftext|>",
    "<|end_of_text|>",
    "<end_of_turn>",
    // Gemma 4 ends a turn with `<turn|>` (token 106 on the E4B vocabulary). GGUF files
    // often leave it out of `eos_token_id` and `eot_token_id`; llama.cpp still stops there.
    "<turn|>",
    "<｜end▁of▁sentence｜>",
];

/// Whitespace/word flags of the added tokens in a `tokenizer.json` text, keyed by token content.
fn added_token_flags(json_bytes: &[u8]) -> std::collections::HashMap<String, (bool, bool, bool)> {
    let mut out = std::collections::HashMap::new();
    let Ok(v) = serde_json::from_slice::<Value>(json_bytes) else { return out };
    if let Some(list) = v.get("added_tokens").and_then(Value::as_array) {
        for e in list {
            if let Some(content) = e.get("content").and_then(Value::as_str) {
                out.insert(
                    content.to_owned(),
                    (
                        e.get("lstrip").and_then(Value::as_bool).unwrap_or(false),
                        e.get("rstrip").and_then(Value::as_bool).unwrap_or(false),
                        e.get("single_word").and_then(Value::as_bool).unwrap_or(false),
                    ),
                );
            }
        }
    }
    out
}

/// The flags llama.cpp derives for a GGUF file by model name (`llama-vocab.cpp` token attributes,
/// `_set_tokenid_attr` block, llama.cpp 525dba5): phi-3 covers its special tokens with RSTRIP
/// (except <unk>, <s>, <|endoftext|>) and </s>; aion lists its chat markers; jina/modern-bert mask
/// tokens get LSTRIP. Our extension: phimoe joins the phi-3 branch by architecture — llama.cpp does
/// not list it there, but the released Phi-3.5-MoE tokenizer.json carries rstrip=true on the same
/// tokens (</s>, <|user|>, <|assistant|>, <|system|>, <|end|>, placeholders), so files without that
/// trusted JSON need the same rule to tokenise alike.
fn llama_derived_flags(metadata: &serde_json::Map<String, Value>, lit: &str) -> (bool, bool) {
    let name = metadata.get("general.name").and_then(Value::as_str).unwrap_or("").to_ascii_lowercase();
    let arch = metadata.get("general.architecture").and_then(Value::as_str).unwrap_or("").to_ascii_lowercase();
    let pre = metadata.get("tokenizer.ggml.pre").and_then(Value::as_str).unwrap_or("").to_ascii_lowercase();
    let any = |h: &str, needles: &[&str]| needles.iter().any(|n| h.contains(n));
    if arch == "aion" {
        let marked = ["<|assistant|>", "<|end|>", "<|user|>", "<|system|>", "<|tool|>", "<|/tool|>", "<|tool_call|>", "<|/tool_call|>", "<|tool_response|>", "<|tag|>"];
        return (false, marked.contains(&lit));
    }
    if any(&name, &["phi-3", "phi3"]) || any(&arch, &["phi3", "phimoe"]) {
        if matches!(lit, "<unk>" | "<s>" | "<|endoftext|>") {
            return (false, false);
        }
        return (false, true);
    }
    if any(&pre, &["jina-v2-de", "jina-v2-es", "jina-v2-code", "mmbert"]) || any(&arch, &["nomic-bert-moe", "jina-bert-v3"]) {
        return (lit == "<mask>", false);
    }
    if any(&name, &["modern-bert"]) {
        return (lit == "[MASK]", false);
    }
    (false, false)
}

/// The tokenizer without the length limit and the padding a tokenizer.json may carry from its training script (they would cut or fill the
/// prompt), and its added tokens for plain text.
fn prompt_ready(mut tk: Tokenizer) -> Result<(Tokenizer, AddedVocabulary), String> {
    tk.with_truncation(None).map_err(|error| error.to_string())?;
    tk.with_padding(None);
    let mut plain = tk.get_added_vocabulary().clone();
    plain.set_encode_special_tokens(true);
    Ok((tk, plain))
}

impl TokenizerBundle {
    pub fn from_gguf(mapping: &MappedGguf) -> Result<Self, String> {
        Self::from_metadata(&mapping.index().metadata)
    }

    /// Builds a bundle from raw GGUF-style tokenizer metadata (tests).
    #[cfg(test)]
    pub(crate) fn from_metadata_for_test(metadata: &serde_json::Map<String, Value>) -> Result<Self, String> {
        Self::from_metadata(metadata)
    }

    fn from_metadata(metadata: &serde_json::Map<String, Value>) -> Result<Self, String> {
        let tokens = metadata
            .get("tokenizer.ggml.tokens")
            .and_then(Value::as_array)
            .ok_or_else(|| "GGUF has no tokenizer.ggml.tokens array".to_owned())?;
        if tokens.is_empty() {
            return Err("GGUF tokenizer vocabulary is empty".to_owned());
        }
        let tokens = tokens
            .iter()
            .map(|token| {
                token
                    .as_str()
                    .map(str::to_owned)
                    .ok_or_else(|| "GGUF tokenizer token must be a string".to_owned())
            })
            .collect::<Result<Vec<_>, _>>()?;
        if let Some(last_id) = tokens.len().checked_sub(1) {
            u32::try_from(last_id).map_err(|_| "GGUF vocabulary exceeds u32 IDs")?;
        }
        let byte_level = tokens.iter().take(4096).any(|token| token.contains('Ġ'));
        let pre_type = metadata
            .get("tokenizer.ggml.pre")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let serialized_hf = metadata.get("tokenizer.huggingface.json");
        let mut spm: Option<Box<SpmEncoder>> = None;
        let mut rwkv: Option<Box<crate::tokenizer_rwkv::RwkvVocab>> = None;
        let rwkv_model = serialized_hf.is_none() && metadata.get("tokenizer.ggml.model").and_then(Value::as_str) == Some("rwkv");
        let (tokenizer, sentencepiece, grammar_byte_fallback) = if rwkv_model {
            // encoding and decoding go through `RwkvVocab`; the HF object only fills the field
            rwkv = Some(Box::new(crate::tokenizer_rwkv::RwkvVocab::new(&tokens)?));
            let vocab = tokens.iter().enumerate().map(|(id, t)| (t.clone(), id as u32)).collect();
            let model = tokenizers::models::wordlevel::WordLevel::builder()
                .vocab(vocab)
                .unk_token(tokens[0].clone())
                .build()
                .map_err(|e| format!("RWKV tokenizer: {e}"))?;
            (Tokenizer::new(model), None, false)
        } else if let Some(json) = serialized_hf {
            let json = json
                .as_str()
                .ok_or_else(|| "tokenizer.huggingface.json must be a string".to_owned())?;
            let types = metadata.get("tokenizer.ggml.token_type").and_then(Value::as_array);
            let tokenizer = tokenizer_from_hf_json(json.as_bytes(), &tokens, types.map(Vec::as_slice))?;
            // A SentencePiece checkpoint (Llama 2, Mistral, Gemma): its decoder turns `<0x0A>` into the byte.
            let bytes = serde_json::to_string(&tokenizer.get_decoder()).is_ok_and(|d| d.contains("\"ByteFallback\""));
            (tokenizer, None, bytes)
        } else {
            let model_name = metadata
                .get("tokenizer.ggml.model")
                .and_then(Value::as_str)
                .ok_or_else(|| "GGUF has no string tokenizer.ggml.model".to_owned())?;
            let preserve_legacy_byte_bpe = pre_type == "k2-horizon"
                || pre_type == "k2_horizon"
                || (byte_level && (model_name == "gpt2" || model_name.starts_with("qwen")));
            if preserve_legacy_byte_bpe {
                (
                    build_legacy_bpe(metadata, &tokens, byte_level, pre_type)?,
                    None,
                    false,
                )
            } else if model_name == "gemma4" {
                (build_gemma4_bpe(metadata, &tokens)?, None, true)
            } else if matches!(model_name, "llama" | "t5") {
                let (tokenizer, options, byte_fallback, encoder) =
                    build_unigram(metadata, &tokens, model_name)?;
                spm = encoder.map(Box::new);
                (tokenizer, Some(options), byte_fallback)
            } else if matches!(
                model_name,
                "gpt2" | "qwen2" | "qwen3" | "hybriddna" | "whitespace"
            ) {
                (
                    build_legacy_bpe(metadata, &tokens, byte_level, pre_type)?,
                    None,
                    false,
                )
            } else {
                return Err(format!(
                    "unsupported GGUF tokenizer model '{model_name}'; provide tokenizer.huggingface.json"
                ));
            }
        };
        let mut special_ids = special_ids(metadata, &tokens)?;
        // An embedded tokenizer.json names its special tokens itself; the token types of the file may be missing or wrong.
        // `encode_plain` leaves special tokens as text, so every one of them has to be known here.
        let known: HashSet<u32> = special_ids.iter().copied().collect();
        special_ids.extend(tokenizer.get_added_tokens_decoder().iter().filter(|(id, t)| t.special && !known.contains(id)).map(|(id, _)| *id));
        special_ids.sort_unstable();
        // Flags: from the stored tokenizer.json when the file carries one, else the rule llama.cpp derives by model name.
        let hf_flags = metadata
            .get("tokenizer.huggingface.json")
            .and_then(Value::as_str)
            .map(|s| added_token_flags(s.as_bytes()))
            .unwrap_or_default();
        let mut special = special_ids
            .iter()
            .map(|id| {
                let lit = tokens[*id as usize].clone();
                let (lstrip, rstrip, single_word) = if !hf_flags.is_empty() || metadata.contains_key("tokenizer.huggingface.json") {
                    let f = hf_flags.get(&lit).copied().unwrap_or((false, false, false));
                    (f.0, f.1, f.2)
                } else {
                    let f = llama_derived_flags(metadata, &lit);
                    (f.0, f.1, false)
                };
                SpecialTok { lit, id: *id, lstrip, rstrip, single_word }
            })
            .collect::<Vec<_>>();
        special.sort_by(|a, b| b.lit.len().cmp(&a.lit.len()).then_with(|| a.lit.cmp(&b.lit)));
        let preserved = ["<tool_call>", "</tool_call>"]
            .into_iter()
            .collect::<HashSet<_>>();
        let (eos_ids, eot_ids, bos_ids, add_eos) = resolve_eos_bos(metadata, &tokens, &special_ids)?;
        // User-defined tokens are ordinary text (Gemma has line breaks, space runs, `<table>`, `<code>`): transformers
        // hides only tokens marked `special`, llama.cpp only control and unused ones. Some files type their control
        // tokens as user-defined, so an end or start token and everything written `<|...|>` stays hidden.
        let types = metadata.get("tokenizer.ggml.token_type").and_then(Value::as_array);
        let is_text = |token: &str, id: u32| {
            types.and_then(|t| t.get(id as usize)).and_then(Value::as_i64) == Some(4)
                && !token.starts_with("<|")
                && !token.starts_with("<\u{ff5c}")
                && !eos_ids.contains(&id)
                && !bos_ids.contains(&id)
        };
        // User-defined tokens that are plain whitespace (Gemma has newline, double newline, tab and space runs) are
        // ordinary text:
        // llama.cpp renders every user-defined token and hides only control and unused ones.
        let skipped_special_ids: HashSet<u32> = special
            .iter()
            .filter(|s| !preserved.contains(s.lit.as_str()))
            .filter(|s| !s.lit.chars().all(char::is_whitespace))
            .filter(|s| !is_text(&s.lit, s.id))
            .map(|s| s.id)
            .collect();
        let add_bos = metadata
            .get("tokenizer.ggml.add_bos_token")
            .and_then(Value::as_bool)
            .unwrap_or_else(|| {
                default_add_bos(
                    metadata.get("tokenizer.ggml.model").and_then(Value::as_str),
                    metadata.get("tokenizer.ggml.pre").and_then(Value::as_str),
                    !bos_ids.is_empty(),
                )
            });
        let byte_map = byte_level_map();
        let grammar_bytes = tokens
            .iter()
            .enumerate()
            .map(|(id, token)| {
                if special_ids.contains(&(id as u32)) && skipped_special_ids.contains(&(id as u32)) {
                    let mut bytes = vec![0xff];
                    bytes.extend_from_slice(token.as_bytes());
                    bytes
                } else if let Some(vocab) = &rwkv {
                    vocab.token_bytes(id as u32).to_vec()
                } else if special_ids.contains(&(id as u32)) {
                    // a user-defined token is the text the decoder writes for it, never spelled in the byte alphabet
                    if byte_level { token.as_bytes().to_vec() } else { token.replace('▁', " ").into_bytes() }
                } else if grammar_byte_fallback {
                    byte_fallback_token(token)
                        .map(|byte| vec![byte])
                        .unwrap_or_else(|| token.replace('▁', " ").into_bytes())
                } else if byte_level || pre_type == "k2-horizon" || pre_type == "k2_horizon" {
                    token
                        .chars()
                        .flat_map(|c| {
                            byte_map
                                .get(&c)
                                .copied()
                                .map(|b| vec![b])
                                .unwrap_or_else(|| c.to_string().into_bytes())
                        })
                        .collect()
                } else {
                    token.replace('▁', " ").into_bytes()
                }
            })
            .collect();
        let fim = fim_tokens(metadata, &special).map(Box::new);
        let whole_text = serialized_hf.is_some()
            && spm.is_none()
            && rwkv.is_none()
            && special.iter().all(|s| tokenizer.get_added_vocabulary().get_vocab().get(&s.lit) == Some(&s.id));
        let (tokenizer, plain_added) = prompt_ready(tokenizer)?;
        Ok(Self {
            tokenizer,
            plain_added,
            special,
            skipped_special_ids,
            vocab_size: tokens.len(),
            eos_ids,
            eot_ids,
            bos_ids,
            chat_template: metadata
                .get("tokenizer.chat_template")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned(),
            mask: metadata.get("tokenizer.ggml.mask_token_id").and_then(Value::as_u64).and_then(|n| u32::try_from(n).ok()),
            sep: metadata
                .get("tokenizer.ggml.seperator_token_id")
                .or_else(|| metadata.get("tokenizer.ggml.separator_token_id"))
                .and_then(Value::as_u64)
                .and_then(|n| u32::try_from(n).ok()),
            add_bos,
            add_eos,
            grammar_bytes,
            sentencepiece,
            spm,
            rwkv,
            whole_text,
            fim,
        })
    }

    /// FIM control tokens of this checkpoint, if the GGUF declares or the vocabulary contains them.
    pub fn fim(&self) -> Option<&Fim> {
        self.fim.as_deref()
    }

    /// Vocabulary id of a token string (base vocab first, then added
    /// special tokens); used by the TTS prompt builder for role ids.
    pub fn token_id_of(&self, tok: &str) -> Option<u32> {
        self.tokenizer.get_vocab(false).get(tok).copied().or_else(|| self.tokenizer.get_added_vocabulary().get_vocab().get(tok).copied()).or_else(|| self.special_token_id(tok))
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }
    pub fn eos_ids(&self) -> &[u32] {
        &self.eos_ids
    }
    /// End-of-turn tokens: chat requests stop on them, raw completions do not.
    pub fn eot_ids(&self) -> &[u32] {
        &self.eot_ids
    }
    pub fn bos_ids(&self) -> &[u32] {
        &self.bos_ids
    }

    /// Whether the decoder leaves this token out of an answer (control tokens).
    pub fn is_hidden(&self, id: u32) -> bool {
        self.skipped_special_ids.contains(&id)
    }

    /// The bytes one token stands for (the text of a special token), empty for an id outside the vocabulary.
    pub fn token_bytes(&self, id: u32) -> &[u8] {
        let bytes = self.grammar_bytes.get(id as usize).map(Vec::as_slice).unwrap_or_default();
        bytes.strip_prefix(&[0xff]).unwrap_or(bytes)
    }

    pub fn grammar_factory(&self) -> Result<llguidance::ParserFactory, String> {
        self.grammar_factory_with(&[])
    }

    /// Like [`grammar_factory`](Self::grammar_factory), and the special tokens whose text is one of `literals` (the call
    /// markers of the tool parser; `<tool_call>` and `</tool_call>` always) are matched as the text they stand for.
    ///
    /// A special token is otherwise a byte string that no grammar literal can spell, so a grammar for tool calls could only
    /// reach `<tool_call>` through the plain pieces `<`, `tool`, `_call`, `>`. A model that was trained to write the single
    /// token then finds its call blocked, answers in prose and the call never comes.
    pub fn grammar_factory_with(&self, literals: &[&str]) -> Result<llguidance::ParserFactory, String> {
        use llguidance::toktrie::{ApproximateTokEnv, TokEnv, TokRxInfo, TokTrie};
        let info = TokRxInfo::new(self.vocab_size as u32, self.eos_ids[0]);
        let mut bytes = self.grammar_bytes.clone();
        plain_call_markers(&mut bytes, literals);
        let trie = TokTrie::from(&info, &bytes).with_eos_tokens(&self.eos_ids);
        let env: TokEnv = std::sync::Arc::new(ApproximateTokEnv::new(trie));
        llguidance::ParserFactory::new_simple(&env)
            .map_err(|e| format!("cannot initialize grammar tokenizer: {e}"))
    }

    /// Incremental decoder state for a streamed answer: the ids fed so
    /// far and the text already emitted. Each [`push`](Self::push) decodes
    /// only the new suffix (with a small lookback for byte-level pieces
    /// that split a code point), instead of the whole id list per token.
    pub fn new_stream(&self) -> TokenStream<'_> {
        TokenStream { bundle: self, ids: Vec::new(), emitted: String::new(), checkpoint: 0, keep: Vec::new() }
    }

    /// Encodes with special tokens: BOS follows `tokenizer.ggml.add_bos_token`, EOS follows
    /// `tokenizer.ggml.add_eos_token`, and neither is repeated if the text already carries it.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
        let mut ids = self.encode_with_bos(text, self.add_bos)?;
        if self.add_eos {
            if let Some(&eos) = self.eos_ids.first() {
                if !ids.ends_with(&[eos]) {
                    ids.push(eos);
                }
            }
        }
        Ok(ids)
    }

    pub fn encode_without_bos(&self, text: &str) -> Result<Vec<u32>, String> {
        self.encode_with_bos(text, false)
    }

    fn encode_with_bos(&self, text: &str, add_bos: bool) -> Result<Vec<u32>, String> {
        let mut ids = Vec::new();
        let starts_with_bos = self.bos_ids.iter().any(|&bos_id| {
            self.special
                .iter()
                .any(|s| s.id == bos_id && text.starts_with(s.lit.as_str()))
        });
        if add_bos && !starts_with_bos {
            if let Some(&bos) = self.bos_ids.first() {
                ids.push(bos);
            }
        }
        if self.special.is_empty() {
            ids.extend(self.encode_plain(text)?);
            return Ok(ids);
        }
        // A tokenizer built from the checkpoint's own serialized tokenizer.json splits
        // its added tokens itself, with their normalized/single-word/strip flags and
        // the normalizer running over the whole text. Segmenting here and encoding
        // each piece separately would re-apply that normalizer per piece (a prepended
        // space would glue ▁ onto the word after an added token, and a piece ending
        // at a special would lose its own). Encode the whole text when every special
        // is an added token of the library tokenizer (decided once at load); a
        // vocab-only control token keeps the manual split below.
        if self.whole_text {
            ids.extend(self.tokenizer.encode(text, false).map(|e| e.get_ids().to_vec()).map_err(|e| format!("tokenization failed: {e}"))?);
            return Ok(ids);
        }
        // Next special by scanning for the first byte of any special once, instead of
        // searching the whole tail once per special per segment: the searches below only
        // run at positions where a special can start.
        let mut first_bytes: Vec<u8> = Vec::new();
        for s in &self.special {
            if let Some(b) = s.lit.as_bytes().first() {
                if !first_bytes.contains(b) {
                    first_bytes.push(*b);
                }
            }
        }
        let bytes = text.as_bytes();
        let mut cursor = 0;
        while cursor < text.len() {
            // Earliest accepted position at/after cursor starting with any special literal
            // (longest literal wins at one position). A single_word match that is not a whole
            // word is postponed, as in the tokenizers crate: the run from cursor stays one
            // plain piece (merges may cross that place) and the search resumes after it.
            let mut found: Option<(usize, &SpecialTok)> = None;
            let mut scan = cursor;
            while scan < text.len() {
                if first_bytes.contains(&bytes[scan]) {
                    for s in &self.special {
                        if !text[scan..].starts_with(s.lit.as_str()) {
                            continue;
                        }
                        if s.single_word {
                            let before_word = text[..scan].chars().next_back().is_some_and(|c| c.is_alphanumeric() || c == '_');
                            let after_word = text[scan + s.lit.len()..].chars().next().is_some_and(|c| c.is_alphanumeric() || c == '_');
                            if before_word || after_word {
                                continue;
                            }
                        }
                        if found.as_ref().is_none_or(|(p, prev)| scan < *p || (scan == *p && s.lit.len() > prev.lit.len())) {
                            found = Some((scan, s));
                        }
                    }
                    if found.is_some() {
                        break;
                    }
                }
                scan += 1;
            }
            let Some((start, tok)) = found else {
                ids.extend(self.encode_plain(&text[cursor..])?);
                break;
            };
            if start > cursor {
                let mut seg_end = start;
                if tok.lstrip {
                    while seg_end > cursor && text[..seg_end].chars().next_back().is_some_and(char::is_whitespace) {
                        seg_end -= text[..seg_end].chars().next_back().unwrap().len_utf8();
                    }
                }
                if seg_end > cursor {
                    ids.extend(self.encode_plain(&text[cursor..seg_end])?);
                }
            }
            ids.push(tok.id);
            cursor = start + tok.lit.len();
            if tok.rstrip {
                while cursor < text.len() && text[cursor..].chars().next().is_some_and(char::is_whitespace) {
                    cursor += text[cursor..].chars().next().unwrap().len_utf8();
                }
            }
        }
        Ok(ids)
    }

    /// The mask token id (`tokenizer.ggml.mask_token_id`), if the GGUF declares one.
    pub fn mask_token_id(&self) -> Option<u32> {
        self.mask
    }

    /// The separator token id (`tokenizer.ggml.seperator_token_id`), if declared.
    pub fn sep_token_id(&self) -> Option<u32> {
        self.sep
    }

    /// Encodes text with the model's tokenizer, without BOS, EOS or special-token parsing.
    pub fn encode_plain(&self, text: &str) -> Result<Vec<u32>, String> {
        if let Some(rwkv) = &self.rwkv {
            return Ok(rwkv.encode(text));
        }
        if let (Some(spm), Some(options)) = (&self.spm, self.sentencepiece) {
            return Ok(spm.encode(text, options.add_space_prefix));
        }
        let sentencepiece_text = self
            .sentencepiece
            .map(|options| normalize_sentencepiece_input(text, options));
        let text = sentencepiece_text.as_deref().unwrap_or(text);
        // The steps of `Tokenizer::encode` with `plain_added`: special tokens stay text, other added tokens are found. The post-processor is
        // left out, BOS and EOS follow the flags of the bundle.
        let failed = |error| format!("GGUF tokenization failed: {error}");
        let mut pieces = self.plain_added.extract_and_normalize(self.tokenizer.get_normalizer(), text);
        if let Some(split) = self.tokenizer.get_pre_tokenizer() {
            split.pre_tokenize(&mut pieces).map_err(failed)?;
        }
        self.tokenizer.get_model().tokenize_in_pretokenized(&mut pieces, None).map_err(failed)?;
        let encoding = pieces.into_encoding(None, 0, OffsetType::None).map_err(failed)?;
        Ok(encoding.get_ids().to_vec())
    }

    /// The texts of all special tokens.
    pub fn special_texts(&self) -> Vec<String> {
        self.special.iter().map(|s| s.lit.clone()).collect()
    }

    /// Id of a special token with exactly this literal text (for example `</think>`).
    pub fn special_token_id(&self, literal: &str) -> Option<u32> {
        self.special.iter().find(|s| s.lit == literal).map(|s| s.id)
    }

    /// Whether `id` is a special token (membership in the special table, no decode).
    pub fn is_special_id(&self, id: u32) -> bool {
        self.special.iter().any(|s| s.id == id)
    }

    /// The literal text of the special token with this id, if any.
    pub fn special_token_id_by_id(&self, id: u32) -> Option<String> {
        self.special.iter().find(|s| s.id == id).map(|s| s.lit.clone())
    }

    /// Decodes like `decode(ids, true)` but writes the given marker tokens as their literal text,
    /// so reasoning tags that are special tokens stay visible to the chat parser.
    pub fn decode_keeping(&self, ids: &[u32], keep: &[(u32, String)]) -> Result<String, String> {
        if keep.is_empty() {
            return self.decode(ids, true);
        }
        let mut output = String::new();
        let mut start = 0;
        for (index, id) in ids.iter().enumerate() {
            if let Some((_, literal)) = keep.iter().find(|(marker, _)| marker == id) {
                output.push_str(&self.decode(&ids[start..index], true)?);
                output.push_str(literal);
                start = index + 1;
            }
        }
        output.push_str(&self.decode(&ids[start..], true)?);
        Ok(output)
    }

    /// Decodes a completion (not a chat reply): like `decode(ids, true)`, but a SentencePiece
    /// answer keeps the leading space of its first piece. llama.cpp detokenizes every piece
    /// literally (`▁Aurora` becomes ` Aurora`), and vLLM's incremental detokenizer does the same;
    /// the `tokenizers` decoder used here drops that first space, which would glue the answer to
    /// the prompt in a completion. Chat replies are decoded the other way and stay unchanged.
    pub fn decode_completion(&self, ids: &[u32]) -> Result<String, String> {
        let text = self.decode(ids, true)?;
        if self.sentencepiece.is_none() || text.starts_with(' ') {
            return Ok(text);
        }
        let first = ids
            .iter()
            .copied()
            .find(|id| !self.skipped_special_ids.contains(id));
        let leading = first
            .and_then(|id| self.tokenizer.id_to_token(id))
            .is_some_and(|piece| piece.starts_with('▁'));
        Ok(if leading { format!(" {text}") } else { text })
    }

    pub fn decode(&self, ids: &[u32], skip_special: bool) -> Result<String, String> {
        if let Some(rwkv) = &self.rwkv {
            let kept: Vec<u32> = ids.iter().copied().filter(|id| !(skip_special && self.skipped_special_ids.contains(id))).collect();
            return Ok(rwkv.decode(&kept));
        }
        if !skip_special || self.skipped_special_ids.is_empty() {
            return self
                .tokenizer
                .decode(ids, skip_special)
                .map_err(|error| format!("GGUF detokenization failed: {error}"));
        }
        let mut output = String::new();
        let mut ordinary = Vec::new();
        for id in ids {
            if self.skipped_special_ids.contains(id) {
                if !ordinary.is_empty() {
                    output.push_str(
                        &self
                            .tokenizer
                            .decode(&ordinary, true)
                            .map_err(|error| format!("GGUF detokenization failed: {error}"))?,
                    );
                    ordinary.clear();
                }
            } else {
                ordinary.push(*id);
            }
        }
        if !ordinary.is_empty() {
            output.push_str(
                &self
                    .tokenizer
                    .decode(&ordinary, true)
                    .map_err(|error| format!("GGUF detokenization failed: {error}"))?,
            );
        }
        Ok(output)
    }
}

/// Regular expressions llama.cpp applies, in order, before byte-level BPE for a given
/// `tokenizer.ggml.pre` value (llama.cpp `llm_tokenizer_bpe::regex_exprs`). Every entry of
/// the returned slice is one split pass over the text, in llama.cpp order. `None` means the
/// classic GPT-2 splitting, which `build_legacy_bpe` announces with a warning.
fn pre_patterns(pre_type: &str) -> Option<&'static [&'static str]> {
    const LLAMA3: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
    const QWEN2: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
    const K2: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?(?:\p{L}|\p{M}|\u200C|\u200D)+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
    const GPT4O: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
    const DEEPSEEK3: [&str; 3] = [
        r"\p{N}{1,3}",
        r"[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+",
        r##"[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"##,
    ];
    const DEFAULT: [&str; 4] = [
        r"[\p{P}\$\+<=>\^~\|]+",
        r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)",
        r"\p{N}+",
        r"[0-9][0-9][0-9]",
    ];
    const MINICPM5: [&str; 2] = [
        r"\p{N}{1,3}",
        r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}+| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    ];
    const DEEPSEEK_LLM: [&str; 6] = [
        r"[\r\n]",
        r"\s?[A-Za-zµÀ-ÖØ-öø-ƺƼ-ƿǄ-ʓʕ-ʯͰ-ͳͶͷͻ-ͽͿΆΈ-ΊΌΎ-ΡΣ-ϵϷ-ҁҊ-ԯԱ-ՖႠ-ჅᎠ-Ᏽᏸ-ᏽᲐ-ᲺᲽ-Ჿᴀ-ᴫᵫ-ᵷᵹ-ᶚḀ-ἕἘ-Ἕἠ-ὅὈ-Ὅὐ-ὗὙὛὝὟ-ώᾀ-ᾴᾶ-ᾼιῂ-ῄῆ-ῌῐ-ΐῖ-Ίῠ-Ῥῲ-ῴῶ-ῼℂℇℊ-ℓℕℙ-ℝℤΩℨK-ℭℯ-ℴℹℼ-ℿⅅ-ⅉⅎↃↄⰀ-ⱻⱾ-ⳤⳫ-ⳮⳲⳳꙀ-ꙭꚀ-ꚛꜢ-ꝯꝱ-ꞇꞋ-ꞎꭰ-ꮿﬀ-ﬆﬓ-ﬗＡ-Ｚａ-ｚ𐐀-𐑏𐒰-𐓓𐓘-𐓻𐲀-𐲲𐳀-𐳲𑢠-𑣟𞤀-𞥃]+",
        r"\s?[!-/:-~！-／：-～‘-‟　-。]+",
        r"\s+$",
        r"[一-龥ࠀ-一가-퟿]+",
        r"\p{N}+",
    ];
    const DEEPSEEK_CODER: [&str; 5] = [
        r"[\r\n]",
        r"\s?\p{L}+",
        r"\s?\p{P}+",
        r"[一-龥ࠀ-一가-퟿]+",
        r"\p{N}",
    ];
    const SPARK2_5: [&str; 4] = [
        r"\p{N}{1,3}",
        r"[一-龥぀-ゟ゠-ヿ]+",
        r##"[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+|[\r\n]|\s+(?!\S)|\s+"##,
        r"\p{N}",
    ];
    const YOUTU: [&str; 2] = [
        r"[가-힣ㄱ-ㆎ]+|[！…“”‘’—：；，、-〿︰-﹏]+|[ㄅ-ㄯ]+|[一-龥぀-ゟ゠-ヿ]+",
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    ];
    const FALCON: [&str; 3] = [
        r"[\p{P}\$\+<=>\^~\|`]+",
        r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)",
        r"[0-9][0-9][0-9]",
    ];
    const GPT2: [&str; 1] = [
        r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)",
    ];
    const STARCODER: [&str; 2] = [
        r"\p{N}",
        r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)",
    ];
    const JAIS2: [&str; 1] = [
        r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s{512}(?!\S)|\s{256}(?!\S)|\s{128}(?!\S)|\s{64}(?!\S)|\s{32}(?!\S)|\s{16}(?!\S)|\s{8}(?!\S)|\s{4}(?!\S)|\s{1,2}(?!\S)|\s{1}",
    ];
    const PORO: [&str; 1] = [
        r" ?[^(\s|.,!?…。，、।۔،)]+",
    ];
    const VIKING: [&str; 2] = [
        r" ?[^(\s|.,!?…。，、।۔،)]+",
        r"\p{N}",
    ];
    const TEKKEN: [&str; 1] = [
        r"[^\r\n\p{L}\p{N}]?((?=[\p{L}])([^a-z]))*((?=[\p{L}])([^A-Z]))+|[^\r\n\p{L}\p{N}]?((?=[\p{L}])([^a-z]))+((?=[\p{L}])([^A-Z]))*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    ];
    // llama.cpp LLAMA_VOCAB_PRE_TYPE_TEKKEN_NUM3 (llama-vocab.cpp:644): tekken words, numbers
    // split into right-aligned groups of three digits, the same trailing alternatives.
    const TEKKEN_NUM3: [&str; 1] = [
        r"[^\r\n\p{L}\p{N}]?((?=[\p{L}])([^a-z]))*((?=[\p{L}])([^A-Z]))+|[^\r\n\p{L}\p{N}]?((?=[\p{L}])([^a-z]))+((?=[\p{L}])([^A-Z]))*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    ];
    const EXAONE_MOE: [&str; 1] = [
        r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?(?:\p{L}\p{M}*(?: \p{L}\p{M}*)*)+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]?|\s*[\r\n]|\s+(?!\S)|\s+",
    ];
    const CHAMELEON: [&str; 6] = [
        r"<sentinel:[0-9]+>",
        r"(IMGIMG)((A|B|C|D|E|F|G|H|I){1,4})Z",
        r"([\t\n]|    |  )",
        r"\p{N}",
        r"[\p{P}!-/:-@\[-`{-~]",
        r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)",
    ];
    const GRANITE_EMB_MULTI: [&str; 1] = [
        r"[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))*((?=[\p{L}\p{M}])([^A-Z]))+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))+((?=[\p{L}\p{M}])([^A-Z]))*(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    ];
    const TINY_AYA: [&str; 2] = [
        r"\d{1,3}(?=(?:\d{3})*\b)",
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    ];
    const BAILINGMOE: [&str; 1] = [
        r"'(?:[sSdDmMtT]|[lL][lL]|[vV][eE]|[rR][eE])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+",
    ];
    const SEED_CODER: [&str; 1] = [
        r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1}| ?[^\s\p{L}\p{N}\r\n]+|\s*[\r\n]+|\s+(?!\S)|\s+",
    ];
    const UFAKZEKA: [&str; 1] = [
        r"[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    ];
    const LAGUNA: [&str; 2] = [
        r"[^\n]+|[\n]+",
        r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    ];
    match pre_type {
        "llama-bpe" | "llama3" | "dbrx" | "smaug-bpe" | "llama-v3" | "falcon3" | "falcon-h1" | "pixtral" | "midm-2.0" | "lfm2" | "lfm3" | "jina-v5-nano" | "chatglm-bpe" | "glm4" | "glm5" | "nanbeige" | "smollm3" => Some(&[LLAMA3]),
        "qwen2" | "qwen35" | "qwen3_5" | "qwen3.5" | "qwen3" | "qwen4" | "qwen" | "deepseek-r1-qwen" | "kormo" | "f2llmv2" | "stablelm2" | "megrez" | "hunyuan" | "grok-2" | "solar-open" => Some(&[QWEN2]),
        "k2-horizon" | "k2_horizon" => Some(&[K2]),
        "gpt-4o" | "llama4" | "kimi-k2" | "minimax-m2" | "kanana2" | "talkie" | "inkling2" => Some(&[GPT4O]),
        "deepseek-v3" | "hunyuan-dense" | "hy_v4" | "joyai-llm" => Some(&DEEPSEEK3),
        "default" => Some(&DEFAULT),
        "minicpm5" | "minicpm5_moe" | "minicpm5-moe" => Some(&MINICPM5),
        "deepseek-llm" => Some(&DEEPSEEK_LLM),
        "deepseek-coder" => Some(&DEEPSEEK_CODER),
        "spark2_5" => Some(&SPARK2_5),
        "youtu" | "youtu_llm" => Some(&YOUTU),
        "falcon" => Some(&FALCON),
        "mpt" | "gpt-2" | "phi-2" | "jina-es" | "jina-de" | "gigachat" | "jina-v2-es" | "jina-v2-de" | "a.x-4.0" | "mellum" | "modern-bert" | "jina-v1-en" | "jina-v2-code" | "roberta-bpe" | "olmo" | "jais" | "exaone4" | "trillion" | "granite-docling" => Some(&GPT2),
        "starcoder" | "refact" | "command-r" | "smollm" | "codeshell" | "exaone" | "minerva-7b" | "mellum2" => Some(&STARCODER),
        "jais-2" => Some(&JAIS2),
        "poro-chat" | "bloom" | "gpt3-finnish" => Some(&PORO),
        "viking" => Some(&VIKING),
        "tekken" => Some(&TEKKEN),
        "tekken-num3" => Some(&TEKKEN_NUM3),
        "exaone-moe" => Some(&EXAONE_MOE),
        "chameleon" => Some(&CHAMELEON),
        "granite-embed-multi-97m" => Some(&GRANITE_EMB_MULTI),
        "tiny_aya" | "cohere2moe" => Some(&TINY_AYA),
        "bailingmoe" | "bailingmoe2" | "bailingmoe3" | "llada-moe" => Some(&BAILINGMOE),
        "seed-coder" => Some(&SEED_CODER),
        "ufakzeka" => Some(&UFAKZEKA),
        "laguna" => Some(&LAGUNA),
        _ => None,
    }
}

/// The tokenizer of Gemma 4 (`tokenizer.ggml.model == "gemma4"`): BPE over the vocabulary with the merges of the file, spaces
/// written as `▁` (a normalizer, as in the checkpoint's tokenizer.json), `<0xHH>` byte tokens for what the vocabulary lacks, and
/// no prefix space.
fn build_gemma4_bpe(metadata: &serde_json::Map<String, Value>, tokens: &[String]) -> Result<Tokenizer, String> {
    use tokenizers::decoders::DecoderWrapper;
    use tokenizers::normalizers::Replace;
    let mut vocab = ahash::AHashMap::with_capacity(tokens.len());
    for (id, token) in tokens.iter().enumerate() {
        vocab.insert(token.clone(), u32::try_from(id).map_err(|_| "GGUF vocabulary exceeds u32 IDs")?);
    }
    let merges = metadata
        .get("tokenizer.ggml.merges")
        .and_then(Value::as_array)
        .ok_or("the Gemma 4 GGUF has no tokenizer.ggml.merges")?
        .iter()
        .filter_map(Value::as_str)
        .filter_map(|merge| {
            let (left, right) = merge.split_once(' ')?;
            let joined = format!("{left}{right}");
            (vocab.contains_key(left) && vocab.contains_key(right) && vocab.contains_key(&joined))
                .then(|| (left.to_owned(), right.to_owned()))
        })
        .collect::<Vec<_>>();
    let unknown = metadata
        .get("tokenizer.ggml.unknown_token_id")
        .and_then(Value::as_u64)
        .and_then(|id| tokens.get(id as usize).cloned())
        .unwrap_or_else(|| "<unk>".to_owned());
    let model = BPE::builder()
        .vocab_and_merges(vocab, merges)
        .byte_fallback(true)
        .unk_token(unknown)
        .fuse_unk(true)
        .ignore_merges(false)
        .build()
        .map_err(|error| format!("cannot build the Gemma 4 tokenizer: {error}"))?;
    let mut tokenizer = Tokenizer::new(model);
    tokenizer
        .with_normalizer(Some(Replace::new(" ", "▁").map_err(|error| error.to_string())?))
        .map_err(|error| error.to_string())?;
    tokenizer.with_decoder(Some(DecoderSequence::new(vec![
        DecoderWrapper::Replace(Replace::new("▁", " ").map_err(|error| error.to_string())?),
        DecoderWrapper::ByteFallback(ByteFallback::default()),
        DecoderWrapper::Fuse(Fuse::default()),
    ])));
    Ok(tokenizer)
}

fn build_legacy_bpe(
    metadata: &serde_json::Map<String, Value>,
    tokens: &[String],
    byte_level: bool,
    pre_type: &str,
) -> Result<Tokenizer, String> {
    let mut vocab = ahash::AHashMap::with_capacity(tokens.len());
    for (id, token) in tokens.iter().enumerate() {
        let id = u32::try_from(id).map_err(|_| "GGUF vocabulary exceeds u32 IDs")?;
        vocab.insert(token.clone(), id);
    }
    let merges = metadata
        .get("tokenizer.ggml.merges")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .filter_map(|merge| {
            let (left, right) = merge.split_once(' ')?;
            // Some checkpoints (GLM-4) list merges whose result is not a vocabulary entry; such a merge can never
            // produce a token, so it is dropped instead of failing the whole tokenizer.
            let joined = format!("{left}{right}");
            (vocab.contains_key(left) && vocab.contains_key(right) && vocab.contains_key(&joined))
                .then(|| (left.to_owned(), right.to_owned()))
        })
        .collect::<Vec<_>>();
    let ignore_merges = metadata
        .get("tokenizer.ggml.ignore_merges")
        .and_then(Value::as_bool)
        .unwrap_or(pre_type == "qwen4");
    let model = BPE::builder()
        .vocab_and_merges(vocab, merges)
        .ignore_merges(ignore_merges)
        .build()
        .map_err(|error| format!("cannot build GGUF BPE tokenizer: {error}"))?;
    let mut tokenizer = Tokenizer::new(model);
    if let Some(patterns) = pre_patterns(pre_type) {
        let mut steps = Vec::new();
        for pattern in patterns {
            let split = Split::new(
                SplitPattern::Regex((*pattern).to_string()),
                SplitDelimiterBehavior::Isolated,
                false,
            )
            .map_err(|error| format!("cannot create {pre_type} split pre-tokenizer: {error}"))?;
            steps.push(split.into());
        }
        steps.push(ByteLevel::new(false, true, false).into());
        tokenizer.with_pre_tokenizer(Some(Sequence::new(steps)));
        tokenizer.with_decoder(Some(ByteLevelDecoder::new(false, true, true)));
    } else if byte_level {
        if !pre_type.is_empty() {
            warn_unknown_pre(pre_type);
        }
        tokenizer.with_pre_tokenizer(Some(ByteLevel::new(false, true, true)));
        tokenizer.with_decoder(Some(ByteLevelDecoder::new(false, true, true)));
    } else {
        tokenizer.with_decoder(Some(Fuse::default()));
    }
    Ok(tokenizer)
}

/// Announces an unknown `tokenizer.ggml.pre` before the tokenizer falls back to the GPT-2
/// splitting, so a new pre-tokenizer type shows up in the log instead of silently producing
/// different tokens. Every value is reported once per process.
fn warn_unknown_pre(pre_type: &str) {
    use std::sync::{Mutex, OnceLock};
    static WARNED: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();
    let warned = WARNED.get_or_init(|| Mutex::new(HashSet::new()));
    let mut warned = warned.lock().unwrap_or_else(|error| error.into_inner());
    if warned.insert(pre_type.to_owned()) {
        eprintln!(
            "WARNING: unknown tokenizer.ggml.pre '{pre_type}': falling back to GPT-2 splitting. Token ids can differ from the model's \
             reference tokenizer (digits, whitespace, punctuation); convert the checkpoint with fllm-rs convert (it stores the exact \
             tokenizer) or report the name"
        );
    }
}

/// Translates the pre-`prepend_scheme` Metaspace form when reading a `tokenizer.json`:
/// the old `add_prefix_space` bool decided the scheme (`false` = never prepend, `true` =
/// always; XVERSE-MoE ships the bare bool, which the current `tokenizers` crate rejects
/// because its default scheme is `always`). Files already carrying `prepend_scheme` keep it,
/// except a `false` prefix flag, which only matches `never`.
fn translate_legacy_metaspace(bytes: &[u8]) -> Vec<u8> {
    fn walk(v: &mut Value) -> bool {
        let mut changed = false;
        match v {
            Value::Object(map) => {
                if map.get("type").and_then(Value::as_str) == Some("Metaspace") {
                    match map.get("add_prefix_space").and_then(Value::as_bool) {
                        Some(false) => {
                            map.insert("prepend_scheme".into(), Value::String("never".into()));
                            changed = true;
                        }
                        Some(true) if !map.contains_key("prepend_scheme") => {
                            map.insert("prepend_scheme".into(), Value::String("always".into()));
                            changed = true;
                        }
                        _ => {}
                    }
                }
                for child in map.values_mut() {
                    changed |= walk(child);
                }
            }
            Value::Array(list) => {
                for child in list.iter_mut() {
                    changed |= walk(child);
                }
            }
            _ => {}
        }
        changed
    }
    let Ok(mut v) = serde_json::from_slice::<Value>(bytes) else {
        return bytes.to_vec();
    };
    if walk(&mut v) {
        v.to_string().into_bytes()
    } else {
        bytes.to_vec()
    }
}

fn tokenizer_from_hf_json(
    bytes: &[u8],
    gguf_tokens: &[String],
    token_types: Option<&[Value]>,
) -> Result<Tokenizer, String> {
    let translated = translate_legacy_metaspace(bytes);
    let tokenizer = Tokenizer::from_bytes(translated.as_slice())
        .map_err(|error| format!("cannot parse tokenizer.huggingface.json: {error}"))?;
    let vocab = tokenizer.get_vocab(true);
    if vocab.len() > gguf_tokens.len()
        || token_types.is_some_and(|types| types.len() != gguf_tokens.len())
    {
        return Err(format!(
            "tokenizer.huggingface.json vocabulary has {} entries but GGUF has {}",
            vocab.len(),
            gguf_tokens.len()
        ));
    }
    for (id, token) in gguf_tokens.iter().enumerate() {
        let expected_id = u32::try_from(id).map_err(|_| "GGUF vocabulary exceeds u32 IDs")?;
        if vocab.get(token).copied() != Some(expected_id) {
            // HF embeddings often have trailing alignment rows. Only metadata
            // explicitly marked UNUSED may extend the exact tokenizer mapping.
            if !vocab.contains_key(token)
                && token_types
                    .and_then(|types| types.get(id))
                    .and_then(Value::as_u64)
                    == Some(5)
            {
                continue;
            }
            return Err(format!(
                "tokenizer.huggingface.json vocabulary ID mismatch at GGUF ID {id} for token {token:?}"
            ));
        }
    }
    for (token, &id) in &vocab {
        if gguf_tokens.get(id as usize) != Some(token) {
            return Err(format!(
                "tokenizer.huggingface.json token {token:?} ID {id} has no matching GGUF token"
            ));
        }
    }
    Ok(tokenizer)
}

fn build_unigram(
    metadata: &serde_json::Map<String, Value>,
    tokens: &[String],
    model_name: &str,
) -> Result<(Tokenizer, SentencePieceOptions, bool, Option<SpmEncoder>), String> {
    let charsmap = metadata
        .get("tokenizer.ggml.precompiled_charsmap")
        .map(|value| {
            value
                .as_array()
                .ok_or_else(|| "tokenizer.ggml.precompiled_charsmap must be an array".to_owned())
        })
        .transpose()?;
    // SentencePiece's normalization table (nmt_nfkc): T5-style models (llama.cpp's UGM tokenizer) apply it; the
    // `llama` model name is tokenized like llama.cpp's SPM tokenizer, which ignores the table.
    let charsmap_bytes: Vec<u8> = charsmap
        .map(|values| {
            values
                .iter()
                .map(|v| v.as_u64().and_then(|b| u8::try_from(b).ok()).ok_or_else(|| "tokenizer.ggml.precompiled_charsmap must hold bytes".to_owned()))
                .collect::<Result<Vec<_>, _>>()
        })
        .transpose()?
        .unwrap_or_default();

    let scores = if let Some(values) = metadata.get("tokenizer.ggml.scores") {
        let values = values
            .as_array()
            .ok_or_else(|| "tokenizer.ggml.scores must be an array".to_owned())?;
        if values.len() != tokens.len() {
            return Err("tokenizer.ggml.scores must match the token vocabulary length".into());
        }
        values
            .iter()
            .map(|value| {
                value
                    .as_f64()
                    .filter(|score| score.is_finite())
                    .ok_or_else(|| "GGUF Unigram scores must be finite numbers".to_owned())
            })
            .collect::<Result<Vec<_>, _>>()?
    } else {
        vec![0.0; tokens.len()]
    };

    let token_types = metadata
        .get("tokenizer.ggml.token_type")
        .map(|value| {
            value
                .as_array()
                .ok_or_else(|| "tokenizer.ggml.token_type must be an array".to_owned())
        })
        .transpose()?;
    let token_types = token_types.map(Vec::as_slice);
    if let Some(types) = token_types {
        if types.len() != tokens.len() {
            return Err("GGUF token_types must match the token vocabulary length".into());
        }
    }
    let explicit_unknown = metadata
        .get("tokenizer.ggml.unknown_token_id")
        .map(|value| {
            value.as_u64().ok_or_else(|| {
                "tokenizer.ggml.unknown_token_id must be an unsigned integer".to_owned()
            })
        })
        .transpose()?;
    let unknown_id = explicit_unknown
        .or_else(|| {
            token_types.and_then(|types| {
                types
                    .iter()
                    .position(|token_type| token_type.as_i64() == Some(2))
                    .map(|id| id as u64)
            })
        })
        .or(match model_name {
            // Defaults from llama.cpp's GGUF vocabulary loader for these two
            // model names; explicit GGUF unknown_token_id takes precedence.
            "llama" => Some(0),
            "t5" => Some(2),
            _ => None,
        })
        .ok_or_else(|| "GGUF Unigram tokenizer has no unknown_token_id".to_owned())?;
    let unknown_id =
        usize::try_from(unknown_id).map_err(|_| "GGUF Unigram unknown_token_id exceeds usize")?;
    if unknown_id >= tokens.len() {
        return Err(format!(
            "GGUF Unigram unknown_token_id {unknown_id} is outside the vocabulary"
        ));
    }

    let has_byte_tokens = has_complete_byte_fallback_vocab(tokens);
    let byte_fallback = match metadata.get("tokenizer.ggml.byte_fallback") {
        Some(value) => value
            .as_bool()
            .ok_or_else(|| "tokenizer.ggml.byte_fallback must be a boolean".to_owned())?,
        None => has_byte_tokens,
    };
    if byte_fallback && !has_byte_tokens {
        return Err(
            "GGUF Unigram byte_fallback is enabled but the vocabulary lacks all 256 <0xHH> tokens"
                .into(),
        );
    }
    if let Some(types) = token_types {
        let declares_byte_tokens = types.iter().any(|kind| kind.as_i64() == Some(6));
        if declares_byte_tokens && !has_byte_tokens {
            return Err(
                "GGUF declares byte tokens but does not contain a complete byte-fallback vocabulary"
                    .into(),
            );
        }
    }

    let spm = (model_name == "llama").then(|| SpmEncoder::new(tokens, &scores, unknown_id as u32));
    let pieces = tokens.iter().cloned().zip(scores).collect::<Vec<_>>();
    let model = Unigram::from(pieces, Some(unknown_id), byte_fallback)
        .map_err(|error| format!("cannot build GGUF Unigram tokenizer: {error}"))?;
    let mut tokenizer = Tokenizer::new(model);
    let add_space_default = model_name == "llama";
    let options = SentencePieceOptions {
        add_space_prefix: metadata_bool(
            metadata,
            "tokenizer.ggml.add_space_prefix",
            add_space_default,
        )?,
        remove_extra_whitespaces: metadata_bool(
            metadata,
            "tokenizer.ggml.remove_extra_whitespaces",
            false,
        )?,
    };
    if model_name == "t5" && !charsmap_bytes.is_empty() {
        use base64::Engine as _;
        let table = serde_json::json!({
            "type": "Precompiled",
            "precompiled_charsmap": base64::engine::general_purpose::STANDARD.encode(&charsmap_bytes),
        });
        // the tokenizers crate panics instead of failing on a malformed table
        let normalizer = std::panic::catch_unwind(|| serde_json::from_value::<tokenizers::NormalizerWrapper>(table))
            .map_err(|_| "tokenizer.ggml.precompiled_charsmap is not a valid SentencePiece normalization table".to_owned())?
            .map_err(|error| format!("invalid tokenizer.ggml.precompiled_charsmap: {error}"))?;
        tokenizer
            .with_normalizer(Some(normalizer))
            .map_err(|error| format!("cannot use tokenizer.ggml.precompiled_charsmap: {error}"))?;
    }
    // Whitespace cleanup and the initial prefix are applied in
    // encode_plain; Never here prevents the pre-tokenizer adding it twice.
    tokenizer.with_pre_tokenizer(Some(Metaspace::new('▁', PrependScheme::Never, true)));
    let decoder_scheme = if options.add_space_prefix {
        PrependScheme::First
    } else {
        PrependScheme::Never
    };
    if byte_fallback {
        tokenizer.with_decoder(Some(DecoderSequence::new(vec![
            ByteFallback::new().into(),
            MetaspaceDecoder::new('▁', decoder_scheme, true).into(),
        ])));
    } else {
        tokenizer.with_decoder(Some(MetaspaceDecoder::new('▁', decoder_scheme, true)));
    }
    Ok((tokenizer, options, byte_fallback, spm))
}

/// SentencePiece tokenization exactly as llama.cpp does it (`llm_tokenizer_spm`): every space becomes U+2581, the
/// text is cut into characters, and the adjacent pair whose concatenation is a piece with the highest score is
/// merged first (the leftmost one among equal scores) until no pair is left. Characters that are not pieces fall
/// back to their `<0xHH>` byte tokens. There is no pre-tokenizer: newlines, tabs and runs of spaces stay in the text.
struct SpmEncoder {
    vocab: ahash::AHashMap<String, u32>,
    scores: Vec<f32>,
    bytes: [Option<u32>; 256],
    unknown: u32,
}

impl SpmEncoder {
    fn new(tokens: &[String], scores: &[f64], unknown: u32) -> Self {
        let mut vocab = ahash::AHashMap::with_capacity(tokens.len());
        let mut bytes = [None; 256];
        for (id, token) in tokens.iter().enumerate() {
            vocab.entry(token.clone()).or_insert(id as u32);
            if let Some(byte) = byte_fallback_token(token) {
                bytes[byte as usize].get_or_insert(id as u32);
            }
        }
        Self {
            vocab,
            scores: scores.iter().map(|&s| s as f32).collect(),
            bytes,
            unknown,
        }
    }

    fn encode(&self, text: &str, add_space_prefix: bool) -> Vec<u32> {
        use std::cmp::Ordering;
        use std::collections::BinaryHeap;
        if text.is_empty() {
            return Vec::new();
        }
        let mut escaped = String::with_capacity(text.len() + 4);
        if add_space_prefix {
            escaped.push('\u{2581}');
        }
        escaped.extend(text.chars().map(|c| if c == ' ' { '\u{2581}' } else { c }));

        struct Symbol {
            text: String,
            prev: isize,
            next: isize,
        }
        let mut symbols = escaped
            .chars()
            .enumerate()
            .map(|(i, c)| Symbol {
                text: c.to_string(),
                prev: i as isize - 1,
                next: i as isize + 1,
            })
            .collect::<Vec<_>>();
        if let Some(last) = symbols.last_mut() {
            last.next = -1;
        }
        #[derive(PartialEq)]
        struct Bigram {
            score: f32,
            left: usize,
            right: usize,
            size: usize,
        }
        impl Eq for Bigram {}
        impl PartialOrd for Bigram {
            fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
                Some(self.cmp(other))
            }
        }
        impl Ord for Bigram {
            // max-heap: higher score first, then the smaller left index
            fn cmp(&self, other: &Self) -> Ordering {
                self.score.total_cmp(&other.score).then(other.left.cmp(&self.left))
            }
        }
        let mut heap = BinaryHeap::new();
        let push = |heap: &mut BinaryHeap<Bigram>, symbols: &[Symbol], left: isize, right: isize| {
            if left < 0 || right < 0 {
                return;
            }
            let (l, r) = (left as usize, right as usize);
            let mut joined = String::with_capacity(symbols[l].text.len() + symbols[r].text.len());
            joined.push_str(&symbols[l].text);
            joined.push_str(&symbols[r].text);
            if let Some(&id) = self.vocab.get(&joined) {
                heap.push(Bigram {
                    score: self.scores[id as usize],
                    left: l,
                    right: r,
                    size: joined.len(),
                });
            }
        };
        for i in 1..symbols.len() {
            push(&mut heap, &symbols, i as isize - 1, i as isize);
        }
        while let Some(top) = heap.pop() {
            let (l, r) = (top.left, top.right);
            if symbols[l].text.is_empty()
                || symbols[r].text.is_empty()
                || symbols[l].text.len() + symbols[r].text.len() != top.size
            {
                continue;
            }
            let right_text = std::mem::take(&mut symbols[r].text);
            symbols[l].text.push_str(&right_text);
            let next = symbols[r].next;
            symbols[l].next = next;
            if next >= 0 {
                symbols[next as usize].prev = l as isize;
            }
            let prev = symbols[l].prev;
            push(&mut heap, &symbols, prev, l as isize);
            push(&mut heap, &symbols, l as isize, next);
        }
        let mut ids = Vec::new();
        let mut at: isize = if symbols.is_empty() { -1 } else { 0 };
        while at >= 0 {
            let symbol = &symbols[at as usize];
            if let Some(&id) = self.vocab.get(&symbol.text) {
                ids.push(id);
            } else {
                for byte in symbol.text.bytes() {
                    ids.push(self.bytes[byte as usize].unwrap_or(self.unknown));
                }
            }
            at = symbol.next;
        }
        ids
    }
}

fn metadata_bool(
    metadata: &serde_json::Map<String, Value>,
    key: &str,
    default: bool,
) -> Result<bool, String> {
    metadata
        .get(key)
        .map(|value| {
            value
                .as_bool()
                .ok_or_else(|| format!("{key} must be a boolean"))
        })
        .transpose()
        .map(|value| value.unwrap_or(default))
}

fn normalize_sentencepiece_input(text: &str, options: SentencePieceOptions) -> String {
    if options.remove_extra_whitespaces {
        let collapsed = text.split_whitespace().collect::<Vec<_>>().join(" ");
        if collapsed.is_empty() {
            String::new()
        } else {
            // GGML's SentencePiece normalization emits one leading space for
            // each non-whitespace span when remove_extra_whitespaces is set.
            format!(" {collapsed}")
        }
    } else {
        let normalized = text
            .chars()
            .map(|ch| if ch.is_whitespace() { ' ' } else { ch })
            .collect::<String>();
        if options.add_space_prefix && normalized.chars().any(|ch| !ch.is_whitespace()) {
            format!(" {normalized}")
        } else {
            normalized
        }
    }
}

fn has_complete_byte_fallback_vocab(tokens: &[String]) -> bool {
    let mut found = [false; 256];
    for token in tokens {
        if let Some(byte) = byte_fallback_token(token) {
            found[byte as usize] = true;
        }
    }
    found.into_iter().all(|present| present)
}

/// Resolves the FIM control tokens of a checkpoint: the GGUF metadata keys first (as llama.cpp
/// does), then the literals of the known code-model families.
fn fim_tokens(
    metadata: &serde_json::Map<String, Value>,
    special: &[SpecialTok],
) -> Option<Fim> {
    let literal = |text: &str| -> Option<u32> {
        special
            .iter()
            .find(|s| s.lit == text)
            .map(|s| s.id)
    };
    let id = |key: &str| -> Option<u32> {
        metadata
            .get(key)
            .and_then(Value::as_u64)
            .and_then(|id| u32::try_from(id).ok())
    };
    if let (Some(prefix), Some(suffix), Some(middle)) = (
        id("tokenizer.ggml.fim_pre_token_id"),
        id("tokenizer.ggml.fim_suf_token_id"),
        id("tokenizer.ggml.fim_mid_token_id"),
    ) {
        let family = FIM_LITERALS
            .iter()
            .find(|(_, markers)| {
                [prefix, suffix, middle]
                    .iter()
                    .zip(markers)
                    .all(|(token, marker)| literal(marker) == Some(*token))
            })
            .map_or(FimFamily::Qwen, |(family, _)| *family);
        return Some(Fim {
            prefix,
            suffix,
            middle,
            pad: id("tokenizer.ggml.fim_pad_token_id"),
            rep: id("tokenizer.ggml.fim_rep_token_id").or_else(|| literal("<|repo_name|>")),
            sep: id("tokenizer.ggml.fim_sep_token_id"),
            family,
        });
    }
    FIM_LITERALS
        .iter()
        .find_map(|(family, markers)| {
            Some(Fim {
                prefix: literal(markers[0])?,
                suffix: literal(markers[1])?,
                middle: literal(markers[2])?,
                pad: id("tokenizer.ggml.fim_pad_token_id"),
                rep: id("tokenizer.ggml.fim_rep_token_id").or_else(|| literal("<|repo_name|>")),
                sep: id("tokenizer.ggml.fim_sep_token_id"),
                family: *family,
            })
        })
}

fn byte_fallback_token(token: &str) -> Option<u8> {
    let digits = token.strip_prefix("<0x")?.strip_suffix('>')?;
    if digits.len() != 2 {
        return None;
    }
    u8::from_str_radix(digits, 16).ok()
}

fn byte_level_map() -> std::collections::HashMap<char, u8> {
    let mut bytes: Vec<u8> = (b'!'..=b'~')
        .chain(0xa1..=0xac)
        .chain(0xae..=0xff)
        .collect();
    let mut chars: Vec<u32> = bytes.iter().map(|b| *b as u32).collect();
    let mut next = 256;
    for byte in 0u8..=255 {
        if !bytes.contains(&byte) {
            bytes.push(byte);
            chars.push(next);
            next += 1;
        }
    }
    chars
        .into_iter()
        .zip(bytes)
        .map(|(c, b)| (char::from_u32(c).unwrap(), b))
        .collect()
}

fn special_ids(
    metadata: &serde_json::Map<String, Value>,
    tokens: &[String],
) -> Result<Vec<u32>, String> {
    let mut ids = Vec::new();
    if let Some(types) = metadata
        .get("tokenizer.ggml.token_type")
        .and_then(Value::as_array)
    {
        if types.len() != tokens.len() {
            return Err("GGUF token_types must match the token vocabulary length".to_owned());
        }
        for (index, token_type) in types.iter().enumerate() {
            if matches!(token_type.as_i64(), Some(3..=5)) {
                ids.push(index as u32);
            }
        }
    } else {
        for (index, token) in tokens.iter().enumerate() {
            if token.len() > 4 && token.starts_with("<|") && token.ends_with("|>") {
                ids.push(index as u32);
            }
        }
    }
    Ok(ids)
}

/// Whether a prompt starts with BOS when the GGUF does not say (`tokenizer.ggml.add_bos_token` missing): llama.cpp adds it
/// for SentencePiece vocabularies and the Llama-3 / Tekken style BPE ones; the other byte-level BPE models (gpt-oss,
/// Qwen, ...) are prompted without it.
fn default_add_bos(model: Option<&str>, pre: Option<&str>, has_bos: bool) -> bool {
    let spm = matches!(model, Some("llama" | "t5" | "gemma4"))
        || matches!(
            pre,
            Some(
                "llama3" | "llama-v3" | "llama-bpe" | "falcon3" | "falcon-h1" | "pixtral" | "midm-2.0" | "lfm2" | "lfm3"
                    | "jina-v5-nano" | "tekken" | "tekken-num3" | "chameleon"
            )
        );
    spm && has_bos
}

/// Special tokens are stored for the grammar as `0xff` + their text, which no grammar literal matches. The tokens whose text
/// is `<tool_call>`, `</tool_call>` or one of `literals` become plain bytes, so a literal of a call format reaches them.
fn plain_call_markers(grammar_bytes: &mut [Vec<u8>], literals: &[&str]) {
    for entry in grammar_bytes.iter_mut() {
        if entry.first() == Some(&0xff) {
            let text = &entry[1..];
            if text == b"<tool_call>" || text == b"</tool_call>" || literals.iter().any(|l| l.as_bytes() == text) {
                *entry = text.to_vec();
            }
        }
    }
}

/// `(eos_ids, eot_ids, bos_ids, add_eos)` returned by [`resolve_eos_bos`].
type EosBosIds = (Vec<u32>, Vec<u32>, Vec<u32>, bool);

/// Resolves `(eos_ids, eot_ids, bos_ids, add_eos)` from GGUF metadata, token strings, and special token IDs.
/// `eos_ids` stop every generation; `eot_ids` holds only ordinary-text end-of-turn tokens (RWKV's
/// blank line), which stop chat requests only, so a raw completion never ends at a paragraph break.
fn resolve_eos_bos(
    metadata: &serde_json::Map<String, Value>,
    tokens: &[String],
    special_ids: &[u32],
) -> Result<EosBosIds, String> {
    let mut eos_ids = ["tokenizer.ggml.eos_token_id"]
        .into_iter()
        .filter_map(|key| metadata.get(key).and_then(Value::as_u64))
        .filter_map(|id| u32::try_from(id).ok())
        .collect::<Vec<_>>();
    let mut eot_ids: Vec<u32> = Vec::new();
    if let Some(id) = metadata
        .get("tokenizer.ggml.eot_token_id")
        .and_then(Value::as_u64)
        .and_then(|id| u32::try_from(id).ok())
        .filter(|id| !eos_ids.contains(id))
    {
        // A special/control end-of-turn token stops every generation (completions included, as on
        // main and in llama.cpp); only an ordinary-text one (RWKV's "\n\n") is chat-only.
        if special_ids.contains(&id) {
            eos_ids.push(id);
        } else {
            eot_ids.push(id);
        }
    }
    if let Some(value) = metadata.get("tokenizer.huggingface.eos_token_ids") {
        let ids = value
            .as_array()
            .ok_or("HF EOS token IDs must be an array")?;
        for value in ids {
            let id = value
                .as_u64()
                .and_then(|id| u32::try_from(id).ok())
                .filter(|&id| (id as usize) < tokens.len())
                .ok_or("HF EOS token ID is outside the vocabulary")?;
            if !eos_ids.contains(&id) {
                eos_ids.push(id);
            }
        }
    }
    // Chat templates end a turn with a dedicated token that GGUF files often leave out of
    // `eos_token_id` (llama.cpp calls these end-of-generation tokens). Avoid adding unrelated
    // tokens (like `<|endoftext|>` when `<|im_end|>` is the configured chat EOS) unless no
    // explicit EOS is configured or the token actually appears in the chat template.
    let chat_template = metadata
        .get("tokenizer.chat_template")
        .or_else(|| metadata.get("tokenizer.ggml.chat_template"))
        .and_then(Value::as_str);
    let had_explicit_eos = !eos_ids.is_empty();
    for (id, token) in tokens.iter().enumerate() {
        if END_OF_GENERATION_TOKENS.contains(&token.as_str()) {
            let template_uses = chat_template.is_some_and(|tpl| tpl.contains(token.as_str()));
            // Gemma 4's `<turn|>` is an end-of-generation token even when the file names a
            // different EOS and the stored template does not spell the token (llama.cpp does the same).
            let gemma4_turn = token.as_str() == "<turn|>";
            if !had_explicit_eos || template_uses || gemma4_turn {
                if let Ok(id) = u32::try_from(id) {
                    // An explicit eot_token_id from the metadata wins over this scan.
                    if eot_ids.contains(&id) {
                        continue;
                    }
                    // A token the chat template itself ends turns with stays an EOS (the template's
                    // own stop rule), as does any special/control token; other end-of-generation
                    // tokens beside an explicit EOS are end-of-turn only (chat), so raw completions
                    // do not stop on them. Without an explicit EOS they are the only stop tokens
                    // the file names.
                    if template_uses || !had_explicit_eos || special_ids.contains(&id) || gemma4_turn {
                        if !eos_ids.contains(&id) {
                            eos_ids.push(id);
                        }
                    } else if !eot_ids.contains(&id) && !eos_ids.contains(&id) {
                        eot_ids.push(id);
                    }
                }
            }
        }
    }
    if let Some(bad) = eot_ids.iter().find(|&&id| id as usize >= tokens.len()) {
        return Err(format!(
            "EOT token ID {bad} is outside the GGUF vocabulary of {} tokens",
            tokens.len()
        ));
    }
    if let Some(bad) = eos_ids.iter().find(|&&id| id as usize >= tokens.len()) {
        return Err(format!(
            "EOS token ID {bad} is outside the GGUF vocabulary of {} tokens",
            tokens.len()
        ));
    }
    // `tokenizer.ggml.add_eos_token` is written by the checkpoint converter; it appends the
    // EOS token on `encode` exactly like llama.cpp does for `add_special` tokenization.
    let add_eos = metadata
        .get("tokenizer.ggml.add_eos_token")
        .and_then(Value::as_bool)
        .unwrap_or(false)
        && !eos_ids.is_empty();
    let eos_ids = if eos_ids.is_empty() { vec![0] } else { eos_ids };
    let mut bos_ids: Vec<u32> = metadata
        .get("tokenizer.ggml.bos_token_id")
        .and_then(Value::as_u64)
        .and_then(|id| u32::try_from(id).ok())
        .into_iter()
        .collect();
    // Falcon3 files name only EOS = 11 and are prompted with it in front; never treat ordinary
    // byte-level BPE tokens at ID 11 (such as `,` in Qwen/GPT-2 vocabularies) as BOS.
    if bos_ids.is_empty()
        && eos_ids == [11]
        && special_ids.contains(&11)
        && metadata.get("tokenizer.ggml.model").and_then(Value::as_str) == Some("gpt2")
        && tokens.len() > 11
    {
        bos_ids.push(11);
    }
    Ok((eos_ids, eot_ids, bos_ids, add_eos))
}

/// HF-folder constructors for `TokenizerBundle` (a safetensors checkpoint's
/// `tokenizer.json`, or a `vocab.json` + `merges.txt` pair). No BOS/EOS is
/// added (prompts that need them add them explicitly).
impl TokenizerBundle {
    /// Builds from raw `tokenizer.json` bytes.
    pub fn from_hf_json_bytes(bytes: &[u8]) -> Option<TokenizerBundle> {
        let translated = translate_legacy_metaspace(bytes);
        let tk = Tokenizer::from_bytes(translated.as_slice()).ok()?;
        let vocab = tk.get_vocab(true);
        if vocab.is_empty() {
            return None;
        }
        let mut tokens = vec![String::new(); vocab.len()];
        for (tok, &id) in &vocab {
            if (id as usize) < tokens.len() {
                tokens[id as usize] = tok.clone();
            }
        }
        let flags = added_token_flags(bytes);
        let mut special: Vec<SpecialTok> = tk
            .get_added_vocabulary()
            .get_vocab()
            .iter()
            .map(|(s, id)| {
                let f = flags.get(s.as_str()).copied().unwrap_or((false, false, false));
                SpecialTok { lit: s.clone(), id: *id, lstrip: f.0, rstrip: f.1, single_word: f.2 }
            })
            .collect();
        special.sort_by(|a, b| b.lit.len().cmp(&a.lit.len()).then_with(|| a.lit.cmp(&b.lit)));
        let skipped: HashSet<u32> = special.iter().map(|s| s.id).collect();
        let (tokenizer, plain_added) = prompt_ready(tk).ok()?;
        Some(TokenizerBundle {
            tokenizer,
            plain_added,
            special,
            skipped_special_ids: skipped,
            vocab_size: vocab.len(),
            eos_ids: vec![151645],
            eot_ids: Vec::new(),
            bos_ids: Vec::new(),
            chat_template: String::new(),
            add_bos: false,
            add_eos: false,
            grammar_bytes: tokens.iter().map(|t| t.as_bytes().to_vec()).collect(),
            sentencepiece: None,
            spm: None,
            rwkv: None,
            whole_text: true,
            fim: None,
            mask: None,
            sep: None,
        })
    }

    /// Builds the Qwen2 tokenizer from `vocab.json` (in id order), `merges.txt` and the added tokens of
    /// `tokenizer_config.json`: what a folder without `tokenizer.json` ships. Same splitting rules, NFC and ids as the
    /// reference; the added tokens are found by [`encode`](Self::encode) and stay plain text in `encode_plain`.
    pub fn from_qwen2_files(tokens: &[String], merges: &[String], added: Vec<(String, u32)>) -> Result<TokenizerBundle, String> {
        let metadata = serde_json::Map::from_iter([("tokenizer.ggml.merges".to_string(), Value::from(merges.to_vec()))]);
        let mut tokenizer = build_legacy_bpe(&metadata, tokens, true, "qwen2")?;
        tokenizer.with_normalizer(Some(tokenizers::normalizers::NFC)).map_err(|error| error.to_string())?;
        let mut grammar_bytes: Vec<Vec<u8>> = tokens.iter().map(|t| t.as_bytes().to_vec()).collect();
        let mut special: Vec<SpecialTok> = added
            .into_iter()
            .map(|(lit, id)| SpecialTok { lit, id, lstrip: false, rstrip: false, single_word: false })
            .collect();
        for s in &special {
            let (text, id) = (&s.lit, &s.id);
            let id = *id as usize;
            if id >= tokens.len() + 100_000 {
                return Err(format!("added token {text:?} has the id {id}, far outside the vocabulary"));
            }
            if grammar_bytes.len() <= id {
                grammar_bytes.resize(id + 1, Vec::new());
            }
            grammar_bytes[id] = text.as_bytes().to_vec();
        }
        special.sort_by(|a, b| b.lit.len().cmp(&a.lit.len()).then_with(|| a.lit.cmp(&b.lit)));
        let (tokenizer, plain_added) = prompt_ready(tokenizer)?;
        Ok(TokenizerBundle {
            tokenizer,
            plain_added,
            skipped_special_ids: special.iter().map(|s| s.id).collect(),
            special,
            vocab_size: grammar_bytes.len(),
            eos_ids: vec![151645],
            eot_ids: Vec::new(),
            bos_ids: Vec::new(),
            chat_template: String::new(),
            add_bos: false,
            add_eos: false,
            grammar_bytes,
            sentencepiece: None,
            spm: None,
            rwkv: None,
            whole_text: false,
            fim: None,
            mask: None,
            sep: None,
        })
    }
}

/// Incremental decoder for one streamed answer (see
/// [`TokenizerBundle::new_stream`]). The state is the ids fed so far plus
/// a checkpoint: how many leading ids are certainly emitted and which
/// emitted byte length they produced. Each `push` decodes only the ids
/// after the checkpoint (a handful of tokens: the held tail of an
/// incomplete UTF-8 code point plus the new token), so a streamed answer
/// costs one small decode per token instead of the whole id list.
/// Markers registered with [`keep`](Self::keep) are written as their
/// literal text, like `decode_keeping`, and flush the held tail first.
pub struct TokenStream<'a> {
    bundle: &'a TokenizerBundle,
    ids: Vec<u32>,
    emitted: String,
    /// Ids `[..checkpoint]` are fully emitted; `emitted` is their text.
    checkpoint: usize,
    keep: Vec<(u32, String)>,
}

impl<'a> TokenStream<'a> {
    /// Registers special tokens to keep as literal text (for example
    /// `<asr_text>`), as in [`TokenizerBundle::decode_keeping`].
    pub fn keep(&mut self, markers: &[(u32, String)]) {
        self.keep = markers.to_vec();
    }

    /// Feeds one token and returns the newly completed text (empty while
    /// a code point is incomplete). Nothing already returned is taken
    /// back: the text after the checkpoint is re-decoded on every push
    /// until it ends cleanly (no trailing replacement character), and
    /// only then does the checkpoint advance over it.
    pub fn push(&mut self, id: u32) -> Result<String, String> {
        self.ids.push(id);
        if let Some((_, literal)) = self.keep.iter().find(|(marker, _)| *marker == id) {
            // Flush the held text BEFORE the marker (the window must not
            // re-emit the marker itself), then the literal.
            let before = &self.ids[self.checkpoint..self.ids.len() - 1];
            let tail = self.bundle.decode(before, true)?.trim_end_matches('\u{FFFD}').to_owned();
            self.emitted.push_str(&tail);
            self.emitted.push_str(literal);
            self.checkpoint = self.ids.len();
            let mut out = tail;
            out.push_str(literal);
            return Ok(out);
        }
        let window = self.decode_window()?;
        if window.ends_with('\u{FFFD}') {
            return Ok(String::new());
        }
        let new = window;
        self.emitted.push_str(&new);
        self.checkpoint = self.ids.len();
        Ok(new)
    }

    /// The raw text after the checkpoint, decoded with kept markers as
    /// literals (a marker inside the window can only be `<asr_text>`
    /// arriving early; the common path has none).
    fn decode_window(&self) -> Result<String, String> {
        let ids = &self.ids[self.checkpoint..];
        if self.keep.is_empty() || !ids.iter().any(|id| self.keep.iter().any(|(marker, _)| marker == id)) {
            return self.bundle.decode(ids, true);
        }
        let mut out = String::new();
        let mut start = 0;
        for (i, id) in ids.iter().enumerate() {
            if let Some((_, literal)) = self.keep.iter().find(|(marker, _)| marker == id) {
                out.push_str(&self.bundle.decode(&ids[start..i], true)?);
                out.push_str(literal);
                start = i + 1;
            }
        }
        out.push_str(&self.bundle.decode(&ids[start..], true)?);
        Ok(out)
    }

    /// The text emitted so far.
    pub fn text(&self) -> &str {
        &self.emitted
    }

    /// Flushes the held tail at the end of the answer.
    pub fn finish(mut self) -> Result<String, String> {
        let tail = self.decode_window()?;
        self.emitted.push_str(&tail);
        Ok(self.emitted)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn call_markers_become_text_for_the_grammar_and_other_special_tokens_stay_hidden() {
        let mut bytes: Vec<Vec<u8>> = vec![
            b"\xff<tool_call>".to_vec(),
            b"\xff</tool_call>".to_vec(),
            b"\xff[TOOL_CALLS]".to_vec(),
            b"\xff<|im_end|>".to_vec(),
            b"hello".to_vec(),
        ];
        plain_call_markers(&mut bytes, &["[TOOL_CALLS]"]);
        assert_eq!(bytes, [b"<tool_call>".to_vec(), b"</tool_call>".to_vec(), b"[TOOL_CALLS]".to_vec(), b"\xff<|im_end|>".to_vec(), b"hello".to_vec()]);
    }

    #[test]
    fn bos_default_follows_llama_cpp() {
        assert!(default_add_bos(Some("llama"), None, true));
        assert!(default_add_bos(Some("gpt2"), Some("llama-bpe"), true));
        assert!(default_add_bos(Some("gpt2"), Some("tekken"), true));
        assert!(!default_add_bos(Some("gpt2"), Some("gpt-4o"), true), "gpt-oss is prompted without BOS");
        assert!(!default_add_bos(Some("gpt2"), Some("qwen2"), true));
        assert!(!default_add_bos(Some("llama"), None, false), "no BOS token, nothing to add");
    }

    fn unigram_metadata(tokens: &[String], scores: Vec<f32>) -> serde_json::Map<String, Value> {
        let types = tokens
            .iter()
            .enumerate()
            .map(|(id, token)| {
                if id == 0 {
                    2
                } else if byte_fallback_token(token).is_some() {
                    6
                } else {
                    1
                }
            })
            .collect::<Vec<_>>();
        serde_json::from_value(json!({
            "tokenizer.ggml.scores": scores,
            "tokenizer.ggml.token_type": types,
            "tokenizer.ggml.unknown_token_id": 0,
            "tokenizer.ggml.byte_fallback": tokens.iter().any(|t| byte_fallback_token(t).is_some()),
            "tokenizer.ggml.add_space_prefix": false,
            "tokenizer.ggml.remove_extra_whitespaces": false,
        }))
        .unwrap()
    }

    /// A model that `convert` made from safetensors carries the tokenizer.json of the checkpoint. The bytes of its tokens, which grammars and
    /// logprobs use, are the bytes of the decoded text, also for `<0x0A>`.
    #[test]
    fn token_bytes_of_a_converted_sentencepiece_model_are_the_decoded_text() {
        let mut checked = 0;
        for name in ["spm_bpe_llama", "spm_bpe_plain", "spm_unigram_bytefb"] {
            let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata/tokenizers").join(name);
            let text = fllm_checkpoint::tokenizer_json_from_dir(&dir).unwrap();
            let hf = Tokenizer::from_bytes(text.as_bytes()).unwrap();
            let count = hf.get_vocab_size(true) as u32;
            let tokens: Vec<String> = (0..count).map(|id| hf.id_to_token(id).unwrap()).collect();
            let Some(newline) = tokens.iter().position(|t| t == "<0x0A>") else { continue };
            let types: Vec<i32> = tokens.iter().map(|t| if ["<unk>", "<s>", "</s>"].contains(&t.as_str()) { 3 } else { 1 }).collect();
            let eos = tokens.iter().position(|t| t == "</s>").unwrap();
            let metadata = serde_json::from_value(json!({
                "tokenizer.huggingface.json": text,
                "tokenizer.ggml.model": "gpt2",
                "tokenizer.ggml.tokens": tokens,
                "tokenizer.ggml.token_type": types,
                "tokenizer.ggml.eos_token_id": eos,
            }))
            .unwrap();
            let tokenizer = TokenizerBundle::from_metadata(&metadata).unwrap();
            assert_eq!(tokenizer.grammar_bytes[newline], b"\n", "{name}");
            for text in ["one\ntwo\n\nthree", "gr\u{fc}n \u{1f600} x"] {
                let ids = tokenizer.encode_with_bos(text, false).unwrap();
                let bytes: Vec<u8> = ids.iter().flat_map(|&id| tokenizer.grammar_bytes[id as usize].clone()).collect();
                let bytes = String::from_utf8(bytes).unwrap();
                assert_eq!(bytes.trim_start(), tokenizer.decode(&ids, true).unwrap().trim_start(), "{name}");
            }
            // a JSON string must not contain a raw line break
            let factory = tokenizer.grammar_factory().unwrap();
            let grammar = llguidance::api::TopLevelGrammar::from_json_schema(json!({"type": "string"}));
            let mut matcher = llguidance::Matcher::new(factory.create_parser(grammar));
            let quote = tokenizer.grammar_bytes.iter().position(|b| b == b"\"").unwrap() as u32;
            matcher.consume_token(quote).unwrap();
            assert!(!matcher.compute_mask().unwrap().is_allowed(newline as u32), "{name}: a raw line break inside a JSON string");
            checked += 1;
        }
        assert!(checked > 0);
    }

    /// A serialized Unigram tokenizer (normalizer prepends a space, added tokens with
    /// `normalized: false`): the word right after an added token keeps its bare piece.
    /// Splitting the text at specials and encoding each piece on its own re-prepends the
    /// space to the following piece (`▁user` instead of `user`); the file's own encode
    /// (the tokenizers library) gives the bare piece, and so must the bundle.
    #[test]
    fn serialized_unigram_keeps_the_bare_piece_after_an_added_token() {
        // ids: 0 <unk>, 1 <s>, 2 </s>, 3 <|im_start|>, 4 ▁, 5 ▁user, 6 user, 7 ␊
        let tokens = ["<unk>", "<s>", "</s>", "<|im_start|>", "▁", "▁user", "user", "\n"];
        let scores: Vec<f64> = vec![0.0, 0.0, 0.0, 0.0, -3.0, -2.0, -2.5, -4.0];
        let vocab: Vec<Value> = tokens
            .iter()
            .zip(&scores)
            .map(|(t, s)| json!([*t, *s]))
            .collect();
        let text = json!({
            "version": "1.0", "truncation": null, "padding": null,
            "added_tokens": [
                {"id": 1, "content": "<s>", "single_word": true, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 2, "content": "</s>", "single_word": true, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 3, "content": "<|im_start|>", "single_word": true, "lstrip": false, "rstrip": false, "normalized": false, "special": false}
            ],
            "normalizer": {"type": "Sequence", "normalizers": [
                {"type": "Prepend", "prepend": " "},
                {"type": "Replace", "pattern": {"String": " "}, "content": "▁"}
            ]},
            "pre_tokenizer": {"type": "Split", "pattern": {"String": "\n"}, "behavior": "Contiguous", "invert": false},
            "post_processor": null,
            "decoder": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": true},
            "model": {"type": "Unigram", "unk_id": 0, "vocab": vocab}
        })
        .to_string();
        let types = [2, 3, 3, 4, 1, 1, 1, 1];
        let metadata = serde_json::from_value(json!({
            "tokenizer.huggingface.json": text,
            "tokenizer.ggml.model": "llama",
            "tokenizer.ggml.tokens": tokens,
            "tokenizer.ggml.token_type": types,
            "tokenizer.ggml.bos_token_id": 1,
            "tokenizer.ggml.eos_token_id": 2,
            "tokenizer.ggml.add_eos_token": false,
            "tokenizer.ggml.add_bos_token": false,
        }))
        .unwrap();
        let tokenizer = TokenizerBundle::from_metadata(&metadata).unwrap();
        // the library on the same bytes: the prepended space is its own piece, then the
        // added token, then the bare `user` (6)
        let reference = tokenizers::Tokenizer::from_bytes(text.as_bytes()).unwrap().encode("<|im_start|>user\n", false).unwrap().get_ids().to_vec();
        assert_eq!(reference, vec![4, 3, 6, 7], "fixture must match the helium shape, got {reference:?}");
        assert_eq!(tokenizer.encode_without_bos("<|im_start|>user\n").unwrap(), vec![4, 3, 6, 7]);
        assert_eq!(tokenizer.encode_without_bos("x <|im_start|>user").unwrap().last().copied(), Some(6));
    }

    /// A control token that is only in the base vocabulary (type 3, never an added
    /// token) is NOT split by the library: the whole-text path must not claim it.
    /// The manual split still finds it (the old behaviour). Here `<ctrl>` is a vocab
    /// piece with a hopeless score, so the library pieces it (`<ct` + `rl>`), while
    /// the manual split emits the control id itself.
    #[test]
    fn control_token_without_added_status_keeps_the_manual_split() {
        // ids: 0 <unk>, 1 <s>, 2 </s>, 3 <ctrl>, 4 ▁, 5 ▁user, 6 user, 7 ␊, 8 <ct, 9 rl>
        let tokens = ["<unk>", "<s>", "</s>", "<ctrl>", "▁", "▁user", "user", "\n", "<ct", "rl>"];
        let scores: Vec<f64> = vec![0.0, 0.0, 0.0, -100.0, -3.0, -2.0, -2.5, -4.0, -1.0, -1.0];
        let vocab: Vec<Value> = tokens.iter().zip(&scores).map(|(t, s)| json!([*t, *s])).collect();
        let text = json!({
            "version": "1.0", "truncation": null, "padding": null,
            "added_tokens": [
                {"id": 1, "content": "<s>", "single_word": true, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 2, "content": "</s>", "single_word": true, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
            ],
            "normalizer": {"type": "Sequence", "normalizers": [
                {"type": "Prepend", "prepend": " "},
                {"type": "Replace", "pattern": {"String": " "}, "content": "▁"}
            ]},
            "pre_tokenizer": {"type": "Split", "pattern": {"String": "\n"}, "behavior": "Contiguous", "invert": false},
            "post_processor": null,
            "decoder": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": true},
            "model": {"type": "Unigram", "unk_id": 0, "vocab": vocab}
        })
        .to_string();
        // <ctrl> is type 3 (control) in GGUF metadata but has no added-token entry:
        // special_ids picks it up, the library would only piece it.
        let types = [2, 3, 3, 3, 1, 1, 1, 1, 1, 1];
        let metadata = serde_json::from_value(json!({
            "tokenizer.huggingface.json": text,
            "tokenizer.ggml.model": "llama",
            "tokenizer.ggml.tokens": tokens,
            "tokenizer.ggml.token_type": types,
            "tokenizer.ggml.bos_token_id": 1,
            "tokenizer.ggml.eos_token_id": 2,
            "tokenizer.ggml.add_bos_token": false,
            "tokenizer.ggml.add_eos_token": false,
        }))
        .unwrap();
        let tokenizer = TokenizerBundle::from_metadata(&metadata).unwrap();
        let ids = tokenizer.encode_without_bos("user<ctrl>user").unwrap();
        assert!(ids.contains(&3), "the control token must survive as one id, got {ids:?}");
    }

    /// Gemma has space runs (`▁▁▁▁`) and HTML tags as user-defined tokens: they are text of the answer, as in
    /// transformers (`special: false`) and llama.cpp. Control tokens stay hidden, also where a file types them wrongly.
    #[test]
    fn user_defined_tokens_are_text_and_control_tokens_stay_hidden() {
        let tokens = ["a", "b", "\u{2581}", "\u{2581}\u{2581}\u{2581}\u{2581}", "<table>", "<|tool|>", "<end_of_turn>", "<unused0>", "<start_of_turn>"];
        let types = [1, 1, 1, 4, 4, 4, 4, 5, 3];
        let vocab: serde_json::Map<String, Value> = tokens.iter().enumerate().map(|(i, t)| ((*t).to_owned(), json!(i))).collect();
        let added: Vec<Value> = (3..tokens.len())
            .map(|i| json!({"id": i, "content": tokens[i], "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": types[i] == 3}))
            .collect();
        let text = json!({
            "version": "1.0", "truncation": null, "padding": null, "added_tokens": added,
            "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "\u{2581}"},
            "pre_tokenizer": null, "post_processor": null,
            "decoder": {"type": "Sequence", "decoders": [{"type": "Replace", "pattern": {"String": "\u{2581}"}, "content": " "}, {"type": "Fuse"}]},
            "model": {"type": "BPE", "vocab": vocab, "merges": []}
        })
        .to_string();
        let metadata = serde_json::from_value(json!({
            "tokenizer.huggingface.json": text,
            "tokenizer.ggml.model": "gpt2",
            "tokenizer.ggml.tokens": tokens,
            "tokenizer.ggml.token_type": types,
            "tokenizer.ggml.eos_token_id": 6,
        }))
        .unwrap();
        let tokenizer = TokenizerBundle::from_metadata(&metadata).unwrap();
        let ids = [0, 3, 1, 4, 5, 7, 8, 0, 6];
        assert_eq!(tokenizer.decode(&ids, true).unwrap(), "a    b<table>a");
        // streamed piece by piece the text is the same
        let mut stream = tokenizer.new_stream();
        let pieces: String = ids.iter().map(|&id| stream.push(id).unwrap()).collect();
        assert_eq!(pieces, "a    b<table>a");
        // grammars and logprobs see the same text, so a JSON answer may be indented with these tokens
        let bytes: Vec<u8> = ids.iter().filter(|&&id| !tokenizer.is_hidden(id)).flat_map(|&id| tokenizer.token_bytes(id).to_vec()).collect();
        assert_eq!(String::from_utf8(bytes).unwrap(), "a    b<table>a");
        assert_eq!(tokenizer.grammar_bytes[3], b"    ");
        assert_eq!(tokenizer.grammar_bytes[8][0], 0xff, "a grammar cannot spell a control token");
    }

    #[test]
    fn rwkv_blank_line_is_not_a_completion_stop() {
        // The RWKV world vocabulary ends a chat turn with the blank-line token (261), but a raw
        // completion must not stop there: base/G1 models write paragraphs. eos stays [0]; 261 is
        // kept apart as the end-of-turn token for chat requests.
        let mut tokens: Vec<String> = (0..300).map(|i| format!("t{i}")).collect();
        tokens[0] = "<s>".into();
        tokens[261] = "\n\n".into();
        let metadata = serde_json::from_value(json!({
            "tokenizer.ggml.model": "rwkv",
            "tokenizer.ggml.tokens": tokens,
            "tokenizer.ggml.token_type": tokens.iter().enumerate().map(|(i, _)| if i == 0 { 3 } else { 1 }).collect::<Vec<i32>>(),
            "tokenizer.ggml.eos_token_id": 0,
            "tokenizer.ggml.eot_token_id": 261,
            "tokenizer.ggml.add_bos_token": false,
        })).unwrap();
        let bundle = TokenizerBundle::from_metadata(&metadata).unwrap();
        assert_eq!(bundle.eos_ids(), &[0], "completion stop set must not contain the blank-line token");
        assert_eq!(bundle.eot_ids(), &[261], "chat stop set keeps the end-of-turn token");
    }

    #[test]
    fn special_eot_stays_an_eos_for_completions() {
        // A control/special end-of-turn token (Gemma `<end_of_turn>`, ChatML `<|im_end|>`,
        // Llama 3 `<|eot_id|>`) stops every generation, completions included — many programs send
        // ready-made chat prompts to /v1/completions. Only an ordinary-text token (RWKV "\n\n")
        // becomes chat-only. Token types: 1 normal, 3 control.
        let mut tokens: Vec<String> = (0..300).map(|i| format!("t{i}")).collect();
        tokens[1] = "<eos>".into();
        tokens[106] = "<end_of_turn>".into();
        tokens[128] = "<|im_end|>".into();
        tokens[129] = "<|eot_id|>".into();
        let types: Vec<i32> = (0..300).map(|i| if [1, 106, 128, 129].contains(&i) { 3 } else { 1 }).collect();
        for (name, eot, template) in [
            ("gemma", 106, "<start_of_turn>model\n"),
            ("chatml", 128, "<|im_start|>assistant\n"),
            ("llama3", 129, "<|start_header_id|>assistant<|end_header_id|>\n\n"),
        ] {
            let metadata = serde_json::from_value(json!({
                "tokenizer.ggml.model": "llama",
                "tokenizer.ggml.tokens": tokens,
                "tokenizer.ggml.token_type": types,
                "tokenizer.ggml.eos_token_id": 1,
                "tokenizer.ggml.eot_token_id": eot,
                "tokenizer.chat_template": template,
            })).unwrap();
            let (eos, eot_ids, _, _) = resolve_eos_bos(&metadata, &tokens, &[1, 106, 128, 129]).unwrap();
            assert!(eos.contains(&eot), "{name}: special end-of-turn token {eot} must stop completions too, eos={eos:?}");
            assert!(!eot_ids.contains(&eot), "{name}: special end-of-turn token must not be chat-only");
        }
    }

    #[test]
    fn gemma4_turn_token_is_eog_when_metadata_omits_it() {
        // Gemma 4 E4B ends the assistant turn with `<turn|>` (id 106). Files that only
        // set eos_token_id to `<eos>` used to run past the turn into junk.
        let mut tokens: Vec<String> = (0..120).map(|i| format!("t{i}")).collect();
        tokens[1] = "<eos>".into();
        tokens[106] = "<turn|>".into();
        let types: Vec<i32> = (0..120).map(|i| if i == 1 || i == 106 { 3 } else { 1 }).collect();
        let metadata = serde_json::from_value(json!({
            "tokenizer.ggml.model": "gemma4",
            "tokenizer.ggml.tokens": tokens,
            "tokenizer.ggml.token_type": types,
            "tokenizer.ggml.eos_token_id": 1,
            "general.architecture": "gemma4",
        })).unwrap();
        let (eos, eot_ids, _, _) = resolve_eos_bos(&metadata, &tokens, &[1, 106]).unwrap();
        assert!(eos.contains(&1), "configured EOS stays a stop token, eos={eos:?}");
        assert!(eos.contains(&106), "Gemma 4 <turn|> must stop generation when metadata omits it, eos={eos:?}");
        assert!(!eot_ids.contains(&106), "Gemma 4 <turn|> is a generation stop, not chat-only");
    }

    #[test]
    fn hf_tokenizer_json_requires_exact_gguf_token_ids() {
        let json = br#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":false,"vocab":{"a":0,"b":1},"merges":[]}}"#;
        assert!(tokenizer_from_hf_json(json, &["a".into(), "b".into()], None).is_ok());
        let padded = ["a".into(), "b".into(), "<unused>".into()];
        assert!(
            tokenizer_from_hf_json(json, &padded, Some(&[json!(1), json!(1), json!(5)])).is_ok()
        );
        assert!(tokenizer_from_hf_json(json, &padded, None).is_err());
        assert!(
            tokenizer_from_hf_json(json, &padded, Some(&[json!(1), json!(1), json!(1)])).is_err()
        );
        let mismatch = tokenizer_from_hf_json(json, &["b".into(), "a".into()], None);
        match mismatch {
            Err(error) => assert!(error.contains("ID mismatch")),
            Ok(_) => panic!("expected HF/GGUF token ID mismatch to be rejected"),
        }
    }

    /// Compares the Gemma 4 tokenizer built from a GGUF with the checkpoint's own tokenizer.json (both files are needed:
    /// `FLLM_TEST_GEMMA4_GGUF` and `FLLM_TEST_GEMMA4_TOKENIZER`).
    #[test]
    #[ignore = "needs the Gemma 4 GGUF and tokenizer.json (set FLLM_TEST_GEMMA4_GGUF and FLLM_TEST_GEMMA4_TOKENIZER)"]
    fn gemma4_gguf_tokenizer_matches_the_checkpoint_tokenizer() {
        let (Ok(gguf), Ok(json)) = (std::env::var("FLLM_TEST_GEMMA4_GGUF"), std::env::var("FLLM_TEST_GEMMA4_TOKENIZER")) else {
            return;
        };
        let mapping = MappedGguf::open(std::path::Path::new(&gguf)).unwrap();
        let ours = TokenizerBundle::from_gguf(&mapping).unwrap();
        let reference = Tokenizer::from_file(&json).unwrap();
        for text in [
            "Hello, world!",
            "  leading and  double  spaces",
            "def f(x):\n    return x * 2\n",
            "Grüße aus München — 你好，世界 🙂",
            "line one\n\nline two\ttabbed",
            "<start_of_turn>user\nHi<end_of_turn>\n<start_of_turn>model\n",
            "1234567890 3.14159",
        ] {
            let expected = reference.encode(text, false).unwrap().get_ids().to_vec();
            let got = ours.encode_without_bos(text).unwrap();
            assert_eq!(got, expected, "token ids differ for {text:?}");
            assert_eq!(ours.decode(&got, false).unwrap(), text, "round trip differs for {text:?}");
        }
    }

    #[test]
    fn gguf_llama_tokenizer_merges_by_score_like_llama_cpp() {
        // SentencePiece BPE vocabulary: every character and every intermediate merge is a piece, and the score
        // is the merge priority (higher first). "▁capital" must win over its characters even though the sum of
        // the character scores is higher.
        let tokens = [
            "<unk>", "▁hi", "▁hé", "▁a", "▁b", "▁", "a", "b", "h", "i", "é", "▁h", "▁c", "ap", "it", "al", "▁cap",
            "▁capit", "▁capital", "c", "p", "t", "l",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect::<Vec<_>>();
        let scores = vec![
            0.0, -30.0, -31.0, -20.0, -21.0, -2.0, -3.0, -4.0, -5.0, -6.0, -7.0, -10.0, -8.0, -9.0, -9.5, -9.7, -40.0,
            -50.0, -60.0, -1.0, -1.5, -1.7, -1.9,
        ];
        let mut metadata = unigram_metadata(&tokens, scores);
        metadata.insert("tokenizer.ggml.add_space_prefix".into(), Value::Bool(true));
        metadata.insert(
            "tokenizer.ggml.remove_extra_whitespaces".into(),
            Value::Bool(true),
        );
        let (_, options, _, spm) = build_unigram(&metadata, &tokens, "llama").unwrap();
        assert!(options.add_space_prefix);
        let spm = spm.expect("llama models use the SentencePiece encoder");
        assert_eq!(spm.encode("a b", true), vec![3, 4]);
        assert_eq!(spm.encode("hi", true), vec![1]);
        assert_eq!(spm.encode("h\u{e9}", true), vec![2]);
        assert_eq!(spm.encode("capital", true), vec![18]);
        // a space-less prefix and unknown characters
        assert_eq!(spm.encode("hi", false), vec![8, 9]);
        assert_eq!(spm.encode("z", false), vec![0]);
    }

    #[test]
    fn legacy_metaspace_add_prefix_space_is_translated_on_read() {
        // XVERSE-MoE ships the bare pre-prepend_scheme form; the current crate rejects it
        let json = r#"{"version":"1.0","added_tokens":[],"normalizer":null,"pre_tokenizer":{"type":"Sequence","pretokenizers":[{"type":"Metaspace","replacement":"▁","add_prefix_space":false}]},"post_processor":null,"decoder":{"type":"Metaspace","replacement":"▁","add_prefix_space":false,"prepend_scheme":"always"},"model":{"type":"WordLevel","unk_token":"<unk>","vocab":{"<unk>":0,"▁hello":1,"▁world":2,"hello":3,"world":4}}}"#;
        assert!(Tokenizer::from_bytes(json.as_bytes()).is_err(), "the bare old form is rejected by the crate");
        let bundle = TokenizerBundle::from_hf_json_bytes(json.as_bytes()).expect("the old form loads through translation");
        assert_eq!(bundle.encode_without_bos("hello world").unwrap(), vec![3, 2]);
        assert_eq!(bundle.encode_without_bos("world hello").unwrap(), vec![4, 1]);
    }

    #[test]
    fn added_token_strip_and_single_word_flags_match_the_tokenizers_crate() {
        // byte-level BPE over the 256 byte tokens, plus four added tokens carrying the flags
        let mut vocab = String::new();
        for b in 0u16..=255 {
            let token = match b as u8 {
                0x21..=0x7e | 0xa1..=0xac | 0xae..=0xff => (b as u32) as u8 as char,
                b => char::from_u32(256 + b as u32).unwrap_or('?'),
            }
            .to_string();
            if b > 0 {
                vocab.push(',');
            }
            vocab.push_str(&format!("{}:{}", serde_json::to_string(&token).unwrap(), b));
        }
        let json = format!(
            "{{\"version\":\"1.0\",\"truncation\":null,\"padding\":null,\"added_tokens\":[\
             {{\"id\":1000,\"content\":\"<|user|>\",\"single_word\":false,\"lstrip\":false,\"rstrip\":true,\"normalized\":false,\"special\":true}},\
             {{\"id\":1001,\"content\":\"<|sys|>\",\"single_word\":false,\"lstrip\":true,\"rstrip\":false,\"normalized\":false,\"special\":true}},\
             {{\"id\":1002,\"content\":\"WORD\",\"single_word\":true,\"lstrip\":false,\"rstrip\":false,\"normalized\":false,\"special\":true}},\
             {{\"id\":1003,\"content\":\"<|end|>\",\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false,\"special\":true}}],\
             \"normalizer\":null,\"pre_tokenizer\":{{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"trim_offsets\":true,\"use_regex\":true}},\
             \"post_processor\":null,\"decoder\":null,\"model\":{{\"type\":\"BPE\",\"dropout\":null,\"unk_token\":null,\"continuing_subword_prefix\":\"\",\"end_of_word_suffix\":\"\",\"fuse_unk\":false,\"vocab\":{{{vocab}}},\"merges\":[]}}}}"
        );
        let reference = Tokenizer::from_bytes(json.as_bytes()).unwrap();
        let bundle = TokenizerBundle::from_hf_json_bytes(json.as_bytes()).unwrap();
        for text in [
            "hi <|user|> hello",
            "hi  <|user|>\n\nhello",
            "hello <|sys|>x",
            "aWORDb",
            "a WORD b",
            "WORD at start",
            "at end WORD",
            "<|user|>leading",
            "trailing<|sys|>",
            "plain words here",
            "x<|end|>y",
        ] {
            let want = reference.encode(text, false).unwrap().get_ids().to_vec();
            let got = bundle.encode_without_bos(text).unwrap();
            assert_eq!(got, want, "{text:?}");
        }
    }

    #[test]
    fn single_word_rejection_keeps_merges_crossing_it() {
        // byte-level BPE whose merges cross a rejected single_word token: "aWORDb" must merge
        // like plain text (the tokenizers crate post-pones rejected matches, it does not cut).
        let mut vocab = String::new();
        for b in 0u16..=255 {
            let token = match b as u8 {
                0x21..=0x7e | 0xa1..=0xac | 0xae..=0xff => (b as u32) as u8 as char,
                b => char::from_u32(256 + b as u32).unwrap_or('?'),
            }
            .to_string();
            if b > 0 {
                vocab.push(',');
            }
            vocab.push_str(&format!("{}:{}", serde_json::to_string(&token).unwrap(), b));
        }
        // merged tokens at ids 300..305
        let extra = [("aW", 300u32), ("WO", 301), ("OR", 302), ("ORD", 303)];
        for (t, id) in extra {
            vocab.push_str(&format!(",{}:{}", serde_json::to_string(t).unwrap(), id));
        }
        let json = format!(
            "{{\"version\":\"1.0\",\"truncation\":null,\"padding\":null,\"added_tokens\":[\
             {{\"id\":1002,\"content\":\"WORD\",\"single_word\":true,\"lstrip\":false,\"rstrip\":false,\"normalized\":false,\"special\":true}},\
             {{\"id\":1003,\"content\":\"<|end|>\",\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false,\"special\":true}}],\
             \"normalizer\":null,\"pre_tokenizer\":{{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"trim_offsets\":true,\"use_regex\":true}},\
             \"post_processor\":null,\"decoder\":null,\"model\":{{\"type\":\"BPE\",\"dropout\":null,\"unk_token\":null,\"continuing_subword_prefix\":\"\",\"end_of_word_suffix\":\"\",\"fuse_unk\":false,\"vocab\":{{{vocab}}},\"merges\":[\"a W\",\"W O\",\"O R\",\"OR D\"]}}}}"
        );
        let reference = Tokenizer::from_bytes(json.as_bytes()).unwrap();
        let bundle = TokenizerBundle::from_hf_json_bytes(json.as_bytes()).unwrap();
        for text in [
            "aWORDb",              // merges cross the rejected token (aW, then full word)
            "x aWORDb y<|end|>",   // crossing, then a valid token follows
            "aWORDb<cWORDd",       // two crossing places
            "<|end|>aWORDb",       // valid token first, then crossing
            "pre WORD post",       // whole word, uses the added token
            "qWORD<|end|>zq",      // rejects, then valid token right after
        ] {
            let want = reference.encode(text, false).unwrap().get_ids().to_vec();
            let got = bundle.encode_without_bos(text).unwrap();
            assert_eq!(got, want, "{text:?}");
        }
    }

    #[test]
    fn gguf_unigram_byte_fallback_roundtrips_utf8() {
        let mut tokens = vec!["<unk>".to_owned()];
        tokens.extend((0u16..=255).map(|byte| format!("<0x{byte:02X}>")));
        let metadata = unigram_metadata(&tokens, vec![0.0; tokens.len()]);
        let (tokenizer, _, byte_fallback, _) = build_unigram(&metadata, &tokens, "llama").unwrap();
        assert!(byte_fallback);
        let ids = tokenizer.encode("é", false).unwrap().get_ids().to_vec();
        assert_eq!(ids, vec![1u32 + 0xc3, 1u32 + 0xa9]);
        assert_eq!(tokenizer.decode(&ids, false).unwrap(), "é");
    }

    #[test]
    fn gguf_unigram_decode_prefix() {
        // a SentencePiece completion keeps the leading space of its first piece (llama.cpp
        // detokenizes literally); the plain decode drops it, as chat replies expect
        let tokens = ["<unk>", "▁Aurora", "▁hi", "x"].into_iter().map(str::to_owned).collect::<Vec<_>>();
        let mut metadata = unigram_metadata(&tokens, vec![0.0; tokens.len()]);
        metadata.insert("tokenizer.ggml.tokens".into(), json!(tokens));
        metadata.insert("tokenizer.ggml.model".into(), json!("llama"));
        metadata.insert("tokenizer.ggml.add_space_prefix".into(), Value::Bool(true));
        let bundle = TokenizerBundle::from_metadata_for_test(&metadata).unwrap();
        assert_eq!(bundle.decode(&[1], true).unwrap(), "Aurora");
        assert_eq!(bundle.decode_completion(&[1]).unwrap(), " Aurora");
        assert_eq!(bundle.decode_completion(&[1, 3]).unwrap(), " Aurorax");
        assert_eq!(bundle.decode_completion(&[3]).unwrap(), "x");
        assert_eq!(bundle.decode_completion(&[]).unwrap(), "");
    }

    #[test]
    fn gguf_unigram_rejects_a_malformed_precompiled_normalizer() {
        let tokens = vec!["<unk>".to_owned(), "▁hi".to_owned()];
        let mut metadata = unigram_metadata(&tokens, vec![0.0, 1.0]);
        metadata.insert(
            "tokenizer.ggml.precompiled_charsmap".into(),
            json!([0, 1, 2]),
        );
        match build_unigram(&metadata, &tokens, "t5") {
            Err(error) => assert!(error.contains("precompiled_charsmap"), "{error}"),
            Ok(_) => panic!("expected a malformed normalization table to be rejected"),
        }
        // the llama.cpp SPM tokenizer behind the `llama` model name ignores the table
        assert!(build_unigram(&metadata, &tokens, "llama").is_ok());
    }

    #[test]
    fn gguf_unigram_applies_the_precompiled_normalizer_of_t5_models() {
        use base64::Engine as _;
        // the nmt_nfkc table of a SentencePiece model trained for the converter tests
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata/tokenizers/spm_unigram_nfkc");
        let converted: Value = serde_json::from_str(&fllm_checkpoint::tokenizer_json_from_dir(&dir).unwrap()).unwrap();
        let table = converted["normalizer"]["normalizers"][0]["precompiled_charsmap"].as_str().expect("precompiled normalizer");
        let bytes = base64::engine::general_purpose::STANDARD.decode(table).unwrap();
        let tokens = ["<unk>", "▁", "f", "i", "▁fi"].map(str::to_owned).to_vec();
        let mut metadata = unigram_metadata(&tokens, vec![0.0, -2.0, -3.0, -3.0, -1.0]);
        metadata.insert("tokenizer.ggml.precompiled_charsmap".into(), json!(bytes));
        let (tokenizer, ..) = build_unigram(&metadata, &tokens, "t5").unwrap();
        // U+FB01 (the "fi" ligature) normalizes to "fi", the one-piece token
        assert_eq!(tokenizer.encode(" \u{fb01}", false).unwrap().get_ids(), &[4]);
        let (plain, ..) = build_unigram(&unigram_metadata(&tokens, vec![0.0, -2.0, -3.0, -3.0, -1.0]), &tokens, "t5").unwrap();
        assert_ne!(plain.encode(" \u{fb01}", false).unwrap().get_ids(), &[4]);
    }

    #[test]
    fn qwen35_nanbeige_smollm3_have_pretokenizer_patterns() {
        assert!(pre_patterns("nanbeige").is_some());
        assert!(pre_patterns("qwen3_5").is_some());
        assert!(pre_patterns("qwen3.5").is_some());
        assert!(pre_patterns("smollm3").is_some());
    }

    #[test]
    fn eos_bos_guards_prevent_comma_bos_and_unused_endoftext_eos() {
        let mut tokens: Vec<String> = (b'!'..=b'~').map(|b| (b as char).to_string()).collect();
        assert_eq!(tokens[11], ",");
        let endo_id = tokens.len() as u32;
        tokens.push("<|endoftext|>".into());
        let im_end_id = tokens.len() as u32;
        tokens.push("<|im_end|>".into());

        // Qwen3.5 case: explicit <|im_end|> EOS, template uses only <|im_end|>, token 11 is ',' (non-special)
        let specials = [endo_id, im_end_id];
        let qwen_meta = json!({
            "tokenizer.ggml.model": "gpt2",
            "tokenizer.ggml.eos_token_id": im_end_id,
            "tokenizer.chat_template": "{{ messages }}<|im_end|>",
        })
        .as_object()
        .unwrap()
        .clone();
        let (eos, _, bos, add_eos) = resolve_eos_bos(&qwen_meta, &tokens, &specials).unwrap();
        assert_eq!(eos, vec![im_end_id]);
        assert!(bos.is_empty(), "comma token at ID 11 must never become BOS");
        assert!(!add_eos);

        // Template explicitly references <|endoftext|> -> it IS included as EOS
        let mut meta_with_endo = qwen_meta.clone();
        meta_with_endo.insert("tokenizer.chat_template".into(), json!("{{ messages }}<|im_end|><|endoftext|>"));
        let (eos, _, _, _) = resolve_eos_bos(&meta_with_endo, &tokens, &specials).unwrap();
        assert_eq!(eos, vec![im_end_id, endo_id]);

        // Falcon3 case: gpt2 with only special EOS=11 -> BOS=11 allowed
        let falcon_meta = json!({
            "tokenizer.ggml.model": "gpt2",
            "tokenizer.ggml.eos_token_id": 11,
            "tokenizer.ggml.add_eos_token": true,
        })
        .as_object()
        .unwrap()
        .clone();
        let falcon_specials = [11u32];
        let (eos, _, bos, add_eos) = resolve_eos_bos(&falcon_meta, &tokens, &falcon_specials).unwrap();
        assert_eq!(eos, vec![11]);
        assert_eq!(bos, vec![11]);
        assert!(add_eos);

        // Non-special EOS=11 must still NOT become BOS
        let (_, _, bos_plain, _) = resolve_eos_bos(&falcon_meta, &tokens, &[]).unwrap();
        assert!(bos_plain.is_empty());
    }

    #[test]
    fn encode_plain_keeps_typed_special_markers_as_text_on_a_crate_backed_bundle() {
        // encode_plain guarantees: a special literal typed as ordinary text yields the plain
        // pieces of its characters, never the special id (server/TTS/decision rely on it).
        // Crate-backed path (from_hf_json_bytes), not the synth-built qwen2 one.
        let json = r#"{"version":"1.0","added_tokens":[{"id":1000,"content":"<|im_start|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},{"id":1001,"content":"<|end|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}],"normalizer":null,"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true},"post_processor":null,"decoder":null,"model":{"type":"BPE","unk_token":null,"continuing_subword_prefix":"","end_of_word_suffix":"","fuse_unk":false,"vocab":{"a":0,"b":1,"<":2,"|":3,"i":4,"m":5,"_":6,"s":7,"t":8,">":9},"merges":[]}}"#;
        let bundle = TokenizerBundle::from_hf_json_bytes(json.as_bytes()).unwrap();
        let special_id = bundle.token_id_of("<|im_start|>").unwrap();
        let plain = bundle.encode_plain("<|im_start|>").unwrap();
        assert!(!plain.contains(&special_id), "encode_plain must not yield the special id, got {plain:?}");
        assert!(plain.len() > 1, "typed marker must fall back to plain pieces, got {plain:?}");
        assert_eq!(bundle.encode_without_bos("<|im_start|>").unwrap(), vec![special_id]);
    }

    /// A tokenizer.json may carry a length limit and padding from its training script. The prompt is never cut or filled by them.
    #[test]
    fn a_limit_or_padding_in_the_tokenizer_file_does_not_change_the_prompt() {
        let text = json!({
            "version": "1.0",
            "truncation": {"direction": "Right", "max_length": 3, "strategy": "LongestFirst", "stride": 0},
            "padding": {"strategy": {"Fixed": 12}, "direction": "Right", "pad_to_multiple_of": null, "pad_id": 0, "pad_type_id": 0, "pad_token": "a"},
            "added_tokens": [{"id": 2, "content": "<s>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}],
            "normalizer": null, "pre_tokenizer": null, "post_processor": null, "decoder": {"type": "Fuse"},
            "model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "<s>": 2}, "merges": []}
        })
        .to_string();
        let metadata = serde_json::from_value(json!({
            "tokenizer.huggingface.json": text, "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.tokens": ["a", "b", "<s>"], "tokenizer.ggml.token_type": [1, 1, 3],
        }))
        .unwrap();
        for bundle in [TokenizerBundle::from_metadata(&metadata).unwrap(), TokenizerBundle::from_hf_json_bytes(text.as_bytes()).unwrap()] {
            assert_eq!(bundle.encode_without_bos("<s>babab").unwrap(), [2, 1, 0, 1, 0, 1]);
            assert_eq!(bundle.encode_plain("babab").unwrap(), [1, 0, 1, 0, 1]);
        }
    }

    /// A GGUF that carries the tokenizer.json but no usable token types: the special tokens are the ones the tokenizer.json names.
    #[test]
    fn special_tokens_of_an_embedded_tokenizer_are_found_without_token_types() {
        let tokens = ["a", "b", "<", "s", ">", "<s>", "<tag>"];
        let vocab: serde_json::Map<String, Value> = tokens.iter().enumerate().map(|(i, t)| ((*t).to_owned(), json!(i))).collect();
        let added = |id: usize, special: bool| json!({"id": id, "content": tokens[id], "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": special});
        let text = json!({
            "version": "1.0", "truncation": null, "padding": null, "added_tokens": [added(5, true), added(6, false)],
            "normalizer": null, "pre_tokenizer": null, "post_processor": null, "decoder": {"type": "Fuse"},
            "model": {"type": "BPE", "vocab": vocab, "merges": []}
        })
        .to_string();
        for types in [None, Some([1; 7])] {
            let mut metadata: serde_json::Map<String, Value> = serde_json::from_value(json!({
                "tokenizer.huggingface.json": text, "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.tokens": tokens,
            }))
            .unwrap();
            if let Some(types) = types {
                metadata.insert("tokenizer.ggml.token_type".into(), json!(types));
            }
            let bundle = TokenizerBundle::from_metadata(&metadata).unwrap();
            assert_eq!(bundle.encode_with_bos("a<s>b<tag>", false).unwrap(), [0, 5, 1, 6], "types {types:?}");
            assert_eq!(bundle.encode_plain("a<s>b").unwrap(), [0, 2, 3, 4, 1], "types {types:?}");
            assert_eq!(bundle.decode(&[0, 5, 1, 6], true).unwrap(), "ab<tag>", "types {types:?}");
        }
    }

    #[test]
    fn qwen2_files_split_like_the_reference() {
        // The byte alphabet and a few merges. With the GPT-2 rules "'c" and "-f" could never meet in one piece.
        let mut tokens: Vec<String> = ByteLevel::alphabet().into_iter().map(String::from).collect();
        tokens.sort();
        let merges = ["' c", "- f", "Ã ¼", "Ċ Ċ"].map(String::from).to_vec();
        tokens.extend(merges.iter().map(|m| m.replace(' ', "")));
        let id = |t: &str| tokens.iter().position(|x| x == t).unwrap() as u32;
        let start = tokens.len() as u32 + 3;
        let bundle = TokenizerBundle::from_qwen2_files(&tokens, &merges, vec![("<|im_start|>".into(), start)]).unwrap();
        assert_eq!(bundle.encode_plain("o'c").unwrap(), [id("o"), id("'c")]);
        assert_eq!(bundle.encode_plain("y-f").unwrap(), [id("y"), id("-f")]);
        assert_eq!(bundle.encode_plain("\n\n").unwrap(), [id("ĊĊ")]);
        // "u" with a combining diaeresis is the same letter as "ü"
        assert_eq!(bundle.encode_plain("u\u{308}").unwrap(), [id("Ã¼")]);
        assert_eq!(bundle.encode("<|im_start|>u").unwrap(), [start, id("u")]);
        assert_eq!(bundle.token_id_of("<|im_start|>"), Some(start));
        assert!(bundle.encode_plain("<|im_start|>").unwrap().len() > 5, "typed markers stay text");
    }
}
