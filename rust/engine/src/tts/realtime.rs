//! The `fllm-audio` realtime trait adapter: [`RealtimeTts`], an
//! implementation of `fllm_audio::realtime::TextToSpeech` over a loaded
//! Qwen3-TTS checkpoint, for the `/v1/realtime` builder (branch
//! `wave/realtime`, which owns the server side; this adapter stays
//! compatible with `fllm_audio::realtime`).
//!
//! The realtime session calls `start(job, text, cancel)` per speakable
//! piece. This adapter spawns one worker thread per piece; the worker
//! synthesizes the piece (fixed voice/language for the whole session
//! object) and delivers each audio piece plus the finish through the
//! [`PieceSink`] the server supplies. The sink is the session's
//! `deliver_tts_audio`/`deliver_finished`/`deliver_failed` behind a lock,
//! see [`session_sink`]. The synchronous core is [`synthesize_piece`],
//! which the REST handler also uses through [`synthesize_with`].
//!
//! Cancellation: the session's `CancelToken` is the source of truth. The
//! worker polls it between frames through a small watcher thread that
//! mirrors it into the `AtomicBool` the session polls, so a barge-in
//! stops the synthesis promptly instead of running to the end of the
//! piece.

use super::config::{TtsConfig, TtsKind};
use super::stream::{JobParams, Synthesizer, TtsSession};
use super::textprep::Lang;
use super::TtsModel;
use fllm_audio::realtime::{CancelToken, JobId, TextToSpeech};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// Receives synthesized pieces for one job. The realtime builder
/// implements this over its session (lock + `deliver_*` calls).
pub trait PieceSink: Send + Sync {
    fn audio(&self, job: JobId, samples: &[f32]);
    fn finished(&self, job: JobId);
    fn failed(&self, job: JobId, message: &str);
}

/// A sink that does nothing (tests).
pub struct NullSink;
impl PieceSink for NullSink {
    fn audio(&self, _job: JobId, _samples: &[f32]) {}
    fn finished(&self, _job: JobId) {}
    fn failed(&self, _job: JobId, _message: &str) {}
}

/// Realtime TTS adapter over one loaded checkpoint. Voice and language are
/// fixed for the adapter (one session of the realtime server = one
/// adapter), so the voice cannot drift between pieces.
pub struct RealtimeTts {
    pub model: Arc<TtsModel>,
    pub voice: Option<String>,
    pub language: Option<String>,
    pub instruct: Option<String>,
    pub params: JobParams,
    pub sink: Arc<dyn PieceSink>,
}

impl RealtimeTts {
    pub fn new(model: Arc<TtsModel>, sink: Arc<dyn PieceSink>) -> Self {
        let params = JobParams { talker: model.config.talker_defaults, predictor: model.config.predictor_defaults, ..JobParams::default() };
        Self { model, voice: None, language: None, instruct: None, params, sink }
    }
}

impl TextToSpeech for RealtimeTts {
    fn start(&mut self, job: JobId, text: &str, cancel: &CancelToken) -> fllm_audio::Result<()> {
        let tts = RealtimeTts { model: self.model.clone(), voice: self.voice.clone(), language: self.language.clone(), instruct: self.instruct.clone(), params: self.params.clone(), sink: self.sink.clone() };
        let sink = self.sink.clone();
        let text = text.to_string();
        let token = cancel.clone();
        std::thread::Builder::new()
            .name("fllm-tts".into())
            .spawn(move || {
                match synthesize_piece(&tts, job, &text, &token) {
                    Ok(()) => sink.finished(job),
                    Err(e) => {
                        if !token.is_cancelled() {
                            sink.failed(job, &e);
                        }
                    }
                }
            })
            .map_err(|e| fllm_audio::Error(format!("cannot start TTS thread: {e}")))?;
        Ok(())
    }
}

/// Mirrors a realtime `CancelToken` into an `AtomicBool` for the
/// synchronous synthesis core: `register_waiter` fires the moment the
/// token is cancelled (no polling thread).
struct CancelWatch {
    flag: Arc<AtomicBool>,
}

impl CancelWatch {
    fn start(token: &CancelToken) -> Self {
        let flag = Arc::new(AtomicBool::new(token.is_cancelled()));
        let f = flag.clone();
        token.register_waiter(Arc::new(move || f.store(true, Ordering::SeqCst)));
        Self { flag }
    }
    fn flag(&self) -> &AtomicBool {
        &self.flag
    }
}

// ---------- `/v1/realtime` voice worker (server route) ----------

use fllm_audio::realtime::SessionConfig;

/// Voice-output worker for the `/v1/realtime` route: one per spoken
/// job, built by [`tts_voice_factory`]. `start_tts` returns at once
/// and synthesizes on its own thread, reporting 24 kHz audio through
/// the sink per codec push, then `tts_finished` or `tts_failed`. A
/// cancel stops synthesis between frames (the session core checks the
/// mirrored flag per frame); a dropped sink (our `Arc` is the last
/// copy) ends the job with an error instead of speaking to nobody.
pub struct TtsVoiceWorker {
    model: Arc<TtsModel>,
    sink: Arc<dyn crate::server::WorkerSink>,
    voice: Option<String>,
    instruct: Option<String>,
    params: JobParams,
    semaphore: Arc<tokio::sync::Semaphore>,
}

impl TtsVoiceWorker {
    pub fn new(model: Arc<TtsModel>, sink: Arc<dyn crate::server::WorkerSink>, cfg: &SessionConfig, semaphore: Arc<tokio::sync::Semaphore>) -> Self {
        let mut params = JobParams { talker: model.config.talker_defaults, predictor: model.config.predictor_defaults, ..JobParams::default() };
        if let Some(t) = cfg.temperature {
            params.talker.temperature = (t as f32).max(0.0);
            params.predictor.temperature = (t as f32).max(0.0);
        }
        // Unknown voice names are refused per job (tts_failed below);
        // known OpenAI aliases map onto presets here.
        let voice = cfg.voice.as_deref().and_then(|v| openai_voice_map(&model.config, v).or_else(|| Some(v.to_string())));
        TtsVoiceWorker {
            model,
            sink,
            voice,
            instruct: cfg.instructions.clone().filter(|t| !t.trim().is_empty()),
            params,
            semaphore,
        }
    }
}

impl crate::server::VoiceWorker for TtsVoiceWorker {
    fn start_stt(&mut self, _job: JobId, _samples_16k: &[f32], _cancel: &CancelToken) -> Result<(), String> {
        Err("speech recognition is not part of the voice output worker".into())
    }

    fn start_tts(&mut self, job: JobId, text: &str, cancel: &CancelToken) -> Result<(), String> {
        let model = self.model.clone();
        let sink = self.sink.clone();
        let semaphore = self.semaphore.clone();
        let voice = self.voice.clone();
        let instruct = self.instruct.clone();
        let params = self.params.clone();
        let text = text.to_string();
        let token = cancel.clone();
        std::thread::Builder::new()
            .name("fllm-tts-voice".into())
            .spawn(move || {
                // Share the /v1/audio/speech concurrency limit: wait
                // for a permit (polling so cancel still stops us)
                // instead of failing the job.
                let permit = loop {
                    if token.is_cancelled() {
                        return;
                    }
                    match semaphore.clone().try_acquire_owned() {
                        Ok(p) => break p,
                        Err(_) => std::thread::sleep(std::time::Duration::from_millis(5)),
                    }
                };
                let watch = CancelWatch::start(&token);
                let sink2 = sink.clone();
                let mut on_audio = |samples: &[f32]| {
                    if !watch.flag().load(Ordering::Relaxed) {
                        sink2.tts_audio(job, samples);
                    }
                };
                let r = synthesize_with(&model, &params, voice.as_deref(), None, instruct.as_deref(), &text, watch.flag(), &mut on_audio);
                drop(permit);
                match r {
                    Ok(()) => {
                        if Arc::strong_count(&sink) <= 1 {
                            sink.tts_failed(job, "voice session ended before the piece finished");
                        } else {
                            sink.tts_finished(job);
                        }
                    }
                    Err(e) => {
                        if !token.is_cancelled() {
                            sink.tts_failed(job, &e);
                        }
                    }
                }
            })
            .map_err(|e| format!("cannot start voice thread: {e}"))?;
        Ok(())
    }
}

/// Factory for the `/v1/realtime` registry (register with
/// `VoiceRegistry::register_voice_output`). Captures the model and the
/// speech concurrency semaphore only — no reference back to the server
/// state, so there is no `Arc` cycle.
pub fn tts_voice_factory(model: Arc<TtsModel>, semaphore: Arc<tokio::sync::Semaphore>) -> crate::server::VoiceFactory {
    Arc::new(move |cfg: &SessionConfig, sink: Arc<dyn crate::server::WorkerSink>, _caller| -> Box<dyn crate::server::VoiceWorker> {
        Box::new(TtsVoiceWorker::new(model.clone(), sink, cfg, semaphore.clone()))
    })
}

/// Synthesizes one speakable piece, delivering audio through the sink.
/// Cancellation (the token) is honoured between frames; a cancelled piece
/// delivers nothing further (the session discards late pieces itself).
pub fn synthesize_piece(tts: &RealtimeTts, job: JobId, text: &str, cancel: &CancelToken) -> Result<(), String> {
    let watch = CancelWatch::start(cancel);
    let mut on_audio = |samples: &[f32]| {
        if !cancel.is_cancelled() {
            tts.sink.audio(job, samples);
        }
    };
    let r = synthesize_with(&tts.model, &tts.params, tts.voice.as_deref(), tts.language.as_deref(), tts.instruct.as_deref(), text, watch.flag(), &mut on_audio);
    drop(watch);
    r
}

/// Shared core for every voice kind: prepare the text exactly once,
/// tokenise, synthesize, call `on_audio` per codec chunk. `cancel` stops
/// between frames. `speaker_embed` overrides the preset voice (voice
/// cloning); `None` uses it, `Some` passes it straight into the prompt.
#[allow(clippy::too_many_arguments)]
pub fn synthesize_with<F: FnMut(&[f32]) + Send>(
    model: &TtsModel,
    params: &JobParams,
    voice: Option<&str>,
    language: Option<&str>,
    instruct: Option<&str>,
    text: &str,
    cancel: &AtomicBool,
    on_audio: &mut F,
) -> Result<(), String> {
    let lang = language.and_then(Lang::parse).unwrap_or_else(|| super::textprep::detect_lang(text));
    let prepared = super::textprep::prepare(text, lang);
    synthesize_prepared(model, params, voice, language, instruct, &prepared, None, cancel, on_audio)
}

/// [`synthesize_with`] over already-prepared text, with an optional cloned
/// speaker embedding. The REST handler prepares once and calls this, so
/// numbers and abbreviations are expanded exactly once for every kind.
#[allow(clippy::too_many_arguments)]
/// Runs one synthesis inside the TTS thread pool (see `talker::install`).
pub fn synthesize_prepared<F: FnMut(&[f32]) + Send>(
    model: &TtsModel,
    params: &JobParams,
    voice: Option<&str>,
    language: Option<&str>,
    instruct: Option<&str>,
    prepared: &str,
    speaker_embed: Option<Vec<f32>>,
    cancel: &AtomicBool,
    on_audio: &mut F,
) -> Result<(), String> {
    crate::tts::talker::install(model.threads, || synthesize_prepared_inner(model, params, voice, language, instruct, prepared, speaker_embed, cancel, on_audio))
}

#[allow(clippy::too_many_arguments)]
fn synthesize_prepared_inner<F: FnMut(&[f32]) + Send>(
    model: &TtsModel,
    params: &JobParams,
    voice: Option<&str>,
    language: Option<&str>,
    instruct: Option<&str>,
    prepared: &str,
    speaker_embed: Option<Vec<f32>>,
    cancel: &AtomicBool,
    on_audio: &mut F,
) -> Result<(), String> {
    if prepared.trim().is_empty() {
        return Ok(());
    }
    let ids = model.tokenizer.encode_plain(prepared).map_err(|e| e.to_string())?;
    if ids.is_empty() {
        return Ok(());
    }
    let speaker_embed = match speaker_embed {
        Some(e) => Some(e),
        None => match model.config.kind {
            TtsKind::CustomVoice => Some(speaker_row(&model.config, &model.talker, voice.unwrap_or_else(|| default_voice(&model.config)))?),
            _ => None,
        },
    };
    let instruct_ids = match instruct {
        Some(ins) if !ins.trim().is_empty() => model.tokenizer.encode(&format!("<|im_start|>user\n{ins}<|im_end|>\n")).map_err(|e| e.to_string())?,
        _ => Vec::new(),
    };
    let session = TtsSession::begin(Arc::new(model.config.clone()), model.talker_arc(), model.predictor_arc(), instruct_ids, speaker_embed, language, params.clone(), model.role_ids()?)?;
    let t_synth = std::time::Instant::now();
    let codec = model.codec_stream();
    crate::tts::stream::record_synth_new(t_synth.elapsed().as_nanos() as u64);
    let mut sink = |samples: &[f32]| on_audio(samples);
    let result = Synthesizer::run(session, codec, model.threads, cancel, &mut sink, |synth| {
        // Feed in small pieces so streaming sinks (and disconnect-cancel)
        // see audio as soon as the first frames exist, not after the whole
        // text has been consumed (the session emits one frame per fed token).
        for chunk in ids.chunks(8) {
            let out = synth.feed(chunk, cancel);
            if let Some(e) = out.error {
                return Err(e);
            }
            if out.budget_hit {
                return Err("frame budget exhausted before the text was spoken".into());
            }
            if out.cancelled || cancel.load(Ordering::Relaxed) {
                return Err("cancelled".into());
            }
        }
        let out = synth.finish(cancel);
        if let Some(e) = out.error {
            return Err(e);
        }
        if out.budget_hit {
            return Err("frame budget exhausted before the text was spoken".into());
        }
        if out.cancelled {
            return Err("cancelled".into());
        }
        Ok(())
    });
    result
}

/// The documented default voice when a request names none: the first
/// preset of the checkpoint (sorted by name, so it is stable).
pub fn default_voice(cfg: &TtsConfig) -> &str {
    cfg.talker.speakers.keys().next().map(String::as_str).unwrap_or("serena")
}

/// OpenAI voice names mapped to this checkpoint's presets. `alloy` (the
/// OpenAI client default) picks the first preset; the other families
/// (echo, fable, onyx, nova, shimmer) map onto the first few presets in
/// sorted order; anything else is refused by the caller with a 400.
pub fn openai_voice_map(cfg: &TtsConfig, name: &str) -> Option<String> {
    let lower = name.to_lowercase();
    if cfg.talker.speakers.contains_key(&lower) {
        return Some(lower);
    }
    let presets: Vec<&String> = cfg.talker.speakers.keys().collect();
    if presets.is_empty() {
        return None;
    }
    let idx = match lower.as_str() {
        "alloy" => 0,
        "echo" => 1,
        "fable" => 2,
        "onyx" => 3,
        "nova" => 4,
        "shimmer" => 5,
        _ => return None,
    };
    Some(presets[idx.min(presets.len() - 1)].clone())
}

/// Preset speaker embedding row by lowercase name.
pub fn speaker_row(cfg: &TtsConfig, talker: &super::talker::TalkerWeights, name: &str) -> Result<Vec<f32>, String> {
    let key = name.to_lowercase();
    let id = cfg.talker.speakers.get(&key).copied().ok_or_else(|| {
        let list: Vec<&str> = cfg.talker.speakers.keys().map(|s| s.as_str()).collect();
        format!("speaker {name:?} is not one of this checkpoint's preset voices ({list:?})")
    })?;
    Ok(talker.codec_embed(id).to_vec())
}

/// Wraps a realtime session behind the sink trait. The builder passes its
/// `Arc<Mutex<RealtimeSession<...>>>` and gets deliver calls serialised.
pub fn session_sink<S, L, T>(session: Arc<std::sync::Mutex<fllm_audio::realtime::RealtimeSession<S, L, T>>>) -> Arc<dyn PieceSink>
where
    S: fllm_audio::realtime::SpeechToText + Send + 'static,
    L: fllm_audio::realtime::LanguageModel + Send + 'static,
    T: TextToSpeech + Send + 'static,
{
    struct Sink<S: fllm_audio::realtime::SpeechToText, L: fllm_audio::realtime::LanguageModel, T: TextToSpeech>(Arc<std::sync::Mutex<fllm_audio::realtime::RealtimeSession<S, L, T>>>);
    impl<S, L, T> PieceSink for Sink<S, L, T>
    where
        S: fllm_audio::realtime::SpeechToText + Send,
        L: fllm_audio::realtime::LanguageModel + Send,
        T: TextToSpeech + Send,
    {
        fn audio(&self, job: JobId, samples: &[f32]) {
            let _ = self.0.lock().map(|mut s| s.deliver_tts_audio(job, samples));
        }
        fn finished(&self, job: JobId) {
            let _ = self.0.lock().map(|mut s| s.deliver_finished(job));
        }
        fn failed(&self, job: JobId, message: &str) {
            let _ = self.0.lock().map(|mut s| s.deliver_failed(job, message));
        }
    }
    Arc::new(Sink(session))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn null_sink_is_quiet() {
        let s = NullSink;
        s.audio(1, &[0.0]);
        s.finished(1);
        s.failed(1, "x");
    }

    #[test]
    fn openai_voices_map_to_presets() {
        let mut cfg = crate::tts::config::recognise(&serde_json::json!({
            "model_type": "qwen3_tts", "tts_model_type": "custom_voice", "tts_model_size": "0b6",
            "talker_config": {"spk_id": {"serena": 3066, "vivian": 3065, "eric": 3064}}
        })).unwrap();
        cfg.talker.speakers = [("eric".into(), 3064), ("serena".into(), 3066), ("vivian".into(), 3065)].into_iter().collect();
        assert_eq!(openai_voice_map(&cfg, "alloy").as_deref(), Some("eric"), "alloy picks the first preset");
        assert_eq!(openai_voice_map(&cfg, "SERENA").as_deref(), Some("serena"));
        assert_eq!(openai_voice_map(&cfg, "unknown-voice"), None);
        assert_eq!(default_voice(&cfg), "eric");
    }
}
