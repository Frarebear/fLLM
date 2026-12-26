//! The streaming generation session: text in piece by piece, code frames
//! (and, through the codec, 24 kHz samples) out, cancellable at any frame.
//!
//! One session owns one talker KV cache and one streaming codec decoder, so
//! a voice stays identical across the pieces of a job and the joints between
//! pieces carry no click (the codec stream is never restarted inside a
//! job). Text arrives through [`feed_text_ids`]: each call queues projected
//! text embeddings, then produces frames one at a time, handing each frame
//! to a callback as soon as it exists, so a long answer is audible while
//! its later text is still being consumed. A frame is produced when its
//! text token exists or when the caller marks the text final
//! ([`finish_text`], which appends the `tts_eos` text row and then `tts_pad`
//! rows until the talker emits the codec EOS or the token budget ends).
//!
//! Frame computation mirrors the reference exactly:
//! - talker input of frame g is `sum(code embeddings of frame g-1) +
//!   text_hidden[g]` (frame 0: `codec_bos` embedding + first text token);
//! - the code predictor runs a fresh prefill `[past_hidden, codec_embed(c0)]`
//!   per frame, then generates codebooks 1..16 one step at a time (its KV
//!   cache and positions restart every frame, as in the reference generate
//!   call inside the talker forward).
//!
//! Sampling follows the reference: talker codes use the talker settings
//! (suppression of the special codec ids except EOS, repetition penalty over
//! the codes sampled so far), predictor codes use the predictor settings
//! separately. A seed makes the whole job reproducible.
//!
//! Errors are returned to the caller (`error` in [`StepOut`]), never turned
//! into a silent finish. When the frame budget ends a job, `budget_hit` is
//! set so the caller can report the truncation instead of hiding it.

use super::config::{SampleSettings, TtsConfig};
use super::prompt::Prompt;
use super::talker::{sample_id, KvCache, PredictorWeights, Rng, RopeTable, Scratch, TalkerWeights};
use fllm_audio::codec::StreamingDecoder;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

/// Stage timings of the last synthesis on this thread (nanoseconds),
/// recorded always (a handful of stores) and printed by the speech
/// handler when `FLLM_TTS_STAGE_LOG=1`. Stage table tooling: prompt
/// build and prefill in `begin`, talker+predictor in feed/finish,
/// codec decode inside the synthesizer.
#[derive(Default, Clone, Copy)]
pub struct LastRun {
    pub begin_ns: u64,
    pub prefill_ns: u64,
    pub decode_ns: u64,
    /// Talker-only time (forward + sampling) accumulated over frames.
    pub talker_ns: u64,
    /// Predictor time accumulated over frames.
    pub pred_ns: u64,
    /// Codec stream construction (weights clone etc.) per request.
    pub synth_new_ns: u64,
    /// Time inside session.feed_text_ids / finish_text calls (Synthesizer level).
    pub feed_ns: u64,
    pub finish_ns: u64,
}

// A plain mutex, not a thread-local: synthesis runs inside the TTS
// pool's install(), which may execute the closure on a pool worker
// thread, while the handler reads the timings on its own thread.
static LAST_RUN: std::sync::Mutex<LastRun> = std::sync::Mutex::new(LastRun { begin_ns: 0, prefill_ns: 0, decode_ns: 0, talker_ns: 0, pred_ns: 0, synth_new_ns: 0, feed_ns: 0, finish_ns: 0 });

pub fn record_run(begin_ns: u64, prefill_ns: u64, decode_ns: u64) {
    let mut v = LAST_RUN.lock().unwrap();
    v.begin_ns = begin_ns;
    v.prefill_ns = prefill_ns;
    v.decode_ns = decode_ns;
}

pub fn record_gen(talker_ns: u64, pred_ns: u64) {
    let mut v = LAST_RUN.lock().unwrap();
    v.talker_ns = talker_ns;
    v.pred_ns = pred_ns;
}

pub fn record_feed(ns: u64) {
    LAST_RUN.lock().unwrap().feed_ns += ns;
}

pub fn record_finish(ns: u64) {
    LAST_RUN.lock().unwrap().finish_ns += ns;
}

pub fn record_synth_new(ns: u64) {
    LAST_RUN.lock().unwrap().synth_new_ns = ns;
}

pub fn take_last_run() -> LastRun {
    let mut v = LAST_RUN.lock().unwrap();
    std::mem::take(&mut *v)
}

/// One synthesized code frame: 16 codebook ids.
pub type CodeFrame = [u32; 16];

/// Per-frame talker logits and per-frame predictor logits (15 steps
/// each) from `TtsSession::forced_frame_logits`.
pub type ForcedLogits = (Vec<Vec<f32>>, Vec<Vec<Vec<f32>>>);

/// What one `feed_text_ids`/`finish_text` call produced.
#[derive(Debug, Default)]
pub struct StepOut {
    /// New code frames (each 16 ids), in order.
    pub frames: Vec<CodeFrame>,
    /// True once the codec EOS code was sampled (that frame is not included).
    pub finished: bool,
    /// True when the job was cancelled (between frames).
    pub cancelled: bool,
    /// True when the frame or sequence budget ended the job before EOS.
    pub budget_hit: bool,
    /// The reason a step failed, when it did.
    pub error: Option<String>,
}

impl StepOut {
    pub fn is_err(&self) -> bool {
        self.error.is_some()
    }
}

/// Generation parameters of one job.
#[derive(Clone, Debug)]
pub struct JobParams {
    pub talker: SampleSettings,
    pub predictor: SampleSettings,
    pub seed: u64,
    pub max_frames: usize,
    /// Hard token budget of the talker sequence (prompt + frames).
    pub max_seq: usize,
}

impl Default for JobParams {
    fn default() -> Self {
        Self {
            talker: SampleSettings::default(),
            predictor: SampleSettings { repetition_penalty: 1.0, suppress_special: false, ..SampleSettings::default() },
            seed: 0,
            max_frames: 8192,
            max_seq: 32768,
        }
    }
}

/// A live synthesis session over a loaded checkpoint.
pub struct TtsSession {
    cfg: Arc<TtsConfig>,
    talker: Arc<TalkerWeights>,
    predictor: Arc<PredictorWeights>,
    prompt: Prompt,
    text_queue: Vec<Vec<f32>>,
    text_final: bool,
    kv_t: KvCache,
    pos: usize,
    frame_idx: usize,
    history: Vec<u32>,
    prev_frame: Option<CodeFrame>,
    params: JobParams,
    rng: Rng,
    finished: bool,
    budget_hit: bool,
    rope: RopeTable,
    scratch: Scratch,
    /// Prompt-build and prefill durations of `begin` (stage table).
    pub begin_ns: u64,
    pub prefill_ns: u64,
    gen_talker_ns: u64,
    gen_pred_ns: u64,
    /// Predictor KV cache and rope table, kept across frames (reset per
    /// frame): building them per frame allocated a fresh cache 12.5
    /// times a second for nothing.
    pred_kv: KvCache,
    pred_rope: RopeTable,
}

impl TtsSession {
    /// Starts a session and prefills the prompt (instruct + role + codec
    /// tags). `speaker_embed` is the preset/clone speaker row (or `None`),
    /// `instruct_ids` the tokenised instruction (empty for none),
    /// `language` a lowercase language name or `"auto"`.
    #[allow(clippy::too_many_arguments)]
    pub fn begin(
        cfg: Arc<TtsConfig>,
        talker: Arc<TalkerWeights>,
        predictor: Arc<PredictorWeights>,
        instruct_ids: Vec<u32>,
        speaker_embed: Option<Vec<f32>>,
        language: Option<&str>,
        params: JobParams,
        role_ids: [u32; 3],
    ) -> Result<Self, String> {
        let mut scratch = Scratch::new();
        let t_begin = Instant::now();
        let prompt = Prompt::begin(&cfg, &talker, &instruct_ids, speaker_embed.as_deref(), language, false, role_ids, &mut scratch)?;
        let t_prefill_at = Instant::now();
        let mut kv_t = KvCache::new(cfg.talker.layers, cfg.talker.kv_heads, cfg.talker.head_dim);
        let rows = prompt.prefill_rows();
        let n = prompt.prefill_len();
        let mut rope = RopeTable::new(cfg.talker.head_dim, cfg.talker.rope_theta);
        if n > 0 && !rows.is_empty() {
            let positions: Vec<usize> = (0..n).collect();
            kv_t.reserve(n + 1024);
            let mut rows = rows;
            talker.forward(&mut rows, n, &positions, &mut kv_t, &mut rope, &mut scratch);
        }
        let cfg2 = cfg.clone();
        Ok(Self {
            cfg,
            talker,
            predictor,
            prompt,
            text_queue: Vec::new(),
            text_final: false,
            kv_t,
            pos: n,
            frame_idx: 0,
            history: Vec::new(),
            prev_frame: None,
            params: JobParams { seed: params.seed, ..params },
            rng: Rng::new(params.seed),
            finished: false,
            budget_hit: false,
            rope,
            scratch,
            begin_ns: t_prefill_at.duration_since(t_begin).as_nanos() as u64,
            prefill_ns: Instant::now().duration_since(t_prefill_at).as_nanos() as u64,
            gen_talker_ns: 0,
            gen_pred_ns: 0,
            pred_kv: KvCache::new(cfg2.predictor.layers, cfg2.predictor.kv_heads, cfg2.predictor.head_dim),
            pred_rope: RopeTable::new(cfg2.predictor.head_dim, cfg2.predictor.rope_theta),
        })
    }

    /// Queues projected embeddings for more text token ids, then produces
    /// every frame the buffered text allows, handing each frame to `on_frame`
    /// as soon as it exists.
    pub fn feed_text_ids(&mut self, ids: &[u32], cancel: &AtomicBool, on_frame: &mut dyn FnMut(&CodeFrame)) -> StepOut {
        for &id in ids {
            let row = self.talker.project_one(id, &mut self.scratch);
            self.text_queue.push(row);
        }
        self.drain(false, cancel, on_frame)
    }

    /// Marks the text final (queues the `tts_eos` row) and drains frames
    /// until EOS or budget, handing each frame to `on_frame` as it is made.
    pub fn finish_text(&mut self, cancel: &AtomicBool, on_frame: &mut dyn FnMut(&CodeFrame)) -> StepOut {
        if !self.text_final {
            self.text_final = true;
            self.text_queue.push(self.prompt.tts_eos.clone());
        }
        self.drain(true, cancel, on_frame)
    }

    pub fn is_finished(&self) -> bool {
        self.finished
    }
    pub fn frames_done(&self) -> usize {
        self.frame_idx
    }
    /// (talker_ns, predictor_ns) accumulated in step_frame (stage table).
    pub fn gen_ns(&self) -> (u64, u64) {
        (self.gen_talker_ns, self.gen_pred_ns)
    }
    pub fn prompt_len(&self) -> usize {
        self.prompt.prefill_len()
    }

    fn drain(&mut self, final_text: bool, cancel: &AtomicBool, on_frame: &mut dyn FnMut(&CodeFrame)) -> StepOut {
        let mut out = StepOut::default();
        loop {
            if cancel.load(Ordering::Relaxed) {
                out.cancelled = true;
                return out;
            }
            if self.finished {
                out.finished = true;
                out.budget_hit = self.budget_hit;
                return out;
            }
            if self.frame_idx >= self.params.max_frames || self.pos >= self.params.max_seq {
                self.budget_hit = true;
                out.budget_hit = true;
                out.finished = false;
                return out;
            }
            let text_row: Vec<f32> = if !self.text_queue.is_empty() {
                self.text_queue.remove(0)
            } else if final_text || self.text_final {
                self.prompt.tts_pad.clone()
            } else {
                return out;
            };
            match self.step_frame(&text_row) {
                Ok(Some(frame)) => {
                    out.frames.push(frame);
                    on_frame(&frame);
                }
                Ok(None) => {
                    out.finished = true;
                    self.finished = true;
                    return out;
                }
                Err(e) => {
                    out.error = Some(e);
                    return out;
                }
            }
        }
    }

    /// One full frame: talker step, EOS check, predictor for codebooks 1..16.
    fn step_frame(&mut self, text_row: &[f32]) -> Result<Option<CodeFrame>, String> {
        let t_step = Instant::now();
        let td = self.cfg.talker.hidden;
        let input_vec: Vec<f32> = if self.frame_idx == 0 {
            self.prompt.codec_bos_embed.clone()
        } else {
            let prev = self.prev_frame.expect("frame>0 has a previous frame");
            let mut sum = self.talker.codec_embed(prev[0]).to_vec();
            for (g, &code) in prev.iter().enumerate().skip(1) {
                let emb = self.predictor.embedding_row(g - 1, code);
                for d in 0..td.min(emb.len()) {
                    sum[d] += emb[d];
                }
            }
            sum
        };
        let mut input = input_vec;
        for d in 0..td.min(text_row.len()) {
            input[d] += text_row[d];
        }
        let positions = [self.pos];
        let mut x = input;
        let hidden = self.talker.forward(&mut x, 1, &positions, &mut self.kv_t, &mut self.rope, &mut self.scratch);
        self.pos += 1;
        let logits = self.talker.codec_logits(&hidden[hidden.len() - td..], &mut self.scratch);
        let first = sample_id(&logits, &self.params.talker, &self.history, self.cfg.talker.vocab, Some(self.cfg.talker.codec_eos), &mut self.rng);
        if first == self.cfg.talker.codec_eos {
            self.finished = true;
            return Ok(None);
        }
        self.history.push(first);
        let mut frame: CodeFrame = [0; 16];
        frame[0] = first;
        self.gen_talker_ns += t_step.elapsed().as_nanos() as u64;
        let t_pred = Instant::now();
        let codes = self.predictor_codes(&hidden[hidden.len() - td..], first);
        self.gen_pred_ns += t_pred.elapsed().as_nanos() as u64;
        for (i, c) in codes.iter().enumerate() {
            frame[i + 1] = *c;
        }
        // The repetition penalty of the reference talker generate runs over
        // the generated first-codebook ids only (the predictor is a separate
        // generate call), so predictor codes never enter `history`.
        self.prev_frame = Some(frame);
        self.frame_idx += 1;
        Ok(Some(frame))
    }

    /// Teacher-forced parity run: feeds `forced` codes frame by frame
    /// (text rows consumed exactly as in generation: queued text, then
    /// the eos row, then pad rows) and returns per-frame talker logits
    /// and per-frame predictor logits (15 steps each). Used by the
    /// forced-logit comparison against the reference implementation.
    pub fn forced_frame_logits(&mut self, forced: &[CodeFrame], text_ids: &[u32]) -> Result<ForcedLogits, String> {
        for &id in text_ids {
            self.text_queue.push(self.talker.project_one(id, &mut self.scratch));
        }
        if !self.text_final {
            self.text_final = true;
            self.text_queue.push(self.prompt.tts_eos.clone());
        }
        let td = self.cfg.talker.hidden;
        let mut talker_logits: Vec<Vec<f32>> = Vec::with_capacity(forced.len());
        let mut pred_logits: Vec<Vec<Vec<f32>>> = Vec::with_capacity(forced.len());
        for (f, frame) in forced.iter().enumerate() {
            let text_row: Vec<f32> = if !self.text_queue.is_empty() {
                self.text_queue.remove(0)
            } else {
                self.prompt.tts_pad.clone()
            };
            let input_vec: Vec<f32> = if f == 0 {
                self.prompt.codec_bos_embed.clone()
            } else {
                let prev = forced[f - 1];
                let mut sum = self.talker.codec_embed(prev[0]).to_vec();
                for (g, &code) in prev.iter().enumerate().skip(1) {
                    let emb = self.predictor.embedding_row(g - 1, code);
                    for d in 0..td.min(emb.len()) {
                        sum[d] += emb[d];
                    }
                }
                sum
            };
            let mut input = input_vec;
            for d in 0..td.min(text_row.len()) {
                input[d] += text_row[d];
            }
            let positions = [self.pos];
            let mut x = input;
            let hidden = self.talker.forward(&mut x, 1, &positions, &mut self.kv_t, &mut self.rope, &mut self.scratch);
            self.pos += 1;
            let hlast = &hidden[hidden.len() - td..];
            let logits = self.talker.codec_logits(hlast, &mut self.scratch);
            talker_logits.push(logits);
            // Predictor, forced.
            let groups = self.cfg.talker.num_code_groups.saturating_sub(1);
            let ph = self.cfg.predictor.hidden;
            self.pred_kv.reset();
            self.pred_kv.reserve(2 + groups);
            let mut block: Vec<f32> = Vec::with_capacity(2 * td);
            block.extend_from_slice(hlast);
            block.extend_from_slice(self.talker.codec_embed(frame[0]));
            let hidden_block = self.predictor.forward_block(&mut block, 2, 0, &mut self.pred_kv, &mut self.pred_rope, &mut self.scratch);
            let mut last_h: Vec<f32> = hidden_block[ph..2 * ph].to_vec();
            let mut steps: Vec<Vec<f32>> = Vec::with_capacity(groups);
            for step in 0..groups {
                let lg = {
                    let head = &self.predictor.lm_heads[step];
                    head.apply_into(&last_h, 1, &mut self.scratch.tmp);
                    self.scratch.tmp.clone()
                };
                steps.push(lg);
                if step + 1 < groups {
                    let emb = self.predictor.embedding_row(step, frame[step + 1]).to_vec();
                    last_h = self.predictor.step_hidden(&emb, 2 + step, &mut self.pred_kv, &mut self.pred_rope, &mut self.scratch);
                }
            }
            pred_logits.push(steps);
            self.frame_idx += 1;
        }
        Ok((talker_logits, pred_logits))
    }

    /// Codebooks 1..16 for one frame: fresh predictor prefill
    /// `[past_hidden, codec_embed(first)]` (positions 0, 1), codebook 1 from
    /// the last prefill hidden, then one step per remaining codebook with
    /// that code's predictor embedding as input.
    fn predictor_codes(&mut self, past_hidden: &[f32], first: u32) -> Vec<u32> {
        let groups = self.cfg.talker.num_code_groups.saturating_sub(1);
        let ph = self.cfg.predictor.hidden;
        self.pred_kv.reset();
        self.pred_kv.reserve(2 + groups);
        let mut block: Vec<f32> = Vec::with_capacity(2 * self.cfg.talker.hidden);
        block.extend_from_slice(past_hidden);
        block.extend_from_slice(self.talker.codec_embed(first));
        let hidden_block = self.predictor.forward_block(&mut block, 2, 0, &mut self.pred_kv, &mut self.pred_rope, &mut self.scratch);
        let mut last_h: Vec<f32> = hidden_block[ph..2 * ph].to_vec();
        let mut codes: Vec<u32> = Vec::with_capacity(groups);
        for step in 0..groups {
            let logits = {
                let head = &self.predictor.lm_heads[step];
                head.apply_into(&last_h, 1, &mut self.scratch.tmp);
                self.scratch.tmp.clone()
            };
            // The predictor generate in the reference carries no suppress
            // list (only the talker does), so suppression is forced off here
            // even if a caller built predictor settings from the talker ones.
            let pset = SampleSettings { suppress_special: false, ..self.params.predictor };
            let code = sample_id(&logits, &pset, &[], self.cfg.predictor.vocab, None, &mut self.rng);
            codes.push(code);
            if step + 1 < groups {
                // The just-sampled code is embedded with its OWN codebook's
                // table (verified against the reference: codebook 2's input
                // is codec_embedding.0 of codebook 1's sampled code; the
                // head used next is lm_head.1).
                let emb = self.predictor.embedding_row(step, code).to_vec();
                last_h = self.predictor.step_hidden(&emb, 2 + step, &mut self.pred_kv, &mut self.pred_rope, &mut self.scratch);
            }
        }
        codes
    }
}

/// Session + codec for one job on a dedicated decode thread.
///
/// Generation (the calling thread, inside the TTS pool) hands finished
/// frames to the decode thread over a bounded queue; the decode thread
/// batches whatever is waiting into one codec push (the first frame
/// goes alone, for latency) and delivers samples to the sink. Cancel
/// and decode errors cross the queue: cancel is checked between
/// batches and while sending, errors are shared back through a slot
/// the generation side reads after every feed/finish.
enum DecodeMsg {
    Frame(CodeFrame),
    Finish,
}

type SharedErr = std::sync::Arc<std::sync::Mutex<Option<String>>>;

pub struct Synthesizer {
    pub session: TtsSession,
    frame_tx: Option<std::sync::mpsc::SyncSender<DecodeMsg>>,
    done_rx: Option<std::sync::mpsc::Receiver<()>>,
    decode_error: SharedErr,
    decode_ns: std::sync::Arc<std::sync::atomic::AtomicU64>,
    shut_down: bool,
}

impl Synthesizer {
    /// Runs `body` with a synthesizer whose codec decodes on its own
    /// scoped thread (joined before this returns, so the sink's
    /// borrows stay valid). `threads` is the serve `--threads` value:
    /// the talker pool keeps `threads - 2` (min 1) and the codec gets
    /// the driver thread plus one pool worker, so total busy threads
    /// stay within `--threads`.
    pub fn run<R>(
        session: TtsSession,
        codec: StreamingDecoder,
        threads: usize,
        cancel: &AtomicBool,
        sink: &mut (dyn FnMut(&[f32]) + Send),
        body: impl FnOnce(&mut Synthesizer) -> R,
    ) -> R {
        std::thread::scope(|scope| {
            let (frame_tx, frame_rx) = std::sync::mpsc::sync_channel::<DecodeMsg>(8);
            let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
            let err: SharedErr = std::sync::Arc::new(std::sync::Mutex::new(None));
            let dns = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
            {
                let err = err.clone();
                let dns = dns.clone();
                scope.spawn(move || {
                    decode_loop(frame_rx, codec, threads, cancel, sink, &err, &dns);
                    let _ = done_tx.send(());
                });
            }
            let mut synth = Synthesizer {
                session,
                frame_tx: Some(frame_tx),
                done_rx: Some(done_rx),
                decode_error: err,
                decode_ns: dns,
                shut_down: false,
            };
            let r = body(&mut synth);
            synth.shutdown();
            r
        })
    }

    fn take_error(&self) -> Option<String> {
        self.decode_error.lock().unwrap().take()
    }

    /// Sends one frame to the decode thread (bounded queue: blocks
    /// while 8 frames wait, but polls cancel so a disconnect stops
    /// generation promptly). Returns false when cancelled/disconnected.
    fn send_frame_to(tx: &std::sync::mpsc::SyncSender<DecodeMsg>, frame: &CodeFrame, cancel: &AtomicBool) -> bool {
        // SyncSender has no timed send on stable; poll try_send
        // against the cancel flag instead (2 ms cadence).
        loop {
            if cancel.load(Ordering::Relaxed) {
                return false;
            }
            match tx.try_send(DecodeMsg::Frame(*frame)) {
                Ok(()) => return true,
                Err(std::sync::mpsc::TrySendError::Full(_)) => std::thread::sleep(std::time::Duration::from_millis(2)),
                Err(std::sync::mpsc::TrySendError::Disconnected(_)) => return false,
            }
        }
    }

    /// Tells the decode thread to flush and exit, and waits for it
    /// (the tail samples reach the sink before this returns).
    fn shutdown(&mut self) {
        if self.shut_down {
            return;
        }
        self.shut_down = true;
        if let Some(tx) = self.frame_tx.take() {
            let _ = tx.send(DecodeMsg::Finish);
            drop(tx);
        }
        if let Some(rx) = self.done_rx.take() {
            let _ = rx.recv();
        }
    }

    fn decode_ns(&self) -> u64 {
        self.decode_ns.load(Ordering::Relaxed)
    }

    /// Feeds text ids; frames go to the decode thread as they are made.
    pub fn feed(&mut self, ids: &[u32], cancel: &AtomicBool) -> StepOut {
        let t = Instant::now();
        let mut out = match self.frame_tx.clone() {
            Some(tx) => self.session.feed_text_ids(ids, cancel, &mut |frame: &CodeFrame| {
                let _ = Self::send_frame_to(&tx, frame, cancel);
            }),
            None => StepOut::default(),
        };
        record_feed(t.elapsed().as_nanos() as u64);
        if out.error.is_none() {
            out.error = self.take_error();
        }
        record_run(self.session.begin_ns, self.session.prefill_ns, self.decode_ns());
        record_gen(self.session.gen_talker_ns, self.session.gen_pred_ns);
        out.frames.clear();
        out
    }

    /// Finalises the text, flushes the codec (tail samples reach the
    /// sink before this returns) and joins the decode thread.
    pub fn finish(&mut self, cancel: &AtomicBool) -> StepOut {
        let t = Instant::now();
        let mut out = match self.frame_tx.clone() {
            Some(tx) => self.session.finish_text(cancel, &mut |frame: &CodeFrame| {
                let _ = Self::send_frame_to(&tx, frame, cancel);
            }),
            None => StepOut::default(),
        };
        record_finish(t.elapsed().as_nanos() as u64);
        if out.finished || out.cancelled || out.error.is_some() || self.decode_error.lock().unwrap().is_some() {
            self.shutdown();
        } else {
            // Generation stopped for another reason (budget): still
            // flush so the sink sees a complete stream.
            self.shutdown();
        }
        if out.error.is_none() {
            out.error = self.take_error().map(|e| format!("codec decode: {e}"));
        }
        record_run(self.session.begin_ns, self.session.prefill_ns, self.decode_ns());
        record_gen(self.session.gen_talker_ns, self.session.gen_pred_ns);
        out.frames.clear();
        out
    }
}

impl Drop for Synthesizer {
    fn drop(&mut self) {
        // Best effort: ask the decode thread to flush and exit; the
        // scoped thread is joined at scope exit regardless.
        if !self.shut_down {
            if let Some(tx) = self.frame_tx.take() {
                let _ = tx.send(DecodeMsg::Finish);
            }
        }
    }
}

/// Decode-thread body: batches waiting frames into one codec push
/// (first frame alone when the queue is empty), inside the codec pool
/// so codec parallelism stays within the thread budget.
fn decode_loop(
    rx: std::sync::mpsc::Receiver<DecodeMsg>,
    mut codec: StreamingDecoder,
    threads: usize,
    cancel: &AtomicBool,
    sink: &mut (dyn FnMut(&[f32]) + Send),
    err: &SharedErr,
    decode_ns: &std::sync::atomic::AtomicU64,
) {
    let pool = codec_pool(threads);
    let mut finish_seen = false;
    loop {
        if cancel.load(Ordering::Relaxed) {
            return;
        }
        let first = match rx.recv() {
            Ok(m) => m,
            Err(_) => return,
        };
        let mut batch: Vec<CodeFrame> = Vec::new();
        match first {
            DecodeMsg::Finish => finish_seen = true,
            DecodeMsg::Frame(f) => {
                batch.push(f);
                // Take every frame already waiting into the same push.
                while batch.len() < 16 {
                    match rx.try_recv() {
                        Ok(DecodeMsg::Frame(f2)) => batch.push(f2),
                        Ok(DecodeMsg::Finish) => {
                            finish_seen = true;
                            break;
                        }
                        Err(_) => break,
                    }
                }
            }
        }
        if !batch.is_empty() {
            let t = Instant::now();
            let r = match pool {
                Some(p) => p.install(|| decode_frames(&mut codec, &batch)),
                None => decode_frames(&mut codec, &batch),
            };
            decode_ns.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            match r {
                Ok(samples) => {
                    if !samples.is_empty() {
                        sink(&samples);
                    }
                }
                Err(e) => {
                    *err.lock().unwrap() = Some(e.to_string());
                    return;
                }
            }
        }
        if finish_seen {
            match codec.finish() {
                Ok(tail) => {
                    if !tail.is_empty() {
                        sink(&tail);
                    }
                }
                Err(e) => {
                    let mut slot = err.lock().unwrap();
                    if slot.is_none() {
                        *slot = Some(format!("codec finish: {e}"));
                    }
                }
            }
            return;
        }
    }
}

/// The codec pool: one worker beside the decode driver thread.
fn codec_pool(threads: usize) -> Option<&'static rayon::ThreadPool> {
    if threads < 3 {
        return None;
    }
    static CODEC_POOL: std::sync::OnceLock<rayon::ThreadPool> = std::sync::OnceLock::new();
    Some(CODEC_POOL.get_or_init(|| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .thread_name(|i| format!("tts-codec-{i}"))
            .build()
            .expect("build codec thread pool")
    }))
}

fn decode_frames(codec: &mut StreamingDecoder, frames: &[CodeFrame]) -> Result<Vec<f32>, String> {
        if frames.is_empty() {
            return Ok(Vec::new());
        }
        // The codec expects k-major codes: all frames of codebook 0, then
        // all frames of codebook 1, and so on.
        let mut codes: Vec<i32> = Vec::with_capacity(16 * frames.len());
        for k in 0..16 {
            for f in frames {
                codes.push(f[k] as i32);
            }
        }
        codec.push(&codes, frames.len()).map_err(|e| format!("codec decode: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn job_params_defaults_match_reference() {
        let p = JobParams::default();
        assert_eq!(p.talker.temperature, 0.9);
        assert_eq!(p.talker.top_k, 50);
        assert_eq!(p.talker.repetition_penalty, 1.05);
        assert!(p.talker.suppress_special);
        assert_eq!(p.predictor.repetition_penalty, 1.0);
    }
}
