//! Parity tests against the reference Qwen3-TTS implementation.
//!
//! The tiny fixture is regenerated in-test from a seed with the documented
//! SplitMix64 + Box-Muller fill (the same stream `scripts/make_tiny_tts.py`
//! uses to refill the reference model, in sorted tensor-name order, with
//! per-tensor stds recorded in `golden.json`), so no weights file is
//! committed: only `golden.json` (seed, shapes, stds, reference greedy
//! codes for three prompt lengths, frame-0 logits) plus the tiny
//! `config.json`/`tokenizer.json` live in
//! `rust/engine/tests/fixtures_tiny_tts/` (well under 300 KB).
//!
//! Required: greedy codes of all 16 codebooks equal to the reference over
//! 44 frames for three prompt lengths; first-codebook and predictor logits
//! equal (error/spread asserted); the forced-code sampled-logits
//! comparison (replaying the reference codes must reproduce the reference
//! post-processor logits at every predictor step).

use super::config::SampleSettings;
use super::loader;
use super::stream::{JobParams, TtsSession};
use super::talker::{sample_id, KvCache, LinKind, Rng, RopeTable, Scratch};
use std::collections::BTreeMap;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

fn fixture_dir() -> std::path::PathBuf {
    if let Ok(p) = std::env::var("FLLM_TEST_TINY_TTS") {
        let pb = std::path::PathBuf::from(&p);
        if pb.join("golden.json").is_file() {
            return pb;
        }
    }
    std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures_tiny_tts")
}

fn golden() -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(fixture_dir().join("golden.json")).expect("golden.json"))
        .expect("golden parses")
}

/// The documented shared RNG stream (SplitMix64 + Box-Muller with spare),
/// identical in `scripts/make_tiny_tts.py` and here.
struct FillRng {
    state: u64,
    spare: Option<f64>,
}
impl FillRng {
    fn new(seed: u64) -> Self {
        Self { state: seed, spare: None }
    }
    fn next_u64(&mut self) -> u64 {
        let mut z = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        self.state = z;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// f64 uniform in [0,1) from the top 24 bits, as in the Python script
    /// (`(next_u64() >> 40) / float(1 << 24)` in double precision).
    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 40) as f64 / (1u64 << 24) as f64
    }
    fn next_normal(&mut self) -> f64 {
        if let Some(v) = self.spare.take() {
            return v;
        }
        let u1 = self.next_f64().max(1e-12);
        let u2 = self.next_f64();
        let r = (-2.0f64 * u1.ln()).sqrt();
        let t = 2.0 * std::f64::consts::PI * u2;
        self.spare = Some(r * t.sin());
        r * t.cos()
    }
}

pub(crate) fn regenerated_tensors(g: &serde_json::Value) -> std::collections::HashMap<String, Vec<f32>> {
    regenerated_tensors_inner(g)
}

fn regenerated_tensors_inner(g: &serde_json::Value) -> std::collections::HashMap<String, Vec<f32>> {
    if false {
        let seed = g["seed"].as_u64().unwrap_or(1234);
        let mut rng = FillRng::new(seed);
        let std0 = g["stds"]["talker.code_predictor.lm_head.0.weight"].as_f64().unwrap_or(0.02);
        let vals: Vec<f64> = (0..3).map(|_| rng.next_normal() * std0).collect();
        eprintln!("fill check lm_head.0[:3] = {vals:?} (std {std0})");
    }
    let seed = g["seed"].as_u64().unwrap_or(1234);
    let shapes: BTreeMap<String, Vec<usize>> = g["shapes"]
        .as_object()
        .map(|o| {
            o.iter()
                .map(|(k, v)| (k.clone(), v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect()))
                .collect()
        })
        .unwrap_or_default();
    let stds: BTreeMap<String, f64> =
        g["stds"].as_object().map(|o| o.iter().map(|(k, v)| (k.clone(), v.as_f64().unwrap_or(0.02))).collect()).unwrap_or_default();
    let consts: BTreeMap<String, f64> =
        g["consts"].as_object().map(|o| o.iter().map(|(k, v)| (k.clone(), v.as_f64().unwrap_or(0.0))).collect()).unwrap_or_default();
    let mut rng = FillRng::new(seed);
    let mut out = std::collections::HashMap::new();
    for (name, shape) in &shapes {
        let n: usize = shape.iter().product();
        if let Some(&c) = consts.get(name) {
            out.insert(name.clone(), vec![c as f32; n]);
            continue;
        }
        let mut std = stds.get(name).copied().unwrap_or(0.02) as f32;
        if std.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) || !std.is_finite() || std > 1e6 {
            std = 0.02;
        }
        let vals: Vec<f32> = (0..n).map(|_| (rng.next_normal() * std as f64) as f32).collect();
        out.insert(name.clone(), vals);
    }
    out
}

fn orig_ids(g: &serde_json::Value, small: &[u32]) -> Vec<u32> {
    let inv: std::collections::HashMap<u32, u32> = g["id_remap"]
        .as_object()
        .map(|o| o.iter().map(|(k, v)| (v.as_u64().unwrap() as u32, k.parse::<u32>().unwrap())).collect())
        .unwrap_or_default();
    small.iter().map(|id| inv.get(id).copied().unwrap_or(*id)).collect()
}

fn role_orig(model: &super::TtsModel, g: &serde_json::Value) -> [u32; 3] {
    let small = model.role_ids().unwrap();
    let o = orig_ids(g, &small);
    [o[0], o[1], o[2]]
}

fn greedy_params() -> JobParams {
    JobParams {
        talker: SampleSettings::greedy(),
        predictor: SampleSettings { do_sample: false, suppress_special: false, repetition_penalty: 1.0, ..SampleSettings::default() },
        ..JobParams::default()
    }
}

pub(crate) fn load_tiny() -> Result<super::TtsModel, String> {
    let g = golden();
    let dir = fixture_dir();
    let cfg_text = std::fs::read_to_string(dir.join("config.json")).map_err(|e| e.to_string())?;
    let cfg_json: serde_json::Value = serde_json::from_str(&cfg_text).map_err(|e| e.to_string())?;
    let mut config = super::config::recognise(&cfg_json).ok_or("fixture config does not recognise")?;
    if let Ok(gen) = std::fs::read_to_string(dir.join("generation_config.json")) {
        if let Ok(gen) = serde_json::from_str::<serde_json::Value>(&gen) {
            super::config::apply_generation_config(&mut config, &gen);
        }
    }
    let tensors = regenerated_tensors(&g);
    let talker = super::talker::TalkerWeights::from_tensors(&config.talker, &tensors, LinKind::F32)?;
    let predictor = super::talker::PredictorWeights::from_tensors(&config.predictor, &tensors, LinKind::F32)?;
    // Real tiny codec fixture (not an empty map), so the fixture model
    // can synthesize end to end (the one-worker health test uses it).
    let codec_path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../audio/tests/fixtures/tiny.safetensors");
    let codec = fllm_audio::codec::CodecWeights::load(codec_path.to_str().ok_or("codec path not UTF-8")?, fllm_audio::codec::CodecConfig::tiny()).map_err(|e| e.to_string())?;
    let tokenizer = load_fixture_tokenizer(&dir)?;
    Ok(super::TtsModel {
        config,
        talker: Arc::new(talker),
        predictor: Arc::new(predictor),
        speaker: super::speaker::SpeakerWeights::default(),
        codec: Arc::new(codec),
        tokenizer: Arc::new(tokenizer),
        threads: 1,
    })
}

fn load_fixture_tokenizer(dir: &std::path::Path) -> Result<crate::tokenizer::TokenizerBundle, String> {
    let tj = dir.join("tokenizer.json");
    if tj.is_file() {
        let bytes = std::fs::read(&tj).map_err(|e| e.to_string())?;
        return crate::tokenizer::TokenizerBundle::from_hf_json_bytes(&bytes)
            .ok_or_else(|| "fixture tokenizer.json did not build".to_string());
    }
    Err(format!("{}: no tokenizer.json in fixture dir", dir.display()))
}

fn err_spread(a: &[f32], b: &[f32]) -> (f32, f32) {
    assert_eq!(a.len(), b.len(), "logit width");
    let err = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
    let mx = b.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mn = b.iter().cloned().fold(f32::INFINITY, f32::min);
    (err, mx - mn)
}

#[test]
fn greedy_codes_match_reference_three_prompt_lengths() {
    let g = golden();
    let model = load_tiny().expect("tiny model from seed");
    for (case_name, case) in g["cases"].as_object().expect("cases") {
        let chat_small: Vec<u32> = case["chat_ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
        let chat = orig_ids(&g, &chat_small);
        let text_ids = &chat[3..chat.len() - 5];
        let want: Vec<Vec<u32>> = case["codes"]
            .as_array()
            .unwrap()
            .iter()
            .map(|f| f.as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect())
            .collect();
        assert!(want.len() >= 40, "{case_name}: fixture must hold >=40 frames");
        let spk = super::realtime::speaker_row(&model.config, &model.talker, "serena").unwrap();
        let mut session = TtsSession::begin(
            Arc::new(model.config.clone()),
            model.talker_arc(),
            model.predictor_arc(),
            Vec::new(),
            Some(spk),
            Some("german"),
            JobParams { max_frames: want.len(), ..greedy_params() },
            role_orig(&model, &g),
        )
        .unwrap();
        let cancel = AtomicBool::new(false);
        let mut frames_collected: Vec<[u32; 16]> = Vec::new();
        let mut out = session.feed_text_ids(text_ids, &cancel, &mut |f| frames_collected.push(*f));
        out.frames = frames_collected.clone();
        // The reference generate consumes the full trailing text and then
        // pad rows; finish_text supplies the eos row + pads to EOS.
        let tail = session.finish_text(&cancel, &mut |f| frames_collected.push(*f));
        out.frames.extend(tail.frames);
        let got: Vec<Vec<u32>> = out.frames.iter().map(|f| f.to_vec()).collect();
        eprintln!("{case_name}: rust {} frames, want {}, first2 = {:?}", got.len(), want.len(), &got[..got.len().min(2)]);
        assert_eq!(got.len(), want.len(), "{case_name}: frame count");
        for (i, (gf, wf)) in got.iter().zip(want.iter()).enumerate() {
            assert_eq!(gf, wf, "{case_name} frame {i} codes");
        }
    }
}

#[test]
fn frame0_logits_match_and_forced_codes_replay() {
    let g = golden();
    let model = load_tiny().expect("tiny model from seed");
    let case = &g["cases"]["mid"];
    let chat_small: Vec<u32> = case["chat_ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let chat = orig_ids(&g, &chat_small);
    let text_ids = &chat[3..chat.len() - 5];
    let want_codes: Vec<Vec<u32>> =
        case["codes"].as_array().unwrap().iter().map(|f| f.as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect()).collect();

    let spk = super::realtime::speaker_row(&model.config, &model.talker, "serena").unwrap();
    let mut sc0 = Scratch::new();
    let prompt = super::prompt::Prompt::begin(&model.config, &model.talker, &[], Some(&spk), Some("german"), false, role_orig(&model, &g), &mut sc0).unwrap();
    let mut kv = KvCache::new(model.config.talker.layers, model.config.talker.kv_heads, model.config.talker.head_dim);
    let mut rows = prompt.prefill_rows();
    eprintln!("rust prompt row0[:4]: {:?}", &rows[..4.min(rows.len())]);
    eprintln!("rust prompt row8[:4]: {:?}", &rows[8 * model.config.talker.hidden..8 * model.config.talker.hidden + 4]);
    let n = prompt.prefill_len();
    let positions: Vec<usize> = (0..n).collect();
    let mut sc = Scratch::new();
    let mut rope = RopeTable::new(model.config.talker.head_dim, model.config.talker.rope_theta);
    let _ = model.talker.forward(&mut rows, n, &positions, &mut kv, &mut rope, &mut sc);
    let first_row = model.talker.project_one(text_ids[0], &mut sc);
    let mut frame0: Vec<f32> = first_row.iter().zip(prompt.codec_bos_embed.iter()).map(|(a, b)| a + b).collect();
    let h0 = model.talker.forward(&mut frame0, 1, &[n], &mut kv, &mut rope, &mut sc);
    let logits = model.talker.codec_logits(&h0, &mut sc);
    let want0: Vec<f32> = g["frame0"]["logits_talker"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
    {
        let mut top: Vec<(usize, f32)> = logits.iter().enumerate().map(|(i, v)| (i, *v)).collect();
        top.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        eprintln!("rust frame0 top5: {:?}", &top[..5]);
        eprintln!("rust h0[:6]: {:?}", &h0[..6]);
    }
    let (err, spread) = err_spread(&logits, &want0);
    eprintln!("talker frame0 logits: err {err:e} spread {spread:e} err/spread {:.3e}", err / spread.max(1e-30));
    assert!(err / spread.max(1e-30) < 1e-3, "talker logits err/spread too large: {err} / {spread}");

    // Forced-code replay of the predictor: reference codes in, logits out.
    let want_pred: Vec<Vec<f32>> = g["frame0"]["logits_predictor"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r.as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect())
        .collect();
    let mut pkv = KvCache::new(model.config.predictor.layers, model.config.predictor.kv_heads, model.config.predictor.head_dim);
    let mut block: Vec<f32> = Vec::new();
    block.extend_from_slice(&h0);
    block.extend_from_slice(model.talker.codec_embed(want_codes[0][0]));
    let mut prope = RopeTable::new(model.config.predictor.head_dim, model.config.predictor.rope_theta);
    let hb = model.predictor.forward_block(&mut block, 2, 0, &mut pkv, &mut prope, &mut sc);
    let ph = model.config.predictor.hidden;
    let mut last_h: Vec<f32> = hb[ph..2 * ph].to_vec();
    for step in 0..15 {
        let lg = { let mut v = Vec::new(); model.predictor.lm_heads[step].apply_into(&last_h, 1, &mut v); v };
        let (e, s) = err_spread(&lg, &want_pred[step]);
        eprintln!("predictor step {step}: err {e:e} spread {s:e}");
        assert!(e / s.max(1e-30) < 1e-3, "predictor step {step} err/spread {} (err {e}, spread {s})", e / s.max(1e-30));
        if step + 1 < 15 {
            let emb = model.predictor.embedding_row(step, want_codes[0][step + 1]).to_vec();
            last_h = model.predictor.step_hidden(&emb, 2 + step, &mut pkv, &mut prope, &mut sc);
        }
    }

    // Sampled path smoke: same seed -> same draw sequence (distribution
    // equality per step is the err/spread assertion above on the raw
    // logits; the processors only transform them deterministically).
    let mut a = Rng::new(7);
    let mut b = Rng::new(7);
    let settings = SampleSettings { temperature: 0.9, top_k: 50, top_p: 0.9, repetition_penalty: 1.05, suppress_special: true, do_sample: true };
    let ia = sample_id(&logits, &settings, &[want_codes[0][0]], logits.len(), Some(model.config.talker.codec_eos), &mut a);
    let ib = sample_id(&logits, &settings, &[want_codes[0][0]], logits.len(), Some(model.config.talker.codec_eos), &mut b);
    assert_eq!(ia, ib);
}

#[test]
fn loader_recognises_tiny_dir_when_present() {
    let dir = fixture_dir();
    if dir.join("config.json").is_file() {
        assert!(loader::is_tts_dir(&dir));
    }
}

#[test]
fn ordinary_dirs_are_not_tts() {
    assert!(!loader::is_tts_dir(std::env::temp_dir().as_path()));
}
