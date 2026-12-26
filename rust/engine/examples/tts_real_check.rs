//! Real-checkpoint comparison harness: synthesize sentences with the
//! native Rust talker (greedy) and compare codes + decoded samples against
//! reference outputs produced by the official Qwen3-TTS code (greedy).
//! Controlled by env vars:
//!   FLLM_TEST_TTS06_DIR      checkpoint directory (required)
//!   FLLM_TEST_TTS06_REF      ref_codes.json (required)
//!   FLLM_TEST_TTS06_OUT_WAVS directory for Rust WAVs (optional)
//!   FLLM_TEST_TTS06_THREADS  threads (default 4)

use fllm_engine::tts::config::SampleSettings;
use fllm_engine::tts::loader;
use fllm_engine::tts::stream::{JobParams, TtsSession};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

fn main() {
    let dir = std::env::var("FLLM_TEST_TTS06_DIR").expect("FLLM_TEST_TTS06_DIR");
    let ref_path = std::env::var("FLLM_TEST_TTS06_REF").expect("FLLM_TEST_TTS06_REF");
    let threads: usize = std::env::var("FLLM_TEST_TTS06_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
    let out_wavs = std::env::var("FLLM_TEST_TTS06_OUT_WAVS").ok();
    let ref_wavs_dir = std::env::var("FLLM_TEST_TTS06_REF_WAVS").ok();
    let kind = std::env::var("FLLM_TEST_TTS06_KIND").ok().and_then(|v| fllm_engine::tts::talker::LinKind::parse(&v)).unwrap_or(fllm_engine::tts::talker::LinKind::F32);
    // Split-kind experiment: FLLM_TEST_TTS06_KIND_TALKER / _PRED override.
    let kind_of = |name: &str| std::env::var(name).ok().and_then(|v| fllm_engine::tts::talker::LinKind::parse(&v));
    let talker_kind = kind_of("FLLM_TEST_TTS06_KIND_TALKER").unwrap_or(kind);
    let pred_kind = kind_of("FLLM_TEST_TTS06_KIND_PRED").unwrap_or(kind);
    let model = loader::load_tts_dir_kinds(std::path::Path::new(&dir), threads, talker_kind, pred_kind).expect("load 0.6B checkpoint");
    let golden: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&ref_path).unwrap()).unwrap();
    let cases = golden.as_object().unwrap();
    let mut all_equal = true;
    let mut worst_sample = 0.0f32;
    let only = std::env::var("FLLM_TEST_TTS06_ONLY").ok();
    for (name, case) in cases {
        if let Some(o) = &only {
            if o != name { continue; }
        }
        let text = case["text"].as_str().unwrap();
        let lang_name = case["language"].as_str().unwrap();
        // The text as written, as the reference got it: text preparation has tests of its own.
        let ids = model.tokenizer.encode_plain(text).expect("tokenize");
        let params = JobParams {
            talker: SampleSettings::greedy(),
            predictor: SampleSettings { do_sample: false, suppress_special: false, repetition_penalty: 1.0, ..SampleSettings::default() },
            max_frames: 8192,
            ..JobParams::default()
        };
        let spk = fllm_engine::tts::realtime::speaker_row(&model.config, &model.talker, "serena").unwrap();
        // Teacher-forced logit dump (env FLLM_TEST_TTS06_FORCED_OUT):
        // replay the reference codes and write per-frame logits.
        if let Ok(out_prefix) = std::env::var("FLLM_TEST_TTS06_FORCED_OUT") {
            let mut session2 = TtsSession::begin(
                Arc::new(model.config.clone()),
                model.talker_arc(),
                model.predictor_arc(),
                Vec::new(),
                Some(spk.clone()),
                Some(lang_name),
                params.clone(),
                model.role_ids().unwrap(),
            )
            .unwrap();
            let codes_json = case["codes"].as_array().unwrap();
            let want2: Vec<[u32; 16]> = codes_json
                .iter()
                .map(|f| f.as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect::<Vec<u32>>().try_into().unwrap())
                .collect();
            let (tl, pl) = session2.forced_frame_logits(&want2, &ids).unwrap();
            let mut bytes: Vec<u8> = Vec::new();
            for row in &tl {
                for v in row {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
            }
            for fr in &pl {
                for row in fr {
                    for v in row {
                        bytes.extend_from_slice(&v.to_le_bytes());
                    }
                }
            }
            let path = format!("{out_prefix}-{name}.bin");
            std::fs::write(&path, &bytes).unwrap();
            println!("{name}: forced dump {} talker rows, {} pred frames -> {path}", tl.len(), pl.len());
            continue;
        }
        let mut session = TtsSession::begin(
            Arc::new(model.config.clone()),
            model.talker_arc(),
            model.predictor_arc(),
            Vec::new(),
            Some(spk),
            Some(lang_name),
            params,
            model.role_ids().unwrap(),
        )
        .unwrap();
        let cancel = AtomicBool::new(false);
        let started = std::time::Instant::now();
        let mut frames: Vec<[u32; 16]> = Vec::new();
        let mut t_first: Option<f64> = None;
        let mut on_frame = |f: &[u32; 16]| {
            if t_first.is_none() {
                t_first = Some(started.elapsed().as_secs_f64());
            }
            frames.push(*f);
        };
        session.feed_text_ids(&ids, &cancel, &mut on_frame);
        let _tail = session.finish_text(&cancel, &mut on_frame);
        let t_first = t_first.unwrap_or(0.0);
        let wall = started.elapsed().as_secs_f64();
        let got: Vec<Vec<u32>> = frames.iter().map(|f| f.to_vec()).collect();
        let want: Vec<Vec<u32>> = case["codes"]
            .as_array()
            .unwrap()
            .iter()
            .map(|f| f.as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect())
            .collect();
        let equal = got == want;
        if !equal {
            all_equal = false;
        }
        // First differing frame/codebook.
        let mut diff_desc = String::new();
        if !equal {
            for i in 0..got.len().min(want.len()) {
                if got[i] != want[i] {
                    for k in 0..16 {
                        if got[i][k] != want[i][k] {
                            diff_desc = format!("frame {i} codebook {k}: rust {} ref {}", got[i][k], want[i][k]);
                            break;
                        }
                    }
                    break;
                }
            }
            if diff_desc.is_empty() {
                diff_desc = format!("length rust {} ref {}", got.len(), want.len());
            }
        }
        // Decode Rust codes through the streaming codec.
        let mut dec = model.codec_stream();
        let mut codes_kt: Vec<i32> = Vec::with_capacity(16 * got.len());
        for k in 0..16 {
            for f in &got {
                codes_kt.push(f[k] as i32);
            }
        }
        let mut samples = dec.push(&codes_kt, got.len()).unwrap_or_default();
        if let Ok(t) = dec.finish() {
            samples.extend(t);
        }
        if let Some(out) = &out_wavs {
            let wav = fllm_audio::wav::encode_wav(&samples, 24_000, fllm_audio::wav::PcmFormat::I16);
            std::fs::write(format!("{out}/{name}.wav"), wav).unwrap();
        }
        // Sample diff vs reference wav (same codes -> same samples expected).
        let mut sdiff = String::from("n/a");
        if let Some(rd) = &ref_wavs_dir {
            let p = format!("{rd}/{name}.wav");
            if let Ok(bytes) = std::fs::read(&p) {
                if let Ok(w) = fllm_audio::wav::decode_wav(&bytes) {
                    let n = samples.len().min(w.samples.len());
                    let mut mx = 0.0f32;
                    let mut sum = 0.0f64;
                    for i in 0..n {
                        let d = (samples[i] - w.samples[i]).abs();
                        if d > mx {
                            mx = d;
                        }
                        sum += d as f64;
                    }
                    worst_sample = worst_sample.max(mx);
                    sdiff = format!("max {mx:.6} mean {:.6} n={n}", sum / n.max(1) as f64);
                }
            }
        }
        println!(
            "{name}: equal={equal} rust_frames={} ref_frames={} first={t_first:.2}s wall={wall:.2}s samples_diff[{sdiff}] {diff_desc}",
            got.len(),
            want.len()
        );
    }
    println!("ALL_EQUAL={all_equal} worst_sample_max={worst_sample}");
}
