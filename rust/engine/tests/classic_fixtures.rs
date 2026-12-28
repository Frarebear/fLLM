//! Permanent check: the classic families (gpt_neo, gptj, opt including the
//! projected/post-norm shape, mpt, persimmon, diffllama, mosaic_gpt and the
//! original 1bitLLM BitNet checkpoints) load directly from their
//! safetensors checkpoint directories and reproduce the recorded reference
//! logits by token id, in the prompt pass and token by token.
//!
//! Fixtures live in `testdata/classic/<family>/` (config.json,
//! model.safetensors, tokenizer files, golden.json with the recorded
//! last-row logits for prompt lengths 1, 2, 4, 12 and 40; below 400 KB
//! each). The shapes are the released ones scaled down: GPT-Neo with
//! alternating global/local layers (window 4), GPT-J with partial
//! rotary (8 of 12), six-head MPT/MosaicGPT, grouped-query MPT
//! (kv_n_heads 3) from the authors' code, random norm weights and
//! biases, one gelu and one post-norm OPT. Regenerate with
//! `scripts/hf_golden.py classic <outdir> --authors <authors-dir>`
//! (scripts/make_classic_fixtures.py).
//! Every family is held to 1e-4 in both passes.

use fllm_engine::kv_format::KvFormat;
use fllm_engine::rust_decoder::RustDecoder;
use fllm_engine::GgufModel;
use serde_json::Value;
use std::path::PathBuf;

fn classic_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("testdata/classic")
}

fn last_row(model: &GgufModel, ids: &[i64], step: bool) -> Vec<f32> {
    let dec = RustDecoder::load(model, "cpu").unwrap();
    let table = (0..model.table_stride()).map(|n| n as i64).collect::<Vec<_>>();
    let mut key = vec![0u16; model.key_buffer_len().unwrap()];
    let mut value = vec![0u16; model.value_buffer_len().unwrap()];
    let vocab = model.vocab_size();
    if !step {
        let rows = (0..ids.len()).collect::<Vec<_>>();
        let lengths = (1..=ids.len()).map(|n| n as i64).collect::<Vec<_>>();
        let logits = dec
            .forward(ids, &lengths, &table.repeat(ids.len()), &mut key, &mut value, &rows, false)
            .unwrap();
        return logits[(ids.len() - 1) * vocab..ids.len() * vocab].to_vec();
    }
    let mut out = Vec::new();
    for (n, id) in ids.iter().enumerate() {
        let lengths = [n as i64 + 1];
        out = dec
            .forward(&[*id], &lengths, &table, &mut key, &mut value, &[0usize], false)
            .unwrap();
    }
    out
}

#[test]
fn classic_fixtures_match_recorded_logits() {
    let root = classic_dir();
    let mut families: Vec<PathBuf> = std::fs::read_dir(&root)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_dir())
        .collect();
    families.sort();
    assert!(!families.is_empty(), "no classic fixtures in {}", root.display());
    for dir in families {
        let name = dir.file_name().unwrap().to_string_lossy().into_owned();
        let golden: Value = serde_json::from_slice(&std::fs::read(dir.join("golden.json")).unwrap()).unwrap();
        let limit = 1e-4;
        let mut model = GgufModel::load(dir.to_str().unwrap(), 256, 1, 2)
            .unwrap_or_else(|e| panic!("{name}: direct load failed: {e}"));
        model.set_kv_formats(KvFormat::F32, KvFormat::F32);
        for (case_name, case) in golden["cases"].as_object().unwrap() {
            let ids: Vec<i64> = case["ids"].as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect();
            let want: Vec<f32> = case["logits"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
            assert_eq!(want.len(), model.vocab_size(), "{name}/{case_name}: recorded row is not full-vocab");
            for step in [false, true] {
                let got = last_row(&model, &ids, step);
                let (diff, token) = got
                    .iter()
                    .zip(&want)
                    .enumerate()
                    .fold((0.0f32, 0usize), |(best, bi), (i, (x, y))| {
                        let d = (x - y).abs();
                        if d > best { (d, i) } else { (best, bi) }
                    });
                assert!(
                    diff <= limit,
                    "{name}/{case_name} ({}): differs from recorded reference by {diff:.6} at token {token}",
                    if step { "token by token" } else { "prompt pass" }
                );
            }
        }
    }
}
