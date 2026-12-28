//! Permanent tiny-fixture checks for the recurrent families (rwkv6, rwkv7, recurrent_gemma,
//! xlstm, zamba2, zaya, rwkv6qwen2). Each fixture in `testdata/<arch>_tiny/` holds the tiny checkpoint folder
//! exactly as users load it (`ckpt/config.json` + `ckpt/model.safetensors` + tokenizer), plus
//! `ref.json` with the full-vocabulary logits recorded from the reference implementation
//! (transformers for recurrent_gemma/xlstm/zamba2/zaya; `scripts/rwkv_reference.py`, the
//! transcription of the authors' time-mix code, for rwkv6/rwkv7 — transformers has no RWKV-6/7
//! class and the authors' package was verified against real files separately). The test converts
//! the folder with this program's converter into a scratch GGUF (the direct-load path), loads it,
//! and requires batch and token-by-token decoding to stay within 1e-4 by token id.
//! Rule-1 checks against llama.cpp's own files live in `tests/llama_cpp_fixtures.rs`
//! (`tests/fixtures/llama-cpp/`).
//! Regenerate with the work-folder copies of `scripts/hf_golden.py` / `scripts/rwkv_reference.py`;
//! the generator shapes are documented in `docs/model-coverage.md`.
use fllm_checkpoint::{convert_checkpoint, ConvertOptions, OutputDType};
use fllm_engine::kv_format::KvFormat;
use fllm_engine::rust_decoder::RustDecoder;
use fllm_engine::GgufModel;
use serde_json::Value;
use std::path::PathBuf;

fn fixture(arch: &str) -> (Vec<i64>, Vec<usize>, Vec<Vec<f32>>, usize) {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("testdata").join(format!("{arch}_tiny"));
    let refv: Value = serde_json::from_slice(&std::fs::read(dir.join("ref.json")).unwrap()).unwrap();
    let ids: Vec<i64> = refv["ids"].as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect();
    let lens: Vec<usize> = refv["prompt_lens"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
    let vocab = refv["vocab"].as_u64().unwrap() as usize;
    let rows = lens.iter().map(|n| {
        refv["rows"][n.to_string()].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect::<Vec<f32>>()
    }).collect();
    (ids, lens, rows, vocab)
}

fn check(arch: &str) {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("testdata").join(format!("{arch}_tiny"));
    let ckpt = dir.join("ckpt");
    assert!(ckpt.join("model.safetensors").is_file(), "missing checkpoint {}", ckpt.display());
    let (ids, lens, rows, vocab) = fixture(arch);
    // Direct-load path: convert the checkpoint folder (as `serve --model <folder>` does), then load.
    let scratch = std::env::temp_dir().join(format!("fllm-recurrent-{arch}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&scratch);
    std::fs::create_dir_all(&scratch).unwrap();
    let file = scratch.join("model.gguf");
    convert_checkpoint(&ckpt, &file, ConvertOptions { output_dtype: OutputDType::F32, overwrite: false, spec_head: None })
        .unwrap_or_else(|e| panic!("{arch}: direct conversion of {} failed: {e}", ckpt.display()));
    let mut model = GgufModel::load(file.to_str().unwrap(), 256, 1, 2).unwrap();
    let _ = std::fs::remove_dir_all(&scratch);
    model.set_kv_formats(KvFormat::F32, KvFormat::F32);
    assert_eq!(model.vocab_size(), vocab, "{arch}: fixture vocab");
    let dec = RustDecoder::load(&model, "cpu").unwrap();
    let table = (0..model.table_stride()).map(|n| n as i64).collect::<Vec<_>>();
    for (want, &n) in rows.iter().zip(&lens) {
        assert_eq!(want.len(), vocab, "{arch}/{n}: recorded row is not full-vocab");
        for step in [false, true] {
            let mut key = vec![0u16; model.key_buffer_len().unwrap()];
            let mut value = vec![0u16; model.value_buffer_len().unwrap()];
            let slice = &ids[..n];
            let got = if !step {
                let rows_idx: Vec<usize> = (0..n).collect();
                let lengths: Vec<i64> = (1..=n as i64).collect();
                let logits = dec.forward(slice, &lengths, &table.repeat(n), &mut key, &mut value, &rows_idx, false).unwrap();
                logits[(n - 1) * vocab..n * vocab].to_vec()
            } else {
                let mut out = Vec::new();
                for (i, id) in slice.iter().enumerate() {
                    out = dec.forward(&[*id], &[i as i64 + 1], &table, &mut key, &mut value, &[0], false).unwrap();
                }
                out
            };
            let diff = got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(diff <= 1e-4, "{arch} prompt {n} ({}): differs by {diff:.6}", if step { "token by token" } else { "prompt pass" });
        }
    }
}

#[test]
fn rwkv6_tiny_matches_reference() { check("rwkv6"); }

#[test]
fn rwkv7_tiny_matches_reference() { check("rwkv7"); }

#[test]
fn recurrent_gemma_tiny_matches_reference() { check("recurrent_gemma"); }

#[test]
fn xlstm_tiny_matches_reference() { check("xlstm"); }

#[test]
fn zamba2_tiny_matches_reference() { check("zamba2"); }

#[test]
fn zaya_tiny_matches_reference() { check("zaya"); }

#[test]
fn rwkv6qwen2_tiny_matches_reference() { check("rwkv6qwen2"); }
