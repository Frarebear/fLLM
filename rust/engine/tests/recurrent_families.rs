//! Permanent tiny-fixture checks for the recurrent families (rwkv6, rwkv7, recurrent_gemma,
//! xlstm, zamba2, zaya). Each fixture in `testdata/<arch>_tiny/` holds an F32 GGUF written by
//! this program's converter from the tiny random checkpoint of `scripts/hf_golden.py`
//! (rwkv6/rwkv7 via `scripts/rwkv_reference.py`, the others via transformers), plus `ref.json`:
//! for rwkv6/rwkv7/zaya the full-vocabulary logits recorded with the libllama probe on
//! llama.cpp's own F32 file (rule 1), for the other three the transformers golden rows
//! (rule 2). Batch and token-by-token decoding must both stay within 1e-4 by token id.
//! Regenerate with the work-folder copies of `scripts/gguf_audit.py` / the probe; the
//! generator shapes are documented in `docs/model-coverage.md`.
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
    let file = dir.join("model.gguf");
    assert!(file.is_file(), "missing fixture {}", file.display());
    let (ids, lens, rows, vocab) = fixture(arch);
    let mut model = GgufModel::load(file.to_str().unwrap(), 256, 1, 2).unwrap();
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
