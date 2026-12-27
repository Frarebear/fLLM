//! Permanent check: fLLM on GGUF files written by llama.cpp's own converter must
//! reproduce llama.cpp's logits, compared by token id. The fixtures under
//! `tests/fixtures/llama-cpp/` are tiny random checkpoints converted with
//! `convert_hf_to_gguf.py --outtype f32` (scripts/gguf_audit.py regenerates the
//! comparison; the fixture generator is documented in docs/model-coverage.md),
//! one per loader layout. Expected values are llama.cpp's full-vocabulary logits
//! for two fixed prompts per fixture, recorded with the libllama probe in
//! scripts/gguf_audit.py (F32 KV cache, flash attention off); both the prompt
//! pass and token-by-token decoding must stay within 1e-4 by token id.
//! Runs on the CPU path and the CPU backend only, so CI needs no GPU and no Python.

use fllm_engine::kv_format::KvFormat;
use fllm_engine::rust_decoder::RustDecoder;
use fllm_engine::GgufModel;
use serde_json::Value;
use std::path::PathBuf;

fn fixtures() -> PathBuf {
    if let Some(dir) = std::env::var_os("FLLM_LLAMA_CPP_FIXTURES") {
        let dir = PathBuf::from(dir);
        if dir.join("llama-logits.json").is_file() {
            return dir;
        }
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/llama-cpp")
}

fn max_id_diff(a: &[f32], b: &[f32]) -> (f32, usize) {
    assert_eq!(a.len(), b.len(), "logit row length mismatch");
    let mut best = (0.0f32, 0usize);
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        let d = (x - y).abs();
        if d > best.0 {
            best = (d, i);
        }
    }
    best
}

fn last_row_logits(model: &GgufModel, ids: &[i64], step: bool) -> Vec<f32> {
    let dec = RustDecoder::load(model, "cpu").unwrap();
    let table = (0..model.table_stride())
        .map(|n| n as i64)
        .collect::<Vec<_>>();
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
    // token by token: the KV-cache path the prompt pass does not take
    let mut out = Vec::new();
    for (n, id) in ids.iter().enumerate() {
        let lengths = [n as i64 + 1];
        let rows = [0usize];
        out = dec
            .forward(&[*id], &lengths, &table, &mut key, &mut value, &rows, false)
            .unwrap();
    }
    out
}

#[test]
fn llama_cpp_files_match_llama_cpp_logits() {
    let dir = fixtures();
    let record: Value =
        serde_json::from_slice(&std::fs::read(dir.join("llama-logits.json")).unwrap()).unwrap();
    let cases = record.as_object().unwrap();
    assert!(!cases.is_empty(), "no llama.cpp fixtures recorded");
    for (layout, prompts) in cases {
        let file = dir.join(format!("{layout}-f32.gguf"));
        assert!(file.is_file(), "missing fixture {}", file.display());
        let mut model = GgufModel::load(file.to_str().unwrap(), 256, 1, 2).unwrap();
        model.set_kv_formats(KvFormat::F32, KvFormat::F32);
        let vocab = model.vocab_size();
        for (name, case) in prompts.as_object().unwrap() {
            let ids: Vec<i64> = case["ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_i64().unwrap())
                .collect();
            let want: Vec<f32> = case["logits"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap() as f32)
                .collect();
            assert_eq!(want.len(), vocab, "{layout}/{name}: recorded row is not full-vocab");
            for step in [false, true] {
                let got = last_row_logits(&model, &ids, step);
                let (diff, token) = max_id_diff(&got, &want);
                assert!(
                    diff <= 1e-4,
                    "{layout}/{name} ({}): fLLM differs from llama.cpp on its own file by {diff:.6} at token {token}; \
                     if llama.cpp changed its graph, re-record with scripts/gguf_audit.py",
                    if step { "token by token" } else { "prompt pass" }
                );
            }
            let got = last_row_logits(&model, &ids, false);
            let greedy: Vec<i64> = case["greedy"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_i64().unwrap())
                .collect();
            let argmax = got
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
                .map(|(i, _)| i as i64)
                .unwrap();
            assert_eq!(argmax, greedy[0], "{layout}/{name}: first greedy token differs from llama.cpp");
        }
    }
}
