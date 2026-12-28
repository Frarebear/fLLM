//! A1: a layer split with speculative verification must give the bits of
//! single-token decoding. The leader enters the `BatchInvariant` guard for a
//! verify pass; the worker threads never see it, so their stages run the prompt
//! kernels and the logits drift. These tests drive verify-shaped batches (one
//! sequence, several rows at consecutive lengths) through the real parallel
//! forward pass and compare against one-row-at-a-time decoding, bit for bit.
use super::config::ParallelConfig;
use super::ctx::ParCtx;
use super::fixture::{scratch_path, TinySpec};
use super::group::worker_loop;
use crate::comm::local::{run_ranks, LocalComm};
use crate::model::GgufModel;
use crate::rust_decoder::RustDecoder;
use crate::cpu_kernels::BatchInvariant;
use std::sync::Arc;

fn load_case(name: &str) -> (GgufModel, std::path::PathBuf) {
    let recipe = TinySpec::named(name).unwrap();
    let path = scratch_path(name);
    recipe.write(&path).unwrap();
    let model = GgufModel::load(path.to_str().unwrap(), 64, 2, 1).unwrap();
    (model, path)
}

/// Logits of rows `ids` at `lengths` (one sequence, block table 0..stride) on a
/// `pp`-stage split. `invariant` enters the guard on the leader thread only,
/// exactly like the runtime does for a verify pass.
fn batch_logits(model: &GgufModel, pp: usize, ids: &[i64], lengths: &[i64], invariant: bool) -> Vec<f32> {
    let cfg = Arc::new(ParallelConfig { tp: 1, pp, ..Default::default() });
    let world = LocalComm::world(pp);
    let results = run_ranks(&world, |rank, comm| {
        let model = model.duplicate()?;
        let ctx = Arc::new(ParCtx::new_host(cfg.clone(), rank, comm)?);
        let decoder = RustDecoder::load_sharded(&model, "cpu", ctx.clone())?;
        if rank != 0 {
            worker_loop(&decoder, &ctx);
            return Ok(None);
        }
        let _guard = invariant.then(BatchInvariant::enter);
        let stride = model.table_stride();
        let mut key = vec![0u16; model.key_buffer_len()?];
        let mut value = vec![0u16; model.value_buffer_len()?];
        let table: Vec<i64> = (0..stride).map(|b| b as i64).collect();
        let rows: Vec<usize> = (0..ids.len()).collect();
        let out = decoder.forward(ids, lengths, &table.repeat(ids.len()), &mut key, &mut value, &rows, false)?;
        Ok(Some(out))
    })
    .unwrap();
    results.into_iter().next().flatten().expect("leader logits")
}

/// The same rows decoded one at a time on a single decoder (the invariant target).
fn single_row_logits(model: &GgufModel, ids: &[i64], lengths: &[i64]) -> Vec<f32> {
    let decoder = RustDecoder::load(model, "cpu").unwrap();
    let stride = model.table_stride();
    let mut key = vec![0u16; model.key_buffer_len().unwrap()];
    let mut value = vec![0u16; model.value_buffer_len().unwrap()];
    let table: Vec<i64> = (0..stride).map(|b| b as i64).collect();
    let mut out = Vec::new();
    for (id, len) in ids.iter().zip(lengths) {
        let row = decoder.forward(std::slice::from_ref(id), std::slice::from_ref(len), &table, &mut key, &mut value, &[0], false).unwrap();
        out.extend_from_slice(&row);
    }
    out
}

#[test]
fn verify_batch_on_a_layer_split_gives_single_row_bits() {
    for case in ["llama-q4k", "qwen3-q8"] {
        let (model, path) = load_case(case);
        let vocab = model.vocab_size() as i64;
        // prompt of 6, then a verify batch: base token + 3 draft rows at lengths 7..10
        let prompt: Vec<i64> = (1..=6).map(|i| (3 + 7 * i) % vocab).collect();
        let base = prompt[5];
        let ids: Vec<i64> = std::iter::once(base).chain((0..3).map(|k| (11 + 13 * k) % vocab)).collect();
        // full batch: prompt rows (lengths 1..6) + verify rows (7..10), logit rows = verify rows
        let all_ids: Vec<i64> = prompt.iter().chain(ids.iter()).copied().collect();
        let all_lens: Vec<i64> = (1..=10).collect();
        let want = single_row_logits(&model, &all_ids, &all_lens);
        let vocab_usize = vocab as usize;
        for pp in [2usize, 3] {
            let got_full = batch_logits(&model, pp, &all_ids, &all_lens, true);
            // compare the verify rows (last 4) bit for bit, counting differing entries
            let offset = 6 * vocab_usize;
            let differing = got_full[offset..].iter().zip(&want[offset..]).filter(|(a, b)| a != b).count();
            assert_eq!(
                differing, 0,
                "{case} pp={pp}: {differing} verify-row logits on a layer split differ from single-row decoding"
            );
        }
        let _ = std::fs::remove_file(&path);
    }
}
