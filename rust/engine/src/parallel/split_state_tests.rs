//! A recurrent model on a layer split with speculative verification must not
//! hang and must not diverge — with recurrent layers in *every* stage, and with
//! recurrent layers only on a later stage (deciding from the leader's own layers
//! misses those). The drive mirrors the runtime: group snapshot before the verify
//! pass, group restore + replay (all stages) after a rejection.
use super::config::ParallelConfig;
use super::ctx::ParCtx;
use super::group::worker_loop;
use crate::comm::local::{run_ranks, LocalComm};
use crate::model::GgufModel;
use crate::rust_decoder::RustDecoder;
use crate::cpu_kernels::BatchInvariant;
use crate::tiny_models::{build_gguf, scratch, Arch, Encoding};
use std::sync::Arc;
use std::time::Duration;

fn load_arch(label: &str, arch: Arch) -> (GgufModel, std::path::PathBuf) {
    let gguf = build_gguf(&scratch(label), arch, Encoding::F32, 0x1234_5678_9abc_def1);
    let model = GgufModel::load(gguf.to_str().unwrap(), 64, 2, 1).unwrap();
    (model, gguf)
}

fn argmax(row: &[f32]) -> i64 {
    let mut best = 0;
    for (i, v) in row.iter().enumerate() {
        if *v > row[best] {
            best = i;
        }
    }
    best as i64
}

/// One sequence: prefill 6, then `steps` verify windows of 3 drafts scripted from
/// the plain continuation (corrupted per window). Runs on a `pp`-stage split in a
/// spawned thread with a watchdog: a hang is a test failure, not a stuck suite.
fn drive_with_timeout(model: &GgufModel, pp: usize, steps: usize, plain: &[i64]) -> Result<Vec<i64>, String> {
    let model = model.duplicate().unwrap();
    let plain = plain.to_vec();
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(drive_inner(&model, pp, steps, &plain));
    });
    rx.recv_timeout(Duration::from_secs(60)).map_err(|_| "drive hung (watchdog)".to_owned())?
}

fn drive_inner(model: &GgufModel, pp: usize, steps: usize, plain: &[i64]) -> Result<Vec<i64>, String> {
    let cfg = Arc::new(ParallelConfig { tp: 1, pp, ..Default::default() });
    let world = LocalComm::world(pp);
    let vocab = model.vocab_size();
    let results = run_ranks(&world, |rank, comm| {
        let model = model.duplicate()?;
        let ctx = Arc::new(ParCtx::new_host(cfg.clone(), rank, comm)?);
        let decoder = RustDecoder::load_sharded(&model, "cpu", ctx.clone())?;
        if rank != 0 {
            worker_loop(&decoder, &ctx);
            return Ok(None);
        }
        let stride = model.table_stride();
        let mut key = vec![0u16; model.key_buffer_len()?];
        let mut value = vec![0u16; model.value_buffer_len()?];
        let table: Vec<i64> = (0..stride).map(|b| b as i64).collect();
        let prompt: Vec<i64> = (0..6).map(|i| (3 + 7 * i as i64) % vocab as i64).collect();
        let out = decoder.forward(&prompt, &(1..=6).collect::<Vec<i64>>(), &table.repeat(6), &mut key, &mut value, &[5], false)?;
        let mut emitted: Vec<i64> = vec![argmax(&out[..vocab])];
        let mut position = 6usize;
        for w in 0..steps {
            let start = 1 + 4 * w;
            let mut drafts: Vec<i64> = plain.iter().skip(start).take(3).copied().collect();
            if w % 2 == 0 {
                if let Some(mid) = drafts.get_mut(1) {
                    *mid = (*mid + 11) % vocab as i64;
                }
            }
            let base = *emitted.last().unwrap();
            // group snapshot before the verify pass (every rank, A2)
            let snap = decoder.snapshot_verify_group(0)?;
            let base_position = position;
            let mut ids = vec![base];
            ids.extend_from_slice(&drafts);
            let lens: Vec<i64> = (0..ids.len()).map(|k| (base_position + 1 + k) as i64).collect();
            let rows: Vec<usize> = (0..ids.len()).collect();
            let _guard = BatchInvariant::enter();
            let logits = decoder.forward(&ids, &lens, &table.repeat(ids.len()), &mut key, &mut value, &rows, false)?;
            drop(_guard);
            let mut accepted = 0usize;
            let mut next_token = base;
            for i in 0..=drafts.len() {
                let target = argmax(&logits[i * vocab..(i + 1) * vocab]);
                next_token = target;
                if i < drafts.len() && drafts[i] == target {
                    accepted += 1;
                } else {
                    break;
                }
            }
            if accepted < drafts.len() {
                decoder.restore_verify_group(0, snap.as_ref())?;
                let mut rids = vec![base];
                rids.extend_from_slice(&drafts[..accepted]);
                let rlens: Vec<i64> = (0..rids.len()).map(|k| (base_position + 1 + k) as i64).collect();
                let _guard = BatchInvariant::enter();
                let _ = decoder.forward(&rids, &rlens, &table.repeat(rids.len()), &mut key, &mut value, &[], false)?;
                drop(_guard);
            }
            decoder.release_verify_group(0, snap);
            emitted.extend_from_slice(&drafts[..accepted]);
            emitted.push(next_token);
            position += 1 + accepted;
        }
        Ok(Some(emitted))
    })?;
    results.into_iter().next().flatten().ok_or_else(|| "leader returned nothing".to_owned())
}

/// Plain greedy continuation on one decoder (the reference both drives compare to).
fn plain_reference(model: &GgufModel) -> Vec<i64> {
    let decoder = RustDecoder::load(model, "cpu").unwrap();
    let stride = model.table_stride();
    let mut key = vec![0u16; model.key_buffer_len().unwrap()];
    let mut value = vec![0u16; model.value_buffer_len().unwrap()];
    let table: Vec<i64> = (0..stride).map(|b| b as i64).collect();
    let vocab = model.vocab_size();
    let prompt: Vec<i64> = (0..6).map(|i| (3 + 7 * i as i64) % vocab as i64).collect();
    let out = decoder.forward(&prompt, &(1..=6).collect::<Vec<i64>>(), &table.repeat(6), &mut key, &mut value, &[5], false).unwrap();
    let mut toks = vec![argmax(&out[..vocab])];
    for len in 7..7 + 24 {
        let last = *toks.last().unwrap();
        let row = decoder.forward(std::slice::from_ref(&last), &[len as i64], &table, &mut key, &mut value, &[0], false).unwrap();
        toks.push(argmax(&row[..vocab]));
    }
    toks
}

#[test]
fn recurrent_every_stage_verify_windows_match_plain_without_hanging() {
    let (model, path) = load_arch("split-rwkv7", Arch::Rwkv7);
    assert!(model.is_stateful(), "fixture must be recurrent");
    let reference = plain_reference(&model);
    assert!(reference.windows(2).any(|w| w[0] != w[1]), "constant output proves little: {reference:?}");
    for pp in [2usize, 3] {
        let got = drive_with_timeout(&model, pp, 6, &reference).unwrap_or_else(|e| panic!("pp={pp} failed: {e}"));
        assert_eq!(&got[..], &reference[..got.len()], "pp={pp}: recurrent verify windows diverged");
    }
    let _ = std::fs::remove_file(&path);
}

/// Recurrent layers only on the first stage: Qwen35 fixture (layer 0 gated
/// DeltaNet = recurrent, layer 1 full attention).
/// pp=2 puts the recurrent layer on stage 0 only; pp=3 cannot split 2 layers.
#[test]
fn hybrid_recurrent_on_first_stage_only_matches_plain() {
    let (model, path) = load_arch("split-qwen35", Arch::Qwen35);
    assert!(model.is_stateful(), "fixture must be recurrent");
    let reference = plain_reference(&model);
    assert!(reference.windows(2).any(|w| w[0] != w[1]), "constant output proves little: {reference:?}");
    let got = drive_with_timeout(&model, 2, 6, &reference).unwrap_or_else(|e| panic!("pp=2 failed: {e}"));
    assert_eq!(&got[..], &reference[..got.len()], "pp=2: hybrid verify windows diverged");
    let _ = std::fs::remove_file(&path);
}

/// The other way: the reversed hybrid has its recurrent (DeltaNet) layer only
/// on stage 1. The leader's stage has no recurrent layer, so a leader-local
/// decision would snapshot nothing and leave stage 1 ahead after a rejection.
#[test]
fn hybrid_recurrent_only_on_later_stage_matches_plain() {
    let (model, path) = load_arch("split-qwen35rev", Arch::Qwen35Rev);
    assert!(model.is_stateful(), "fixture must be recurrent");
    // stage 0 (layer 0, full attention) alone must report no recurrent state
    let reference = plain_reference(&model);
    assert!(reference.windows(2).any(|w| w[0] != w[1]), "constant output proves little: {reference:?}");
    let got = drive_with_timeout(&model, 2, 6, &reference).unwrap_or_else(|e| panic!("pp=2 failed: {e}"));
    assert_eq!(&got[..], &reference[..got.len()], "pp=2: later-stage recurrent verify windows diverged");
    let _ = std::fs::remove_file(&path);
}

/// A sequence cancelled after its group snapshot was taken releases the held
/// snapshots on every rank; the next snapshot/restore cycle on the same first
/// block then works (no stale held copy, no error, correct text afterwards).
#[test]
fn cancel_releases_held_snapshots_on_every_rank() {
    let (model, path) = load_arch("split-cancel", Arch::Rwkv7);
    let reference = plain_reference(&model);
    assert!(reference.windows(2).any(|w| w[0] != w[1]));
    let model2 = model.duplicate().unwrap();
    let result = std::thread::scope(|scope| {
        let handle = scope.spawn(|| {
            let cfg = Arc::new(ParallelConfig { tp: 1, pp: 2, ..Default::default() });
            let world = LocalComm::world(2);
            run_ranks(&world, |rank, comm| {
                let model = model2.duplicate()?;
                let ctx = Arc::new(ParCtx::new_host(cfg.clone(), rank, comm)?);
                let decoder = RustDecoder::load_sharded(&model, "cpu", ctx.clone())?;
                if rank != 0 {
                    worker_loop(&decoder, &ctx);
                    return Ok(None);
                }
                let stride = model.table_stride();
                let mut key = vec![0u16; model.key_buffer_len()?];
                let mut value = vec![0u16; model.value_buffer_len()?];
                let table: Vec<i64> = (0..stride).map(|b| b as i64).collect();
                let prompt: Vec<i64> = vec![3, 10, 17, 24, 31, 38];
                let out = decoder.forward(&prompt, &[1, 2, 3, 4, 5, 6], &table.repeat(6), &mut key, &mut value, &[5], false)?;
                let _ = out;
                // snapshot, then "cancel": release on every rank without a verdict
                let snap = decoder.snapshot_verify_group(0)?;
                decoder.release_verify_group(0, snap);
                decoder.release_sequence_state_group(0);
                Ok(Some(()))
            })
        });
        handle.join().unwrap()
    });
    result.unwrap_or_else(|e| panic!("cancel drive failed: {e}"));
    // and a full verify drive on the same split still matches plain afterwards
    let got = drive_with_timeout(&model, 2, 6, &reference).unwrap_or_else(|e| panic!("post-cancel drive failed: {e}"));
    assert_eq!(&got[..], &reference[..got.len()]);
    let _ = std::fs::remove_file(&path);
}

/// An aborted group fails the leader's step with a comm error instead of
/// hanging — the runtime marks the group dead from exactly this error shape and
/// the server then stops (see `InferenceRuntime::group_dead`).
#[test]
fn aborted_group_fails_the_step_instead_of_hanging() {
    let (model, path) = load_arch("split-abort", Arch::Rwkv7);
    let model2 = model.duplicate().unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let cfg = Arc::new(ParallelConfig { tp: 1, pp: 2, ..Default::default() });
        let world = LocalComm::world(2);
        let result = run_ranks(&world, |rank, comm| {
            let model = model2.duplicate()?;
            let ctx = Arc::new(ParCtx::new_host(cfg.clone(), rank, comm)?);
            let decoder = RustDecoder::load_sharded(&model, "cpu", ctx.clone())?;
            if rank != 0 {
                worker_loop(&decoder, &ctx);
                return Ok(None);
            }
            // kill the group, then step: must error, not hang
            ctx.control.abort();
            let stride = model.table_stride();
            let mut key = vec![0u16; model.key_buffer_len()?];
            let mut value = vec![0u16; model.value_buffer_len()?];
            let table: Vec<i64> = (0..stride).map(|b| b as i64).collect();
            let ids = vec![3i64, 10, 17];
            let out = decoder.forward(&ids, &[1, 2, 3], &table.repeat(3), &mut key, &mut value, &[2], false);
            match out {
                Err(e) => {
                    assert!(e.contains("[comm]") || e.contains("aborted") || e.contains("another rank"), "step error is not a comm error: {e}");
                    Ok(Some(()))
                }
                Ok(_) => Err("step on an aborted group succeeded".into()),
            }
        });
        let _ = tx.send(result.map(|_| ()));
    });
    let res = rx.recv_timeout(Duration::from_secs(60)).expect("aborted step hung (watchdog)");
    res.unwrap_or_else(|e| panic!("abort drive failed: {e}"));
    let _ = std::fs::remove_file(&path);
}

/// An idle worker must not die at the step deadline: with a 300 ms receive
/// timeout, a first step that comes 900 ms late still runs (the wait for the
/// *next* message is unbounded; the deadline applies inside a step only).
#[test]
fn idle_worker_waits_past_the_step_deadline() {
    let (model, path) = load_arch("split-idle", Arch::Qwen3);
    let model2 = model.duplicate().unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let cfg = Arc::new(ParallelConfig { tp: 1, pp: 2, ..Default::default() });
        let world = LocalComm::world_with_timeout(2, Duration::from_millis(300));
        let result = run_ranks(&world, |rank, comm| {
            let model = model2.duplicate()?;
            let ctx = Arc::new(ParCtx::new_host(cfg.clone(), rank, comm)?);
            let decoder = RustDecoder::load_sharded(&model, "cpu", ctx.clone())?;
            if rank != 0 {
                worker_loop(&decoder, &ctx);
                return Ok(None);
            }
            std::thread::sleep(Duration::from_millis(900));
            let stride = model.table_stride();
            let mut key = vec![0u16; model.key_buffer_len()?];
            let mut value = vec![0u16; model.value_buffer_len()?];
            let table: Vec<i64> = (0..stride).map(|b| b as i64).collect();
            let out = decoder.forward(&[3], &[1], &table, &mut key, &mut value, &[0], false)?;
            assert_eq!(out.len(), model.vocab_size());
            Ok(Some(()))
        });
        let _ = tx.send(result.map(|_| ()));
    });
    let res = rx.recv_timeout(Duration::from_secs(60)).expect("idle drive hung (watchdog)");
    res.unwrap_or_else(|e| panic!("idle drive failed: {e}"));
    let _ = std::fs::remove_file(&path);
}

/// A leader step that fails with an error of its own (here: a token id outside
/// the embedding table, after the step was broadcast) must abort the group:
/// the leader's forward errors at once and the workers end instead of waiting
/// for the next step's activations.
#[test]
fn leader_step_failure_aborts_the_group() {
    let (model, path) = load_arch("split-leaderfail", Arch::Qwen3);
    let model2 = model.duplicate().unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let cfg = Arc::new(ParallelConfig { tp: 1, pp: 2, ..Default::default() });
        let world = LocalComm::world(2);
        let result = run_ranks(&world, |rank, comm| {
            let model = model2.duplicate()?;
            let ctx = Arc::new(ParCtx::new_host(cfg.clone(), rank, comm)?);
            let decoder = RustDecoder::load_sharded(&model, "cpu", ctx.clone())?;
            if rank != 0 {
                worker_loop(&decoder, &ctx);
                return Ok(None);
            }
            let stride = model.table_stride();
            let mut key = vec![0u16; model.key_buffer_len()?];
            let mut value = vec![0u16; model.value_buffer_len()?];
            let table: Vec<i64> = (0..stride).map(|b| b as i64).collect();
            // one good step, then a step whose token id is out of range on the leader
            let good = decoder.forward(&[3], &[1], &table, &mut key, &mut value, &[0], false);
            assert!(good.is_ok(), "good step failed: {:?}", good.err());
            let vocab = model.vocab_size() as i64;
            let bad = decoder.forward(&[vocab + 5], &[2], &table, &mut key, &mut value, &[0], false);
            let err = bad.expect_err("out-of-range token must fail");
            assert!(!err.contains("[comm]"), "leader's own error must not look like a comm error: {err}");
            assert!(ctx.control.aborted(), "leader error after broadcast must abort the group");
            Ok(Some(()))
        });
        let _ = tx.send(result.map(|_| ()));
    });
    let res = rx.recv_timeout(Duration::from_secs(60)).expect("leader failure hung (watchdog)");
    res.unwrap_or_else(|e| panic!("leader-fail drive failed: {e}"));
    let _ = std::fs::remove_file(&path);
}
