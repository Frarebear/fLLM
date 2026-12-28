//! What one rank of a parallel run knows: its place in the tensor / pipeline grid, its communicators, and the step descriptor that
//! rank 0 broadcasts to the others.
use super::config::ParallelConfig;
use crate::comm::Communicator;
use std::ops::Range;
use std::sync::{Arc, Mutex};

/// Errors of the collectives carry this prefix, so that a worker can tell a broken group from a rejected request.
pub const COMM_ERROR: &str = "[comm] ";

/// Wire protocol of a parallel group (step descriptors, state operations, hand-offs).
/// Ranks of different builds refuse each other at start-up with one sentence instead
/// of desynchronising mid-run: the per-pass choices of protocol 2 (batch-invariant
/// kernels, row settings) are mandatory, and plain kernels on one stage *are* the
/// fault they carry, so there is no safe fallback for a mixed group.
pub const PROTOCOL: u32 = 2;

/// What a group decided about its stages at start-up (exchanged once, see
/// `ParCtx::exchange_start`): the leader must decide recurrent-state handling for
/// the group, not for its own stage.
#[derive(Clone, Copy, Debug, Default)]
pub struct GroupCaps {
    /// Some stage holds recurrent layers.
    pub any_recurrent: bool,
    /// Every stage can leave per-token step checkpoints at once.
    pub all_checkpoints: bool,
    /// Some stage holds RWKV-7 layers (their layer-0 values travel with the hand-off).
    pub any_rwkv7: bool,
}

/// Turns a host-memory group into the communicator that carries tensors.
pub type DataPlane<'a> = &'a dyn Fn(&Arc<dyn Communicator>) -> Result<Arc<dyn Communicator>, String>;

pub struct ParCtx {
    pub cfg: Arc<ParallelConfig>,
    /// World rank.
    pub rank: usize,
    pub stage: usize,
    pub tp_rank: usize,
    /// Group of the `tp` ranks of this stage; this rank's index in it is `tp_rank`.
    pub tp: Arc<dyn Communicator>,
    /// Group of the ranks with the same `tp_rank` in every stage; this rank's index in it is `stage`.
    pub pp: Arc<dyn Communicator>,
    /// All ranks: step descriptors, logits on their way to rank 0, shutdown.
    pub control: Arc<dyn Communicator>,
    /// Device buffers are split with the GPU alignment rules (Marlin tiles).
    pub gpu: bool,
    /// Rank 0 only: the threads of the other local ranks, joined when the group ends.
    workers: Mutex<Vec<std::thread::JoinHandle<()>>>,
    /// Decided at start-up by `exchange_start`; `None` before it ran (a single-device decoder never sets it).
    caps: Mutex<Option<GroupCaps>>,
}

impl ParCtx {
    /// Collective over the world: every rank builds its context at the same time. `data_plane` turns a host-memory group into the
    /// communicator that carries tensors (the same group for host-only runs).
    pub fn new(
        cfg: Arc<ParallelConfig>,
        rank: usize,
        control: Arc<dyn Communicator>,
        gpu: bool,
        data_plane: DataPlane<'_>,
    ) -> Result<Self, String> {
        let stage = cfg.stage_of(rank);
        let tp_rank = cfg.tp_rank_of(rank);
        // everybody takes part in both splits, in the same order
        let tp_host = control.split(stage, tp_rank)?;
        let pp_host = control.split(tp_rank, stage)?;
        let tp = if cfg.tp > 1 { data_plane(&tp_host)? } else { tp_host };
        let pp = if cfg.pp > 1 { data_plane(&pp_host)? } else { pp_host };
        Ok(Self { cfg, rank, stage, tp_rank, tp, pp, control, gpu, workers: Mutex::new(Vec::new()), caps: Mutex::new(None) })
    }

    /// Host-memory groups only (the CPU simulation).
    pub fn new_host(cfg: Arc<ParallelConfig>, rank: usize, control: Arc<dyn Communicator>) -> Result<Self, String> {
        Self::new(cfg, rank, control, false, &|group| Ok(group.clone()))
    }

    /// Exchange protocol and stage capabilities once at start-up (called by every
    /// rank after its decoder loaded): ranks of different builds refuse each other
    /// here with one sentence, and the group decisions (any recurrent stage, all
    /// stages checkpoint-capable, RWKV-7 anywhere) land in `caps`.
    pub fn exchange_start(&self, local_recurrent: bool, local_checkpoints: bool, local_rwkv7: bool) -> Result<GroupCaps, String> {
        let world = self.control.size();
        let mut send = vec![0.0f32; 4];
        send[0] = PROTOCOL as f32;
        send[1] = f32::from(local_recurrent);
        send[2] = f32::from(local_checkpoints);
        send[3] = f32::from(local_rwkv7);
        let mut all = vec![0.0f32; 4 * world];
        // wait without the step deadline: a rank may still be loading a big model
        // (ended only by abort/disconnect, like an idle worker between steps)
        self.control.all_gather_wait(&send, &mut all).map_err(|e| e.to_string())?;
        for r in 0..world {
            let v = all[r * 4] as u32;
            if v != PROTOCOL {
                return Err(format!(
                    "parallel ranks run different builds (rank {r} speaks protocol {v}, this rank speaks protocol {PROTOCOL}): start every rank from the same binary"
                ));
            }
        }
        let caps = GroupCaps {
            any_recurrent: (0..world).any(|r| all[r * 4 + 1] != 0.0),
            all_checkpoints: (0..world).all(|r| all[r * 4 + 2] != 0.0),
            any_rwkv7: (0..world).any(|r| all[r * 4 + 3] != 0.0),
        };
        *self.caps.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(caps);
        Ok(caps)
    }

    /// The group decisions of `exchange_start` (`None` before it ran).
    pub fn caps(&self) -> Option<GroupCaps> {
        *self.caps.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    pub fn attach_workers(&self, handles: Vec<std::thread::JoinHandle<()>>) {
        self.workers.lock().unwrap_or_else(std::sync::PoisonError::into_inner).extend(handles);
    }

    pub fn tp_size(&self) -> usize {
        self.cfg.tp
    }
    pub fn pp_size(&self) -> usize {
        self.cfg.pp
    }
    pub fn is_leader(&self) -> bool {
        self.rank == 0
    }
    pub fn is_first_stage(&self) -> bool {
        self.stage == 0
    }
    pub fn is_last_stage(&self) -> bool {
        self.stage + 1 == self.cfg.pp
    }
    /// The rank that holds the logits of a step (last stage, first tensor rank).
    pub fn output_rank(&self) -> usize {
        (self.cfg.pp - 1) * self.cfg.tp
    }
    pub fn layer_range(&self, layers: usize) -> Range<usize> {
        self.cfg.stage_layers(layers, self.stage)
    }

    /// Whether the device forward pass may reduce through the group's device-pointer collectives. On by default for communicators that have
    /// them (NCCL / RCCL, the peer-to-peer reducer); `FLLM_HOST_ALLREDUCE=1` forces the old path through host memory.
    pub fn device_collectives_enabled(&self) -> bool {
        self.gpu && self.tp.device().is_some() && !matches!(std::env::var("FLLM_HOST_ALLREDUCE").ok().as_deref().map(str::trim), Some("1" | "on" | "true" | "yes"))
    }

    /// Sum of the partial results of the tensor-parallel group, in place; a no-op for a group of one.
    pub fn tp_reduce(&self, data: &mut [f32]) -> Result<(), String> {
        if self.cfg.tp > 1 {
            self.tp.all_reduce(data)
        } else {
            Ok(())
        }
    }

    /// Experts `start..end` of `total` held by tensor rank `rank` under expert parallelism: contiguous, the first ranks take the remainder.
    pub fn expert_range(total: usize, tp: usize, rank: usize) -> Range<usize> {
        let base = total / tp;
        let extra = total % tp;
        let start = rank * base + rank.min(extra);
        start..start + base + usize::from(rank < extra)
    }
}

impl Drop for ParCtx {
    fn drop(&mut self) {
        if self.rank != 0 {
            return;
        }
        // end of the group: tell the workers, wake any that is stuck, wait for them
        let mut stop = StepDesc::encode_stop();
        let _ = self.control.broadcast_bytes(&mut stop, 0);
        let handles = std::mem::take(&mut *self.workers.lock().unwrap_or_else(std::sync::PoisonError::into_inner));
        if !handles.is_empty() {
            self.control.abort();
            for handle in handles {
                let _ = handle.join();
            }
        }
    }
}

/// DeepStack features of one pass: per level, (row, values) pairs.
pub type DeepstackLevels = Vec<Vec<(usize, Vec<f32>)>>;

/// The per-pass row settings of the leader (positions3, DeepStack, visible
/// lengths, layer tap), carried in every step descriptor.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RowSettings {
    pub positions3: Option<Vec<[u32; 3]>>,
    pub deepstack: Option<DeepstackLevels>,
    pub visible_lengths: Option<Vec<usize>>,
    pub layer_tap: Option<Vec<usize>>,
}

/// Everything a forward step needs besides the weights and the KV cache.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StepDesc {
    pub ids: Vec<i64>,
    pub lengths: Vec<i64>,
    pub tables: Vec<i64>,
    pub logit_rows: Vec<usize>,
    pub embeddings: bool,
    pub overrides: Vec<(usize, Vec<f32>)>,
    /// The leader entered a `BatchInvariant` guard for this pass (draft verification or
    /// an accepted-prefix replay): every rank must run the batch-invariant kernels, so
    /// the choice travels with the step instead of living on the leader's thread.
    pub batch_invariant: bool,
    /// Row positions3 / DeepStack / visible lengths / layer tap of this pass, when the
    /// leader set them: applied on every rank before its forward pass (the leader's
    /// per-call decoder settings reach only its own stage otherwise).
    pub row_positions3: Option<Vec<[u32; 3]>>,
    pub row_deepstack: Option<DeepstackLevels>,
    pub row_visible_lengths: Option<Vec<usize>>,
    pub layer_tap: Option<Vec<usize>>,
    // Device-sampling, greedy-id and ahead requests are leader-local by design:
    // the device steps they steer are refused with parallelism (see the audit in
    // `docs/multi-gpu.md`), so nothing about them is carried.
}

const TAG_STEP: u8 = 1;
const TAG_STOP: u8 = 0;
const TAG_SNAPSHOT: u8 = 3;
const TAG_RESTORE: u8 = 4;
const TAG_CHECKPOINTS: u8 = 5;
const TAG_RELEASE: u8 = 6;
const TAG_SNAPSHOT_STATE: u8 = 7;
const TAG_RESTORE_STATE: u8 = 8;
const TAG_RELEASE_STATE: u8 = 9;

/// A state operation every rank performs on its own decoder (A2): snapshot,
/// restore and release of one sequence's recurrent state, and its step
/// checkpoints. The state itself never travels: each rank keeps its snapshot
/// locally and the message only names the sequence (first KV block).
#[derive(Clone, Debug, PartialEq)]
pub enum StateOp {
    /// Snapshot before a verify pass (kept per rank until restore/release).
    Snapshot { first: i64 },
    /// Put the snapshot back (after a rejection). A held `None` is right only on
    /// a rank without recurrent layers; a recurrent rank with no state here errors.
    Restore { first: i64 },
    /// Release the held snapshot without restoring (accepted whole).
    Release { first: i64 },
    /// Keep per-token copies at `points` during the next pass.
    WantCheckpoints { first: i64, points: Vec<usize> },
    /// Restore the checkpoint copy at `tokens` (the accepted length). Every
    /// non-leader rank replies with one float (1.0 = copy restored); a rank
    /// without the copy aborts the group instead of keeping a wrong state.
    RestoreCheckpoint { first: i64, tokens: usize },
    /// Drop the checkpoint request of the sequence.
    ClearCheckpoints { first: i64 },
    /// Snapshot the whole sequence state (shared-prefix reads): kept per rank
    /// until `RestoreState`/`ReleaseState`; the bytes never travel.
    SnapshotState { first: i64 },
    /// Put the held sequence snapshot back on every rank.
    RestoreState { first: i64 },
    /// Release the held sequence snapshot without restoring.
    ReleaseState { first: i64 },
}

impl StateOp {
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        match self {
            StateOp::Snapshot { first } => {
                out.push(TAG_SNAPSHOT);
                out.extend_from_slice(&first.to_le_bytes());
            }
            StateOp::Restore { first } => {
                out.push(TAG_RESTORE);
                out.extend_from_slice(&first.to_le_bytes());
            }
            StateOp::Release { first } => {
                out.push(TAG_RELEASE);
                out.extend_from_slice(&first.to_le_bytes());
            }
            StateOp::WantCheckpoints { first, points } => {
                out.push(TAG_CHECKPOINTS);
                out.push(0);
                out.extend_from_slice(&first.to_le_bytes());
                out.extend_from_slice(&(points.len() as u64).to_le_bytes());
                for point in points {
                    out.extend_from_slice(&(*point as u64).to_le_bytes());
                }
            }
            StateOp::RestoreCheckpoint { first, tokens } => {
                out.push(TAG_CHECKPOINTS);
                out.push(1);
                out.extend_from_slice(&first.to_le_bytes());
                out.extend_from_slice(&(*tokens as u64).to_le_bytes());
            }
            StateOp::ClearCheckpoints { first } => {
                out.push(TAG_CHECKPOINTS);
                out.push(2);
                out.extend_from_slice(&first.to_le_bytes());
            }
            StateOp::SnapshotState { first } => {
                out.push(TAG_SNAPSHOT_STATE);
                out.extend_from_slice(&first.to_le_bytes());
            }
            StateOp::RestoreState { first } => {
                out.push(TAG_RESTORE_STATE);
                out.extend_from_slice(&first.to_le_bytes());
            }
            StateOp::ReleaseState { first } => {
                out.push(TAG_RELEASE_STATE);
                out.extend_from_slice(&first.to_le_bytes());
            }
        }
        out
    }

    pub fn decode(bytes: &[u8]) -> Result<Option<StateOp>, String> {
        let bad = || "truncated state operation".to_owned();
        match bytes.first() {
            Some(&TAG_SNAPSHOT) => {
                let raw = bytes.get(1..9).ok_or_else(bad)?;
                Ok(Some(StateOp::Snapshot { first: i64::from_le_bytes(raw.try_into().unwrap()) }))
            }
            Some(&TAG_RESTORE) => {
                let raw = bytes.get(1..9).ok_or_else(bad)?;
                Ok(Some(StateOp::Restore { first: i64::from_le_bytes(raw.try_into().unwrap()) }))
            }
            Some(&TAG_RELEASE) => {
                let raw = bytes.get(1..9).ok_or_else(bad)?;
                Ok(Some(StateOp::Release { first: i64::from_le_bytes(raw.try_into().unwrap()) }))
            }
            Some(&TAG_SNAPSHOT_STATE) => {
                let raw = bytes.get(1..9).ok_or_else(bad)?;
                Ok(Some(StateOp::SnapshotState { first: i64::from_le_bytes(raw.try_into().unwrap()) }))
            }
            Some(&TAG_RESTORE_STATE) => {
                let raw = bytes.get(1..9).ok_or_else(bad)?;
                Ok(Some(StateOp::RestoreState { first: i64::from_le_bytes(raw.try_into().unwrap()) }))
            }
            Some(&TAG_RELEASE_STATE) => {
                let raw = bytes.get(1..9).ok_or_else(bad)?;
                Ok(Some(StateOp::ReleaseState { first: i64::from_le_bytes(raw.try_into().unwrap()) }))
            }
            Some(&TAG_CHECKPOINTS) => {
                let sub = *bytes.get(1).ok_or_else(bad)?;
                let raw = bytes.get(2..10).ok_or_else(bad)?;
                let first = i64::from_le_bytes(raw.try_into().unwrap());
                Ok(Some(match sub {
                    0 => {
                        let nraw = bytes.get(10..18).ok_or_else(bad)?;
                        let n = u64::from_le_bytes(nraw.try_into().unwrap()) as usize;
                        let mut points = Vec::with_capacity(n);
                        for i in 0..n {
                            let at = 18 + i * 8;
                            let raw = bytes.get(at..at + 8).ok_or_else(bad)?;
                            points.push(u64::from_le_bytes(raw.try_into().unwrap()) as usize);
                        }
                        StateOp::WantCheckpoints { first, points }
                    }
                    1 => {
                        let raw = bytes.get(10..18).ok_or_else(bad)?;
                        StateOp::RestoreCheckpoint { first, tokens: u64::from_le_bytes(raw.try_into().unwrap()) as usize }
                    }
                    2 => StateOp::ClearCheckpoints { first },
                    other => return Err(format!("unknown checkpoint operation {other}")),
                }))
            }
            _ => Ok(None),
        }
    }
}

fn put_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn put_i64s(out: &mut Vec<u8>, values: &[i64]) {
    put_u64(out, values.len() as u64);
    for v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl Reader<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8], String> {
        let end = self.at.checked_add(n).filter(|&e| e <= self.bytes.len()).ok_or("truncated step descriptor")?;
        let slice = &self.bytes[self.at..end];
        self.at = end;
        Ok(slice)
    }
    fn u64(&mut self) -> Result<u64, String> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
    }
    fn count(&mut self, item: usize) -> Result<usize, String> {
        let n = self.u64()? as usize;
        if n.checked_mul(item).is_none_or(|bytes| bytes > self.bytes.len() - self.at) {
            return Err("corrupt step descriptor".into());
        }
        Ok(n)
    }
    fn i64s(&mut self) -> Result<Vec<i64>, String> {
        let n = self.count(8)?;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(self.u64()? as i64);
        }
        Ok(out)
    }
}

impl StepDesc {
    pub fn encode(&self) -> Vec<u8> {
        let mut out = vec![TAG_STEP, u8::from(self.embeddings)];
        put_i64s(&mut out, &self.ids);
        put_i64s(&mut out, &self.lengths);
        put_i64s(&mut out, &self.tables);
        put_u64(&mut out, self.logit_rows.len() as u64);
        for r in &self.logit_rows {
            put_u64(&mut out, *r as u64);
        }
        put_u64(&mut out, self.overrides.len() as u64);
        for (row, values) in &self.overrides {
            put_u64(&mut out, *row as u64);
            put_u64(&mut out, values.len() as u64);
            for v in values {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        //Everything after the overrides is mandatory on the wire (protocol 2): a
        //descriptor that ends here is from an older build and is refused in decode.
        //Mixed builds of a group refuse each other at start-up (see `ParCtx::new`).
        put_u64(&mut out, u64::from(self.batch_invariant));
        match &self.row_positions3 {
            Some(rows) => {
                put_u64(&mut out, 1);
                put_u64(&mut out, rows.len() as u64);
                for [a, b, c] in rows {
                    put_u64(&mut out, *a as u64);
                    put_u64(&mut out, *b as u64);
                    put_u64(&mut out, *c as u64);
                }
            }
            None => put_u64(&mut out, 0),
        }
        put_u64(&mut out, self.row_deepstack.as_ref().map_or(0, |levels| levels.len()) as u64);
        if let Some(levels) = &self.row_deepstack {
            for level in levels {
                put_u64(&mut out, level.len() as u64);
                for (row, values) in level {
                    put_u64(&mut out, *row as u64);
                    put_u64(&mut out, values.len() as u64);
                    for v in values {
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                }
            }
        }
        match &self.row_visible_lengths {
            Some(rows) => {
                put_u64(&mut out, 1);
                put_u64(&mut out, rows.len() as u64);
                for v in rows {
                    put_u64(&mut out, *v as u64);
                }
            }
            None => put_u64(&mut out, 0),
        }
        match &self.layer_tap {
            Some(layers) => {
                put_u64(&mut out, 1);
                put_u64(&mut out, layers.len() as u64);
                for v in layers {
                    put_u64(&mut out, *v as u64);
                }
            }
            None => put_u64(&mut out, 0),
        }
        out
    }

    /// The message that ends the workers' loop.
    pub fn encode_stop() -> Vec<u8> {
        vec![TAG_STOP]
    }

    /// `None` for the stop message.
    pub fn decode(bytes: &[u8]) -> Result<Option<StepDesc>, String> {
        match bytes.first() {
            Some(&TAG_STOP) | None => return Ok(None),
            Some(&TAG_STEP) => {}
            Some(other) => return Err(format!("unknown control message {other}")),
        }
        let mut r = Reader { bytes, at: 2 };
        let embeddings = bytes.get(1) == Some(&1);
        let ids = r.i64s()?;
        let lengths = r.i64s()?;
        let tables = r.i64s()?;
        let n = r.count(8)?;
        let mut logit_rows = Vec::with_capacity(n);
        for _ in 0..n {
            logit_rows.push(r.u64()? as usize);
        }
        let n = r.count(16)?;
        let mut overrides = Vec::with_capacity(n);
        for _ in 0..n {
            let row = r.u64()? as usize;
            let len = r.count(4)?;
            let raw = r.take(len * 4)?;
            overrides.push((row, raw.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()));
        }
        // mandatory tail (protocol 2): a truncated descriptor is an older build's
        let batch_invariant = r.u64().map_err(|_| "step descriptor from an older build (missing per-pass choices): ranks must run the same build".to_owned())? != 0;
        let mut row_positions3 = None;
        if r.u64()? != 0 {
            let n = r.count(24)?;
            let mut rows = Vec::with_capacity(n);
            for _ in 0..n {
                rows.push([r.u64()? as u32, r.u64()? as u32, r.u64()? as u32]);
            }
            row_positions3 = Some(rows);
        }
        let mut row_deepstack = None;
        let levels = r.u64()? as usize;
        if levels > 0 {
            let mut all = Vec::with_capacity(levels);
            for _ in 0..levels {
                let rows = r.u64()? as usize;
                let mut level = Vec::with_capacity(rows);
                for _ in 0..rows {
                    let row = r.u64()? as usize;
                    let len = r.count(4)?;
                    let raw = r.take(len * 4)?;
                    level.push((row, raw.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()));
                }
                all.push(level);
            }
            row_deepstack = Some(all);
        }
        let mut row_visible_lengths = None;
        if r.u64()? != 0 {
            let n = r.count(8)?;
            let mut rows = Vec::with_capacity(n);
            for _ in 0..n {
                rows.push(r.u64()? as usize);
            }
            row_visible_lengths = Some(rows);
        }
        let mut layer_tap = None;
        if r.u64()? != 0 {
            let n = r.count(8)?;
            let mut layers = Vec::with_capacity(n);
            for _ in 0..n {
                layers.push(r.u64()? as usize);
            }
            layer_tap = Some(layers);
        }
        Ok(Some(StepDesc {
            ids,
            lengths,
            tables,
            logit_rows,
            embeddings,
            overrides,
            batch_invariant,
            row_positions3,
            row_deepstack,
            row_visible_lengths,
            layer_tap,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn step_descriptors_round_trip() {
        let d = StepDesc {
            ids: vec![5, -1, 7],
            lengths: vec![1, 2, 3],
            tables: vec![0, 1, 2, 3, 4, 5],
            logit_rows: vec![2, 0],
            embeddings: true,
            overrides: vec![(1, vec![0.5, -0.25]), (2, vec![])],
            batch_invariant: true,
            row_positions3: Some(vec![[1, 2, 3], [4, 5, 6]]),
            row_deepstack: Some(vec![vec![(0, vec![0.5])], vec![]]),
            row_visible_lengths: Some(vec![3, 9]),
            layer_tap: Some(vec![0, 2]),
        };
        assert_eq!(StepDesc::decode(&d.encode()).unwrap(), Some(d));
        assert_eq!(StepDesc::decode(&StepDesc::encode_stop()).unwrap(), None);
        assert!(StepDesc::decode(&[9]).is_err());
        let mut bad = StepDesc::default().encode();
        bad.truncate(5);
        assert!(StepDesc::decode(&bad).is_err());
        // a descriptor that ends after the overrides is from an older build: refused,
        // never silently run with plain kernels (the fault protocol 2 exists for)
        let mut old = Vec::new();
        old.push(TAG_STEP);
        old.push(0);
        put_i64s(&mut old, &[5]);
        put_i64s(&mut old, &[1]);
        put_i64s(&mut old, &[0]);
        put_u64(&mut old, 0);
        put_u64(&mut old, 0);
        let err = StepDesc::decode(&old).unwrap_err();
        assert!(err.contains("older build"), "{err}");
    }

    /// A fake communicator that answers the start exchange with another build's
    /// protocol number: `exchange_start` must refuse with one clear sentence.
    #[test]
    fn mixed_builds_refuse_each_other_at_start() {
        use std::sync::Arc;
        struct AlienComm;
        impl crate::comm::Communicator for AlienComm {
            fn rank(&self) -> usize {
                0
            }
            fn size(&self) -> usize {
                2
            }
            fn backend(&self) -> &'static str {
                "alien"
            }
            fn all_reduce(&self, _d: &mut [f32]) -> Result<(), String> {
                Ok(())
            }
            fn all_gather(&self, _s: &[f32], recv: &mut [f32]) -> Result<(), String> {
                // rank 0 speaks our protocol, rank 1 an older one
                recv[0] = PROTOCOL as f32;
                recv[4] = 1.0;
                Ok(())
            }
            fn reduce_scatter(&self, _s: &[f32], _r: &mut [f32]) -> Result<(), String> {
                Ok(())
            }
            fn broadcast(&self, _d: &mut [f32], _root: usize) -> Result<(), String> {
                Ok(())
            }
            fn all_to_all(&self, _s: &[f32], _sc: &[usize], _r: &mut [f32], _rc: &[usize]) -> Result<(), String> {
                Ok(())
            }
            fn send(&self, _d: &[f32], _p: usize) -> Result<(), String> {
                Ok(())
            }
            fn recv(&self, _d: &mut [f32], _p: usize) -> Result<(), String> {
                Ok(())
            }
            fn barrier(&self) -> Result<(), String> {
                Ok(())
            }
            fn broadcast_bytes(&self, _d: &mut Vec<u8>, _root: usize) -> Result<(), String> {
                Ok(())
            }
            fn send_bytes(&self, _d: &[u8], _p: usize) -> Result<(), String> {
                Ok(())
            }
            fn recv_bytes(&self, _p: usize) -> Result<Vec<u8>, String> {
                Ok(Vec::new())
            }
            fn exchange_counts(&self, sc: &[usize]) -> Result<Vec<usize>, String> {
                Ok(sc.to_vec())
            }
            fn split(&self, _c: usize, _k: usize) -> Result<Arc<dyn crate::comm::Communicator>, String> {
                Ok(Arc::new(AlienComm))
            }
        }
        let cfg = Arc::new(super::super::config::ParallelConfig { tp: 1, pp: 2, ..Default::default() });
        let ctx = ParCtx {
            cfg,
            rank: 0,
            stage: 0,
            tp_rank: 0,
            tp: Arc::new(AlienComm),
            pp: Arc::new(AlienComm),
            control: Arc::new(AlienComm),
            gpu: false,
            workers: Mutex::new(Vec::new()),
            caps: Mutex::new(None),
        };
        let err = ctx.exchange_start(true, false, false).unwrap_err();
        assert!(err.contains("different builds") && err.contains("protocol 1"), "{err}");
    }

    #[test]
    fn experts_are_dealt_out_contiguously() {
        let ranges: Vec<_> = (0..3).map(|r| ParCtx::expert_range(8, 3, r)).collect();
        assert_eq!(ranges, vec![0..3, 3..6, 6..8]);
        assert_eq!(ParCtx::expert_range(64, 8, 5), 40..48);
    }
}
