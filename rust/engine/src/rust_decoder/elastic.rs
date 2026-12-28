//! Elastic VRAM in the decoder (docs/vram-elastic.md): release pool segments to keep a
//! reserve of device memory free for other programs, and take them again later, between
//! token steps, without a restart and without a changed answer.
//!
//! The pool's slots are separate device allocations, so a segment is released by freeing
//! its slots' buffers after their experts were made missing (policy and device tables
//! agree first, the bytes go second) and taken again by allocating them afresh and
//! letting adaptation fill them. `Stream::synchronize` on the resize stream orders
//! every kernel that read a to-be-freed slot before the free, and every kernel after
//! the resize reads the new tables (the resize runs between steps, on the step
//! thread, so no step can observe a half-resized pool).

use super::{DeviceModelWeights, PoolSlot, RustDecoder};
use std::sync::Arc;

/// Counters of elastic VRAM (`docs/vram-elastic.md`), kept on the decoder.
#[derive(Clone, Debug, Default)]
pub struct ElasticState {
    pub elastic: bool,
    pub backend: String,
    pub device: usize,
    pub slots_total: usize,
    pub slots_live: usize,
    pub mapped_bytes: u64,
    pub total_bytes: u64,
    pub reserve_mib: u64,
    pub resizes: u64,
    pub bytes_freed: u64,
    pub bytes_reallocated: u64,
    pub resizing: bool,
}

/// The elastic state of the loaded model, for `GET /v1/vram` and the metrics.
#[derive(Clone, Debug, PartialEq)]
pub struct ElasticStatus {
    /// Whether `--vram-elastic` is on for this model (the pool may resize at all).
    pub elastic: bool,
    /// The backend name (`CPU`, `CUDA`, ...); other backends refuse resizes with it named.
    pub backend: String,
    /// Device of the pool (the backend's `device_id`), for the `device` field of the route.
    pub device: usize,
    /// Total pool slots and mapped ones right now.
    pub slots_total: usize,
    pub slots_live: usize,
    /// Bytes the mapped segments hold (the give-back base), and the pool's full bytes.
    pub mapped_bytes: u64,
    pub total_bytes: u64,
    /// The reserve of the last successful call, in MiB (0: none asked).
    pub reserve_mib: u64,
    /// Resizes applied so far and bytes freed/reallocated across them.
    pub resizes: u64,
    pub bytes_freed: u64,
    pub bytes_reallocated: u64,
    /// Whether a resize is running right now (a second call answers 409).
    pub resizing: bool,
}

/// The result of one resize call.
#[derive(Clone, Debug)]
pub struct ElasticOutcome {
    pub status: ElasticStatus,
    /// Byte change of this call: negative frees, positive takes (0: nothing to do).
    pub delta_bytes: i64,
    /// Experts made missing by a shrink, or slots mapped again by a grow-back.
    pub slots_affected: usize,
    /// Why only part of the call applied (the slot floor, or no room for a grow-back).
    pub note: Option<String>,
}

/// Why a resize was refused, with the HTTP status of the route (`docs/vram-elastic.md`).
#[derive(Debug)]
pub struct ElasticRefused {
    pub status: u16,
    pub message: String,
}

impl ElasticRefused {
    fn new(status: u16, message: impl Into<String>) -> Self {
        Self { status, message: message.into() }
    }

    /// Build a refusal from its parts (the runtime's no-decoder arm).
    pub fn from_parts(status: u16, message: String) -> Self {
        Self { status, message }
    }
}

/// Promotions dropped from every staging place by one shrink segment.
#[derive(Default)]
struct CancelReport {
    queued: usize,
    done: usize,
    failed: usize,
}

impl CancelReport {
    fn total(&self) -> usize {
        self.queued + self.done + self.failed
    }
}

impl RustDecoder {
    /// The elastic state of the loaded model: `None` when the model has no slot pool (a
    /// dense model, or one whose experts are not slotted): there is nothing to give back.
    pub fn elastic_status(&self) -> Option<ElasticStatus> {
        let shared = self.gpu_experts()?;
        if shared.policy.lock().unwrap_or_else(|e| e.into_inner()).slot_count() == 0 {
            return None;
        }
        let backend = self.accelerator_backend();
        let mut st = self.elastic_state.lock().unwrap_or_else(|e| e.into_inner()).clone();
        st.backend = backend.as_ref().map_or_else(|| "none".to_string(), |b| b.name().to_string());
        st.device = backend.map_or(0, |b| b.device_id());
        let pool = self.expert_pool.lock().unwrap_or_else(|e| e.into_inner());
        let pool = pool.as_ref()?;
        st.elastic = pool.elastic;
        st.slots_total = pool.slot_class.len();
        if pool.segments.is_empty() || pool.segment_live.len() != pool.segments.len() {
            // No resize yet (segment_live starts empty): every segment is mapped.
            st.slots_live = st.slots_total;
            st.mapped_bytes = pool.total_bytes;
        } else {
            st.slots_live = pool
                .segments
                .iter()
                .zip(pool.segment_live.iter())
                .filter(|(_, &live)| live)
                .map(|(s, _)| s.slot_count)
                .sum();
            st.mapped_bytes = pool
                .segments
                .iter()
                .zip(pool.segment_live.iter())
                .filter(|(_, &live)| live)
                .map(|(seg, _)| seg.bytes)
                .sum();
        }
        st.total_bytes = pool.total_bytes;
        Some(ElasticStatus {
            elastic: st.elastic,
            backend: st.backend.clone(),
            device: st.device,
            slots_total: st.slots_total,
            slots_live: st.slots_live,
            mapped_bytes: st.mapped_bytes,
            total_bytes: st.total_bytes,
            reserve_mib: st.reserve_mib,
            resizes: st.resizes,
            bytes_freed: st.bytes_freed,
            bytes_reallocated: st.bytes_reallocated,
            resizing: st.resizing,
        })
    }

    /// Take the pool to the size that keeps `target_free_bytes` of device memory free:
    /// shrink (release the coldest segments above the slot floor) or grow back (map
    /// released segments again within the model's own backend's free figure). Runs
    /// between steps on the step thread (the worker loop calls it).
    ///
    /// The free figure is asked from the backend this decoder runs on
    /// (`Backend::free_device_bytes`), at the moment of the resize — never from the
    /// device inventory: the inventory numbers every backend's devices in one list
    /// with the CPU host row at index 0, while a backend's `device_id` is the ordinal
    /// inside that backend (`cuda:0 -> 0`), so the two numberings coincide only by
    /// accident and an inventory row would size a grow-back from host RAM. A backend
    /// answering 0 (unknown) refuses a grow-back by name (a shrink needs no figure:
    /// it frees the reserve of mapped bytes). `reserve_mib` is recorded for the status
    /// field only; the byte math is exact from the two figures.
    pub fn resize_expert_slots(&self, target_free_bytes: u64, reserve_mib: u64) -> Result<ElasticOutcome, ElasticRefused> {
        let started = std::time::Instant::now();
        let Some(shared) = self.gpu_experts() else {
            return Err(ElasticRefused::new(400, "this model has no hot-expert slot pool, so there is no VRAM to give back"));
        };
        if shared.policy.lock().unwrap_or_else(|e| e.into_inner()).slot_count() == 0 {
            return Err(ElasticRefused::new(400, "this model has no hot-expert slot pool, so there is no VRAM to give back"));
        }
        // A helper pool is a second expert cache on a second device with no
        // segments: a resize here would free primary memory behind the reserve
        // while the helper stays mapped. Serve refuses the combination at
        // start; this guard covers the programmatic path (docs/multi-gpu.md).
        if self.helper_attached() {
            return Err(ElasticRefused::new(
                400,
                "elastic VRAM cannot resize while an expert helper is attached: the helper pool on the second device has no segments and would stay mapped behind the reserve (start the server with --vram-elastic or with --moe-expert-helper, not both)",
            ));
        }
        let Some(backend) = self.accelerator_backend() else {
            return Err(ElasticRefused::new(400, "elastic VRAM needs a device backend (this model runs on the host)"));
        };
        if !matches!(backend.name(), "CPU" | "CUDA") {
            return Err(ElasticRefused::new(
                400,
                format!("elastic VRAM is not supported on the {} backend (segments are released on CUDA and on the CPU stand-in; every other backend keeps its allocations)", backend.name()),
            ));
        }
        {
            let mut st = self.elastic_state.lock().unwrap_or_else(|e| e.into_inner());
            if st.resizing {
                return Err(ElasticRefused::new(409, "a VRAM resize is already running"));
            }
            st.resizing = true;
        }
        let result = self.resize_inner(&shared, &backend, target_free_bytes);
        {
            let mut st = self.elastic_state.lock().unwrap_or_else(|e| e.into_inner());
            st.resizing = false;
            if let Ok(outcome) = &result {
                st.reserve_mib = reserve_mib;
                st.resizes += 1;
                if outcome.delta_bytes < 0 {
                    st.bytes_freed += (-outcome.delta_bytes) as u64;
                } else {
                    st.bytes_reallocated += outcome.delta_bytes as u64;
                }
            }
        }
        match result {
            Ok(mut outcome) => {
                if let Some(status) = self.elastic_status() {
                    outcome.status = status;
                }
                outcome.status.reserve_mib = reserve_mib;
                tracing::info!(
                    "elastic VRAM: reserve {} MiB -> delta {} bytes, {} slots live of {} ({:.1} ms){}",
                    reserve_mib,
                    outcome.delta_bytes,
                    outcome.status.slots_live,
                    outcome.status.slots_total,
                    started.elapsed().as_secs_f64() * 1000.0,
                    outcome.note.as_ref().map_or(String::new(), |n| format!(" ({n})"))
                );
                Ok(outcome)
            }
            Err(e) => Err(e),
        }
    }

    fn resize_inner(&self, shared: &Arc<crate::gpu_expert_cache::Shared>, backend: &Arc<dyn crate::backend::Backend>, target_free_bytes: u64) -> Result<ElasticOutcome, ElasticRefused> {
        let weights = self.backend_weights.clone().ok_or_else(|| ElasticRefused::new(400, "elastic VRAM: the device weights are not built"))?;
        let (segments, live, live_slots, _mapped_bytes) = {
            let pool = self.expert_pool.lock().unwrap_or_else(|e| e.into_inner());
            let pool = pool.as_ref().ok_or_else(|| ElasticRefused::new(400, "elastic VRAM: the expert pool is not built"))?;
            if !pool.elastic {
                return Err(ElasticRefused::new(400, "elastic VRAM is off: start the server with --vram-elastic to give VRAM back at runtime"));
            }
            let live: Vec<bool> = if pool.segment_live.len() == pool.segments.len() {
                pool.segment_live.clone()
            } else {
                vec![true; pool.segments.len()]
            };
            let live_slots: usize = pool.segments.iter().zip(live.iter()).filter(|(_, &on)| on).map(|(s, _)| s.slot_count).sum();
            let mapped_bytes: u64 = pool.segments.iter().zip(live.iter()).filter(|(_, &on)| on).map(|(seg, _)| seg.bytes).sum();
            (pool.segments.clone(), live, live_slots, mapped_bytes)
        };
        let total_slots = shared.policy.lock().unwrap_or_else(|e| e.into_inner()).slot_count();
        let floor = crate::gpu_expert_cache::floor_slots(total_slots);
        // The free figure of the model's own device, asked now (see
        // `resize_expert_slots`): it sizes both directions. Free memory after the
        // call would be `free_now + freed`; keeping `target_free_bytes` free needs
        // `target - free_now` mapped bytes freed (at least the target itself when
        // the figure is unknown, 0).
        let free_now = backend.free_device_bytes();
        let need_free = target_free_bytes.saturating_sub(free_now);
        if need_free > 0 {
            return self.resize_shrink(shared, backend, &weights, &segments, &live, live_slots, floor, need_free);
        }
        if free_now == 0 {
            // Unknown: never guess a grow-back budget from any other figure.
            return Err(ElasticRefused::new(
                400,
                format!(
                    "elastic VRAM: the {} backend cannot report the free memory of device {} (free_device_bytes is 0), so a grow-back is refused; a shrink needs no figure",
                    backend.name(),
                    backend.device_id()
                ),
            ));
        }
        let budget = free_now.saturating_sub(target_free_bytes);
        let take = crate::gpu_expert_cache::plan_grow(&segments, &live, budget);
        if take.is_empty() {
            let note = if live.iter().all(|&on| on) {
                None
            } else {
                Some("no released segment fits the free VRAM beyond the reserve".to_string())
            };
            return Ok(ElasticOutcome {
                status: self.elastic_status().unwrap(),
                delta_bytes: 0,
                slots_affected: 0,
                note,
            });
        }
        self.resize_grow(shared, backend, &segments, &take)
    }

    /// Release segments until `need_bytes` are freed (or the floor stops it): per
    /// segment, cancel its staging, make its experts missing in the policy and the
    /// device tables, synchronize, then free the buffers. A segment lands wholly or
    /// not at all; the note names what the floor (or a failed rewrite) kept back.
    #[allow(clippy::too_many_arguments)]
    fn resize_shrink(
        &self,
        shared: &Arc<crate::gpu_expert_cache::Shared>,
        backend: &Arc<dyn crate::backend::Backend>,
        weights: &Arc<DeviceModelWeights>,
        segments: &[crate::gpu_expert_cache::Segment],
        live: &[bool],
        live_slots: usize,
        floor: usize,
        need_bytes: u64,
    ) -> Result<ElasticOutcome, ElasticRefused> {
        let counts = {
            let policy = shared.policy.lock().unwrap_or_else(|e| e.into_inner());
            policy.segment_counts(segments)
        };
        let release = crate::gpu_expert_cache::plan_shrink(segments, live, &counts, live_slots, floor, need_bytes);
        if release.is_empty() {
            let note = if live_slots <= floor {
                format!("the pool keeps its floor of {floor} slots; nothing more can be given back")
            } else {
                "no segment can be released without going below the slot floor".to_string()
            };
            return Ok(ElasticOutcome {
                status: self.elastic_status().unwrap(),
                delta_bytes: 0,
                slots_affected: 0,
                note: Some(note),
            });
        }
        let mut freed_bytes: u64 = 0;
        let mut evicted_total = 0usize;
        let mut note: Option<String> = None;
        for &idx in &release {
            let seg = segments[idx];
            let seg_slots: Vec<usize> = (seg.first_slot..seg.first_slot + seg.slot_count).collect();
            let cancelled = self.cancel_promotions_for_slots(&seg_slots);
            if cancelled.total() > 0 {
                tracing::info!(
                    "elastic VRAM: cancelled {} staged promotion(s) of the released segment (slots {}..{})",
                    cancelled.total(),
                    seg.first_slot,
                    seg.first_slot + seg.slot_count
                );
            }
            let (evicted, evicted_slots): (Vec<crate::gpu_expert_cache::ExpertKey>, Vec<usize>) = {
                let mut policy = shared.policy.lock().unwrap_or_else(|e| e.into_inner());
                let evicted: Vec<crate::gpu_expert_cache::ExpertKey> = seg_slots.iter().filter_map(|&s| policy.resident(s)).collect();
                let evicted_slots: Vec<usize> = seg_slots.clone();
                policy.release_slots(&evicted_slots);
                (evicted, evicted_slots)
            };
            let _ = evicted_slots;
            let entries: Vec<(usize, usize, bool)> = evicted
                .iter()
                .filter_map(|k| shared.layer_of_pos.get(k.layer).map(|&layer| (layer, k.expert, false)))
                .collect();
            if let Err(error) = self.rewrite_pool_tables(weights, &entries, seg.first_slot, None) {
                // The buffers never went away. Roll the segment back: re-admit its experts
                // to their own slots in the policy, refresh the layers' views, and rewrite
                // the entries present again. The segment stays live throughout.
                self.rollback_released_segment(shared, weights, &seg_slots, &evicted);
                if note.is_none() {
                    note = Some(format!("segment {} kept: {}", idx, error));
                }
                continue;
            }
            // No kernel may still read these buffers when they are freed: the device
            // synchronization orders every queued kernel of this device before the
            // free (a stream-only sync would miss the graph and second-stream work).
            // A failed synchronization leaves the segment exactly as the failed table
            // rewrite above does: the buffers never went away, so roll the segment back
            // (experts re-admitted, tables rewritten present) and keep it live.
            if let Err(error) = backend.synchronize_device() {
                let message = format!("elastic VRAM: cannot synchronize the device before freeing segment {idx}: {error}");
                self.rollback_released_segment(shared, weights, &seg_slots, &evicted);
                if note.is_none() {
                    note = Some(format!("segment {idx} kept: {message}"));
                }
                continue;
            }
            freed_bytes += self.free_segment_slots(backend, &seg_slots);
            evicted_total += evicted.len();
            {
                let mut pool = self.expert_pool.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(pool) = pool.as_mut() {
                    if pool.segment_live.len() != pool.segments.len() {
                        pool.segment_live = vec![true; pool.segments.len()];
                    }
                    pool.segment_live[idx] = false;
                }
            }
            let mut touched: Vec<usize> = evicted.iter().filter_map(|k| shared.layer_of_pos.get(k.layer).copied()).collect();
            touched.sort_unstable();
            touched.dedup();
            for layer in touched {
                self.refresh_layer_slot_of(weights, layer);
            }
        }
        // A kept segment (failed table rewrite or failed synchronization) is named first:
        // it, not the floor, is why the call gave back less than asked.
        let final_note = match (note, freed_bytes < need_bytes) {
            (Some(kept), true) => Some(format!("{kept}; gave back {} MiB in all (target {} MiB)", freed_bytes >> 20, need_bytes >> 20)),
            (Some(kept), false) => Some(kept),
            (None, true) => Some(format!(
                "gave back {} MiB; the slot floor of {} keeps the rest (the reserve is not fully met)",
                freed_bytes >> 20,
                floor
            )),
            (None, false) => None,
        };
        Ok(ElasticOutcome {
            status: self.elastic_status().unwrap(),
            delta_bytes: -(freed_bytes as i64),
            slots_affected: evicted_total,
            note: final_note,
        })
    }

    /// Undo one segment's `release_slots` after its table nulling failed: put every
    /// evicted expert back into the slot it came from (the segment's own slots, in
    /// order), clear the released marks, refresh the layers' views and rewrite the
    /// entries present again. Best effort per entry; a failure is logged, and the
    /// segment's slots stay unfilled (the policy guard), which is safe.
    fn rollback_released_segment(&self, shared: &Arc<crate::gpu_expert_cache::Shared>, weights: &Arc<DeviceModelWeights>, seg_slots: &[usize], evicted: &[crate::gpu_expert_cache::ExpertKey]) {
        {
            let mut policy = shared.policy.lock().unwrap_or_else(|e| e.into_inner());
            policy.restore_slots(seg_slots, evicted);
        }
        let mut touched: Vec<usize> = evicted.iter().filter_map(|k| shared.layer_of_pos.get(k.layer).copied()).collect();
        touched.sort_unstable();
        touched.dedup();
        for layer in &touched {
            self.refresh_layer_slot_of(weights, *layer);
        }
        let entries: Vec<(usize, usize, bool)> = evicted
            .iter()
            .filter_map(|k| shared.layer_of_pos.get(k.layer).map(|&layer| (layer, k.expert, true)))
            .collect();
        if let Err(error) = self.rewrite_pool_tables(weights, &entries, seg_slots.first().copied().unwrap_or(0), None) {
            tracing::warn!("elastic VRAM: could not rewrite a kept segment's entries back ({error})");
        }
    }

    /// Map released segments again: allocate their slots' buffers afresh from the
    /// shapes recorded at install (a whole segment before any of it is marked live,
    /// so a failed allocation leaves the segment released and the pool consistent),
    /// then mark them in the policy and let adaptation fill them.
    fn resize_grow(&self, shared: &Arc<crate::gpu_expert_cache::Shared>, backend: &Arc<dyn crate::backend::Backend>, segments: &[crate::gpu_expert_cache::Segment], take: &[usize]) -> Result<ElasticOutcome, ElasticRefused> {
        let mut allocated_bytes: u64 = 0;
        let mut slots_affected = 0usize;
        let mut note: Option<String> = None;
        for &idx in take {
            let seg = segments[idx];
            let seg_slots: Vec<usize> = (seg.first_slot..seg.first_slot + seg.slot_count).collect();
            match self.allocate_segment_slots(backend, &seg_slots) {
                Ok(bytes) => {
                    allocated_bytes += bytes;
                    slots_affected += seg.slot_count;
                    {
                        let mut pool = self.expert_pool.lock().unwrap_or_else(|e| e.into_inner());
                        if let Some(pool) = pool.as_mut() {
                            if pool.segment_live.len() != pool.segments.len() {
                                pool.segment_live = vec![true; pool.segments.len()];
                            }
                            pool.segment_live[idx] = true;
                        }
                    }
                    shared.policy.lock().unwrap_or_else(|e| e.into_inner()).mark_mapped(&seg_slots);
                }
                Err(error) => {
                    if note.is_none() {
                        note = Some(format!("segment {} stays released: {}", idx, error));
                    }
                }
            }
        }
        Ok(ElasticOutcome {
            status: self.elastic_status().unwrap(),
            delta_bytes: allocated_bytes as i64,
            slots_affected,
            note,
        })
    }

    /// Drop every staged promotion naming one of `slots` as its victim/fill slot, from
    /// the staging queue, the finished list and the failed list, and cancel them in the
    /// policy. The staging thread may be mid-conversion for one of them; its result
    /// lands afterwards and `apply_staged_promotions` revalidates it against the policy
    /// and the released guard before its first byte.
    fn cancel_promotions_for_slots(&self, slots: &[usize]) -> CancelReport {
        let hit = |promo: &crate::gpu_expert_cache::Promotion| slots.contains(&promo.victim_slot);
        let mut report = CancelReport::default();
        let mut dropped: Vec<crate::gpu_expert_cache::Promotion> = Vec::new();
        {
            let mut q = self.gpu_stage.queue.lock().unwrap_or_else(|e| e.into_inner());
            let before = q.len();
            q.retain(|p| {
                if hit(p) {
                    dropped.push(*p);
                    false
                } else {
                    true
                }
            });
            report.queued = before - q.len();
        }
        self.gpu_stage.notify.notify_all();
        {
            let mut done = self.gpu_stage.done.lock().unwrap_or_else(|e| e.into_inner());
            let before = done.len();
            done.retain(|st| {
                if hit(&st.promo) {
                    dropped.push(st.promo);
                    false
                } else {
                    true
                }
            });
            report.done = before - done.len();
        }
        {
            let mut failed = self.gpu_stage.failed.lock().unwrap_or_else(|e| e.into_inner());
            let before = failed.len();
            failed.retain(|p| {
                if hit(p) {
                    dropped.push(*p);
                    false
                } else {
                    true
                }
            });
            report.failed = before - failed.len();
        }
        if !dropped.is_empty() {
            if let Some(shared) = self.gpu_experts() {
                let mut policy = shared.policy.lock().unwrap_or_else(|e| e.into_inner());
                policy.cancel_staged(&dropped);
            }
        }
        report
    }

    /// Free the gate/up/down/bias/extra buffers of the given global slots (their shapes
    /// recorded at install stay, so a grow-back reallocates the same sizes). Returns
    /// the freed weight bytes (gate+up+down).
    fn free_segment_slots(&self, backend: &Arc<dyn crate::backend::Backend>, slots: &[usize]) -> u64 {
        let mut pool = self.expert_pool.lock().unwrap_or_else(|e| e.into_inner());
        let Some(pool) = pool.as_mut() else { return 0 };
        let mut freed = 0u64;
        for &slot in slots {
            let Some((class, index)) = pool.locate(slot) else { continue };
            let Some(cell) = pool.slots.get_mut(class).and_then(|c| c.get_mut(index)) else { continue };
            freed += cell.up.size as u64 + cell.down.size as u64 + cell.gate.as_ref().map_or(0, |g| g.size as u64);
            let take = |buf: &mut Option<crate::backend::DeviceBuffer>| {
                if let Some(taken) = buf.take() {
                    if !taken.is_empty_alloc() {
                        let _ = backend.free_buffer(taken);
                    }
                }
            };
            take(&mut cell.gate);
            take(&mut cell.gate_bias);
            take(&mut cell.gate_extra);
            take(&mut cell.up_extra);
            take(&mut cell.down_extra);
            take(&mut cell.up_bias);
            take(&mut cell.down_bias);
            let up = std::mem::replace(&mut cell.up, crate::backend::DeviceBuffer::empty());
            if !up.is_empty_alloc() {
                let _ = backend.free_buffer(up);
            }
            let down = std::mem::replace(&mut cell.down, crate::backend::DeviceBuffer::empty());
            if !down.is_empty_alloc() {
                let _ = backend.free_buffer(down);
            }
        }
        freed
    }

    /// Allocate fresh buffers for the given global slots from the sizes recorded at
    /// install. The whole segment is allocated before anything is installed; on
    /// failure the partial allocations are freed again and the segment stays
    /// released. Returns the allocated weight bytes (gate+up+down).
    fn allocate_segment_slots(&self, backend: &Arc<dyn crate::backend::Backend>, slots: &[usize]) -> Result<u64, String> {
        struct Shape {
            slot: usize,
            gate: Option<usize>,
            up: usize,
            down: usize,
            gate_extra: Option<usize>,
            up_extra: Option<usize>,
            down_extra: Option<usize>,
            gate_bias: usize,
            up_bias: usize,
            down_bias: usize,
        }
        let shapes: Vec<Shape> = {
            let pool = self.expert_pool.lock().unwrap_or_else(|e| e.into_inner());
            let pool = pool.as_ref().ok_or("elastic VRAM: the expert pool is not built")?;
            let mut out = Vec::with_capacity(slots.len());
            for &slot in slots {
                let (class, index) = pool.locate(slot).ok_or_else(|| format!("elastic VRAM: pool slot {slot} out of range"))?;
                let cell = pool.slots.get(class).and_then(|c| c.get(index)).ok_or("elastic VRAM: pool slot missing")?;
                out.push(Shape {
                    slot,
                    gate: cell.gate_bytes,
                    up: cell.up_bytes,
                    down: cell.down_bytes,
                    gate_extra: cell.gate_extra_bytes,
                    up_extra: cell.up_extra_bytes,
                    down_extra: cell.down_extra_bytes,
                    gate_bias: cell.gate_rows,
                    up_bias: cell.up_rows,
                    down_bias: cell.down_rows,
                });
            }
            out
        };
        let mut made: Vec<(usize, PoolSlot)> = Vec::with_capacity(shapes.len());
        let mut bytes = 0u64;
        let alloc = |size: usize| backend.allocate_buffer(size.max(1)).map_err(|e| e.to_string());
        for shape in &shapes {
            let cell = (|| -> Result<PoolSlot, String> {
                Ok(PoolSlot {
                    gate: match shape.gate {
                        Some(sz) => Some(alloc(sz)?),
                        None => None,
                    },
                    up: alloc(shape.up)?,
                    down: alloc(shape.down)?,
                    gate_bias: if shape.gate_bias == 0 { None } else { Some(alloc(shape.gate_bias * 4)?) },
                    up_bias: if shape.up_bias == 0 { None } else { Some(alloc(shape.up_bias * 4)?) },
                    down_bias: if shape.down_bias == 0 { None } else { Some(alloc(shape.down_bias * 4)?) },
                    gate_extra: match shape.gate_extra {
                        Some(sz) => Some(alloc(sz)?),
                        None => None,
                    },
                    up_extra: match shape.up_extra {
                        Some(sz) => Some(alloc(sz)?),
                        None => None,
                    },
                    down_extra: match shape.down_extra {
                        Some(sz) => Some(alloc(sz)?),
                        None => None,
                    },
                    gate_rows: shape.gate_bias,
                    up_rows: shape.up_bias,
                    down_rows: shape.down_bias,
                    gate_bytes: shape.gate,
                    up_bytes: shape.up,
                    down_bytes: shape.down,
                    gate_extra_bytes: shape.gate_extra,
                    up_extra_bytes: shape.up_extra,
                    down_extra_bytes: shape.down_extra,
                })
            })();
            match cell {
                Ok(cell) => {
                    bytes += shape.up as u64 + shape.down as u64 + shape.gate.unwrap_or(0) as u64;
                    made.push((shape.slot, cell));
                }
                Err(error) => {
                    for (_, cell) in made {
                        for buf in [cell.gate, cell.gate_bias, cell.gate_extra, cell.up_extra, cell.down_extra, cell.up_bias, cell.down_bias].into_iter().flatten() {
                            if !buf.is_empty_alloc() {
                                let _ = backend.free_buffer(buf);
                            }
                        }
                        if !cell.up.is_empty_alloc() {
                            let _ = backend.free_buffer(cell.up);
                        }
                        if !cell.down.is_empty_alloc() {
                            let _ = backend.free_buffer(cell.down);
                        }
                    }
                    return Err(format!("elastic VRAM: allocating a released slot failed ({error}); the segment stays released"));
                }
            }
        }
        let mut pool = self.expert_pool.lock().unwrap_or_else(|e| e.into_inner());
        let Some(pool) = pool.as_mut() else { return Err("elastic VRAM: the expert pool vanished".into()) };
        for (slot, cell) in made {
            let Some((class, index)) = pool.locate(slot) else { continue };
            if let Some(dst) = pool.slots.get_mut(class).and_then(|c| c.get_mut(index)) {
                *dst = cell;
            }
        }
        Ok(bytes)
    }
}
