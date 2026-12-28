//! The expert helper on the decoder (docs/multi-gpu.md, "expert helper"): the second
//! slot pool on the helper backend, uploaded per device through that backend's own
//! host conversion, and the concurrent helper batch of one slotted layer. A child
//! module of `rust_decoder` beside `hot_experts` (the primary pool); the pure split
//! and gate live in `parallel/helper.rs`, the joint residency table in
//! `gpu_expert_cache::Policy`.
//!
//! Execution contract (the same in decode and in prompt pieces, for a batch of
//! requests and for speculation and verification passes, which are ordinary
//! `forward` calls): the primary, helper and processor parts of one layer run at
//! the same time on their own threads/streams and are added in a fixed order
//! (primary, helper, processor), so the result never depends on who finishes
//! first. The shared expert is added exactly once, by the processor part (the
//! helper and primary grouped parts run without it in the split branches).
//!
//! Failure contract: any helper error (a failed transfer, compute or upload, a
//! disappeared device) falls the batch back to the processor part computed from
//! the same host hidden states, counted in the helper counters; the layer then
//! either continues correctly or ends with the processor-side error, never with
//! wrong text and never with leaked slots (helper buffers live in the helper
//! scratch pool and are recycled on every exit; helper promotions that fail
//! mid-upload empty their slot in the policy, exactly like the primary ones).

use super::*;

/// One size class of a slot pool (built by the installer of either pool).
#[derive(Clone, Copy)]
pub(super) struct ExpertPoolClass {
    pub gate: Option<usize>,
    pub up: usize,
    pub down: usize,
    pub gate_extra: Option<usize>,
    pub up_extra: Option<usize>,
    pub down_extra: Option<usize>,
    pub gate_bias_rows: usize,
    pub up_bias_rows: usize,
    pub down_bias_rows: usize,
    pub has_gate: bool,
    pub kinds: [crate::backend::QuantType; 3],
}

/// The plan of a pool construction (classes, per-layer class indices,
/// per-class slot counts, per-class kinds, and the flat slot order).
type PoolClassPlan = (Vec<ExpertPoolClass>, Vec<usize>, Vec<usize>, Vec<[u32; 3]>, Vec<usize>);

/// One cloned helper-pool cell for a running batch (buffer handles; the pool
/// lock is released before any compute).
pub(super) type HelperInstall = (Option<HelperTables>, HelperOptTables, HelperOptTables, bool, [crate::backend::QuantType; 3], usize);

pub(super) type HelperOptTables = (Option<crate::backend::DeviceBuffer>, Option<crate::backend::DeviceBuffer>, Option<crate::backend::DeviceBuffer>);

type HelperCell = (
    crate::backend::DeviceBuffer,
    crate::backend::DeviceBuffer,
    Option<crate::backend::DeviceBuffer>,
    Option<crate::backend::DeviceBuffer>,
    Option<crate::backend::DeviceBuffer>,
    Option<crate::backend::DeviceBuffer>,
    Option<crate::backend::DeviceBuffer>,
    Option<crate::backend::DeviceBuffer>,
    Option<crate::backend::DeviceBuffer>,
);
/// The helper pointer tables of one layer (gate, up, down).
type HelperTables = (Option<crate::backend::DeviceBuffer>, crate::backend::DeviceBuffer, crate::backend::DeviceBuffer);

impl RustDecoder {
    /// Size classes of one pool over `occupants` (the policy residents of that
    /// pool, slot order), converted through `backend`'s host conversion: the
    /// sizes and device kinds are that backend's (the two devices may store the
    /// same file format differently, and each converts for itself). Returns the
    /// classes, the class and index of every slot, the file-kind profile of every
    /// slot, and the count of slots of every class.
    pub(super) fn pool_classes(
        &self,
        backend: &Arc<dyn crate::backend::Backend>,
        occupants: &[Option<crate::gpu_expert_cache::ExpertKey>],
        eligible: &[usize],
    ) -> Result<PoolClassPlan, String> {
        struct ClassShape {
            total: u64,
            gate: Option<usize>,
            up: usize,
            down: usize,
            gate_extra: Option<usize>,
            up_extra: Option<usize>,
            down_extra: Option<usize>,
            gate_bias_rows: usize,
            up_bias_rows: usize,
            down_bias_rows: usize,
            has_gate: bool,
            kinds: [crate::backend::QuantType; 3],
        }
        let mut classes: Vec<ClassShape> = Vec::new();
        let mut slot_class: Vec<usize> = vec![0; occupants.len()];
        let mut slot_index: Vec<usize> = vec![0; occupants.len()];
        let mut next_index: Vec<usize> = Vec::new();
        let mut conv_cache: std::collections::HashMap<(crate::backend::QuantType, usize, usize), Option<crate::backend::ExpertDevicePart>> = std::collections::HashMap::new();
        let convert = |cache: &mut std::collections::HashMap<(crate::backend::QuantType, usize, usize), Option<crate::backend::ExpertDevicePart>>, l: &Linear| -> Option<crate::backend::ExpertDevicePart> {
            let (file_kind, bytes) = l.packed_weights()?;
            let key = (crate::backend::QuantType::from_gguf_type_id(file_kind), l.rows, l.cols);
            if let Some(hit) = cache.get(&key) {
                return hit.clone();
            }
            let got = backend.expert_device_part("pool-size", bytes, key.0, l.rows, l.cols, l.bias.as_deref(), l.scale, l.input_scale).ok();
            cache.insert(key, got.clone());
            got
        };
        type ExpertSizes = (u64, Option<usize>, usize, usize, Option<usize>, Option<usize>, Option<usize>, usize, usize, usize);
        let shape_of = |cache: &mut std::collections::HashMap<(crate::backend::QuantType, usize, usize), Option<crate::backend::ExpertDevicePart>>, e: &Expert| -> ExpertSizes {
            let packed = |cache: &mut std::collections::HashMap<(crate::backend::QuantType, usize, usize), Option<crate::backend::ExpertDevicePart>>, l: &Linear| -> (usize, Option<usize>) {
                let kind = crate::backend::QuantType::from_gguf_type_id(l.packed_weights().map_or(0, |(k, _)| k));
                match convert(cache, l) {
                    Some((_, bytes, extra)) => (bytes.len(), extra.map(|x| x.len())),
                    None => ((backend.device_weight_bytes(kind, l.rows, l.cols) as usize).max(l.packed_weights().map_or((l.weight.data.len() as u64) * 4, |(_, b)| b.len() as u64) as usize), None),
                }
            };
            let g = e.gate.as_ref().map(|l| packed(cache, l));
            let (u, ue) = packed(cache, &e.up);
            let (d, de) = packed(cache, &e.down);
            let gb = e.gate.as_ref().and_then(|gate| gate.bias.as_ref()).map_or(0, |b| b.len());
            let ub = e.up.bias.as_ref().map_or(0, |b| b.len());
            let db = e.down.bias.as_ref().map_or(0, |b| b.len());
            (
                g.as_ref().map_or(0, |(s, _)| *s) as u64 + u as u64 + d as u64,
                g.as_ref().map(|(s, _)| *s),
                u,
                d,
                g.as_ref().and_then(|(_, x)| *x),
                ue,
                de,
                gb,
                ub,
                db,
            )
        };
        let mut slot_file_profiles: Vec<[u32; 3]> = vec![[0; 3]; occupants.len()];
        for (global, occupant) in occupants.iter().enumerate() {
            let (li, ei) = match occupant {
                Some(k) => {
                    let Some(&layer_idx) = eligible.get(k.layer) else { continue };
                    (layer_idx, k.expert)
                }
                None => (eligible.first().copied().unwrap_or(0), 0),
            };
            let Some(m) = (match &self.layers[li].ffn {
                Ffn::Moe(m) => Some(m.as_ref()),
                _ => None,
            }) else { continue };
            let Some(e) = m.experts.get(ei) else { continue };
            let (total_b, g, u, d, ge, ue, de, gb, ub, db) = shape_of(&mut conv_cache, e);
            let kinds_of = |cache: &mut std::collections::HashMap<(crate::backend::QuantType, usize, usize), Option<crate::backend::ExpertDevicePart>>, l: &Linear| -> crate::backend::QuantType {
                match l.packed_weights() {
                    Some(_) => convert(cache, l).map(|(device_type, _, _)| device_type).unwrap_or_else(|| crate::backend::QuantType::from_gguf_type_id(l.packed_weights().map_or(0, |(k, _)| k))),
                    None => crate::backend::QuantType::F32,
                }
            };
            let kinds = [kinds_of(&mut conv_cache, e.gate.as_ref().unwrap_or(&e.up)), kinds_of(&mut conv_cache, &e.up), kinds_of(&mut conv_cache, &e.down)];
            let file_kind_of = |l: &Linear| l.packed_weights().map_or(0, |(k, _)| k);
            slot_file_profiles[global] = [file_kind_of(e.gate.as_ref().unwrap_or(&e.up)), file_kind_of(&e.up), file_kind_of(&e.down)];
            let class = match classes.iter().position(|c| c.total == total_b && c.gate == g && c.up == u && c.down == d && c.kinds == kinds) {
                Some(c) => c,
                None => {
                    classes.push(ClassShape { total: total_b, gate: g, up: u, down: d, gate_extra: ge, up_extra: ue, down_extra: de, gate_bias_rows: gb, up_bias_rows: ub, down_bias_rows: db, has_gate: g.is_some(), kinds });
                    next_index.push(0);
                    classes.len() - 1
                }
            };
            slot_class[global] = class;
            slot_index[global] = next_index[class];
            next_index[class] += 1;
        }
        let out_classes: Vec<ExpertPoolClass> = classes
            .iter()
            .map(|c| ExpertPoolClass {
                gate: c.gate,
                up: c.up,
                down: c.down,
                gate_extra: c.gate_extra,
                up_extra: c.up_extra,
                down_extra: c.down_extra,
                gate_bias_rows: c.gate_bias_rows,
                up_bias_rows: c.up_bias_rows,
                down_bias_rows: c.down_bias_rows,
                has_gate: c.has_gate,
                kinds: c.kinds,
            })
            .collect();
        Ok((out_classes, slot_class, slot_index, slot_file_profiles, next_index))
    }

    /// Allocate the slots of `classes` (counts from `next_index`) on `backend`,
    /// with the slot maps `pool_classes` returned. Nothing is allocated again
    /// while tokens run: a promotion uploads into these existing buffers.
    pub(super) fn allocate_pool(backend: &Arc<dyn crate::backend::Backend>, classes: &[ExpertPoolClass], counts: &[usize], slot_class: Vec<usize>, slot_index: Vec<usize>) -> Result<ExpertPool, String> {
        let mut class_slots: Vec<Vec<PoolSlot>> = Vec::with_capacity(classes.len());
        let mut class_bytes: Vec<u64> = Vec::with_capacity(classes.len());
        for (class, shape) in classes.iter().enumerate() {
            let count = counts.get(class).copied().unwrap_or(0);
            let mut slots = Vec::with_capacity(count);
            for _ in 0..count {
                let gate = match (shape.has_gate, shape.gate) {
                    (true, Some(sz)) => Some(backend.allocate_buffer(sz.max(1)).map_err(|e| e.to_string())?),
                    _ => None,
                };
                let up = backend.allocate_buffer(shape.up.max(1)).map_err(|e| e.to_string())?;
                let down = backend.allocate_buffer(shape.down.max(1)).map_err(|e| e.to_string())?;
                let alloc_bias = |rows: usize| -> Result<Option<crate::backend::DeviceBuffer>, String> {
                    if rows == 0 {
                        Ok(None)
                    } else {
                        Ok(Some(backend.allocate_buffer(rows * 4).map_err(|e| e.to_string())?))
                    }
                };
                let alloc_extra = |size: Option<usize>| -> Result<Option<crate::backend::DeviceBuffer>, String> {
                    match size {
                        None => Ok(None),
                        Some(sz) => Ok(Some(backend.allocate_buffer(sz.max(1)).map_err(|e| e.to_string())?)),
                    }
                };
                slots.push(PoolSlot {
                    gate,
                    up,
                    down,
                    gate_bias: alloc_bias(shape.gate_bias_rows)?,
                    up_bias: alloc_bias(shape.up_bias_rows)?,
                    down_bias: alloc_bias(shape.down_bias_rows)?,
                    gate_extra: alloc_extra(shape.gate_extra)?,
                    up_extra: alloc_extra(shape.up_extra)?,
                    down_extra: alloc_extra(shape.down_extra)?,
                    gate_rows: shape.gate_bias_rows,
                    up_rows: shape.up_bias_rows,
                    down_rows: shape.down_bias_rows,
                    gate_bytes: shape.gate,
                    up_bytes: shape.up,
                    down_bytes: shape.down,
                    gate_extra_bytes: shape.gate_extra,
                    up_extra_bytes: shape.up_extra,
                    down_extra_bytes: shape.down_extra,
                });
            }
            let bytes = (shape.gate.unwrap_or(0) + shape.up + shape.down) as u64;
            class_bytes.push(bytes);
            class_slots.push(slots);
        }
        let total_bytes: u64 = class_bytes.iter().zip(counts.iter()).map(|(b, &n)| b * n as u64).sum();
        Ok(ExpertPool {
            // The helper pool never resizes: elastic VRAM covers the primary pool
            // only, and serve refuses the combination (see serve.rs), so this pool
            // carries no segments and is never elastic. The recorded byte sizes
            // above still let a future helper-side resize reuse this builder.
            segments: Vec::new(),
            segment_live: Vec::new(),
            elastic: false,
            slots: class_slots,
            slot_class,
            slot_index,
            class_bytes,
            total_bytes,
            class_kinds: classes.iter().map(|c| c.kinds).collect(),
        })
    }
}

impl RustDecoder {
    /// Whether this layer can run on the helper backend at all: the same shape
    /// rules as the primary slot path (`moe_slots_ok`), plus the helper backend
    /// must implement the slot operations (`moe_slot_ops_supported`) and serve
    /// the layer's device MoE operations. A layer the helper cannot serve stays
    /// on the primary and the processor; the refusal is logged once at load.
    pub(super) fn helper_layer_ok(&self, moe: &Moe, layer_idx: usize) -> bool {
        let Some(backend) = self.helper_backend.as_ref() else { return false };
        if !backend.moe_slot_ops_supported() {
            return false;
        }
        if !self.moe_slots_ok(moe, layer_idx) {
            return false;
        }
        // The helper conversion must accept the layer's formats (the same check
        // the primary slot path runs): a format the helper would repack on the
        // device cannot be promoted by copying bytes there either.
        if let Some(first) = moe.experts.first() {
            let refused = [first.gate.as_ref().unwrap_or(&first.up), &first.up, &first.down].iter().any(|l| match l.packed_weights() {
                Some((_, bytes)) => {
                    let file_kind = crate::backend::QuantType::from_gguf_type_id(l.packed_weights().map_or(0, |(k, _)| k));
                    backend.expert_device_part("helper-slot-check", bytes, file_kind, l.rows, l.cols, l.bias.as_deref(), l.scale, l.input_scale).is_err()
                }
                None => false,
            });
            if refused {
                crate::backend::log_once(
                    "expert-helper-format-refused",
                    "the expert helper is off for this model: an expert format cannot be converted by the helper device host conversion (the primary cache and the processor serve this model)",
                );
                return false;
            }
        }
        true
    }

    /// Attach the helper backend set by serve before `init_backend` (the decoder
    /// is built once per run; the helper is never swapped while tokens run).
    /// Creates its stream and scratch; the pool is allocated by the first
    /// slotted layer (`install_helper_pool`). Returns the policy counters' note.
    pub fn attach_helper_backend(&mut self, backend: Arc<dyn crate::backend::Backend>, device_label: &str) -> Result<(), String> {
        let stream = backend.create_stream().map_err(|e| e.to_string())?;
        let mut scratch = crate::backend::BufferPool::new(Arc::clone(&backend));
        let hidden_bytes = 1024 * self.cfg.hidden.max(1) * 4;
        let ffn_bytes = 1024 * self.cfg.ff.max(1) * 4;
        scratch.preallocate(&[hidden_bytes, hidden_bytes, ffn_bytes, ffn_bytes]).map_err(|e| e.to_string())?;
        self.helper_backend = Some(backend);
        self.helper_stream = Some(std::sync::Mutex::new(stream));
        self.helper_scratch = Some(std::sync::Mutex::new(scratch));
        crate::parallel::helper::note_loaded(device_label, 0, 0);
        crate::parallel::helper::note_rearmed();
        self.note_helper_staging_backend();
        Ok(())
    }

    /// Whether a helper backend is attached.
    pub fn helper_attached(&self) -> bool {
        self.helper_backend.is_some()
    }

    /// The helper device label in force (the serve spec), for the counters.
    pub fn helper_device_label(&self) -> Option<String> {
        self.gpu_experts().and_then(|s| if s.helper_device.is_empty() { None } else { Some(s.helper_device.clone()) })
    }

    /// Allocate the helper slot pool on the first helper layer (once), sized by
    /// the joint policy's helper slot count, with the classes of the helper
    /// backend's own conversion. The pool slot of every policy helper slot is
    /// recorded; the policy's helper profiles follow the allocation.
    pub(super) fn install_helper_pool(&self) -> Result<(), String> {
        if self.helper_pool.lock().unwrap_or_else(|e| e.into_inner()).is_some() {
            return Ok(());
        }
        let shared = self.gpu_experts().ok_or("expert helper without a hot-expert policy")?;
        let backend = self.helper_backend.clone().ok_or("expert helper without a backend")?;
        let eligible: Vec<usize> = shared.layer_of_pos.clone();
        let (occupants, count) = {
            let policy = shared.policy.lock().unwrap_or_else(|e| e.into_inner());
            let total = policy.helper_slot_count();
            let by_slot: Vec<Option<crate::gpu_expert_cache::ExpertKey>> = (0..total).map(|s| policy.helper_resident(s)).collect();
            (by_slot, total)
        };
        if count == 0 {
            return Ok(());
        }
        let (classes, slot_class, slot_index, file_profiles, counts) = self.pool_classes(&backend, &occupants, &eligible)?;
        let pool = Self::allocate_pool(&backend, &classes, &counts, slot_class, slot_index)?;
        let slot_class_bytes: Vec<u64> = (0..count).map(|slot| pool.locate(slot).map_or(0, |(class, _)| pool.class_bytes.get(class).copied().unwrap_or(0))).collect();
        *self.helper_pool.lock().unwrap_or_else(|e| e.into_inner()) = Some(pool);
        {
            let mut policy = shared.policy.lock().unwrap_or_else(|e| e.into_inner());
            policy.note_helper_slot_profiles(file_profiles);
            policy.note_helper_slot_class_bytes(slot_class_bytes);
        }
        Ok(())
    }

    /// Upload this layer's helper residents into the helper pool and build its
    /// pointer tables on the helper backend (through the helper's own host
    /// conversion, `expert_device_part`, so a BF16 file lands as the helper
    /// stores it, exactly like a first upload there). Returns the tables, the
    /// helper kinds (from that conversion) and the layer width.
    pub(super) fn install_helper_layer(&self, layer: usize, moe: &Moe, _primary_backend: &Arc<dyn crate::backend::Backend>, primary_grouped: bool) -> Result<HelperInstall, String> {
        let shared = self.gpu_experts().ok_or("expert helper layer without a policy")?;
        let pos = self.gpu_policy_pos_of(layer).ok_or("expert helper layer not in the policy")?;
        let backend = self.helper_backend.clone().ok_or("expert helper without a backend")?;
        self.install_helper_pool().map_err(|e| format!("helper pool install failed: {e}"))?;
        // Helper residents of this layer from the policy.
        let helper_residents: Vec<(usize, usize)> = {
            let policy = shared.policy.lock().unwrap_or_else(|e| e.into_inner());
            moe.experts
                .iter()
                .enumerate()
                .filter_map(|(e, _)| policy.helper_slot_of(crate::gpu_expert_cache::ExpertKey { layer: pos, expert: e }).map(|s| (e, s)))
                .collect()
        };
        // Upload each resident through the helper conversion into its pool slot.
        if self.helper_pool.lock().unwrap_or_else(|e| e.into_inner()).is_none() {
            // No helper slots were planned (zero count): no residents either, so
            // the layer simply has no helper tables. (The policy's helper pool is
            // empty exactly then.)
            let kinds = [crate::backend::QuantType::F32; 3];
            let ff = moe.experts.first().map(|e| e.up.rows).unwrap_or(0);
            return Ok((None, (None, None, None), (None, None, None), false, kinds, ff));
        }
        {
            let mut pool_guard = self.helper_pool.lock().unwrap_or_else(|e| e.into_inner());
            let Some(pool) = pool_guard.as_mut() else { return Err("helper pool missing at layer install".into()) };
            let mut stream = backend.create_stream().map_err(|e| e.to_string())?;
            for &(e, slot) in &helper_residents {
                let expert = &moe.experts[e];
                let Some((class, index)) = pool.locate(slot) else { return Err(format!("helper pool slot {slot} out of range")) };
                let cell = pool.slots.get_mut(class).and_then(|c| c.get_mut(index)).ok_or("helper pool slot missing")?;
                let upload_proj = |stream: &mut dyn crate::backend::Stream, dst: &mut crate::backend::DeviceBuffer, extra: &mut Option<crate::backend::DeviceBuffer>, l: &Linear| -> Result<(), String> {
                    let raw = l.packed_weights().map_or_else(|| cast_f32_to_u8(&l.weight.data).to_vec(), |(_, b)| b.to_vec());
                    let kind = crate::backend::QuantType::from_gguf_type_id(l.packed_weights().map_or(0, |(k, _)| k));
                    let (device_type, bytes, extra_bytes) = backend.expert_device_part("helper-upload", &raw, kind, l.rows, l.cols, l.bias.as_deref(), l.scale, l.input_scale).map_err(|e| e.to_string())?;
                    let _ = device_type;
                    backend.upload_expert_device_part(stream, dst, &bytes, extra.as_mut(), extra_bytes.as_deref()).map_err(|e| e.to_string())?;
                    Ok(())
                };
                if let Some(gate) = expert.gate.as_ref() {
                    let gate_buf = cell.gate.as_mut().ok_or("helper pool slot without a gate buffer")?;
                    upload_proj(&mut *stream, gate_buf, &mut cell.gate_extra, gate)?;
                }
                upload_proj(&mut *stream, &mut cell.up, &mut cell.up_extra, &expert.up)?;
                upload_proj(&mut *stream, &mut cell.down, &mut cell.down_extra, &expert.down)?;
                let upload_bias = |stream: &mut dyn crate::backend::Stream, dst: &mut Option<crate::backend::DeviceBuffer>, bias: Option<&[f32]>| -> Result<(), String> {
                    if let (Some(bias), Some(dst)) = (bias, dst.as_mut()) {
                        let bytes: Vec<u8> = bias.iter().flat_map(|v| v.to_le_bytes()).collect();
                        if bytes.len() > dst.size {
                            return Err("expert bias does not fit its helper slot".into());
                        }
                        stream.upload(dst, &bytes).map_err(|e| e.to_string())?;
                    }
                    Ok(())
                };
                upload_bias(&mut *stream, &mut cell.gate_bias, expert.gate.as_ref().and_then(|g| g.bias.as_deref()))?;
                upload_bias(&mut *stream, &mut cell.up_bias, expert.up.bias.as_deref())?;
                upload_bias(&mut *stream, &mut cell.down_bias, expert.down.bias.as_deref())?;
            }
        }
        // Pointer tables on the helper backend (holes where not helper-resident),
        // kinds from the helper conversion of the first expert.
        let pool_guard = self.helper_pool.lock().unwrap_or_else(|e| e.into_inner());
        let Some(pool) = pool_guard.as_ref() else { return Err("helper pool missing at table build".into()) };
        let plain = moe.experts.first().is_some_and(|e| e.gate.is_none());
        let slot_of_expert: Vec<Option<usize>> = (0..moe.experts.len())
            .map(|e| helper_residents.iter().find(|&&(x, _)| x == e).map(|&(_, s)| s))
            .collect();
        let fake = |buf: Option<crate::backend::DeviceBuffer>| -> Option<crate::backend::DeviceWeight> {
            buf.map(|b| crate::backend::DeviceWeight { name: "helper-pool".to_string(), buffer: b, quant_type: crate::backend::QuantType::F32, rows: 0, cols: 0, bias: None, scale: 1.0, perm: None })
        };
        let opt_table = |pick: &dyn Fn(&PoolSlot) -> Option<&crate::backend::DeviceBuffer>| -> Result<crate::backend::DeviceBuffer, String> {
            let owned: Vec<Option<crate::backend::DeviceWeight>> = (0..moe.experts.len()).map(|e| fake(slot_of_expert[e].and_then(|s| pool.get(s)).and_then(pick).cloned())).collect();
            let entries: Vec<Option<&crate::backend::DeviceWeight>> = owned.iter().map(|o| o.as_ref()).collect();
            backend.upload_pointer_table_opt(&entries).map_err(|e| e.to_string())
        };
        let tables = if helper_residents.is_empty() {
            None
        } else {
            let up_tbl = opt_table(&|s: &PoolSlot| Some(&s.up))?;
            let down_tbl = opt_table(&|s: &PoolSlot| Some(&s.down))?;
            let gate_tbl = if plain { None } else { Some(opt_table(&|s: &PoolSlot| s.gate.as_ref())?) };
            Some((gate_tbl, up_tbl, down_tbl))
        };
        // Bias and scale tables (mirroring `build_layer_slots`): bias tables only
        // when every expert of the layer carries that bias; scales from the host
        // Linears, 1.0 where not helper-resident.
        let bias_opt = |pick: fn(&PoolSlot) -> Option<&crate::backend::DeviceBuffer>, any_bias: &dyn Fn(&Expert) -> bool| -> Option<crate::backend::DeviceBuffer> {
            if !moe.experts.iter().all(any_bias) {
                return None;
            }
            let owned: Vec<Option<crate::backend::DeviceWeight>> = (0..moe.experts.len())
                .map(|e| slot_of_expert[e].and_then(|s| pool.get(s)).and_then(pick).cloned().map(|b| crate::backend::DeviceWeight { name: "helper-pool-bias".to_string(), buffer: b.clone(), quant_type: crate::backend::QuantType::F32, rows: 0, cols: 0, bias: Some(b), scale: 1.0, perm: None }))
                .collect();
            let entries: Vec<Option<&crate::backend::DeviceWeight>> = owned.iter().map(|o| o.as_ref()).collect();
            backend.upload_bias_table_opt(&entries).ok()
        };
        let helper_bias_tables = (
            if plain { None } else { bias_opt(|s| s.gate_bias.as_ref(), &|e: &Expert| e.gate.as_ref().is_some_and(|g| g.bias.is_some())) },
            bias_opt(|s| s.up_bias.as_ref(), &|e: &Expert| e.up.bias.is_some()),
            bias_opt(|s| s.down_bias.as_ref(), &|e: &Expert| e.down.bias.is_some()),
        );
        let helper_scale_tables = {
            let upload_scales = |vals: &[f32]| -> Option<crate::backend::DeviceBuffer> {
                if vals.iter().all(|&v| v == 1.0) {
                    return None;
                }
                let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
                let mut buf = backend.allocate_buffer(bytes.len()).ok()?;
                let mut stream = backend.create_stream().ok()?;
                stream.upload(&mut buf, &bytes).ok()?;
                Some(buf)
            };
            let pick_host = |sel: &dyn Fn(&Expert) -> f32| -> Vec<f32> {
                (0..moe.experts.len()).map(|e| if slot_of_expert[e].is_some() { sel(&moe.experts[e]) } else { 1.0 }).collect()
            };
            (
                if plain { None } else { upload_scales(&pick_host(&|e: &Expert| e.gate.as_ref().map_or(1.0, |g| g.scale))) },
                upload_scales(&pick_host(&|e: &Expert| e.up.scale)),
                upload_scales(&pick_host(&|e: &Expert| e.down.scale)),
            )
        };
        drop(pool_guard);
        // Kinds and width from the helper conversion (never the file kinds).
        let kinds = match moe.experts.first() {
            Some(first) => {
                let device_kind = |l: &Linear| -> crate::backend::QuantType {
                    match l.packed_weights() {
                        Some((_, bytes)) => {
                            let file_kind = crate::backend::QuantType::from_gguf_type_id(l.packed_weights().map_or(0, |(k, _)| k));
                            backend.expert_device_part("helper-kinds", bytes, file_kind, l.rows, l.cols, l.bias.as_deref(), l.scale, l.input_scale).map(|(device_type, _, _)| device_type).unwrap_or(file_kind)
                        }
                        None => crate::backend::QuantType::F32,
                    }
                };
                [device_kind(first.gate.as_ref().unwrap_or(&first.up)), device_kind(&first.up), device_kind(&first.down)]
            }
            None => [crate::backend::QuantType::F32; 3],
        };
        let ff = moe.experts.first().map(|e| e.up.rows).unwrap_or(0);
        // Grouped when the helper backend serves this layer's kinds grouped
        // AND the primary serves the layer grouped: both sides then take the
        // same path shape (the grouped kernels take no `perm`, so a kind that
        // needs extras must stay plain on both sides).
        let helper_grouped = primary_grouped && tables.is_some() && {
            let block = crate::backend::moe::moe_block_for(512, moe.experts.len().max(1));
            let (gate_cols, up_cols, down_cols) = moe.experts.first().map_or((0, 0, 0), |e| (e.gate.as_ref().unwrap_or(&e.up).cols, e.up.cols, e.down.cols));
            backend.moe_grouped_supported(kinds[0], gate_cols, block)
                && backend.moe_grouped_supported(kinds[1], up_cols, block)
                && backend.moe_grouped_supported(kinds[2], down_cols, block)
        };
        Ok((tables, helper_bias_tables, helper_scale_tables, helper_grouped, kinds, ff))
    }
}

impl RustDecoder {
    /// Whether the helper side may run at all: attached, enabled in the process
    /// counters, and not switched off by the measured gate in the policy. Read
    /// once per layer (a seeded request therefore never flips mid-layer).
    pub(super) fn helper_active(&self) -> bool {
        if self.helper_backend.is_none() || !crate::parallel::helper::helper_enabled() {
            return false;
        }
        match self.gpu_experts() {
            Some(shared) => !shared.policy.lock().unwrap_or_else(|e| e.into_inner()).helper_switched_off(),
            None => false,
        }
    }

    /// The helper cpu-side price of one batch (expert bytes over routed rows) for
    /// the gate and the counters, from the joint policy's host miss price.
    fn helper_cpu_price_s(&self, bytes: u64, rows_total: usize) -> f64 {
        match self.gpu_experts() {
            Some(shared) => {
                let policy = shared.policy.lock().unwrap_or_else(|e| e.into_inner());
                let (read, row, _bus) = policy.cpu_price();
                read * bytes as f64 + row * rows_total as f64 * bytes as f64
            }
            None => 0.0,
        }
    }

    /// One helper batch of one layer, on the helper thread: upload the routed
    /// rows to the helper device, compute the helper experts there (per expert,
    /// through the helper pool slots, each device converting for itself), reduce
    /// each expert's rows on the helper into one partial sum per expert, and
    /// download the sums. Returns the host partial sums (`rows x hidden`),
    /// unweighted-by-router-weight combined exactly like the processor part
    /// (weights applied here, before the return: one vector per token crosses
    /// back, not one per (token, expert) pair).
    ///
    /// Any failure is an `Err` for the calling thread, which falls back to the
    /// processor part of the same experts from the same host hidden states (see
    /// `helper_fallback`): the fallback never runs on this thread (it is outside
    /// the decoder pool), and a panic here joins as an error the caller falls
    /// back on, never as a failed request. The caller adds the result in the
    /// fixed order primary, helper, processor.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn helper_batch_host(
        &self,
        layer_idx: usize,
        moe: &Moe,
        dm: &DeviceMoe,
        routed: &[Vec<(usize, f32)>],
        helper_experts: &[usize],
        host_in: &[f32],
        rows: usize,
    ) -> Result<(Vec<f32>, f64), String> {
        let started = std::time::Instant::now();
        let bytes: u64 = helper_experts.iter().filter_map(|&e| moe.experts.get(e)).map(crate::rust_decoder::expert_bytes_of).sum();
        let rows_total: usize = helper_experts.iter().map(|&e| routed.get(e).map_or(0, Vec::len)).sum();
        let cpu_price = self.helper_cpu_price_s(bytes, rows_total);
        let res = self.helper_batch_inner(layer_idx, moe, dm, routed, helper_experts, host_in, rows);
        let helper_s = started.elapsed().as_secs_f64();
        match res {
            Ok((host_out, bytes_in, bytes_out)) => {
                crate::parallel::helper::note_batch(0, rows_total as u64, 0, 0, bytes, bytes_in, bytes_out, helper_s, cpu_price);
                if let Some(shared) = self.gpu_experts() {
                    let mut policy = shared.policy.lock().unwrap_or_else(|e| e.into_inner());
                    policy.note_helper_success();
                    if helper_s > 0.0 && bytes > 0 {
                        policy.note_helper_prices(0.0, helper_s / (rows_total.max(1) as f64 * bytes as f64));
                    }
                }
                Ok((host_out, helper_s))
            }
            Err(reason) => Err(reason),
        }
    }

    /// The step gate of one finished layer (the caller owns both clocks: the
    /// helper thread's finish and the processor part's finish, from the same
    /// layer start): the policy switches the helper off itself when the
    /// helper keeps making the step longer than the processor rows it carries
    /// would have cost measured in this run; the log line is printed once
    /// here and the pool released after the policy guard is dropped. `cpu_part` is
    /// the time of the processor part and its work in rows of a routed expert
    /// (zero when the processor had nothing to do); `single` tells a step of one
    /// token from a prompt piece, whose rows cost the processor less each.
    pub(super) fn helper_step_judge(&self, helper_done_s: f64, processor_done_s: f64, cpu_part: (f64, f64), rows_total: usize, single: bool) {
        let Some(shared) = self.gpu_experts() else { return };
        let (switched, cpu_row_s) = {
            let mut policy = shared.policy.lock().unwrap_or_else(|e| e.into_inner());
            let cpu_row_s = policy.helper_rows_on_processor_s(cpu_part.0, cpu_part.1, rows_total, single);
            (policy.note_helper_step(helper_done_s, processor_done_s, cpu_row_s), cpu_row_s)
        };
        if switched {
            crate::parallel::helper::note_switched_off("expert helper makes the step longer than computing its rows on the processor");
            let (ratio, judged) = shared.policy.lock().unwrap_or_else(|e| e.into_inner()).helper_step_verdict();
            eprintln!("[fllm-rs] expert helper switched off: it keeps making the step longer than the processor (excess ratio {:.2} over {} judged batches; this batch: helper done at {:.3} ms, processor part done at {:.3} ms, {} helper rows priced at {:.3} ms on the processor measured; its experts are missing again and run on the processor beside the primary cache)", ratio, judged, helper_done_s * 1e3, processor_done_s * 1e3, rows_total, cpu_row_s * 1e3);
            self.release_helper_pool();
        }
    }

    /// The processor fallback of one failed helper batch, on the *calling*
    /// thread: the step thread is inside the decoder's pool install,
    /// so `moe_slots_host` runs with the thread pool exactly like the ordinary
    /// missing-expert part. Counts the failure; after
    /// `HELPER_MAX_FAILURE_STREAK` consecutive failures the helper is dead:
    /// switched off (one log line, pool released, residents missing) instead of
    /// being retried on every layer of every token.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn helper_fallback(
        &self,
        layer_idx: usize,
        moe: &Moe,
        routed: &[Vec<(usize, f32)>],
        helper_experts: &[usize],
        host_in: &[f32],
        rows: usize,
        reason: &str,
    ) -> Result<Vec<f32>, String> {
        crate::parallel::helper::note_failure();
        crate::parallel::helper::note_fallback();
        crate::backend::log_once(
            "expert-helper-batch-failed",
            &format!("expert helper batch failed ({reason}); the experts run on the processor instead"),
        );
        if let Some(shared) = self.gpu_experts() {
            let dead = {
                let mut policy = shared.policy.lock().unwrap_or_else(|e| e.into_inner());
                policy.note_helper_failure()
            };
            if dead {
                crate::parallel::helper::note_switched_off("expert helper batches keep failing (device lost?)");
                eprintln!("[fllm-rs] expert helper switched off: {reason}; after {} consecutive failed batches the helper is treated as dead, its experts are missing again and run on the processor (the pool is released)", crate::gpu_expert_cache::Policy::HELPER_MAX_FAILURE_STREAK);
                self.release_helper_pool();
            }
        }
        self.moe_slots_host(layer_idx, moe, routed, helper_experts, host_in, rows, false)
    }

    /// The helper batch without the fallback (see `helper_batch_host`).
    #[allow(clippy::too_many_arguments)]
    fn helper_batch_inner(
        &self,
        layer_idx: usize,
        moe: &Moe,
        dm: &DeviceMoe,
        routed: &[Vec<(usize, f32)>],
        helper_experts: &[usize],
        host_in: &[f32],
        rows: usize,
    ) -> Result<(Vec<f32>, u64, u64), String> {
        let backend = self.helper_backend.clone().ok_or("expert helper without a backend")?;
        let err = |e: crate::backend::BackendError| e.to_string();
        let hidden = self.cfg.hidden;
        let cfg = self.cfg.moe.as_ref().ok_or("MoE layer without MoE configuration")?;
        let plain_act = act_code(self.cfg.activation);
        let mode = self.device_glu_mode(layer_idx).ok_or("expert helper layer without a device GLU mode")?;
        // Snapshot the pool slots for the experts of this batch (cloned buffer
        // handles), then release the pool lock: a gated run on the helper stream
        // takes buffer locks inside the CPU backend, and holding the pool lock
        // across it deadlocks against a concurrent promotion apply. The slots
        // cannot change under a running batch (promotions apply between steps
        // on the step thread; the helper thread only reads).
        let cells: Vec<Option<HelperCell>> = {
            let pool_guard = self.helper_pool.lock().unwrap_or_else(|e| e.into_inner());
            let Some(pool) = pool_guard.as_ref() else { return Err("expert helper pool missing".into()) };
            helper_experts
                .iter()
                .map(|&e| {
                    let slot = dm.slots.as_ref().and_then(|s| s.helper_slot_of.lock().unwrap_or_else(|x| x.into_inner()).get(e).copied().flatten());
                    slot.and_then(|s| pool.get(s))
                        .map(|c| (c.up.clone(), c.down.clone(), c.gate.clone(), c.gate_bias.clone(), c.up_bias.clone(), c.down_bias.clone(), c.gate_extra.clone(), c.up_extra.clone(), c.down_extra.clone()))
                })
                .collect()
        };
        let Some(mut stream) = self.helper_stream.as_ref().map(|s| s.lock().unwrap_or_else(|e| e.into_inner())) else {
            return Err("expert helper stream missing".into());
        };
        let Some(mut scratch) = self.helper_scratch.as_ref().map(|s| s.lock().unwrap_or_else(|e| e.into_inner())) else {
            return Err("expert helper scratch missing".into());
        };
        // Grouped path where the backend serves this layer grouped (one upload,
        // grouped kernels over the helper tables); the per-expert path below
        // stays for every other backend.
        if dm.helper_grouped && dm.helper_tables.is_some() {
            return self.helper_batch_grouped(layer_idx, moe, dm, routed, helper_experts, host_in, rows, &backend, &mut stream, &mut scratch);
        }
        // Gather the routed rows for the helper experts onto the helper device.
        let mut bytes_in = 0u64;
        let mut bytes_out = 0u64;
        let mut host_out = vec![0.0f32; rows * hidden];
        let mut acc = scratch.acquire(rows * hidden * 4).map_err(err)?;
        stream.zero_buffer(&mut acc).map_err(err)?;
        for (hi, &e) in helper_experts.iter().enumerate() {
            let assigned = routed.get(e).ok_or("routed table out of range")?;
            if assigned.is_empty() {
                continue;
            }
            let Some((cell_up, cell_down, cell_gate, cell_gate_bias, cell_up_bias, cell_down_bias, cell_gate_extra, cell_up_extra, cell_down_extra)) = cells.get(hi).cloned().flatten() else {
                // The policy moved this expert off the helper between the split
                // decision and the batch: the caller falls back to the processor
                // for the whole batch (never a partial wrong sum).
                return Err(format!("expert {e} left the helper before its batch"));
            };
            let cnt = assigned.len();
            let idx: Vec<i32> = assigned.iter().map(|&(t, _)| t as i32).collect();
            let weights: Vec<f32> = assigned.iter().map(|&(_, w)| w).collect();
            let mut xe = scratch.acquire(cnt * hidden * 4).map_err(err)?;
            {
                let mut gathered = vec![0f32; cnt * hidden];
                for (i, &(tok, w)) in assigned.iter().enumerate() {
                    let source = &host_in[tok * hidden..(tok + 1) * hidden];
                    if cfg.input_scaled {
                        for (d, x) in gathered[i * hidden..(i + 1) * hidden].iter_mut().zip(source.iter()) {
                            *d = x * w;
                        }
                    } else {
                        gathered[i * hidden..(i + 1) * hidden].copy_from_slice(source);
                    }
                }
                stream.upload(&mut xe, cast_f32_to_u8(&gathered)).map_err(err)?;
                bytes_in += (cnt * hidden * 4) as u64;
            }
            // A view of the helper slot as a device expert (buffers shared; the
            // buffer is cut to the weight's device size, like the primary plain
            // run, so a backend that sizes a weight by its buffer reads exactly
            // the weight bytes).
            let cut = |b: &crate::backend::DeviceBuffer, want: usize| -> crate::backend::DeviceBuffer {
                b.slice(0, want.min(b.size).max(1)).unwrap_or_else(|_| b.clone())
            };
            let expert = &moe.experts[e];
            let kinds = dm.helper_kinds;
            let view = DeviceExpert {
                gate: expert.gate.as_ref().map(|g| crate::backend::DeviceWeight {
                    name: format!("blk.{layer_idx}.helper{e}.gate"),
                    buffer: cut(cell_gate.as_ref().unwrap_or(&cell_up), backend.device_weight_bytes(kinds[0], g.rows, g.cols) as usize),
                    quant_type: kinds[0],
                    rows: g.rows,
                    cols: g.cols,
                    bias: cell_gate_bias.clone(),
                    scale: g.scale,
                    perm: cell_gate_extra.clone(),
                }),
                up: crate::backend::DeviceWeight {
                    name: format!("blk.{layer_idx}.helper{e}.up"),
                    buffer: cut(&cell_up, backend.device_weight_bytes(kinds[1], expert.up.rows, expert.up.cols) as usize),
                    quant_type: kinds[1],
                    rows: expert.up.rows,
                    cols: expert.up.cols,
                    bias: cell_up_bias.clone(),
                    scale: expert.up.scale,
                    perm: cell_up_extra.clone(),
                },
                down: crate::backend::DeviceWeight {
                    name: format!("blk.{layer_idx}.helper{e}.down"),
                    buffer: cut(&cell_down, backend.device_weight_bytes(kinds[2], expert.down.rows, expert.down.cols) as usize),
                    quant_type: kinds[2],
                    rows: expert.down.rows,
                    cols: expert.down.cols,
                    bias: cell_down_bias.clone(),
                    scale: expert.down.scale,
                    // The down extra bytes (perm/scales of the conversion, e.g.
                    // FP8M row scales or a Q4ZP permutation): the primary plain
                    // run passes `dev.down_extra` the same way.
                    perm: cell_down_extra.clone(),
                },
            };
            let expert_mode = if view.gate.is_some() { mode } else { GluMode::Plain(plain_act) };
            let result = Self::gated_run(&mut **stream, &mut scratch, expert_mode, &ExpertSrc::Device(&view), &xe, cnt)?;
            // Reduce this expert's rows on the helper (router weights applied
            // here), scatter into the accumulator, and recycle.
            let input_weights_on = (!cfg.input_scaled).then_some(weights.as_slice());
            stream.scatter_add_rows(&mut acc, &result, &idx, input_weights_on, hidden).map_err(err)?;
            scratch.recycle(result);
            scratch.recycle(xe);
        }
        // Return one vector per token (the reduced partial sum crosses back).
        stream.download(cast_f32_to_u8_mut(&mut host_out), &acc).map_err(err)?;
        bytes_out += (rows * hidden * 4) as u64;
        scratch.recycle(acc);
        Ok((host_out, bytes_in, bytes_out))
    }
}

impl RustDecoder {
    /// Set the helper backend for staging (called with the policy build and at
    /// attach): the staging thread converts helper promotions through it.
    pub(super) fn note_helper_staging_backend(&self) {
        if let Some(backend) = self.helper_backend.clone() {
            *self.gpu_stage.helper_backend.lock().unwrap_or_else(|e| e.into_inner()) = Some(backend);
        }
    }

    /// Apply one staged helper promotion between steps (the helper twin of
    /// `apply_one_promotion`, on the helper stream): upload the staged parts -
    /// converted by the helper backend on the staging thread - into the helper
    /// slot's existing buffers in stream order, revalidate the slot against the
    /// policy (a stale promotion cancels before its first byte), check every
    /// size and kind before the first byte, then rewrite the layer's helper
    /// table entries. The policy move follows in `Policy::apply`; the layer's
    /// helper view is refreshed with the primary one.
    pub(super) fn apply_one_helper_promotion(
        &self,
        weights: &DeviceModelWeights,
        shared: &std::sync::Arc<crate::gpu_expert_cache::Shared>,
        promo: &crate::gpu_expert_cache::Promotion,
        parts: &[StagePart],
    ) -> Result<(), String> {
        let slot = promo.victim_slot;
        let incoming_layer = shared.layer_of_pos.get(promo.incoming.layer).copied().ok_or("staged helper promotion layer out of range")?;
        let victim_layer = shared.layer_of_pos.get(promo.victim.layer).copied().ok_or("staged helper promotion victim layer out of range")?;
        let expert = match &self.layers[incoming_layer].ffn {
            Ffn::Moe(m) => m.experts.get(promo.incoming.expert).ok_or("staged helper promotion expert out of range")?,
            _ => return Err("staged helper promotion in a non-MoE layer".to_string()),
        };
        let (gate_part, up_part, down_part) = match parts {
            [g, u, d] if expert.gate.is_some() => (Some(g), u, d),
            [u, d] => (None, u, d),
            _ => return Err("staged helper promotion with the wrong number of projections".to_string()),
        };
        let backend = self.helper_backend.clone().ok_or("expert helper promotion without a backend")?;
        let Some(mut stream) = self.helper_stream.as_ref().map(|s| s.lock().unwrap_or_else(|e| e.into_inner())) else {
            return Err("expert helper stream missing".to_string());
        };
        let dm = weights.layers[incoming_layer].moe.as_ref().ok_or("staged helper promotion layer without device MoE weights")?;
        let want_kinds = dm.helper_kinds;
        if want_kinds[1] != up_part.quant_type || want_kinds[2] != down_part.quant_type || gate_part.is_some_and(|g| want_kinds[0] != g.quant_type) {
            return Err(format!(
                "staged helper promotion device type ({:?}, {:?}, {:?}) does not match the helper kinds {want_kinds:?}",
                gate_part.map(|g| g.quant_type),
                up_part.quant_type,
                down_part.quant_type
            ));
        }
        {
            let policy = shared.policy.lock().unwrap_or_else(|e| e.into_inner());
            let incoming_now = policy.slot_of(promo.incoming);
            let stale = if promo.fill {
                policy.helper_resident(promo.victim_slot).is_some() || incoming_now != crate::gpu_expert_cache::SlotOf::Missing
            } else {
                policy.helper_slot_of(promo.victim) != Some(promo.victim_slot) || incoming_now != crate::gpu_expert_cache::SlotOf::Missing
            };
            if stale {
                return Err("stale helper promotion: its slot changed since it was planned".to_string());
            }
        }
        let mut pool_guard = self.helper_pool.lock().unwrap_or_else(|e| e.into_inner());
        let Some(pool) = pool_guard.as_mut() else { return Err("helper pool missing at promotion".to_string()) };
        let Some((class, index)) = pool.locate(slot) else { return Err(format!("helper pool slot {slot} out of range")) };
        if let Some(class_kinds) = pool.class_kinds.get(class) {
            if class_kinds[1] != up_part.quant_type || class_kinds[2] != down_part.quant_type || gate_part.is_some_and(|g| class_kinds[0] != g.quant_type) {
                return Err(format!(
                    "staged helper promotion device type ({:?}, {:?}, {:?}) does not match its helper slot class kinds {class_kinds:?}",
                    gate_part.map(|g| g.quant_type),
                    up_part.quant_type,
                    down_part.quant_type
                ));
            }
        }
        let cell = pool.slots.get_mut(class).and_then(|c| c.get_mut(index)).ok_or("helper pool slot missing")?;
        {
            let check_part = |what: &str, part: &StagePart, buf: Option<&crate::backend::DeviceBuffer>, extra_buf: &Option<crate::backend::DeviceBuffer>| -> Result<(), String> {
                let Some(buf) = buf else {
                    return Err(format!("helper pool slot without a {what} buffer"));
                };
                if part.bytes.len() > buf.size {
                    return Err(format!("staged {what} ({} bytes) does not fit its helper slot ({} bytes)", part.bytes.len(), buf.size));
                }
                if part.extra.as_ref().is_some_and(|e| !e.is_empty()) {
                    match extra_buf {
                        Some(eb) if part.extra.as_ref().unwrap().len() <= eb.size => {}
                        _ => return Err(format!("staged {what} extra bytes do not fit its helper slot")),
                    }
                }
                Ok(())
            };
            if let Some(gate) = gate_part {
                check_part("gate", gate, cell.gate.as_ref(), &cell.gate_extra)?;
            }
            check_part("up", up_part, Some(&cell.up), &cell.up_extra)?;
            check_part("down", down_part, Some(&cell.down), &cell.down_extra)?;
        }
        let upload_bias = |stream: &mut dyn crate::backend::Stream, dst: &mut Option<crate::backend::DeviceBuffer>, bias: Option<&[f32]>, what: &str| -> Result<(), String> {
            if let (Some(bias), Some(dst)) = (bias, dst.as_mut()) {
                let bytes: Vec<u8> = bias.iter().flat_map(|v| v.to_le_bytes()).collect();
                if bytes.len() > dst.size {
                    return Err(format!("staged {what} bias ({} bytes) does not fit its helper pool slot ({} bytes)", bytes.len(), dst.size));
                }
                stream.upload(dst, &bytes).map_err(|e| format!("emptied: {e}"))?;
            }
            Ok(())
        };
        let mut first_byte = false;
        macro_rules! upload_part {
            ($buf:expr, $part:expr, $extra:expr, $what:literal) => {{
                if !$part.bytes.is_empty() || $part.extra.as_ref().is_some_and(|e| !e.is_empty()) {
                    first_byte = true;
                }
                backend.upload_expert_device_part(&mut **stream, $buf, &$part.bytes, $extra, $part.extra.as_deref()).map_err(|e| if first_byte { format!("emptied: {e}") } else { e.to_string() })?;
            }};
        }
        if let Some(gate) = gate_part {
            let gate_buf = cell.gate.as_mut().ok_or("helper pool slot without a gate buffer")?;
            upload_part!(gate_buf, gate, cell.gate_extra.as_mut(), "gate");
            upload_bias(&mut **stream, &mut cell.gate_bias, expert.gate.as_ref().and_then(|g| g.bias.as_deref()), "gate")?;
        }
        upload_part!(&mut cell.up, up_part, cell.up_extra.as_mut(), "up");
        upload_bias(&mut **stream, &mut cell.up_bias, expert.up.bias.as_deref(), "up")?;
        upload_part!(&mut cell.down, down_part, cell.down_extra.as_mut(), "down");
        upload_bias(&mut **stream, &mut cell.down_bias, expert.down.bias.as_deref(), "down")?;
        drop(pool_guard);
        // Rewrite the helper table entries now (in stream order on the helper
        // stream): the incoming expert points at the slot, the victim is nulled.
        let entries: &[(usize, usize, bool)] = if promo.fill {
            &[(incoming_layer, promo.incoming.expert, true)]
        } else {
            &[(incoming_layer, promo.incoming.expert, true), (victim_layer, promo.victim.expert, false)]
        };
        self.rewrite_helper_tables(weights, entries, slot, Some(promo)).map_err(|e| format!("emptied: {e}"))
    }

    /// Null the helper table entries of an emptied helper promotion (both experts
    /// missing on the helper; the policy emptied the slot).
    pub(super) fn null_helper_promotion_slot(&self, weights: &DeviceModelWeights, shared: &std::sync::Arc<crate::gpu_expert_cache::Shared>, promo: &crate::gpu_expert_cache::Promotion) -> Result<(), String> {
        let incoming_layer = shared.layer_of_pos.get(promo.incoming.layer).copied().ok_or("emptied helper promotion layer out of range")?;
        let victim_layer = shared.layer_of_pos.get(promo.victim.layer).copied().ok_or("emptied helper promotion victim layer out of range")?;
        let entries: &[(usize, usize, bool)] = if promo.fill {
            &[(incoming_layer, promo.incoming.expert, false)]
        } else {
            &[(incoming_layer, promo.incoming.expert, false), (victim_layer, promo.victim.expert, false)]
        };
        self.rewrite_helper_tables(weights, entries, promo.victim_slot, None)
    }

    /// Rewrite the helper pointer table entries of the given (layer, expert)
    /// after a helper promotion: present experts point at their helper slot,
    /// missing ones are null. The tables live on the helper backend, so the
    /// entry writes go through it (stream order after the upload).
    pub(super) fn rewrite_helper_tables(&self, weights: &DeviceModelWeights, entries: &[(usize, usize, bool)], slot: usize, promo: Option<&crate::gpu_expert_cache::Promotion>) -> Result<(), String> {
        let backend = self.helper_backend.clone().ok_or("expert helper promotion without a backend")?;
        let pool = self.helper_pool.lock().unwrap_or_else(|e| e.into_inner());
        let Some(pool) = pool.as_ref() else { return Ok(()) };
        for &(layer, expert_idx, present) in entries {
            let Some(dm) = weights.layers[layer].moe.as_ref() else { continue };
            let Some(tables) = dm.helper_tables.as_ref() else { continue };
            let cell: Option<&PoolSlot> = if present {
                let is_incoming = promo.is_some_and(|q| {
                    let pos = self.gpu_policy_pos_of(layer).unwrap_or(usize::MAX);
                    q.incoming.layer == pos && q.incoming.expert == expert_idx
                });
                if is_incoming {
                    pool.get(slot)
                } else {
                    let view = dm.slots.as_ref().and_then(|s| s.helper_slot_of.lock().unwrap_or_else(|e| e.into_inner()).get(expert_idx).copied().flatten());
                    view.and_then(|s| pool.get(s))
                }
            } else {
                None
            };
            let write = |table: &crate::backend::DeviceBuffer, buf: Option<&crate::backend::DeviceBuffer>| -> Result<(), String> {
                backend.write_pool_entry(table, expert_idx, buf).map_err(|e| e.to_string())
            };
            if let Some(gt) = tables.0.as_ref() {
                write(gt, cell.and_then(|c| c.gate.as_ref()))?;
            }
            write(&tables.1, cell.map(|c| &c.up))?;
            write(&tables.2, cell.map(|c| &c.down))?;
            if let Some(bt) = dm.helper_bias_tables.0.as_ref() {
                write(bt, cell.and_then(|c| c.gate_bias.as_ref()))?;
            }
            if let Some(bt) = dm.helper_bias_tables.1.as_ref() {
                write(bt, cell.and_then(|c| c.up_bias.as_ref()))?;
            }
            if let Some(bt) = dm.helper_bias_tables.2.as_ref() {
                write(bt, cell.and_then(|c| c.down_bias.as_ref()))?;
            }
            let host_expert = match &self.layers[layer].ffn {
                Ffn::Moe(m) => m.experts.get(expert_idx),
                _ => None,
            };
            let (gate_v, up_v, down_v) = if present {
                (
                    host_expert.and_then(|e| e.gate.as_ref()).map_or(1.0, |g| g.scale),
                    host_expert.map_or(1.0, |e| e.up.scale),
                    host_expert.map_or(1.0, |e| e.down.scale),
                )
            } else {
                (1.0, 1.0, 1.0)
            };
            for (table, value) in [
                (&dm.helper_scale_tables.0, gate_v),
                (&dm.helper_scale_tables.1, up_v),
                (&dm.helper_scale_tables.2, down_v),
            ] {
                if let Some(tbl) = table.as_ref() {
                    backend.write_table_entries(tbl, expert_idx * 4, &value.to_le_bytes()).map_err(|e| e.to_string())?;
                }
            }
        }
        Ok(())
    }

    /// Release the helper pool after the gate switched the helper off:
    /// null every helper table entry, synchronize the helper device, free the
    /// pool buffers and drop the pool. The policy has already made the experts
    /// missing (`Policy::switch_helper_off`); this mirrors the elastic shrink's
    /// order (tables first, sync, then free) on the helper device. Idempotent:
    /// with no pool attached it does nothing. Called between steps by the
    /// executor when it observes the switch-off, and by a later layer's split
    /// decision through `helper_active` returning false afterwards.
    pub(super) fn release_helper_pool(&self) {
        let Some(backend) = self.helper_backend.clone() else { return };
        let Some(weights) = self.backend_weights.clone() else { return };
        // Null the tables (present=false for every expert of every slotted layer).
        let entries: Vec<(usize, usize, bool)> = weights
            .layers
            .iter()
            .enumerate()
            .filter_map(|(layer, lw)| {
                let dm = lw.moe.as_ref()?;
                let slots = dm.slots.as_ref()?;
                let n = slots.helper_slot_of.lock().unwrap_or_else(|e| e.into_inner()).len();
                Some((0..n).map(move |e| (layer, e, false)))
            })
            .flatten()
            .collect();
        let _ = entries.len();
        if let Err(e) = self.rewrite_helper_tables(&weights, &entries, 0, None) {
            crate::backend::log_once("expert-helper-release-tables", &format!("expert helper switch-off: could not null the helper tables ({e}); the pool is freed anyway and no layer will read them (the helper is off)"));
        }
        if let Err(e) = backend.synchronize_device() {
            crate::backend::log_once("expert-helper-release-sync", &format!("expert helper switch-off: synchronizing the helper device failed ({e}); its buffers are freed anyway (the helper is off)"));
        }
        let mut pool_guard = self.helper_pool.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pool) = pool_guard.take() {
            for class_slots in &pool.slots {
                for cell in class_slots {
                    for buf in [&cell.gate, &cell.gate_bias, &cell.gate_extra, &cell.up_extra, &cell.down_extra] {
                        if let Some(b) = buf.clone() {
                            if !b.is_empty_alloc() {
                                let _ = backend.free_buffer(b);
                            }
                        }
                    }
                    for b in [&cell.up, &cell.down] {
                        if !b.is_empty_alloc() {
                            let _ = backend.free_buffer(b.clone());
                        }
                    }
                    for b in [&cell.up_bias, &cell.down_bias] {
                        if let Some(b) = b.clone() {
                            if !b.is_empty_alloc() {
                                let _ = backend.free_buffer(b);
                            }
                        }
                    }
                }
            }
        }
        drop(pool_guard);
        for layer in 0..weights.layers.len() {
            self.refresh_helper_layer_slot_of(&weights, layer);
        }
    }

    /// Refresh one layer's helper slot view from the policy (after a helper
    /// promotion applied or emptied).
    pub(super) fn refresh_helper_layer_slot_of(&self, weights: &DeviceModelWeights, layer: usize) {
        let Some(dm) = weights.layers[layer].moe.as_ref() else { return };
        let Some(slots) = dm.slots.as_ref() else { return };
        let Some(pos) = self.gpu_policy_pos_of(layer) else { return };
        let Some(shared) = self.gpu_experts() else { return };
        let policy = shared.policy.lock().unwrap_or_else(|e| e.into_inner());
        let mut view = slots.helper_slot_of.lock().unwrap_or_else(|e| e.into_inner());
        for (e, cell) in view.iter_mut().enumerate() {
            *cell = policy.helper_slot_of(crate::gpu_expert_cache::ExpertKey { layer: pos, expert: e });
        }
    }
}

impl RustDecoder {
    /// The grouped helper batch: one rows upload, the ids/weights
    /// uploads and grouped kernels over the helper tables, one download.
    /// Before: per helper expert - one rows upload, one gated run (3+ kernel
    /// launches) and one scatter per expert: for E helper experts, E uploads,
    /// E gated runs and E scatters. After: 3 uploads (rows, ids, weights),
    /// 2-3 grouped launches (fused gate+up or separate, down) and one combine.
    /// The router weights ride the ids/weights buffers (`input_scaled` kernels
    /// fold them in; otherwise the combine applies them), exactly like the
    /// primary grouped rows. Returns host partial sums and the byte counts.
    #[allow(clippy::too_many_arguments)]
    fn helper_batch_grouped(
        &self,
        layer_idx: usize,
        moe: &Moe,
        dm: &DeviceMoe,
        routed: &[Vec<(usize, f32)>],
        helper_experts: &[usize],
        host_in: &[f32],
        rows: usize,
        backend: &Arc<dyn crate::backend::Backend>,
        stream: &mut Box<dyn crate::backend::Stream>,
        scratch: &mut crate::backend::BufferPool,
    ) -> Result<(Vec<f32>, u64, u64), String> {
        let err = |e: crate::backend::BackendError| e.to_string();
        let hidden = self.cfg.hidden;
        let cfg = self.cfg.moe.as_ref().ok_or("MoE layer without MoE configuration")?;
        let mode = self.device_glu_mode(layer_idx).ok_or("expert helper layer without a device GLU mode")?;
        let tables = dm.helper_tables.as_ref().ok_or("expert helper layer without helper tables")?;
        let (gate_tbl, up_tbl, down_tbl) = (tables.0.as_ref(), &tables.1, &tables.2);
        let experts = moe.experts.len().max(1);
        let k = cfg.used;
        let ff = dm.helper_ff;
        let kinds = dm.helper_kinds;
        if ff == 0 {
            return Err("expert helper layer without a width".into());
        }
        // Ids/weights per token (padded like the primary grouped rows): only
        // helper experts appear - every other pair is dropped by the sort's
        // mask, which names exactly the helper residents.
        let helper_set: std::collections::HashSet<usize> = helper_experts.iter().copied().collect();
        let mut by_token: Vec<Vec<(i32, f32)>> = vec![Vec::new(); rows];
        for &e in helper_experts {
            if let Some(assigned) = routed.get(e) {
                for &(tok, w) in assigned {
                    if tok < rows {
                        by_token[tok].push((e as i32, w));
                    }
                }
            }
        }
        let mut ids_h: Vec<i32> = Vec::with_capacity(rows * k);
        let mut w_h: Vec<f32> = Vec::with_capacity(rows * k);
        for row in by_token.iter_mut() {
            row.sort_by_key(|&(e, _)| e);
            while row.len() < k {
                row.push((0, 0.0));
            }
            for &(e, w) in row.iter() {
                ids_h.push(e);
                w_h.push(w);
            }
            let _ = &helper_set;
        }
        let pairs = ids_h.len();
        if pairs == 0 {
            return Ok((vec![0.0f32; rows * hidden], 0, 0));
        }
        let mask: Vec<bool> = (0..experts).map(|e| helper_set.contains(&e)).collect();
        let block = crate::backend::moe::moe_block_for(pairs, experts);
        let (sorted_b, blocks_b, post_b) = crate::backend::moe::moe_sort_bytes(pairs, experts, block);
        let sort = crate::backend::MoeSort {
            sorted: scratch.acquire(sorted_b).map_err(err)?,
            block_expert: scratch.acquire(blocks_b).map_err(err)?,
            post: scratch.acquire(post_b).map_err(err)?,
            pairs,
            block,
            max_blocks: blocks_b / 4,
        };
        let mut sort = sort;
        stream.moe_align_masked_host(&ids_h, &mask, &mut sort).map_err(err)?;
        // One rows upload for the whole layer; input-scaled layers fold the
        // router weights in the grouped kernel (the weights buffer above),
        // exactly like the primary grouped rows.
        let mut x = scratch.acquire(rows * hidden * 4).map_err(err)?;
        stream.upload(&mut x, cast_f32_to_u8(host_in)).map_err(err)?;
        let mut bytes_in = (rows * hidden * 4) as u64;
        let mut ids = scratch.acquire(pairs * 4).map_err(err)?;
        let id_bytes: Vec<u8> = ids_h.iter().flat_map(|v| v.to_le_bytes()).collect();
        stream.upload(&mut ids, &id_bytes).map_err(err)?;
        bytes_in += (pairs * 4) as u64;
        let mut weights = scratch.acquire(pairs * 4).map_err(err)?;
        stream.upload(&mut weights, cast_f32_to_u8(&w_h)).map_err(err)?;
        bytes_in += (pairs * 4) as u64;
        let mut act = scratch.acquire(pairs * ff * 4).map_err(err)?;
        let mut y = scratch.acquire(pairs * hidden * 4).map_err(err)?;
        stream.zero_buffer(&mut y).map_err(err)?;
        let mut out = scratch.acquire(rows * hidden * 4).map_err(err)?;
        let same_scales = dm.helper_scale_tables.0.is_some() == dm.helper_scale_tables.1.is_some()
            && moe.experts.first().is_some_and(|e| e.gate.as_ref().is_none_or(|g| g.scale == e.up.scale));
        let fuse = gate_tbl.is_some()
            && kinds[0] == kinds[1]
            && dm.helper_bias_tables.0.is_some() == dm.helper_bias_tables.1.is_some()
            && same_scales
            && matches!(mode, GluMode::Swiglu | GluMode::Geglu | GluMode::SwigluOai(..) | GluMode::Clamped(crate::backend::ClampedGlu::Situ(..)));
        let glu = match mode {
            GluMode::Swiglu => crate::backend::MoeGlu { mode: 0, alpha: 0.0, limit: 0.0 },
            GluMode::Geglu => crate::backend::MoeGlu { mode: 1, alpha: 0.0, limit: 0.0 },
            GluMode::SwigluOai(alpha, limit) => crate::backend::MoeGlu { mode: 2, alpha, limit },
            GluMode::Clamped(crate::backend::ClampedGlu::Situ(alpha, limit)) => crate::backend::MoeGlu { mode: 3, alpha, limit },
            _ => crate::backend::MoeGlu { mode: 0, alpha: 0.0, limit: 0.0 },
        };
        let mut temps: Vec<crate::backend::DeviceBuffer> = Vec::new();
        if fuse {
            stream
                .moe_grouped_linear(crate::backend::MoeGrouped {
                    out: &mut act,
                    x: &x,
                    table: gate_tbl.expect("gate table"),
                    table_up: Some(up_tbl),
                    bias: dm.helper_bias_tables.0.as_ref(),
                    bias_up: dm.helper_bias_tables.1.as_ref(),
                    w_scales: dm.helper_scale_tables.0.as_ref().or(dm.helper_scale_tables.1.as_ref()),
                    input_weights: cfg.input_scaled.then_some(&weights),
                    sort: &sort,
                    quant_type: kinds[0],
                    rows: ff,
                    cols: hidden,
                    x_div: k,
                    glu: Some(glu),
                })
                .map_err(err)?;
        } else if let Some(gt) = gate_tbl {
            let mut gate = scratch.acquire(pairs * ff * 4).map_err(err)?;
            let mut up = scratch.acquire(pairs * ff * 4).map_err(err)?;
            for (obuf, table, bias, scales, quant) in [
                (&mut gate, gt, &dm.helper_bias_tables.0, &dm.helper_scale_tables.0, kinds[0]),
                (&mut up, up_tbl, &dm.helper_bias_tables.1, &dm.helper_scale_tables.1, kinds[1]),
            ] {
                stream
                    .moe_grouped_linear(crate::backend::MoeGrouped {
                        out: obuf,
                        x: &x,
                        table,
                        table_up: None,
                        bias: bias.as_ref(),
                        bias_up: None,
                        w_scales: scales.as_ref(),
                        input_weights: cfg.input_scaled.then_some(&weights),
                        sort: &sort,
                        quant_type: quant,
                        rows: ff,
                        cols: hidden,
                        x_div: k,
                        glu: None,
                    })
                    .map_err(err)?;
            }
            Self::device_glu(&mut **stream, mode, &mut act, &gate, &up)?;
            temps.extend([gate, up]);
        } else {
            let mut up = scratch.acquire(pairs * ff * 4).map_err(err)?;
            stream
                .moe_grouped_linear(crate::backend::MoeGrouped {
                    out: &mut up,
                    x: &x,
                    table: up_tbl,
                    table_up: None,
                    bias: dm.helper_bias_tables.1.as_ref(),
                    bias_up: None,
                    w_scales: dm.helper_scale_tables.1.as_ref(),
                    input_weights: cfg.input_scaled.then_some(&weights),
                    sort: &sort,
                    quant_type: kinds[1],
                    rows: ff,
                    cols: hidden,
                    x_div: k,
                    glu: None,
                })
                .map_err(err)?;
            stream.activation(&mut act, &up, act_code(self.cfg.activation)).map_err(err)?;
            temps.push(up);
        }
        stream
            .moe_grouped_linear(crate::backend::MoeGrouped {
                out: &mut y,
                x: &act,
                table: down_tbl,
                table_up: None,
                bias: dm.helper_bias_tables.2.as_ref(),
                bias_up: None,
                w_scales: dm.helper_scale_tables.2.as_ref(),
                input_weights: None,
                sort: &sort,
                quant_type: kinds[2],
                rows: hidden,
                cols: ff,
                x_div: 1,
                glu: None,
            })
            .map_err(err)?;
        stream
            .moe_combine_ex(&mut out, &y, (!cfg.input_scaled).then_some(&weights), None, None, rows, k, hidden)
            .map_err(err)?;
        temps.extend([act, y, x, ids, weights, sort.sorted, sort.block_expert, sort.post]);
        for b in temps {
            scratch.recycle(b);
        }
        let mut host_out = vec![0.0f32; rows * hidden];
        stream.download(cast_f32_to_u8_mut(&mut host_out), &out).map_err(err)?;
        let bytes_out = (rows * hidden * 4) as u64;
        scratch.recycle(out);
        let _ = backend;
        Ok((host_out, bytes_in, bytes_out))
    }
}
