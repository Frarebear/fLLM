//! Elastic VRAM planning (pure, no device calls): how the expert slots are grouped
//! into releasable segments, and which segments a shrink or a grow takes.
//!
//! The slot pool's buffers are separate allocations per slot (see
//! `rust_decoder::hot_experts`), so a segment can be given back by freeing its
//! slots' buffers: nothing about the device addresses of the slots that stay
//! changes, and the pointer tables of the released experts are rewritten to
//! null through the same table-rewrite path a promotion uses. The alternative,
//! CUDA virtual memory (`cuMemCreate`/`cuMemMap` over one reserved range, as
//! Strata does), buys stable addresses across a shrink/grow cycle; here the
//! tables are rewritten on every promotion already, so stable addresses buy
//! nothing, and separate allocations work on every backend through the one
//! allocation call. The caller (`RustDecoder::resize_expert_slots`) frees and
//! reallocates; this module only decides.
//!
//! The reserve contract follows Strata's `POST /v1/vram` (docs/VRAM_ELASTIC.md,
//! MIT licence; see THIRD_PARTY.md): the caller asks for a number of MiB to keep
//! free, segments are released whole until the shortfall is covered or the
//! floor is reached, and the call reports what it actually did (a reserve the
//! floor prevents is a partial success, never an error).

/// Bytes of slot buffers in one segment (the last segment of the pool and a
/// segment holding a single slot larger than this may differ).
pub const SEGMENT_BYTES: u64 = 512 << 20;

/// Segment size in force (tests may shrink it: a tiny model's whole pool is far
/// below the production segment size).
pub fn segment_bytes() -> u64 {
    SEGMENT_OVERRIDE.lock().map_or(SEGMENT_BYTES, |slot| slot.unwrap_or(SEGMENT_BYTES))
}

static SEGMENT_OVERRIDE: std::sync::Mutex<Option<u64>> = std::sync::Mutex::new(None);

/// Force the segment size for the rest of the process (tests only).
pub fn set_segment_bytes_for_test(bytes: u64) {
    if let Ok(mut slot) = SEGMENT_OVERRIDE.lock() {
        *slot = Some(bytes);
    }
}

/// Slots that always stay mapped, however large the reserve: the pool never
/// shrinks below this many slots (or below the whole pool when it is smaller).
pub const FLOOR_SLOTS: usize = 128;

/// One run of consecutive pool slots forming a releasable segment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Segment {
    /// First global pool slot of the segment.
    pub first_slot: usize,
    /// Number of pool slots in the segment.
    pub slot_count: usize,
    /// Device bytes of the segment's slot buffers (gate+up+down; bias and extra
    /// buffers ride along when their slot is released).
    pub bytes: u64,
}

/// Group global slots `0..slot_class.len()` into segments: consecutive slots
/// accumulate until adding the next would pass `SEGMENT_BYTES` (a single slot
/// larger than a segment forms a segment of its own). `class_bytes[class]` is
/// the byte size of one slot of that class.
pub fn segments_for(class_bytes: &[u64], slot_class: &[usize]) -> Vec<Segment> {
    let mut out: Vec<Segment> = Vec::new();
    let mut first = 0usize;
    let mut bytes = 0u64;
    for (slot, &class) in slot_class.iter().enumerate() {
        let b = class_bytes.get(class).copied().unwrap_or(0);
        if slot > first && bytes + b > segment_bytes() {
            out.push(Segment { first_slot: first, slot_count: slot - first, bytes });
            first = slot;
            bytes = 0;
        }
        bytes += b;
    }
    if first < slot_class.len() {
        out.push(Segment { first_slot: first, slot_count: slot_class.len() - first, bytes });
    }
    out
}

/// Which live segments to release so that at least `need_bytes` are freed:
/// coldest first (the summed decayed counts of a segment's residents, so the
/// experts the shrink costs least speed are the ones that go), ties to the
/// larger segment and then to the later one. A segment is skipped when
/// releasing it would take the live slot count below `floor_slots` (a smaller
/// segment may still fit). An empty segment (no resident) scores 0 and goes
/// first. Stops as soon as `need_bytes` is covered; releasing more would only
/// slow the model for nothing.
pub fn plan_shrink(segments: &[Segment], live: &[bool], seg_resident_counts: &[f64], live_slots: usize, floor_slots: usize, need_bytes: u64) -> Vec<usize> {
    if need_bytes == 0 || segments.is_empty() {
        return Vec::new();
    }
    let mut order: Vec<usize> = (0..segments.len()).filter(|&i| live.get(i).copied().unwrap_or(false)).collect();
    order.sort_by(|&a, &b| {
        let ca = seg_resident_counts.get(a).copied().unwrap_or(0.0);
        let cb = seg_resident_counts.get(b).copied().unwrap_or(0.0);
        ca.total_cmp(&cb)
            .then_with(|| segments[b].bytes.cmp(&segments[a].bytes))
            .then_with(|| b.cmp(&a))
    });
    let mut release = Vec::new();
    let mut freed = 0u64;
    let mut remaining = live_slots;
    for i in order {
        if freed >= need_bytes {
            break;
        }
        if remaining.saturating_sub(segments[i].slot_count) < floor_slots {
            continue;
        }
        release.push(i);
        freed += segments[i].bytes;
        remaining -= segments[i].slot_count;
    }
    release
}

/// Which released segments to map again with `budget_bytes` of free device
/// memory: in segment order, a segment is taken when it fits the budget that
/// is left (a segment that does not fit is skipped, a later smaller one may),
/// because segments are mapped whole or not at all.
pub fn plan_grow(segments: &[Segment], live: &[bool], budget_bytes: u64) -> Vec<usize> {
    let mut out = Vec::new();
    let mut left = budget_bytes;
    for (i, seg) in segments.iter().enumerate() {
        if live.get(i).copied().unwrap_or(false) {
            continue;
        }
        if seg.bytes <= left {
            out.push(i);
            left -= seg.bytes;
        }
    }
    out
}

/// The floor in force for a pool of `total_slots` slots.
pub fn floor_slots(total_slots: usize) -> usize {
    let floor = FLOOR_OVERRIDE.lock().map_or(FLOOR_SLOTS, |slot| slot.unwrap_or(FLOOR_SLOTS));
    floor.min(total_slots)
}

static FLOOR_OVERRIDE: std::sync::Mutex<Option<usize>> = std::sync::Mutex::new(None);

/// Force the floor for the rest of the process (tests only: a tiny model's pool is
/// far below the production floor, so its tests name their own).
pub fn set_floor_for_test(slots: usize) {
    if let Ok(mut slot) = FLOOR_OVERRIDE.lock() {
        *slot = Some(slots);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seg(first_slot: usize, slot_count: usize, bytes: u64) -> Segment {
        Segment { first_slot, slot_count, bytes }
    }

    /// Pin the production defaults for this test: the segment size and the floor
    /// are process-wide test overrides (the decoder's elastic tests set them to
    /// tiny values), so a planner test that assumes 512 MiB segments and the
    /// 128-slot floor must restore them itself or it races the decoder tests.
    /// Returns the guard that serializes against those tests for the whole test.
    fn production_defaults() -> std::sync::MutexGuard<'static, ()> {
        let guard = crate::gpu_expert_cache::test_lock();
        set_segment_bytes_for_test(SEGMENT_BYTES);
        set_floor_for_test(FLOOR_SLOTS);
        guard
    }

    #[test]
    fn segments_group_consecutive_slots_by_bytes() {
        let _guard = production_defaults();
        // 4 slots of 256 MiB: two per segment.
        let got = segments_for(&[256 << 20], &[0, 0, 0, 0]);
        assert_eq!(got, vec![seg(0, 2, 512 << 20), seg(2, 2, 512 << 20)]);
        // Mixed classes: [100, 100, 400, 100] MiB -> [100+100], [400+100]: a segment
        // stops before the next slot would pass the 512 MiB segment size.
        let got = segments_for(&[100 << 20, 400 << 20], &[0, 0, 1, 0]);
        assert_eq!(got, vec![seg(0, 2, 200 << 20), seg(2, 2, 500 << 20)]);
        // One slot bigger than a segment forms its own segment.
        let got = segments_for(&[2 << 30, 1], &[0, 1, 1]);
        assert_eq!(got[0], seg(0, 1, 2 << 30));
        assert_eq!(got[1].first_slot, 1);
        assert_eq!(segments_for(&[1], &[]), Vec::<Segment>::new());
        assert_eq!(segments_for(&[], &[0]), vec![seg(0, 1, 0)]);
    }

    #[test]
    fn shrink_takes_the_coldest_segments_until_the_need_is_met() {
        let segments = vec![seg(0, 10, 100), seg(10, 10, 100), seg(20, 10, 100), seg(30, 10, 100)];
        let live = vec![true, true, true, true];
        // Segment 1 is coldest, then 2; the need is met after two.
        let got = plan_shrink(&segments, &live, &[30.0, 1.0, 5.0, 9.0], 40, 0, 150);
        assert_eq!(got, vec![1, 2]);
        // Nothing to free: nothing released.
        assert_eq!(plan_shrink(&segments, &live, &[0.0; 4], 40, 0, 0), Vec::<usize>::new());
        // Released segments are not released twice.
        let live = vec![true, false, true, true];
        let got = plan_shrink(&segments, &live, &[30.0, 0.0, 5.0, 9.0], 30, 0, 1000);
        assert_eq!(got, vec![2, 3, 0]);
    }

    #[test]
    fn shrink_never_goes_below_the_floor() {
        let _guard = production_defaults();
        let segments = vec![seg(0, 100, 100), seg(100, 100, 100), seg(200, 28, 28)];
        let live = vec![true, true, true];
        // Floor 128 of 228: the coldest segment (seg 2, 28 slots) goes first, leaving
        // 200; releasing either 100-slot segment next would leave 100, below the
        // floor, so both are skipped and only seg 2 is released.
        let got = plan_shrink(&segments, &live, &[5.0, 1.0, 0.0], 228, 128, 1000);
        assert_eq!(got, vec![2]);
        // A pool smaller than the floor releases nothing.
        let got = plan_shrink(&segments, &live, &[0.0; 3], 228, floor_slots(228), 1000);
        assert!(!got.is_empty());
        let small = vec![seg(0, 50, 50)];
        assert_eq!(plan_shrink(&small, &[true], &[0.0], 50, floor_slots(50), 1000), Vec::<usize>::new());
        assert_eq!(floor_slots(50), 50);
        assert_eq!(floor_slots(5000), FLOOR_SLOTS);
    }

    #[test]
    fn shrink_ties_go_to_the_larger_then_the_later_segment() {
        let segments = vec![seg(0, 10, 100), seg(10, 10, 300), seg(20, 10, 300)];
        let got = plan_shrink(&segments, &[true, true, true], &[0.0, 0.0, 0.0], 30, 0, 300);
        assert_eq!(got, vec![2]);
    }

    #[test]
    fn grow_takes_released_segments_that_fit_the_budget() {
        let _guard = production_defaults();
        let segments = vec![seg(0, 10, 100), seg(10, 10, 500), seg(20, 10, 100), seg(30, 10, 100)];
        let live = vec![false, false, true, false];
        // Budget 250: segment 0 (100) and segment 3 (100) fit; segment 1 (500) is skipped.
        assert_eq!(plan_grow(&segments, &live, 250), vec![0, 3]);
        assert_eq!(plan_grow(&segments, &live, 0), Vec::<usize>::new());
        assert_eq!(plan_grow(&segments, &[true, true, true, true], 1 << 20), Vec::<usize>::new());
        // Budget 600 in segment order: 0 (100) then 1 (500) exactly fill it; 3 no
        // longer fits (the same rule grow_is_in_segment_order pins).
        assert_eq!(plan_grow(&segments, &live, 600), vec![0, 1]);
    }

    #[test]
    fn grow_is_in_segment_order() {
        let segments = vec![seg(0, 10, 100), seg(10, 10, 500), seg(20, 10, 100), seg(30, 10, 100)];
        let live = vec![false, false, true, false];
        // Budget 600: segments 0, 1 and 3 fit in order (100 + 500 = 600, then 3 no longer fits).
        assert_eq!(plan_grow(&segments, &live, 600), vec![0, 1]);
        assert_eq!(plan_grow(&segments, &live, 700), vec![0, 1, 3]);
    }
}
