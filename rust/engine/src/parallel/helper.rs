//! A second device as an expert helper for mixture-of-experts models (docs/multi-gpu.md,
//! "expert helper"): the primary device keeps attention, routers, norms, the KV cache and
//! the hottest experts, a second device holds further experts and computes them there.
//! This module is the pure part: the switch, the slot split between the two caches, the
//! measured gate that switches a helper off when it does not pay, and the counters the
//! executor (`parallel/helper_exec.rs`) and `/metrics` read. No device code lives here.
//!
//! The split rule shapes and the disjoint ownership (one expert, one owner: primary,
//! helper or the processor) follow Strata's helper caches (docs/SECOND_GPU.md in
//! https://github.com/niko1221/strata, MIT licence; see THIRD_PARTY.md). No source text
//! is taken; the prices and rules here are fLLM's own (the hot-expert policy prices and
//! the timings the helper executor measures).
//!
//! `auto` stays off for this mode until a measurement on real hardware shows a gain
//! (the same rule as the other device paths that never ran on a multi-card machine):
//! an explicit device or `on` engages it, `auto` plans no helper slots and says so.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

/// The `--moe-expert-helper` switch. The helper device is a `--device` style spec
/// (`cuda:1`, `vulkan:1`); the primary device of the run is always the `--device` one,
/// the helper is the second spec. A bare `on` picks the next device of the primary's
/// backend (or errors at start when there is none, naming the reason: an explicit
/// request never falls back silently). A bare number is a slot count on that picked
/// device. The same device as the primary is allowed: it then holds a second slot pool
/// with its own budget on the one card (two backends, separate budgets), which is how
/// the mode is proven on a one-card machine.
#[derive(Clone, Debug, PartialEq)]
pub enum HelperSwitch {
    /// No helper: the hot-expert pool of the primary is the only device cache.
    Off,
    /// The default. Plans no helper until a card measurement shows a gain; the start
    /// log says so (see [`HelperSwitch::auto_note`]).
    Auto,
    /// Engage the helper on `device` (`None`: picked next to the primary), optionally
    /// capped at `slots` experts (`None`: as many as the split leaves).
    On { device: Option<String>, slots: Option<usize> },
}

impl HelperSwitch {
    pub fn is_on(&self) -> bool {
        matches!(self, HelperSwitch::On { .. })
    }

    /// Why `auto` engages nothing. One sentence, shared by the start log and the docs.
    pub fn auto_note() -> &'static str {
        "the expert helper stays off under auto until a measurement on two real cards shows a gain; name a device to use it (--moe-expert-helper cuda:1)"
    }
}

/// Parse `off`, `auto`, `on`, a device spec (`cuda:1`), a slot count (`4096`), or a
/// device spec with a slot count (`cuda:1:4096` is not accepted because the spec has
/// its own colon; use `cuda:1` for the device and let the split size it, or a bare
/// number for the count on the picked device).
pub fn parse_switch(text: &str) -> Result<HelperSwitch, String> {
    let t = text.trim().to_ascii_lowercase();
    match t.as_str() {
        "" | "auto" => return Ok(HelperSwitch::Auto),
        "off" | "none" | "disabled" => return Ok(HelperSwitch::Off),
        "on" => return Ok(HelperSwitch::On { device: None, slots: None }),
        _ => {}
    }
    if let Ok(n) = t.parse::<usize>() {
        if n == 0 {
            return Err(format!("invalid --moe-expert-helper value '{text}' (use off, auto, on, a device such as cuda:1, or a slot count)"));
        }
        return Ok(HelperSwitch::On { device: None, slots: Some(n) });
    }
    // A device spec must parse as one (`backend` or `backend:N`) with a known
    // kind (the set `devices::create_backend` accepts); anything else is a typo
    // the start would only find after the primary device is already opening.
    let spec = crate::devices::parse_spec(&t).map_err(|e| format!("invalid --moe-expert-helper value '{text}': {e} (use off, auto, on, a device such as cuda:1, or a slot count)"))?;
    let kind_ok = matches!(
        spec.kind.as_str(),
        "cpu" | "cuda" | "vulkan" | "vulkan-native" | "metal" | "metal-native" | "hip" | "rocm" | "sycl" | "xpu" | "npu" | "openvino" | "tpu" | "dx12" | "opengl" | "gl" | "gpu" | "wgpu"
    ) || spec.kind.starts_with("wgpu-");
    if !kind_ok {
        return Err(format!("invalid --moe-expert-helper value '{text}' (unknown device kind '{}'; use off, auto, on, a device such as cuda:1, or a slot count)", spec.kind));
    }
    Ok(HelperSwitch::On { device: Some(t), slots: None })
}

static VALUE: Mutex<Option<HelperSwitch>> = Mutex::new(None);
static TEST_VALUE: Mutex<Option<HelperSwitch>> = Mutex::new(None);

/// The switch in force: a test override, else the command line, else
/// `FLLM_MOE_EXPERT_HELPER`, else `auto`.
pub fn switch() -> HelperSwitch {
    if let Ok(slot) = TEST_VALUE.lock() {
        if let Some(v) = slot.as_ref() {
            return v.clone();
        }
    }
    if let Some(s) = VALUE.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
        return s.clone();
    }
    match std::env::var("FLLM_MOE_EXPERT_HELPER") {
        Ok(v) => parse_switch(&v).unwrap_or(HelperSwitch::Auto),
        Err(_) => HelperSwitch::Auto,
    }
}

/// Set the switch from the command line (`--moe-expert-helper`); it wins over the environment.
pub fn configure(value: HelperSwitch) {
    *VALUE.lock().unwrap_or_else(|e| e.into_inner()) = Some(value);
}

/// Force the choice in a test. Tests that set process-wide settings take the common test lock.
#[cfg(test)]
pub(crate) fn set_for_test(value: HelperSwitch) {
    if let Ok(mut slot) = TEST_VALUE.lock() {
        *slot = Some(value);
    }
}

/// The split of the routed experts between the primary cache and the helper cache.
///
/// Both budgets are byte budgets for expert slots (what is left of each device after
/// everything else is placed); `avg_expert_bytes` is the device size of one expert.
/// The split follows the free memory of each card and its measured speed, never a
/// fixed ratio:
///
/// * the total number of resident experts is capped by both budgets together and by
///   the expert total;
/// * the share of the slots each device gets is weighted by budget x speed, so a
///   bigger or faster card holds more of the set, and a card whose speed is unknown
///   (`<= 0`) or not above the processor's expert-read rate ([`CPU_EXPERT_READ_GBS`],
///   the FLOOR.md single-thread read rate the host miss price is built on) gets
///   nothing: a helper that cannot beat reading the expert on the processor (plus its
///   compute) carries no slot, because its rows would still wait for the processor
///   part of the layer or pay a slower transfer than the expert costs on the host.
///   The execution gate (below) switches a running helper off on the same judgement
///   with measured times.
///
/// Returns `(primary_slots, helper_slots)`. Deterministic for given inputs.
pub fn plan_split(
    primary_budget_bytes: u64,
    helper_budget_bytes: u64,
    avg_expert_bytes: u64,
    total_experts: usize,
    primary_speed_gbs: f64,
    helper_speed_gbs: f64,
) -> (usize, usize) {
    if avg_expert_bytes == 0 || total_experts == 0 {
        return (0, 0);
    }
    let cap_primary = ((primary_budget_bytes / avg_expert_bytes) as usize).min(total_experts);
    let cap_helper = if helper_pays_by_speed(helper_speed_gbs) {
        ((helper_budget_bytes / avg_expert_bytes) as usize).min(total_experts)
    } else {
        0
    };
    let cap_total = (cap_primary + cap_helper).min(total_experts);
    if cap_helper == 0 || cap_total == 0 {
        return (cap_primary.min(cap_total), 0);
    }
    // Speed-weighted share of the combined cap, bounded by each card's byte cap.
    let wp = (primary_budget_bytes as f64) * primary_speed_gbs.max(0.0).max(1.0);
    let wh = (helper_budget_bytes as f64) * helper_speed_gbs.max(0.0);
    let share_h = if wp + wh > 0.0 { wh / (wp + wh) } else { 0.0 };
    let mut helper = ((cap_total as f64) * share_h).round() as usize;
    helper = helper.min(cap_helper);
    let mut primary = (cap_total - helper).min(cap_primary);
    // Whatever the primary byte cap could not take is offered to the helper (its cap
    // still bounds it); then whatever the helper could not take goes back to the
    // primary. The combined resident count stays cap_total throughout.
    helper = helper.min(cap_total - primary).min(cap_helper);
    primary = (cap_total - helper).min(cap_primary);
    helper = (cap_total - primary).min(cap_helper);
    (primary, helper)
}

/// Processor expert-read rate in GB/s (the single-thread read rate of FLOOR.md, the
/// rate the host miss price of the hot-expert policy is built on). A helper device
/// slower than this cannot beat computing the expert on the processor from the mapping.
pub const CPU_EXPERT_READ_GBS: f64 = 8.8;

/// Whether a device of `speed_gbs` (reported or measured weight-read bandwidth) can
/// carry helper experts at all: known, and above the processor read rate.
pub fn helper_pays_by_speed(speed_gbs: f64) -> bool {
    speed_gbs.is_finite() && speed_gbs > CPU_EXPERT_READ_GBS
}

/// Serve-side helper budget reserve: bytes left free on the helper card beyond its
/// slot pool (driver context and workspaces, the same order as the primary plan's
/// overhead reserve).
pub const HELPER_RESERVE_BYTES: u64 = 512 << 20;

/// The slot counts of a same-card helper (two backends, separate budgets on one
/// device): the one budget of the card caps both pools together, and the split
/// follows the speed weight (equal speeds split the cap by budget share, which for
/// one card is half and half), never beyond the cap.
pub fn plan_split_same_device(budget_bytes: u64, avg_expert_bytes: u64, total_experts: usize, primary_speed_gbs: f64, helper_speed_gbs: f64) -> (usize, usize) {
    if !helper_pays_by_speed(helper_speed_gbs) {
        let cap = budget_bytes.checked_div(avg_expert_bytes).map_or(0, |n| (n as usize).min(total_experts));
        return (cap, 0);
    }
    // The one budget caps both pools together: each side may take at most half
    // of it in bytes, and their slots together at most the whole budget's worth.
    plan_split(budget_bytes / 2, budget_bytes / 2, avg_expert_bytes, total_experts, primary_speed_gbs, helper_speed_gbs)
}

/// The measured gate: a helper whose rows do not shorten the layer is switched off
/// by itself (with a log line from the caller). The gate compares, over a sliding
/// window of helper batches, the measured helper time (transfer in, compute and
/// transfer back, as the executor measures the whole helper side of a layer) with
/// what the same rows would cost on the processor (the hot-expert policy's host
/// miss price over the same expert bytes and rows, read by the caller). While the
/// helper is slower by the safety factor, or its measured time grows past the
/// processor price it replaces, the gate closes; it reopens only through an
/// explicit switch change (the caller re-arms it), never on wall-clock luck: a
/// closed gate stays closed for the rest of the run, so a seeded request never
/// changes its text with the clock (the executor records the gate state with the
/// layer and a seeded sampled request reads fixed prices, see the executor).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gate {
    /// Helper seconds measured over the window.
    pub helper_s: f64,
    /// Processor seconds the same rows/bytes would have taken over the window.
    pub cpu_s: f64,
    /// Helper batches measured in the window.
    pub batches: u64,
}

impl Gate {
    pub const fn new() -> Self {
        Gate { helper_s: 0.0, cpu_s: 0.0, batches: 0 }
    }

    /// Fold one measured helper batch into the window.
    pub fn observe(&mut self, helper_s: f64, cpu_s: f64) {
        if helper_s.is_finite() && helper_s >= 0.0 {
            self.helper_s += helper_s;
        }
        if cpu_s.is_finite() && cpu_s >= 0.0 {
            self.cpu_s += cpu_s;
        }
        self.batches += 1;
    }

    /// Whether the helper pays on the measurements so far: at least
    /// [`GATE_MIN_BATCHES`] batches, both sides measured, and the helper time below
    /// the processor price by [`GATE_SAFETY`]. Before the first measurement the
    /// gate is open (an unmeasured helper is given its batches to prove itself);
    /// the switch-off happens only on evidence.
    pub fn pays(&self) -> bool {
        if self.batches < GATE_MIN_BATCHES || self.cpu_s <= 0.0 {
            return true;
        }
        self.helper_s <= self.cpu_s / GATE_SAFETY
    }

    /// Whether the gate has evidence to judge with.
    pub fn judged(&self) -> bool {
        self.batches >= GATE_MIN_BATCHES && self.cpu_s > 0.0 && self.helper_s > 0.0
    }
}

impl Default for Gate {
    fn default() -> Self {
        Gate::new()
    }
}

/// Batches of evidence the gate needs before it may switch a helper off.
pub const GATE_MIN_BATCHES: u64 = 8;
/// The helper must beat the processor price by this factor.
pub const GATE_SAFETY: f64 = 1.25;

/// Process-wide helper accounting: rows and bytes per device, helper batches, the
/// measured times and the switch-offs. The counters are the proof that a measurement
/// ran the helper (a time beside a counter of zero proves nothing) and what
/// `/metrics` shows. They never grow state with the number of tokens: flat counters
/// plus the helper device label (set once at load).
#[derive(Default)]
struct Counters {
    enabled: AtomicBool,
    off_reason: Mutex<Option<String>>,
    device: Mutex<Option<String>>,
    batches: AtomicU64,
    rows_primary: AtomicU64,
    rows_helper: AtomicU64,
    rows_cpu: AtomicU64,
    bytes_primary: AtomicU64,
    bytes_helper: AtomicU64,
    bytes_helper_in: AtomicU64,
    bytes_helper_out: AtomicU64,
    helper_nanos: AtomicU64,
    cpu_nanos: AtomicU64,
    failures: AtomicU64,
    fallbacks: AtomicU64,
    switch_offs: AtomicU64,
    slots_primary: AtomicU64,
    slots_helper: AtomicU64,
}

fn counters() -> &'static Counters {
    static C: OnceLock<Counters> = OnceLock::new();
    C.get_or_init(Counters::default)
}

/// Record the helper device and its slot count at load (once per run; a second
/// load replaces the label, the counters keep counting the process).
pub fn note_loaded(device: &str, slots_primary: usize, slots_helper: usize) {
    let c = counters();
    c.enabled.store(slots_helper > 0, Ordering::Relaxed);
    *c.device.lock().unwrap_or_else(|e| e.into_inner()) = Some(device.to_string());
    *c.off_reason.lock().unwrap_or_else(|e| e.into_inner()) = None;
    c.slots_primary.store(slots_primary as u64, Ordering::Relaxed);
    c.slots_helper.store(slots_helper as u64, Ordering::Relaxed);
}

/// The gate verdict for one process: once switched off, the helper stays off (see
/// [`Gate`]); the executor reads this before every helper batch.
pub fn helper_enabled() -> bool {
    counters().enabled.load(Ordering::Relaxed)
}

/// Switch the helper off for the rest of the run and count it (the caller logs the
/// line once; this is the state the executor and the metrics read).
pub fn note_switched_off(reason: &str) {
    let c = counters();
    if c.enabled.swap(false, Ordering::Relaxed) {
        c.switch_offs.fetch_add(1, Ordering::Relaxed);
        *c.off_reason.lock().unwrap_or_else(|e| e.into_inner()) = Some(reason.to_string());
    }
}

/// Re-arm the helper (a new load, or a test setting a fresh switch). Clears the
/// off state; the counters keep their totals (the snapshot shows both).
pub fn note_rearmed() {
    let c = counters();
    c.enabled.store(true, Ordering::Relaxed);
    *c.off_reason.lock().unwrap_or_else(|e| e.into_inner()) = None;
}

/// One helper batch: rows and expert bytes on each side it touched, the bytes sent
/// to and returned from the helper, and the measured times (helper side as a whole,
/// and the processor price of the same work for the gate).
#[allow(clippy::too_many_arguments)]
pub fn note_batch(rows_primary: u64, rows_helper: u64, rows_cpu: u64, bytes_primary: u64, bytes_helper: u64, bytes_in: u64, bytes_out: u64, helper_s: f64, cpu_s: f64) {
    let c = counters();
    c.batches.fetch_add(1, Ordering::Relaxed);
    c.rows_primary.fetch_add(rows_primary, Ordering::Relaxed);
    c.rows_helper.fetch_add(rows_helper, Ordering::Relaxed);
    c.rows_cpu.fetch_add(rows_cpu, Ordering::Relaxed);
    c.bytes_primary.fetch_add(bytes_primary, Ordering::Relaxed);
    c.bytes_helper.fetch_add(bytes_helper, Ordering::Relaxed);
    c.bytes_helper_in.fetch_add(bytes_in, Ordering::Relaxed);
    c.bytes_helper_out.fetch_add(bytes_out, Ordering::Relaxed);
    if helper_s.is_finite() && helper_s > 0.0 {
        c.helper_nanos.fetch_add((helper_s * 1e9) as u64, Ordering::Relaxed);
    }
    if cpu_s.is_finite() && cpu_s > 0.0 {
        c.cpu_nanos.fetch_add((cpu_s * 1e9) as u64, Ordering::Relaxed);
    }
}

/// One helper batch that failed and fell back (to the processor or, for a prompt
/// piece, to streaming): counted, never silent.
pub fn note_fallback() {
    counters().fallbacks.fetch_add(1, Ordering::Relaxed);
}

/// One failed helper batch or promotion (the request continues; see the executor).
pub fn note_failure() {
    counters().failures.fetch_add(1, Ordering::Relaxed);
}

/// A snapshot of every counter, for `/metrics`, the Studio status and the tests.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Snapshot {
    pub enabled: bool,
    pub off_reason: Option<String>,
    pub device: Option<String>,
    pub batches: u64,
    pub rows_primary: u64,
    pub rows_helper: u64,
    pub rows_cpu: u64,
    pub bytes_primary: u64,
    pub bytes_helper: u64,
    pub bytes_helper_in: u64,
    pub bytes_helper_out: u64,
    pub helper_nanos: u64,
    pub cpu_nanos: u64,
    pub failures: u64,
    pub fallbacks: u64,
    pub switch_offs: u64,
    pub slots_primary: u64,
    pub slots_helper: u64,
}

impl Snapshot {
    /// Routed rows that went to the helper, over all rows.
    pub fn helper_row_share(&self) -> f64 {
        let total = self.rows_primary + self.rows_helper + self.rows_cpu;
        if total == 0 {
            0.0
        } else {
            self.rows_helper as f64 / total as f64
        }
    }
}

pub fn snapshot() -> Snapshot {
    let c = counters();
    Snapshot {
        enabled: c.enabled.load(Ordering::Relaxed),
        off_reason: c.off_reason.lock().unwrap_or_else(|e| e.into_inner()).clone(),
        device: c.device.lock().unwrap_or_else(|e| e.into_inner()).clone(),
        batches: c.batches.load(Ordering::Relaxed),
        rows_primary: c.rows_primary.load(Ordering::Relaxed),
        rows_helper: c.rows_helper.load(Ordering::Relaxed),
        rows_cpu: c.rows_cpu.load(Ordering::Relaxed),
        bytes_primary: c.bytes_primary.load(Ordering::Relaxed),
        bytes_helper: c.bytes_helper.load(Ordering::Relaxed),
        bytes_helper_in: c.bytes_helper_in.load(Ordering::Relaxed),
        bytes_helper_out: c.bytes_helper_out.load(Ordering::Relaxed),
        helper_nanos: c.helper_nanos.load(Ordering::Relaxed),
        cpu_nanos: c.cpu_nanos.load(Ordering::Relaxed),
        failures: c.failures.load(Ordering::Relaxed),
        fallbacks: c.fallbacks.load(Ordering::Relaxed),
        switch_offs: c.switch_offs.load(Ordering::Relaxed),
        slots_primary: c.slots_primary.load(Ordering::Relaxed),
        slots_helper: c.slots_helper.load(Ordering::Relaxed),
    }
}

/// `/metrics` lines (rendered only while the switch is not off).
pub fn render_metrics(out: &mut String) {
    if switch() == HelperSwitch::Off {
        return;
    }
    let s = snapshot();
    let mut line = |name: &str, kind: &str, help: &str, value: String| {
        out.push_str(&format!("# HELP {name} {help}\n# TYPE {name} {kind}\n{name} {value}\n"));
    };
    line("fllm_moe_expert_helper_enabled", "gauge", "1 when the expert helper device is on", u8::from(s.enabled).to_string());
    line("fllm_moe_expert_helper_slots", "gauge", "Expert slots on the helper device", s.slots_helper.to_string());
    line("fllm_moe_expert_helper_primary_slots", "gauge", "Expert slots on the primary device", s.slots_primary.to_string());
    line("fllm_moe_expert_helper_batches_total", "counter", "Layers that ran a helper batch", s.batches.to_string());
    line("fllm_moe_expert_helper_rows_primary_total", "counter", "Routed rows computed on the primary device", s.rows_primary.to_string());
    line("fllm_moe_expert_helper_rows_helper_total", "counter", "Routed rows computed on the helper device", s.rows_helper.to_string());
    line("fllm_moe_expert_helper_rows_cpu_total", "counter", "Routed rows computed on the processor beside both devices", s.rows_cpu.to_string());
    line("fllm_moe_expert_helper_bytes_primary_total", "counter", "Expert bytes resident on the primary device, per routed expert", s.bytes_primary.to_string());
    line("fllm_moe_expert_helper_bytes_helper_total", "counter", "Expert bytes resident on the helper device, per routed expert", s.bytes_helper.to_string());
    line("fllm_moe_expert_helper_bytes_sent_total", "counter", "Activation bytes sent to the helper device", s.bytes_helper_in.to_string());
    line("fllm_moe_expert_helper_bytes_returned_total", "counter", "Partial-sum bytes returned from the helper device", s.bytes_helper_out.to_string());
    line("fllm_moe_expert_helper_seconds", "counter", "Seconds spent on the helper side of a layer (measured)", format!("{:.6}", s.helper_nanos as f64 / 1e9));
    line("fllm_moe_expert_helper_cpu_seconds", "counter", "Processor seconds the helper rows would have taken (the gate price)", format!("{:.6}", s.cpu_nanos as f64 / 1e9));
    line("fllm_moe_expert_helper_failures_total", "counter", "Helper batches or promotions that failed and fell back", s.failures.to_string());
    line("fllm_moe_expert_helper_fallbacks_total", "counter", "Helper batches rerouted to the processor or to streaming", s.fallbacks.to_string());
    line("fllm_moe_expert_helper_switch_offs_total", "counter", "Times the measured gate switched the helper off", s.switch_offs.to_string());
}

/// The Studio status field next to the hot-expert cache: `null` while the switch is off.
pub fn status_json() -> serde_json::Value {
    if switch() == HelperSwitch::Off {
        return serde_json::Value::Null;
    }
    let s = snapshot();
    serde_json::json!({
        "enabled": s.enabled,
        "off_reason": s.off_reason,
        "device": s.device,
        "slots_primary": s.slots_primary,
        "slots_helper": s.slots_helper,
        "batches": s.batches,
        "rows_primary": s.rows_primary,
        "rows_helper": s.rows_helper,
        "rows_cpu": s.rows_cpu,
        "bytes_primary": s.bytes_primary,
        "bytes_helper": s.bytes_helper,
        "bytes_sent": s.bytes_helper_in,
        "bytes_returned": s.bytes_helper_out,
        "helper_seconds": s.helper_nanos as f64 / 1e9,
        "cpu_seconds": s.cpu_nanos as f64 / 1e9,
        "helper_row_share": s.helper_row_share(),
        "failures": s.failures,
        "fallbacks": s.fallbacks,
        "switch_offs": s.switch_offs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ex(bytes: u64, rows: usize) -> (u64, usize) {
        (bytes, rows)
    }

    #[test]
    fn switch_parsing() {
        assert_eq!(parse_switch("auto").unwrap(), HelperSwitch::Auto);
        assert_eq!(parse_switch("off").unwrap(), HelperSwitch::Off);
        assert!(parse_switch("0").is_err());
        assert_eq!(parse_switch("on").unwrap(), HelperSwitch::On { device: None, slots: None });
        assert_eq!(parse_switch("4096").unwrap(), HelperSwitch::On { device: None, slots: Some(4096) });
        assert_eq!(parse_switch("cuda:1").unwrap(), HelperSwitch::On { device: Some("cuda:1".into()), slots: None });
        assert_eq!(parse_switch("vulkan:1").unwrap(), HelperSwitch::On { device: Some("vulkan:1".into()), slots: None });
        assert!(parse_switch("banana").is_err());
        assert!(parse_switch("cuda:x").is_err());
    }

    #[test]
    fn a_slow_helper_gets_no_slots_and_a_fast_one_shares_by_budget_and_speed() {
        // 10 GB/s per expert, 1000 experts: budgets 4 GB / 2 GB, speeds 300 / 150.
        let (p, h) = plan_split(4 << 30, 2 << 30, 10_000_000, 1000, 300.0, 150.0);
        assert!(h > 0 && p > 0, "both sides take slots: {p}/{h}");
        assert!(p + h <= 1000);
        // The combined resident count is capped by the budgets together (about 644).
        assert!(p + h >= 600 && p + h <= 650, "combined {}/{}", p, h);
        // A helper at or below the processor read rate takes nothing.
        let (p2, h2) = plan_split(4 << 30, 2 << 30, 10_000_000, 1000, 300.0, CPU_EXPERT_READ_GBS);
        assert_eq!(h2, 0);
        assert!(p2 > 0);
        // An unknown speed (0) takes nothing.
        let (_, h3) = plan_split(4 << 30, 2 << 30, 10_000_000, 1000, 300.0, 0.0);
        assert_eq!(h3, 0);
        // A bigger helper budget holds more slots at equal speed.
        let (_, h_small) = plan_split(4 << 30, 1 << 30, 10_000_000, 1000, 300.0, 300.0);
        let (_, h_big) = plan_split(4 << 30, 8 << 30, 10_000_000, 1000, 300.0, 300.0);
        assert!(h_big > h_small, "helper slots must grow with its budget: {h_small} -> {h_big}");
        // Equal everything splits the cap evenly.
        let (p4, h4) = plan_split(4 << 30, 4 << 30, 10_000_000, 1000, 300.0, 300.0);
        assert_eq!(p4, h4, "equal budgets and speeds split evenly");
        // Zero sizes never panic and take nothing.
        assert_eq!(plan_split(4 << 30, 2 << 30, 0, 1000, 300.0, 300.0), (0, 0));
        assert_eq!(plan_split(0, 0, 10_000_000, 1000, 300.0, 300.0), (0, 0));
    }

    #[test]
    fn same_device_split_never_exceeds_the_one_budget() {
        let (p, h) = plan_split_same_device(4 << 30, 10_000_000, 1000, 300.0, 300.0);
        assert!(p + h <= 430, "one budget caps both pools: {p}+{h}");
        assert!(h > 0);
        let (p2, h2) = plan_split_same_device(4 << 30, 10_000_000, 1000, 300.0, 1.0);
        assert_eq!(h2, 0);
        assert!(p2 > 0);
    }

    #[test]
    fn the_gate_judges_only_on_evidence_and_stays_shut() {
        let _ = ex(1, 1);
        let mut g = Gate::new();
        // Unmeasured: open (the helper gets its batches to prove itself).
        assert!(g.pays() && !g.judged());
        // A paying helper: helper time a tenth of the processor price.
        for _ in 0..GATE_MIN_BATCHES {
            g.observe(0.001, 0.010);
        }
        assert!(g.judged() && g.pays());
        // A helper slower than the processor (with the safety factor) does not pay.
        let mut slow = Gate::new();
        for _ in 0..GATE_MIN_BATCHES {
            slow.observe(0.020, 0.010);
        }
        assert!(slow.judged() && !slow.pays());
        // Garbage observations never poison the window.
        slow.observe(f64::NAN, f64::INFINITY);
        assert!(slow.judged() && !slow.pays());
    }

    #[test]
    fn the_gate_switches_a_helper_off_and_the_counters_stay_flat() {
        let before = snapshot();
        note_loaded("cuda:1", 100, 50);
        assert!(helper_enabled());
        note_batch(10, 5, 2, 1000, 500, 200, 200, 0.001, 0.010);
        note_fallback();
        note_switched_off("helper slower than the processor");
        assert!(!helper_enabled());
        // A second switch-off does not double count.
        note_switched_off("again");
        let after = snapshot();
        assert_eq!(after.switch_offs, before.switch_offs + 1);
        assert_eq!(after.batches, before.batches + 1);
        assert_eq!(after.rows_helper, before.rows_helper + 5);
        assert_eq!(after.fallbacks, before.fallbacks + 1);
        assert_eq!(after.slots_helper, 50);
        note_rearmed();
        assert!(helper_enabled());
    }
}
