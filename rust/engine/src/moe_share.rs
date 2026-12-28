//! CPU share of a prompt piece for mixture-of-experts layers whose experts do not all fit on
//! the device (docs/moe-prompt.md): while the card computes the resident experts of a piece,
//! the processor computes some of the missing ones from the mapped file, so their weights do
//! not have to travel over the bus at all.
//!
//! The decision is per layer, from measured prices. One expert with `rows` routed tokens costs
//! on the processor a fixed price per byte of its weights, read once, plus a price per row
//! and byte for the multiply-adds of every routed row; on the bus its bytes plus the card's
//! compute for the same rows. The share takes the experts whose streamed price exceeds their
//! processor price by the safety factor, cheapest saving first, and stops where the processor
//! part would take longer than the streamed part it replaces: the layer time is the larger
//! of the two sides running in parallel, so the split minimises that maximum, not the sum.
//! The prices belong to the hot-expert policy of the model, not to one layer: a model whose
//! first layers are dense (DeepSeek, GLM, Ling, Kimi) carries its prices on the routed
//! layers that follow. This module holds the switch,
//! the prices and the counters; the split itself (`moe_slots_split_host` in `rust_decoder.rs`)
//! runs the resident part and the CPU part at the same time.
//!
//! The rule shapes follow Strata's prompt CPU share (`share_rules.hpp` in
//! https://github.com/niko1221/strata, MIT licence; see THIRD_PARTY.md): a link-aware piece
//! limit and a measured balance. No source text is taken;
//! the prices here are fLLM's own measurements (the policy's host price, its staging price for
//! the bus, and per-expert processor timings reported by the decoder).

use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicU64, Ordering};

/// The `--moe-cpu-share` switch: `auto`, `off`, or a fixed share in [0, 1] of the missing
/// experts (or of their rows, whichever the planner reaches first).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ShareSwitch {
    /// Measured prices decide per layer; off when nothing is missing or nothing was measured yet.
    Auto,
    /// Never share: missing experts are streamed or run afterwards on the processor.
    Off,
    /// Take this share of the missing experts of a prompt piece regardless of the prices.
    Fixed(f64),
}

fn default_switch() -> ShareSwitch {
    ShareSwitch::Auto
}

/// Parse `auto`, `off`, or a number in [0, 1] (`0` and `off` are the same).
pub fn parse_switch(text: &str) -> Result<ShareSwitch, String> {
    let t = text.trim().to_ascii_lowercase();
    match t.as_str() {
        "auto" | "" => return Ok(ShareSwitch::Auto),
        "off" | "none" | "disabled" => return Ok(ShareSwitch::Off),
        _ => {}
    }
    let v: f64 = t.parse().map_err(|_| {
        format!("invalid --moe-cpu-share value '{text}' (use auto, off, or a share between 0 and 1, such as 0.25)")
    })?;
    if !v.is_finite() || v < 0.0 || v > 1.0 {
        return Err(format!("invalid --moe-cpu-share value '{text}' (use auto, off, or a share between 0 and 1)"));
    }
    Ok(if v == 0.0 { ShareSwitch::Off } else { ShareSwitch::Fixed(v) })
}

static VALUE: Mutex<Option<ShareSwitch>> = Mutex::new(None);
static TEST_VALUE: Mutex<Option<ShareSwitch>> = Mutex::new(None);

/// The environment switch, read once: `switch` runs per MoE layer of every
/// prompt piece, so the variable is parsed a single time and cached. An
/// invalid value warns once (with the parse error) and falls back to the
/// default, like the other environment switches; the command line and the
/// test override still win over it.
static ENV_SWITCH: OnceLock<ShareSwitch> = OnceLock::new();

fn env_switch() -> ShareSwitch {
    *ENV_SWITCH.get_or_init(|| match std::env::var("FLLM_MOE_CPU_SHARE") {
        Ok(v) => match parse_switch(&v) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("[fllm-rs] WARN: {e}; using the default (auto)");
                default_switch()
            }
        },
        Err(_) => default_switch(),
    })
}

/// The switch in force: the command line / a test, else `FLLM_MOE_CPU_SHARE`, else `auto`.
pub fn switch() -> ShareSwitch {
    if let Ok(slot) = TEST_VALUE.lock() {
        if let Some(v) = *slot {
            return v;
        }
    }
    if let Some(s) = *VALUE.lock().unwrap_or_else(|e| e.into_inner()) {
        return s;
    }
    env_switch()
}

/// Set the switch from the command line (`--moe-cpu-share`); it wins over the environment.
pub fn configure(value: ShareSwitch) {
    *VALUE.lock().unwrap_or_else(|e| e.into_inner()) = Some(value);
}

/// Force the choice in a test (the process-wide counters are read back the same way).
/// Tests that set process-wide settings take the common test lock.
#[cfg(test)]
pub(crate) fn set_for_test(value: ShareSwitch) {
    if let Ok(mut slot) = TEST_VALUE.lock() {
        *slot = Some(value);
    }
}

/// The prices the planner reads. They come from the hot-expert policy of the model: its
/// measured host price (now with a per-row term, see [`CpuPrice`]) and its staging price
/// for the bus, so the share and the promotion rule agree on what things cost. The policy
/// prices are model-wide scalars, never tied to one layer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Prices {
    /// Processor price of one expert with `rows` routed tokens: `s_per_byte * bytes`
    /// (read once) plus `s_per_row_byte * rows * bytes` (the multiply-adds; an expert
    /// with 8 rows costs more than one with 1). Zero until measured.
    pub cpu: CpuPrice,
    /// Bus seconds per byte (`Policy` staging price; 0 until measured).
    pub bus_s_per_byte: f64,
    /// Card seconds per row and byte of expert compute (the device kernels); 0 = unknown,
    /// then the streamed side of the balance is the bus alone.
    pub gpu_s_per_row_byte: f64,
}

impl Prices {
    /// No measurement yet: the planner takes nothing under `auto`.
    pub const fn unknown() -> Self {
        Prices { cpu: CpuPrice { s_per_byte: 0.0, s_per_row_byte: 0.0, ..CpuPrice::ZERO }, bus_s_per_byte: 0.0, gpu_s_per_row_byte: 0.0 }
    }
    pub fn cpu_known(&self) -> bool {
        (self.cpu.s_per_byte > 0.0 || self.cpu.s_per_row_byte > 0.0) && self.cpu.finite()
    }
    pub fn bus_known(&self) -> bool {
        self.bus_s_per_byte > 0.0 && self.bus_s_per_byte.is_finite()
    }
    /// Processor seconds of one expert: read once plus per row.
    pub fn cpu_s(&self, e: &ShareExpert) -> f64 {
        self.cpu.cost(e.bytes, e.rows)
    }
    /// Streamed seconds of one expert: bus bytes plus card compute for its rows.
    pub fn stream_s(&self, e: &ShareExpert) -> f64 {
        e.bytes as f64 * self.bus_s_per_byte + self.gpu_s_per_row_byte * e.rows as f64 * e.bytes as f64
    }
}

/// The two-term processor price of one expert, fitted from measurements of the shape
/// `secs = s_per_byte * bytes + s_per_row_byte * rows * bytes`: the first term is the
/// weight read, paid once however many tokens route to the expert; the second is the
/// compute of every routed row over the same bytes. A single per-byte price cannot
/// express both, and measured prices differ by an order of magnitude between the
/// terms (see docs/moe-prompt.md).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CpuPrice {
    pub s_per_byte: f64,
    pub s_per_row_byte: f64,
    /// Running least-squares sums over every observed sample, decayed toward
    /// recent samples so a machine whose price moved re-fits itself.
    sbb: f64,
    srb: f64,
    srr: f64,
    sby: f64,
    sry: f64,
}

impl CpuPrice {
    pub const ZERO: CpuPrice = CpuPrice { s_per_byte: 0.0, s_per_row_byte: 0.0, sbb: 0.0, srb: 0.0, srr: 0.0, sby: 0.0, sry: 0.0 };
    pub fn finite(&self) -> bool {
        self.s_per_byte.is_finite() && self.s_per_row_byte.is_finite() && self.s_per_byte >= 0.0 && self.s_per_row_byte >= 0.0
    }
    pub fn known(&self) -> bool {
        (self.s_per_byte > 0.0 || self.s_per_row_byte > 0.0) && self.finite()
    }
    pub fn cost(&self, bytes: u64, rows: usize) -> f64 {
        self.s_per_byte * bytes as f64 + self.s_per_row_byte * rows as f64 * bytes as f64
    }
    /// A price from its two terms alone, without fit history (the policy's and
    /// the planner's inputs).
    pub const fn terms(s_per_byte: f64, s_per_row_byte: f64) -> Self {
        CpuPrice { s_per_byte, s_per_row_byte, sbb: 0.0, srb: 0.0, srr: 0.0, sby: 0.0, sry: 0.0 }
    }
    /// Fold one measured `(bytes, rows, secs)` sample into the running
    /// least-squares fit of the two terms. Past samples decay by a factor of
    /// 0.98 per sample (a horizon of about fifty timings), so the fit follows
    /// a machine whose price moved without forgetting everything at once.
    pub fn observe(&mut self, bytes: u64, rows: usize, secs: f64) {
        if bytes == 0 || !secs.is_finite() || secs <= 0.0 {
            return;
        }
        let x = bytes as f64;
        let z = rows as f64 * x;
        let decay = 0.98;
        self.sbb = self.sbb * decay + x * x;
        self.srb = self.srb * decay + x * z;
        self.srr = self.srr * decay + z * z;
        self.sby = self.sby * decay + x * secs;
        self.sry = self.sry * decay + z * secs;
        let fit = Self::solve(self.sbb, self.srb, self.srr, self.sby, self.sry);
        self.s_per_byte = fit.s_per_byte;
        self.s_per_row_byte = fit.s_per_row_byte;
        if !self.finite() {
            *self = Self::ZERO;
        }
    }
    fn solve(sbb: f64, srb: f64, srr: f64, sby: f64, sry: f64) -> CpuPrice {
        let det = sbb * srr - srb * srb;
        if det <= 0.0 || sbb <= 0.0 {
            return CpuPrice { s_per_byte: if sbb > 0.0 { (sby / sbb).max(0.0) } else { 0.0 }, s_per_row_byte: 0.0, sbb, srb, srr, sby, sry };
        }
        CpuPrice {
            s_per_byte: ((sby * srr - sry * srb) / det).max(0.0),
            s_per_row_byte: ((sbb * sry - srb * sby) / det).max(0.0),
            sbb, srb, srr, sby, sry,
        }
    }
    /// Least-squares fit of `secs = a * bytes + b * rows * bytes` over samples
    /// `(bytes, rows, secs)`, clamped to non-negative terms. With samples only at
    /// `rows <= 1` the two terms are not separable and the fit reports the read
    /// term alone (the total at one row, which is what decode measurements see).
    pub fn fit(samples: &[(u64, usize, f64)]) -> CpuPrice {
        let (mut sbb, mut srb, mut srr, mut sby, mut sry) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for &(bytes, rows, secs) in samples {
            if bytes == 0 || !secs.is_finite() || secs <= 0.0 {
                continue;
            }
            let x = bytes as f64;
            let z = rows as f64 * x;
            sbb += x * x;
            srb += x * z;
            srr += z * z;
            sby += x * secs;
            sry += z * secs;
        }
        Self::solve(sbb, srb, srr, sby, sry)
    }
}

/// One missing expert handed to the processor: its index and its routed rows of the piece.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShareExpert {
    pub expert: usize,
    pub rows: usize,
    /// Bytes of the expert (the three projections, device layout excluded).
    pub bytes: u64,
}

/// The outcome of one layer's split decision, for the counters and the tests.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Split {
    /// Experts of the layer the piece routes to that are missing on the device.
    pub missing: usize,
    /// Missing experts the processor takes.
    pub shared: usize,
    /// Routed rows of the missing experts.
    pub missing_rows: u64,
    /// Routed rows the processor takes.
    pub shared_rows: u64,
    /// Bytes not streamed because the processor took the expert.
    pub bytes_saved: u64,
}

/// Piece size (rows) up to which `auto` shares at all (Strata's measured default limit).
pub const AUTO_MAX_PIECE_ROWS: usize = 3072;
/// Safety factor: the streamed price must beat the processor price by this much.
pub const SAFETY: f64 = 1.25;
/// Measured processor timings are trusted only after this many expert evaluations.
pub const MIN_SAMPLES: u64 = 8;

/// Split the missing experts of one layer between the bus and the processor.
///
/// Candidates are the missing experts with routed rows, cheapest streamed saving first
/// (bytes per routed row descending, then fewer rows, then the lower index, so the choice
/// is deterministic for a given routing). Under `Fixed(f)` the first `f` of them go to the CPU
/// (by count and by rows, whichever is smaller). Under `Auto` an expert goes only when its
/// measured streamed price beats its processor price by [`SAFETY`] and both prices are
/// known, and only while it improves the balance of the layer: the layer runs in the larger
/// of the CPU part and the streamed part, taken experts add to the CPU side and leave the
/// streamed side, and the split stops at the smallest maximum of the two (the walk keeps a
/// candidate only while the maximum falls, ties included so the walk ends at the balance).
/// A piece above
/// [`AUTO_MAX_PIECE_ROWS`] takes nothing under `Auto` (the stream of a large piece is
/// already amortised), and a layer with nothing missing takes nothing either way.
pub fn plan_split(switch: ShareSwitch, piece_rows: usize, missing: &[ShareExpert], prices: Prices) -> (Vec<usize>, Split) {
    let mut split = Split { missing: missing.len(), missing_rows: missing.iter().map(|e| e.rows as u64).sum(), ..Split::default() };
    if missing.is_empty() || piece_rows == 0 {
        return (Vec::new(), split);
    }
    let mut order: Vec<ShareExpert> = missing.iter().copied().filter(|e| e.rows > 0).collect();
    order.sort_by(|a, b| {
        let ka = a.bytes as f64 / a.rows.max(1) as f64;
        let kb = b.bytes as f64 / b.rows.max(1) as f64;
        kb.partial_cmp(&ka)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.rows.cmp(&b.rows))
            .then(a.expert.cmp(&b.expert))
    });
    let mut chosen = Vec::new();
    match switch {
        ShareSwitch::Off => {}
        ShareSwitch::Fixed(f) => {
            let by_count = (missing.len() as f64 * f) as usize;
            let by_rows = (split.missing_rows as f64 * f) as u64;
            for e in &order {
                if chosen.len() >= by_count || split.shared_rows >= by_rows {
                    break;
                }
                chosen.push(e.expert);
                split.shared += 1;
                split.shared_rows += e.rows as u64;
                split.bytes_saved += e.bytes;
            }
        }
        ShareSwitch::Auto => {
            if piece_rows > AUTO_MAX_PIECE_ROWS || !prices.cpu_known() || !prices.bus_known() {
                return (chosen, split);
            }
            // The balance walk: `cpu_s_part` is what the processor takes so far,
            // `stream_s_part` what still travels. Taking the next candidate moves
            // its streamed seconds to the processor side; keep it only while the
            // larger side does not grow (the maximum falls, or holds at the balance
            // point), so the walk ends at the smallest max(CPU, stream).
            let mut cpu_s_part = 0.0f64;
            let mut stream_s_part: f64 = order.iter().map(|e| prices.stream_s(e)).sum();
            for e in &order {
                let stream_s = prices.stream_s(e);
                let cpu_s = prices.cpu_s(e);
                if stream_s.partial_cmp(&(SAFETY * cpu_s)) != Some(std::cmp::Ordering::Greater) {
                    continue;
                }
                let before = cpu_s_part.max(stream_s_part);
                let after = (cpu_s_part + cpu_s).max(stream_s_part - stream_s);
                if after > before {
                    break;
                }
                chosen.push(e.expert);
                split.shared += 1;
                split.shared_rows += e.rows as u64;
                split.bytes_saved += e.bytes;
                cpu_s_part += cpu_s;
                stream_s_part -= stream_s;
            }
        }
    }
    (chosen, split)
}

/// Process-wide CPU-share accounting. The counters are the proof that a measurement ran the
/// share (a time beside a counter of zero proves nothing), and they are what `/metrics`
/// shows. They never grow state with the number of tokens: eight flat counters.
#[derive(Default)]
struct Counters {
    pieces: AtomicU64,
    layers: AtomicU64,
    experts: AtomicU64,
    rows: AtomicU64,
    bytes_saved: AtomicU64,
    samples: AtomicU64,
    /// Nanoseconds of processor time summed over the shared experts (elapsed of the host pass).
    cpu_nanos: AtomicU64,
}

fn counters() -> &'static Counters {
    static C: OnceLock<Counters> = OnceLock::new();
    C.get_or_init(Counters::default)
}

/// One prompt piece reached the split with missing experts.
pub fn note_piece() {
    counters().pieces.fetch_add(1, Ordering::Relaxed);
}

/// The split of one layer: how much the processor took.
///
pub fn note_split(split: &Split) {
    let c = counters();
    c.layers.fetch_add(1, Ordering::Relaxed);
    if split.shared > 0 {
        c.experts.fetch_add(split.shared as u64, Ordering::Relaxed);
        c.rows.fetch_add(split.shared_rows, Ordering::Relaxed);
        c.bytes_saved.fetch_add(split.bytes_saved, Ordering::Relaxed);
    }
}

/// Measured processor samples so far: shared-expert timings of the prompt share plus
/// the host miss timings the decoder reports through [`note_cpu_price`]. The planner
/// arms `auto` only past [`MIN_SAMPLES`] of them (`ready`), see [`prices_with_fallback`].
pub fn samples() -> u64 {
    counters().samples.load(Ordering::Relaxed)
}

/// Whether `auto` may act on measured prices yet: at least [`MIN_SAMPLES`] processor
/// timings are in. Fixed shares ignore this (they are the user's explicit choice).
pub fn ready() -> bool {
    samples() >= MIN_SAMPLES
}

/// The counters for `/metrics` and for the tests that prove the share ran.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Snapshot {
    pub pieces: u64,
    pub layers: u64,
    pub experts: u64,
    pub rows: u64,
    pub bytes_saved: u64,
    pub samples: u64,
    pub cpu_nanos: u64,
}

pub fn snapshot() -> Snapshot {
    let c = counters();
    Snapshot {
        pieces: c.pieces.load(Ordering::Relaxed),
        layers: c.layers.load(Ordering::Relaxed),
        experts: c.experts.load(Ordering::Relaxed),
        rows: c.rows.load(Ordering::Relaxed),
        bytes_saved: c.bytes_saved.load(Ordering::Relaxed),
        samples: c.samples.load(Ordering::Relaxed),
        cpu_nanos: c.cpu_nanos.load(Ordering::Relaxed),
    }
}

/// `/metrics` lines (rendered only when the switch is not off).
pub fn render_metrics(out: &mut String) {
    if switch() == ShareSwitch::Off {
        return;
    }
    let s = snapshot();
    let mut line = |name: &str, kind: &str, help: &str, value: String| {
        out.push_str(&format!("# HELP {name} {help}\n# TYPE {name} {kind}\n{name} {value}\n"));
    };
    line("fllm_moe_cpu_share_active", "gauge", "1 when the CPU prompt share takes experts", u8::from(s.experts > 0).to_string());
    line("fllm_moe_cpu_share_pieces_total", "counter", "Prompt pieces that reached the CPU-share split", s.pieces.to_string());
    line("fllm_moe_cpu_share_layers_total", "counter", "MoE layers the split decided", s.layers.to_string());
    line("fllm_moe_cpu_share_experts_total", "counter", "Missing experts computed by the processor during prompts", s.experts.to_string());
    line("fllm_moe_cpu_share_rows_total", "counter", "Routed rows the processor computed during prompts", s.rows.to_string());
    line("fllm_moe_cpu_share_bytes_saved_total", "counter", "Expert bytes not streamed because the processor took them", s.bytes_saved.to_string());
    line("fllm_moe_cpu_share_cpu_seconds", "counter", "Processor seconds spent on shared prompt experts", format!("{:.6}", s.cpu_nanos as f64 / 1e9));
    line("fllm_moe_cpu_share_samples", "gauge", "Measured processor timings of shared experts", s.samples.to_string());
}

/// The two-term processor price measured by the share itself: shared prompt experts
/// (here) and decode host misses (the decoder reports both through
/// [`note_cpu_price`]). Read by the planner when the policy of the model carries no
/// row term yet (in the unit tests the policy prices are zeroed, so `auto` there
/// learns from these timings).
static CPU_PRICE: Mutex<CpuPrice> = Mutex::new(CpuPrice::ZERO);

/// The price a test has pinned; the planner reads it instead of the measured one.
#[cfg(test)]
static PINNED_CPU_PRICE: Mutex<Option<CpuPrice>> = Mutex::new(None);

/// Ends the pin of [`pin_cpu_price_for_test`], also when the test fails.
#[cfg(test)]
pub(crate) struct PricePin;

#[cfg(test)]
impl Drop for PricePin {
    fn drop(&mut self) {
        *PINNED_CPU_PRICE.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }
}

/// Pin the processor price until the guard is dropped, and make the sample gate of `auto` ready.
/// Timings measured meanwhile (by this test or by others in the process) are still folded into the
/// measured price, but do not reach the planner, so its choice does not depend on the machine.
/// Tests that pin take the common test lock.
#[cfg(test)]
#[must_use]
pub(crate) fn pin_cpu_price_for_test(price: CpuPrice) -> PricePin {
    *PINNED_CPU_PRICE.lock().unwrap_or_else(|e| e.into_inner()) = Some(price);
    counters().samples.fetch_max(MIN_SAMPLES, Ordering::Relaxed);
    PricePin
}

/// Fold one measured processor timing (`secs` for `bytes` of expert over `rows`
/// routed tokens) into the share's own two-term price and count the sample. Feeds
/// the fallback of [`prices_with_fallback`] and the `auto` gate of [`ready`].
pub fn note_cpu_price(bytes: u64, rows: usize, secs: f64) {
    counters().samples.fetch_add(1, Ordering::Relaxed);
    let mut slot = CPU_PRICE.lock().unwrap_or_else(|e| e.into_inner());
    slot.observe(bytes, rows, secs);
}

fn measured_cpu_price() -> CpuPrice {
    #[cfg(test)]
    if let Some(pinned) = *PINNED_CPU_PRICE.lock().unwrap_or_else(|e| e.into_inner()) {
        return pinned;
    }
    *CPU_PRICE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Fill the parts of `prices` the policy has not measured from the share's own
/// timings, and report whether `auto` has enough samples to trust its prices
/// ([`ready`]). The policy row term wins when present; the read term falls back
/// to the share's read term only when the policy read term is zero. The bus
/// term falls back to the policy's built-in staging default
/// (`PolicyConfig::default`): with no measured staging and no policy at all the
/// planner still compares against that T4-host figure rather than nothing.
pub fn prices_with_fallback(mut prices: Prices) -> (Prices, bool) {
    let m = measured_cpu_price();
    if !prices.cpu.known() && m.known() {
        prices.cpu = m;
    } else if prices.cpu.s_per_byte <= 0.0 && m.s_per_byte > 0.0 {
        prices.cpu.s_per_byte = m.s_per_byte;
    }
    if !prices.bus_known() {
        prices.bus_s_per_byte = crate::gpu_expert_cache::PolicyConfig::default().promote_cost_per_byte_s;
    }
    (prices, ready())
}

/// The processor timing of one shared expert evaluation (`secs` for `bytes` over
/// `rows` routed tokens): the counters, the sample count and the price fit of
/// [`note_cpu_price`].
pub fn note_cpu_time(bytes: u64, rows: usize, secs: f64) {
    note_cpu_price(bytes, rows, secs);
    if secs.is_finite() && secs > 0.0 {
        counters().cpu_nanos.fetch_add((secs * 1e9) as u64, Ordering::Relaxed);
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    fn ex(expert: usize, rows: usize, bytes: u64) -> ShareExpert {
        ShareExpert { expert, rows, bytes }
    }

    #[test]
    fn switch_parsing() {
        assert_eq!(parse_switch("auto").unwrap(), ShareSwitch::Auto);
        assert_eq!(parse_switch("off").unwrap(), ShareSwitch::Off);
        assert_eq!(parse_switch("0").unwrap(), ShareSwitch::Off);
        assert_eq!(parse_switch("0.25").unwrap(), ShareSwitch::Fixed(0.25));
        assert!(parse_switch("1.5").is_err());
        assert!(parse_switch("-0.5").is_err());
        assert!(parse_switch("banana").is_err());
        assert!(parse_switch("nan").is_err());
    }

    #[test]
    fn fixed_share_takes_cheapest_streamed_saving_first() {
        let missing = [ex(0, 40, 400), ex(1, 2, 400), ex(2, 8, 400), ex(3, 1, 100)];
        let prices = Prices::unknown();
        let (chosen, split) = plan_split(ShareSwitch::Fixed(0.5), 64, &missing, prices);
        // bytes per row: e1 200, e2 50, e3 100, e0 10 -> order 1,3,2,0; count cap 2, rows cap 25
        assert_eq!(chosen, vec![1, 3]);
        assert_eq!(split.shared_rows, 3);
        assert_eq!(split.bytes_saved, 500);
        assert_eq!(split.missing_rows, 51);
    }

    #[test]
    fn fixed_zero_and_off_take_nothing() {
        let missing = [ex(0, 4, 400)];
        let (c1, _) = plan_split(ShareSwitch::Fixed(0.0), 64, &missing, Prices::unknown());
        let (c2, _) = plan_split(ShareSwitch::Off, 64, &missing, Prices::unknown());
        assert!(c1.is_empty() && c2.is_empty());
    }

    fn priced(cpu_read: f64, cpu_row: f64, bus: f64) -> Prices {
        Prices { cpu: CpuPrice { s_per_byte: cpu_read, s_per_row_byte: cpu_row, ..CpuPrice::ZERO }, bus_s_per_byte: bus, gpu_s_per_row_byte: 0.0 }
    }

    #[test]
    fn auto_needs_prices_and_takes_only_what_pays() {
        let missing = [ex(0, 4, 1_000_000), ex(1, 4, 1_000_000)];
        // no measurement: nothing
        let (c, _) = plan_split(ShareSwitch::Auto, 512, &missing, Prices::unknown());
        assert!(c.is_empty());
        // bus 4x slower than the processor read: each expert pays alone
        // (stream 8e-3 s vs cpu 2e-3 s at 4 rows with a zero row term), and
        // taking both moves 4e-3 s to the processor against 8e-3 s streamed:
        // the maximum falls both times, so both go.
        let p = priced(2e-9, 0.0, 8e-9);
        let (c, s) = plan_split(ShareSwitch::Auto, 512, &missing, p);
        assert_eq!(c.len(), 2);
        assert_eq!(s.bytes_saved, 2_000_000);
        // bus only as fast as the processor: nothing (safety factor)
        let p = priced(2e-9, 0.0, 2.2e-9);
        let (c, _) = plan_split(ShareSwitch::Auto, 512, &missing, p);
        assert!(c.is_empty());
        // a row term makes wide experts dear: 4 rows at 2e-9 per row-byte costs
        // 8e-3 s of read plus 8e-3*(1+4) against a 2.2e-9 bus: nothing pays.
        let p = priced(2e-9, 2e-9, 2.2e-9);
        let (c, _) = plan_split(ShareSwitch::Auto, 512, &missing, p);
        assert!(c.is_empty());
    }

    #[test]
    fn auto_piece_limit_is_the_only_width_rule() {
        let wide = [ex(0, 32, 1_000_000)];
        let p = priced(1e-9, 0.0, 1e-7);
        // A lone wide expert pays on its own prices whichever bus: streamed
        // 0.1 s against a 1e-3 s processor read, the balance walk takes it.
        // There is no per-expert row cap: width enters only through the prices.
        let (c, _) = plan_split(ShareSwitch::Auto, 512, &wide, p);
        assert_eq!(c, vec![0]);
        // a slower bus widens nothing but the streamed price itself
        let p = priced(1e-9, 0.0, 3e-6);
        let (c, _) = plan_split(ShareSwitch::Auto, 512, &wide, p);
        assert_eq!(c, vec![0]);
        // a piece above the limit takes nothing under auto
        let (c, _) = plan_split(ShareSwitch::Auto, AUTO_MAX_PIECE_ROWS + 1, &wide, p);
        assert!(c.is_empty());
        let (c, _) = plan_split(ShareSwitch::Auto, AUTO_MAX_PIECE_ROWS, &wide, p);
        assert_eq!(c, vec![0]);
    }

    #[test]
    fn auto_balance_stops_at_the_smallest_maximum() {
        // Four identical paying experts: streamed 8e-3 s each, processor 2e-3 s each.
        // Taking k moves the balance to max(2k, 8(4-k)) ms: k=0 -> 32, k=1 -> 24,
        // k=2 -> 16, k=3 -> 10, k=4 -> 8. Every step falls, so all four go.
        let missing = [ex(0, 4, 1_000_000), ex(1, 4, 1_000_000), ex(2, 4, 1_000_000), ex(3, 4, 1_000_000)];
        let p = priced(2e-9, 0.0, 8e-9);
        let (c, _) = plan_split(ShareSwitch::Auto, 512, &missing, p);
        assert_eq!(c.len(), 4, "every step lowers the maximum");
        // One cheap expert alone pays (stream 4e-3 vs cpu 2e-3), but with a huge
        // streamed side already waiting, taking many identical ones overshoots:
        // eight experts streamed 8e-3, cpu 6e-3 each (bus barely faster, safety 1.25
        // without the row term: 8 > 7.5). Taking one: max(6, 56-8)=56 < 64 keeps.
        // Taking the second: max(12, 40)=40 < 56 keeps. ... the walk stops where
        // the processor side passes the shrinking streamed side.
        let missing: Vec<ShareExpert> = (0..8).map(|i| ex(i, 4, 1_000_000)).collect();
        let p = priced(6e-9, 0.0, 8e-9);
        let (c, _) = plan_split(ShareSwitch::Auto, 512, &missing, p);
        // balances: start 64; k=1: max(6,56)=56; k=2: max(12,48)=48; k=3: max(18,40)=40;
        // k=4: max(24,32)=32; k=5: max(30,24)=30; k=6: max(36,16)=36 > 30 -> stop at 5.
        assert_eq!(c.len(), 5, "the walk must stop at the smallest maximum, got {c:?}");
    }

    #[test]
    fn cpu_price_two_terms_fit_and_observe() {
        // Exact samples of a=1e-9 read, b=2e-10 per row-byte at 1 MB:
        // rows 1: 1.2e-3 s, rows 4: 1.8e-3 s, rows 16: 4.2e-3 s.
        let samples = [(1_000_000u64, 1usize, 1.2e-3), (1_000_000, 4, 1.8e-3), (1_000_000, 16, 4.2e-3)];
        let fit = CpuPrice::fit(&samples);
        assert!((fit.s_per_byte - 1e-9).abs() < 1e-12, "read term {}", fit.s_per_byte);
        assert!((fit.s_per_row_byte - 2e-10).abs() < 1e-13, "row term {}", fit.s_per_row_byte);
        assert!((fit.cost(1_000_000, 16) - 4.2e-3).abs() < 1e-15);
        // All-single-row samples are not separable: the fit reports the read total.
        let one = CpuPrice::fit(&[(1_000_000, 1, 1.2e-3), (2_000_000, 1, 2.4e-3)]);
        assert!((one.s_per_byte - 1.2e-9).abs() < 1e-12 && one.s_per_row_byte == 0.0, "{one:?}");
        // Observe converges toward the same two terms.
        let mut p = CpuPrice::ZERO;
        for _ in 0..60 {
            for &(b, r, secs) in &samples {
                p.observe(b, r, secs);
            }
        }
        assert!((p.s_per_byte - 1e-9).abs() < 3e-10, "observed read {}", p.s_per_byte);
        assert!((p.s_per_row_byte - 2e-10).abs() < 1e-10, "observed row {}", p.s_per_row_byte);
        // Garbage never poisons.
        p.observe(0, 4, 1.0);
        p.observe(100, 4, f64::NAN);
        assert!(p.finite() && p.known());
    }

    #[test]
    fn empty_and_unrouted_take_nothing() {
        let (c, s) = plan_split(ShareSwitch::Fixed(1.0), 64, &[], Prices::unknown());
        assert!(c.is_empty() && s.missing == 0);
        let (c, s) = plan_split(ShareSwitch::Fixed(1.0), 64, &[ex(0, 0, 10)], Prices::unknown());
        assert!(c.is_empty());
        assert_eq!(s.missing, 1);
    }
}
