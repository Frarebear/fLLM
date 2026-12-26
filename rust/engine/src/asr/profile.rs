//! Stage timers for the ASR path, enabled with `FLLM_ASR_PROFILE`.
//!
//! Each span adds its wall time to a process-wide total under its label
//! (`decode`, `resample`, `vad`, `mel`, `conv1`, `conv2`, `conv3`,
//! `conv_out`, `attention`, `mlp`, `projector`, `prefill`, `tokens`).
//! `prefill` is the time from submitting a prompt to its first generated
//! token (queue wait included); `tokens` is the rest of that generation,
//! first token to last. The two sum to the whole decoder time and neither
//! covers the other.
//! With the variable unset a span costs one relaxed atomic load. The
//! server prints one line per request when the variable is set; the
//! `bench-asr` binary prints the totals at exit. Totals are swapped out
//! on every report, so a line reads as the time since the previous one.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::OnceLock;
use std::time::Instant;

/// Stage labels in report order.
pub const LABELS: [&str; 13] = [
    "decode", "resample", "vad", "mel", "conv1", "conv2", "conv3", "conv_out", "attention", "mlp",
    "projector", "prefill", "tokens",
];

static TOTALS: [AtomicU64; 13] = [const { AtomicU64::new(0) }; 13];

fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FLLM_ASR_PROFILE").is_some_and(|v| !v.is_empty() && v != "0"))
}

/// A running stage span; dropping it adds the elapsed time to its total.
pub struct Span(Option<(usize, Instant)>);

/// Starts timing `label` (one of [`LABELS`]); a no-op when profiling is off.
pub fn span(label: &'static str) -> Span {
    let index = LABELS.iter().position(|l| *l == label);
    match (enabled(), index) {
        (true, Some(i)) => Span(Some((i, Instant::now()))),
        _ => Span(None),
    }
}

impl Drop for Span {
    fn drop(&mut self) {
        if let Some((i, start)) = self.0 {
            TOTALS[i].fetch_add(start.elapsed().as_nanos() as u64, Relaxed);
        }
    }
}

fn add(label: &str, dur: std::time::Duration) {
    if !enabled() {
        return;
    }
    if let Some(i) = LABELS.iter().position(|l| *l == label) {
        TOTALS[i].fetch_add(dur.as_nanos() as u64, Relaxed);
    }
}

/// Truthful decoder split: started at submit, `first_token` called when the
/// first token arrives. On drop, submit-to-first-token goes to `prefill`
/// and the remainder to `tokens`. With no first token, everything is
/// `prefill` (the queue/prompt never produced one).
pub struct GenerationSpan {
    start: Option<Instant>,
    first: Option<Instant>,
}

pub fn generation_span() -> GenerationSpan {
    GenerationSpan { start: enabled().then(Instant::now), first: None }
}

impl GenerationSpan {
    pub fn first_token(&mut self) {
        if self.first.is_none() && self.start.is_some() {
            self.first = Some(Instant::now());
        }
    }
}

impl Drop for GenerationSpan {
    fn drop(&mut self) {
        let Some(start) = self.start else { return };
        match self.first {
            Some(first) => {
                add("prefill", first.duration_since(start));
                add("tokens", first.elapsed());
            }
            None => add("prefill", start.elapsed()),
        }
    }
}

/// True when `FLLM_ASR_PROFILE` is set.
pub fn profile_enabled() -> bool {
    enabled()
}

/// Takes the accumulated totals (milliseconds per label) and resets them.
pub fn take_report_ms() -> Vec<(&'static str, f64)> {
    LABELS
        .iter()
        .zip(&TOTALS)
        .map(|(label, total)| (*label, total.swap(0, Relaxed) as f64 / 1e6))
        .collect()
}

/// Prints and resets the totals as one `asr_profile` JSON line on stderr.
pub fn print_report() {
    if !enabled() {
        return;
    }
    let phases: std::collections::BTreeMap<&str, f64> = take_report_ms().into_iter().collect();
    eprintln!("{}", serde_json::json!({"asr_profile": phases}));
}
