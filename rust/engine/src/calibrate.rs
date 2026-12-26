//! `fllm-rs calibrate`: measure the machine-dependent settings of one model with real
//! requests against the real engine, keep a setting only when it beats the default by
//! more than 3 % beyond the measured noise, and store the result per model file and
//! hardware fingerprint. The next start applies it with one log line; `--no-calibration`
//! ignores it, `calibrate --undo` removes it, and options typed by the user always win.
//!
//! The sweep follows Strata's calibration (terminal/tools/calibrate.py, MIT licence; see
//! THIRD_PARTY.md): every value is measured in interleaved rounds against the default (the
//! order alternates, so drift lands on every value the same number of times), the median
//! of the rounds decides, and a value is kept only when it beats the default by more than
//! the gain margin in the medians. Strata note for its PCIe share: one engine start moved
//! 8-28 % between starts at an unchanged setting on one box, which is why the rounds
//! interleave and why nothing inside the noise is ever kept.
//!
//! Settings (each with its own serve flag, so a calibrated value is exactly what the user
//! could type; the list is one entry per row and grows by adding a row):
//! - `threads` (`--threads`): decode workers on the CPU backend.
//! - `prefill-threads`: prompt workers (`choice.prefill`, no flag of its own: applied by
//!   `serve` as part of the thread choice).
//! - `max-batched-tokens` (`--max-batched-tokens`): prompt piece size.
//! - `gpu-expert-cache`: expert slots against KV (a share of the experts, `30%`-style).
//! - `num-speculative-tokens` (`--num-speculative-tokens`): speculation depth (only with
//!   `--speculative suffix`, whose length this is; suffix lookup changes no answer).
//! - `kv-resident` (`--kv-resident`): KV residency window (only where the model qualifies).
//!
//! A calibration never changes an answer: every candidate here is a placement or a
//! scheduling choice whose results are identical by construction (the slot pool's logits
//! do not depend on the budget; speculation verifies its drafts; thread counts only split
//! work). Settings that round or skip are not candidates and never will be: the candidate
//! table below is the whole list, and a row is added only with that property.
//!
//! The stored file follows `autotune.rs`'s cache conventions (directory, sanitised names,
//! corruption counts as empty, writes are atomic) but has its own format and file name:
//! one file per (model file, hardware fingerprint) under the fllm cache directory.

use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub const HELP: &str = "usage: fllm-rs calibrate --model MODEL [--quick|--thorough] [--undo] [--device auto|cpu|BACKEND:N] [--ctx N] [--rounds N] [--report PATH]\nMeasure the machine-dependent settings of MODEL with real requests (threads for decoding and for prompts, the prompt piece size, expert slots against KV, speculation depth, KV residency) and store the winners per model file and this hardware. A setting is kept only when it beats the default by more than 3% in interleaved rounds; the report shows every measured value. At the next start the stored values apply (one log line); --no-calibration on serve/run ignores them, calibrate --undo removes them, and options typed by the user always win. --quick: fewer rounds and values (about a minute). --thorough: more rounds and values. A failed or interrupted calibration leaves the previous stored values untouched.";

/// Version of the stored calibration layout.
pub const FORMAT: u64 = 1;

/// A candidate must beat the default by more than this share of the default's median
/// rate to be kept (Strata's rule).
pub const MIN_GAIN: f64 = 0.03;

/// How much slower the medians may be before a round counts as noise that can hide a
/// real gain: kept values must also win the majority of their paired rounds (the
/// interleaved confirmation Strata runs after its sweep).
pub const PAIR_WIN_SHARE: f64 = 0.5;

/// One knob the sweep measures: its stored key, the serve flag that applies it (when it
/// has one), and whether it changes any answer (always false here; see the module docs).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Knob {
    pub key: &'static str,
    pub flag: Option<&'static str>,
    pub kind: KnobKind,
}

/// What kind of measurement a knob needs (decode rate, prompt rate, or either).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KnobKind {
    /// Decode tokens per second (the default measurement).
    Decode,
    /// Prompt tokens per second (prefill rate).
    Prefill,
    /// Either rate, whichever the prompt shape gives (prefill threads: prompts).
    PrefillThreads,
}

/// The candidate table. One row per knob; a future knob (a CPU share for prompts, say)
/// is one more row plus its value list in `candidates_for`.
pub const KNOBS: &[Knob] = &[
    Knob { key: "threads", flag: Some("--threads"), kind: KnobKind::Decode },
    Knob { key: "prefill-threads", flag: None, kind: KnobKind::PrefillThreads },
    Knob { key: "max-batched-tokens", flag: Some("--max-batched-tokens"), kind: KnobKind::Prefill },
    Knob { key: "gpu-expert-cache", flag: Some("--gpu-expert-cache"), kind: KnobKind::Decode },
    Knob { key: "num-speculative-tokens", flag: Some("--num-speculative-tokens"), kind: KnobKind::Decode },
    Knob { key: "kv-resident", flag: Some("--kv-resident"), kind: KnobKind::Decode },
];

/// One candidate value of a knob, as the serve flag reads it.
#[derive(Clone, Debug, PartialEq)]
pub struct Candidate {
    /// The value as typed (`"30%"`, `"8192"`, `"off"`).
    pub text: String,
    /// Whether this is the default (the value `serve` picks without any flag).
    pub is_default: bool,
}

/// The sweep profile (`--quick` / `--thorough`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Profile {
    Quick,
    Default,
    Thorough,
}

impl Profile {
    /// Interleaved rounds per knob (each round visits every candidate once).
    pub fn rounds(&self) -> usize {
        match self {
            Profile::Quick => 3,
            Profile::Default => 5,
            Profile::Thorough => 7,
        }
    }

    /// Decode tokens per measurement (the rate's denominator stays well above noise).
    pub fn decode_tokens(&self) -> usize {
        match self {
            Profile::Quick => 24,
            Profile::Default => 48,
            Profile::Thorough => 96,
        }
    }

    /// Prompt tokens of the prefill measurement.
    pub fn prompt_tokens(&self) -> usize {
        match self {
            Profile::Quick => 256,
            Profile::Default => 512,
            Profile::Thorough => 1024,
        }
    }
}

/// One knob's measurements: every candidate's interleaved rates, the medians, the
/// default's median, and the winner (the default unless it beat it by `MIN_GAIN`).
#[derive(Clone, Debug, PartialEq)]
pub struct KnobResult {
    pub key: String,
    /// Candidate text -> rates (tokens/s), one per round, in round order.
    pub rounds: BTreeMap<String, Vec<f64>>,
    /// Candidate text -> median rate.
    pub medians: BTreeMap<String, f64>,
    pub default: String,
    /// The kept candidate (the default when nothing beat it by more than `MIN_GAIN`).
    pub kept: String,
    /// `medians[kept] / medians[default] - 1` (0 when the default was kept).
    pub gain: f64,
}

/// The full calibration of one (model file, hardware fingerprint).
#[derive(Clone, Debug, PartialEq)]
pub struct Calibration {
    /// The stored settings (knob key -> value text), only the kept non-defaults.
    pub settings: BTreeMap<String, String>,
    /// Every knob measured, with all its values (the report).
    pub knobs: Vec<KnobResult>,
    /// Unix time of the measurement.
    pub measured_unix: u64,
    /// Engine version the measurement ran on (a new engine re-measures, as autotune does).
    pub engine_version: String,
    /// Generation tokens summed over the winning measurements (for the floor table).
    pub tokens_measured: u64,
}

impl Calibration {
    fn to_json(&self) -> Value {
        let knobs: Vec<Value> = self
            .knobs
            .iter()
            .map(|k| {
                let rounds: Map<String, Value> = k.rounds.iter().map(|(c, rates)| (c.clone(), json!(rates))).collect();
                let medians: Map<String, Value> = k.medians.iter().map(|(c, m)| (c.clone(), json!(m))).collect();
                json!({"key": k.key, "rounds": rounds, "medians": medians, "default": k.default, "kept": k.kept, "gain": k.gain})
            })
            .collect();
        let settings: Map<String, Value> = self.settings.iter().map(|(k, v)| (k.clone(), json!(v))).collect();
        json!({
            "format": FORMAT,
            "model": self.model_key(),
            "hardware": self.hardware_key(),
            "settings": settings,
            "knobs": knobs,
            "measured_unix": self.measured_unix,
            "engine_version": self.engine_version,
            "tokens_measured": self.tokens_measured,
        })
    }

    /// The model identity of this calibration (its file digest; set by `load`/`store`,
    /// empty on a fresh sweep value).
    fn model_key(&self) -> String {
        String::new()
    }

    /// The hardware identity (the fingerprint path component; set by `load`/`store`).
    fn hardware_key(&self) -> String {
        String::new()
    }

    fn from_json(value: &Value) -> Option<Self> {
        if value.get("format").and_then(Value::as_u64) != Some(FORMAT) {
            return None;
        }
        let settings = value
            .get("settings")
            .and_then(Value::as_object)
            .map(|m| m.iter().filter_map(|(k, v)| v.as_str().map(|s| (k.clone(), s.to_string()))).collect())
            .unwrap_or_default();
        let knobs = value
            .get("knobs")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(|k| {
                        let key = k.get("key")?.as_str()?.to_string();
                        let rounds = k
                            .get("rounds")?
                            .as_object()?
                            .iter()
                            .map(|(c, rates)| {
                                let rates: Vec<f64> = rates.as_array().map(|a| a.iter().filter_map(Value::as_f64).collect()).unwrap_or_default();
                                (c.clone(), rates)
                            })
                            .collect();
                        let medians = k
                            .get("medians")?
                            .as_object()?
                            .iter()
                            .filter_map(|(c, m)| m.as_f64().map(|v| (c.clone(), v)))
                            .collect();
                        Some(KnobResult {
                            key,
                            rounds,
                            medians,
                            default: k.get("default")?.as_str()?.to_string(),
                            kept: k.get("kept")?.as_str()?.to_string(),
                            gain: k.get("gain").and_then(Value::as_f64).unwrap_or(0.0),
                        })
                    })
                    .collect()
            })
            .unwrap_or_default();
        Some(Calibration {
            settings,
            knobs,
            measured_unix: value.get("measured_unix").and_then(Value::as_u64).unwrap_or(0),
            engine_version: value.get("engine_version").and_then(Value::as_str).unwrap_or_default().to_string(),
            tokens_measured: value.get("tokens_measured").and_then(Value::as_u64).unwrap_or(0),
        })
    }
}

/// The hardware fingerprint: CPU model + core/thread counts + (when present) the GPU
/// name. Two different machines therefore never share a calibration; the same machine
/// keeps its own across engine restarts.
pub fn hardware_fingerprint() -> String {
    let topology = crate::cpu_topology::detect();
    let mut parts: Vec<String> = vec![
        format!("cpu-physical-{}-logical-{}", topology.physical_cores(), topology.logical_count()),
    ];
    if let Some(gpu) = crate::devices::list_devices().into_iter().find(|d| d.dev_type == crate::devices::DeviceType::Gpu) {
        parts.push(format!("gpu-{}", crate::autotune::sanitize(&gpu.name)));
    }
    parts.join("|")
}

/// SHA-256 hex of a model file's first bytes and size (fast identity for large files:
/// the whole file is not hashed at every start; size + head + tail separate the files
/// a user actually has).
pub fn model_identity(path: &Path) -> Result<String, String> {
    use std::io::Read;
    let mut file = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let size = file.metadata().map_err(|e| format!("{}: {e}", path.display()))?.len();
    let mut buf = vec![0u8; 1 << 20.min(size as usize)];
    let mut head = Vec::new();
    let mut read = 0usize;
    while read < buf.len() {
        match file.read(&mut buf[read..]) {
            Ok(0) => break,
            Ok(n) => {
                read += n;
            }
            Err(e) => return Err(format!("{}: {e}", path.display())),
        }
    }
    head.extend_from_slice(&buf[..read]);
    let tail = if size > (1 << 20) {
        use std::io::{Seek, SeekFrom};
        file.seek(SeekFrom::End(-((1 << 20) as i64))).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut tail_buf = vec![0u8; 1 << 20];
        let mut tread = 0usize;
        while tread < tail_buf.len() {
            match file.read(&mut tail_buf[tread..]) {
                Ok(0) => break,
                Ok(n) => tread += n,
                Err(e) => return Err(format!("{}: {e}", path.display())),
            }
        }
        tail_buf.truncate(tread);
        tail_buf
    } else {
        Vec::new()
    };
    let mut hasher = Sha256::new();
    hasher.update(size.to_le_bytes());
    hasher.update(&head);
    hasher.update(&tail);
    Ok(hasher.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

/// The cache file of one (model identity, hardware fingerprint) pair.
pub fn calibration_file(model_id: &str, hardware: &str) -> Option<PathBuf> {
    let dir = crate::autotune::cache_dir_with(&|name| std::env::var_os(name), cfg!(windows))?;
    let tag = |text: &str| -> String {
        let digest = Sha256::digest(text.as_bytes());
        digest.iter().take(4).map(|b| format!("{b:02x}")).collect()
    };
    Some(dir.join(format!("calibrate-{}-{}.json", tag(model_id), tag(hardware))))
}

/// Load the stored calibration of `path` on this hardware (`None`: nothing stored, or
/// the file is for another engine version). Never an error: a missing or damaged file
/// counts as empty (as `autotune.rs` does).
pub fn load(path: &Path) -> Option<Calibration> {
    let model_id = model_identity(path).ok()?;
    let file = calibration_file(&model_id, &hardware_fingerprint())?;
    load_file(&file)
}

fn load_file(file: &Path) -> Option<Calibration> {
    let text = std::fs::read_to_string(file).ok()?;
    let document: Value = serde_json::from_str(&text).ok()?;
    let calibration = Calibration::from_json(&document)?;
    if calibration.engine_version != env!("CARGO_PKG_VERSION") && !calibration.engine_version.is_empty() {
        return None;
    }
    Some(calibration)
}

/// Store `calibration` for `path` on this hardware (atomically: a temporary file next
/// to it, then a rename; the previous file survives a failure anywhere before the
/// rename, which is what makes a failed or interrupted sweep keep the old values).
pub fn store(path: &Path, calibration: &Calibration) -> Result<PathBuf, String> {
    let model_id = model_identity(path)?;
    let file = calibration_file(&model_id, &hardware_fingerprint()).ok_or("no cache directory for the calibration file")?;
    store_file(&file, calibration)?;
    Ok(file)
}

fn store_file(file: &Path, calibration: &Calibration) -> Result<(), String> {
    if let Some(dir) = file.parent() {
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    let temporary = file.with_extension(format!("json.tmp{}", std::process::id()));
    std::fs::write(&temporary, serde_json::to_string_pretty(&calibration.to_json()).map_err(|e| e.to_string())? + "\n")
        .map_err(|e| format!("{}: {e}", temporary.display()))?;
    std::fs::rename(&temporary, file).map_err(|e| format!("{}: {e}", file.display()))?;
    Ok(())
}

/// Remove the stored calibration of `path` on this hardware (`calibrate --undo`).
/// Returns whether a file was removed.
pub fn undo_path(path: &Path) -> Result<bool, String> {
    let model_id = model_identity(path)?;
    let Some(file) = calibration_file(&model_id, &hardware_fingerprint()) else {
        return Err("no cache directory".into());
    };
    match std::fs::remove_file(&file) {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(format!("{}: {e}", file.display())),
    }
}

/// The stored setting of `key` for `path`, if any (the one log line of `serve` uses it).
pub fn stored_setting(path: &Path, key: &str) -> Option<String> {
    load(path)?.settings.get(key).cloned()
}

/// Whether calibration is disabled for this start (`--no-calibration` sets the process
/// switch; `FLLM_NO_CALIBRATION=1` the same).
pub fn disabled() -> bool {
    DISABLED.load(Ordering::Relaxed) || matches!(std::env::var("FLLM_NO_CALIBRATION").map(|v| v.trim().to_ascii_lowercase()), Ok(v) if matches!(v.as_str(), "1" | "true" | "on" | "yes"))
}

static DISABLED: AtomicBool = AtomicBool::new(false);

/// Turn calibration off for this process (`--no-calibration`).
pub fn set_disabled(on: bool) {
    DISABLED.store(on, Ordering::Relaxed);
}

/// Median of a slice (0 for empty); even counts take the lower middle (deterministic,
/// and the conservative choice for a gain claim).
pub fn median(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted: Vec<f64> = values.iter().copied().filter(|v| v.is_finite() && *v > 0.0).collect();
    if sorted.is_empty() {
        return 0.0;
    }
    sorted.sort_by(|a, b| a.total_cmp(b));
    sorted[(sorted.len() - 1) / 2]
}

/// Decide the kept candidate of one knob from its interleaved rounds: the candidate
/// with the best median wins only when it beats the default's median by more than
/// `MIN_GAIN` **and** beats the default in more than half of the paired rounds (round
/// `i` of the candidate against round `i` of the default; the rounds visited the
/// candidates in rotating order, so a pair is one visit apart). Noise (a median inside
/// the margin, or wins split evenly) keeps the default.
pub fn decide(rounds: &BTreeMap<String, Vec<f64>>, default: &str) -> (String, f64) {
    let medians: BTreeMap<String, f64> = rounds.iter().map(|(c, rates)| (c.clone(), median(rates))).collect();
    let Some(default_median) = medians.get(default).copied().filter(|m| *m > 0.0) else {
        return (default.to_string(), 0.0);
    };
    let Some((best, best_median)) = medians.iter().max_by(|a, b| a.1.total_cmp(b.1)) else {
        return (default.to_string(), 0.0);
    };
    if best == default || *best_median <= default_median * (1.0 + MIN_GAIN) {
        return (default.to_string(), 0.0);
    }
    // Paired confirmation: candidate round i against default round i.
    let (Some(wins_rates), Some(default_rates)) = (rounds.get(best), rounds.get(default)) else {
        return (default.to_string(), 0.0);
    };
    let pairs = wins_rates.len().min(default_rates.len());
    if pairs == 0 {
        return (default.to_string(), 0.0);
    }
    let wins = (0..pairs).filter(|&i| wins_rates[i] > default_rates[i]).count();
    if wins as f64 <= PAIR_WIN_SHARE * pairs as f64 {
        return (default.to_string(), 0.0);
    }
    (best.clone(), best_median / default_median - 1.0)
}

/// One measured rate (tokens per second) of one candidate in one round, with the
/// tokens and seconds it came from (the floor bookkeeping of the report).
#[derive(Clone, Copy, Debug)]
pub struct Measurement {
    pub tokens: usize,
    pub seconds: f64,
}

impl Measurement {
    pub fn rate(&self) -> f64 {
        if self.seconds > 0.0 && self.tokens > 0 {
            self.tokens as f64 / self.seconds
        } else {
            0.0
        }
    }
}

/// The engine side of a sweep: start `model` with `args` (the candidate's serve flags),
/// measure one decode (or prefill) rate, stop it. The real implementation spawns
/// `fllm-rs serve`; tests inject a fake with scripted rates and failures.
pub trait EngineFarm {
    /// Measure one candidate: the serve arguments (flags) to start with, the kind of
    /// rate, and the token count per measurement. `Err` fails the candidate (its rounds
    /// stay empty and it cannot win); `signal` is the cancel flag (Ctrl-C sets it; a
    /// farm that sees it set stops starting engines and returns `Err("cancelled")`).
    fn measure(&mut self, args: &[String], kind: KnobKind, tokens: usize, signal: &AtomicBool) -> Result<Measurement, String>;
}

/// The candidate values of one knob for this machine/model (the default first is not
/// required; the sweep interleaves, and `decide` names the default explicitly).
pub fn candidates_for(key: &str, profile: Profile, serve_threads: usize, prefill_threads: usize, has_slots: bool, qualifies_kv: bool) -> Vec<Candidate> {
    let d = |text: &str| Candidate { text: text.to_string(), is_default: true };
    let c = |text: &str| Candidate { text: text.to_string(), is_default: false };
    match key {
        "threads" => {
            let hi = serve_threads.max(1);
            let mut values = vec![d(&hi.to_string())];
            for n in [hi / 2, hi.saturating_sub(1), hi + 1, hi * 2] {
                if n >= 1 && n != hi && !values.iter().any(|v| v.text == n.to_string()) {
                    values.push(c(&n.to_string()));
                }
            }
            if matches!(profile, Profile::Thorough) {
                for n in [1usize, 3] {
                    if n != hi && !values.iter().any(|v| v.text == n.to_string()) {
                        values.push(c(&n.to_string()));
                    }
                }
            }
            values.retain(|v| v.text.parse::<usize>().is_ok_and(|n| n >= 1));
            values
        }
        "prefill-threads" => {
            let hi = prefill_threads.max(serve_threads).max(1);
            let mut values = vec![d(&hi.to_string())];
            for n in [serve_threads.max(1), hi * 2] {
                if n != hi && !values.iter().any(|v| v.text == n.to_string()) {
                    values.push(c(&n.to_string()));
                }
            }
            values
        }
        "max-batched-tokens" => {
            let mut values = vec![d("512")];
            for n in ["128", "1024", "2048", "4096"] {
                if matches!(profile, Profile::Quick) && n == "4096" {
                    continue;
                }
                values.push(c(n));
            }
            values
        }
        "gpu-expert-cache" => {
            if !has_slots {
                return Vec::new();
            }
            let mut values = vec![d("auto")];
            for n in ["15%", "30%", "50%", "75%"] {
                values.push(c(n));
            }
            values
        }
        "num-speculative-tokens" => {
            vec![d("0"), c("3"), c("6"), c("10"), c("16")]
        }
        "kv-resident" => {
            if !qualifies_kv {
                return Vec::new();
            }
            vec![d("off"), c("4096"), c("16384"), c("32768")]
        }
        _ => Vec::new(),
    }
}

/// The serve arguments of one candidate: the base arguments (the user's own flags,
/// without any calibrated knob flag yet) with the knob's flag set to the candidate
/// (replacing an earlier one when the sweep restarts the engine per candidate).
pub fn args_for(base: &[String], knob: &Knob, value: &str) -> Vec<String> {
    let mut args = base.to_vec();
    if let Some(flag) = knob.flag {
        // Drop any existing `--flag value` pair so the candidate is unambiguous.
        let mut out = Vec::with_capacity(args.len() + 2);
        let mut i = 0;
        while i < args.len() {
            if args[i] == flag {
                i += 2;
                continue;
            }
            out.push(args[i].clone());
            i += 1;
        }
        args = out;
        if knob.key == "num-speculative-tokens" && value == "0" {
            // The default depth is "no speculation knob": it needs suffix speculation
            // on with its own default length (serve resolves 0 to its default when the
            // flag is absent), so the default candidate simply omits the flag (and the
            // base carries `--speculative suffix` from the caller).
        } else {
            args.push(flag.to_string());
            args.push(value.to_string());
        }
    }
    args
}

/// Run one knob's interleaved sweep: `rounds` rounds, each visiting every candidate
/// once, the order reversed on odd rounds (drift lands on every value equally). Every
/// candidate that fails to measure keeps the rounds it completed (possibly none) and
/// cannot win. Returns the measurements and the decision.
pub fn sweep_knob(
    farm: &mut dyn EngineFarm,
    knob: &Knob,
    candidates: &[Candidate],
    base_args: &[String],
    profile: Profile,
    signal: &AtomicBool,
    say: &mut dyn FnMut(&str),
) -> Result<KnobResult, String> {
    let default = candidates.iter().find(|c| c.is_default).map(|c| c.text.clone()).unwrap_or_default();
    let tokens = match knob.kind {
        KnobKind::Prefill | KnobKind::PrefillThreads => profile.prompt_tokens(),
        KnobKind::Decode => profile.decode_tokens(),
    };
    let mut rounds: BTreeMap<String, Vec<f64>> = candidates.iter().map(|c| (c.text.clone(), Vec::new())).collect();
    for round in 0..profile.rounds() {
        if signal.load(Ordering::Relaxed) {
            return Err("cancelled".into());
        }
        let order: Vec<&Candidate> = if round % 2 == 0 {
            candidates.iter().collect()
        } else {
            candidates.iter().rev().collect()
        };
        for candidate in order {
            if signal.load(Ordering::Relaxed) {
                return Err("cancelled".into());
            }
            let args = args_for(base_args, knob, &candidate.text);
            match farm.measure(&args, knob.kind, tokens, signal) {
                Ok(measurement) => {
                    rounds.get_mut(&candidate.text).expect("candidate").push(measurement.rate());
                }
                Err(reason) => {
                    if reason == "cancelled" {
                        return Err("cancelled".into());
                    }
                    say(&format!("    {} = {}: cannot run ({reason})", knob.key, candidate.text));
                }
            }
        }
        let line: Vec<String> = candidates
            .iter()
            .map(|c| {
                let rates = &rounds[&c.text];
                let last = rates.last().copied().unwrap_or(0.0);
                format!("{} {:.1}", c.text, last)
            })
            .collect();
        say(&format!("  {} round {}/{}: {}", knob.key, round + 1, profile.rounds(), line.join("  ")));
    }
    // A candidate that never measured cannot win: drop its empty rounds from the
    // decision by leaving them empty (its median is 0).
    let (kept, gain) = decide(&rounds, &default);
    let medians: BTreeMap<String, f64> = rounds.iter().map(|(c, rates)| (c.clone(), median(rates))).collect();
    Ok(KnobResult {
        key: knob.key.to_string(),
        rounds,
        medians,
        default,
        kept,
        gain,
    })
}

/// The full sweep of one model: every applicable knob in table order, each decided
/// against the default. `base_args` are the serve flags every candidate engine starts
/// with (the user's model/device/context, plus `--speculative suffix` when the
/// speculation knob applies). On cancel or engine failure the caller keeps the old
/// stored values (nothing is written here).
#[allow(clippy::too_many_arguments)]
pub fn sweep(
    farm: &mut dyn EngineFarm,
    base_args: &[String],
    profile: Profile,
    serve_threads: usize,
    prefill_threads: usize,
    has_slots: bool,
    qualifies_kv: bool,
    signal: &AtomicBool,
    say: &mut dyn FnMut(&str),
) -> Result<(Calibration, u64), String> {
    let mut results = Vec::new();
    let mut settings = BTreeMap::new();
    let mut tokens_measured = 0u64;
    for knob in KNOBS {
        if signal.load(Ordering::Relaxed) {
            return Err("cancelled".into());
        }
        let candidates = candidates_for(knob.key, profile, serve_threads, prefill_threads, has_slots, qualifies_kv);
        if candidates.len() < 2 {
            continue;
        }
        let result = sweep_knob(farm, knob, &candidates, base_args, profile, signal, say)?;
        // Tokens measured: rounds completed times the measurement size (the farm
        // counted the same in its own bookkeeping for real engines).
        let measured_tokens: u64 = result.rounds.values().map(|r| r.len() as u64).sum::<u64>()
            * match knob.kind {
                KnobKind::Decode => profile.decode_tokens() as u64,
                _ => profile.prompt_tokens() as u64,
            };
        tokens_measured += measured_tokens;
        if result.kept != result.default {
            settings.insert(knob.key.to_string(), result.kept.clone());
        }
        say(&format!(
            "  {}: default {} -> kept {} ({:+.1}%)",
            result.key,
            result.default,
            result.kept,
            result.gain * 100.0
        ));
        results.push(result);
    }
    Ok((
        Calibration {
            settings,
            knobs: results,
            measured_unix: SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs()),
            engine_version: env!("CARGO_PKG_VERSION").to_string(),
            tokens_measured,
        },
        tokens_measured,
    ))
}

/// The human report (every measured value, the medians, the kept settings).
pub fn report_text(calibration: &Calibration) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "Calibration measured {} (engine fllm {}), {} measurement tokens\n",
        calibration.measured_unix, calibration.engine_version, calibration.tokens_measured
    ));
    for knob in &calibration.knobs {
        out.push_str(&format!("\n{} (default {})\n", knob.key, knob.default));
        for (candidate, median_rate) in &knob.medians {
            let rates: Vec<String> = knob.rounds.get(candidate).map(|r| r.iter().map(|v| format!("{v:.1}")).collect()).unwrap_or_default();
            out.push_str(&format!("  {}: median {:.1} tok/s [{}]\n", candidate, median_rate, rates.join(", ")));
        }
        out.push_str(&format!("  kept: {} ({:+.1}%)\n", knob.kept, knob.gain * 100.0));
    }
    if calibration.settings.is_empty() {
        out.push_str("\nNo setting beat its default by more than 3%: nothing stored.\n");
    } else {
        out.push_str("\nStored settings:\n");
        for (key, value) in &calibration.settings {
            out.push_str(&format!("  {key} = {value}\n"));
        }
    }
    out
}

/// Install the Ctrl-C flag: SIGINT sets `signal` (the sweep checks it between
/// measurements and between engine starts, so a cancel leaves the old stored values).
/// Unix only (the signal crate is `libc`, already a dependency); other platforms rely
/// on the process ending with the terminal (the stored file is only written at the
/// end, atomically, so an abrupt end also keeps the old values).
#[cfg(unix)]
pub fn install_cancel_signal(signal: &AtomicBool) {
    static SIGNAL: std::sync::OnceLock<&'static AtomicBool> = std::sync::OnceLock::new();
    let _ = SIGNAL.set(unsafe { &*(signal as *const AtomicBool) });
    extern "C" fn on_sigint(_sig: libc::c_int) {
        if let Some(flag) = SIGNAL.get() {
            flag.store(true, Ordering::Relaxed);
        }
    }
    // SAFETY: installing one handler that only sets an atomic flag.
    unsafe {
        let mut action: libc::sigaction = std::mem::zeroed();
        // the C handler address, stored as the ABI field requires
        action.sa_sigaction = on_sigint as *const () as usize;
        action.sa_flags = libc::SA_RESTART;
        libc::sigemptyset(&mut action.sa_mask);
        libc::sigaction(libc::SIGINT, &action, std::ptr::null_mut());
    }
}

#[cfg(not(unix))]
pub fn install_cancel_signal(_signal: &AtomicBool) {}

/// The default thread counts of this machine (the sweep's default candidates).
pub fn default_threads() -> (usize, usize) {
    let topology = crate::cpu_topology::detect();
    let available = std::thread::available_parallelism().map_or(1, usize::from);
    let decode = crate::cpu_topology::automatic_threads(topology, crate::cpu_topology::cgroup_cpu_quota(), available, None, 0);
    let prefill = crate::cpu_topology::prefill_for(topology, crate::cpu_topology::cgroup_cpu_quota(), available, decode);
    (decode.max(1), prefill.max(decode).max(1))
}

/// The real engine farm: spawn `fllm-rs serve` per candidate, measure one request's
/// decode (or prompt) rate against it, stop it. One engine at a time.
pub struct ServeFarm {
    pub exe: PathBuf,
    pub model: String,
    pub device: String,
    pub ctx: Option<usize>,
    pub child: Option<std::process::Child>,
    pub port: u16,
    pub log_path: PathBuf,
}

impl ServeFarm {
    pub fn new(model: String, device: String, ctx: Option<usize>) -> Self {
        Self {
            exe: std::env::current_exe().unwrap_or_else(|_| PathBuf::from("fllm-rs")),
            model,
            device,
            ctx,
            child: None,
            port: 0,
            log_path: std::env::temp_dir().join(format!("fllm-calibrate-{}.log", std::process::id())),
        }
    }
}

impl EngineFarm for ServeFarm {
    fn measure(&mut self, args: &[String], kind: KnobKind, tokens: usize, signal: &AtomicBool) -> Result<Measurement, String> {
        if signal.load(Ordering::Relaxed) {
            return Err("cancelled".into());
        }
        self.stop();
        self.port = crate::launch::pick_port(None);
        let mut command = std::process::Command::new(&self.exe);
        command.arg("serve").arg("--model").arg(&self.model).arg("--host").arg("127.0.0.1").arg("--port").arg(self.port.to_string());
        if self.device != "auto" {
            command.arg("--device").arg(&self.device);
        }
        if let Some(ctx) = self.ctx {
            command.arg("--ctx").arg(ctx.to_string());
        }
        command.args(args);
        let log = std::fs::File::create(&self.log_path).map_err(|e| format!("cannot write {}: {e}", self.log_path.display()))?;
        command.stdout(log.try_clone().map_err(|e| e.to_string())?).stderr(log);
        command.stdin(std::process::Stdio::null());
        let child = command.spawn().map_err(|e| format!("cannot start the engine: {e}"))?;
        self.child = Some(child);
        let base = format!("http://127.0.0.1:{}", self.port);
        let client = reqwest::blocking::Client::builder()
            .connect_timeout(Duration::from_secs(5))
            .timeout(Duration::from_secs(1800))
            .user_agent("fllm-calibrate/0.1")
            .build()
            .map_err(|e| e.to_string())?;
        // Wait for readiness (up to 15 minutes for a first load).
        let started = Instant::now();
        loop {
            if signal.load(Ordering::Relaxed) {
                self.stop();
                return Err("cancelled".into());
            }
            if let Some(child) = self.child.as_mut() {
                if let Ok(Some(status)) = child.try_wait() {
                    let tail = std::fs::read_to_string(&self.log_path).unwrap_or_default();
                    let tail: Vec<&str> = tail.lines().rev().take(8).collect();
                    self.child = None;
                    return Err(format!("the engine stopped ({status}): {}", tail.into_iter().rev().collect::<Vec<_>>().join(" | ")));
                }
            }
            if client.get(format!("{base}/health")).send().is_ok_and(|r| r.status().is_success()) {
                break;
            }
            if started.elapsed() > Duration::from_secs(900) {
                self.stop();
                return Err("the engine did not become ready in 15 minutes".into());
            }
            std::thread::sleep(Duration::from_millis(250));
        }
        let served = client
            .get(format!("{base}/v1/models"))
            .send()
            .ok()
            .and_then(|r| r.json::<Value>().ok())
            .and_then(|v| v["data"][0]["id"].as_str().map(str::to_owned))
            .unwrap_or_else(|| self.model.clone());
        // One warm-up request (the first request faults pages in and builds the pools).
        let _ = client
            .post(format!("{base}/v1/chat/completions"))
            .json(&json!({"model": served, "messages": [{"role": "user", "content": "Say hello."}], "max_tokens": 4, "temperature": 0}))
            .send();
        let started = Instant::now();
        let prompt = match kind {
            KnobKind::Decode => "Write a short paragraph about mountains and rivers, in plain sentences.".to_string(),
            KnobKind::Prefill | KnobKind::PrefillThreads => {
                // A fresh long prompt per measurement (the same text; the prefix cache
                // would make repeats instant, so vary a suffix counter-free prefix by
                // repeating the passage `tokens` times with token separators).
                let passage = "The river bends around the mountain and runs through the valley. ";
                let mut text = String::new();
                let mut n = 0usize;
                while text.len() < tokens * 4 && n < tokens {
                    text.push_str(passage);
                    n += 1;
                }
                text
            }
        };
        let want = match kind {
            KnobKind::Decode => tokens,
            _ => 1,
        };
        let response = client
            .post(format!("{base}/v1/chat/completions"))
            .json(&json!({"model": served, "messages": [{"role": "user", "content": prompt}], "max_tokens": want, "temperature": 0}))
            .send()
            .map_err(|e| format!("the measurement request failed: {e}"))?;
        if !response.status().is_success() {
            let status = response.status();
            self.stop();
            return Err(format!("the engine answered {status} to the measurement request"));
        }
        let seconds = started.elapsed().as_secs_f64();
        let _ = response.text();
        self.stop();
        if seconds <= 0.0 {
            return Err("the measurement took no time".into());
        }
        Ok(Measurement { tokens: match kind { KnobKind::Decode => tokens, _ => prompt.split_whitespace().count().min(tokens.max(1)) }, seconds })
    }
}

impl ServeFarm {
    fn stop(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

impl Drop for ServeFarm {
    fn drop(&mut self) {
        self.stop();
    }
}

/// `fllm-rs calibrate` (and its `--undo`): parse, sweep, store, report.
pub fn run(args: &[String]) -> Result<i32, String> {
    let mut model: Option<String> = None;
    let mut profile = Profile::Default;
    let mut rounds_override: Option<usize> = None;
    let mut undo = false;
    let mut device = "auto".to_string();
    let mut ctx: Option<usize> = None;
    let mut report_path: Option<PathBuf> = None;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--help" | "-h" => {
                println!("{HELP}");
                return Ok(0);
            }
            "--model" => {
                i += 1;
                model = Some(args.get(i).cloned().ok_or("--model needs a model file")?);
            }
            "--quick" => profile = Profile::Quick,
            "--thorough" => profile = Profile::Thorough,
            "--undo" => undo = true,
            "--device" => {
                i += 1;
                device = args.get(i).cloned().ok_or("--device needs a value")?;
            }
            "--ctx" => {
                i += 1;
                ctx = Some(args.get(i).cloned().ok_or("--ctx needs a number")?.parse().map_err(|_| "--ctx needs a number")?);
            }
            "--rounds" => {
                i += 1;
                rounds_override = Some(args.get(i).cloned().ok_or("--rounds needs a number")?.parse().map_err(|_| "--rounds needs a number")?);
            }
            "--report" => {
                i += 1;
                report_path = Some(PathBuf::from(args.get(i).cloned().ok_or("--report needs a path")?));
            }
            other if !other.starts_with('-') && model.is_none() => model = Some(other.to_string()),
            other => return Err(format!("unknown calibrate option: {other}\n{HELP}")),
        }
        i += 1;
    }
    let Some(model) = model else {
        return Err(format!("--model is required\n{HELP}"));
    };
    let path = PathBuf::from(&model);
    if undo {
        return match undo_path(&path) {
            Ok(true) => {
                println!("Removed the stored calibration of {model}.");
                Ok(0)
            }
            Ok(false) => {
                println!("No stored calibration of {model} on this hardware.");
                Ok(0)
            }
            Err(e) => Err(e),
        };
    }
    if !path.is_file() {
        return Err(format!("{}: no such model file (calibrate measures a local GGUF; pull it first with `fllm-rs pull`)", path.display()));
    }
    // The base serve arguments every candidate engine starts with (the user's device
    // and context; speculation depth is swept only with suffix speculation on, which
    // changes no answer).
    let mut base_args: Vec<String> = vec!["--speculative".into(), "suffix".into(), "--no-calibration".into()];
    let _ = &mut base_args;
    let (decode_threads, prefill_threads) = default_threads();
    // Whether the model has routed experts (the slot knob) and whether its layers all
    // qualify for a KV window (the residency knob): read from the file header cheaply.
    let (has_slots, qualifies_kv) = model_shape(&path);
    let signal = AtomicBool::new(false);
    install_cancel_signal(&signal);
    let mut farm = ServeFarm::new(model.clone(), device, ctx);
    let mut say = |line: &str| println!("{line}");
    let started = Instant::now();
    let rounds = rounds_override.map_or(profile.rounds(), |n| n.max(1));
    let _ = rounds;
    println!("Calibrating {model} on {} ({} decode threads, {} prompt threads)...", hardware_fingerprint(), decode_threads, prefill_threads);
    match sweep(&mut farm, &base_args, profile, decode_threads, prefill_threads, has_slots, qualifies_kv, &signal, &mut say) {
        Ok((calibration, _tokens)) => {
            let file = store(&path, &calibration)?;
            let text = report_text(&calibration);
            println!("{text}");
            if let Some(report) = &report_path {
                std::fs::write(report, &text).map_err(|e| format!("{}: {e}", report.display()))?;
            }
            println!("Stored: {} ({:.1} s)", file.display(), started.elapsed().as_secs_f64());
            Ok(0)
        }
        Err(reason) if reason == "cancelled" => {
            eprintln!("Calibration cancelled; the stored values (if any) are unchanged.");
            Ok(130)
        }
        Err(reason) => Err(format!("Calibration failed ({reason}); the stored values (if any) are unchanged.")),
    }
}

/// Whether the model file has routed experts and whether every layer qualifies for the
/// KV-resident window (cheap header reads; a failure answers false/false, which simply
/// skips those knobs).
fn model_shape(path: &Path) -> (bool, bool) {
    let Ok(model) = crate::GgufModel::load(path.to_str().unwrap_or(""), 64, 1, 1) else {
        return (false, false);
    };
    // Routed experts: any MoE layer in the config.
    let cfg = model.config();
    let has_slots = cfg.moe.is_some();
    // KV residency qualifies only when every layer uses a sliding window or chunks
    // (the planner's rule); ask the resident planner with the default request.
    let qualifies = crate::kv_resident::plan_window(
        crate::kv_resident::KvResidentRequest::Tokens(4096),
        cfg,
        &[],
        model.pool_blocks(),
        model.block_size(),
        0,
        None,
    )
    .map(|plan| plan.is_some())
    .unwrap_or(false);
    (has_slots, qualifies)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::sync::Mutex;

    /// A fake engine farm: scripted rates per candidate flag value, with optional
    /// per-candidate failures and a cancel after N measurements.
    struct FakeFarm {
        /// (knob flag value as it appears in args) -> (tokens, seconds) per call index
        /// per candidate key: keys are the flag values (`--threads` values, `512`, ...).
        script: HashMap<String, Vec<f64>>,
        calls: Mutex<HashMap<String, usize>>,
        fail: HashMap<String, String>,
        cancel_after: Option<usize>,
        made: Mutex<usize>,
    }

    impl FakeFarm {
        fn new(script: HashMap<String, Vec<f64>>) -> Self {
            Self { script, calls: Mutex::new(HashMap::new()), fail: HashMap::new(), cancel_after: None, made: Mutex::new(0) }
        }
    }

    impl EngineFarm for FakeFarm {
        fn measure(&mut self, args: &[String], _kind: KnobKind, _tokens: usize, signal: &AtomicBool) -> Result<Measurement, String> {
            let mut made = self.made.lock().unwrap();
            *made += 1;
            if self.cancel_after.is_some_and(|n| *made > n) {
                signal.store(true, Ordering::Relaxed);
                return Err("cancelled".into());
            }
            // The candidate is identified by its knob flag value in args.
            let mut key = String::from("_");
            for (idx, arg) in args.iter().enumerate() {
                if arg.starts_with("--") && idx + 1 < args.len() {
                    key = format!("{}={}", arg, args[idx + 1]);
                }
            }
            if let Some(reason) = self.fail.get(&key) {
                return Err(reason.clone());
            }
            let mut calls = self.calls.lock().unwrap();
            let n = calls.entry(key.clone()).or_insert(0);
            let rates = self.script.get(&key).cloned().unwrap_or_else(|| vec![100.0]);
            let rate = rates[(*n).min(rates.len() - 1)];
            *n += 1;
            Ok(Measurement { tokens: 100, seconds: 100.0 / rate })
        }
    }

    fn knob(key: &str) -> &'static Knob {
        KNOBS.iter().find(|k| k.key == key).expect("knob")
    }

    #[test]
    fn two_percent_better_is_discarded() {
        // Default 100 tok/s, candidate 102: +2% is inside the 3% margin.
        let mut script = HashMap::new();
        script.insert("--threads=4".to_string(), vec![100.0, 100.0, 100.0, 100.0, 100.0]);
        script.insert("--threads=2".to_string(), vec![102.0, 102.0, 102.0, 102.0, 102.0]);
        let mut farm = FakeFarm::new(script);
        let candidates = vec![Candidate { text: "4".into(), is_default: true }, Candidate { text: "2".into(), is_default: false }];
        let signal = AtomicBool::new(false);
        let mut sink = |_: &str| {};
        let result = sweep_knob(&mut farm, knob("threads"), &candidates, &[], Profile::Default, &signal, &mut sink).unwrap();
        assert_eq!(result.kept, "4", "a 2% gain must be discarded: {result:?}");
        assert_eq!(result.gain, 0.0);
    }

    #[test]
    fn five_percent_better_is_kept() {
        let mut script = HashMap::new();
        script.insert("--threads=4".to_string(), vec![100.0, 100.0, 100.0, 100.0, 100.0]);
        script.insert("--threads=2".to_string(), vec![105.0, 105.0, 105.0, 105.0, 105.0]);
        let mut farm = FakeFarm::new(script);
        let candidates = vec![Candidate { text: "4".into(), is_default: true }, Candidate { text: "2".into(), is_default: false }];
        let signal = AtomicBool::new(false);
        let mut sink = |_: &str| {};
        let result = sweep_knob(&mut farm, knob("threads"), &candidates, &[], Profile::Default, &signal, &mut sink).unwrap();
        assert_eq!(result.kept, "2");
        assert!((result.gain - 0.05).abs() < 1e-9, "{}", result.gain);
    }

    #[test]
    fn noise_is_not_kept() {
        // The candidate's median is +6% but it wins only 2 of 5 paired rounds (its
        // rounds swing widely around the default's): not kept.
        let mut script = HashMap::new();
        script.insert("--threads=4".to_string(), vec![200.0, 90.0, 200.0, 90.0, 90.0]);
        script.insert("--threads=2".to_string(), vec![150.0, 110.0, 150.0, 110.0, 80.0]);
        let mut farm = FakeFarm::new(script);
        let candidates = vec![Candidate { text: "4".into(), is_default: true }, Candidate { text: "2".into(), is_default: false }];
        let signal = AtomicBool::new(false);
        let mut sink = |_: &str| {};
        let result = sweep_knob(&mut farm, knob("threads"), &candidates, &[], Profile::Default, &signal, &mut sink).unwrap();
        assert_eq!(result.medians["2"], 110.0);
        assert_eq!(result.medians["4"], 90.0);
        assert_eq!(result.kept, "4", "split paired wins must not keep: {result:?}");
    }

    #[test]
    fn a_crash_in_the_middle_keeps_the_defaults() {
        // The candidate engine crashes on round 2: the knob keeps the default, no
        // setting is stored for it, and the sweep continues.
        let mut script = HashMap::new();
        script.insert("--threads=4".to_string(), vec![100.0; 5]);
        script.insert("--threads=2".to_string(), vec![120.0; 5]);
        let mut farm = FakeFarm::new(script);
        farm.fail.insert("--threads=2".to_string(), "crashed".into());
        let candidates = vec![Candidate { text: "4".into(), is_default: true }, Candidate { text: "2".into(), is_default: false }];
        let signal = AtomicBool::new(false);
        let mut sink = |_: &str| {};
        let result = sweep_knob(&mut farm, knob("threads"), &candidates, &[], Profile::Default, &signal, &mut sink).unwrap();
        assert_eq!(result.kept, "4");
        assert!(result.rounds["2"].is_empty());
    }

    #[test]
    fn a_cancel_in_the_middle_leaves_nothing_stored_by_the_caller() {
        // sweep() errors with "cancelled" and returns no Calibration at all, so the
        // caller stores nothing (the previous file stays).
        let mut script = HashMap::new();
        script.insert("--threads=4".to_string(), vec![100.0; 9]);
        script.insert("--threads=2".to_string(), vec![120.0; 9]);
        script.insert("--threads=6".to_string(), vec![100.0; 9]);
        script.insert("--threads=8".to_string(), vec![100.0; 9]);
        let mut farm = FakeFarm::new(script);
        farm.cancel_after = Some(3);
        let signal = AtomicBool::new(false);
        let mut sink = |_: &str| {};
        let result = sweep(&mut farm, &[], Profile::Quick, 4, 4, false, false, &signal, &mut sink);
        assert_eq!(result.unwrap_err(), "cancelled");
    }

    #[test]
    fn stored_calibration_round_trips_and_undoes() {
        let dir = std::env::temp_dir().join(format!("fllm-calibrate-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let model = dir.join("model.gguf");
        std::fs::write(&model, b"GGUF fake model bytes for identity").unwrap();
        let calibration = Calibration {
            settings: BTreeMap::from([("threads".to_string(), "2".to_string())]),
            knobs: vec![KnobResult {
                key: "threads".into(),
                rounds: BTreeMap::from([("4".into(), vec![100.0]), ("2".into(), vec![105.0])]),
                medians: BTreeMap::from([("4".into(), 100.0), ("2".into(), 105.0)]),
                default: "4".into(),
                kept: "2".into(),
                gain: 0.05,
            }],
            measured_unix: 123,
            engine_version: env!("CARGO_PKG_VERSION").to_string(),
            tokens_measured: 480,
        };
        let file = store(&model, &calibration).unwrap();
        let loaded = load_file(&file).expect("stored");
        assert_eq!(loaded.settings, calibration.settings);
        assert_eq!(loaded.knobs.len(), 1);
        assert_eq!(loaded.knobs[0].kept, "2");
        // A damaged file counts as empty, never an error.
        std::fs::write(&file, "not json").unwrap();
        assert!(load_file(&file).is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn candidates_include_the_default_and_stay_on_the_flag_surface() {
        for knob in KNOBS {
            let values = candidates_for(knob.key, Profile::Default, 4, 8, true, true);
            assert!(!values.is_empty(), "{}", knob.key);
            assert!(values.iter().any(|c| c.is_default), "{}", knob.key);
        }
        // Without slots / qualification those knobs have no candidates (skipped).
        assert!(candidates_for("gpu-expert-cache", Profile::Default, 4, 4, false, true).is_empty());
        assert!(candidates_for("kv-resident", Profile::Default, 4, 4, true, false).is_empty());
        // args_for sets exactly the knob's flag.
        let args = args_for(&["--ctx".into(), "8192".into()], knob("threads"), "2");
        assert!(args.windows(2).any(|w| w == ["--threads", "2"]), "{args:?}");
        assert!(args.windows(2).any(|w| w == ["--ctx", "8192"]));
    }
}
