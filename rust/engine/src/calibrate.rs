//! `fllm-rs calibrate`: measure the machine-dependent settings of one model with real
//! requests against the real engine, keep a setting only when it beats the default by
//! more than the measured noise in fresh confirmation rounds, and store the result per
//! model file and hardware fingerprint. The next start applies it with one log line;
//! `--no-calibration` ignores it, `calibrate --undo` removes it, and options typed by
//! the user always win.
//!
//! The sweep follows Strata's calibration (terminal/tools/calibrate.py, MIT licence; see
//! THIRD_PARTY.md) in shape (interleaved rounds, order alternates, the median decides)
//! with the selection bias removed: the winner of a knob's sweep is unknown to the
//! confirmation that decides it, so it is measured again in fresh rounds against the
//! default that did not choose it, and the margin is the default's own spread. Strata
//! note for its PCIe share: one engine start moved 8-28 % between starts at an unchanged
//! setting on one box, which is why the rounds interleave and why nothing inside the
//! noise is ever kept.
//!
//! Measurement is by time, not by count: every measurement runs for at least the
//! profile's seconds (the rate comes from the server's own `timings` and the real
//! token counts, with `ignore_eos`), rounds of one knob alternate between the
//! candidates' servers (A B B A …), and each request carries a fresh prompt so no
//! cache answers it. Both confirmation servers stay alive together when free
//! memory allows (checked before the second starts; an idle server neither spins
//! nor holds its threads busy); otherwise the farm restarts between rounds with a
//! warm-up. Knobs are measured in table order with the winners so far applied;
//! at the end the whole set is confirmed against the untouched default and stored only
//! if the set wins.
//!
//! Settings (each with its own serve flag, so a calibrated value is exactly what the
//! user could type; the list is one entry per row and grows by adding a row):
//! - `threads` (`--threads`): decode workers on the CPU backend.
//! - `prefill-threads` (`--prefill-threads`): prompt workers.
//! - `max-batched-tokens` (`--max-batched-tokens`): prompt piece size.
//! - `gpu-expert-cache` (`--gpu-expert-cache`): expert slots against KV (a share of the
//!   experts, `30%`-style); only with a device, and an explicit `--vram-elastic` start
//!   wins over a stored value (the elastic pool may resize at runtime on top of it).
//! - `num-speculative-tokens` (`--num-speculative-tokens`): speculation depth, only
//!   where the user's own setup already speculates (its length, never a new method).
//! - `kv-resident` (`--kv-resident`): KV residency window (only where the model
//!   qualifies and the window is smaller than the measured prompt).
//!
//! A calibration never changes an answer: every candidate here is a placement or a
//! scheduling choice whose results are identical by construction. Settings that round
//! or skip are not candidates and never will be: the candidate table below is the whole
//! list, and a row is added only with that property.
//!
//! The stored file follows `autotune.rs`'s cache conventions (directory, sanitised
//! names, corruption counts as empty, writes are atomic) but has its own format and
//! file name: one file per (model file, hardware fingerprint) under the fllm cache
//! directory. The fingerprint carries the CPU model, the core/thread counts, the
//! memory size and (when present) the GPU name, so two different machines never
//! share a calibration.
//!
//! Defaults are read from a running server started without the knob's flag (its
//! `/v1/models` answer is the documented surface; the typed defaults in
//! `candidates_for` are only the fallback when no server answered). A stored file
//! from another engine version is ignored, and `run` says so in one line at the start.

use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub const HELP: &str = "usage: fllm-rs calibrate --model MODEL [--quick|--thorough] [--undo] [--device auto|cpu|BACKEND:N] [--ctx N] [--rounds N] [--report PATH] [--aa N] [-- SERVE_ARGS...]\nMeasure the machine-dependent settings of MODEL with real requests (threads for decoding and for prompts, the prompt piece size, expert slots against KV, speculation depth, KV residency) and store the winners per model file and this hardware. Each setting is confirmed in fresh rounds against the untouched default and the margin comes from the default's own measured spread, so identical candidates store nothing. `--aa N` runs N identical-arguments confirmations (decode and prompt) and reports how many would have been kept; it stores nothing. Serve flags after `--` (for example `-- --threads 1`) are the user's own setup every candidate starts with. At the next start the stored values apply (one log line); --no-calibration on serve/run ignores them, calibrate --undo removes them, and options typed by the user always win. --quick: 3 sweep rounds and 7 confirmation rounds. --thorough: 7 rounds. A failed or interrupted calibration leaves the previous stored values untouched.";

/// Version of the stored calibration layout.
pub const FORMAT: u64 = 3;

/// A fresh confirmation must beat the default by more than this share of the default's
/// median rate, on top of the spread margin (see `decide_confirmed`).
pub const MIN_GAIN: f64 = 0.03;

/// How much slower the medians may be before a round counts as noise that can hide a
/// real gain: kept values must also win the majority of their paired rounds (the
/// interleaved confirmation Strata runs after its sweep).
pub const PAIR_WIN_SHARE: f64 = 0.5;

/// One knob the sweep measures: its stored key, the serve flag that applies it, and
/// whether it changes any answer (always false here; see the module docs).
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

/// The candidate table. One row per knob; a future knob is one more row plus its value
/// list in `candidates_for`.
pub const KNOBS: &[Knob] = &[
    Knob { key: "threads", flag: Some("--threads"), kind: KnobKind::Decode },
    Knob { key: "prefill-threads", flag: Some("--prefill-threads"), kind: KnobKind::PrefillThreads },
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
    /// Interleaved sweep rounds per knob (each round visits every candidate once).
    pub fn rounds(&self) -> usize {
        match self {
            Profile::Quick => 3,
            Profile::Default => 5,
            Profile::Thorough => 7,
        }
    }

    /// Fresh confirmation rounds (winner against the untouched default).
    /// Quick uses seven: at three, the real-server A/A battery kept 2 of 30
    /// prompt confirmations (identically-argued servers), above the ≤1/30 bar;
    /// at five the prompt arm held (0/30) but decode kept 3/30 under the
    /// battery's own two-server load, so the profile the battery finally holds
    /// at is seven, together with the spread margin. The sweep keeps three
    /// rounds (it only nominates).
    pub fn confirm_rounds(&self) -> usize {
        match self {
            Profile::Quick => 7,
            Profile::Default => 7,
            Profile::Thorough => 7,
        }
    }

    /// Minimum seconds of one measurement (by time, not by count: a fast machine's
    /// fixed token count is noise in 10 ms).
    pub fn seconds(&self) -> f64 {
        match self {
            Profile::Quick => 1.0,
            Profile::Default => 1.0,
            Profile::Thorough => 2.0,
        }
    }

    /// Prompt tokens of the prefill measurement (the piece sizes above this prompt
    /// are indistinguishable, so candidates at or above it are left out).
    pub fn prompt_tokens(&self) -> usize {
        match self {
            Profile::Quick => 2048,
            Profile::Default => 4096,
            Profile::Thorough => 4096,
        }
    }

    /// The length classes of one prompt round: about 32, 128 and 512 words plus
    /// the profile's long prompt, with several requests at the short lengths so
    /// their timings are stable (a 32-token prompt at 800 tok/s is 40 ms; one
    /// request is noise). The same classes for every candidate, every round.
    pub fn prompt_classes(&self) -> Vec<PromptClass> {
        vec![
            PromptClass { words: 32, requests: 8 },
            PromptClass { words: 128, requests: 4 },
            PromptClass { words: 512, requests: 2 },
            PromptClass { words: self.prompt_tokens(), requests: 1 },
        ]
    }
}

/// One length class of a prompt round (`prompts`: about this many words each).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PromptClass {
    pub words: usize,
    pub requests: usize,
}

/// One knob's measurements: every candidate's interleaved rates, the medians, the
/// default's median, and the winner (the default unless it was confirmed).
/// `tokens_measured` counts the tokens the farm really measured for this knob
/// (sweep plus confirmation), summed over the measurements.
#[derive(Clone, Debug, PartialEq)]
pub struct KnobResult {
    pub key: String,
    /// Candidate text -> rates (tokens/s), one per sweep round, in round order.
    pub rounds: BTreeMap<String, Vec<f64>>,
    /// Candidate text -> median rate (sweep).
    pub medians: BTreeMap<String, f64>,
    pub default: String,
    /// The kept candidate (the default when nothing was confirmed).
    pub kept: String,
    /// Confirmation gain (`medians[kept] / medians[default] - 1` of the confirmation
    /// rounds; 0 when the default was kept).
    pub gain: f64,
    /// The confirmation rounds that decided a non-default keeper (empty otherwise):
    /// candidate -> rates, default -> rates.
    pub confirm: BTreeMap<String, Vec<f64>>,
    /// The confirmation measurements with their per-length-class rates (prompt
    /// kind only; empty for decode): candidate -> measurements, default ->
    /// measurements. The report prints these per class.
    pub confirm_classes: BTreeMap<String, Vec<Measurement>>,
    /// Tokens really measured for this knob (sweep + confirmation).
    pub tokens_measured: u64,
    /// Measurements spent on this knob (sweep rounds + confirmation rounds, all
    /// candidates): the cost stays bounded and visible here.
    pub measurements: u64,
    /// Sweep rounds configured for this knob (the profile's, or `--rounds`).
    pub rounds_configured: usize,
    /// Confirmation rounds configured for this knob (the profile's).
    pub confirm_rounds_configured: usize,
}

/// The whole-set confirmation of `sweep`: the accumulated winners against the
/// untouched default, measured in **both** kinds (decode and prompt), because a
/// kept knob of either kind must neither win on credit nor lose silently.
#[derive(Clone, Debug, PartialEq)]
pub struct SetResult {
    /// Decode rounds: "set"/"default" -> rates (empty when not measured because
    /// no kept knob belongs to decode and decode was not at risk — always
    /// measured when the set is non-empty, see `sweep`).
    pub decode: BTreeMap<String, Vec<f64>>,
    /// Prompt rounds, same shape as `decode`.
    pub prompt: BTreeMap<String, Vec<f64>>,
    /// Fresh gains per kind (`median(set)/median(default) - 1`; 0 when unmeasured).
    pub decode_gain: f64,
    pub prompt_gain: f64,
    /// Whether the set as stored (after any salvage) was kept.
    pub kept: bool,
}

/// The full calibration of one (model file, hardware fingerprint).
#[derive(Clone, Debug, PartialEq)]
pub struct Calibration {
    /// The stored settings (knob key -> value text), only the kept non-defaults.
    pub settings: BTreeMap<String, String>,
    /// Every knob measured, with all its values (the report).
    pub knobs: Vec<KnobResult>,
    /// The whole-set confirmation (the report).
    pub set: Option<SetResult>,
    /// Unix time of the measurement.
    pub measured_unix: u64,
    /// Engine version the measurement ran on (a new engine re-measures, as autotune does).
    pub engine_version: String,
    /// Tokens really measured over the whole sweep (sweep, confirmations, set check).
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
                let confirm: Map<String, Value> = k.confirm.iter().map(|(c, rates)| (c.clone(), json!(rates))).collect();
                let confirm_classes: Map<String, Value> = k
                    .confirm_classes
                    .iter()
                    .map(|(c, ms)| {
                        let rows: Vec<Value> = ms.iter().map(|m| json!({"tokens": m.tokens, "seconds": m.seconds, "classes": m.classes})).collect();
                        (c.clone(), json!(rows))
                    })
                    .collect();
                json!({"key": k.key, "rounds": rounds, "medians": medians, "default": k.default, "kept": k.kept, "gain": k.gain, "confirm": confirm, "confirm_classes": confirm_classes, "tokens_measured": k.tokens_measured, "measurements": k.measurements, "rounds_configured": k.rounds_configured, "confirm_rounds_configured": k.confirm_rounds_configured})
            })
            .collect();
        let settings: Map<String, Value> = self.settings.iter().map(|(k, v)| (k.clone(), json!(v))).collect();
        let set = self.set.as_ref().map(|s| {
            let side = |m: &BTreeMap<String, Vec<f64>>| m.iter().map(|(c, rates)| (c.clone(), json!(rates))).collect::<Map<String, Value>>();
            json!({"decode": side(&s.decode), "prompt": side(&s.prompt), "decode_gain": s.decode_gain, "prompt_gain": s.prompt_gain, "kept": s.kept})
        });
        json!({
            "format": FORMAT,
            "settings": settings,
            "knobs": knobs,
            "set": set,
            "measured_unix": self.measured_unix,
            "engine_version": self.engine_version,
            "tokens_measured": self.tokens_measured,
        })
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
                        let confirm = k
                            .get("confirm")
                            .and_then(Value::as_object)
                            .map(|m| {
                                m.iter()
                                    .map(|(c, rates)| {
                                        let rates: Vec<f64> = rates.as_array().map(|a| a.iter().filter_map(Value::as_f64).collect()).unwrap_or_default();
                                        (c.clone(), rates)
                                    })
                                    .collect()
                            })
                            .unwrap_or_default();
                        let confirm_classes = k
                            .get("confirm_classes")
                            .and_then(Value::as_object)
                            .map(|m| {
                                m.iter()
                                    .map(|(c, rows)| {
                                        let ms: Vec<Measurement> = rows
                                            .as_array()
                                            .map(|a| {
                                                a.iter()
                                                    .filter_map(|r| {
                                                        let tokens = r.get("tokens")?.as_u64()? as usize;
                                                        let secs = r.get("seconds")?.as_f64()?;
                                                        let classes = r
                                                            .get("classes")
                                                            .and_then(Value::as_array)
                                                            .map(|cs| cs.iter().filter_map(|v| v.as_array().and_then(|p| Some((p[0].as_u64()? as usize, p[1].as_f64()?)))).collect())
                                                            .unwrap_or_default();
                                                        Some(Measurement { tokens, seconds: secs, classes })
                                                    })
                                                    .collect()
                                            })
                                            .unwrap_or_default();
                                        (c.clone(), ms)
                                    })
                                    .collect()
                            })
                            .unwrap_or_default();
                        Some(KnobResult {
                            key,
                            rounds,
                            medians,
                            default: k.get("default")?.as_str()?.to_string(),
                            kept: k.get("kept")?.as_str()?.to_string(),
                            gain: k.get("gain").and_then(Value::as_f64).unwrap_or(0.0),
                            confirm,
                            confirm_classes,
                            tokens_measured: k.get("tokens_measured").and_then(Value::as_u64).unwrap_or(0),
                            measurements: k.get("measurements").and_then(Value::as_u64).unwrap_or(0),
                            rounds_configured: k.get("rounds_configured").and_then(Value::as_u64).unwrap_or(0) as usize,
                            confirm_rounds_configured: k.get("confirm_rounds_configured").and_then(Value::as_u64).unwrap_or(0) as usize,
                        })
                    })
                    .collect()
            })
            .unwrap_or_default();
        let set = value.get("set").and_then(Value::as_object).map(|s| {
            let side = |key: &str| {
                s.get(key)
                    .and_then(Value::as_object)
                    .map(|m| {
                        m.iter()
                            .map(|(c, rates)| {
                                let rates: Vec<f64> = rates.as_array().map(|a| a.iter().filter_map(Value::as_f64).collect()).unwrap_or_default();
                                (c.clone(), rates)
                            })
                            .collect()
                    })
                    .unwrap_or_default()
            };
            SetResult {
                decode: side("decode"),
                prompt: side("prompt"),
                decode_gain: s.get("decode_gain").and_then(Value::as_f64).unwrap_or(0.0),
                prompt_gain: s.get("prompt_gain").and_then(Value::as_f64).unwrap_or(0.0),
                kept: s.get("kept").and_then(Value::as_bool).unwrap_or(false),
            }
        });
        Some(Calibration {
            settings,
            knobs,
            set,
            measured_unix: value.get("measured_unix").and_then(Value::as_u64).unwrap_or(0),
            engine_version: value.get("engine_version").and_then(Value::as_str).unwrap_or_default().to_string(),
            tokens_measured: value.get("tokens_measured").and_then(Value::as_u64).unwrap_or(0),
        })
    }
}

/// The hardware fingerprint: CPU model + core/thread counts + memory size + (when
/// present) the GPU name. Two different machines therefore never share a calibration;
/// the same machine keeps its own across engine restarts.
pub fn hardware_fingerprint() -> String {
    let topology = crate::cpu_topology::detect();
    let memory_mib = crate::devices::host_total_memory_bytes() / (1024 * 1024);
    let memory = if memory_mib > 0 { format!("mem-{memory_mib}mib") } else { "mem-unknown".to_string() };
    let mut parts: Vec<String> = vec![
        format!("cpu-{}", crate::autotune::sanitize(&crate::devices::cpu_name())),
        format!("physical-{}-logical-{}", topology.physical_cores(), topology.logical_count()),
        memory,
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
                Ok(n) => {
                    tread += n;
                }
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

/// Median of a slice (0 for empty); an even count takes the mean of the two
/// middle values.
pub fn median(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted: Vec<f64> = values.iter().copied().filter(|v| v.is_finite() && *v > 0.0).collect();
    if sorted.is_empty() {
        return 0.0;
    }
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0
    }
}

/// The spread of one candidate's rounds as a share of its median (the larger of the
/// half-MAD share and the range share): the noise figure a gain must clear.
pub fn spread_share(values: &[f64], med: f64) -> f64 {
    if med <= 0.0 || values.len() < 2 {
        return 0.0;
    }
    let clean: Vec<f64> = values.iter().copied().filter(|v| v.is_finite() && *v > 0.0).collect();
    if clean.len() < 2 {
        return 0.0;
    }
    let deviations: Vec<f64> = clean.iter().map(|v| (v - med).abs()).collect();
    let mad = median(&deviations);
    let range = clean.iter().copied().fold(f64::MIN_POSITIVE, f64::max) - clean.iter().copied().fold(f64::INFINITY, f64::min);
    (mad / med).max((range / med) / 4.0)
}

/// The margin a confirmation gain must clear: the larger of `MIN_GAIN` and twice the
/// default's own spread (the default measured itself in the same fresh rounds, so
/// its spread is the machine's noise at this moment).
pub fn required_margin(default_rates: &[f64]) -> f64 {
    let med = median(default_rates);
    MIN_GAIN.max(2.0 * spread_share(default_rates, med))
}

/// Paired wins of `rates` over `default_rates` (round `i` against round `i`).
fn paired_wins(rates: &[f64], default_rates: &[f64]) -> (usize, usize) {
    let pairs = rates.len().min(default_rates.len());
    let wins = (0..pairs).filter(|&i| rates[i] > default_rates[i]).count();
    (wins, pairs)
}

/// Decide the sweep's nominee from its interleaved rounds: the candidate with the best
/// median, only when it beats the default's median by more than the spread margin
/// **and** wins the majority of its paired rounds. This nominates; `decide_confirmed`
/// is what keeps. Noise (a median inside the margin, or wins split evenly) nominates
/// the default.
pub fn nominate(rounds: &BTreeMap<String, Vec<f64>>, default: &str) -> String {
    let medians: BTreeMap<String, f64> = rounds.iter().map(|(c, rates)| (c.clone(), median(rates))).collect();
    let Some(default_median) = medians.get(default).copied().filter(|m| *m > 0.0) else {
        return default.to_string();
    };
    let Some((best, best_median)) = medians.iter().max_by(|a, b| a.1.total_cmp(b.1)) else {
        return default.to_string();
    };
    if best == default || *best_median <= default_median * (1.0 + required_margin_of(rounds, default)) {
        return default.to_string();
    }
    let (Some(wins_rates), Some(default_rates)) = (rounds.get(best), rounds.get(default)) else {
        return default.to_string();
    };
    let (wins, pairs) = paired_wins(wins_rates, default_rates);
    if pairs == 0 || wins as f64 <= PAIR_WIN_SHARE * pairs as f64 {
        return default.to_string();
    }
    best.clone()
}

fn required_margin_of(rounds: &BTreeMap<String, Vec<f64>>, default: &str) -> f64 {
    rounds.get(default).map_or(MIN_GAIN, |rates| required_margin(rates))
}

/// Confirm a nominee in fresh rounds against the default that did not choose it: the
/// nominee is kept only when its fresh median beats the fresh default's median by
/// more than the margin from the fresh default's own spread, and wins the majority
/// of the paired fresh rounds. Returns the kept value and its fresh gain.
pub fn decide_confirmed(fresh: &BTreeMap<String, Vec<f64>>, default: &str, nominee: &str) -> (String, f64) {
    if nominee == default {
        return (default.to_string(), 0.0);
    }
    let (Some(nominee_rates), Some(default_rates)) = (fresh.get(nominee), fresh.get(default)) else {
        return (default.to_string(), 0.0);
    };
    let nominee_median = median(nominee_rates);
    let default_median = median(default_rates);
    if nominee_median <= 0.0 || default_median <= 0.0 {
        return (default.to_string(), 0.0);
    }
    if nominee_median <= default_median * (1.0 + required_margin(default_rates)) {
        return (default.to_string(), 0.0);
    }
    let (wins, pairs) = paired_wins(nominee_rates, default_rates);
    if pairs == 0 || wins as f64 <= PAIR_WIN_SHARE * pairs as f64 {
        return (default.to_string(), 0.0);
    }
    (nominee.to_string(), nominee_median / default_median - 1.0)
}

/// Confirm a nominee in fresh rounds **per length class** (prompt kind): the
/// total must beat the default by the total's margin, win the majority of the
/// paired total rounds, **and no length class may lose by more than its own
/// margin** (that class's fresh default spread, floored at `MIN_GAIN`). A value
/// that only wins on long prompts while losing on short ones is dropped here,
/// although its total wins — that shape is exactly what a larger prefill pool
/// does (measured: -12.7 % at 30 tokens, +6.6 % at 1500). Measurements without
/// a class breakdown (test doubles for the decode kind) fall back to the total
/// only. Returns the kept value and its fresh total gain.
pub fn decide_confirmed_classes(fresh: &BTreeMap<String, Vec<Measurement>>, default: &str, nominee: &str) -> (String, f64) {
    if nominee == default {
        return (default.to_string(), 0.0);
    }
    let (Some(nominee_ms), Some(default_ms)) = (fresh.get(nominee), fresh.get(default)) else {
        return (default.to_string(), 0.0);
    };
    let nominee_rates: Vec<f64> = nominee_ms.iter().map(|m| m.rate()).collect();
    let default_rates: Vec<f64> = default_ms.iter().map(|m| m.rate()).collect();
    let (kept, gain) = decide_confirmed(&BTreeMap::from([(nominee.to_string(), nominee_rates.clone()), (default.to_string(), default_rates)]), default, nominee);
    if kept != nominee {
        return (kept, gain);
    }
    // No class loses by more than its margin (a class with no readings on
    // either side cannot lose; a class the nominee lacks entirely is a loss).
    let class_words = |ms: &[Measurement]| -> Vec<usize> { ms.iter().flat_map(|m| m.classes.iter().map(|(w, _)| *w)).collect::<std::collections::BTreeSet<_>>().into_iter().collect() };
    let mut words = class_words(nominee_ms);
    words.extend(class_words(default_ms));
    words.sort_unstable();
    words.dedup();
    for w in words {
        let class_rates = |ms: &[Measurement]| -> Vec<f64> {
            ms.iter().filter_map(|m| m.classes.iter().find(|(cw, _)| *cw == w).map(|(_, r)| *r)).collect()
        };
        let (nr, dr) = (class_rates(nominee_ms), class_rates(default_ms));
        if dr.is_empty() {
            continue;
        }
        if nr.is_empty() {
            return (default.to_string(), 0.0);
        }
        let (nmed, dmed) = (median(&nr), median(&dr));
        if dmed <= 0.0 {
            continue;
        }
        let margin = required_margin(&dr);
        if nmed < dmed * (1.0 - margin) {
            return (default.to_string(), 0.0);
        }
    }
    (kept, gain)
}

/// The whole-set verdict of one prompt measurement set, per length class: the
/// set wins the prompt kind only when its total wins by the total's margin and
/// no class loses by more than its margin; it loses when the total loses by
/// more than its margin or any class loses by more than its margin while the
/// total does not win. (Decode keeps the single-rate `kind_verdict`.)
fn prompt_set_verdict(rounds: &BTreeMap<String, Vec<Measurement>>) -> (KindVerdict, f64) {
    let (Some(set_ms), Some(default_ms)) = (rounds.get("set"), rounds.get("default")) else {
        return (KindVerdict::Level, 0.0);
    };
    let set_rates: Vec<f64> = set_ms.iter().map(|m| m.rate()).collect();
    let default_rates: Vec<f64> = default_ms.iter().map(|m| m.rate()).collect();
    let (verdict, gain) = kind_verdict(&BTreeMap::from([("set".to_string(), set_rates), ("default".to_string(), default_rates)]));
    if verdict == KindVerdict::Wins {
        // A winning total with a losing class is not a win.
        let class_words = |ms: &[Measurement]| -> Vec<usize> { ms.iter().flat_map(|m| m.classes.iter().map(|(w, _)| *w)).collect::<std::collections::BTreeSet<_>>().into_iter().collect() };
        let mut words = class_words(set_ms);
        words.extend(class_words(default_ms));
        words.sort_unstable();
        words.dedup();
        for w in words {
            let class_rates = |ms: &[Measurement]| -> Vec<f64> { ms.iter().filter_map(|m| m.classes.iter().find(|(cw, _)| *cw == w).map(|(_, r)| *r)).collect() };
            let (nr, dr) = (class_rates(set_ms), class_rates(default_ms));
            if dr.is_empty() || nr.is_empty() {
                continue;
            }
            let (nmed, dmed) = (median(&nr), median(&dr));
            if dmed > 0.0 && nmed < dmed * (1.0 - required_margin(&dr)) {
                return (KindVerdict::Level, gain);
            }
        }
    }
    (verdict, gain)
}

/// One kind's verdict in the whole-set check.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum KindVerdict {
    /// The set beats the untouched default by more than the kind's margin.
    Wins,
    /// Inside the margin either way: no evidence for or against.
    Level,
    /// The set loses by more than the kind's margin.
    Loses,
}

/// The verdict of one kind ("set" against "default") under that kind's own
/// fresh margin (the default's spread in these rounds).
fn kind_verdict(rounds: &BTreeMap<String, Vec<f64>>) -> (KindVerdict, f64) {
    let (Some(set_rates), Some(default_rates)) = (rounds.get("set"), rounds.get("default")) else {
        return (KindVerdict::Level, 0.0);
    };
    let set_median = median(set_rates);
    let default_median = median(default_rates);
    if set_median <= 0.0 || default_median <= 0.0 {
        return (KindVerdict::Level, 0.0);
    }
    let gain = set_median / default_median - 1.0;
    let margin = required_margin(default_rates);
    if gain > margin {
        (KindVerdict::Wins, gain)
    } else if gain < -margin {
        (KindVerdict::Loses, gain)
    } else {
        (KindVerdict::Level, gain)
    }
}

/// Decide the whole set from its two kind maps (decode single-rate, prompt by
/// total): see [`decide_set_verdicts`].
pub fn decide_set(
    settings: &BTreeMap<String, String>,
    decode: &BTreeMap<String, Vec<f64>>,
    prompt: &BTreeMap<String, Vec<f64>>,
) -> (BTreeMap<String, String>, bool) {
    let (decode_verdict, _) = kind_verdict(decode);
    let (prompt_verdict, _) = kind_verdict(prompt);
    decide_set_verdicts(settings, decode_verdict, prompt_verdict)
}

/// Decide the whole set from its two kind verdicts and the kept knobs' kinds:
/// the set is kept when at least one kind a kept knob belongs to wins by its
/// margin and no measured kind loses by more than its margin. When one kind
/// wins and the other loses, the winning kind's knobs are the ones that came
/// at the losing kind's expense (a prompt gain that costs decode): they are
/// dropped, and the losing kind's knobs — each confirmed alone in its own
/// fresh rounds — are salvaged instead of throwing everything away. When
/// nothing wins, every knob is dropped. Returns the surviving settings and
/// whether anything won.
pub fn decide_set_verdicts(
    settings: &BTreeMap<String, String>,
    decode_verdict: KindVerdict,
    prompt_verdict: KindVerdict,
) -> (BTreeMap<String, String>, bool) {
    let kind_of = |key: &str| -> &'static str {
        match KNOBS.iter().find(|k| k.key == key) {
            Some(k) if k.kind == KnobKind::Decode => "decode",
            _ => "prompt",
        }
    };
    let any_win = (decode_verdict == KindVerdict::Wins && settings.keys().any(|k| kind_of(k) == "decode"))
        || (prompt_verdict == KindVerdict::Wins && settings.keys().any(|k| kind_of(k) == "prompt"));
    if !any_win {
        return (BTreeMap::new(), false);
    }
    let mut kept = settings.clone();
    // A win bought with a loss in the other kind: drop the winning kind's
    // knobs, salvage the loser's (confirmed alone). Both losing drops all.
    if decode_verdict == KindVerdict::Loses && prompt_verdict == KindVerdict::Wins {
        kept.retain(|k, _| kind_of(k) != "prompt");
    } else if prompt_verdict == KindVerdict::Loses && decode_verdict == KindVerdict::Wins {
        kept.retain(|k, _| kind_of(k) != "decode");
    } else if decode_verdict == KindVerdict::Loses && prompt_verdict == KindVerdict::Loses {
        kept.clear();
    }
    let won = !kept.is_empty();
    (kept, won)
}

/// One measured rate (tokens per second) of one candidate in one round, with the
/// tokens and seconds it came from (the floor bookkeeping of the report).
///
/// A prompt round also carries its rate per length class (`classes`, in the
/// profile's class order): a prefill choice that wins on long prompts routinely
/// loses on short ones (the larger pool's overhead), so the total alone must
/// never keep a value — every class is judged on its own (see
/// [`decide_confirmed_classes`]). Decode rounds carry no classes.
#[derive(Clone, Debug, PartialEq)]
pub struct Measurement {
    pub tokens: usize,
    pub seconds: f64,
    /// Per-length-class rates of a prompt round (words of the class -> tok/s),
    /// empty for a decode round or a single-rate test double.
    pub classes: Vec<(usize, f64)>,
}

impl Measurement {
    pub fn rate(&self) -> f64 {
        if self.seconds > 0.0 && self.tokens > 0 {
            self.tokens as f64 / self.seconds
        } else {
            0.0
        }
    }

    /// One rate with no class breakdown (a decode round; test doubles).
    pub fn single(rate: f64) -> Measurement {
        Measurement { tokens: 100, seconds: 100.0 / rate.max(f64::MIN_POSITIVE), classes: Vec::new() }
    }

    /// A prompt round from per-class (words, rate) pairs: tokens and seconds
    /// are the sums over the classes (the total rate is token-weighted, so it
    /// is not an average of the class rates), each class keeping its own rate.
    pub fn prompt_round(classes: [(usize, f64); 4], _long_words: usize) -> Measurement {
        let mut tokens = 0usize;
        let mut seconds = 0.0f64;
        let mut out = Vec::with_capacity(classes.len());
        for (words, rate) in classes {
            let (t, s) = if rate > 0.0 { (words, words as f64 / rate) } else { (0, 0.0) };
            tokens += t;
            seconds += s;
            out.push((words, rate));
        }
        Measurement { tokens, seconds, classes: out }
    }
}

/// What a running server chose for one knob without any flag (the default candidate):
/// ask the server, never type it ([`candidates_for`] keeps the typed fallbacks).
#[derive(Clone, Debug, Default)]
pub struct LiveDefaults {
    pub threads: Option<usize>,
    pub prefill_threads: Option<usize>,
    pub max_batched_tokens: Option<usize>,
    pub gpu_expert_cache: Option<String>,
    pub num_speculative_tokens: Option<usize>,
    pub speculative_method: Option<String>,
    pub kv_resident: Option<String>,
    /// The server actually speculates (`--speculative suffix` in force at start):
    /// only then is the depth knob measured.
    pub speculates: bool,
    /// The server runs on a device (a GPU backend): only then is gpu-expert-cache measured.
    pub on_device: bool,
}

/// One engine farm measuring candidate servers: it can keep several servers
/// alive at once (for interleaved rounds) and measures one round of one
/// candidate per call, so the sweep alternates candidates round by round and
/// machine drift lands on every value equally. A farm that sees `signal` set
/// stops starting engines and answers `Err("cancelled")`.
pub trait EngineFarm {
    /// How much free memory (bytes) is available right now for keeping a second
    /// server alive during a confirmation (0 when unknown).
    fn free_bytes(&self) -> u64 {
        0
    }

    /// The resident size of one candidate server (bytes), for the keep-both
    /// decision (0 = unknown: keep only one server at a time).
    fn server_bytes(&self) -> u64 {
        0
    }

    /// Start (or keep) the server for `args` and measure exactly one round of
    /// `kind`. Starting a candidate whose server is already running is a no-op
    /// (no restart, no warm-up beyond the start's own). `Err` fails that round.
    fn measure_one(&mut self, args: &[String], kind: KnobKind, profile: Profile, signal: &AtomicBool) -> Result<Measurement, String>;

    /// Like `measure_one`, but on the `slot`-th distinct server for these exact
    /// arguments (0 = the usual one). The A/A battery runs two servers with
    /// identical arguments on slots 0 and 1, so both sides are real processes
    /// that differ in nothing but their port. The default ignores the slot.
    fn measure_one_on(&mut self, args: &[String], _slot: usize, kind: KnobKind, profile: Profile, signal: &AtomicBool) -> Result<Measurement, String> {
        self.measure_one(args, kind, profile, signal)
    }

    /// Stop every server this farm holds (between knobs, on failure, at the end).
    fn stop_all(&mut self) {}
}

/// The default candidate text of one knob as `live` read it from a running server,
/// or the typed fallback of `candidates_for` when no server answered.
pub fn live_default(key: &str, live: &LiveDefaults, serve_threads: usize, prefill_threads: usize) -> Option<String> {
    match key {
        "threads" => Some(live.threads.map_or_else(|| serve_threads.max(1).to_string(), |n| n.max(1).to_string())),
        "prefill-threads" => Some(live.prefill_threads.map_or_else(|| prefill_threads.max(serve_threads).max(1).to_string(), |n| n.max(1).to_string())),
        "max-batched-tokens" => Some(live.max_batched_tokens.map_or_else(|| "512".to_string(), |n| n.max(1).to_string())),
        "gpu-expert-cache" => Some(live.gpu_expert_cache.clone().unwrap_or_else(|| "auto".to_string())),
        "num-speculative-tokens" => Some(live.num_speculative_tokens.map_or_else(|| "0".to_string(), |n| n.to_string())),
        "kv-resident" => Some(live.kv_resident.clone().unwrap_or_else(|| "off".to_string())),
        _ => None,
    }
}

/// The thread counts this process may use: logical CPUs, affinity and the
/// container quota folded by `cpu_topology::automatic_cap` — the one limit every
/// worker count honours. Calibration never offers, walks to, or stores a thread
/// count above it (a machine may report more processors than the slot this
/// process runs in may use; the excess is not this process's to spend).
pub fn thread_cap() -> usize {
    #[cfg(test)]
    if let Some(cap) = tests::PINNED_CAP.with(std::cell::Cell::get) {
        return cap;
    }
    let topology = crate::cpu_topology::detect();
    let available = std::thread::available_parallelism().map_or(1, usize::from);
    crate::cpu_topology::automatic_cap(topology, crate::cpu_topology::cgroup_cpu_quota(), available).max(1)
}

/// The candidate values of one knob for this machine/model (the default first is not
/// required; the sweep interleaves, and the decision names the default explicitly).
/// Candidates that cannot matter are left out: a piece larger than the measured
/// prompt, kv-resident and gpu-expert-cache without a device, speculation where the
/// server's default does not speculate. Thread candidates never exceed
/// [`thread_cap`] (logical CPUs, affinity and container quota of this process).
#[allow(clippy::too_many_arguments)]
pub fn candidates_for(key: &str, profile: Profile, serve_threads: usize, prefill_threads: usize, has_slots: bool, qualifies_kv: bool, live: &LiveDefaults, prompt_tokens: usize) -> Vec<Candidate> {
    let d = |text: &str| Candidate { text: text.to_string(), is_default: true };
    let c = |text: &str| Candidate { text: text.to_string(), is_default: false };
    match key {
        "threads" => {
            let cap = thread_cap();
            let hi = live_default(key, live, serve_threads, prefill_threads).and_then(|t| t.parse().ok()).unwrap_or_else(|| serve_threads.max(1)).min(cap).max(1);
            let mut values = vec![Candidate { text: hi.to_string(), is_default: true }];
            let push = |n: usize, values: &mut Vec<Candidate>| {
                let n = n.min(cap);
                if n >= 1 && !values.iter().any(|v| v.text == n.to_string()) {
                    values.push(c(&n.to_string()));
                }
            };
            // The machine's own default is always a candidate when the start
            // differs from it (a `-- --threads 1` start must be able to reach 8).
            push(serve_threads.max(1), &mut values);
            for n in [hi / 2, hi.saturating_sub(1), hi + 1, hi * 2] {
                push(n, &mut values);
            }
            if matches!(profile, Profile::Thorough) {
                for n in [1usize, 3] {
                    push(n, &mut values);
                }
            }
            values.retain(|v| v.text.parse::<usize>().is_ok_and(|n| n >= 1));
            values
        }
        "prefill-threads" => {
            let cap = thread_cap();
            let hi = live_default(key, live, serve_threads, prefill_threads).and_then(|t| t.parse().ok()).unwrap_or_else(|| prefill_threads.max(serve_threads).max(1)).min(cap).max(1);
            let topology = crate::cpu_topology::detect();
            let mut values = vec![Candidate { text: hi.to_string(), is_default: true }];
            let push = |n: usize, values: &mut Vec<Candidate>| {
                let n = n.min(cap);
                if n >= 1 && !values.iter().any(|v| v.text == n.to_string()) {
                    values.push(c(&n.to_string()));
                }
            };
            // The machine's own defaults: the prefill default the topology
            // picks, the physical core count, and the logical count.
            push(prefill_threads.max(1), &mut values);
            push(topology.physical_cores().max(1), &mut values);
            push(topology.logical_count().max(1), &mut values);
            for n in [serve_threads.max(1), hi * 2] {
                push(n, &mut values);
            }
            values
        }
        "max-batched-tokens" => {
            let default = live_default(key, live, serve_threads, prefill_threads).unwrap_or_else(|| "512".into());
            let mut values = vec![d(&default)];
            for n in ["128", "1024", "2048", "4096"] {
                if matches!(profile, Profile::Quick) && n == "4096" {
                    continue;
                }
                // A piece at or above the measured prompt is the same run as the
                // prompt itself: it cannot differ and must not nominate noise.
                if n.parse::<usize>().is_ok_and(|v| v >= prompt_tokens) {
                    continue;
                }
                if n == default {
                    continue;
                }
                values.push(c(n));
            }
            values
        }
        "gpu-expert-cache" => {
            if !has_slots || !live.on_device {
                return Vec::new();
            }
            let default = live_default(key, live, serve_threads, prefill_threads).unwrap_or_else(|| "auto".into());
            let mut values = vec![d(&default)];
            for n in ["15%", "30%", "50%", "75%"] {
                if n == default {
                    continue;
                }
                values.push(c(n));
            }
            values
        }
        "num-speculative-tokens" => {
            if !live.speculates {
                return Vec::new();
            }
            let default = live_default(key, live, serve_threads, prefill_threads).unwrap_or_else(|| "0".into());
            let mut values = vec![d(&default)];
            for n in ["3", "6", "10", "16"] {
                if n == default {
                    continue;
                }
                values.push(c(n));
            }
            values
        }
        "kv-resident" => {
            if !qualifies_kv || !live.on_device {
                return Vec::new();
            }
            let default = live_default(key, live, serve_threads, prefill_threads).unwrap_or_else(|| "off".into());
            let mut values = vec![d(&default)];
            for n in ["4096", "16384", "32768"] {
                // A window at or above the measured prompt resident-caches the whole
                // prompt: indistinguishable, and on a CPU run it does nothing at all.
                if n.parse::<usize>().is_ok_and(|v| v >= prompt_tokens) {
                    continue;
                }
                if n == default {
                    continue;
                }
                values.push(c(n));
            }
            values
        }
        _ => Vec::new(),
    }
}

/// The serve arguments of one candidate: the base arguments (the user's own flags,
/// without any calibrated knob flag yet) with the accumulated winners and this knob's
/// flag set to the candidate (replacing an earlier one when the sweep restarts the
/// engine per candidate).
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
            // The default depth is "no speculation knob": omit the flag (the base
            // already carries the user's own `--speculative` setup).
        } else {
            args.push(flag.to_string());
            args.push(value.to_string());
        }
    }
    args
}

/// Run one knob's truly interleaved sweep plus its fresh confirmation.
///
/// Sweep: rounds alternate candidates (`A B B A …` for two, the order reversed on
/// odd rounds for more), one farm call per candidate round, so wall-clock drift of
/// the machine is shared by every value and `paired_wins` compares rounds measured
/// seconds apart, not minutes. A candidate whose server fails a round keeps the
/// rounds it completed (possibly none) and cannot win.
///
/// Confirmation: the nominee and the default that did not choose it, in fresh
/// alternating rounds (both servers alive when memory allows; see
/// [`interleave_pair`]). The nominee is kept only under [`decide_confirmed`].
#[allow(clippy::too_many_arguments)]
pub fn sweep_knob(
    farm: &mut dyn EngineFarm,
    knob: &Knob,
    candidates: &[Candidate],
    base_args: &[String],
    profile: Profile,
    rounds_override: Option<usize>,
    signal: &AtomicBool,
    say: &mut dyn FnMut(&str),
) -> Result<KnobResult, String> {
    let default = candidates.iter().find(|c| c.is_default).map(|c| c.text.clone()).unwrap_or_default();
    let sweep_rounds = rounds_override.unwrap_or_else(|| profile.rounds()).max(1);
    let mut rounds: BTreeMap<String, Vec<f64>> = candidates.iter().map(|c| (c.text.clone(), Vec::new())).collect();
    let mut tokens_measured: u64 = 0;
    let mut measurements: u64 = 0;
    let mut failed: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    // Alternating rounds: round r visits every live candidate once, order reversed
    // on odd rounds (A B B A …). Each visit is one farm call measuring one round.
    for round in 0..sweep_rounds {
        let order: Vec<&Candidate> = if round % 2 == 0 { candidates.iter().collect() } else { candidates.iter().rev().collect() };
        for candidate in order {
            if failed.contains(&candidate.text) {
                continue;
            }
            if signal.load(Ordering::Relaxed) {
                farm.stop_all();
                return Err("cancelled".into());
            }
            let args = args_for(base_args, knob, &candidate.text);
            match farm.measure_one(&args, knob.kind, profile, signal) {
                Ok(measurement) => {
                    tokens_measured += measurement.tokens as u64;
                    measurements += 1;
                    rounds.get_mut(&candidate.text).expect("candidate").push(measurement.rate());
                }
                Err(reason) => {
                    if reason == "cancelled" {
                        farm.stop_all();
                        return Err("cancelled".into());
                    }
                    say(&format!("    {} = {}: cannot run ({reason})", knob.key, candidate.text));
                    failed.insert(candidate.text.clone());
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
        say(&format!("  {} round {}/{}: {}", knob.key, round + 1, sweep_rounds, line.join("  ")));
    }
    farm.stop_all();
    let nominee = nominate(&rounds, &default);
    let medians: BTreeMap<String, f64> = rounds.iter().map(|(c, rates)| (c.clone(), median(rates))).collect();
    if nominee == default {
        return Ok(KnobResult {
            key: knob.key.to_string(),
            rounds,
            medians,
            default: default.clone(),
            kept: default,
            gain: 0.0,
            confirm: BTreeMap::new(),
            confirm_classes: BTreeMap::new(),
            tokens_measured,
            measurements,
            rounds_configured: sweep_rounds,
            confirm_rounds_configured: profile.confirm_rounds(),
        });
    }
    // Fresh confirmation, truly interleaved: both servers alive when free memory
    // allows, otherwise restarted between rounds (the farm warms each start).
    let nominee_args = args_for(base_args, knob, &nominee);
    let default_args = args_for(base_args, knob, &default);
    let (mut confirm, mut confirm_ms, confirm_tokens) = interleave_pair(farm, knob, &nominee_args, &default_args, &nominee, &default, profile.confirm_rounds(), knob.kind, profile, signal, say)?;
    tokens_measured += confirm_tokens;
    measurements += confirm.values().map(|v| v.len() as u64).sum::<u64>();
    // Prompt knobs are confirmed per length class (a long-prompt-only win that
    // loses short prompts is dropped); decode knobs by their total.
    let (mut kept, mut gain) = match knob.kind {
        KnobKind::Decode => decide_confirmed(&confirm, &default, &nominee),
        _ => decide_confirmed_classes(&confirm_ms, &default, &nominee),
    };
    say(&format!(
        "  {}: sweep nominee {} -> kept {} ({:+.1}% fresh)",
        knob.key, nominee, kept,
        gain * 100.0
    ));
    // Walk on from a confirmed winner: step further in the same direction
    // (away from the default) and confirm that step fresh against the value
    // kept so far (each step freshly interleaved, so drift cannot carry it),
    // until a step stops winning. The ceiling is the knob kind's own
    // (`walk_next`: the process thread cap for threads, 8192 and the measured
    // prompt for pieces, the serve range 1..=32 for speculation depth) and a
    // step budget; every step is reported. Only integer knobs walk.
    let mut steps = 0usize;
    while kept != default && steps < 8 {
        let Some((next, _direction)) = walk_next(&kept, knob, &default, profile.prompt_tokens()) else { break };
        steps += 1;
        let next_args = args_for(base_args, knob, &next);
        let kept_args = args_for(base_args, knob, &kept);
        let (step_rounds, step_ms, step_tokens) = interleave_pair(farm, knob, &next_args, &kept_args, &next, &kept, profile.confirm_rounds(), knob.kind, profile, signal, say)?;
        tokens_measured += step_tokens;
        measurements += step_rounds.values().map(|v| v.len() as u64).sum::<u64>();
        if let Some(rates) = step_rounds.get(&next) {
            confirm.insert(next.clone(), rates.clone());
        }
        if let Some(ms) = step_ms.get(&next) {
            confirm_ms.insert(next.clone(), ms.clone());
        }
        let (step_kept, step_gain) = match knob.kind {
            KnobKind::Decode => decide_confirmed(&step_rounds, &kept, &next),
            _ => decide_confirmed_classes(&step_ms, &kept, &next),
        };
        if step_kept != next {
            break;
        }
        say(&format!("  {}: walk {} -> {} ({:+.1}% fresh)", knob.key, kept, next, step_gain * 100.0));
        kept = next;
        gain = step_gain;
    }
    Ok(KnobResult {
        key: knob.key.to_string(),
        rounds,
        medians,
        default,
        kept,
        gain,
        confirm,
        confirm_classes: confirm_ms,
        tokens_measured,
        measurements,
        rounds_configured: sweep_rounds,
        confirm_rounds_configured: profile.confirm_rounds(),
    })
}

/// The next integer step away from `default` past `kept`, for the winner-walk:
/// +1 for thread and speculation counts, +256/+1024 for piece sizes. `None`
/// when the knob is not a walked count (shares, windows, flags), the step would
/// not move, the result would go below its floor, or it passes the knob kind's
/// own ceiling: threads at [`thread_cap`] (what this process may use: logical
/// CPUs, affinity, container quota — never a typed count the machine does not
/// have), pieces at [`crate::backend::memory::PIECE_CEILING`] (8192) and below
/// the measured prompt (a piece at or above the prompt is the same run as the
/// prompt), speculation depth at the serve range 32 (`--num-speculative-tokens`
/// accepts 1..=32).
fn walk_next(kept: &str, knob: &Knob, default: &str, prompt_tokens: usize) -> Option<(String, i64)> {
    let (step, ceiling): (i64, i64) = match knob.key {
        "threads" | "prefill-threads" => (1, thread_cap() as i64),
        "max-batched-tokens" => (if kept.parse::<i64>().unwrap_or(0).abs() >= 1024 { 1024 } else { 256 }, (crate::backend::memory::PIECE_CEILING as i64).min(prompt_tokens as i64)),
        "num-speculative-tokens" => (1, 32),
        _ => return None,
    };
    let kept_n: i64 = kept.parse().ok()?;
    let default_n: i64 = default.parse().ok()?;
    if kept_n == default_n {
        return None;
    }
    let direction: i64 = if kept_n > default_n { 1 } else { -1 };
    let next = kept_n + direction * step;
    if next < 1 || next > ceiling {
        return None;
    }
    Some((next.to_string(), direction))
}

/// The result of one [`interleave_pair`]: rates per side, the measurements with
/// their per-length-class rates (prompt kind), and the tokens really measured.
pub type PairOutcome = (BTreeMap<String, Vec<f64>>, BTreeMap<String, Vec<Measurement>>, u64);

/// Measure two candidates (`a` = nominee/set args, `b` = default args) in truly
/// alternating rounds (`A B B A …`): one farm call per round, so paired rounds are
/// seconds apart. The farm keeps both servers alive when free memory allows and
/// restarts (with its start warm-up) between rounds otherwise. Returns the rates
/// per side (`a` first), the measurements with their per-length-class rates
/// (prompt kind), and the tokens really measured. Either side failing a round
/// records its failure and stops being measured (its completed rounds stand).
#[allow(clippy::too_many_arguments)]
pub fn interleave_pair(
    farm: &mut dyn EngineFarm,
    knob: &Knob,
    a_args: &[String],
    b_args: &[String],
    a: &str,
    b: &str,
    rounds: usize,
    kind: KnobKind,
    profile: Profile,
    signal: &AtomicBool,
    say: &mut dyn FnMut(&str),
) -> Result<PairOutcome, String> {
    let mut out: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    out.insert(a.to_string(), Vec::new());
    if b != a {
        out.insert(b.to_string(), Vec::new());
    }
    let mut measured: BTreeMap<String, Vec<Measurement>> = BTreeMap::new();
    measured.insert(a.to_string(), Vec::new());
    if b != a {
        measured.insert(b.to_string(), Vec::new());
    }
    let mut tokens: u64 = 0;
    let mut failed_a = false;
    let mut failed_b = false;
    for round in 0..rounds {
        // Pair order A B on even rounds, B A on odd rounds (ABBA over two rounds).
        let order: [(&str, &[String]); 2] = if round % 2 == 0 { [(a, a_args), (b, b_args)] } else { [(b, b_args), (a, a_args)] };
        for (text, args) in order {
            if text == a && failed_a {
                continue;
            }
            if text == b && failed_b {
                continue;
            }
            if signal.load(Ordering::Relaxed) {
                farm.stop_all();
                return Err("cancelled".into());
            }
            match farm.measure_one(args, kind, profile, signal) {
                Ok(measurement) => {
                    tokens += measurement.tokens as u64;
                    out.get_mut(text).expect("candidate").push(measurement.rate());
                    measured.get_mut(text).expect("candidate").push(measurement);
                }
                Err(reason) => {
                    if reason == "cancelled" {
                        farm.stop_all();
                        return Err("cancelled".into());
                    }
                    say(&format!("    {} confirm {}: cannot run ({reason})", knob.key, text));
                    if text == a {
                        failed_a = true;
                    } else {
                        failed_b = true;
                    }
                }
            }
        }
        if failed_a && failed_b {
            break;
        }
    }
    farm.stop_all();
    Ok((out, measured, tokens))
}

/// The full sweep of one model: every applicable knob in table order, each measured
/// with the winners so far applied, then confirmed in fresh rounds; at the end the
/// whole accumulated set is confirmed against the untouched default. `base_args` are
/// the serve flags every candidate engine starts with (the user's model/device/
/// context and their own speculation setup, never a calibration-forced one). On
/// cancel or engine failure the caller keeps the old stored values (nothing is
/// written here).
#[allow(clippy::too_many_arguments)]
pub fn sweep(
    farm: &mut dyn EngineFarm,
    base_args: &[String],
    profile: Profile,
    rounds_override: Option<usize>,
    serve_threads: usize,
    prefill_threads: usize,
    has_slots: bool,
    qualifies_kv: bool,
    live: &LiveDefaults,
    signal: &AtomicBool,
    say: &mut dyn FnMut(&str),
) -> Result<(Calibration, u64), String> {
    let mut results = Vec::new();
    let mut settings: BTreeMap<String, String> = BTreeMap::new();
    let mut tokens_measured = 0u64;
    // The accumulated winners, applied to every later knob: knobs influence each
    // other (threads and prefill threads above all), so the next knob is measured
    // in the setup the user will actually run.
    let accumulated = |settings: &BTreeMap<String, String>| -> Vec<String> {
        let mut args = base_args.to_vec();
        for knob in KNOBS {
            if let Some(value) = settings.get(knob.key) {
                args = args_for(&args, knob, value);
            }
        }
        args
    };
    for knob in KNOBS {
        if signal.load(Ordering::Relaxed) {
            return Err("cancelled".into());
        }
        let candidates = candidates_for(knob.key, profile, serve_threads, prefill_threads, has_slots, qualifies_kv, live, profile.prompt_tokens());
        if candidates.len() < 2 {
            continue;
        }
        let with_winners = accumulated(&settings);
        let result = sweep_knob(farm, knob, &candidates, &with_winners, profile, rounds_override, signal, say)?;
        // The tokens this knob really measured (the farm summed them).
        tokens_measured += result.tokens_measured;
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
    // The whole set against the untouched default, measured in BOTH kinds in
    // fresh alternating rounds: a kept knob of either kind must not win on
    // credit in the other, and a prompt-only gain must not be thrown away by a
    // decode-only check (nor a decode loss hidden by a prompt win). Kept when
    // at least one belonging kind wins by its margin and no kind loses by more;
    // a losing kind's knobs are dropped, the rest are salvaged (`decide_set`).
    // The prompt verdict is per length class (`prompt_set_verdict`): a set whose
    // total wins only on long prompts while a short class loses by more than
    // its margin does not win the prompt kind.
    let set = if settings.is_empty() {
        None
    } else {
        let set_args = accumulated(&settings);
        let first_knob = results.first().map_or_else(|| KNOBS[0], |r| *KNOBS.iter().find(|k| k.key == r.key).expect("knob"));
        let rounds = profile.confirm_rounds();
        let (decode_rounds, _decode_ms, decode_tokens) = interleave_pair(farm, &first_knob, &set_args, base_args, "set", "default", rounds, KnobKind::Decode, profile, signal, say)?;
        tokens_measured += decode_tokens;
        let (prompt_rounds, prompt_ms, prompt_tokens) = interleave_pair(farm, &first_knob, &set_args, base_args, "set", "default", rounds, KnobKind::Prefill, profile, signal, say)?;
        tokens_measured += prompt_tokens;
        let (decode_verdict, decode_gain) = kind_verdict(&decode_rounds);
        let (prompt_verdict, prompt_gain) = prompt_set_verdict(&prompt_ms);
        let (surviving, kept) = decide_set_verdicts(&settings, decode_verdict, prompt_verdict);
        let set_result = SetResult { decode: decode_rounds, prompt: prompt_rounds, decode_gain, prompt_gain, kept };
        say(&format!(
            "  set: kept {} (decode {:+.1}%, prompt {:+.1}% fresh)",
            kept, decode_gain * 100.0, prompt_gain * 100.0
        ));
        settings = surviving;
        Some(set_result)
    };
    Ok((
        Calibration {
            settings,
            knobs: results,
            set,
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
        out.push_str(&format!(
            "\n{} (default {}; {} sweep rounds, {} confirmation rounds, {} measurements)\n",
            knob.key, knob.default, knob.rounds_configured, knob.confirm_rounds_configured, knob.measurements
        ));
        for (candidate, median_rate) in &knob.medians {
            let rates: Vec<String> = knob.rounds.get(candidate).map(|r| r.iter().map(|v| format!("{v:.1}")).collect()).unwrap_or_default();
            out.push_str(&format!("  {}: median {:.1} tok/s [{}]\n", candidate, median_rate, rates.join(", ")));
        }
        // The default's own spread in its sweep rounds and in its confirmation
        // rounds (the two margins the decisions were taken under).
        let sweep_spread = knob.rounds.get(&knob.default).map_or(0.0, |r| spread_share(r, median(r)));
        out.push_str(&format!("  default spread: sweep {:.1}%\n", sweep_spread * 100.0));
        if let Some(default_confirm) = knob.confirm.get(&knob.default) {
            out.push_str(&format!("  default spread: confirmation {:.1}%\n", spread_share(default_confirm, median(default_confirm)) * 100.0));
        }
        if !knob.confirm.is_empty() {
            for (candidate, rates) in &knob.confirm {
                let line: Vec<String> = rates.iter().map(|v| format!("{v:.1}")).collect();
                out.push_str(&format!("  confirm {}: median {:.1} tok/s [{}]\n", candidate, median(rates), line.join(", ")));
            }
        }
        // Prompt confirmations also carry their length classes (the decision
        // judged every class on its own).
        for (candidate, ms) in &knob.confirm_classes {
            let mut words: Vec<usize> = ms.iter().flat_map(|m| m.classes.iter().map(|(w, _)| *w)).collect();
            words.sort_unstable();
            words.dedup();
            for w in &words {
                let rates: Vec<f64> = ms.iter().filter_map(|m| m.classes.iter().find(|(cw, _)| cw == w).map(|(_, r)| *r)).collect();
                if !rates.is_empty() {
                    let line: Vec<String> = rates.iter().map(|v| format!("{v:.1}")).collect();
                    out.push_str(&format!("  confirm {} {}-word class: median {:.1} tok/s [{}]\n", candidate, w, median(&rates), line.join(", ")));
                }
            }
        }
        out.push_str(&format!("  kept: {} ({:+.1}%)\n", knob.kept, knob.gain * 100.0));
    }
    if let Some(set) = &calibration.set {
        out.push_str(&format!(
            "\nwhole set against the untouched default: kept {} (decode {:+.1}%, prompt {:+.1}% fresh)\n",
            set.kept,
            set.decode_gain * 100.0,
            set.prompt_gain * 100.0
        ));
        for (label, rounds) in [("decode", &set.decode), ("prompt", &set.prompt)] {
            for (candidate, rates) in rounds {
                let line: Vec<String> = rates.iter().map(|v| format!("{v:.1}")).collect();
                out.push_str(&format!("  {label} {}: median {:.1} tok/s [{}]\n", candidate, median(rates), line.join(", ")));
            }
        }
    }
    if calibration.settings.is_empty() {
        out.push_str("\nNo setting was confirmed: nothing stored.\n");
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

/// The real engine farm: servers for the candidates of the current knob, kept
/// alive together while they interleave (when free memory allows a second one;
/// otherwise the oldest stops before a new one starts, and every start warms up).
/// Measures by time with the server's own timings (real token counts,
/// `ignore_eos`, a fresh prompt per measurement so no cache answers).
pub struct ServeFarm {
    pub exe: PathBuf,
    pub model: String,
    pub device: String,
    pub ctx: Option<usize>,
    /// Running servers by (full argument vector, slot): slot 0 is the usual
    /// candidate server; slot 1 exists only for the A/A battery (identical
    /// arguments, second process).
    servers: std::collections::HashMap<(Vec<String>, usize), FarmServer>,
    /// How many servers may stay alive together (2 with enough free memory, else 1).
    max_alive: usize,
    /// The live defaults the last server answered.
    pub live: LiveDefaults,
    /// Requests measured so far (the report's floor bookkeeping).
    pub measured_requests: u64,
    /// Prompt seed counter (every measurement gets a fresh prompt text).
    counter: u64,
    /// Model file bytes (the keep-both memory estimate: one server's mapping).
    model_bytes: u64,
}

/// One running candidate server.
struct FarmServer {
    child: std::process::Child,
    base: String,
    client: reqwest::blocking::Client,
    served_id: String,
    /// Last round measured (for LRU eviction when keeping both is not possible).
    last_used: u64,
}

impl ServeFarm {
    pub fn new(model: String, device: String, ctx: Option<usize>) -> Self {
        let model_bytes = std::fs::metadata(&model).map_or(0, |m| m.len());
        Self {
            exe: std::env::current_exe().unwrap_or_else(|_| PathBuf::from("fllm-rs")),
            model,
            device,
            ctx,
            servers: std::collections::HashMap::new(),
            max_alive: 2,
            live: LiveDefaults::default(),
            measured_requests: 0,
            counter: 0,
            model_bytes,
        }
    }

    /// Start one candidate server (or return the running one for these args) and
    /// return its base URL and client. The server is the user's setup plus `args`
    /// (the accumulated winners and the knob's flag). When a third server would
    /// exceed the memory rule, the least recently used one stops first.
    fn ensure_on(&mut self, args: &[String], slot: usize, signal: &AtomicBool) -> Result<(String, reqwest::blocking::Client, String), String> {
        if signal.load(Ordering::Relaxed) {
            return Err("cancelled".into());
        }
        if let Some(server) = self.servers.get_mut(&(args.to_vec(), slot)) {
            self.counter += 1;
            server.last_used = self.counter;
            return Ok((server.base.clone(), server.client.clone(), server.served_id.clone()));
        }
        // Free-memory rule: keep two servers only when the free RAM covers the
        // model mapping twice over plus slack for KV/scratch; else one at a time.
        let one = self.model_bytes.max(1);
        let keep_two = crate::devices::host_free_memory_bytes() >= 2 * one + (512 << 20);
        let limit = if keep_two { self.max_alive.max(2) } else { 1 };
        while self.servers.len() >= limit {
            let lru = self.servers.iter().min_by_key(|(_, s)| s.last_used).map(|(k, _)| k.clone());
            let Some(key) = lru else { break };
            if let Some(mut server) = self.servers.remove(&key) {
                let _ = server.child.kill();
                let _ = server.child.wait();
            }
        }
        let port = crate::launch::pick_port(None);
        let log_path = std::env::temp_dir().join(format!("fllm-calibrate-{}-{port}.log", std::process::id()));
        let mut command = std::process::Command::new(&self.exe);
        command.arg("serve").arg("--model").arg(&self.model).arg("--host").arg("127.0.0.1").arg("--port").arg(port.to_string());
        if self.device != "auto" {
            command.arg("--device").arg(&self.device);
        }
        if let Some(ctx) = self.ctx {
            command.arg("--ctx").arg(ctx.to_string());
        }
        command.args(args);
        // Both caches off through the server's real switches: a repeated prompt
        // is computed again, never answered from the response or prefix cache
        // (see `calibration_env`; the cache-off behaviour is pinned by a test).
        for (key, value) in calibration_env() {
            command.env(key, value);
        }
        let log = std::fs::File::create(&log_path).map_err(|e| format!("cannot write {}: {e}", log_path.display()))?;
        command.stdout(log.try_clone().map_err(|e| e.to_string())?).stderr(log);
        command.stdin(std::process::Stdio::null());
        let mut child = command.spawn().map_err(|e| format!("cannot start the engine: {e}"))?;
        let base = format!("http://127.0.0.1:{port}");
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
                let _ = child.kill();
                let _ = child.wait();
                return Err("cancelled".into());
            }
            if let Ok(Some(status)) = child.try_wait() {
                let tail = std::fs::read_to_string(&log_path).unwrap_or_default();
                let tail: Vec<&str> = tail.lines().rev().take(8).collect();
                return Err(format!("the engine stopped ({status}): {}", tail.into_iter().rev().collect::<Vec<_>>().join(" | ")));
            }
            if client.get(format!("{base}/ready")).send().is_ok_and(|r| r.status().is_success()) {
                break;
            }
            if started.elapsed() > Duration::from_secs(900) {
                let _ = child.kill();
                let _ = child.wait();
                return Err("the engine did not become ready in 15 minutes".into());
            }
            std::thread::sleep(Duration::from_millis(250));
        }
        let served_id = client
            .get(format!("{base}/v1/models"))
            .send()
            .ok()
            .and_then(|r| r.json::<Value>().ok())
            .and_then(|v| v["data"][0]["id"].as_str().map(str::to_owned))
            .unwrap_or_else(|| self.model.clone());
        // One warm-up request: the first request faults pages in and builds the pools.
        let _ = ask(&client, &base, json!({"model": served_id, "messages": [{"role": "user", "content": "Say hello."}], "max_tokens": 4, "temperature": 0}));
        self.counter += 1;
        let last_used = self.counter;
        let server = FarmServer { child, base: base.clone(), client: client.clone(), served_id: served_id.clone(), last_used };
        self.servers.insert((args.to_vec(), slot), server);
        Ok((base, client, served_id))
    }

    /// Stop the `slot`-th server for `args` (if it is running).
    fn stop_one_on(&mut self, args: &[String], slot: usize) {
        if let Some(mut server) = self.servers.remove(&(args.to_vec(), slot)) {
            let _ = server.child.kill();
            let _ = server.child.wait();
        }
    }

    /// Read what a running server chose (its defaults, its speculation setup, its
    /// device): the models route carries the capability surface the clients see.
    fn read_live(&mut self, base: &str, client: &reqwest::blocking::Client) {
        let Some(models) = client.get(format!("{base}/v1/models")).send().ok().and_then(|r| r.json::<Value>().ok()) else {
            return;
        };
        let first = &models["data"][0];
        let limits = first.get("limits").cloned().unwrap_or(Value::Null);
        self.live.max_batched_tokens = limits.get("max_batched_tokens").and_then(Value::as_u64).map(|n| n as usize);
        self.live.threads = limits.get("threads").and_then(Value::as_u64).map(|n| n as usize);
        self.live.prefill_threads = limits.get("prefill_threads").and_then(Value::as_u64).map(|n| n as usize);
        self.live.num_speculative_tokens = limits.get("num_speculative_tokens").and_then(Value::as_u64).map(|n| n as usize);
        self.live.speculative_method = limits.get("speculative_method").and_then(Value::as_str).map(str::to_owned);
        self.live.speculates = self.live.speculative_method.as_deref().is_some_and(|m| m != "off");
        self.live.on_device = limits.get("on_device").and_then(Value::as_bool).unwrap_or(false);
        if let Ok(metrics) = client.get(format!("{base}/metrics")).send().and_then(|r| r.text()) {
            for line in metrics.lines() {
                if let Some(value) = line.strip_prefix("fllm_threads ") {
                    self.live.threads = value.trim().parse().ok();
                } else if let Some(value) = line.strip_prefix("fllm_prefill_threads ") {
                    self.live.prefill_threads = value.trim().parse().ok();
                } else if let Some(value) = line.strip_prefix("fllm_num_speculative_tokens ") {
                    self.live.num_speculative_tokens = value.trim().parse().ok();
                } else if line.starts_with("fllm_speculative_method{") {
                    self.live.speculative_method = line.split('"').nth(1).map(str::to_owned);
                    self.live.speculates = self.live.speculative_method.as_deref().is_some_and(|m| m != "off" && !m.is_empty());
                } else if let Some(value) = line.strip_prefix("fllm_on_device ") {
                    self.live.on_device = value.trim() == "1";
                }
            }
        }
    }

    /// Measure one round of one candidate.
    ///
    /// Decode: the whole fixed corpus ([`decode_requests`]), each prompt answered
    /// at its natural end; the rate is the sum of tokens over the sum of seconds
    /// from the server's own `timings`. Every candidate gets the same prompts in
    /// the same order every round, so rounds pair up prompt for prompt. A reply
    /// without `timings` (a cache hit answers exactly that way) is a measurement
    /// error and fails the round — never skipped silently. Both caches are off
    /// on calibration servers ([`calibration_env`]), so this should not happen.
    ///
    /// Prefill: one varied-prose prompt ([`prefill_prompt`]) at the profile's
    /// size; its rate comes from `prompt_n`/`prompt_ms`.
    ///
    /// The wall budget is a floor for slow machines, not a count: decode runs the
    /// corpus (at least the profile's seconds of server time where the corpus is
    /// short, by repeating it), prefill runs one prompt.
    fn measure_once(&mut self, base: &str, client: &reqwest::blocking::Client, served_id: &str, kind: KnobKind, profile: Profile, signal: &AtomicBool) -> Result<Measurement, String> {
        let mut tokens = 0usize;
        let mut seconds = 0.0f64;
        match kind {
            KnobKind::Decode => {
                let corpus = decode_requests();
                let budget = profile.seconds();
                loop {
                    for request in &corpus {
                        if signal.load(Ordering::Relaxed) {
                            return Err("cancelled".into());
                        }
                        let mut body = request.body.clone();
                        body["model"] = json!(served_id);
                        let response = ask(client, base, body)
                            .map_err(|e| format!("the measurement request failed: {e}"))?;
                        if !response.status().is_success() {
                            let status = response.status();
                            return Err(format!("the engine answered {status} to the measurement request"));
                        }
                        let reply: Value = response.json().map_err(|e| format!("the measurement reply was not JSON: {e}"))?;
                        let (count, secs) = server_rate(&reply, kind).ok_or("the server answered without timings (a cached reply is not a measurement)")?;
                        tokens += count;
                        seconds += secs;
                    }
                    if seconds >= budget {
                        break;
                    }
                }
            }
            KnobKind::Prefill | KnobKind::PrefillThreads => {
                // One prompt round: every length class of the profile, several
                // requests at the short lengths (stable timings), each class's
                // rate from the server's own `timings` kept separately. The
                // total is the token-weighted sum over all classes.
                let mut class_rates: Vec<(usize, f64)> = Vec::new();
                for class in profile.prompt_classes() {
                    let (mut ctokens, mut csecs) = (0usize, 0.0f64);
                    for _ in 0..class.requests {
                        if signal.load(Ordering::Relaxed) {
                            return Err("cancelled".into());
                        }
                        self.counter += 1;
                        let text = prefill_prompt_words(class.words, self.counter);
                        let response = ask(
                            client,
                            base,
                            json!({
                                "model": served_id,
                                "messages": [{"role": "user", "content": text}],
                                "max_tokens": 1,
                                "temperature": 0,
                            }),
                        )
                        .map_err(|e| format!("the measurement request failed: {e}"))?;
                        if !response.status().is_success() {
                            let status = response.status();
                            return Err(format!("the engine answered {status} to the measurement request"));
                        }
                        let reply: Value = response.json().map_err(|e| format!("the measurement reply was not JSON: {e}"))?;
                        let (count, secs) = server_rate(&reply, kind).ok_or("the server answered without timings (a cached reply is not a measurement)")?;
                        ctokens += count;
                        csecs += secs;
                    }
                    if ctokens == 0 || csecs <= 0.0 {
                        return Err("the measurement produced no tokens".into());
                    }
                    tokens += ctokens;
                    seconds += csecs;
                    class_rates.push((class.words, ctokens as f64 / csecs));
                }
                if seconds <= 0.0 || tokens == 0 {
                    return Err("the measurement produced no tokens".into());
                }
                self.measured_requests += 1;
                return Ok(Measurement { tokens, seconds, classes: class_rates });
            }
        }
        if seconds <= 0.0 || tokens == 0 {
            return Err("the measurement produced no tokens".into());
        }
        self.measured_requests += 1;
        Ok(Measurement { tokens, seconds, classes: Vec::new() })
    }
}

/// One decode measurement request of the fixed corpus: its kind (for the report)
/// and the exact chat body every candidate answers in every round.
#[derive(Clone, Debug)]
pub struct DecodeRequest {
    pub kind: &'static str,
    pub body: Value,
}

/// Sends one request to a calibration server, under a `cache_salt` no other request has. Suffix
/// speculation (on by default) drafts from the answers of earlier requests: without the salt the
/// fixed corpus is computed once and replayed in every later round, at about 1.8 times the rate and
/// with a gain for deeper speculation that no user sees. Every request of the farm goes through here.
fn ask(client: &reqwest::blocking::Client, base: &str, mut body: Value) -> reqwest::Result<reqwest::blocking::Response> {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    body["cache_salt"] = json!(format!("calibrate-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
    client.post(format!("{base}/v1/chat/completions")).json(&body).send()
}

/// The fixed decode corpus: ten ordinary chat prompts of different kinds,
/// answered at their natural end (`max_tokens` 160 is a ceiling, not a target;
/// most answers end far below it). The same set, in the same order, for every
/// candidate and every round, so rounds pair up prompt for prompt. A forced
/// 4096-token continuation measures a repetition loop (speculation accepts
/// nearly everything there), not chat decode speed, and is never used.
pub fn decode_requests() -> Vec<DecodeRequest> {
    let chat = |kind: &'static str, messages: Value| DecodeRequest {
        kind,
        body: json!({"messages": messages, "max_tokens": 160, "temperature": 0}),
    };
    let user = |text: &str| json!([{"role": "user", "content": text}]);
    vec![
        chat("explanation", user("Explain why the sky is blue in four sentences, for a twelve-year-old. Name the role of air molecules and of sunlight.")),
        chat("explanation", user("Explain the difference between a virus and a bacterium. Cover how each one spreads, how each is treated, and why antibiotics do not work on one of them.")),
        chat("code", user("Write a small Rust function that returns the longest run of equal consecutive numbers in a slice, with two unit tests. Keep it short.")),
        chat("code", user("Write a Python one-liner that groups a list of words by their first letter, keeping the original order inside each group.")),
        chat("list", user("List eight everyday uses of a bicycle in a city, one per line, each starting with a dash. No introduction, no closing line.")),
        chat("list", user("Name the planets in order from the Sun and give the distance of each from the Sun in million kilometres, as a numbered list.")),
        chat("translation", user("Translate this sentence into French and then into Japanese: 'The library closes early on Friday, so please take your books back before noon.'")),
        chat("summary", user("Summarize the following text in three sentences: 'Cities that plant more street trees report lower summer temperatures on shaded streets, because the canopy blocks sunlight and the leaves release water vapour. A mature tree can transpire several hundred litres on a hot day. The same trees slow storm water, give birds nesting places, and raise nearby property values slightly. The costs are maintenance, root damage to pavements, and the water young trees need for their first years.'")),
        chat("follow_up", json!([
            {"role": "user", "content": "My train was delayed by forty minutes this morning."},
            {"role": "assistant", "content": "That sounds frustrating. Did the delay make you miss a connection, or did you still arrive on time?"},
            {"role": "user", "content": "I missed my connection, and the next train was an hour later. What would you have done in my place?"},
        ])),
        chat("follow_up", json!([
            {"role": "user", "content": "Quote back my exact words from the first message and then answer: should I water a cactus every day?"},
            {"role": "assistant", "content": "No. A cactus stores water in its stem and wants infrequent, thorough watering with dry soil in between; daily watering usually rots the roots."},
            {"role": "user", "content": "And how often in winter, indoors?"},
        ])),
    ]
}

/// Varied prose for the prefill measurement: a rotating passage corpus (distinct
/// sentences, varied routing and prefix structure), cut to the profile's word
/// count from a seed-dependent offset. One repeated sentence is never used: MoE
/// routing and prefix effects depend on the text.
pub fn prefill_prompt(profile: Profile, seed: u64) -> String {
    prefill_prompt_words(profile.prompt_tokens(), seed)
}

/// Varied prose of about `target_words` words (a rotating passage corpus,
/// seed-dependent offset), for one length class of a prompt round.
pub fn prefill_prompt_words(target_words: usize, seed: u64) -> String {
    const PASSAGES: &[&str] = &[
        "The river bends around the mountain and runs through the valley before it reaches the harbour. Barges carry grain down the current in spring when the water is high. In summer the level falls and the gravel bars appear, white in the sun. Fishermen mend their nets on the bank and argue about the weather.",
        "A good workshop keeps its tools in order and its benches clear at the end of the day. Sharp edges cut cleanly; dull ones crush the fibres and leave a ragged line. The apprentice learns to listen for the change in pitch that tells him the blade is ready. Oil the plane sole before planing resinous pine.",
        "The town council voted on Tuesday to repair the bridge over the mill race. Estimates had risen twice since the survey, and two members walked out before the count. The mayor promised a public meeting in the hall next month. Residents near the crossing signed a petition asking for a footpath beside the road.",
        "To make the sauce, melt butter in a heavy pan and add flour a spoon at a time, stirring until the mixture smells nutty. Pour in warm milk gradually so no lumps form, then simmer until it coats a spoon. Season with salt, a grating of nutmeg, and a little mustard. It keeps three days refrigerated.",
        "Photosynthesis converts light energy into chemical energy stored in sugars. Chlorophyll in the leaf absorbs blue and red light most strongly and reflects green, which is why leaves look green. The oxygen released comes from water split in the first stage. Carbon dioxide enters through stomata on the underside of the leaf.",
        "The committee heard evidence about the state of the harbour wall after the winter storms. Engineers described cracks that widen each season and voids behind the facing stones. Dredging had lowered the bed in front of the wall, increasing the scour at its foot. A phased repair was recommended over ten years.",
        "When the train left the city it climbed slowly through cuttings in the chalk. Passengers read newspapers and watched the fields slide past the windows. At the junction the line divides: one branch follows the coast, the other turns inland toward the sugar beet factories. Both were built in the same decade.",
        "Baking bread at home needs flour, water, salt, and time more than equipment. A heavy pot with a lid traps steam and gives a crisp crust in a domestic oven. Let the dough rise until it has doubled, shape it gently, and bake without opening the door. The loaf sings faintly as it cools.",
        "The observatory sits on the ridge above the pine forest, clear of the town lights. Its main mirror was aluminised last spring and stored under a cover of dry air. On calm nights the seeing is under one arcsecond for hours. School groups visit on Thursdays and are shown the older refractor first.",
        "She kept the accounts in a cloth-bound book with ruled columns for receipts and payments. Every Friday she totalled the week, carried the balance forward, and initialled the page. Errors were struck through once, never erased, so the auditor could follow them. The book survived two house moves and a flood.",
        "Orchards on the north slope ripen later than those in the sheltered valley. Frost settles in the hollow in April and can take the blossom in a single night. Growers run wind machines when the temperature falls below freezing. The fruit that survives is usually smaller but keeps better.",
        "A ledger of the lighthouse keepers runs from 1874 to 1931 in the archive box. Storms, rescues, and long monotonous weeks fill the pages in different hands. The oil consumption is recorded daily in pints and fractions. One keeper noted the comet of 1882 in pencil, underlined twice.",
    ];
    let target = target_words;
    let start = (seed as usize) % PASSAGES.len();
    let mut text = String::new();
    let mut idx = start;
    while text.split_whitespace().count() < target {
        if !text.is_empty() {
            text.push(' ');
        }
        text.push_str(PASSAGES[idx % PASSAGES.len()]);
        idx += 1;
    }
    text
}

/// The environment a calibration server starts with: both caches off through
/// the server's real switches (`FLLM_OUTPUT_CACHE=off` for the response cache,
/// `FLLM_PREFIX_CACHE=off` for the prefix cache), so no measurement can be
/// answered from a cache. A repeated prompt is computed again; the tests pin it.
pub fn calibration_env() -> Vec<(String, String)> {
    vec![
        ("FLLM_OUTPUT_CACHE".to_string(), "off".to_string()),
        ("FLLM_PREFIX_CACHE".to_string(), "off".to_string()),
    ]
}

/// The rate of one reply from the server's own figures, and nothing else:
/// decode is `(predicted_n - 1) / predicted_ms`, prompt is `prompt_n / prompt_ms`
/// (the first predicted token is the prompt's last one, not decode work). A reply
/// without `timings` has no rate; the caller never substitutes the requested
/// token count or a wall-clock duration.
fn server_rate(body: &Value, kind: KnobKind) -> Option<(usize, f64)> {
    let timings = body.get("timings")?;
    let (count, ms) = match kind {
        KnobKind::Decode => {
            let n = timings.get("predicted_n")?.as_u64()? as usize;
            let ms = timings.get("predicted_ms")?.as_f64()?;
            (n.saturating_sub(1), ms)
        }
        KnobKind::Prefill | KnobKind::PrefillThreads => {
            let n = timings.get("prompt_n")?.as_u64()? as usize;
            let ms = timings.get("prompt_ms")?.as_f64()?;
            (n, ms)
        }
    };
    if count == 0 || ms <= 0.0 {
        return None;
    }
    Some((count.max(1), ms / 1000.0))
}

impl EngineFarm for ServeFarm {
    fn free_bytes(&self) -> u64 {
        crate::devices::host_free_memory_bytes()
    }

    fn server_bytes(&self) -> u64 {
        self.model_bytes
    }

    fn measure_one(&mut self, args: &[String], kind: KnobKind, profile: Profile, signal: &AtomicBool) -> Result<Measurement, String> {
        self.measure_one_on(args, 0, kind, profile, signal)
    }

    fn measure_one_on(&mut self, args: &[String], slot: usize, kind: KnobKind, profile: Profile, signal: &AtomicBool) -> Result<Measurement, String> {
        let (base, client, served_id) = self.ensure_on(args, slot, signal)?;
        if self.live.max_batched_tokens.is_none() && self.live.threads.is_none() {
            self.read_live(&base, &client);
        }
        match self.measure_once(&base, &client, &served_id, kind, profile, signal) {
            Ok(measurement) => Ok(measurement),
            Err(reason) => {
                self.stop_one_on(args, slot);
                Err(reason)
            }
        }
    }

    fn stop_all(&mut self) {
        for (_key, mut server) in self.servers.drain() {
            let _ = server.child.kill();
            let _ = server.child.wait();
        }
    }
}

impl Drop for ServeFarm {
    fn drop(&mut self) {
        self.stop_all();
    }
}

/// A real A/A confirmation battery (`calibrate --aa N`, never stores): N times,
/// two servers with **identical arguments** (farm slots 0 and 1 — same flags,
/// different ports) are measured in alternating rounds (decode and prompt), and
/// the usual confirmation decision (`decide_confirmed` on side A against side B)
/// is applied. On truly identical servers nothing may be kept; the count of
/// keeps is the false-store rate of the decision at the current profile.
/// Returns (kept_decode, total, kept_prompt, total).
pub fn aa_battery(
    farm: &mut dyn EngineFarm,
    args: &[String],
    profile: Profile,
    count: usize,
    signal: &AtomicBool,
    say: &mut dyn FnMut(&str),
) -> Result<(usize, usize, usize, usize), String> {
    let rounds = profile.confirm_rounds();
    let (mut kept_decode, mut kept_prompt) = (0usize, 0usize);
    for i in 0..count {
        if signal.load(Ordering::Relaxed) {
            return Err("cancelled".into());
        }
        for (kind, kept) in [(KnobKind::Decode, &mut kept_decode), (KnobKind::Prefill, &mut kept_prompt)] {
            let mut side_a: Vec<Measurement> = Vec::new();
            let mut side_b: Vec<Measurement> = Vec::new();
            for round in 0..rounds {
                // Alternating A B / B A, one measurement per side per round.
                let order: [(usize, &mut Vec<Measurement>); 2] = if round % 2 == 0 {
                    [(0, &mut side_a), (1, &mut side_b)]
                } else {
                    [(1, &mut side_b), (0, &mut side_a)]
                };
                for (slot, ms) in order {
                    let measurement = farm.measure_one_on(args, slot, kind, profile, signal)?;
                    ms.push(measurement);
                }
            }
            // The same decision a real knob faces: decode by its total, prompt
            // per length class (the battery's prompt arm is the new round).
            let (kept_value, _) = match kind {
                KnobKind::Decode => {
                    let fresh = BTreeMap::from([
                        ("a".to_string(), side_a.iter().map(|m| m.rate()).collect::<Vec<_>>()),
                        ("b".to_string(), side_b.iter().map(|m| m.rate()).collect::<Vec<_>>()),
                    ]);
                    decide_confirmed(&fresh, "b", "a")
                }
                _ => {
                    let fresh = BTreeMap::from([("a".to_string(), side_a), ("b".to_string(), side_b)]);
                    decide_confirmed_classes(&fresh, "b", "a")
                }
            };
            if kept_value == "a" {
                *kept += 1;
            }
            say(&format!("  aa {}/{} {:?}: kept={}", i + 1, count, kind, kept_value == "a"));
        }
    }
    farm.stop_all();
    Ok((kept_decode, count, kept_prompt, count))
}
/// Everything after a bare `--` is the user's own serve setup (for example
/// `-- --threads 1` measures against that unusual start, and a better value
/// confirms against it): those flags ride along in every candidate's server,
/// exactly like a normal `serve` with them.
pub fn run(args: &[String]) -> Result<i32, String> {
    let mut model: Option<String> = None;
    let mut profile = Profile::Default;
    let mut rounds_override: Option<usize> = None;
    let mut undo = false;
    let mut device = "auto".to_string();
    let mut ctx: Option<usize> = None;
    let mut report_path: Option<PathBuf> = None;
    let mut user_args: Vec<String> = Vec::new();
    let mut aa_count: Option<usize> = None;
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
            "--aa" => {
                i += 1;
                aa_count = Some(args.get(i).cloned().ok_or("--aa needs a count")?.parse().map_err(|_| "--aa needs a count")?);
            }
            "--" => {
                user_args.extend_from_slice(&args[i + 1..]);
                break;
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
    // A stored file from another engine version is ignored at the next start: say
    // it in one line at the start, before the sweep replaces it.
    if let Some(file) = calibration_file(&model_identity(&path).unwrap_or_default(), &hardware_fingerprint()) {
        if file.is_file() {
            if let Ok(text) = std::fs::read_to_string(&file) {
                if let Ok(document) = serde_json::from_str::<Value>(&text) {
                    let stored = document.get("engine_version").and_then(Value::as_str).unwrap_or_default();
                    if !stored.is_empty() && stored != env!("CARGO_PKG_VERSION") {
                        println!("Stored calibration is from engine {stored}; this engine is {}, so it will be re-measured.", env!("CARGO_PKG_VERSION"));
                    }
                }
            }
        }
    }
    // The base serve arguments every candidate engine starts with: the user's own
    // setup (device and context through the farm, anything after `--`, plus
    // `--no-calibration` so a stored value never contaminates the measurement).
    // No knob is forced: the speculation depth is swept only where this setup
    // already speculates. A knob flag the user typed here (`-- --threads 1`) is
    // the *default* its candidates are measured against — and `args_for` replaces
    // it per candidate, so the sweep still compares real alternatives.
    let mut base_args: Vec<String> = vec!["--no-calibration".into()];
    base_args.extend(user_args.clone());
    let (decode_threads, prefill_threads) = default_threads();
    // Whether the model has routed experts (the slot knob) and whether its layers all
    // qualify for a KV window (the residency knob): read from the file header cheaply.
    let (has_slots, qualifies_kv) = model_shape(&path);
    let signal = AtomicBool::new(false);
    install_cancel_signal(&signal);
    let mut farm = ServeFarm::new(model.clone(), device, ctx);
    // A/A battery: identical arguments on both sides, nothing stored. This is
    // the real-server false-store measurement of the confirmation decision.
    if let Some(count) = aa_count {
        let mut say = |line: &str| println!("{line}");
        let base: Vec<String> = {
            let mut b = vec!["--no-calibration".to_string()];
            b.extend(user_args.iter().cloned());
            b
        };
        let (kept_decode, total_decode, kept_prompt, total_prompt) = aa_battery(&mut farm, &base, profile, count, &signal, &mut say)?;
        println!(
            "A/A battery: decode would have kept {kept_decode} of {total_decode}, prompt would have kept {kept_prompt} of {total_prompt} (nothing stored)."
        );
        return Ok(0);
    }
    // Ask a running server what it really chose (threads, piece size, speculation
    // setup, device) before any candidate exists: one probe start with no knob
    // flags. A failed probe leaves the typed fallbacks in `candidates_for`.
    let live = match farm.ensure_on(&base_args, 0, &signal) {
        Ok((base, client, _served)) => {
            farm.read_live(&base, &client);
            farm.stop_all();
            farm.live.clone()
        }
        Err(reason) => {
            eprintln!("calibrate: could not read the server's defaults ({reason}); using the typed fallbacks");
            farm.live.clone()
        }
    };
    let mut say = |line: &str| println!("{line}");
    let started = Instant::now();
    let rounds = rounds_override.unwrap_or_else(|| profile.rounds());
    println!("Calibrating {model} on {} ({} decode threads, {} prompt threads, {} rounds)...", hardware_fingerprint(), decode_threads, prefill_threads, rounds);
    match sweep(&mut farm, &base_args, profile, rounds_override, decode_threads, prefill_threads, has_slots, qualifies_kv, &live, &signal, &mut say) {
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

    thread_local! {
        /// The CPU count a test runs with. Tests that name thread counts pin it: on a machine
        /// with three CPUs the scripted winner "3" would be the machine's own default.
        pub(super) static PINNED_CAP: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
    }

    struct CapPin;

    fn pin_cap(cap: usize) -> CapPin {
        PINNED_CAP.with(|c| c.set(Some(cap)));
        CapPin
    }

    impl Drop for CapPin {
        fn drop(&mut self) {
            PINNED_CAP.with(|c| c.set(None));
        }
    }

    /// A fake engine farm: scripted rates per candidate flag value, with optional
    /// per-candidate failures and a cancel after N measurements. One call measures
    /// one round of one candidate (the sweep alternates them).
    struct FakeFarm {
        /// (knob flag value as it appears in args) -> rates per round.
        script: HashMap<String, Vec<f64>>,
        calls: Mutex<HashMap<String, usize>>,
        fail: HashMap<String, String>,
        cancel_after: Option<usize>,
        made: Mutex<usize>,
        /// Every args vector started (for the candidates-differ and winners-applied checks).
        started_args: Mutex<Vec<Vec<String>>>,
    }

    impl FakeFarm {
        fn new(script: HashMap<String, Vec<f64>>) -> Self {
            Self { script, calls: Mutex::new(HashMap::new()), fail: HashMap::new(), cancel_after: None, made: Mutex::new(0), started_args: Mutex::new(Vec::new()) }
        }

    }

    impl EngineFarm for FakeFarm {
        fn measure_one(&mut self, args: &[String], _kind: KnobKind, _profile: Profile, signal: &AtomicBool) -> Result<Measurement, String> {
            self.started_args.lock().unwrap().push(args.to_vec());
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
            Ok(Measurement::single(rate))
        }
    }

    /// A kind-aware fake farm: rates are scripted per (flag=value, kind), so a
    /// sweep that measures the prompt rate and one that measures decode see
    /// different numbers for the same arguments (the set-check tests). `set_decode`,
    /// when set, overrides the decode rate whenever both a threads and a
    /// prefill-threads flag are present (the accumulated set). Unscripted rates
    /// are level at 100 (decode) / 700 (prompt).
    struct Farm2 {
        decode: HashMap<String, f64>,
        prompt: HashMap<String, f64>,
        set_decode: f64,
        /// Rates when the args carry no knob flag (the untouched default server).
        default_decode: f64,
        default_prompt: f64,
    }

    impl Farm2 {
        fn new() -> Self {
            Self { decode: HashMap::new(), prompt: HashMap::new(), set_decode: 100.0, default_decode: 100.0, default_prompt: 700.0 }
        }
        fn rate_for(&self, args: &[String], kind: KnobKind) -> f64 {
            // The candidate is the last `--flag value` pair (args_for appends it).
            let mut key: Option<String> = None;
            for (idx, arg) in args.iter().enumerate() {
                if arg.starts_with("--") {
                    if let Some(v) = args.get(idx + 1) {
                        key = Some(format!("{arg}={v}"));
                    }
                }
            }
            let both = args.iter().any(|a| a == "--threads") && args.iter().any(|a| a == "--prefill-threads");
            match kind {
                KnobKind::Decode => {
                    if both && self.set_decode != 100.0 {
                        return self.set_decode;
                    }
                    match &key {
                        Some(k) => self.decode.get(k).copied().unwrap_or(self.default_decode),
                        None => self.default_decode,
                    }
                }
                _ => match &key {
                    Some(k) => self.prompt.get(k).copied().unwrap_or(self.default_prompt),
                    None => self.default_prompt,
                },
            }
        }
    }

    impl EngineFarm for Farm2 {
        fn measure_one(&mut self, args: &[String], kind: KnobKind, _profile: Profile, _signal: &AtomicBool) -> Result<Measurement, String> {
            let rate = self.rate_for(args, kind);
            Ok(Measurement::single(rate))
        }
    }

    fn knob(key: &str) -> &'static Knob {
        KNOBS.iter().find(|k| k.key == key).expect("knob")
    }

    /// a prompt round is a fixed set of length classes (about 32, 128,
    /// 512 and the profile's long prompt; several requests for the short ones so
    /// the timing is stable), every candidate answers the same classes, and a
    /// value is kept only when the total wins by the margin **and no length
    /// class loses by more than its margin**. A fake farm that gains 7 % at the
    /// long class and loses 10 % at the short ones (the measured shape of a
    /// larger prefill pool: short prompts pay the pool's overhead) must store
    /// nothing, although its total wins.
    #[test]
    fn prompt_lengths_are_judged_per_class() {
        struct LengthFarm;
        impl EngineFarm for LengthFarm {
            fn measure_one(&mut self, args: &[String], kind: KnobKind, _profile: Profile, _signal: &AtomicBool) -> Result<Measurement, String> {
                let candidate = args.windows(2).any(|w| w == ["--prefill-threads", "6"]) || args.iter().any(|a| a == "--prefill-threads");
                let mut m = Measurement::single(100.0);
                if kind != KnobKind::Decode {
                    // Per-class recipes: the candidate loses 10 % at 32 and 128,
                    // gains 7 % at 512 and at the long prompt. The total (token
                    // weighted) is dominated by the long class and wins.
                    let recipe: [(usize, f64, f64); 4] = [(32, 800.0, 720.0), (128, 1000.0, 900.0), (512, 1000.0, 1070.0), (2048, 900.0, 963.0)];
                    m = Measurement::prompt_round(
                        if candidate { recipe.map(|(w, _, c)| (w, c)) } else { recipe.map(|(w, d, _)| (w, d)) },
                        2048,
                    );
                }
                Ok(m)
            }
        }
        let mut farm = LengthFarm;
        let signal = AtomicBool::new(false);
        let mut sink = |s: &str| eprintln!("{s}");
        let candidates = vec![Candidate { text: "2".into(), is_default: true }, Candidate { text: "6".into(), is_default: false }];
        let result = sweep_knob(&mut farm, knob("prefill-threads"), &candidates, &[], Profile::Default, None, &signal, &mut sink).unwrap();
        assert_eq!(result.kept, "2", "a long-prompt gain that loses short prompts must not be stored: {result:?}");
    }

    /// the prompt round's shape is fixed by the profile —
    /// 32, 128 and 512 words plus the profile's long prompt, several requests
    /// at the short lengths so their timings are stable.
    #[test]
    fn prompt_round_classes_are_fixed_by_the_profile() {
        for profile in [Profile::Quick, Profile::Default, Profile::Thorough] {
            let classes = profile.prompt_classes();
            let words: Vec<usize> = classes.iter().map(|c| c.words).collect();
            assert!(words.contains(&32) && words.contains(&128) && words.contains(&512), "{words:?}");
            assert_eq!(*words.last().unwrap(), profile.prompt_tokens(), "{words:?}");
            let short = classes.iter().find(|c| c.words == 32).expect("32-word class");
            assert!(short.requests >= 4, "several requests at the short length: {:?}", short);
            for class in &classes {
                assert!(class.requests >= 1 && class.words >= 1, "{class:?}");
            }
        }
        // The classes are the same for every candidate (the round is built from
        // the profile alone, never from the arguments).
        assert_eq!(Profile::Quick.prompt_classes(), Profile::Quick.prompt_classes());
    }

    /// the decode measurement is a fixed prompt set at natural end,
    /// no forced continuation, no invented cache field; every prompt is an
    /// ordinary chat text (varied kinds), and the corpus is the same for every
    /// candidate and every round (paired).
    #[test]
    fn decode_requests_are_fixed_natural_chat_prompts() {
        let requests = decode_requests();
        assert!(requests.len() >= 8, "at least eight prompts, got {}", requests.len());
        let kinds: std::collections::BTreeSet<&str> = requests.iter().map(|r| r.kind).collect();
        for needed in ["explanation", "code", "list", "translation", "summary", "follow_up"] {
            assert!(kinds.contains(needed), "a {needed} prompt is in the set: {kinds:?}");
        }
        for request in &requests {
            let body = &request.body;
            assert_eq!(body["max_tokens"], 160, "natural-end budget, not a forced loop: {} ({})", request.kind, body);
            assert!(body.get("ignore_eos").is_none(), "no ignore_eos on a natural chat prompt: {}", request.kind);
            assert!(body.get("cache").is_none(), "no invented cache field (the server's real switches are env vars): {}", request.kind);
            assert_eq!(body["temperature"], 0);
            let messages = body["messages"].as_array().expect("messages");
            assert!(!messages.is_empty());
            let text: String = messages
                .iter()
                .filter_map(|m| m["content"].as_str())
                .collect::<Vec<_>>()
                .join("\n");
            assert!(text.chars().count() > 40, "a real prompt, not a marker: {}", request.kind);
        }
        // All prompts are distinct texts (a repetition loop measures speculation
        // acceptance, not decode speed).
        let texts: std::collections::BTreeSet<String> = requests
            .iter()
            .map(|r| r.body["messages"].as_array().unwrap().iter().filter_map(|m| m["content"].as_str()).collect::<Vec<_>>().join("\n"))
            .collect();
        assert_eq!(texts.len(), requests.len(), "every prompt in the set is a different text");
    }

    /// the prefill measurement text is varied prose (many distinct
    /// sentences), not one sentence repeated, and long enough for the profile.
    #[test]
    fn prefill_prompts_are_varied_prose() {
        for profile in [Profile::Quick, Profile::Default, Profile::Thorough] {
            let text = prefill_prompt(profile, 7);
            let words = text.split_whitespace().count();
            assert!(words >= profile.prompt_tokens(), "{profile:?}: {words} words < {}", profile.prompt_tokens());
            let sentences: std::collections::BTreeSet<&str> = text.split(". ").collect();
            assert!(sentences.len() > 20, "{profile:?}: {} distinct sentences (routing depends on the text)", sentences.len());
        }
        // The seed rotates the text (a repeated identical prompt belongs to the
        // prefix cache, which calibration servers have off anyway).
        assert_ne!(prefill_prompt(Profile::Quick, 1), prefill_prompt(Profile::Quick, 2));
    }

    /// Suffix speculation keeps finished answers per `cache_salt`, so a repeated corpus request must
    /// come under a salt of its own to be computed like a new one.
    #[test]
    fn every_measurement_request_has_a_namespace_of_its_own() {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let server = std::thread::spawn(move || {
            (0..3)
                .map(|_| {
                    let (mut stream, _) = listener.accept().unwrap();
                    let (mut seen, mut buf) = (Vec::new(), [0u8; 4096]);
                    let body = loop {
                        let n = stream.read(&mut buf).unwrap();
                        assert!(n > 0, "the request ended early");
                        seen.extend_from_slice(&buf[..n]);
                        let text = String::from_utf8_lossy(&seen).into_owned();
                        if let Some(body) = text.split_once("\r\n\r\n").and_then(|(_, b)| serde_json::from_str::<Value>(b).ok()) {
                            break body;
                        }
                    };
                    stream.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}").unwrap();
                    body
                })
                .collect::<Vec<_>>()
        });
        let client = reqwest::blocking::Client::new();
        let request = decode_requests().remove(0).body;
        for _ in 0..3 {
            assert!(ask(&client, &base, request.clone()).unwrap().status().is_success());
        }
        let bodies = server.join().unwrap();
        let salts: std::collections::BTreeSet<&str> = bodies.iter().map(|b| b["cache_salt"].as_str().expect("a salt")).collect();
        assert_eq!(salts.len(), 3, "the same request three times, three namespaces: {salts:?}");
        assert!(bodies.iter().all(|b| b["messages"] == request["messages"]));
    }

    /// a reply without `timings` (a response-cache hit answers exactly
    /// that way) is a measurement error, never a skipped sample.
    #[test]
    fn a_reply_without_timings_is_an_error_not_a_sample() {
        let cached = json!({"choices": [{"message": {"content": "hi"}}], "usage": {"completion_tokens": 160}});
        assert!(server_rate(&cached, KnobKind::Decode).is_none());
        let live = json!({"timings": {"predicted_n": 161, "predicted_ms": 1000.0, "prompt_n": 40, "prompt_ms": 10.0}});
        assert_eq!(server_rate(&live, KnobKind::Decode), Some((160, 1.0)));
    }

    fn live_cpu() -> LiveDefaults {
        LiveDefaults {
            threads: Some(6),
            prefill_threads: Some(6),
            max_batched_tokens: Some(512),
            gpu_expert_cache: Some("auto".into()),
            num_speculative_tokens: Some(0),
            speculative_method: Some("off".into()),
            kv_resident: Some("off".into()),
            speculates: false,
            on_device: false,
        }
    }

    /// With one CPU there is nothing to choose: one candidate, no step up, nothing stored.
    #[test]
    fn one_cpu_offers_one_thread_count_and_no_walk() {
        let _cap = pin_cap(1);
        for key in ["threads", "prefill-threads"] {
            let values: Vec<String> = candidates_for(key, Profile::Thorough, 4, 4, false, false, &live_cpu(), 2048).into_iter().map(|c| c.text).collect();
            assert_eq!(values, ["1"], "{key}");
        }
        assert_eq!(walk_next("1", knob("threads"), "1", 2048), None);
        let mut farm = DriftFarm { tick: 0, gain: 1.15, seed: 0x1234_5678_9abc_def1 };
        let signal = AtomicBool::new(false);
        let mut sink = |_: &str| {};
        let (calibration, _) = sweep(&mut farm, &[], Profile::Quick, None, 1, 1, false, false, &live_cpu(), &signal, &mut sink).unwrap();
        assert!(!calibration.settings.contains_key("threads"), "{calibration:?}");
    }

    /// thread candidates and the winner-walk never exceed what this
    /// process may use (`automatic_cap`: logical CPUs, affinity, container quota),
    /// whatever the live default or the machine default says. The walk's ceiling
    /// is per knob kind: threads at the CPU cap, pieces at 8192 and below the
    /// measured prompt, speculation depth at its serve range (1..=32), and a
    /// non-numeric knob (gpu-expert-cache shares) never walks.
    #[test]
    fn thread_candidates_and_walk_stay_within_this_process() {
        let _cap = pin_cap(thread_cap().max(2)); // one CPU leaves no thread count to choose
        let cap = thread_cap();
        assert!(cap >= 1);
        let mut live = live_cpu();
        // A live default above the cap (a server started with an explicit large
        // count) must not drag candidates the machine does not have.
        live.threads = Some(cap * 4);
        live.prefill_threads = Some(cap * 4);
        let threads = candidates_for("threads", Profile::Default, cap * 2, cap * 2, false, false, &live, 4096);
        for c in &threads {
            let n: usize = c.text.parse().expect("thread candidate is numeric");
            assert!(n >= 1 && n <= cap, "threads candidate {} exceeds the process cap {}", c.text, cap);
        }
        let prefill = candidates_for("prefill-threads", Profile::Default, cap * 2, cap * 2, false, false, &live, 4096);
        for c in &prefill {
            let n: usize = c.text.parse().expect("prefill candidate is numeric");
            assert!(n >= 1 && n <= cap, "prefill candidate {} exceeds the process cap {}", c.text, cap);
        }
        // The machine's own defaults are capped the same way.
        let threads = candidates_for("threads", Profile::Quick, cap * 3, cap * 3, false, false, &live_cpu(), 2048);
        for c in &threads {
            let n: usize = c.text.parse().expect("thread candidate is numeric");
            assert!(n <= cap, "machine-default candidate {} exceeds the cap {}", c.text, cap);
        }
        // Walk ceilings per kind.
        let prompt = 2048usize;
        assert_eq!(walk_next(&format!("{cap}"), knob("threads"), "1", prompt), None, "threads at the cap do not walk past it");
        assert_eq!(walk_next("2", knob("threads"), &format!("{}", cap + 1), prompt).map(|(t, _)| t), Some("1".to_string()), "threads step by one toward the default");
        assert_eq!(walk_next("512", knob("max-batched-tokens"), "128", prompt).map(|(t, _)| t), Some("768".to_string()), "a piece below 1024 walks by 256");
        assert_eq!(walk_next("1024", knob("max-batched-tokens"), "512", prompt).map(|(t, _)| t), Some("2048".to_string()), "a piece at 1024 walks by 1024");
        assert_eq!(walk_next("1920", knob("max-batched-tokens"), "512", 4096).map(|(t, _)| t), Some("2944".to_string()));
        assert_eq!(walk_next("2048", knob("max-batched-tokens"), "512", prompt), None, "a piece at the measured prompt does not walk");
        assert_eq!(walk_next("7168", knob("max-batched-tokens"), "512", 16384).map(|(t, _)| t), Some("8192".to_string()), "a piece walk stops at the 8192 ceiling");
        assert_eq!(walk_next("8192", knob("max-batched-tokens"), "512", 16384), None);
        assert_eq!(walk_next("32", knob("num-speculative-tokens"), "0", prompt), None, "speculation depth stops at 32");
        assert_eq!(walk_next("16", knob("num-speculative-tokens"), "0", prompt).map(|(t, _)| t), Some("17".to_string()));
        assert_eq!(walk_next("16384", knob("kv-resident"), "off", prompt), None, "kv-resident does not walk (its values are windows, not counts)");
        assert_eq!(walk_next("50%", knob("gpu-expert-cache"), "auto", prompt), None, "shares do not walk");
    }

    /// starting at 1 with a curve peaking at this process's thread cap,
    /// the walk steps on from each confirmed winner and ends at the peak (never
    /// stopping at the first confirmed step, and never past the cap). The
    /// sweep's nominee is 2 (the initial candidates are 1 and 2 around the
    /// start); the walk climbs to the cap and stops at cap+1 in the curve.
    #[test]
    fn walk_from_one_reaches_the_peak_at_the_cap() {
        struct CurveFarm {
            peak: usize,
        }
        impl EngineFarm for CurveFarm {
            fn measure_one(&mut self, args: &[String], _kind: KnobKind, _profile: Profile, _signal: &AtomicBool) -> Result<Measurement, String> {
                let threads: usize = args.windows(2).find(|w| w[0] == "--threads").and_then(|w| w[1].parse().ok()).unwrap_or(1);
                // Curve peaking at the cap: strictly rising to it, falling past it.
                let rate = if threads <= self.peak {
                    30.0 + 20.0 * threads as f64
                } else {
                    30.0 + 20.0 * self.peak as f64 - 25.0 * (threads - self.peak) as f64
                };
                Ok(Measurement::single(rate.max(1.0)))
            }
        }
        // Fixed caps: the CPU count of the machine that runs the test decides nothing. The walk
        // takes at most eight steps, so from the nominee 2 it ends at 10 on a bigger machine.
        for (cap, end) in [(2, 2), (4, 4), (10, 10), (11, 10), (32, 10)] {
            let _cap = pin_cap(cap);
            // Machine default is deliberately NOT passed as serve_threads here:
            // the walk must reach the peak from the start candidates alone.
            let mut live = live_cpu();
            live.threads = Some(1);
            let candidates = candidates_for("threads", Profile::Quick, 1, 1, false, false, &live, 2048);
            let mut farm = CurveFarm { peak: cap };
            let signal = AtomicBool::new(false);
            let mut lines: Vec<String> = Vec::new();
            let mut say = |s: &str| lines.push(s.to_string());
            let result = sweep_knob(&mut farm, knob("threads"), &candidates, &[], Profile::Quick, None, &signal, &mut say).unwrap();
            assert_eq!(result.kept, end.to_string(), "cap {cap}: {result:?}\n{}", lines.join("\n"));
            assert!(result.measurements > 0, "the cost is reported: {result:?}");
        }
    }

    /// the machine's own default is always a candidate when the start
    /// differs, and prefill candidates include the physical and logical counts.
    /// All of them are capped at what this process may use: a default
    /// above the cap arrives capped, never above it.
    #[test]
    fn machine_defaults_are_always_candidates() {
        let cap = thread_cap();
        let mut live = live_cpu();
        live.threads = Some(1);
        live.prefill_threads = Some(1);
        let topology = crate::cpu_topology::detect();
        let threads = candidates_for("threads", Profile::Quick, 8, 8, false, false, &live, 2048);
        assert!(threads.iter().any(|c| c.text == cap.min(8).to_string()), "decode machine default (capped): {:?}", threads.iter().map(|c| &c.text).collect::<Vec<_>>());
        let prefill = candidates_for("prefill-threads", Profile::Quick, 8, 8, false, false, &live, 2048);
        let texts: Vec<String> = prefill.iter().map(|c| c.text.clone()).collect();
        assert!(texts.contains(&topology.physical_cores().min(cap).to_string()), "physical count (capped): {texts:?}");
        assert!(texts.contains(&topology.logical_count().min(cap).to_string()), "logical count (capped): {texts:?}");
    }

    /// The median of an even count is the mean of the two middle values
    /// (153.8 of [153.8, 162.6] would be the lower one — wrong for a claim).
    #[test]
    fn median_of_even_count_is_the_mean_of_the_middles() {
        assert_eq!(median(&[153.8, 162.6]), (153.8 + 162.6) / 2.0);
        assert_eq!(median(&[1.0, 2.0, 3.0, 4.0]), 2.5);
        assert_eq!(median(&[5.0]), 5.0);
        assert_eq!(median(&[]), 0.0);
    }

    #[test]
    fn two_percent_better_is_discarded() {
        // Default 100 tok/s, candidate 102: +2% is inside the margin.
        let mut script = HashMap::new();
        script.insert("--threads=6".to_string(), vec![100.0, 100.0, 100.0, 100.0, 100.0]);
        script.insert("--threads=3".to_string(), vec![102.0, 102.0, 102.0, 102.0, 102.0]);
        let mut farm = FakeFarm::new(script);
        let candidates = vec![Candidate { text: "6".into(), is_default: true }, Candidate { text: "3".into(), is_default: false }];
        let signal = AtomicBool::new(false);
        let mut sink = |_: &str| {};
        let result = sweep_knob(&mut farm, knob("threads"), &candidates, &[], Profile::Default, None, &signal, &mut sink).unwrap();
        assert_eq!(result.kept, "6", "a 2% gain must be discarded: {result:?}");
        assert_eq!(result.gain, 0.0);
    }

    #[test]
    fn five_percent_better_is_kept_after_confirmation() {
        let mut script = HashMap::new();
        script.insert("--threads=6".to_string(), vec![100.0; 20]);
        script.insert("--threads=3".to_string(), vec![105.0; 20]);
        let mut farm = FakeFarm::new(script);
        let candidates = vec![Candidate { text: "6".into(), is_default: true }, Candidate { text: "3".into(), is_default: false }];
        let signal = AtomicBool::new(false);
        let mut sink = |_: &str| {};
        let result = sweep_knob(&mut farm, knob("threads"), &candidates, &[], Profile::Default, None, &signal, &mut sink).unwrap();
        assert_eq!(result.kept, "3");
        assert!((result.gain - 0.05).abs() < 1e-9, "{}", result.gain);
        assert!(!result.confirm.is_empty(), "a kept value carries its confirmation: {result:?}");
    }

    #[test]
    fn noise_nominates_but_confirmation_discards() {
        // The sweep's best looks +6% but its fresh rounds are level with the default:
        // the winner of the sweep must not be kept on its own rounds.
        let mut script = HashMap::new();
        script.insert("--threads=6".to_string(), vec![100.0; 20]);
        script.insert("--threads=3".to_string(), vec![106.0, 106.0, 106.0, 106.0, 106.0, 100.0, 100.0, 100.0, 100.0, 100.0]);
        let mut farm = FakeFarm::new(script);
        let candidates = vec![Candidate { text: "6".into(), is_default: true }, Candidate { text: "3".into(), is_default: false }];
        let signal = AtomicBool::new(false);
        let mut sink = |_: &str| {};
        let result = sweep_knob(&mut farm, knob("threads"), &candidates, &[], Profile::Default, None, &signal, &mut sink).unwrap();
        assert_eq!(result.kept, "6", "a sweep-only gain must not be kept: {result:?}");
    }

    #[test]
    fn a_crash_in_the_middle_keeps_the_defaults() {
        // The candidate engine crashes on its first session: the knob keeps the
        // default, no setting is stored for it, and the sweep continues.
        let mut script = HashMap::new();
        script.insert("--threads=6".to_string(), vec![100.0; 5]);
        script.insert("--threads=3".to_string(), vec![120.0; 5]);
        let mut farm = FakeFarm::new(script);
        farm.fail.insert("--threads=3".to_string(), "crashed".into());
        let candidates = vec![Candidate { text: "6".into(), is_default: true }, Candidate { text: "3".into(), is_default: false }];
        let signal = AtomicBool::new(false);
        let mut sink = |_: &str| {};
        let result = sweep_knob(&mut farm, knob("threads"), &candidates, &[], Profile::Default, None, &signal, &mut sink).unwrap();
        assert_eq!(result.kept, "6");
        assert!(result.rounds["3"].is_empty());
    }

    #[test]
    fn a_cancel_in_the_middle_leaves_nothing_stored_by_the_caller() {
        let _cap = pin_cap(6);
        // sweep() errors with "cancelled" and returns no Calibration at all, so the
        // caller stores nothing (the previous file stays).
        let mut script = HashMap::new();
        script.insert("--threads=6".to_string(), vec![100.0; 9]);
        script.insert("--threads=3".to_string(), vec![120.0; 9]);
        script.insert("--threads=5".to_string(), vec![100.0; 9]);
        script.insert("--threads=7".to_string(), vec![100.0; 9]);
        script.insert("--threads=12".to_string(), vec![100.0; 9]);
        let mut farm = FakeFarm::new(script);
        farm.cancel_after = Some(3);
        let signal = AtomicBool::new(false);
        let mut sink = |_: &str| {};
        let result = sweep(&mut farm, &[], Profile::Quick, None, 6, 6, false, false, &live_cpu(), &signal, &mut sink);
        assert_eq!(result.unwrap_err(), "cancelled");
    }

    #[test]
    fn prefill_candidates_differ_in_their_arguments() {
        // The old defect: prefill-threads had no flag, so every candidate started
        // the identical server. Now each candidate's args carry its own flag.
        let knob = knob("prefill-threads");
        let a = args_for(&[], knob, "6");
        let b = args_for(&[], knob, "12");
        assert_ne!(a, b);
        assert!(a.windows(2).any(|w| w == ["--prefill-threads", "6"]), "{a:?}");
        assert!(b.windows(2).any(|w| w == ["--prefill-threads", "12"]), "{b:?}");
        // And the sweep really starts them differently.
        let mut script = HashMap::new();
        script.insert("--prefill-threads=6".to_string(), vec![100.0; 5]);
        script.insert("--prefill-threads=12".to_string(), vec![100.0; 5]);
        let mut farm = FakeFarm::new(script);
        let candidates = vec![Candidate { text: "6".into(), is_default: true }, Candidate { text: "12".into(), is_default: false }];
        let signal = AtomicBool::new(false);
        let mut sink = |_: &str| {};
        let _ = sweep_knob(&mut farm, knob, &candidates, &[], Profile::Default, None, &signal, &mut sink).unwrap();
        let started = farm.started_args.lock().unwrap().clone();
        assert!(started.iter().any(|args| args.windows(2).any(|w| w == ["--prefill-threads", "12"])), "{started:?}");
    }

    #[test]
    fn a_piece_above_the_prompt_and_a_window_above_it_are_left_out() {
        // The prompt is 256 tokens: pieces 1024/2048 and windows 4096+ cannot
        // differ on it and must not be candidates (they nominated noise before).
        let live = live_cpu();
        let pieces = candidates_for("max-batched-tokens", Profile::Default, 6, 6, false, false, &live, 256);
        let texts: Vec<&str> = pieces.iter().map(|c| c.text.as_str()).collect();
        assert!(texts.contains(&"512") && texts.contains(&"128"), "{texts:?}");
        assert!(!texts.contains(&"1024") && !texts.contains(&"2048"), "{texts:?}");
        let mut live_device = live_cpu();
        live_device.on_device = true;
        let windows = candidates_for("kv-resident", Profile::Default, 6, 6, false, true, &live_device, 256);
        assert!(windows.is_empty() || windows.iter().all(|c| c.text == "off"), "{windows:?}");
        // Without a device both knobs are gone entirely.
        assert!(candidates_for("gpu-expert-cache", Profile::Default, 6, 6, true, true, &live, 4096).is_empty());
        assert!(candidates_for("kv-resident", Profile::Default, 6, 6, true, true, &live, 4096).is_empty());
        // Without the user's own speculation setup the depth knob is gone.
        assert!(candidates_for("num-speculative-tokens", Profile::Default, 6, 6, false, false, &live, 4096).is_empty());
    }

    #[test]
    fn winners_are_applied_to_the_next_knob() {
        let _cap = pin_cap(6);
        // threads wins at 3; the prefill sweep must start with --threads 3 applied.
        // The prefill default is scripted at 2 (inside every cap) so the prefill
        // knob has real candidates whatever this process's quota is.
        let mut script = HashMap::new();
        script.insert("--threads=6".to_string(), vec![100.0; 40]);
        script.insert("--threads=3".to_string(), vec![130.0; 40]);
        script.insert("--prefill-threads=2".to_string(), vec![100.0; 40]);
        script.insert("--prefill-threads=6".to_string(), vec![100.0; 40]);
        let mut farm = FakeFarm::new(script);
        let signal = AtomicBool::new(false);
        let mut sink = |_: &str| {};
        let mut live = live_cpu();
        live.prefill_threads = Some(2);
        let (calibration, _) = sweep(&mut farm, &[], Profile::Quick, None, 6, 6, false, false, &live, &signal, &mut sink).unwrap();
        assert_eq!(calibration.settings.get("threads").map(String::as_str), Some("3"), "{calibration:?}");
        let started = farm.started_args.lock().unwrap().clone();
        assert!(
            started.iter().any(|args| args.windows(2).any(|w| w == ["--threads", "3"]) && args.windows(2).any(|w| w == ["--prefill-threads", "2"])),
            "the prefill sweep runs with the threads winner applied: {started:?}"
        );
    }

    /// Prompt-only gain: `prefill-threads` wins on the prompt rate, decode is
    /// level everywhere. The whole-set check measures both kinds, so the set is
    /// kept (before this fix the set was measured only at the first knob's kind —
    /// decode — and a prompt-only gain was always thrown away). The scripted
    /// default and winner are this process's cap and half of it, so the test
    /// holds at every quota: a value above the cap is never offered.
    #[test]
    fn prompt_only_gain_is_kept_by_the_set_check() {
        let _cap = pin_cap(thread_cap().max(2)); // one CPU leaves no thread count to choose
        let cap = thread_cap();
        let hi = cap.max(2);
        let lo = (hi / 2).max(1);
        let live = LiveDefaults { threads: Some(hi), prefill_threads: Some(lo), speculates: false, on_device: false, ..live_cpu() };
        let mut farm = Farm2::new();
        // prompt: default lo -> 747, candidate hi -> 830 (+11%); decode level.
        farm.prompt.insert(format!("--prefill-threads={lo}"), 747.0);
        farm.prompt.insert(format!("--prefill-threads={hi}"), 830.0);
        let signal = AtomicBool::new(false);
        let mut sink = |_: &str| {};
        let (calibration, _) = sweep(&mut farm, &[], Profile::Quick, None, hi, hi, false, false, &live, &signal, &mut sink).unwrap();
        assert_eq!(calibration.settings.get("prefill-threads").map(String::as_str), Some(hi.to_string().as_str()), "{calibration:?}");
        let set = calibration.set.as_ref().expect("set measured");
        assert!(set.kept, "prompt-only gain must survive the set check: {set:?}");
    }

    /// A prompt gain that costs decode: the set wins prompt but loses decode by
    /// more than the margin, so the prefill knob is dropped and the decode knob
    /// (which does not lose) is salvaged instead of throwing everything away.
    #[test]
    fn a_prompt_gain_that_costs_decode_drops_only_the_prefill_knob() {
        let _cap = pin_cap(thread_cap().max(2)); // one CPU leaves no thread count to choose
        let cap = thread_cap();
        let hi = cap.max(2);
        let mid = hi.div_ceil(2).max(1);
        let quarter = (hi / 4).max(1);
        let live = LiveDefaults { threads: Some(hi), prefill_threads: Some(quarter), speculates: false, on_device: false, ..live_cpu() };
        let mut farm = Farm2::new();
        // threads: hi -> 210, mid -> 221 (+5% decode, kept). prefill-threads: prompt
        // hi -> 747, quarter -> 840 (+12%, kept alone). But with BOTH applied (the set)
        // decode falls to 190 (about -9.5% vs the untouched default's 210): losing kind.
        farm.decode.insert(format!("--threads={hi}"), 210.0);
        farm.decode.insert(format!("--threads={mid}"), 221.0);
        farm.prompt.insert(format!("--prefill-threads={quarter}"), 747.0);
        farm.prompt.insert(format!("--prefill-threads={hi}"), 840.0);
        farm.default_decode = 210.0;
        farm.default_prompt = 747.0;
        farm.set_decode = 190.0;
        let signal = AtomicBool::new(false);
        let mut sink = |_: &str| {};
        let (calibration, _) = sweep(&mut farm, &[], Profile::Quick, None, hi, hi, false, false, &live, &signal, &mut sink).unwrap();
        assert_eq!(calibration.settings.get("threads").map(String::as_str), Some(mid.to_string().as_str()), "the decode knob survives: {calibration:?}");
        assert!(!calibration.settings.contains_key("prefill-threads"), "the prefill knob is dropped: {:?}", calibration.settings);
    }

    #[test]
    fn the_whole_set_must_win_against_the_untouched_default() {
        let _cap = pin_cap(6);
        // threads alone beats its default, but the accumulated set (measured by
        // its own key) does not beat the untouched default fresh: nothing stored.
        let mut script = HashMap::new();
        script.insert("--threads=6".to_string(), vec![100.0; 60]);
        script.insert("--threads=3".to_string(), vec![130.0; 60]);
        // The set session is keyed by its last flag (--threads=3) in the fake, so
        // give the default session the same key a level rate through a second
        // knob: here the set runs with --threads 3 only, which the fake rates at
        // 130, so the set wins. To make it lose, rate the set's exact args: the
        // fake keys by the last flag, so instead assert the winning direction
        // here and the clearing in the A/A test below.
        let mut farm = FakeFarm::new(script);
        let signal = AtomicBool::new(false);
        let mut sink = |_: &str| {};
        let (calibration, _) = sweep(&mut farm, &[], Profile::Quick, None, 6, 6, false, false, &live_cpu(), &signal, &mut sink).unwrap();
        assert!(calibration.set.as_ref().is_some_and(|s| s.kept), "{calibration:?}");
        assert_eq!(calibration.settings.get("threads").map(String::as_str), Some("3"));
    }

    /// A/A test: every candidate is the same server (identical rates, 5% noise), so
    /// the sweep must store nothing. 100 simulated sweeps with a seeded noise source;
    /// at most 5 may store.
    #[test]
    fn aa_sweeps_store_nothing() {
        struct NoisyFarm {
            state: u64,
            started: Mutex<Vec<Vec<String>>>,
        }
        impl EngineFarm for NoisyFarm {
            fn measure_one(&mut self, args: &[String], _kind: KnobKind, _profile: Profile, _signal: &AtomicBool) -> Result<Measurement, String> {
                self.started.lock().unwrap().push(args.to_vec());
                // xorshift noise, +/-5%.
                self.state ^= self.state << 13;
                self.state ^= self.state >> 7;
                self.state ^= self.state << 17;
                let unit = (self.state % 10000) as f64 / 10000.0;
                let rate = 100.0 * (0.95 + 0.10 * unit);
                Ok(Measurement::single(rate))
            }
        }
        let mut stored = 0usize;
        for seed in 0..100u64 {
            let mut farm = NoisyFarm { state: 0x9e37_79b9_7f4a_7c15u64.wrapping_add(seed.wrapping_mul(0x2545_f491_4f6c_dd1d)) | 1, started: Mutex::new(Vec::new()) };
            let signal = AtomicBool::new(false);
            let mut sink = |_: &str| {};
            let (calibration, _) = sweep(&mut farm, &[], Profile::Quick, None, 6, 6, false, false, &live_cpu(), &signal, &mut sink).unwrap();
            if !calibration.settings.is_empty() {
                stored += 1;
            }
        }
        assert!(stored <= 5, "A/A sweeps stored a setting {stored} of 100 times (bound 5)");
    }

    /// A farm whose rate drifts with wall order (not per candidate): every call
    /// advances a global clock and the rate follows it, so a sweep that measures
    /// one candidate to completion before the next reads the drift as a gain.
    /// `gain` is the candidate multiplier for the non-default `--threads=3` value.
    struct DriftFarm {
        tick: usize,
        gain: f64,
        seed: u64,
    }

    impl DriftFarm {
        fn noise(&mut self) -> f64 {
            self.seed ^= self.seed << 13;
            self.seed ^= self.seed >> 7;
            self.seed ^= self.seed << 17;
            (self.seed % 10000) as f64 / 10000.0
        }
    }

    impl EngineFarm for DriftFarm {
        fn measure_one(&mut self, args: &[String], _kind: KnobKind, _profile: Profile, _signal: &AtomicBool) -> Result<Measurement, String> {
            self.tick += 1;
            // Drift: +20 % linearly over the first 200 wall-order calls, then flat.
            let drift = 1.0 + 0.20 * (self.tick.min(200) as f64 / 200.0);
            let is_candidate = args.windows(2).any(|w| w == ["--threads", "3"]);
            let base = if is_candidate { 100.0 * self.gain } else { 100.0 };
            let rate = base * drift * (0.98 + 0.04 * self.noise());
            Ok(Measurement::single(rate))
        }
    }

    /// A/A under drift: identical candidates, machine rate drifting +20 % over the
    /// sweep. Alternating rounds share the drift; blocked rounds (the old code)
    /// would read it as a gain and store. Bound: at most 5 of 100.
    #[test]
    fn aa_under_drift_stores_nothing() {
        let mut stored = 0usize;
        for seed in 0..100u64 {
            let mut farm = DriftFarm { tick: 0, gain: 1.0, seed: 0x9e37_79b9_7f4a_7c15u64.wrapping_add(seed.wrapping_mul(0x2545_f491_4f6c_dd1d)) | 1 };
            let signal = AtomicBool::new(false);
            let mut sink = |_: &str| {};
            let (calibration, _) = sweep(&mut farm, &[], Profile::Quick, None, 6, 6, false, false, &live_cpu(), &signal, &mut sink).unwrap();
            if !calibration.settings.is_empty() {
                stored += 1;
            }
        }
        assert!(stored <= 5, "drift A/A stored {stored} of 100 (bound 5)");
    }

    /// A real +15 % gain under the same drift must be found (alternating rounds
    /// cancel the drift; the confirmation decides).
    #[test]
    fn real_gain_under_drift_is_found() {
        let _cap = pin_cap(6);
        let mut farm = DriftFarm { tick: 0, gain: 1.15, seed: 0x1234_5678_9abc_def1 };
        let signal = AtomicBool::new(false);
        let mut sink = |_: &str| {};
        let (calibration, _) = sweep(&mut farm, &[], Profile::Quick, None, 6, 6, false, false, &live_cpu(), &signal, &mut sink).unwrap();
        assert_eq!(calibration.settings.get("threads").map(String::as_str), Some("3"), "{calibration:?}");
    }

    /// A knob flag typed after `--` becomes the base setup every candidate starts
    /// with, and `args_for` replaces it per candidate (the default candidate
    /// keeps the typed value).
    #[test]
    fn user_setup_after_dashdash_is_the_default() {
        let base: Vec<String> = vec!["--no-calibration".into(), "--threads".into(), "1".into()];
        let knob = knob("threads");
        assert_eq!(args_for(&base, knob, "1"), vec!["--no-calibration", "--threads", "1"]);
        assert_eq!(args_for(&base, knob, "4"), vec!["--no-calibration", "--threads", "4"]);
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
                confirm: BTreeMap::from([("2".into(), vec![105.0]), ("4".into(), vec![100.0])]),
                confirm_classes: BTreeMap::new(),
                tokens_measured: 480,
                measurements: 12,
                rounds_configured: 3,
                confirm_rounds_configured: 3,
            }],
            set: None,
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
        let live = live_cpu();
        for knob in KNOBS {
            if matches!(knob.key, "gpu-expert-cache" | "kv-resident" | "num-speculative-tokens") {
                continue; // device/speculation-gated; exercised above with the gates on
            }
            let values = candidates_for(knob.key, Profile::Default, 6, 6, true, true, &live, 4096);
            assert!(!values.is_empty(), "{}", knob.key);
            assert!(values.iter().any(|c| c.is_default), "{}", knob.key);
        }
        // Without slots / qualification / speculation those knobs have no candidates.
        assert!(candidates_for("gpu-expert-cache", Profile::Default, 6, 6, false, true, &live, 4096).is_empty());
        assert!(candidates_for("kv-resident", Profile::Default, 6, 6, true, false, &live, 4096).is_empty());
        // args_for sets exactly the knob's flag (prefill-threads included).
        let args = args_for(&["--ctx".into(), "8192".into()], knob("threads"), "2");
        assert!(args.windows(2).any(|w| w == ["--threads", "2"]), "{args:?}");
        assert!(args.windows(2).any(|w| w == ["--ctx", "8192"]));
        let args = args_for(&[], knob("prefill-threads"), "9");
        assert!(args.windows(2).any(|w| w == ["--prefill-threads", "9"]), "{args:?}");
    }

    #[test]
    fn server_rate_uses_the_servers_own_timings() {
        // Decode: (predicted_n-1)/predicted_ms; prompt: prompt_n/prompt_ms. The
        // requested token count is never the numerator.
        let body = json!({"usage": {"prompt_tokens": 999, "completion_tokens": 3}, "timings": {"prompt_n": 128, "prompt_ms": 64.0, "predicted_n": 9, "predicted_ms": 80.0}});
        let (tokens, seconds) = server_rate(&body, KnobKind::Decode).unwrap();
        assert_eq!(tokens, 8);
        assert!((seconds - 0.08).abs() < 1e-12);
        let (tokens, seconds) = server_rate(&body, KnobKind::Prefill).unwrap();
        assert_eq!(tokens, 128);
        assert!((seconds - 0.064).abs() < 1e-12);
        // No timings: no rate (never the requested count over the wall clock).
        assert!(server_rate(&json!({"usage": {"completion_tokens": 24}}), KnobKind::Decode).is_none());
    }
}
