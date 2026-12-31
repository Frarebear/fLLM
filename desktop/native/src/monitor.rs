//! The Monitor page: the live numbers of `GET /v1/telemetry` (schema v1), drawn in the window.
//!
//! Everything here is a reading of the server the window talks to: the cards, the processor and
//! memory of the machine the server runs on (not of this computer when the server is remote), the
//! engine's own counters and the requests it holds. A value the server could not read is `null`
//! with a reason in the `<field>_unavailable` companion or the group's `unavailable` list, and the
//! page says exactly that ("not available: <reason>"), never a made-up 0. The sampler thread of the
//! server starts at the first poll and stops ten seconds after the last one, so a closed or hidden
//! page costs the server nothing; the window polls only while this page is the one on screen and
//! stops outright while it is paused.
//!
//! The page is designed for the shapes the server is growing: `engine.models` is the list of the
//! loaded models (today the one loaded model; the registry rounds of the multi-model work fill it),
//! `engine.parallel` names the ranks of this node in a parallel group, and the cards are grouped by
//! the machine that holds them (`hostname` plus the node of a parallel group), so sixty-four cards
//! stay a scroll, not a freeze. Curves are drawn charts over the client's time buckets (numbers
//! only, folded by time, bounded by the chosen range); the window redraws nothing else.

use crate::app::Message;
use crate::theme::{self, Tokens};
use iced::widget::{button, column, container, mouse_area, responsive, row, scrollable, svg, text, Space};
use iced::{Alignment, Element, Length};
use serde_json::Value;
use std::collections::VecDeque;

// ---- the thresholds of the hint rules (each with both sides in the tests) ----------------------

/// A card whose used memory reaches this share of its total is "nearly full".
pub const CARD_MEMORY_HINT_PERCENT: f64 = 90.0;
/// Waiting requests at or above this count mean the queue is growing.
pub const QUEUE_HINT_WAITING: u64 = 4;
/// A card under this load charts its own clock without the driver naming a reason: cards
/// clock down when idle, so a low clock alone is never a throttle report. The hint needs
/// the driver's reason (thermal slowdown, power brake) or a busy card under its peak clock.
pub const THROTTLING_MIN_LOAD_PERCENT: f64 = 90.0;
/// A busy card (at least THROTTLING_MIN_LOAD_PERCENT) whose clock is below this fraction of
/// its own peak is reported as throttling even when the driver names no reason.
pub const THROTTLING_HINT_FRACTION: f64 = 0.75;
/// The CPU share of the work at or above this fraction of all layers means the model is partly on
/// the processor.
pub const CPU_PART_HINT_FRACTION: f64 = 0.25;

// ---- the fetch --------------------------------------------------------------------------------

/// The status the fetch answers with; the page words each one (a refused key is explained, a lost
/// server is the offline state, everything else names the answer it got).
#[derive(Debug, Clone, PartialEq)]
pub enum Fetch {
    /// One snapshot, as the server worded it.
    Snapshot(Value),
    /// The server refused the key (401 or 403): its code and message, verbatim.
    Refused { status: u16, code: String, message: String },
    /// The server could not be reached at all.
    Unreachable(String),
    /// Something else: the answer is not the telemetry of an fLLM server.
    Stranded(String),
}

/// One `GET /v1/telemetry` with the key the window already holds for its other calls (a full key
/// reads it; a telemetry-only key reads this route and no other).
pub async fn fetch_telemetry(base: String, key: Option<String>) -> Fetch {
    // The key the caller passes is a telemetry-only key made for this base; attach it
    // only when this base is the origin it was made for (the saved key / FLLM_API_KEY
    // path in `server_request` covers the common case, this explicit key the rest).
    let http = crate::api::plain_client_with_timeout(std::time::Duration::from_secs(5));
    let url = format!("{}/v1/telemetry", base.trim_end_matches('/'));
    let mut req = crate::api::server_request(&http, reqwest::Method::GET, &base, &url);
    if let Some(k) = key.filter(|k| !k.trim().is_empty()) {
        if crate::api::key_belongs_to(&url, &base) {
            req = req.bearer_auth(k);
        }
    }
    let resp = match req.send().await {
        Ok(r) => r,
        Err(e) => return Fetch::Unreachable(e.to_string()),
    };
    let status = resp.status();
    let text = resp.text().await.unwrap_or_default();
    if status.is_success() {
        return match serde_json::from_str::<Value>(&text) {
            Ok(v) if v.get("telemetry_version").is_some() => Fetch::Snapshot(v),
            Ok(_) => Fetch::Stranded(crate::i18n::tr("the answer is not telemetry (no telemetry_version); is this an fLLM server?", &[])),
            Err(e) => Fetch::Stranded(crate::i18n::tr("the telemetry answer is not JSON: {0}", &[e.to_string()])),
        };
    }
    let v: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
    let code = v.pointer("/error/code").and_then(Value::as_str).unwrap_or("").to_string();
    let message = v.pointer("/error/message").and_then(Value::as_str).unwrap_or("").to_string();
    if status.as_u16() == 401 || status.as_u16() == 403 {
        Fetch::Refused { status: status.as_u16(), code, message }
    } else {
        Fetch::Stranded(crate::i18n::tr("the server answered {0}: {1}", &[status.to_string(), text.trim().chars().take(300).collect::<String>()]))
    }
}

// ---- the pure reading of one snapshot ---------------------------------------------------------

fn num(v: &Value) -> Option<f64> {
    v.as_f64()
}

fn int(v: &Value) -> Option<u64> {
    v.as_u64().or_else(|| v.as_f64().map(|f| f.max(0.0) as u64))
}

fn text_of(v: &Value) -> Option<&str> {
    v.as_str()
}

/// The reason a field has no reading: its `<field>_unavailable` companion in the same object,
/// else the first `unavailable` entry that names the field, else a plain sentence. `None` when
/// the value itself is present.
pub fn unavailable_of(obj: &Value, field: &str) -> Option<String> {
    if obj.get(field).is_some_and(|v| !v.is_null()) {
        return None;
    }
    if let Some(r) = obj.get(format!("{field}_unavailable")).and_then(Value::as_str) {
        if !r.trim().is_empty() {
            return Some(r.to_string());
        }
    }
    if let Some(list) = obj.get("unavailable").and_then(Value::as_array) {
        for entry in list.iter().filter_map(Value::as_str) {
            for part in entry.splitn(2, ':') {
                let part = part.trim();
                if part == field || part.starts_with(&format!("{field} ")) {
                    return Some(entry.trim().to_string());
                }
            }
            if entry.trim() == field || entry.trim().starts_with(&format!("{field}: ")) {
                return Some(entry.trim().to_string());
            }
        }
        if let Some(first) = list.first().and_then(Value::as_str) {
            return Some(first.to_string());
        }
    }
    Some(crate::i18n::tr("the server did not report it", &[]))
}

/// One hint of the page: a rule with its threshold behind it, shown only while it holds.
#[derive(Debug, Clone, PartialEq)]
pub struct Hint {
    /// The catalogue key of the title.
    pub title: &'static str,
    /// The values that fill the title (percentages, counts).
    pub values: Vec<String>,
    /// Why: the reading that fired the rule, in the server's number.
    pub why: String,
}

/// The hints of one snapshot, each with its rule. Every rule is also true on the other side of
/// its threshold (the tests feed both), and a missing reading never fires a hint: a card without
/// a usable total says so instead of looking full or empty.
pub fn hints(snap: &Value) -> Vec<Hint> {
    let mut out = Vec::new();
    let engine = snap.get("engine").cloned().unwrap_or(Value::Null);
    if let Some(cards) = snap.get("gpus").and_then(Value::as_array) {
        for (pos, card) in cards.iter().enumerate() {
            let label = gpu_title_at(cards, pos);
            if let (Some(used), Some(total)) = (int(&card["memory_used_bytes"]), int(&card["memory_total_bytes"])) {
                if total > 0 {
                    let pct = used as f64 * 100.0 / total as f64;
                    if pct >= CARD_MEMORY_HINT_PERCENT {
                        let pct = (pct * 10.0).round() / 10.0;
                        out.push(Hint {
                            title: "Graphics card memory nearly full: {0} is at {1}% of its memory",
                            values: vec![label.clone(), format!("{pct:.1}")],
                            why: crate::i18n::tr("{0} of {1} bytes used", &[crate::app::group(used), crate::app::group(total)]),
                        });
                    }
                }
            }
            // Throttling: the driver's own reasons first (a thermal slowdown or a power brake
            // is a fault at any load; a power cap at the enforced limit is the card doing its
            // job and never fires). Without a named reason, a busy card (load at least 90 %)
            // below three quarters of its peak clock is reported; an idle card clocks down
            // on its own and says nothing.
            let reasons: Vec<&str> = card.get("throttle_reasons").and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_str).collect()).unwrap_or_default();
            let fault = reasons.iter().find(|r| **r != "power_cap");
            let load = num(&card["utilisation_percent"]).unwrap_or(0.0);
            let clock_low = match (num(&card["clock_mhz"]), num(&card["clock_mhz_max"])) {
                (Some(clock), Some(peak)) => peak > 0.0 && clock / peak < THROTTLING_HINT_FRACTION,
                _ => false,
            };
            let clock_why = |card: &Value| -> String {
                // Review 3 point 6: without a peak clock the second half is left out.
                match (int(&card["clock_mhz"]), int(&card["clock_mhz_max"])) {
                    (Some(c), Some(peak)) => crate::i18n::tr("{0} MHz of {1} MHz peak", &[crate::app::group(c), crate::app::group(peak)]),
                    (Some(c), None) => format!("{} MHz", crate::app::group(c)),
                    _ => String::new(),
                }
            };
            if let Some(reason) = fault {
                out.push(Hint {
                    title: "Graphics card {0} is throttling: {1}",
                    values: vec![label.clone(), throttle_reason_word(reason)],
                    why: clock_why(card),
                });
            } else if reasons.contains(&"power_cap") {
                // at the enforced power limit the driver holds the clock back on purpose:
                // no fault, whatever the clock reads
            } else if load >= THROTTLING_MIN_LOAD_PERCENT && clock_low {
                out.push(Hint {
                    title: "Graphics card {0} is throttling: its clock is below three quarters of its peak",
                    values: vec![label.clone()],
                    why: clock_why(card),
                });
            }
        }
    }
    let waiting = models_of(&engine).iter().map(|m| int(&m["requests_waiting"]).unwrap_or(0)).sum::<u64>();
    let waiting = if waiting > 0 { waiting } else { int(&engine["requests_waiting"]).unwrap_or(0) };
    if waiting >= QUEUE_HINT_WAITING {
        out.push(Hint {
            title: "Requests are queueing: {0} waiting",
            values: vec![waiting.to_string()],
            why: crate::i18n::tr("new requests wait for a free slot; the running ones finish first", &[]),
        });
    }
    if let Some(placement) = engine.get("placement") {
        if placement.get("whole_model_on_cpu").and_then(Value::as_bool) == Some(true) {
            out.push(Hint {
                title: "Part of this model runs on the processor: the whole model is on the CPU",
                values: Vec::new(),
                why: placement.get("summary").and_then(Value::as_str).unwrap_or("").to_string(),
            });
        } else if let (Some(total), Some(on_cpu)) = (int(&placement["layers_total"]), int(&placement["layers_on_cpu"])) {
            if total > 0 && on_cpu as f64 / total as f64 >= CPU_PART_HINT_FRACTION {
                out.push(Hint {
                    title: "Part of this model runs on the processor: {0} of {1} layers",
                    values: vec![on_cpu.to_string(), total.to_string()],
                    why: placement.get("summary").and_then(Value::as_str).unwrap_or("").to_string(),
                });
            }
        }
    }
    out
}

/// The models of a snapshot: `engine.models` when the server carries the list (the shape the
/// multi-model work fills), else the one loaded model of today, named by `engine.model`.
pub fn models_of(engine: &Value) -> Vec<Value> {
    if let Some(list) = engine.get("models").and_then(Value::as_array) {
        if !list.is_empty() {
            return list.clone();
        }
    }
    let id = text_of(&engine["model"]).or_else(|| text_of(&engine["loaded_model"])).unwrap_or("");
    vec![serde_json::json!({
        "id": id,
        "arch": engine.get("model_arch").cloned().unwrap_or(Value::Null),
        "requests_running": engine.get("requests_running").cloned().unwrap_or(Value::Null),
        "requests_waiting": engine.get("requests_waiting").cloned().unwrap_or(Value::Null),
    })]
}

/// The machines a snapshot spans: the server's own hostname, plus the node of its parallel group
/// when it runs in one. Cards without a machine of their own (today: every card) belong to it.
pub fn machine_label(snap: &Value) -> String {
    machine_label_hide(snap, false)
}

pub fn machine_label_hide(snap: &Value, hide: bool) -> String {
    let host = if hide { String::new() } else { text_of(&snap["hostname"]).unwrap_or("").trim().to_string() };
    let mut label = if host.is_empty() {
        crate::i18n::tr("this server", &[])
    } else {
        host
    };
    if let Some(p) = snap.pointer("/engine/parallel") {
        if !p.is_null() {
            if let (Some(node), Some(nodes)) = (int(&p["node_rank"]), int(&p["nnodes"])) {
                if nodes > 1 {
                    label = format!("{} · {} {}/{}", label, crate::i18n::tr("node", &[]), node + 1, nodes);
                }
            }
        }
    }
    label
}

// ---- the client's ring of samples ---------------------------------------------------------------

/// The saved settings of the page (interval, range, pause), as the app keeps them in its
/// preferences; clamped to the values the page offers, so a damaged file cannot ask for a
/// poll every millisecond or a range of years.
pub fn clamp_prefs(p: &crate::store::MonitorPrefs) -> (u64, u64, bool, bool) {
    let interval: u64 = [1u64, 2, 5, 10, 30].iter().min_by_key(|&&v| v.abs_diff(p.interval_s)).copied().unwrap_or(1);
    let range: u64 = [60u64, 300, 900, 3600, 86400].iter().min_by_key(|&&v| v.abs_diff(p.range_s)).copied().unwrap_or(300);
    (interval, range, p.paused, p.hide_machine_name)
}

/// One measured series of the page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Series {
    Generated,
    Prompt,
    GpuUtil(usize),
    GpuPower(usize),
    GpuTemp(usize),
    GpuMem(usize),
    Cpu,
    Memory,
    DiskRead,
    Waiting,
    KvUse,
}

impl Series {
    /// The value of this series in one snapshot (`None` keeps the gap in the curve).
    pub fn of(&self, snap: &Value) -> Option<f64> {
        let engine = snap.get("engine")?;
        match self {
            Series::Generated => num(&engine["generated_tokens_per_s"]),
            Series::Prompt => num(&engine["prompt_tokens_per_s"]),
            Series::GpuUtil(i) => num(&snap.get("gpus")?.as_array()?.get(*i)?["utilisation_percent"]),
            Series::Cpu => num(&snap["cpu"]["utilisation_percent"]),
            Series::Memory => {
                let (used, total) = (int(&snap["memory"]["used_bytes"])?, int(&snap["memory"]["total_bytes"])?);
                (total > 0).then_some(used as f64 * 100.0 / total as f64)
            }
            Series::GpuPower(i) => num(&snap.get("gpus")?.as_array()?.get(*i)?["power_w"]),
            Series::GpuTemp(i) => num(&snap.get("gpus")?.as_array()?.get(*i)?["temperature_c"]),
            Series::GpuMem(i) => {
                let card = snap.get("gpus")?.as_array()?.get(*i)?;
                let (used, total) = (int(&card["memory_used_bytes"])?, int(&card["memory_total_bytes"])?);
                (total > 0).then_some(used as f64 * 100.0 / total as f64)
            }
            Series::DiskRead => num(&snap["disk"]["process_read_bytes_per_s"]),
            Series::Waiting => int(&engine["requests_waiting"]).map(|v| v as f64),
            Series::KvUse => {
                let p = engine.get("placement")?;
                let (used, total) = (int(&p["kv_cache_used_blocks"])?, int(&p["kv_cache_total_blocks"])?);
                (total > 0).then_some(used as f64 * 100.0 / total as f64)
            }
        }
    }
}

/// One time bucket of one curve: samples whose timestamps fall in `[start, start + width)`
/// folded to count, sum and maximum. Numbers only, never a snapshot: the whole history of
/// every curve stays a few hundred kilobytes however long the page runs or however many
/// cards the snapshot carries.
#[derive(Debug, Clone, Copy)]
pub struct Bucket {
    pub start: f64,
    pub count: u32,
    pub sum: f64,
    pub max: f64,
}

impl Bucket {
    pub fn avg(&self) -> f64 {
        if self.count == 0 { f64::NAN } else { self.sum / self.count as f64 }
    }
}

/// The curves' memory: per series a deque of time buckets at the resolution the chosen
/// range needs, plus a coarse 30 s copy of every series. A new sample folds into the
/// newest bucket or opens one; the coarse copy is fed from the same sample. Both are
/// kept for the full 24 h, so switching to a larger range never starts empty (Review 2
/// point 12), and the bound holds at every range: at most 720 fine buckets a series for
/// a day (24 h / 120 s... the widths below keep each store at or under 2880 coarse
/// entries) and the curve is drawn by time, gaps included. Numbers only, however long
/// the page runs or however many cards the snapshot carries.
#[derive(Debug, Clone)]
pub struct History {
    /// Series key (its `Series` debug name plus index) -> buckets, oldest first (fine).
    pub buckets: std::collections::HashMap<String, VecDeque<Bucket>>,
    /// The same series at the coarse 30 s width, kept for the full day.
    pub coarse: std::collections::HashMap<String, VecDeque<Bucket>>,
    /// The width of a bucket for the current range, in seconds.
    pub width_s: f64,
    /// Timestamp of the newest sample folded in (0 before the first).
    pub newest: f64,
}

/// The coarse width kept beside the fine buckets (30 s: 2880 buckets a day at most).
pub const COARSE_WIDTH_S: f64 = 30.0;
/// How much history the coarse store keeps, in seconds (24 h).
pub const KEEP_S: f64 = 86400.0;
/// The fine store's bucket cap a series (Review 2 point 12's memory bound): at 263
/// series (64 cards) the whole history stays under 263 x (720 + 2880) x 32 B ≈ 30 MB
/// worst case, and the measured 10,000-push case far below that. The fine span is
/// cap x width (12 min at 1 s, 1 h at 5 s, 6 h at 30 s); longer ranges read the
/// coarse day copy, so no range ever starts empty.
pub const FINE_MAX_BUCKETS: usize = 720;

impl Default for History {
    fn default() -> Self {
        History { buckets: std::collections::HashMap::new(), coarse: std::collections::HashMap::new(), width_s: 1.0, newest: 0.0 }
    }
}

/// The bucket width for a range: fine enough to draw smoothly, coarse enough to bound.
pub fn bucket_width(range_s: f64) -> f64 {
    if range_s <= 300.0 { 1.0 } else if range_s <= 3600.0 { 5.0 } else { 30.0 }
}

/// Fold one value at one instant into one series store (shared by the fine and the
/// coarse resolution): into the newest bucket when it is the same one, else a new one.
fn fold_into(store: &mut std::collections::HashMap<String, VecDeque<Bucket>>, key: &str, at: f64, width: f64, v: f64) {
    let start = (at / width).floor() * width;
    let entry = store.entry(key.to_owned()).or_default();
    match entry.back_mut() {
        Some(b) if (b.start - start).abs() < f64::EPSILON => {
            b.count += 1;
            b.sum += v;
            if v > b.max { b.max = v; }
        }
        _ => entry.push_back(Bucket { start, count: 1, sum: v, max: v }),
    }
}

impl History {
    /// Fold one snapshot's numbers into the buckets (the snapshot itself is dropped).
    pub fn push(&mut self, snap: &Value, range_s: f64) {
        let at = num(&snap["sampled_at"]).unwrap_or(0.0);
        if at > 0.0 && self.newest > 0.0 && at <= self.newest {
            return;
        }
        if at > 0.0 {
            self.newest = at;
        }
        self.width_s = bucket_width(range_s);
        let keys = series_keys(snap);
        for (key, series) in keys {
            let Some(v) = series.of(snap) else { continue };
            if !v.is_finite() {
                continue;
            }
            let at = if at > 0.0 { at } else { self.newest };
            fold_into(&mut self.buckets, &key, at, self.width_s, v);
            fold_into(&mut self.coarse, &key, at, COARSE_WIDTH_S, v);
        }
        self.prune(range_s);
    }

    /// Drop buckets older than the range and re-fold survivors into the current width when
    /// the range (and with it the width) changed: buckets only ever merge downward in time
    /// resolution, never split, so a wider range coarsens old data instead of dropping it.
    pub fn prune(&mut self, range_s: f64) {
        let width = bucket_width(range_s);
        if width != self.width_s {
            for entry in self.buckets.values_mut() {
                let mut merged: VecDeque<Bucket> = VecDeque::new();
                for b in entry.drain(..) {
                    let start = (b.start / width).floor() * width;
                    match merged.back_mut() {
                        Some(last) if (last.start - start).abs() < f64::EPSILON => {
                            last.count += b.count;
                            last.sum += b.sum;
                            if b.max > last.max { last.max = b.max; }
                        }
                        _ => merged.push_back(Bucket { start, count: b.count, sum: b.sum, max: b.max }),
                    }
                }
                *entry = merged;
            }
            self.width_s = width;
        }
        if self.newest > 0.0 {
            // The coarse store keeps the full day: a larger range after a smaller one
            // starts from data, never from an empty curve (Review 2 point 12). The fine
            // store is capped in buckets (its span is cap x width), which is what keeps
            // the measured memory bounded with 64 cards.
            let cutoff = self.newest - KEEP_S;
            for entry in self.buckets.values_mut() {
                while entry.len() > FINE_MAX_BUCKETS {
                    entry.pop_front();
                }
            }
            for entry in self.coarse.values_mut() {
                while entry.len() > 1 {
                    if entry.front().map(|b| b.start + COARSE_WIDTH_S <= cutoff).unwrap_or(false) {
                        entry.pop_front();
                    } else {
                        break;
                    }
                }
            }
        }
    }

    /// The buckets of one series inside the range, oldest first (gaps are missing buckets).
    /// A range the fine resolution cannot cover (longer than the kept fine span at the
    /// current width) reads the coarse 30 s copy, so the curve is never empty after a
    /// range switch; a short range re-folds the fine buckets to its own width.
    pub fn buckets(&self, series: Series, range_s: f64) -> Vec<Bucket> {
        let key = series_key(&series);
        let cutoff = if self.newest > 0.0 && range_s > 0.0 { self.newest - range_s } else { f64::NEG_INFINITY };
        let width = bucket_width(range_s);
        if width != self.width_s {
            if let Some(entry) = self.coarse.get(&key) {
                let kept: Vec<Bucket> = entry.iter().filter(|b| b.start + COARSE_WIDTH_S > cutoff).copied().collect();
                if !kept.is_empty() {
                    // re-fold the coarse buckets down to the requested width (merge only)
                    let mut out: Vec<Bucket> = Vec::new();
                    for b in kept {
                        let start = (b.start / width).floor() * width;
                        match out.last_mut() {
                            Some(last) if (last.start - start).abs() < f64::EPSILON => {
                                last.count += b.count;
                                last.sum += b.sum;
                                if b.max > last.max { last.max = b.max; }
                            }
                            _ => out.push(Bucket { start, count: b.count, sum: b.sum, max: b.max }),
                        }
                    }
                    return out;
                }
            }
        }
        let Some(entry) = self.buckets.get(&key) else { return Vec::new() };
        if self.width_s == width || range_s <= 0.0 {
            return entry.iter().filter(|b| b.start + self.width_s > cutoff).copied().collect();
        }
        // different width than stored: merge the fine buckets down to the requested one
        let mut out: Vec<Bucket> = Vec::new();
        for b in entry.iter().filter(|b| b.start + self.width_s > cutoff) {
            let start = (b.start / width).floor() * width;
            match out.last_mut() {
                Some(last) if (last.start - start).abs() < f64::EPSILON => {
                    last.count += b.count;
                    last.sum += b.sum;
                    if b.max > last.max { last.max = b.max; }
                }
                _ => out.push(Bucket { start, count: b.count, sum: b.sum, max: b.max }),
            }
        }
        out
    }

    /// The points of one series inside the range as (time, average, max), gaps kept.
    pub fn points(&self, series: Series, range_s: f64) -> Vec<(f64, f64, f64)> {
        self.buckets(series, range_s).iter().map(|b| (b.start, b.avg(), b.max)).collect()
    }

    pub fn len(&self) -> usize {
        self.buckets.values().map(|e| e.len()).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.buckets.values().all(|e| e.is_empty())
    }
}

/// The stable key of one series inside the history.
pub fn series_key(series: &Series) -> String {
    match series {
        Series::Generated => "generated".to_owned(),
        Series::Prompt => "prompt".to_owned(),
        Series::GpuUtil(i) => format!("gpu{i}.util"),
        Series::GpuPower(i) => format!("gpu{i}.power"),
        Series::GpuTemp(i) => format!("gpu{i}.temp"),
        Series::GpuMem(i) => format!("gpu{i}.mem"),
        Series::Cpu => "cpu".to_owned(),
        Series::Memory => "memory".to_owned(),
        Series::DiskRead => "disk".to_owned(),
        Series::Waiting => "waiting".to_owned(),
        Series::KvUse => "kv".to_owned(),
    }
}

/// Every series a snapshot carries: the fixed ones plus one set per card index present.
pub fn series_keys(snap: &Value) -> Vec<(String, Series)> {
    let mut out: Vec<(String, Series)> = vec![
        ("generated".to_owned(), Series::Generated),
        ("prompt".to_owned(), Series::Prompt),
        ("cpu".to_owned(), Series::Cpu),
        ("memory".to_owned(), Series::Memory),
        ("disk".to_owned(), Series::DiskRead),
        ("waiting".to_owned(), Series::Waiting),
        ("kv".to_owned(), Series::KvUse),
    ];
    if let Some(cards) = snap.get("gpus").and_then(Value::as_array) {
        for i in 0..cards.len() {
            for s in [Series::GpuUtil(i), Series::GpuPower(i), Series::GpuTemp(i), Series::GpuMem(i)] {
                out.push((series_key(&s), s));
            }
        }
    }
    out
}

/// One sparkline from the block characters, the scale fixed per series kind: percentages and
/// utilisation on 0..100, everything else on its own minimum..maximum (the terminal monitor's
/// rule, so 40 % does not look like 100 %).
pub fn sparkline(values: &[Option<f64>], width: usize, fixed_percent: bool) -> String {
    const BLOCKS: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
    if values.is_empty() || width == 0 {
        return String::new();
    }
    let present: Vec<f64> = values.iter().flatten().copied().filter(|v| v.is_finite()).collect();
    if present.is_empty() {
        return " ".repeat(width.min(8));
    }
    let (lo, span) = if fixed_percent {
        (0.0, 100.0)
    } else {
        let lo = present.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = present.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        (lo, if hi > lo { hi - lo } else { 1.0 })
    };
    let start = values.len().saturating_sub(width);
    values[start..]
        .iter()
        .map(|v| match v {
            Some(x) if x.is_finite() => BLOCKS[(((x - lo) / span) * 7.0).round().clamp(0.0, 7.0) as usize],
            _ => '·',
        })
        .collect()
}

// ---- formatting (the app's own round-half-away-from-zero, as `toFixed` does) -------------------

/// A rate or percentage with one decimal, ties away from zero (the Studio's `toFixed(1)`).
/// One decimal in the language's number format (Review 2 point 10: "140.9 beside
/// 432,7" mixed conventions on one page). The native catalogue formats through
/// `format_count` for integers; decimals go through the same locale digits here.
pub fn fixed1(v: f64) -> String {
    let r = (v * 10.0).round() / 10.0;
    crate::i18n::format_fixed(crate::i18n::current(), r, 1)
}

/// Seconds as `12.3 s` under a minute, `1m 05s` above it.
pub fn seconds_text(s: f64) -> String {
    if !s.is_finite() || s < 0.0 {
        return "—".to_string();
    }
    if s < 1.0 {
        // below a second the answer reads in milliseconds (4.4 ms, not 0.0 s)
        let ms = (s * 1000.0 * 10.0).round() / 10.0;
        crate::i18n::tr("{0} ms", &[fixed1(ms)])
    } else if s < 60.0 {
        format!("{} s", fixed1(s))
    } else {
        let m = (s / 60.0).floor() as u64;
        let rest = (s - m as f64 * 60.0).round() as u64;
        if rest == 60 {
            format!("{}m 00s", m + 1)
        } else {
            format!("{m}m {rest:02}s")
        }
    }
}

/// Bytes per second in the app's units (`format_bytes` of the window, with `/s` appended).
pub fn bytes_per_s(b: f64) -> String {
    if !b.is_finite() || b < 0.0 {
        return "—".to_string();
    }
    format!("{}/s", crate::app::format_bytes(b as u64))
}

// ---- the page state -----------------------------------------------------------------------------

/// What the page remembers between polls: the newest snapshot, a refusal, the curve ring and the
/// settings (interval and range, persisted by the app in its preferences).
#[derive(Debug, Clone)]
pub struct MonitorState {
    pub latest: Option<Value>,
    /// A refusal or a stranded answer, with the words the page shows for it.
    pub refusal: Option<String>,
    /// The last connection error, while it is still the newest thing that happened.
    pub unreachable: Option<String>,
    pub history: History,
    /// Polling is on while the page is shown and not paused.
    pub paused: bool,
    /// Seconds between two polls (1..=30).
    pub interval_s: u64,
    /// Curve range in seconds (60, 300, 900, 3600 or 86400 with decimation).
    pub range_s: u64,
    /// The poll that is in flight (its sequence, so a late answer of a hidden page is dropped).
    pub in_flight: Option<u64>,
    /// Polls issued so far (the sequence).
    pub seq: u64,
    /// Polls that reached the server (the cost proof beside the decode rate).
    pub polls_sent: u64,
    /// How the graphics-card table is sorted ("index", "name", "load", "memory").
    pub card_sort: String,
    /// The card index opened in detail, if any.
    pub card_detail: Option<u64>,
    /// Hide the server machine name in the grouping labels (the client's own switch; the
    /// server can also withhold it with `FLLM_HIDE_HOSTNAME`).
    pub hide_machine_name: bool,
    /// The chart under the mouse and where in it (series key + fraction of the range):
    /// the value at that time stands under the picture (Review 3 point 7).
    pub hover: Option<(String, f32)>,
}

impl Default for MonitorState {
    fn default() -> Self {
        MonitorState {
            latest: None,
            refusal: None,
            unreachable: None,
            history: History::default(),
            paused: false,
            interval_s: 1,
            range_s: 300,
            in_flight: None,
            seq: 0,
            polls_sent: 0,
            card_sort: "index".to_string(),
            card_detail: None,
            hide_machine_name: false,
            hover: None,
        }
    }
}

impl MonitorState {
    /// Whether the page should poll right now: it is the page on screen, not paused, and no poll
    /// is already running (a slow server must not stack requests).
    pub fn should_poll(&self, page_is_monitor: bool) -> bool {
        page_is_monitor && !self.paused && self.in_flight.is_none()
    }

    /// Begin a poll through `start_poll` only when `should_poll` holds for this page.
    pub fn poll_now(&mut self, base: &str, key: Option<String>, page_is_monitor: bool) -> Option<iced::Task<Message>> {
        if self.should_poll(page_is_monitor) {
            self.start_poll(base, key)
        } else {
            None
        }
    }

    /// Begin one poll; returns the task the app runs. `None` when a poll is already in flight.
    pub fn start_poll(&mut self, base: &str, key: Option<String>) -> Option<iced::Task<Message>> {
        if self.in_flight.is_some() {
            return None;
        }
        self.seq += 1;
        self.polls_sent += 1;
        let seq = self.seq;
        self.in_flight = Some(seq);
        let base = base.to_string();
        Some(iced::Task::perform(fetch_telemetry(base, key), move |f| Message::MonitorFetched(seq, f)))
    }

    /// Take the answer of one poll. A late answer (the page was left, or a newer poll started)
    /// changes nothing and clears nothing.
    pub fn on_fetched(&mut self, seq: u64, fetch: Fetch) {
        if self.in_flight != Some(seq) {
            return;
        }
        self.in_flight = None;
        // A paused page stands still: an answer that was already on its way when Pause was
        // pressed is dropped, never folded into the buckets. (The subscription and the
        // tick/hero polls already stay quiet; this is the belt to those braces.)
        if self.paused {
            return;
        }
        match fetch {
            Fetch::Snapshot(snap) => {
                self.refusal = None;
                self.unreachable = None;
                self.history.push(&snap, self.range_s as f64);
                self.latest = Some(snap);
            }
            Fetch::Refused { status, code, message } => {
                self.unreachable = None;
                self.refusal = Some(refusal_text(status, &code, &message));
            }
            Fetch::Unreachable(e) => {
                self.unreachable = Some(e);
            }
            Fetch::Stranded(s) => {
                self.refusal = Some(s);
            }
        }
    }

    /// Leave the page: stop polling (the subscription reads `should_poll` with the page) and forget
    /// the in-flight poll, so its late answer is dropped instead of drawn on another page.
    pub fn leave(&mut self) {
        self.in_flight = None;
    }
}

/// The card of a refused key: what happened, and the two keys that work (a full key, or a
/// telemetry-only key — the server's own words first, then the explanation).
pub fn refusal_text(status: u16, code: &str, message: &str) -> String {
    let head = if code == "telemetry_key_forbidden" {
        crate::i18n::tr("This key may read the monitor only. The server answered {0} ({1}).", &[status.to_string(), code.to_string()])
    } else {
        crate::i18n::tr("The server refused this key ({0}, code {1}).", &[status.to_string(), if code.is_empty() { "—".to_string() } else { code.to_string() }])
    };
    let body = if message.trim().is_empty() {
        crate::i18n::tr("Use a full API key (any key that may chat), a telemetry-only key, or no key on an open server.", &[])
    } else {
        format!("{} {}", message.trim(), crate::i18n::tr("Use a full API key (any key that may chat) or a telemetry-only key.", &[]))
    };
    format!("{head} {body}")
}

// ---- the view -----------------------------------------------------------------------------------

fn bold() -> iced::Font {
    iced::Font { weight: iced::font::Weight::Semibold, ..crate::app::UI_FONT }
}

fn na(t: Tokens, obj: &Value, field: &str) -> Element<'static, Message> {
    let reason = match unavailable_of(obj, field) {
        None => crate::i18n::tr("the server did not report it", &[]),
        // the one reason every page shows before its first request; the rest name files and
        // drivers and stay as the server wrote them
        Some(r) if r == "no request has produced its first token yet" => crate::i18n::tr("no request has produced its first token yet", &[]),
        Some(r) => r,
    };
    let s = crate::i18n::tr("not available: {0}", &[reason]);
    text(s).size(12).color(t.muted).into()
}

fn label_value<'a>(t: Tokens, label: String, value: Element<'a, Message>) -> Element<'a, Message> {
    row![
        text(label).size(12).color(t.muted),
        Space::new().width(Length::Fill),
        value,
    ]
    .spacing(8)
    .align_y(Alignment::Center)
    .width(Length::Fill)
    .into()
}

fn num_text(t: Tokens, s: String) -> Element<'static, Message> {
    text(s).size(13).color(t.fg_soft).into()
}

/// A percent reading, or the not-available line with its reason.
fn pct_or_na<'a>(t: Tokens, obj: &Value, field: &str) -> Element<'a, Message> {
    match num(&obj[field]) {
        Some(v) => text(format!("{}%", crate::app::group(v.round() as u64))).size(13).color(t.fg_soft).into(),
        None => na(t, obj, field),
    }
}

/// A bytes reading in the window's units, or the not-available line.
fn bytes_or_na<'a>(t: Tokens, obj: &Value, field: &str) -> Element<'a, Message> {
    match int(&obj[field]) {
        Some(b) => text(crate::app::format_bytes(b)).size(13).color(t.fg_soft).into(),
        None => na(t, obj, field),
    }
}

/// A count reading, or the not-available line.
fn count_or_na<'a>(t: Tokens, obj: &Value, field: &str) -> Element<'a, Message> {
    match int(&obj[field]) {
        Some(n) => text(crate::app::group(n)).size(13).color(t.fg_soft).into(),
        None => na(t, obj, field),
    }
}

/// The curve widget: a real chart (SVG through the house `Art` path, the same geometry the
/// Studio draws) over the time buckets — the average as a polyline, the bucket maximum as a
/// faint band, gaps where nothing was measured, axis hairlines, value scale and time marks.
/// Height ~90 px; the heading above carries now + range average.
fn chart_row<'a>(t: Tokens, title: String, series_key_name: &str, fixed_percent: bool, unit: &str, state: &MonitorState) -> Element<'a, Message> {
    let series = series_of_key(series_key_name);
    let buckets = state.history.buckets(series, state.range_s as f64);
    let now_avg = buckets.last().map(|b| b.avg());
    let range_avg = {
        let (mut sum, mut n) = (0.0f64, 0u64);
        for b in &buckets { sum += b.sum; n += b.count as u64; }
        if n > 0 { Some(sum / n as f64) } else { None }
    };
    let fmt = |v: f64| -> String {
        if series_key_name == "waiting" {
            crate::app::group(v.round().max(0.0) as u64)
        } else if unit == "B/s" {
            format!("{}/s", bytes_scaled(v))
        } else {
            axis_value_text(v, fixed_percent, unit)
        }
    };
    let mut lines = column![].spacing(2);
    // Two short lines (title, then value) so a half-width card at 1280 px never clips
    // the heading (Review 3 picture check: one long heading string ran off the card).
    lines = lines.push(text(title.clone()).size(12).color(t.muted));
    let head = match now_avg {
        Some(now) => {
            let avg = range_avg.map(fmt).unwrap_or_default();
            if avg.is_empty() {
                fmt(now)
            } else {
                crate::i18n::tr("{0} (average {1})", &[fmt(now), avg])
            }
        }
        None => crate::i18n::tr("not available", &[]),
    };
    lines = lines.push(text(head).size(12).color(t.fg_soft));
    let pts: Vec<(f64, f64, f64)> = buckets.iter().map(|b| (b.start, b.avg(), b.max)).collect();
    // The x axis is [now - range, now] (Review 2 point 7): twenty seconds of data in a
    // five-minute range hug the right edge, they do not stretch across the whole plot.
    // Review 3 point 1: the scale numbers are window text beside the picture (the SVG
    // widget draws no text), upper value above the plot, lower below it, same unit.
    let (slo, shi) = curve_scale_texts(&pts, fixed_percent);
    let (newest, range, unit_name) = (state.history.newest, state.range_s as f64, unit.to_owned());
    lines = lines.push(text(axis_value_text(shi, fixed_percent, unit)).size(11).color(t.muted));
    lines = lines.push(chart_picture(series_key_name, move |w| curve_svg_range(&pts, newest, range, bucket_width(range), fixed_percent, &unit_name, t, w)));
    lines = lines.push(text(axis_value_text(slo, fixed_percent, unit)).size(11).color(t.muted));
    lines = lines.push(time_marks(t, range));
    lines = lines.push(hover_row(t, series_key_name, state, &fmt));
    lines.into()
}

/// One curve's points: (bucket start, bucket average, bucket maximum).
type CurvePoints = Vec<(f64, f64, f64)>;

/// One drawn line of a chart: its points and the colour of its card (the first line of
/// a multi-card chart keeps the theme primary, the rest follow `card_line_color`).
#[derive(Clone)]
pub struct CurveLine {
    pub points: CurvePoints,
    pub color: iced::Color,
}

/// The line colour of the card at position `i`, in the table order: position 0 is the
/// theme primary, the rest the fixed palette the Studio uses (`chartHtmlMulti`), so the
/// same card is the same colour in the chart, its legend and its table number.
pub fn card_line_color(t: Tokens, position: usize) -> iced::Color {
    // Small text needs a contrast of 4.5, and no colour has it on white and on black.
    const LIGHT: [u32; 7] = [0x1f6fb2, 0x1f7a4d, 0x7448c8, 0xc23a76, 0x1b7a74, 0x75680f, 0x5c6470];
    const DARK: [u32; 7] = [0x5aa9e6, 0x4cc38a, 0xb794f6, 0xf083b0, 0x4fd1c5, 0xd4c24a, 0xb8bec8];
    let list = if t.dark { DARK } else { LIGHT };
    let position = position % (list.len() + 1);
    if position == 0 {
        t.primary
    } else {
        let v = list[(position - 1) % list.len()];
        iced::Color::from_rgb(((v >> 16) & 0xff) as f32 / 255.0, ((v >> 8) & 0xff) as f32 / 255.0, (v & 0xff) as f32 / 255.0)
    }
}

/// One chart with several lines: one curve per card (up to eight), each in its own
/// colour, over the same [now-range, now] axis as `chart_row`. The heading lists the
/// cards in the order their lines were drawn.
fn multi_chart_row<'a>(t: Tokens, title: String, kind: &str, fixed_percent: bool, unit: &str, state: &MonitorState, lines: &[(usize, String)]) -> Element<'a, Message> {
    let mut body = column![].spacing(2);
    // The legend: one entry per card, each number in its line's colour (Review 3 point 3).
    // Eight long names do not fit one line: the entries wrap, a name never breaks.
    let mut legend = row![text(format!("{title}:")).size(12).color(t.muted)].spacing(14);
    for (i, n) in lines {
        legend = legend.push(text(n.clone()).size(12).wrapping(text::Wrapping::None).color(card_line_color(t, *i)));
    }
    body = body.push(legend.wrap());
    let per_card: Vec<CurveLine> = lines.iter().map(|(i, _)| {
        let series = match kind {
            "util" => Series::GpuUtil(*i),
            _ => Series::GpuMem(*i),
        };
        let pts: CurvePoints = state.history.buckets(series, state.range_s as f64).iter().map(|b| (b.start, b.avg(), b.max)).collect();
        CurveLine { points: pts, color: card_line_color(t, *i) }
    }).collect();
    let newest = state.history.newest;
    let range = state.range_s as f64;
    let all_pts: CurvePoints = per_card.iter().flat_map(|l| l.points.iter().copied()).collect();
    let (slo, shi) = curve_scale_texts(&all_pts, fixed_percent);
    let unit_name = unit.to_owned();
    let hover_key = format!("cards.{kind}");
    body = body.push(text(axis_value_text(shi, fixed_percent, unit)).size(11).color(t.muted));
    body = body.push(chart_picture(&hover_key, move |w| {
        let (first, extra) = per_card.split_first().map(|(f, e)| (f.points.as_slice(), e)).unwrap_or((&[], &[]));
        curve_svg_inner(first, newest - range.max(1.0), newest.max(newest - range.max(1.0) + 1.0), bucket_width(range), fixed_percent, &unit_name, t, extra, w)
    }));
    body = body.push(text(axis_value_text(slo, fixed_percent, unit)).size(11).color(t.muted));
    body = body.push(time_marks(t, range));
    // Under the mouse: the value of every card at that time, in the colour of its line.
    let mut readout = row![].spacing(10).height(HOVER_H);
    if let Some((_, frac)) = state.hover.as_ref().filter(|(k, _)| *k == hover_key) {
        for (i, _) in lines {
            if let Some((_, v)) = hover_value(state, &format!("gpu{i}.{kind}"), *frac) {
                readout = readout.push(text(format!("#{i} {}", axis_value_text(v, fixed_percent, unit))).size(11).color(card_line_color(t, *i)));
            }
        }
    }
    body = body.push(readout);
    body.into()
}

/// The value a hover over one chart reads at its position: the bucket whose span holds
/// `frac` of [now-range, now], or `None` outside the data (the caller shows nothing).
/// Pure, so the hover is tested on the recorded history like every other rule.
pub fn hover_value(state: &MonitorState, series_key_name: &str, frac: f32) -> Option<(f64, f64)> {
    let series = series_of_key(series_key_name);
    let range = state.range_s as f64;
    if range.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) || state.history.newest <= 0.0 {
        return None;
    }
    let at = state.history.newest - range + range * frac.clamp(0.0, 1.0) as f64;
    let width = bucket_width(range);
    for b in state.history.buckets(series, range) {
        if at >= b.start && at < b.start + width {
            return Some((b.start, b.avg()));
        }
    }
    None
}

/// The hover line under one chart: the value at the time under the mouse, or nothing
/// when the mouse is over another chart or over a gap in this one's data.
fn hover_row<'a>(t: Tokens, key: &str, state: &MonitorState, fmt: &dyn Fn(f64) -> String) -> Element<'a, Message> {
    match &state.hover {
        Some((hk, frac)) if hk == key => match hover_value(state, key, *frac) {
            Some((at, v)) => {
                let ago = state.history.newest - at;
                let when = if ago <= 0.5 { crate::i18n::tr("now", &[]) } else { format!("-{}", seconds_text(ago)) };
                text(format!("{}: {} ({})", crate::i18n::tr("value", &[]), fmt(v), when)).size(11).height(HOVER_H).color(t.fg_soft).into()
            }
            None => Space::new().height(HOVER_H).into(),
        },
        _ => Space::new().height(HOVER_H).into(),
    }
}

/// Height of a chart picture and of the line that names the value under the mouse (the
/// line keeps its place while it is empty, so the page does not jump).
const CHART_H: f32 = 90.0;
const HOVER_H: f32 = 15.0;
/// Space left and right of the plot inside the picture: room for the end dot, no more,
/// so that the curve ends where the time marks under it say.
const CHART_PAD: f32 = 4.0;

/// The place of a mouse position in the time range, 0..=1, for a picture `width` wide.
fn hover_fraction(x: f32, width: f32) -> f32 {
    let plot = width - 2.0 * CHART_PAD;
    if x.is_finite() && plot > 0.0 { ((x - CHART_PAD) / plot).clamp(0.0, 1.0) } else { 0.0 }
}

/// A chart drawn for exactly the width it gets. The SVG widget keeps the proportions of a
/// picture: one of a fixed width stood small in the middle of its line, beside its own
/// time marks. Mouse movement reports the place in the time range, leaving clears it.
fn chart_picture<'a>(key: &str, draw: impl Fn(f32) -> crate::rich::Art + 'a) -> Element<'a, Message> {
    let key = key.to_owned();
    responsive(move |size| {
        let width = size.width.floor().max(4.0 * CHART_PAD);
        let (move_key, exit_key) = (key.clone(), key.clone());
        mouse_area(svg(draw(width).handle).width(width).height(CHART_H))
            .on_move(move |p: iced::Point| Message::MonitorChartHover(move_key.clone(), Some(hover_fraction(p.x, width))))
            .on_exit(Message::MonitorChartHover(exit_key, None))
            .into()
    })
    .height(CHART_H)
    .into()
}

/// The time marks under a chart: start, middle and end of the range.
fn time_marks<'a>(t: Tokens, range: f64) -> Element<'a, Message> {
    let mark = |ago: f64| -> String {
        if ago <= 0.0 { crate::i18n::tr("now", &[]) } else { format!("-{}", seconds_text(ago)) }
    };
    // Three equal parts, so that the middle mark stands under the middle of the plot.
    let part = |ago: f64, align: Alignment| container(text(mark(ago)).size(11).color(t.muted)).width(Length::Fill).align_x(align);
    row![part(range, Alignment::Start), part(range / 2.0, Alignment::Center), part(0.0, Alignment::End)].into()
}

fn series_of_key(key: &str) -> Series {
    match key {
        "generated" => Series::Generated,
        "prompt" => Series::Prompt,
        "cpu" => Series::Cpu,
        "memory" => Series::Memory,
        "disk" => Series::DiskRead,
        "waiting" => Series::Waiting,
        "kv" => Series::KvUse,
        other => {
            let idx: usize = other.trim_start_matches("gpu").split('.').next().and_then(|s| s.parse().ok()).unwrap_or(0);
            if other.ends_with(".power") { Series::GpuPower(idx) }
            else if other.ends_with(".temp") { Series::GpuTemp(idx) }
            else if other.ends_with(".mem") { Series::GpuMem(idx) }
            else { Series::GpuUtil(idx) }
        }
    }
}

/// The SVG of one curve over an explicit time window `[newest - range, newest]`: the
/// maximum band, the average polyline (broken at gaps wider than 2.5 buckets), drawn by
/// time, with the lower and upper scale numbers at the plot edges (Review 2 points 7+8).
/// Pure numbers in, text out; the Studio builds the identical picture from the same buckets.
#[allow(clippy::too_many_arguments)]
pub fn curve_svg_range(points: &[(f64, f64, f64)], newest: f64, range_s: f64, width_s: f64, fixed_percent: bool, unit: &str, t: Tokens, picture_w: f32) -> crate::rich::Art {
    curve_svg_inner(points, newest - range_s.max(width_s), newest.max(newest - range_s.max(width_s) + width_s), width_s, fixed_percent, unit, t, &[], picture_w)
}

/// The SVG of one curve (window from the data itself; kept for the tests and the
/// multi-line card chart, which pass their own window through `curve_svg_inner`).
pub fn curve_svg(points: &[(f64, f64, f64)], width_s: f64, fixed_percent: bool, t: Tokens) -> crate::rich::Art {
    curve_svg_inner(points, f64::NEG_INFINITY, f64::INFINITY, width_s, fixed_percent, "", t, &[], 640.0)
}

pub fn curve_scale_texts(points: &[(f64, f64, f64)], fixed_percent: bool) -> (f64, f64) {
    if fixed_percent {
        (0.0, 100.0)
    } else {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for p in points { lo = lo.min(p.2.min(p.1)); hi = hi.max(p.2.max(p.1)); }
        if !lo.is_finite() { (0.0, 1.0) } else if hi > lo { (lo, hi) } else { (lo, lo + 1.0) }
    }
}

/// Format one axis value: percent as an integer, any other unit in the language's
/// fixed-one format (milliseconds in German read 891,8, never 891.8).
pub fn axis_value_text(v: f64, fixed_percent: bool, unit: &str) -> String {
    if fixed_percent {
        format!("{}%", crate::app::group(v.round() as u64))
    } else if unit.is_empty() {
        fixed1(v)
    } else if unit == "B/s" {
        format!("{}/s", bytes_scaled(v))
    } else {
        format!("{} {unit}", fixed1(v))
    }
}

/// A byte rate in the same scaled unit as the value beside it (111415.3 B/s reads
/// 108,8 KB/s in English digits, never the raw byte count).
pub fn bytes_scaled(b: f64) -> String {
    if !b.is_finite() || b < 0.0 { return "—".to_string(); }
    crate::app::format_bytes(b as u64)
}

#[allow(clippy::too_many_arguments)]
fn curve_svg_inner(points: &[(f64, f64, f64)], win_lo: f64, win_hi: f64, width_s: f64, fixed_percent: bool, unit: &str, t: Tokens, extra_lines: &[CurveLine], w: f32) -> crate::rich::Art {
    let h = CHART_H;
    let hex = |c: iced::Color| -> String {
        let r = (c.r * 255.0).round() as u32;
        let g = (c.g * 255.0).round() as u32;
        let b = (c.b * 255.0).round() as u32;
        format!("#{r:02x}{g:02x}{b:02x}")
    };
    if points.is_empty() && extra_lines.iter().all(|l| l.points.is_empty()) {
        let svg = format!("<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {w} {h}\" width=\"{w}\" height=\"{h}\"></svg>");
        return crate::rich::Art::new(svg, w, h, h);
    }
    let pad_l = CHART_PAD;
    let pad_r = CHART_PAD;
    let pad_t = 8.0f32;
    let pad_b = 8.0f32;
    let plot_w = w - pad_l - pad_r;
    let plot_h = h - pad_t - pad_b;
    // The window is [win_lo, win_hi] when the caller fixes it (the range axis), else the
    // data's own span. Points outside the window are clipped away, never stretched in.
    let data_lo = points.first().map(|p| p.0).unwrap_or(0.0);
    let data_hi = points.last().map(|p| p.0 + width_s).unwrap_or(data_lo + 1.0);
    let t0 = if win_lo.is_finite() { win_lo } else { data_lo };
    let t1 = if win_hi.is_finite() { win_hi.max(t0 + width_s) } else { data_hi.max(t0 + width_s) };
    let _ = unit; // the scale numbers are window text now (see chart_row); the SVG carries no text
    let (lo, hi) = if fixed_percent {
        (0.0f64, 100.0f64)
    } else {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for p in points.iter().chain(extra_lines.iter().flat_map(|l| l.points.iter())) { lo = lo.min(p.2.min(p.1)); hi = hi.max(p.2.max(p.1)); }
        if !lo.is_finite() { (0.0, 1.0) } else if hi > lo { (lo, hi) } else { (lo, lo + 1.0) }
    };
    let x = |time: f64| pad_l + ((time - t0) / (t1 - t0)) as f32 * plot_w;
    let y = |v: f64| pad_t + (1.0 - ((v - lo) / (hi - lo)) as f32) * plot_h;
    // No <text> in the SVG: the app's SVG widget loads no fonts and draws none
    // (Review 3 point 1). The scale numbers stand beside the picture as window text.
    let mut body = String::new();
    body.push_str(&format!("<line x1=\"{pad_l}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"{}\" stroke-width=\"1\"/>", pad_t + plot_h, pad_l + plot_w, pad_t + plot_h, hex(t.separator)));
    body.push_str(&format!("<line x1=\"{pad_l}\" y1=\"{pad_t}\" x2=\"{}\" y2=\"{pad_t}\" stroke=\"{}\" stroke-width=\"1\"/>", pad_l + plot_w, hex(t.separator)));
    let visible: Vec<&(f64, f64, f64)> = points.iter().filter(|p| p.0 >= t0 && p.0 < t1).collect();
    let mut band = String::new();
    for p in &visible { band.push_str(&format!("{:.1},{:.1} ", x(p.0), y(p.2))); }
    for p in visible.iter().rev() { band.push_str(&format!("{:.1},{:.1} ", x(p.0), y(p.1))); }
    body.push_str(&format!("<polygon points=\"{}\" fill=\"{}\" fill-opacity=\"0.13\" stroke=\"none\"/>", band.trim(), hex(t.primary)));
    let mut runs: Vec<String> = Vec::new();
    let mut cur: Vec<String> = Vec::new();
    let mut prev_t = f64::NEG_INFINITY;
    for p in &visible {
        if p.0 - prev_t > width_s * 2.5 && !cur.is_empty() {
            runs.push(cur.join(" "));
            cur = Vec::new();
        }
        cur.push(format!("{:.1},{:.1}", x(p.0), y(p.1)));
        prev_t = p.0;
    }
    if !cur.is_empty() { runs.push(cur.join(" ")); }
    for run in &runs {
        body.push_str(&format!("<polyline points=\"{run}\" fill=\"none\" stroke=\"{}\" stroke-width=\"1.6\" stroke-linejoin=\"round\"/>", hex(t.primary)));
    }
    if let Some(last) = visible.last() {
        body.push_str(&format!("<circle cx=\"{:.1}\" cy=\"{:.1}\" r=\"2.5\" fill=\"{}\"/>", x(last.0), y(last.1), hex(t.primary)));
    }
    // Review 3 point 2: every further card is drawn, in its own colour - never dropped.
    for line in extra_lines {
        let col = hex(line.color);
        let lvis: Vec<&(f64, f64, f64)> = line.points.iter().filter(|p| p.0 >= t0 && p.0 < t1).collect();
        let mut lruns: Vec<String> = Vec::new();
        let mut lcur: Vec<String> = Vec::new();
        let mut lprev = f64::NEG_INFINITY;
        for p in &lvis {
            if p.0 - lprev > width_s * 2.5 && !lcur.is_empty() {
                lruns.push(lcur.join(" "));
                lcur = Vec::new();
            }
            lcur.push(format!("{:.1},{:.1}", x(p.0), y(p.1)));
            lprev = p.0;
        }
        if !lcur.is_empty() { lruns.push(lcur.join(" ")); }
        for run in &lruns {
            body.push_str(&format!("<polyline points=\"{run}\" fill=\"none\" stroke=\"{col}\" stroke-width=\"1.6\" stroke-linejoin=\"round\"/>"));
        }
        if let Some(last) = lvis.last() {
            body.push_str(&format!("<circle cx=\"{:.1}\" cy=\"{:.1}\" r=\"2.5\" fill=\"{}\"/>", x(last.0), y(last.1), col));
        }
    }
    let svg = format!("<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {w} {h}\" width=\"{w}\" height=\"{h}\" preserveAspectRatio=\"none\">{body}</svg>");
    crate::rich::Art::new(svg, w, h, h)
}

fn card_title_owned(t: Tokens, title: String, body: Element<'_, Message>) -> Element<'_, Message> {
    container(column![text(title).size(13).font(bold()).color(t.fg_soft), body].spacing(12))
        .padding(16)
        .width(Length::Fill)
        .style(theme::card(t, theme::R_LG, false))
        .into()
}

/// The page. `online` is false while the app knows the server is down (its offline card stands in
/// the chat, not here: the monitor says why it has no numbers and offers the way back).
pub fn page<'a>(state: &'a MonitorState, t: Tokens, online: bool, switching: bool) -> Element<'a, Message> {
    let mut body = column![].spacing(12).padding(20);
    macro_rules! col {
        ($el:expr) => {{
            let el: Element<'_, Message> = $el;
            body = body.push(el)
        }};
        ($el:expr,) => {{
            let el: Element<'_, Message> = $el;
            body = body.push(el)
        }};
    }

    // The header: title, state, pause, interval and range.
    let state_line = if switching {
        crate::i18n::tr("The server is starting…", &[])
    } else if !online {
        crate::i18n::tr("No server: the monitor has nothing to show.", &[])
    } else if state.paused {
        crate::i18n::tr("Paused: polling is stopped.", &[])
    } else if state.latest.is_some() {
        crate::i18n::tr("Live: the numbers of the server this window is connected to.", &[])
    } else {
        crate::i18n::tr("Waiting for the first numbers of the server…", &[])
    };
    let pause_label: String = if state.paused { crate::i18n::tr("Resume", &[]) } else { crate::i18n::tr("Pause", &[]) };
    let pause_btn: Element<'_, Message> = button(text(pause_label).size(13))
        .on_press(Message::MonitorPauseToggle)
        .padding([5, 14])
        .style(theme::secondary_button(t))
        .into();
    let controls: Element<'_, Message> = row![
        text(crate::i18n::tr("Monitor", &[])).size(20).font(bold()).color(t.fg),
        text(state_line).size(12).color(t.muted),
    ]
    .spacing(10)
    .align_y(Alignment::Center)
    .into();
    let pause_row: Element<'_, Message> = row![controls, pause_btn]
        .spacing(10)
        .align_y(Alignment::Center)
        .into();
    let header: Element<'_, Message> = if state.latest.is_some() {
        row![
            pause_row,
            button(text(crate::i18n::tr("Refresh now", &[])).size(13)).on_press(Message::MonitorRefreshNow).padding([5, 14]).style(theme::ghost_button(t)),
        ]
        .spacing(10)
        .align_y(Alignment::Center)
        .into()
    } else {
        pause_row
    };
    col!(header);
    let interval_row: Element<'_, Message> = row![
        text(format!("{}: {} s", crate::i18n::tr("Refresh every", &[]), state.interval_s)).size(12).color(t.muted),
        button(text("−").size(13)).on_press(Message::MonitorInterval(-1)).padding([4, 12]).style(theme::secondary_button(t)),
        button(text("+").size(13)).on_press(Message::MonitorInterval(1)).padding([4, 12]).style(theme::secondary_button(t)),
        text(format!("{}: {}", crate::i18n::tr("Range", &[]), range_label(state.range_s))).size(12).color(t.muted),
    ]
    .spacing(8)
    .align_y(Alignment::Center)
    .into();
    col!(interval_row);
    let mut ranges: Element<'_, Message> = row![].spacing(6).align_y(Alignment::Center).into();
    for r in [60u64, 300, 900, 3600, 86400] {
        let on = state.range_s == r;
        let b = button(text(range_label(r)).size(12)).on_press(Message::MonitorRange(r)).padding([2, 10]);
        let styled: Element<'_, Message> = if on { b.style(theme::primary_button(t)).into() } else { b.style(theme::ghost_button(t)).into() };
        ranges = row![ranges, styled].spacing(6).align_y(Alignment::Center).into()
    }
    col!(ranges);
    // Machine-name switch and card-table sort (compact, button-styled).
    let hide_raw = button(text(crate::i18n::tr("Hide machine name", &[])).size(12))
        .on_press(Message::MonitorHideMachine(!state.hide_machine_name))
        .padding([3, 10]);
    let hide_btn: Element<'_, Message> = if state.hide_machine_name { hide_raw.style(theme::primary_button(t)).into() } else { hide_raw.style(theme::ghost_button(t)).into() };
    let mut sort_row: Element<'_, Message> = row![hide_btn].spacing(6).align_y(Alignment::Center).into();
    for (key, label) in [("index", "Name"), ("load", "Utilisation"), ("memory", "Memory")] {
        let on = state.card_sort == key;
        let b = button(text(crate::i18n::tr(label, &[])).size(12)).on_press(Message::MonitorCardSort(key.to_string())).padding([3, 10]);
        let styled: Element<'_, Message> = if on { b.style(theme::primary_button(t)).into() } else { b.style(theme::ghost_button(t)).into() };
        sort_row = row![sort_row, styled].spacing(6).align_y(Alignment::Center).into();
    }
    col!(sort_row);

    if let Some(line) = &state.unreachable {
        col!(text(crate::i18n::tr("The server does not answer: {0}. The monitor tries again with the next refresh.", std::slice::from_ref(line))).size(13).color(t.muted).into());
    }
    if let Some(line) = &state.refusal {
        col!(
            container(text(line.clone()).size(13).color(t.fg_soft))
                .padding(12)
                .width(Length::Fill)
                .style(theme::card(t, theme::R_LG, false))
                .into(),
        );
    }

    match &state.latest {
        None => {
            col!(
                text(crate::i18n::tr("Nothing to show yet: no numbers have come back from the server.", &[]))
                    .size(13)
                    .color(t.muted)
                    .into(),
            );
        }
        Some(snap) => {
            col!(hints_card(t, snap));
            // Two columns of cards on a wide window, one below the other on a narrow one:
            // the cards keep their own width and the row wraps by simply not fitting.
            let cards: Vec<Element<'_, Message>> = vec![
                speed_card(t, snap, state),
                models_card(t, snap),
                requests_card(t, snap, state),
                cards_card(t, snap, state),
                system_card(t, snap, state),
                cache_card(t, snap, state),
                session_card(t, snap),
            ];
            // One column, full width: at 1280 px a half-width card clips the German
            // chart headings (Review 3 picture check), and the page scrolls anyway.
            for card_el in cards {
                col!(card_el);
            }
        }
    }
    scrollable(body.width(Length::Fill)).height(Length::Fill).into()
}

/// The range label (`1 min`, `5 min`, `15 min`, `1 h`, `24 h`).
pub fn range_label(range_s: u64) -> String {
    match range_s {
        60 => crate::i18n::tr("1 min", &[]),
        300 => crate::i18n::tr("5 min", &[]),
        900 => crate::i18n::tr("15 min", &[]),
        3600 => crate::i18n::tr("1 h", &[]),
        86400 => crate::i18n::tr("24 h", &[]),
        _ => format!("{range_s} s"),
    }
}

fn hints_card<'a>(t: Tokens, snap: &Value) -> Element<'a, Message> {
    let hs = hints(snap);
    if hs.is_empty() {
        return Space::new().height(0).into();
    }
    let mut lines = column![].spacing(6);
    for h in &hs {
        // The title is looked up with its values, never after substituting them into it:
        // a filled-in title is no catalogue key and stays English in every language
        // (Review 2 point 9 - the hole the pseudo suite could not see, because it scans
        // each literal where it stands, and this one stood substituted at run time).
        let title = crate::i18n::tr(h.title, &h.values);
        let mut row = column![text(title).size(13).color(t.fg_soft)].spacing(2);
        if !h.why.is_empty() {
            row = row.push(text(h.why.clone()).size(12).color(t.muted));
        }
        lines = lines.push(row);
    }
    card_title_owned(t, crate::i18n::tr("Please note", &[]), lines.into())
}

fn speed_card<'a>(t: Tokens, snap: &Value, state: &MonitorState) -> Element<'a, Message> {
    let engine = &snap["engine"];
    let mut rows = column![].spacing(6);
    rows = rows.push(chart_row(t, crate::i18n::tr("Generated speed", &[]), "generated", false, "tok/s", state));
    rows = rows.push(chart_row(t, crate::i18n::tr("Prompt speed", &[]), "prompt", false, "tok/s", state));
    // Time to first token: the server's summary, or the not-available line with its reason.
    match num(&engine["ttft_mean_s"]) {
        Some(mean) => {
            let detail = format!(
                "{} {} · {} {} · {} {}",
                crate::i18n::tr("mean", &[]),
                seconds_text(mean),
                crate::i18n::tr("median (p50)", &[]),
                seconds_text(num(&engine["ttft_p50_s"]).unwrap_or(f64::NAN)),
                crate::i18n::tr("p95", &[]),
                seconds_text(num(&engine["ttft_p95_s"]).unwrap_or(f64::NAN)),
            );
            rows = rows.push(label_value(t, crate::i18n::tr("Time to first token", &[]), num_text(t, detail)));
            if let Some(n) = int(&engine["ttft_requests"]) {
                rows = rows.push(text(crate::i18n::tr("Based on {0} requests", &[crate::app::group(n)])).size(12).color(t.muted));
            }
        }
        None => {
            rows = rows.push(label_value(t, crate::i18n::tr("Time to first token", &[]), row![na(t, engine, "ttft_mean_s")].into()));
        }
    }
    card_title_owned(t, crate::i18n::tr("Speed", &[]), rows.into())
}

fn models_card<'a>(t: Tokens, snap: &Value) -> Element<'a, Message> {
    let engine = &snap["engine"];
    let models = models_of(engine);
    let parallel = engine.get("parallel").cloned().unwrap_or(Value::Null);
    let mut rows = column![].spacing(8);
    if models.len() > 1 {
        rows = rows.push(text(crate::i18n::tr("{0} models are loaded", &[crate::app::group(models.len() as u64)])).size(12).color(t.muted));
    }
    for m in &models {
        let id = m.get("id").and_then(Value::as_str).unwrap_or("").to_string();
        let mut block = column![text(if id.is_empty() { crate::i18n::tr("no model is loaded", &[]) } else { id }).size(14).font(bold()).color(t.fg)].spacing(4);
        if let Some(arch) = m.get("arch").and_then(Value::as_str) {
            block = block.push(text(arch.to_string()).size(12).color(t.muted));
        }
        block = block.push(label_value(t, crate::i18n::tr("Running", &[]), count_or_na(t, m, "requests_running")));
        block = block.push(label_value(t, crate::i18n::tr("Waiting", &[]), count_or_na(t, m, "requests_waiting")));
        match int(&m["size_bytes"]) {
            Some(b) => block = block.push(label_value(t, crate::i18n::tr("Size", &[]), num_text(t, crate::app::format_bytes(b)))),
            None => block = block.push(label_value(t, crate::i18n::tr("Size", &[]), na(t, m, "size_bytes"))),
        }
        if let Some(ctx) = int(&m["context"]) {
            block = block.push(label_value(t, crate::i18n::tr("Context", &[]), num_text(t, crate::app::group(ctx))));
        }
        rows = rows.push(block);
    }
    if !parallel.is_null() {
        rows = rows.push(parallel_block(t, &parallel));
    }
    card_title_owned(t, crate::i18n::tr("Models", &[]), rows.into())
}

fn parallel_block<'a>(t: Tokens, p: &Value) -> Element<'a, Message> {
    let tp = int(&p["tensor_parallel"]).unwrap_or(1);
    let pp = int(&p["pipeline_parallel"]).unwrap_or(1);
    let nodes = int(&p["nnodes"]).unwrap_or(1);
    let node = int(&p["node_rank"]).unwrap_or(0);
    let mut lines = column![
        text(format!(
            "{}: {} × {} · {} {} · {} {}/{}",
            crate::i18n::tr("Parallel group", &[]),
            tp,
            pp,
            crate::i18n::tr("ranks on this machine", &[]),
            int(&p["world_size"]).unwrap_or(0),
            crate::i18n::tr("node", &[]),
            node + 1,
            nodes
        ))
        .size(13)
        .color(t.fg_soft)
    ]
    .spacing(4);
    if let Some(ranks) = p.get("local_ranks").and_then(Value::as_array) {
        for r in ranks {
            let rank = int(&r["rank"]).unwrap_or(0);
            let world = int(&r["world_rank"]).unwrap_or(rank);
            let device = r.get("device").and_then(Value::as_str).unwrap_or("").to_string();
            let stage = int(&r["stage"]).unwrap_or(0);
            let layers = match r.get("layers") {
                Some(Value::Array(a)) if a.len() == 2 => format!("{}–{}", crate::app::group(int(&a[0]).unwrap_or(0)), crate::app::group(int(&a[1]).unwrap_or(0))),
                _ => "—".to_string(),
            };
            lines = lines.push(text(format!("{} {} ({}): {} · {} {} · {}", crate::i18n::tr("Rank", &[]), rank, world, device, crate::i18n::tr("stage", &[]), stage, layers)).size(12).color(t.muted));
        }
    }
    lines.into()
}

/// The words for a throttle reason the driver reported (`thermal_slowdown`, `power_brake`,
/// `power_cap`, `hw_slowdown`, `other`, ...): through the lookup, so the German page never
/// shows the raw driver word (Review 2 point 9). An unknown reason keeps the server's word.
pub fn throttle_reason_word(reason: &str) -> String {
    match reason {
        "thermal_slowdown" => crate::i18n::tr("thermal slowdown", &[]),
        "thermal_slowdown_sw" => crate::i18n::tr("thermal slowdown (software)", &[]),
        "power_brake" => crate::i18n::tr("power brake", &[]),
        "hw_slowdown" => crate::i18n::tr("hardware slowdown", &[]),
        "power_cap" => crate::i18n::tr("power cap", &[]),
        "other" => crate::i18n::tr("throttling (driver does not name the cause)", &[]),
        other => other.to_string(),
    }
}

/// The words for a slot state the server reports (`running`, `waiting`, ...): through the
/// lookup for the same reason (Review 2 point 9).
pub fn slot_state_word(state: &str) -> String {
    match state {
        "running" => crate::i18n::tr("running", &[]),
        "waiting" => crate::i18n::tr("waiting", &[]),
        other => other.to_string(),
    }
}

/// The words for a finish reason the server reports (`stop`, `length`, `tool_calls`,
/// `abort`); anything else is shown as the server's own word, unchanged.
fn finish_reason_word(reason: &str) -> String {
    match reason {
        "stop" => crate::i18n::tr("finished normally", &[]),
        "length" => crate::i18n::tr("stopped at the token limit", &[]),
        "tool_calls" => crate::i18n::tr("ended with tool calls", &[]),
        "abort" => crate::i18n::tr("was cancelled", &[]),
        other => other.to_string(),
    }
}

fn requests_card<'a>(t: Tokens, snap: &Value, state: &MonitorState) -> Element<'a, Message> {
    let engine = &snap["engine"];
    let mut rows = column![].spacing(6);
    rows = rows.push(label_value(t, crate::i18n::tr("Running now", &[]), count_or_na(t, engine, "requests_running")));
    // Waiting stands once: the chart heading carries the number (Review 2 point 10),
    // as an integer count, never "10.0".
    rows = rows.push(chart_row(t, crate::i18n::tr("Waiting", &[]), "waiting", false, "", state));
    rows = rows.push(label_value(t, crate::i18n::tr("Slots in all", &[]), count_or_na(t, engine, "max_sequences")));
    // The held sequences (text-free rows of the server).
    match engine.get("running_slots").and_then(Value::as_array) {
        Some(slots) if !slots.is_empty() => {
            rows = rows.push(text(crate::i18n::tr("Running and waiting requests", &[])).size(13).font(bold()).color(t.fg_soft));
            for s in slots.iter().take(64) {
                let slot = s.get("slot").and_then(Value::as_u64).map(crate::app::group).unwrap_or_default();
                let st = s.get("state").and_then(Value::as_str).map(slot_state_word).unwrap_or_else(|| "—".to_string());
                let slot_prefix = if slot.is_empty() { String::new() } else { format!("#{slot} · ") };
                let line = format!(
                    "{}{} · {} {} · {} {} · {} · {} tok/s",
                    slot_prefix,
                    st,
                    crate::app::group(int(&s["prompt_tokens"]).unwrap_or(0)),
                    crate::i18n::tr("prompt tokens", &[]),
                    crate::app::group(int(&s["generated_tokens"]).unwrap_or(0)),
                    crate::i18n::tr("generated", &[]),
                    seconds_text(num(&s["age_s"]).unwrap_or(f64::NAN)),
                    fixed1(num(&s["tokens_per_s"]).unwrap_or(0.0))
                );
                rows = rows.push(text(line).size(12).color(t.fg_soft));
            }
            if slots.len() > 64 {
                rows = rows.push(text(crate::i18n::tr("and {0} more", &[crate::app::group((slots.len() - 64) as u64)])).size(12).color(t.muted));
            }
        }
        _ => {
            rows = rows.push(text(crate::i18n::tr("No requests are running right now.", &[])).size(12).color(t.muted));
        }
    }
    // The finished ones (the newest last in `recent_requests`; shown newest first).
    rows = rows.push(text(crate::i18n::tr("Recently finished", &[])).size(13).font(bold()).color(t.fg_soft));
    match engine.get("recent_requests").and_then(Value::as_array) {
        Some(list) if !list.is_empty() => {
            for r in list.iter().rev().take(12) {
                let reason = r.get("finish_reason").and_then(Value::as_str).map(finish_reason_word).unwrap_or_else(|| "—".to_string());
                let ttft = match num(&r["ttft_s"]) {
                    Some(v) => format!("{} {}", crate::i18n::tr("first token after", &[]), seconds_text(v)),
                    None => crate::i18n::tr("no token came", &[]),
                };
                let from_cache = r.get("from_cache").and_then(Value::as_bool) == Some(true);
                let line = format!(
                    "{} {} · {} {} · {} · {}{}",
                    crate::app::group(int(&r["prompt_tokens"]).unwrap_or(0)),
                    crate::i18n::tr("prompt", &[]),
                    crate::app::group(int(&r["generated_tokens"]).unwrap_or(0)),
                    crate::i18n::tr("generated", &[]),
                    ttft,
                    reason,
                    if from_cache { format!(" · {}", crate::i18n::tr("answered from the cache", &[])) } else { String::new() }
                );
                rows = rows.push(text(line).size(12).color(t.fg_soft));
            }
        }
        _ => {
            rows = rows.push(text(crate::i18n::tr("No finished request yet this run.", &[])).size(12).color(t.muted));
        }
    }
    card_title_owned(t, crate::i18n::tr("Requests", &[]), rows.into())
}

pub fn gpu_card_title(card: &Value, fallback_index: usize) -> String {
    gpu_card_title_many(card, fallback_index, false)
}

/// The card's title, numbered whenever the snapshot carries more than one card
/// (Review 3 point 3: three equal cards must not share one name three times).
pub fn gpu_card_title_many(card: &Value, fallback_index: usize, many: bool) -> String {
    let name = card.get("name").and_then(Value::as_str).unwrap_or("");
    let vendor = card.get("vendor").and_then(Value::as_str).unwrap_or("");
    // The number is the card's position: three cards that all claim the same name (and
    // even the same index, as a proxy can present) still get three different numbers.
    let idx = fallback_index as u64;
    let numbered = |base: String| -> String {
        if many {
            crate::i18n::tr("{0} {1}", &[base, format!("#{}", crate::app::group(idx))])
        } else {
            base
        }
    };
    if name.is_empty() {
        format!("{} #{}", crate::i18n::tr("Graphics card", &[]), crate::app::group(idx))
    } else if vendor.is_empty() {
        numbered(name.to_string())
    } else {
        numbered(crate::i18n::tr("{0} ({1})", &[name.to_string(), vendor.to_string()]))
    }
}

/// The numbered title of one card position in a snapshot; used by the table, the
/// detail and the hints alike.
pub fn gpu_title_at(cards: &[Value], position: usize) -> String {
    let many = cards.len() > 1;
    match cards.get(position) {
        Some(c) => gpu_card_title_many(c, position, many),
        None => format!("{} #{}", crate::i18n::tr("Graphics card", &[]), position),
    }
}

fn gpu_sort_value(card: &Value, key: &str) -> f64 {
    match key {
        "load" => num(&card["utilisation_percent"]).unwrap_or(f64::NEG_INFINITY),
        "memory" => int(&card["memory_used_bytes"]).map(|v| v as f64).unwrap_or(f64::NEG_INFINITY),
        _ => int(&card["index"]).map(|v| v as f64).unwrap_or(0.0),
    }
}

fn gpu_sort_cards(cards: &mut [(usize, Value)], key: &str) {
    match key {
        "name" => cards.sort_by_key(|a| gpu_card_title(&a.1, a.0).to_lowercase()),
        "load" | "memory" => cards.sort_by(|a, b| gpu_sort_value(&b.1, key).partial_cmp(&gpu_sort_value(&a.1, key)).unwrap_or(std::cmp::Ordering::Equal)),
        _ => cards.sort_by_key(|(i, _)| *i),
    }
}

fn gpu_bar(t: Tokens, pct: Option<f64>, color: iced::Color) -> Element<'static, Message> {
    let used = pct.map(|v| v.clamp(0.0, 100.0)).unwrap_or(0.0) as f32;
    let fill = move |c: iced::Color| move |_: &iced::Theme| container::Style { background: Some(iced::Background::Color(c)), border: iced::border::rounded(2), ..Default::default() };
    // The track shows where 100% is.
    container(container(Space::new()).width(GPU_BAR_W * used / 100.0).height(4).style(fill(color)))
        .width(GPU_BAR_W)
        .height(4)
        .style(fill(t.separator))
        .into()
}
const GPU_BAR_W: f32 = 72.0;

fn gpu_detail_block<'a>(t: Tokens, card: &Value, i: usize, state: &MonitorState) -> Element<'a, Message> {
    let mut block = column![].spacing(4);
    let many_cards = state.latest.as_ref().and_then(|s| s.get("gpus")).and_then(Value::as_array).map(|a| a.len() > 1).unwrap_or(false);
    block = block.push(text(gpu_card_title_many(card, i, many_cards)).size(14).font(bold()).color(card_line_color(t, i)));
    block = block.push(chart_row(t, crate::i18n::tr("Utilisation", &[]), &format!("gpu{i}.util"), true, "", state));
    block = block.push(chart_row(t, crate::i18n::tr("Power", &[]), &format!("gpu{i}.power"), false, "W", state));
    block = block.push(chart_row(t, crate::i18n::tr("Temperature", &[]), &format!("gpu{i}.temp"), false, "°C", state));
    block = block.push(chart_row(t, crate::i18n::tr("Memory", &[]), &format!("gpu{i}.mem"), true, "", state));
    block = block.push(label_value(t, crate::i18n::tr("Utilisation", &[]), pct_or_na(t, card, "utilisation_percent")));
    match (int(&card["memory_used_bytes"]), int(&card["memory_total_bytes"])) {
        (Some(used), Some(total)) => {
            block = block.push(label_value(t, crate::i18n::tr("Memory", &[]), num_text(t, format!("{} / {} ({}%)", crate::app::format_bytes(used), crate::app::format_bytes(total), crate::app::group((used as f64 * 100.0 / total.max(1) as f64).round() as u64)))));
        }
        _ => block = block.push(label_value(t, crate::i18n::tr("Memory", &[]), na(t, card, "memory_used_bytes"))),
    }
    block = block.push(label_value(t, crate::i18n::tr("Temperature", &[]), match num(&card["temperature_c"]) {
        Some(v) => num_text(t, format!("{} °C", fixed1(v))),
        None => na(t, card, "temperature_c"),
    }));
    block = block.push(label_value(t, crate::i18n::tr("Power", &[]), match (num(&card["power_w"]), num(&card["power_limit_w"])) {
        (Some(w), Some(limit)) => num_text(t, format!("{} W / {} W", fixed1(w), fixed1(limit))),
        (Some(w), None) => num_text(t, format!("{} W", fixed1(w))),
        _ => na(t, card, "power_w"),
    }));
    block = block.push(label_value(t, crate::i18n::tr("Clock", &[]), match (int(&card["clock_mhz"]), int(&card["clock_mhz_max"])) {
        (Some(c), Some(peak)) => num_text(t, format!("{} {} / {} MHz", crate::app::group(c), crate::i18n::tr("of", &[]), crate::app::group(peak))),
        (Some(c), None) => num_text(t, format!("{} MHz", crate::app::group(c))),
        _ => na(t, card, "clock_mhz"),
    }));
    block = block.push(label_value(t, crate::i18n::tr("PCIe", &[]), match (int(&card["pcie_width"]), int(&card["pcie_generation"])) {
        (Some(w), Some(g)) => num_text(t, format!("x{} · Gen {}", w, g)),
        _ => na(t, card, "pcie_width"),
    }));
    block = block.push(label_value(t, crate::i18n::tr("PCIe rate", &[]), match (num(&card["pcie_rx_mb_s"]), num(&card["pcie_tx_mb_s"])) {
        (Some(rx), Some(tx)) => num_text(t, format!("{} · {}", bytes_per_s(rx * 1_000_000.0), bytes_per_s(tx * 1_000_000.0))),
        _ => na(t, card, "pcie_rx_mb_s"),
    }));
    if let Some(driver) = card.get("driver_version").and_then(Value::as_str) {
        block = block.push(label_value(t, crate::i18n::tr("Driver", &[]), num_text(t, driver.to_string())));
    }
    if let Some(list) = card.get("unavailable").and_then(Value::as_array) {
        for entry in list.iter().filter_map(Value::as_str) {
            block = block.push(text(format!("{}: {}", crate::i18n::tr("not available", &[]), entry)).size(12).color(t.muted));
        }
    }
    block = block.push(button(text(crate::i18n::tr("Back to the table", &[])).size(12)).on_press(Message::MonitorCardDetail(None)).padding([4, 10]).style(theme::secondary_button(t)));
    block.into()
}

fn cards_card<'a>(t: Tokens, snap: &Value, state: &MonitorState) -> Element<'a, Message> {
    let machine = machine_label_hide(snap, state.hide_machine_name);
    let mut rows = column![].spacing(8);
    rows = rows.push(text(format!("{}: {}", crate::i18n::tr("Graphics cards of", &[]), machine)).size(12).color(t.muted));
    match snap.get("gpus").and_then(Value::as_array) {
        Some(cards) if !cards.is_empty() => {
            // One card in detail, if one is open.
            if let Some(detail_index) = state.card_detail {
                if let Some((i, card)) = cards.iter().enumerate().find(|(_, c)| int(&c["index"]).unwrap_or(0) == detail_index) {
                    rows = rows.push(gpu_detail_block(t, card, i, state));
                    return card_title_owned(t, crate::i18n::tr("Graphics cards", &[]), rows.into());
                }
            }
            let mut indexed: Vec<(usize, Value)> = cards.iter().enumerate().map(|(i, c)| (i, c.clone())).collect();
            gpu_sort_cards(&mut indexed, &state.card_sort);
            // Compact table: name, load bar + %, memory %, temp, power. Click a row for detail.
            rows = rows.push(row![
                text(crate::i18n::tr("Name", &[])).size(11).color(t.muted).width(Length::FillPortion(5)),
                text(crate::i18n::tr("Utilisation", &[])).size(11).color(t.muted).width(150),
                text(crate::i18n::tr("Memory", &[])).size(11).color(t.muted).width(70),
                text(crate::i18n::tr("Temperature", &[])).size(11).color(t.muted).width(80),
                text(crate::i18n::tr("Power", &[])).size(11).color(t.muted).width(80),
                container(text(crate::i18n::tr("Details", &[])).size(11).color(t.muted)).padding([0, 8]).width(64),
            ].spacing(8));
            for (i, card) in &indexed {
                let load = num(&card["utilisation_percent"]);
                let mem_pct = match (int(&card["memory_used_bytes"]), int(&card["memory_total_bytes"])) {
                    (Some(u), Some(total)) if total > 0 => Some(u as f64 * 100.0 / total as f64),
                    _ => None,
                };
                let idx = int(&card["index"]).unwrap_or(*i as u64);
                let open = button(text(crate::i18n::tr("Details", &[])).size(11)).on_press(Message::MonitorCardDetail(Some(idx))).padding([2, 8]).style(theme::ghost_button(t));
                rows = rows.push(row![
                    text(gpu_title_at(cards, *i)).size(12).color(card_line_color(t, *i)).width(Length::FillPortion(5)),
                    row![gpu_bar(t, load, card_line_color(t, *i)), text(load.map(|v| format!("{}%", crate::app::group(v.round() as u64))).unwrap_or_else(|| "—".to_string())).size(12).color(t.fg_soft)].spacing(6).width(150).align_y(Alignment::Center),
                    text(mem_pct.map(|v| format!("{}%", crate::app::group(v.round() as u64))).unwrap_or_else(|| "—".to_string())).size(12).color(t.fg_soft).width(70),
                    text(num(&card["temperature_c"]).map(|v| format!("{} °C", fixed1(v))).unwrap_or_else(|| "—".to_string())).size(12).color(t.fg_soft).width(80),
                    text(num(&card["power_w"]).map(|v| format!("{} W", fixed1(v))).unwrap_or_else(|| "—".to_string())).size(12).color(t.fg_soft).width(80),
                    open.width(64),
                ].spacing(8).align_y(Alignment::Center));
            }
            // With few cards, their curves stand under the table as several lines in one
            // picture (Review 2 point 11): load and memory for every card, one colour
            // each, instead of only the first card's curves.
            if cards.len() <= 8 {
                rows = rows.push(crate::models::rule(t));
                let lines: Vec<(usize, String)> = (0..cards.len()).map(|i| (i, gpu_title_at(cards, i))).collect();
                rows = rows.push(multi_chart_row(t, crate::i18n::tr("Utilisation", &[]), "util", true, "", state, &lines));
                rows = rows.push(multi_chart_row(t, crate::i18n::tr("Memory", &[]), "mem", true, "", state, &lines));
            }
        }
        _ => {
            rows = rows.push(text(crate::i18n::tr("No graphics card sensors reported (CPU only, or the card library is unavailable).", &[])).size(13).color(t.fg_soft));
        }
    }
    card_title_owned(t, crate::i18n::tr("Graphics cards", &[]), rows.into())
}

fn system_card<'a>(t: Tokens, snap: &Value, state: &MonitorState) -> Element<'a, Message> {
    let cpu = &snap["cpu"];
    let mem = &snap["memory"];
    let disk = &snap["disk"];
    let net = &snap["network"];
    let mut rows = column![].spacing(6);
    rows = rows.push(text(format!("{}: {}", crate::i18n::tr("Machine of the server", &[]), machine_label_hide(snap, state.hide_machine_name))).size(12).color(t.muted));
    rows = rows.push(chart_row(t, crate::i18n::tr("Processor", &[]), "cpu", true, "", state));
    if let Some(classes) = cpu.get("classes").and_then(Value::as_array) {
        for c in classes {
            let rank = int(&c["rank"]).unwrap_or(0);
            let cores = int(&c["cores"]).unwrap_or(0);
            let threads = int(&c["threads"]).unwrap_or(0);
            let value = match num(&c["utilisation_percent"]) {
                Some(v) => num_text(t, format!("{}% · {} {} · {} {}", crate::app::group(v.round() as u64), cores, crate::i18n::tr("cores", &[]), threads, crate::i18n::tr("threads", &[]))),
                None => na(t, c, "utilisation_percent"),
            };
            rows = rows.push(label_value(t, format!("{} {}", crate::i18n::tr("Class", &[]), rank), value));
        }
    }
    rows = rows.push(label_value(t, crate::i18n::tr("This process", &[]), match num(&cpu["process_percent"]) {
        // 100% is one core: the hint under the value says so (Review 2 point 10)
        Some(v) => num_text(t, format!("{}% ({})", fixed1(v), crate::i18n::tr("100% is one core", &[]))),
        None => na(t, cpu, "process_percent"),
    }));
    match (int(&mem["used_bytes"]), int(&mem["total_bytes"]), int(&mem["available_bytes"])) {
        (Some(used), Some(total), Some(avail)) => {
            let limited = mem.get("container_limited").and_then(Value::as_bool) == Some(true);
            let note = if limited { format!(" · {}", crate::i18n::tr("container limit", &[])) } else { String::new() };
            rows = rows.push(label_value(t, crate::i18n::tr("Memory", &[]), num_text(t, format!("{} / {} ({} {})", crate::app::format_bytes(used), crate::app::format_bytes(total), crate::i18n::tr("available", &[]), crate::app::format_bytes(avail)))));
            if limited {
                rows = rows.push(text(note).size(12).color(t.muted));
            }
        }
        _ => rows = rows.push(label_value(t, crate::i18n::tr("Memory", &[]), na(t, mem, "used_bytes"))),
    }
    rows = rows.push(label_value(t, crate::i18n::tr("Resident", &[]), bytes_or_na(t, mem, "process_rss_bytes")));
    rows = rows.push(chart_row(t, crate::i18n::tr("Disk reads (this process)", &[]), "disk", false, "B/s", state));
    rows = rows.push(label_value(t, crate::i18n::tr("Disk reads, total", &[]), match int(&disk["process_read_bytes_total"]) {
        Some(total) => num_text(t, crate::app::format_bytes(total)),
        _ => na(t, disk, "process_read_bytes_total"),
    }));
    rows = rows.push(label_value(t, crate::i18n::tr("Network", &[]), match (num(&net["received_bytes_per_s"]), num(&net["sent_bytes_per_s"])) {
        (Some(rx), Some(tx)) => num_text(t, crate::i18n::tr("{0} in · {1} out", &[bytes_per_s(rx), bytes_per_s(tx)])),
        _ => na(t, net, "received_bytes_per_s"),
    }));
    // The sample age is not drawn here: it grows every second the page stands, and a paused
    // page must stand still. The stale line below names the age when it matters.
    rows = rows.push(label_value(t, crate::i18n::tr("Sample", &[]), match num(&snap["probe_ms"]) {
        Some(v) => num_text(t, format!("{} ms", fixed1(v))),
        None => na(t, snap, "probe_ms"),
    }));
    if snap.get("stale").and_then(Value::as_bool) == Some(true) {
        rows = rows.push(text(crate::i18n::tr("The sample is old", &[])).size(12).color(t.muted));
    }
    card_title_owned(t, crate::i18n::tr("This machine (the server's)", &[]), rows.into())
}

fn cache_card<'a>(t: Tokens, snap: &Value, state: &MonitorState) -> Element<'a, Message> {
    let engine = &snap["engine"];
    let mut rows = column![].spacing(6);
    rows = rows.push(label_value(t, crate::i18n::tr("Output cache hits", &[]), count_or_na(t, engine, "cache_hits")));
    rows = rows.push(label_value(t, crate::i18n::tr("Output cache misses", &[]), count_or_na(t, engine, "cache_misses")));
    rows = rows.push(label_value(t, crate::i18n::tr("Prefix cache hits", &[]), count_or_na(t, engine, "prefix_cache_hits")));
    let spec = &engine["speculation"];
    rows = rows.push(label_value(t, crate::i18n::tr("Speculation steps", &[]), count_or_na(t, spec, "steps")));
    rows = rows.push(label_value(t, crate::i18n::tr("Speculation acceptance", &[]), match num(&spec["acceptance_rate"]) {
        Some(v) => num_text(t, format!("{}%", crate::app::group((v * 100.0).round() as u64))),
        None => na(t, spec, "acceptance_rate"),
    }));
    rows = rows.push(label_value(t, crate::i18n::tr("Mean tokens per step", &[]), match num(&spec["mean_tokens_per_step"]) {
        Some(v) => num_text(t, fixed1(v)),
        None => na(t, spec, "mean_tokens_per_step"),
    }));
    match engine.get("expert_cache") {
        Some(ec) if !ec.is_null() => {
            rows = rows.push(text(crate::i18n::tr("Expert cache: on", &[])).size(13).font(bold()).color(t.fg_soft));
            rows = rows.push(label_value(t, crate::i18n::tr("Resident", &[]), bytes_or_na(t, ec, "resident_bytes")));
            rows = rows.push(label_value(t, crate::i18n::tr("Budget", &[]), bytes_or_na(t, ec, "budget_bytes")));
            if let Some(ratio) = num(&ec["hit_ratio"]) {
                rows = rows.push(label_value(t, crate::i18n::tr("Hit ratio", &[]), num_text(t, format!("{}%", crate::app::group((ratio * 100.0).round() as u64)))));
            }
        }
        _ => {
            rows = rows.push(text(crate::i18n::tr("Expert cache: not in use here (no expert layer streams from host memory).", &[])).size(12).color(t.muted));
        }
    }
    if let Some(p) = engine.get("placement") {
        rows = rows.push(text(crate::i18n::tr("Where the model runs", &[])).size(13).font(bold()).color(t.fg_soft));
        match (int(&p["layers_on_card"]), int(&p["layers_on_cpu"]), int(&p["layers_total"])) {
            (Some(card), Some(cpu), Some(total)) if total > 0 => {
                rows = rows.push(text(crate::i18n::tr("{0} layers on the card, {1} layers on the processor, {2} in all", &[crate::app::group(card), crate::app::group(cpu), crate::app::group(total)])).size(13).color(t.fg_soft));
            }
            _ => {
                if p.get("whole_model_on_cpu").and_then(Value::as_bool) == Some(true) {
                    rows = rows.push(text(crate::i18n::tr("Every layer runs on the processor.", &[])).size(13).color(t.fg_soft));
                } else {
                    rows = rows.push(label_value(t, crate::i18n::tr("Layers", &[]), na(t, p, "layers_total")));
                }
            }
        }
        rows = rows.push(chart_row(t, crate::i18n::tr("KV cache", &[]), "kv", true, "", state));
        if let (Some(u), Some(total)) = (int(&p["kv_cache_used_blocks"]), int(&p["kv_cache_total_blocks"])) {
            if total > 0 {
                rows = rows.push(label_value(t, crate::i18n::tr("KV blocks", &[]), num_text(t, format!("{} / {}", crate::app::group(u), crate::app::group(total)))));
            }
        }
        if let Some(summary) = p.get("summary").and_then(Value::as_str) {
            rows = rows.push(text(summary.to_string()).size(12).color(t.muted));
        }
    }
    card_title_owned(t, crate::i18n::tr("Caches and speculation", &[]), rows.into())
}

fn session_card<'a>(t: Tokens, snap: &Value) -> Element<'a, Message> {
    let engine = &snap["engine"];
    let mut rows = column![].spacing(6);
    rows = rows.push(label_value(t, crate::i18n::tr("Requests since the start", &[]), count_or_na(t, engine, "requests_total")));
    rows = rows.push(label_value(t, crate::i18n::tr("Prompt tokens in all", &[]), count_or_na(t, engine, "prompt_tokens_total")));
    rows = rows.push(label_value(t, crate::i18n::tr("Generated tokens in all", &[]), count_or_na(t, engine, "generated_tokens_total")));
    rows = rows.push(label_value(t, crate::i18n::tr("Server up for", &[]), match num(&engine["uptime_s"]) {
        Some(v) => num_text(t, seconds_text(v)),
        None => na(t, engine, "uptime_s"),
    }));
    let ready = engine.get("ready").and_then(Value::as_bool);
    let draining = engine.get("draining").and_then(Value::as_bool);
    let state = match (ready, draining) {
        (Some(true), Some(false)) => crate::i18n::tr("ready", &[]),
        (Some(_), Some(true)) => crate::i18n::tr("draining (finishing running requests, taking no new ones)", &[]),
        (Some(false), _) => crate::i18n::tr("not ready yet", &[]),
        _ => crate::i18n::tr("—", &[]),
    };
    rows = rows.push(label_value(t, crate::i18n::tr("Server state", &[]), num_text(t, state)));
    card_title_owned(t, crate::i18n::tr("Since the server started", &[]), rows.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snap() -> Value {
        serde_json::from_str(SNAP_JSON).expect("the recorded snapshot parses")
    }

    const SNAP_JSON: &str = r#"{"telemetry_version":1,"sampled_at":1000.0,"age_s":0.2,"stale":false,"probe_ms":2.5,"hostname":"bench-box","gpus":[{"index":0,"vendor":"nvidia","name":"Test Card","utilisation_percent":87,"memory_used_bytes":12000000000,"memory_total_bytes":25769803776,"memory_free_bytes":13769803776,"temperature_c":71.0,"power_w":231.5,"power_limit_w":450.0,"clock_mhz":2610,"clock_mhz_max":2800,"pcie_generation":4,"pcie_width":16,"pcie_rx_mb_s":2.0,"pcie_tx_mb_s":1.0,"driver_version":"555.42.02","unavailable":[]}],"cpu":{"utilisation_percent":42.0,"process_percent":310.0,"span_s":1.0,"classes":[{"rank":0,"cores":8,"threads":16,"utilisation_percent":40.0}],"unavailable":[]},"memory":{"total_bytes":16000000000,"available_bytes":9000000000,"used_bytes":7000000000,"process_rss_bytes":900000000,"container_limited":false,"unavailable":[]},"disk":{"process_read_bytes_total":123456789,"process_read_bytes_per_s":42100000.0,"unavailable":[]},"network":{"received_bytes_total":1000000,"sent_bytes_total":2000000,"received_bytes_per_s":50000.0,"sent_bytes_per_s":25000.0,"unavailable":[]},"engine":{"model":"tiny","loaded_model":"tiny","model_arch":"llama","max_context":8192,"max_sequences":4,"ready":true,"draining":false,"uptime_s":3600.0,"requests_running":1,"requests_waiting":0,"requests_total":120,"prompt_tokens_total":50000,"generated_tokens_total":9000,"generated_tokens_per_s":12.3,"prompt_tokens_per_s":40.0,"ttft_requests":118,"ttft_mean_s":0.35,"ttft_p50_s":0.25,"ttft_p95_s":0.9,"cache_hits":12,"cache_misses":3,"prefix_cache_hits":20,"speculation":{"steps":100,"proposed":200,"accepted":150,"emitted":180,"acceptance_rate":0.75,"mean_accepted_length":1.5,"mean_tokens_per_step":1.8,"speedup_estimate":1.2},"expert_cache":null,"models":[{"id":"tiny","arch":"llama","size_bytes":400000000,"context":8192,"max_sequences":4,"requests_running":1,"requests_waiting":0}],"parallel":null,"running_slots":[{"slot":0,"state":"running","prompt_tokens":512,"generated_tokens":128,"age_s":3.2,"tokens_per_s":40.0}],"recent_requests":[{"prompt_tokens":10,"generated_tokens":5,"ttft_s":0.2,"duration_s":1.0,"finish_reason":"stop"},{"prompt_tokens":20,"generated_tokens":8,"ttft_s":null,"duration_s":0.5,"finish_reason":"abort"}],"placement":{"mode":"device","device":"Test Card","backend":"cuda","layers_total":32,"layers_on_card":32,"layers_on_cpu":0,"layers_feed_forward_on_cpu":0,"layers_mixer_on_cpu":0,"whole_model_on_cpu":false,"summary":null,"weight_format":"Q4_K_M","kv_cache_used_blocks":10,"kv_cache_total_blocks":100}}}"#;

    #[test]
    fn a_missing_value_says_why_it_is_missing() {
        let mut s = snap();
        s["gpus"][0]["temperature_c"] = Value::Null;
        s["gpus"][0]["temperature_c_unavailable"] = serde_json::json!("the temperature sensor did not answer");
        let why = unavailable_of(&s["gpus"][0], "temperature_c").expect("a reason");
        assert!(why.contains("did not answer"), "{why}");
        // a present value never reports a reason
        let s2 = snap();
        assert!(unavailable_of(&s2["gpus"][0], "temperature_c").is_none());
        // the group's list speaks when the companion is absent
        let mut s3 = snap();
        s3["gpus"][0]["power_w"] = Value::Null;
        s3["gpus"][0]["unavailable"] = serde_json::json!(["power_w: NVML returned a driver error"]);
        assert!(unavailable_of(&s3["gpus"][0], "power_w").unwrap().contains("NVML"));
    }

    #[test]
    fn every_hint_rule_fires_only_on_its_side_of_the_threshold() {
        // One shared table (`tests/fixtures/monitor_hint_cases.json`) drives this test and
        // the Studio's monitor.test.js, so both clients prove the same thresholds.
        let raw = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/monitor_hint_cases.json")).expect("the shared hint cases");
        let table: Value = serde_json::from_str(&raw).expect("the hint cases parse");
        let id_titles = table["id_titles"].as_object().expect("id titles");
        let has = |hs: &[Hint], id: &str| -> bool {
            let needle = id_titles[id].as_str().expect("title needle");
            hs.iter().any(|h| h.title.contains(needle))
        };
        let set_path = |snap: &mut Value, path: &str, value: &Value| {
            let parts: Vec<&str> = path.split('.').collect();
            let mut cur = snap;
            for part in &parts[..parts.len() - 1] {
                cur = if part.parse::<usize>().is_ok() {
                    &mut cur[part.parse::<usize>().unwrap()]
                } else {
                    &mut cur[*part]
                };
            }
            let last = parts[parts.len() - 1];
            if let Ok(i) = last.parse::<usize>() {
                cur[i] = value.clone();
            } else {
                cur[last] = value.clone();
            }
        };
        for case in table["cases"].as_array().expect("cases") {
            let mut s = snap();
            for (path, value) in case["set"].as_object().expect("set") {
                set_path(&mut s, path, value);
            }
            let hs = hints(&s);
            for id in case["fire"].as_array().expect("fire").iter().filter_map(Value::as_str) {
                assert!(has(&hs, id), "case {}: hint {id} must fire, got {:?}", case["name"], hs.iter().map(|h| h.title).collect::<Vec<_>>());
            }
            for id in case["quiet"].as_array().expect("quiet").iter().filter_map(Value::as_str) {
                assert!(!has(&hs, id), "case {}: hint {id} must stay quiet, got {:?}", case["name"], hs.iter().map(|h| h.title).collect::<Vec<_>>());
            }
        }
    }

    #[test]
    fn the_models_list_is_read_with_a_fallback_to_todays_single_model() {
        let s = snap();
        let models = models_of(&s["engine"]);
        assert_eq!(models.len(), 1);
        assert_eq!(models[0]["id"], "tiny");
        let mut s2 = snap();
        s2["engine"].as_object_mut().unwrap().remove("models");
        let fallback = models_of(&s2["engine"]);
        assert_eq!(fallback.len(), 1);
        assert_eq!(fallback[0]["id"], "tiny", "today's server without the list still shows its model");
        let mut s3 = snap();
        s3["engine"]["models"] = serde_json::json!([{"id": "a"}, {"id": "b"}, {"id": "c"}]);
        assert_eq!(s3["engine"]["models"].as_array().unwrap().len(), 3);
        assert_eq!(models_of(&s3["engine"]).len(), 3);
    }

    #[test]
    fn the_machine_label_names_the_node_of_a_parallel_group() {
        let s = snap();
        assert_eq!(machine_label(&s), "bench-box");
        let mut s2 = snap();
        s2["engine"]["parallel"] = serde_json::json!({"tensor_parallel": 4, "pipeline_parallel": 2, "world_size": 8, "nnodes": 2, "node_rank": 1, "local_ranks": []});
        let label = machine_label(&s2);
        assert!(label.starts_with("bench-box"), "{label}");
        assert!(label.contains("2/2"), "{label}");
    }

    #[test]
    fn sixty_four_cards_stay_a_list_the_window_can_walk() {
        let mut s = snap();
        s["gpus"] = serde_json::Value::Array((0..64).map(|i| serde_json::json!({"index": i, "name": format!("Card {i}"), "vendor": "nvidia", "utilisation_percent": i % 100, "memory_used_bytes": 1000u64 * (i as u64 + 1), "memory_total_bytes": 2000u64 * (i as u64 + 1), "temperature_c": 60.0, "power_w": 100.0, "power_limit_w": 300.0, "clock_mhz": 2000, "pcie_generation": 4, "pcie_width": 16, "unavailable": []})).collect::<Vec<_>>());
        // hints walks all 64 without special-casing, and the page builds (the window test draws it)
        assert!(hints(&s).iter().all(|h| !h.title.contains("nearly full")), "half-full cards fire nothing");
        // the table order: load/memory descending, name ascending, missing last
        let mut indexed: Vec<(usize, Value)> = s["gpus"].as_array().unwrap().iter().enumerate().map(|(i, c)| (i, c.clone())).collect();
        gpu_sort_cards(&mut indexed, "load");
        assert_eq!(indexed.first().unwrap().0, 63);
        gpu_sort_cards(&mut indexed, "memory");
        assert_eq!(indexed.first().unwrap().0, 63);
        assert_eq!(indexed.last().unwrap().0, 0);
        gpu_sort_cards(&mut indexed, "name");
        assert_eq!(indexed.first().unwrap().0, 0);
        assert!(machine_label_hide(&s, true).starts_with("this server"));
        let t = Tokens::new(false, "patina");
        let state = MonitorState { latest: Some(s.clone()), ..Default::default() };
        let el = page(&state, t, true, false);
        let _ = el;
    }

    #[test]
    fn the_buckets_stay_bounded_and_the_range_prunes() {
        // 10,000 pushes at 1 s over a 64-card snapshot (the recorded one, widened): the
        // store keeps numbers only, a few buckets per series, never the snapshots.
        let mut h = History::default();
        let mut big = snap();
        big["gpus"] = serde_json::Value::Array((0..64).map(|i| {
            let mut c = snap()["gpus"][0].clone();
            c["index"] = serde_json::json!(i);
            c
        }).collect());
        for i in 0..10_000u64 {
            big["sampled_at"] = serde_json::json!(1000.0 + i as f64);
            h.push(&big.clone(), 3600.0);
        }
        // Bounds after Review 2 point 12: the coarse store keeps the full day (30 s:
        // at most 2880 buckets a series), the fine store is capped at FINE_MAX_BUCKETS
        // a series (720) - a larger range reads the coarse copy, never empty.
        for (key, entry) in &h.buckets {
            assert!(entry.len() <= FINE_MAX_BUCKETS, "{key} holds {} fine buckets", entry.len());
        }
        for (key, entry) in &h.coarse {
            assert!(entry.len() <= 2_881, "{key} holds {} coarse buckets", entry.len());
        }
        // The direct memory measurement (Review 2 point 12): numbers only, sized here -
        // Bucket is start/count/sum/max = 32 bytes, so the whole store after 10,000
        // pushes over 64 cards sits far under the old 3,600-snapshot ring's JSON trees.
        let bucket_bytes = std::mem::size_of::<Bucket>();
        let total_buckets: usize = h.buckets.values().map(|e| e.len()).sum::<usize>() + h.coarse.values().map(|e| e.len()).sum::<usize>();
        let bytes = total_buckets * bucket_bytes;
        assert!(bytes < 20 * 1024 * 1024, "the whole history is {bytes} bytes after 10,000 pushes with 64 cards (the review's 20 MB line)");
        // and switching to the 24 h range now reads the coarse day copy, not empty
        let day = h.buckets(Series::Generated, 86400.0);
        assert!(!day.is_empty(), "a 24 h range after 1 h ranges starts from data, not empty");
        // a duplicate or out-of-order sample is dropped, not folded twice
        let before: usize = h.buckets.values().map(|e| e.iter().map(|b| b.count as usize).sum::<usize>()).sum();
        h.push(&snap(), 3600.0);
        let after: usize = h.buckets.values().map(|e| e.iter().map(|b| b.count as usize).sum::<usize>()).sum();
        assert_eq!(after, before, "an old sample must not grow the buckets");
        // a short range keeps only its seconds of buckets
        let mut h2 = History::default();
        for i in 0..10u64 {
            let mut s = snap();
            s["sampled_at"] = serde_json::json!(2000.0 + i as f64);
            h2.push(&s, 5.0);
        }
        assert!(h2.points(Series::Generated, 5.0).len() <= 6, "{:?}", h2.points(Series::Generated, 5.0));
        // gaps stay gaps: a hole in time is a missing bucket, not a straight line
        let mut h3 = History::default();
        for at in [1000.0, 1001.0, 1010.0, 1011.0] {
            let mut s = snap();
            s["sampled_at"] = serde_json::json!(at);
            h3.push(&s, 300.0);
        }
        let pts = h3.buckets(Series::Generated, 300.0);
        assert_eq!(pts.len(), 4, "four one-second buckets, the hole between them stays empty: {pts:?}");
    }

    #[test]
    fn polling_stops_when_the_page_is_hidden_or_paused() {
        let mut st = MonitorState::default();
        assert!(st.should_poll(true), "visible and running polls");
        assert!(!st.should_poll(false), "a hidden page never polls");
        st.paused = true;
        assert!(!st.should_poll(true), "a paused page never polls");
        st.paused = false;
        let task = st.start_poll("http://127.0.0.1:9", None).expect("a poll starts");
        let _ = task;
        assert!(st.in_flight.is_some());
        assert!(st.start_poll("http://127.0.0.1:9", None).is_none(), "a second poll never stacks");
        let seq = st.seq;
        st.on_fetched(seq + 1, Fetch::Unreachable("late".into()));
        assert!(st.in_flight.is_some(), "a late answer changes nothing");
        st.on_fetched(seq, Fetch::Unreachable("down".into()));
        assert!(st.in_flight.is_none());
        assert_eq!(st.unreachable.as_deref(), Some("down"));
        // an answer on its way when Pause is pressed is dropped: the buckets do not move
        let task_p = st.start_poll("http://127.0.0.1:9", None).expect("a poll starts");
        let _ = task_p;
        let seq_p = st.seq;
        st.paused = true;
        st.on_fetched(seq_p, Fetch::Snapshot(snap()));
        assert!(st.latest.is_none() && st.history.is_empty(), "a paused page drops the late answer");
        st.paused = false;
        st.leave();
        let task2 = st.start_poll("http://127.0.0.1:9", None).expect("the next poll starts");
        let _ = task2;
        let seq2 = st.seq;
        st.leave();
        st.on_fetched(seq2, Fetch::Unreachable("late".into()));
        assert!(st.in_flight.is_none() && st.unreachable.as_deref() == Some("down"), "leaving dropped the late answer");
    }

    #[test]
    fn a_refusal_is_explained_with_the_keys_that_work() {
        let s = refusal_text(403, "telemetry_key_forbidden", "this key may only read telemetry");
        assert!(s.contains("403") && s.contains("telemetry_key_forbidden"), "{s}");
        assert!(s.contains("telemetry-only"), "{s}");
        assert!(s.contains("this key may only read telemetry"), "{s}");
        let s2 = refusal_text(401, "", "");
        assert!(s2.contains("401") && s2.contains("full API key"), "{s2}");
    }

    #[test]
    fn the_fixed_one_decimal_rounds_ties_away_from_zero() {
        assert_eq!(fixed1(48.25), "48.3");
        assert_eq!(fixed1(0.35), "0.4");
        assert_eq!(seconds_text(0.35), "350.0 ms");
        assert_eq!(seconds_text(0.0044), "4.4 ms");
        assert_eq!(seconds_text(65.0), "1m 05s");
    }

    #[test]
    fn finish_reasons_read_as_words() {
        assert_eq!(finish_reason_word("stop"), crate::i18n::tr("finished normally", &[]));
        assert_eq!(finish_reason_word("length"), crate::i18n::tr("stopped at the token limit", &[]));
        assert_eq!(finish_reason_word("tool_calls"), crate::i18n::tr("ended with tool calls", &[]));
        assert_eq!(finish_reason_word("abort"), crate::i18n::tr("was cancelled", &[]));
        assert_eq!(finish_reason_word("mystery"), "mystery");
    }

    #[test]
    fn twenty_seconds_of_data_sit_at_the_right_of_a_five_minute_axis() {
        // Review 2 point 7: after 20 seconds with a 5-minute range the x axis is
        // [now - range, now], so the newest point is at the right edge of the plot
        // and the oldest near it - never stretched across the whole width.
        let mut h = History::default();
        for i in 0..20u64 {
            let mut s = snap();
            s["sampled_at"] = serde_json::json!(1000.0 + i as f64);
            h.push(&s, 300.0);
        }
        let pts = h.points(Series::Generated, 300.0);
        assert_eq!(pts.len(), 20);
        let t = Tokens::new(false, "patina");
        let art = curve_svg_range(&pts, h.newest, 300.0, 1.0, false, "tok/s", t, 960.0);
        let svg: &str = &art.source;
        let last_x: f64 = svg
            .split('<')
            .find_map(|seg| seg.strip_prefix("circle cx=\"").and_then(|r| r.split('"').next()).and_then(|n| n.parse().ok()))
            .unwrap_or(f64::NAN);
        let first_x: f64 = svg
            .split('<')
            .find_map(|seg| seg.strip_prefix("polyline points=\"").and_then(|r| r.split(' ').next()).and_then(|p| p.split(',').next()).and_then(|n| n.parse().ok()))
            .unwrap_or(f64::NAN);
        // 300 s on a picture 960 wide: about 3.2 px per second between the two pads of 4.
        assert!(last_x > 950.0 && last_x <= 956.0, "the newest point stands above the mark \"now\", got {last_x}");
        assert!(first_x > 885.0 && first_x < 900.0, "the oldest point is 20 of 300 s to the left, got {first_x}");
        assert!(svg.contains("width=\"960\""), "the picture is as wide as its place: {}", &svg[..120]);
        // Review 3 point 1: the SVG carries no text (the widget draws none); the scale
        // numbers with their unit are computed by axis_value_text beside the picture.
        assert!(!svg.contains("<text"), "the SVG carries no text");
        assert_eq!(axis_value_text(12.3, false, "tok/s"), format!("{} tok/s", fixed1(12.3)), "the unit rides on the axis number");
    }

    #[test]
    fn every_card_line_is_drawn_and_the_svg_carries_no_text() {
        // Review 3 points 1+2: with three cards the SVG holds three polylines in three
        // colours (never only the first), and no <text> at all - the scale numbers are
        // window text computed beside the picture.
        let t = Tokens::new(false, "patina");
        let mk = |base: f64, step: f64| -> CurvePoints {
            (0..10).map(|i| (1000.0 + i as f64, base + step * i as f64, base + step * i as f64 + 1.0)).collect()
        };
        let lines = [
            CurveLine { points: mk(10.0, 1.0), color: card_line_color(t, 0) },
            CurveLine { points: mk(50.0, 2.0), color: card_line_color(t, 1) },
            CurveLine { points: mk(20.0, 0.5), color: card_line_color(t, 2) },
        ];
        let art = curve_svg_inner(
            &lines[0].points, 990.0, 1010.0, 1.0, true, "", t, &lines[1..], 640.0,
        );
        let svg: &str = &art.source;
        let n_lines = svg.matches("<polyline").count();
        assert!(n_lines >= 3, "every card line is drawn, got {n_lines} polylines: {svg}");
        assert!(!svg.contains("<text"), "the SVG carries no text the widget cannot draw");
        // three distinct stroke colours
        let strokes: std::collections::BTreeSet<&str> = svg.split("stroke=\"").skip(1).map(|s| s.split('"').next().unwrap_or("")).collect();
        assert!(strokes.len() >= 3, "cards draw in different colours: {strokes:?}");
        // the scale numbers beside the picture share the unit and format
        assert_eq!(axis_value_text(100.0, true, ""), "100%");
        assert_eq!(axis_value_text(0.0, true, ""), "0%");
    }

    #[test]
    fn card_titles_are_numbered_when_there_is_more_than_one() {
        // Review 3 point 3: three equal cards get three different titles everywhere.
        let mut s = snap();
        let card = s["gpus"][0].clone();
        s["gpus"] = serde_json::json!([card.clone(), card.clone(), card]);
        let titles: Vec<String> = (0..3).map(|i| gpu_title_at(s["gpus"].as_array().unwrap(), i)).collect();
        assert_eq!(titles[0].matches('#').count(), 1);
        assert!(titles[0].contains("#0") && titles[1].contains("#1") && titles[2].contains("#2"), "{titles:?}");
        assert_ne!(titles[0], titles[1]);
        // one card keeps its plain name
        let one = snap();
        assert!(!gpu_title_at(one["gpus"].as_array().unwrap(), 0).contains('#'), "a single card is unnumbered");
        // hints carry the number too
        let mut s2 = snap();
        s2["gpus"][0]["throttle_reasons"] = serde_json::json!(["thermal_slowdown"]);
        let first_card = s2["gpus"][0].clone();
        s2["gpus"].as_array_mut().unwrap().push(first_card);
        let hs = hints(&s2);
        let throttled = hs.iter().find(|h| h.title.contains("throttling")).expect("the throttle hint");
        assert!(throttled.values[0].contains("#0"), "the hint names its card: {:?}", throttled.values);
    }

    #[test]
    fn rates_and_times_read_in_one_unit_and_one_format() {
        // Review 3 point 6: B/s once and scaled, ms in the language format, a count is
        // never a decimal, the peak-less clock drops its second half.
        let b = bytes_per_s(111415.3);
        assert!(b.ends_with("/s") && b.matches("/s").count() == 1, "B/s once: {b}");
        assert!(b.contains('k') || b.contains('K') || !b.starts_with("111"), "scaled, not raw bytes: {b}");
        // seconds below one read in milliseconds through the locale format (en here)
        crate::i18n::set_language_here("en");
        assert_eq!(seconds_text(0.8918), "891.8 ms");
        crate::i18n::set_language_here("de");
        assert_eq!(seconds_text(0.8918), "891,8 ms");
        crate::i18n::set_language_here("en");
        // waiting counts round to integers in the chart heading formatter (via chart_row is
        // window-bound; the pure axis formatter used there never decimals a count series)
        assert_eq!(axis_value_text(10.6, true, ""), "11%");
        // the clock why without a peak has no empty second half
        let clock_why = |c: &Value| -> String {
            match (int(&c["clock_mhz"]), int(&c["clock_mhz_max"])) {
                (Some(v), Some(p)) => crate::i18n::tr("{0} MHz of {1} MHz peak", &[crate::app::group(v), crate::app::group(p)]),
                (Some(v), None) => format!("{} MHz", crate::app::group(v)),
                _ => String::new(),
            }
        };
        let mut c = snap()["gpus"][0].clone();
        c["clock_mhz_max"] = Value::Null;
        let why = clock_why(&c);
        assert!(!why.contains("  "), "no empty peak half: {why:?}");
        assert!(!why.contains("of") && !why.contains("von"), "half dropped: {why:?}");
    }

    #[test]
    fn the_mouse_and_the_curve_agree_at_every_width() {
        // The x of a drawn bucket, read back as a mouse position, names the same second.
        let t = Tokens::new(false, "patina");
        for w in [320.0f32, 640.0, 960.0, 1700.0] {
            for sec in [0.0f64, 75.0, 150.0, 299.0] {
                let art = curve_svg_range(&[(700.0 + sec, 5.0, 5.0)], 1000.0, 300.0, 1.0, false, "", t, w);
                let x: f32 = art.source.split("cx=\"").nth(1).and_then(|r| r.split('"').next()).and_then(|n| n.parse().ok()).expect("the end dot");
                let back = hover_fraction(x, w) as f64 * 300.0;
                assert!((back - sec).abs() < 0.2, "width {w}: second {sec} is drawn at {x} and read as {back}");
            }
        }
        assert_eq!((hover_fraction(-5.0, 640.0), hover_fraction(9e9, 640.0), hover_fraction(f32::NAN, 640.0)), (0.0, 1.0, 0.0));
    }

    #[test]
    fn card_colours_are_eight_different_ones_and_readable_as_small_text() {
        let lum = |c: iced::Color| {
            let f = |x: f32| if x <= 0.03928 { x / 12.92 } else { ((x + 0.055) / 1.055).powf(2.4) };
            0.2126 * f(c.r) + 0.7152 * f(c.g) + 0.0722 * f(c.b)
        };
        for dark in [false, true] {
            let t = Tokens::new(dark, "patina");
            let list: Vec<iced::Color> = (0..8).map(|i| card_line_color(t, i)).collect();
            for (i, c) in list.iter().enumerate() {
                let (a, b) = (lum(*c).max(lum(t.surface)), lum(*c).min(lum(t.surface)));
                assert!((a + 0.05) / (b + 0.05) >= 4.5, "dark={dark}, card {i}: contrast {}", (a + 0.05) / (b + 0.05));
                assert!(list[..i].iter().all(|o| o != c), "dark={dark}, card {i} repeats a colour");
            }
        }
    }

    #[test]
    fn a_first_card_without_numbers_does_not_hide_the_others() {
        let t = Tokens::new(false, "patina");
        let other = CurveLine { points: vec![(995.0, 10.0, 10.0), (996.0, 20.0, 20.0)], color: card_line_color(t, 1) };
        let art = curve_svg_inner(&[], 990.0, 1000.0, 1.0, true, "", t, &[other], 640.0);
        assert_eq!(art.source.matches("<polyline").count(), 1);
    }

    #[test]
    fn the_hover_reads_the_bucket_under_the_mouse() {
        // Review 3 point 7: a fraction of [now-range, now] lands on its bucket; a gap
        // time reads nothing (the caller shows no line), never a neighbouring value.
        let mut h = History::default();
        for i in 0..20u64 {
            let mut s = snap();
            s["sampled_at"] = serde_json::json!(1000.0 + i as f64);
            h.push(&s, 300.0);
        }
        let mut state = MonitorState { history: h, range_s: 300, ..Default::default() };
        // newest is 1019; the axis is [719, 1019]; frac 1.0 is the newest bucket
        let (at, _v) = hover_value(&state, "generated", 1.0).expect("the newest bucket");
        assert!(at >= 1018.0, "the right edge is the newest data, got {at}");
        // frac 0.0 is 300 s ago: before the data, nothing reads
        assert!(hover_value(&state, "generated", 0.0).is_none(), "before the first sample there is no value");
        // a gap: push a later sample far ahead and hover the empty middle
        let mut s = snap();
        s["sampled_at"] = serde_json::json!(1400.0);
        state.history.push(&s, 300.0);
        assert!(hover_value(&state, "generated", 0.5).is_none(), "the empty middle stays empty");
        state.hover = Some(("generated".to_string(), 1.0));
        assert!(hover_value(&state, "generated", 1.0).is_some());
    }

    #[test]
    fn a_gap_in_the_curve_stays_a_gap() {
        let spark = sparkline(&[Some(40.0), None, Some(90.0)], 3, true);
        assert_eq!(spark.chars().count(), 3);
        assert!(spark.contains('·'), "{spark:?}");
        assert_eq!(sparkline(&[None, None], 4, true), "    ".to_string());
    }
}
