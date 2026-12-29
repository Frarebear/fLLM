//! Row 47's other half: on the first start the app looks at the graphics card
//! (`gpudetect`), shows the engine build that fits with its size and reason,
//! and downloads it with progress and resume. The running engine is replaced
//! only after the new one has started once on a side port and answered
//! `/health`; until then the previous engine stays. The swap goes through
//! the journal of `selfupdate` (the same `&lt;file&gt;.fllm-old` + journal rule),
//! so an interruption at any step leaves the engine that was there.
//!
//! The engine lives in its own folder (`engine/&lt;variant&gt;` in the app's data
//! folder) and is found there before the binary beside the app
//! (`sidecar::locate`): a Cuda or Amd engine can then be fetched at first
//! start without touching the read-only install folder of a packaged app,
//! and the bundle file `variant.txt` beside the app keeps deciding what an
//! *update of the app itself* fetches (that rule is unchanged). What is
//! written here is only `fllm-rs` of the bundle; the app files of a bundle
//! are never taken from an engine download.
//!
//! Interruptions: the download keeps its part file (`&lt;name&gt;.part` plus a
//! `.meta` sidecar with the plan and the checksum) in the stage folder, so a
//! closed app or a pause resumes with a `Range` request, and a server that
//! ignores `Range` restarts the file from zero. A pause and a cancel are a
//! flag on the run. The probe start, the swap and the journal recovery are
//! steps with tests that crash between each one.

use crate::gpudetect::{self, Decision, Machine};
use crate::selfupdate::{self, Phase, Plan};
use crate::updates::Release;
use futures::StreamExt;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

/// The journal of an engine swap: `engine-pending.json` in the engine
/// folder. It is the `selfupdate` journal (`update-pending.json`) with its
/// own name, so an app update and an engine swap never share one file; the
/// states are the same words (`installing`, `installed`, `keeping`,
/// `rolling-back`) and the recovery rule is the same.
pub const ENGINE_PENDING: &str = "engine-pending.json";
/// The marker an older start wrote when it first saw a pending engine swap.
/// A start alone never confirms a swap now: the marker is only cleared with
/// the journal, so journals and markers written on disk are still read.
const ENGINE_SEEN: &str = "engine-seen";
/// The journal state while the previous engine files are deleted.
const KEEPING: &str = "keeping";
/// The folder of the downloaded engines in the app data folder.
pub const ENGINE_DIR_NAME: &str = "engine";
/// The part file of a download that is not finished.
const PART_SUFFIX: &str = ".part";
/// The sidecar of a part file: the plan and the checksum it belongs to.
const PART_META_SUFFIX: &str = ".meta.json";

/// The folder that holds the downloaded engines: `&lt;data&gt;/engine`, beside the
/// `update` folder the self-update uses.
pub fn engine_root(data_file: &Path) -> PathBuf {
    data_file.with_file_name(ENGINE_DIR_NAME)
}

/// The folder of one downloaded engine build.
pub fn variant_dir(root: &Path, variant: selfupdate::Variant) -> PathBuf {
    root.join(variant.label().to_ascii_lowercase().replace(" (hip)", ""))
}

/// The engine binary inside a downloaded engine folder.
pub fn engine_binary(dir: &Path) -> PathBuf {
    dir.join(if cfg!(windows) { "fllm-rs.exe" } else { "fllm-rs" })
}

/// The version rule: a stored engine has the version of the app. A stored
/// engine of another version is not used (the engine beside the app runs,
/// and the offer fetches the matching one); among same-version engines the
/// build that fits this machine wins, never the highest version.
pub fn stored_engine_for(root: &Path, os: &str, arch: &str, app_version: &str, machine: &Machine) -> Option<(selfupdate::Variant, PathBuf)> {
    let want = crate::updates::parse_version(app_version)?;
    let decision = gpudetect::decide(machine);
    // the fitting build first, then any other same-version build (it starts,
    // even if it is not the best for this card)
    let mut order: Vec<selfupdate::Variant> = vec![decision.recommended];
    for v in [selfupdate::Variant::Cuda, selfupdate::Variant::Amd, selfupdate::Variant::Base] {
        if v != decision.recommended {
            order.push(v);
        }
    }
    for variant in order {
        if selfupdate::asset_name(os, arch, variant).is_none() {
            continue;
        }
        let dir = variant_dir(root, variant);
        let bin = engine_binary(&dir);
        if !bin.is_file() {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(dir.join("version.txt")) else { continue };
        if crate::updates::parse_version(text.trim()) == Some(want) {
            return Some((variant, bin));
        }
    }
    None
}

/// The downloaded engine `sidecar::locate` prefers, without a machine view
/// (the fitting build is then the standard one, then CUDA, then AMD).
pub fn stored_engine(root: &Path, os: &str, arch: &str) -> Option<(selfupdate::Variant, PathBuf)> {
    let machine = Machine { cards: Vec::new(), os: os.to_string(), arch: arch.to_string(), gui: false };
    stored_engine_for(root, os, arch, env!("CARGO_PKG_VERSION"), &machine)
}

/// Whether a downloaded engine of `variant` and exactly `version` is whole.
pub fn has_stored_version(root: &Path, variant: selfupdate::Variant, version: &str) -> bool {
    let dir = variant_dir(root, variant);
    let Ok(text) = std::fs::read_to_string(dir.join("version.txt")) else { return false };
    crate::updates::parse_version(text.trim()) == crate::updates::parse_version(version) && engine_binary(&dir).is_file()
}

/// Whether a downloaded engine of `variant` is whole for this system.
pub fn has_stored(root: &Path, variant: selfupdate::Variant) -> bool {
    engine_binary(&variant_dir(root, variant)).is_file() && variant_dir(root, variant).join("version.txt").is_file()
}

/// The marker that the user said *do not ask again* for the engine offer of
/// this app version (`engine-offer-snoozed-<version>` in the data folder):
/// the offer opens once per change of build in use, not on every start.
pub fn offer_snoozed(data_file: &Path, version: &str) -> bool {
    data_file.with_file_name(format!("engine-offer-snoozed-{version}")).is_file()
}

/// Marks the offer as snoozed for this app version.
pub fn snooze_offer(data_file: &Path, version: &str) {
    let _ = std::fs::write(data_file.with_file_name(format!("engine-offer-snoozed-{version}")), b"");
}

/// After an interrupted engine swap: a journal in `installing` (or
/// `rolling-back`) puts the previous engine back; one in `keeping` goes on
/// deleting; one in `installed` waits until the engine that was swapped in
/// answers (the app commits it then) or the user decides on the page. A
/// start alone never confirms and never deletes the previous engine.
pub fn recover_engine(root: &Path, variant: selfupdate::Variant) -> Result<Option<EnginePending>, String> {
    let dir = variant_dir(root, variant);
    match engine_pending(&dir) {
        Some(p) if p.state == "installing" || p.state == "rolling-back" => {
            rollback_engine(&dir, &p)?;
            Ok(None)
        }
        Some(p) if p.state == KEEPING => {
            commit_engine(&dir)?;
            Ok(None)
        }
        Some(p) => {
            if !engine_binary(&dir).is_file() && p.exe_existed {
                rollback_engine(&dir, &p)?;
                return Ok(None);
            }
            Ok(Some(p))
        }
        None => Ok(None),
    }
}

/// One journalled engine swap: what rolled back, to what.
#[derive(Debug, Clone, PartialEq)]
pub struct EnginePending {
    pub from_version: String,
    pub to_version: String,
    pub variant: selfupdate::Variant,
    /// The engine existed before the swap (false: first download).
    pub exe_existed: bool,
    /// Files the swap only added (relative paths).
    pub added: Vec<String>,
    /// Files that had a previous copy.
    pub replaced: Vec<String>,
    /// `installing`, `installed`, `rolling-back`, `keeping`.
    pub state: String,
}

/// The journalled engine swap in `dir`, if any (read at start and after an install).
pub fn engine_pending(dir: &Path) -> Option<EnginePending> {
    let text = std::fs::read_to_string(dir.join(ENGINE_PENDING)).ok()?;
    let v: serde_json::Value = serde_json::from_str(&text).ok()?;
    let list = |key: &str| -> Vec<String> {
        v.get(key).and_then(serde_json::Value::as_array).map_or_else(Vec::new, |a| a.iter().filter_map(serde_json::Value::as_str).map(str::to_owned).collect())
    };
    Some(EnginePending {
        from_version: v.get("from_version")?.as_str()?.to_owned(),
        to_version: v.get("to_version")?.as_str()?.to_owned(),
        variant: selfupdate::Variant::from_marker(v.get("variant")?.as_str()?)?,
        exe_existed: v.get("exe_existed")?.as_bool()?,
        added: list("added"),
        replaced: list("replaced"),
        state: v.get("state").and_then(serde_json::Value::as_str).unwrap_or("installed").to_owned(),
    })
}

fn write_engine_pending(dir: &Path, p: &EnginePending) -> Result<(), String> {
    let text = serde_json::json!({
        "from_version": p.from_version,
        "to_version": p.to_version,
        "variant": p.variant.label(),
        "exe_existed": p.exe_existed,
        "added": p.added,
        "replaced": p.replaced,
        "state": p.state,
    })
    .to_string();
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let tmp = dir.join(format!("{ENGINE_PENDING}.tmp"));
    std::fs::write(&tmp, text).map_err(|e| e.to_string())?;
    sync_file(&tmp)?;
    std::fs::rename(&tmp, dir.join(ENGINE_PENDING)).map_err(|e| e.to_string())?;
    #[cfg(unix)]
    {
        let _ = std::fs::File::open(dir).and_then(|d| d.sync_all());
    }
    crash_step();
    Ok(())
}

fn remove_engine_pending(dir: &Path) {
    let _ = std::fs::remove_file(dir.join(ENGINE_PENDING));
    let _ = std::fs::remove_file(dir.join(format!("{ENGINE_PENDING}.tmp")));
    let _ = std::fs::remove_file(dir.join(ENGINE_SEEN));
}

/// Keeps a swapped engine: the previous files go. The journal says
/// `keeping` before the first previous file goes.
pub fn commit_engine(dir: &Path) -> Result<(), String> {
    if let Some(mut p) = engine_pending(dir).filter(|p| p.state != KEEPING) {
        p.state = KEEPING.into();
        write_engine_pending(dir, &p).map_err(|e| crate::i18n::tr("The previous engine was not deleted: the journal could not be written ({0}).", &[e]))?;
    }
    delete_old(dir);
    remove_engine_pending(dir);
    Ok(())
}

/// Puts the previous engine back, byte for byte.
pub fn rollback_engine(dir: &Path, pending: &EnginePending) -> Result<(), String> {
    if pending.state == KEEPING {
        return Err(crate::i18n::tr("The previous engine is already being deleted, so it cannot be put back.", &[]));
    }
    if pending.state == "installed" {
        let mut stamped = pending.clone();
        stamped.state = "rolling-back".into();
        write_engine_pending(dir, &stamped).map_err(|e| crate::i18n::tr("Nothing was changed: the journal could not be written ({0}).", &[e]))?;
    }
    for rel in &pending.added {
        let target = dir.join(rel);
        if target.is_file() {
            let _ = std::fs::remove_file(&target);
            crash_step();
        }
    }
    for rel in &pending.replaced {
        let target = dir.join(rel);
        let old = PathBuf::from(format!("{}{}", target.display(), selfupdate::OLD));
        if !old.is_file() {
            continue;
        }
        let aside = PathBuf::from(format!("{}{}.new", target.display(), selfupdate::OLD));
        let _ = std::fs::remove_file(&aside);
        if target.exists() {
            std::fs::rename(&target, &aside).map_err(|e| crate::i18n::tr("{0} could not be moved aside: {1}", &[rel.to_string(), e.to_string()]))?;
            crash_step();
            if let Err(e) = std::fs::rename(&old, &target) {
                let _ = std::fs::rename(&aside, &target);
                return Err(crate::i18n::tr("{0} could not be put back: {1}", &[rel.to_string(), e.to_string()]));
            }
            let _ = std::fs::remove_file(&aside);
        } else {
            std::fs::rename(&old, &target).map_err(|e| crate::i18n::tr("{0} could not be put back: {1}", &[rel.to_string(), e.to_string()]))?;
        }
        crash_step();
    }
    remove_engine_pending(dir);
    Ok(())
}

fn delete_old(dir: &Path) {
    fn walk(dir: &Path, depth: u32) {
        let Ok(entries) = std::fs::read_dir(dir) else { return };
        for e in entries.flatten() {
            let p = e.path();
            let is_old = p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.ends_with(selfupdate::OLD));
            if p.is_dir() && !is_old && depth < 4 {
                walk(&p, depth + 1);
            } else if is_old {
                let _ = if p.is_dir() { std::fs::remove_dir_all(&p) } else { std::fs::remove_file(&p) };
                crash_step();
            }
        }
    }
    walk(dir, 0);
}

fn sync_file(path: &Path) -> Result<(), String> {
    #[cfg(windows)]
    let file = match std::fs::metadata(path) {
        Ok(m) if m.permissions().readonly() => return Ok(()),
        _ => std::fs::OpenOptions::new().append(true).open(path),
    };
    #[cfg(not(windows))]
    let file = std::fs::File::open(path);
    file.map_err(|e| e.to_string())?.sync_all().map_err(|e| e.to_string())
}

/// Marks one filesystem step of the swap. In tests a chosen step panics, so
/// a test sees the folder as a power loss would leave it (the `selfupdate`
/// rule, a thread-local counter so the tests run side by side).
#[cfg(not(test))]
fn crash_step() {}

#[cfg(test)]
thread_local! {
    static STEP_COUNT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static CRASH_AT: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) };
}

#[cfg(test)]
fn crash_step() {
    let n = STEP_COUNT.get() + 1;
    STEP_COUNT.set(n);
    if n == CRASH_AT.get() {
        panic!("power loss at step {n}");
    }
}

/// Puts the staged engine files (`fllm-rs` and its siblings of the bundle)
/// over the stored ones, journal first. `stage` is a folder with
/// `.complete` whose files replace the same relative paths in `dir`; the
/// app binary of a bundle is never copied (a bundle that holds the app too
/// is an update, not an engine). Returns the number of files put in place.
pub fn apply_engine(stage: &Path, dir: &Path, variant: selfupdate::Variant, from_version: &str, to_version: &str) -> Result<usize, String> {
    let exe = if cfg!(windows) { "fllm-rs.exe" } else { "fllm-rs" };
    if !stage.join(".complete").is_file() {
        return Err(crate::i18n::tr("The new engine is not whole (it was not unpacked to the end).", &[]));
    }
    if !stage.join(exe).is_file() {
        return Err(crate::i18n::tr("The new engine has no {0}.", &[exe.to_string()]));
    }
    std::fs::create_dir_all(dir).map_err(|e| crate::i18n::tr("The engine folder could not be made ({0}): {1}", &[dir.display().to_string(), e.to_string()]))?;
    // version.txt is part of the exchange (written into the stage copy here,
    // journalled with the other files, restored by a rollback like them)
    let stage_version = stage.join("version.txt");
    if stage_version.is_file() {
        let _ = std::fs::remove_file(&stage_version);
    }
    std::fs::write(&stage_version, format!("{to_version}\n")).map_err(|e| crate::i18n::tr("The engine version could not be written: {0}", &[e.to_string()]))?;
    if engine_pending(dir).is_some() {
        commit_engine(dir)?;
    }
    // the files of the stage, the exe last (the file that must start)
    let mut files: Vec<PathBuf> = Vec::new();
    collect_files(stage, stage, &mut files)?;
    files.retain(|f| f.file_name().and_then(|n| n.to_str()) != Some("fllm-app") && f.file_name().and_then(|n| n.to_str()) != Some("fllm-app.exe"));
    files.sort();
    files.retain(|f| f.as_os_str() != exe);
    if stage.join(exe).is_file() {
        files.push(PathBuf::from(exe));
    }
    let exe_existed = dir.join(exe).is_file();
    let total: u64 = files.iter().map(|rel| std::fs::metadata(stage.join(rel)).map_or(0, |m| m.len())).sum();
    if selfupdate::fits_with_margin(dir, total, 16 * 1024 * 1024) == Some(false) {
        return Err(crate::i18n::tr("There is not enough free disk space to install the engine ({0} MB needed). Free some space, then try again.", &[format!("{}", total / 1_000_000)]));
    }
    // leftovers of an older swap must go before the journal is written: a
    // rollback takes whatever is there for the previous version
    for rel in &files {
        clear_leftover(&dir.join(rel))?;
    }
    let (mut replaced, mut added): (Vec<String>, Vec<String>) = (Vec::new(), Vec::new());
    for rel in &files {
        if dir.join(rel).exists() {
            replaced.push(journal_path(rel));
        } else {
            added.push(journal_path(rel));
        }
    }
    let mut pending = EnginePending {
        from_version: from_version.to_owned(),
        to_version: to_version.to_owned(),
        variant,
        exe_existed,
        added: added.clone(),
        replaced: replaced.clone(),
        state: "installing".into(),
    };
    write_engine_pending(dir, &pending).map_err(|e| crate::i18n::tr("The engine was not installed, nothing was changed: the journal could not be written ({0}).", &[e]))?;
    let put_back = |dir: &Path, made: &[PathBuf], moved: &[(PathBuf, PathBuf)]| {
        for t in made {
            let _ = std::fs::remove_file(t);
        }
        for (target, old) in moved.iter().rev() {
            let aside = PathBuf::from(format!("{}{}.new", target.display(), selfupdate::OLD));
            let _ = std::fs::remove_file(&aside);
            if target.exists() {
                let _ = std::fs::rename(target, &aside);
            }
            let _ = std::fs::rename(old, target);
            let _ = std::fs::remove_file(&aside);
        }
        let _ = dir;
    };
    let mut moved: Vec<(PathBuf, PathBuf)> = Vec::new();
    let mut made: Vec<PathBuf> = Vec::new();
    let result = (|| -> Result<(), String> {
        for rel in &files {
            let target = dir.join(rel);
            if let Some(parent) = target.parent() {
                std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
            crash_step();
            if target.exists() {
                let old = PathBuf::from(format!("{}{}", target.display(), selfupdate::OLD));
                let _ = std::fs::remove_file(&old);
                std::fs::rename(&target, &old).map_err(|e| crate::i18n::tr("{0} could not be moved aside: {1}", &[rel.display().to_string(), e.to_string()]))?;
                moved.push((target.clone(), old));
                crash_step();
            }
            made.push(target.clone());
            std::fs::copy(stage.join(rel), &target).map_err(|e| crate::i18n::tr("{0} could not be written: {1}", &[rel.display().to_string(), e.to_string()]))?;
            sync_file(&target)?;
            crash_step();
        }
        Ok(())
    })();
    if let Err(e) = result {
        put_back(dir, &made, &moved);
        remove_engine_pending(dir);
        return Err(crate::i18n::tr("The engine was not installed, nothing was changed: {0}", &[e]));
    }
    pending.state = "installed".into();
    if let Err(e) = write_engine_pending(dir, &pending) {
        put_back(dir, &made, &moved);
        remove_engine_pending(dir);
        return Err(crate::i18n::tr("The engine was not kept, nothing was changed back in place: the journal could not be finished ({0}). The previous engine was put back.", &[e]));
    }
    let _ = std::fs::remove_dir_all(stage);
    Ok(files.len())
}

fn collect_files(root: &Path, dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    for entry in std::fs::read_dir(dir).map_err(|e| e.to_string())? {
        let path = entry.map_err(|e| e.to_string())?.path();
        if path.is_dir() {
            collect_files(root, &path, out)?;
        } else if path.file_name().is_some_and(|n| n != ".complete") {
            out.push(path.strip_prefix(root).map_err(|e| e.to_string())?.to_path_buf());
        }
    }
    Ok(())
}

fn clear_leftover(target: &Path) -> Result<(), String> {
    let old = PathBuf::from(format!("{}{}", target.display(), selfupdate::OLD));
    match std::fs::symlink_metadata(&old) {
        Err(_) => Ok(()),
        Ok(m) => {
            if m.is_dir() {
                std::fs::remove_dir_all(&old)
            } else {
                std::fs::remove_file(&old)
            }
            .map_err(|e| crate::i18n::tr("The engine was not installed, nothing was changed: {0} of an earlier swap could not be deleted ({1}).", &[old.display().to_string(), e.to_string()]))
        }
    }
}

fn journal_path(rel: &Path) -> String {
    rel.components().map(|c| c.as_os_str().to_string_lossy().into_owned()).collect::<Vec<_>>().join("/")
}

/// The state of the part file of a download: its plan, its checksum and how
/// many bytes of it are on disk in whole.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PartMeta {
    pub name: String,
    pub url: String,
    pub sum_url: String,
    pub size: u64,
    pub sum: String,
    pub written: u64,
}

/// Writes the sidecar of a part file (tmp + rename, synced).
fn write_part_meta(path: &Path, meta: &PartMeta) -> Result<(), String> {
    let text = serde_json::to_string(meta).map_err(|e| e.to_string())?;
    let tmp = PathBuf::from(format!("{}.tmp", path.display()));
    std::fs::write(&tmp, text).map_err(|e| e.to_string())?;
    sync_file(&tmp)?;
    std::fs::rename(&tmp, path).map_err(|e| e.to_string())
}

fn read_part_meta(path: &Path) -> Option<PartMeta> {
    let text = std::fs::read_to_string(path).ok()?;
    serde_json::from_str(&text).ok()
}

/// Reads the checksum of a bundle file from the release (the `.sha256` of
/// the plan), so `stage_resume` can compare a part file without asking the
/// network again.
pub async fn fetch_sum(plan: &Plan) -> Result<String, String> {
    let client = reqwest::Client::builder().user_agent(concat!("fllm-app/", env!("CARGO_PKG_VERSION"))).connect_timeout(Duration::from_secs(20)).build().map_err(|e| e.to_string())?;
    let resp = client.get(&plan.sum_url).send().await.and_then(|r| r.error_for_status()).map_err(|e| crate::i18n::tr("The checksum could not be fetched: {0}", &[e.to_string()]))?;
    let text = resp.text().await.map_err(|e| e.to_string())?;
    selfupdate::parse_sum(&text).ok_or_else(|| crate::i18n::tr("The checksum file of the release is not readable.", &[]))
}

/// The shared controls of one download run: pause and cancel flags plus the
/// generation of the run that may write. A caller starts a run with a new
/// generation; every older run sees the mismatch at its next chunk and
/// stops without touching the part file or its sidecar.
#[derive(Debug, Default)]
pub struct RunControl {
    pub stop: AtomicBool,
    pub cancelled: AtomicBool,
    pub generation: std::sync::atomic::AtomicU64,
}

impl RunControl {
    /// Begins run `run`: clears pause and cancel and stamps its generation.
    pub fn begin(&self, run: u64) {
        self.stop.store(false, Ordering::Relaxed);
        self.cancelled.store(false, Ordering::Relaxed);
        self.generation.store(run, Ordering::Relaxed);
    }
    /// Whether run `run` still owns the part file.
    pub fn owns(&self, run: u64) -> bool {
        self.generation.load(Ordering::Relaxed) == run
    }
}

/// Hashes a file by streaming it (never the whole file in memory).
pub fn hash_file(path: &Path) -> Result<String, String> {
    use std::io::Read;
    let mut f = std::fs::File::open(path).map_err(|e| crate::i18n::tr("The file could not be read: {0}", &[e.to_string()]))?;
    let mut hash = Sha256::new();
    let mut buf = vec![0u8; 256 * 1024];
    loop {
        let n = f.read(&mut buf).map_err(|e| crate::i18n::tr("The file could not be read: {0}", &[e.to_string()]))?;
        if n == 0 {
            break;
        }
        hash.update(&buf[..n]);
    }
    Ok(format!("{:x}", hash.finalize()))
}

/// Parses a `Content-Range: bytes <start>-<end>/<total>` header (`*` total
/// reads as `None`).
pub fn parse_content_range(value: &str) -> Option<(u64, u64, Option<u64>)> {
    let v = value.trim().strip_prefix("bytes ")?.trim();
    let (range, total) = v.split_once('/')?;
    let (start, end) = range.split_once('-')?;
    Some((start.trim().parse().ok()?, end.trim().parse().ok()?, total.trim().parse().ok()))
}

/// Fetches `plan` into `root/<version>` with resume. The part file is
/// truncated to the sidecar's byte count before anything is appended, the
/// sidecar is written at the start and during the run (so a closed app
/// resumes where it stopped), and the finished file is hashed from disk
/// before it is unpacked: only bytes that were read back and matched may
/// be unpacked and started. A complete part file skips the download and
/// goes to the check directly. `ctl.stop` pauses between chunks (part and
/// sidecar stay); `ctl.cancelled` deletes them; a run whose generation was
/// superseded stops at its next chunk without touching anything.
#[allow(clippy::too_many_lines)]
pub async fn stage_resume(plan: &Plan, root: &Path, version: &str, ctl: &Arc<RunControl>, run: u64, mut progress: impl FnMut(Phase)) -> Result<PathBuf, String> {
    let dest = root.join(version);
    let part = root.join(format!("{}{PART_SUFFIX}", plan.name));
    let meta_path = root.join(format!("{}{PART_SUFFIX}{PART_META_SUFFIX}", plan.name));
    tokio::fs::create_dir_all(root).await.map_err(|e| crate::i18n::tr("The folder for the download could not be made: {0}", &[e.to_string()]))?;
    let client = reqwest::Client::builder().user_agent(concat!("fllm-app/", env!("CARGO_PKG_VERSION"))).connect_timeout(Duration::from_secs(20)).build().map_err(|e| e.to_string())?;

    let want = fetch_sum(plan).await?;
    let mut have: u64 = 0;
    let mut meta = PartMeta { name: plan.name.clone(), url: plan.url.clone(), sum_url: plan.sum_url.clone(), size: plan.size, sum: want.clone(), written: 0 };
    if let Some(old) = read_part_meta(&meta_path) {
        if old.name == plan.name && old.url == plan.url && old.sum == want && part.is_file() {
            let on_disk = tokio::fs::metadata(&part).await.map_or(0, |m| m.len());
            have = on_disk.min(old.written).min(plan.size);
            meta.written = have;
            // the tail beyond the sidecar's count is not trusted (a killed
            // run may have written past it): cut the file back to `have`
            if on_disk > have {
                if let Ok(f) = tokio::fs::OpenOptions::new().write(true).open(&part).await {
                    let _ = f.set_len(have).await;
                }
            }
        }
    }
    if have > 0 {
        progress(Phase::Download { written: have, total: plan.size.max(have) });
    }
    if let Some(free) = selfupdate::free_bytes(root) {
        let need = plan.size.saturating_sub(have).saturating_mul(2).max(16 * 1024 * 1024);
        if free < need {
            return Err(crate::firststart_strings::no_space(need as f64 / 1_000_000.0, free as f64 / 1_000_000.0));
        }
    }
    // the sidecar stands from the start, so a kill at any point resumes
    let _ = write_part_meta(&meta_path, &meta);

    if have > 0 && have == plan.size && plan.size > 0 {
        // complete part file (paused at the last chunk): check it directly,
        // no range request behind the end of the file
        progress(Phase::Verify);
        verify_part(plan, &want, &part, &meta_path).await?;
        return unpack_part(part, dest, &plan.name).await;
    }

    let mut resp_opt = None;
    let mut resumed = false;
    for attempt in 0..2 {
        let use_range = have > 0 && attempt == 0;
        let mut request = client.get(&plan.url);
        if use_range {
            request = request.header(reqwest::header::RANGE, format!("bytes={have}-"));
        }
        let resp = request.send().await.and_then(|r| r.error_for_status()).map_err(|e| crate::i18n::tr("The download failed: {0}", &[e.to_string()]))?;
        if use_range {
            let is206 = resp.status() == reqwest::StatusCode::PARTIAL_CONTENT;
            let cr = resp.headers().get(reqwest::header::CONTENT_RANGE).and_then(|v| v.to_str().ok()).and_then(parse_content_range);
            match cr {
                Some((start, _end, total)) if is206 && start == have && total.is_none_or(|t| t == plan.size) => {
                    resumed = true;
                    resp_opt = Some(resp);
                    break;
                }
                _ => {
                    have = 0;
                    meta.written = 0;
                    let _ = write_part_meta(&meta_path, &meta);
                    continue;
                }
            }
        } else {
            resp_opt = Some(resp);
            break;
        }
    }
    let Some(resp) = resp_opt else {
        return Err(crate::i18n::tr("The download failed: the server did not answer the resume request.", &[]));
    };
    let total = if resumed { plan.size } else { resp.content_length().unwrap_or(plan.size) };
    if total > plan.size && plan.size > 0 {
        let _ = tokio::fs::remove_file(&part).await;
        let _ = tokio::fs::remove_file(&meta_path).await;
        return Err(crate::firststart_strings::size_lie().to_string());
    }
    use tokio::io::AsyncWriteExt;
    let mut file = if have > 0 && resumed {
        tokio::fs::OpenOptions::new().append(true).open(&part).await
    } else {
        tokio::fs::File::create(&part).await
    }
    .map_err(|e| crate::i18n::tr("The download could not be saved: {0}", &[e.to_string()]))?;
    let mut written = have;
    let mut last = written;
    let mut body = resp.bytes_stream();
    while let Some(chunk) = body.next().await {
        if !ctl.owns(run) || ctl.cancelled.load(Ordering::Relaxed) {
            // superseded or cancelled: the newer run owns the file now; a
            // cancel deletes it here, where the handle is certainly closed
            if ctl.cancelled.load(Ordering::Relaxed) && ctl.owns(run) {
                drop(file);
                let _ = tokio::fs::remove_file(&part).await;
                let _ = tokio::fs::remove_file(&meta_path).await;
            }
            return Err(crate::firststart_strings::paused_line().to_string());
        }
        let chunk = match chunk {
            Ok(c) => c,
            Err(e) => {
                let _ = file.flush().await;
                drop(file);
                if ctl.owns(run) {
                    meta.written = written;
                    let _ = write_part_meta(&meta_path, &meta);
                }
                return Err(format!("{}: {e}", crate::firststart_strings::broken_download()));
            }
        };
        if written + chunk.len() as u64 > plan.size.max(total) && plan.size > 0 {
            drop(file);
            let _ = tokio::fs::remove_file(&part).await;
            let _ = tokio::fs::remove_file(&meta_path).await;
            return Err(crate::firststart_strings::size_lie().to_string());
        }
        match file.write_all(&chunk).await {
            Ok(()) => {}
            Err(e) => {
                // a write error (disk full) keeps its state too: the sidecar
                // says how much is really there, the next run resumes
                drop(file);
                if ctl.owns(run) {
                    meta.written = written;
                    let _ = write_part_meta(&meta_path, &meta);
                }
                return Err(crate::i18n::tr("The download could not be saved: {0}", &[e.to_string()]));
            }
        }
        written += chunk.len() as u64;
        if written - last >= (total / 100).max(65_536) {
            last = written;
            if ctl.owns(run) {
                meta.written = written;
                let _ = write_part_meta(&meta_path, &meta);
            }
            progress(Phase::Download { written, total: total.max(written) });
        }
        if ctl.stop.load(Ordering::Relaxed) {
            file.flush().await.map_err(|e| e.to_string())?;
            drop(file);
            if ctl.owns(run) {
                meta.written = written;
                let _ = write_part_meta(&meta_path, &meta);
            }
            return Err(crate::firststart_strings::paused_line().to_string());
        }
    }
    file.flush().await.map_err(|e| e.to_string())?;
    drop(file);
    if ctl.cancelled.load(Ordering::Relaxed) && ctl.owns(run) {
        let _ = tokio::fs::remove_file(&part).await;
        let _ = tokio::fs::remove_file(&meta_path).await;
        return Err(crate::firststart_strings::paused_line().to_string());
    }
    progress(Phase::Download { written, total: total.max(written) });

    progress(Phase::Verify);
    verify_part(plan, &want, &part, &meta_path).await?;
    unpack_part(part, dest, &plan.name).await
}

/// Hashes the finished part file FROM DISK and compares it with the
/// release checksum (and, when the plan knows the size, with the length):
/// a mismatch throws the file away. Only bytes read back and matched pass.
pub async fn verify_part(plan: &Plan, want: &str, part: &Path, meta_path: &Path) -> Result<(), String> {
    let p = part.to_path_buf();
    let got = tokio::task::spawn_blocking(move || hash_file(&p)).await.map_err(|e| e.to_string())??;
    if got != want {
        let _ = tokio::fs::remove_file(part).await;
        let _ = tokio::fs::remove_file(meta_path).await;
        return Err(crate::firststart_strings::wrong_checksum().to_string());
    }
    if plan.size > 0 {
        let len = tokio::fs::metadata(part).await.map_or(0, |m| m.len());
        if len != plan.size {
            let _ = tokio::fs::remove_file(part).await;
            let _ = tokio::fs::remove_file(meta_path).await;
            return Err(crate::firststart_strings::size_lie().to_string());
        }
    }
    let _ = tokio::fs::remove_file(meta_path).await;
    Ok(())
}

/// Unpacks a verified part file into `dest` (the archive kind comes from
/// the plan name, which the `.part` suffix hides from `unpack`).
async fn unpack_part(part: PathBuf, dest: PathBuf, plan_name: &str) -> Result<PathBuf, String> {
    let named = part.with_file_name(plan_name);
    let out = dest.clone();
    let task_part = part.clone();
    let unpacked = tokio::task::spawn_blocking(move || {
        let part = &task_part;
        if dest.exists() {
            std::fs::remove_dir_all(&dest).map_err(|e| e.to_string())?;
        }
        std::fs::create_dir_all(&dest).map_err(|e| e.to_string())?;
        unpack_named(part, &named, &dest)?;
        std::fs::write(dest.join(".complete"), b"").map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| e.to_string())?;
    let _ = tokio::fs::remove_file(&part).await;
    unpacked.map_err(|e| {
        let _ = std::fs::remove_dir_all(&out);
        crate::i18n::tr("The download could not be unpacked: {0}", &[e])
    })?;
    Ok(out)
}

/// Removes a part file and its sidecar (the *Cancel* of a download).
pub fn cancel_part(root: &Path) {
    let Ok(entries) = std::fs::read_dir(root) else { return };
    for e in entries.flatten() {
        let p = e.path();
        let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if name.ends_with(PART_SUFFIX) || name.ends_with(&format!("{PART_SUFFIX}{PART_META_SUFFIX}")) {
            let _ = std::fs::remove_file(&p);
        }
    }
}

/// Unpacks an archive file whose name is `named` (the part file carries the
/// suffix `.part`): `selfupdate::unpack` dispatches on the name, so it is
/// given a path with the real name, in the same folder as the part file.
fn unpack_named(archive: &Path, named: &Path, dest: &Path) -> Result<(), String> {
    if named != archive && !named.exists() {
        std::fs::hard_link(archive, named).or_else(|_| std::fs::copy(archive, named).map(|_| ())).map_err(|e| e.to_string())?;
        let out = selfupdate::unpack(named, dest);
        let _ = std::fs::remove_file(named);
        out
    } else {
        selfupdate::unpack(archive, dest)
    }
}

/// What a chosen bundle file is: its build, read from its name against the
/// bundle names of this system (`selfupdate::asset_name` in reverse), or
/// `None` when the name is not a desktop bundle of this system.
pub fn bundle_of_name(name: &str, os: &str, arch: &str) -> Option<selfupdate::Variant> {
    [selfupdate::Variant::Base, selfupdate::Variant::Cuda, selfupdate::Variant::Amd].into_iter().find(|v| selfupdate::asset_name(os, arch, *v).as_deref() == Some(name))
}

/// Stages a file the user already has (the offline path) WITHOUT any network:
/// the checksum comes from the `.sha256` file beside the chosen bundle, or
/// from a pasted sum; with neither, the file stages only when the user
/// confirmed the unchecked origin (`confirmed_unchecked`), and the caller
/// says that out loud. The build is read from the archive name (and its
/// `variant.txt` after unpacking must agree). The file itself is not moved,
/// and it is hashed by streaming, never read whole.
pub async fn stage_file_offline(file: &Path, pasted_sum: Option<&str>, confirmed_unchecked: bool, root: &Path, version: &str, os: &str, arch: &str) -> Result<PathBuf, String> {
    let dest = root.join(version);
    let name = file.file_name().and_then(|n| n.to_str()).unwrap_or("");
    let Some(_variant) = bundle_of_name(name, os, arch) else {
        return Err(crate::firststart_strings::file_wrong_kind().to_string());
    };
    // where the wanted sum comes from: beside the file first, then pasted
    let beside = file.with_file_name(format!("{name}.sha256"));
    let want: Option<String> = std::fs::read_to_string(&beside).ok().and_then(|t| selfupdate::parse_sum(&t)).or_else(|| pasted_sum.and_then(selfupdate::parse_sum));
    if want.is_none() && !confirmed_unchecked {
        return Err(crate::firststart_strings::origin_unchecked().to_string());
    }
    let (f, d, w) = (file.to_path_buf(), dest.clone(), want);
    let check = tokio::task::spawn_blocking(move || -> Result<(), String> {
        if let Some(want) = &w {
            let got = hash_file(&f)?;
            if &got != want {
                return Err(crate::firststart_strings::wrong_checksum().to_string());
            }
        }
        if d.exists() {
            std::fs::remove_dir_all(&d).map_err(|e| e.to_string())?;
        }
        std::fs::create_dir_all(&d).map_err(|e| e.to_string())?;
        selfupdate::unpack(&f, &d)?;
        std::fs::write(d.join(".complete"), b"").map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| e.to_string())?;
    if let Err(e) = check {
        let _ = std::fs::remove_dir_all(&dest);
        return Err(e);
    }
    Ok(dest)
}

/// Stages a file the user already has with a plan from the release (the
/// online variant of the offline path): the checksum comes from the release.
pub async fn stage_file(plan: &Plan, file: &Path, root: &Path, version: &str) -> Result<PathBuf, String> {
    let dest = root.join(version);
    let want = fetch_sum(plan).await?;
    let (f, d) = (file.to_path_buf(), dest.clone());
    let check = tokio::task::spawn_blocking(move || -> Result<(), String> {
        let got = hash_file(&f)?;
        if got != want {
            return Err(crate::firststart_strings::wrong_checksum().to_string());
        }
        if d.exists() {
            std::fs::remove_dir_all(&d).map_err(|e| e.to_string())?;
        }
        std::fs::create_dir_all(&d).map_err(|e| e.to_string())?;
        selfupdate::unpack(&f, &d)?;
        std::fs::write(d.join(".complete"), b"").map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| e.to_string())?;
    if let Err(e) = check {
        let _ = std::fs::remove_dir_all(&dest);
        return Err(e);
    }
    Ok(dest)
}

/// How long the probe start may take in total: a 500 MB binary on its first
/// start under a virus scanner needs longer than the old six seconds.
pub const PROBE_BUDGET: Duration = Duration::from_secs(60);
/// The pause between two probe asks.
pub const PROBE_WAIT: Duration = Duration::from_millis(500);

/// What the probe start asked the started engine and found.
#[derive(Debug, Clone, PartialEq)]
pub struct ProbeAnswer {
    /// The base URL the probe server listened on (already stopped again).
    pub url: String,
    /// The backends the engine says it was compiled with.
    pub compiled: Vec<String>,
    /// The device ids it reports (e.g. `cuda:0`).
    pub devices: Vec<String>,
    /// Whether its GPU check computed on the wanted backend.
    pub computed: bool,
}

/// Starts the staged engine once on a side port (never the usual port) and
/// proves it: `/health` must answer, `/api/studio/hardware` must list a
/// device of the wanted variant's backend (for `Base`, any device), and
/// `POST /api/studio/gpu-check` must compute there. A CUDA or HIP engine
/// that does not see the card is refused by name. Waits up to
/// [`PROBE_BUDGET`], stopping at once when the process ends; the child is
/// stopped before this returns, whatever the answer was.
pub async fn probe_expect(binary: &Path, log: &Path, variant: selfupdate::Variant) -> Result<ProbeAnswer, String> {
    let port = crate::sidecar::probe_port();
    let mut sidecar = crate::sidecar::Sidecar::start(binary, port, log).map_err(|e| crate::i18n::tr("The engine could not be started: {0}", &[e.to_string()]))?;
    let url = sidecar.url.clone();
    let deadline = tokio::time::Instant::now() + PROBE_BUDGET;
    let client = reqwest::Client::builder().timeout(Duration::from_secs(10)).build().map_err(|e| e.to_string())?;
    let want_backend = match variant {
        selfupdate::Variant::Cuda => Some("cuda"),
        selfupdate::Variant::Amd => Some("hip"),
        selfupdate::Variant::Base => None,
    };
    let mut last_err = String::new();
    while tokio::time::Instant::now() < deadline {
        if !sidecar.running() {
            break;
        }
        if health_ok(&url).await {
            // hardware: which devices does this engine see?
            match hardware_devices(&client, &url).await {
                Ok((compiled, devices)) => {
                    let sees = match want_backend {
                        None => !devices.is_empty(),
                        Some(b) => devices.iter().any(|d| d == b || d.starts_with(&format!("{b}:"))),
                    };
                    if !sees {
                        let what = want_backend.unwrap_or("any");
                        drop(sidecar);
                        return Err(crate::firststart_strings::probe_no_card(what, &devices.join(", ")).to_string());
                    }
                    // one small computation on the wanted device
                    let computed = gpu_check_ok(&client, &url, want_backend).await;
                    if let (Some(want), false) = (want_backend, computed) {
                        drop(sidecar);
                        return Err(crate::firststart_strings::probe_no_compute(want).to_string());
                    }
                    drop(sidecar);
                    return Ok(ProbeAnswer { url, compiled, devices, computed });
                }
                Err(e) => last_err = e,
            }
        }
        tokio::time::sleep(PROBE_WAIT).await;
    }
    drop(sidecar);
    let _ = last_err;
    Err(crate::firststart_strings::test_failed().to_string())
}

/// The compiled backends and device ids of a running engine (`/api/studio/hardware`).
async fn hardware_devices(client: &reqwest::Client, url: &str) -> Result<(Vec<String>, Vec<String>), String> {
    let resp = client.get(format!("{url}/api/studio/hardware")).send().await.map_err(|e| e.to_string())?;
    if !resp.status().is_success() {
        return Err(crate::i18n::tr("the engine answered {0}", &[resp.status().to_string()]));
    }
    let v: serde_json::Value = resp.json().await.map_err(|e| e.to_string())?;
    let compiled = v.get("compiled_backends").and_then(serde_json::Value::as_array).map(|a| a.iter().filter_map(serde_json::Value::as_str).map(str::to_string).collect()).unwrap_or_default();
    let devices = v.get("devices").and_then(serde_json::Value::as_array).map(|a| a.iter().filter_map(|d| d.get("id").and_then(serde_json::Value::as_str).map(str::to_string)).collect()).unwrap_or_default();
    Ok((compiled, devices))
}

/// Whether `POST /api/studio/gpu-check` computed on the wanted backend
/// (for `Base`, on any device; an empty result list is no computation).
async fn gpu_check_ok(client: &reqwest::Client, url: &str, want: Option<&str>) -> bool {
    let device = want.map(|b| format!("{b}:0"));
    let body = device.as_ref().map_or_else(|| serde_json::json!({"device": "all"}), |d| serde_json::json!({"device": d}));
    let Ok(resp) = client.post(format!("{url}/api/studio/gpu-check")).json(&body).send().await else { return false };
    if !resp.status().is_success() {
        return false;
    }
    let Ok(v) = resp.json::<serde_json::Value>().await else { return false };
    let Some(results) = v.get("results").and_then(serde_json::Value::as_array) else { return false };
    results.iter().any(|r| {
        let status_ok = r.get("status").and_then(serde_json::Value::as_str) == Some("ok");
        let dev = r.get("device").and_then(serde_json::Value::as_str).unwrap_or("");
        status_ok && want.is_none_or(|b: &str| dev.starts_with(b) || dev.contains(b))
    })
}

/// Starts the staged engine once and proves it (see [`probe_expect`]); kept
/// for callers that only need the answer url.
pub async fn probe_start(binary: &Path, log: &Path) -> Result<String, String> {
    probe_expect(binary, log, selfupdate::Variant::Base).await.map(|a| a.url)
}

/// Whether `GET {url}/health` answers `{"status":"ok"}` (2xx is not
/// enough: a proxy page must not pass as the engine).
pub async fn health_ok(url: &str) -> bool {
    let client = reqwest::Client::builder().timeout(Duration::from_secs(2)).build();
    let Ok(client) = client else { return false };
    let Ok(resp) = client.get(format!("{}/health", url.trim_end_matches('/'))).send().await else { return false };
    if !resp.status().is_success() {
        return false;
    }
    let Ok(v) = resp.json::<serde_json::Value>().await else { return false };
    v.get("status").and_then(serde_json::Value::as_str) == Some("ok")
}

/// What the Settings card shows: the engine in use (stored download of this
/// app's version first, else the engine beside the app by its bundle marker).
pub fn engine_in_use_info(root: &Path, os: &str, arch: &str, app_version: &str, beside: Option<&Path>, build_info: &str) -> (selfupdate::Variant, String) {
    let machine = Machine { cards: Vec::new(), os: os.to_string(), arch: arch.to_string(), gui: false };
    if let Some((variant, _)) = stored_engine_for(root, os, arch, app_version, &machine) {
        return (variant, app_version.to_string());
    }
    (selfupdate::Variant::detect(beside, build_info), app_version.to_string())
}

/// The whole first-start offer: the decision for this machine, the release
/// it comes from, and the plan of the recommended build (when the release
/// has one). Built by [`offer_from`] from a release list; the page re-reads
/// it on *Try again*.
#[derive(Debug, Clone, PartialEq)]
pub struct Offer {
    pub decision: Decision,
    pub release_tag: String,
    pub plan: Option<Plan>,
    /// The plans of the builds behind *More engines*, in offer order.
    pub other_plans: Vec<(selfupdate::Variant, Plan)>,
    /// The free bytes next to the stage folder, when the system says.
    pub free_bytes: Option<u64>,
    /// The stored engine already is the recommended build of this release
    /// (set by the app from `already_fits` before the page opens).
    pub installed_fits: bool,
}

/// Builds the offer from the newest release and the machine. A build the
/// release lacks has no plan and is not offered as downloadable.
pub fn offer_from(release: &Release, machine: &Machine, stage_root: &Path) -> Offer {
    let decision = gpudetect::decide(machine);
    let plan = selfupdate::plan(release, &machine.os, &machine.arch, decision.recommended).ok();
    let other_plans = decision.offers.iter().filter(|o| o.variant != decision.recommended).filter_map(|o| selfupdate::plan(release, &machine.os, &machine.arch, o.variant).ok().map(|p| (o.variant, p))).collect();
    Offer { decision, release_tag: release.tag.clone(), plan, other_plans, free_bytes: selfupdate::free_bytes(stage_root), installed_fits: false }
}

/// What the page is showing: the state machine of the first start. The
/// window tests drive every state through `update` of the pane.
#[derive(Debug, Clone, PartialEq)]
pub enum FsState {
    /// The card is being looked at.
    Looking,
    /// The recommendation stands; nothing is downloaded before a press.
    Offer,
    /// No network: the release question could not be answered. The offline
    /// path (a chosen file) stays open.
    Offline { detail: String },
    /// The release list could not be read for another reason.
    Error { detail: String },
    /// The release has no bundle for this system (no offer at all).
    NoRelease,
    /// The download runs (or is paused with `paused`).
    Downloading { written: u64, total: u64, paused: bool },
    /// The checksum is compared.
    Verifying,
    /// The bundle is unpacked.
    Unpacking,
    /// The new engine is started once on a side port.
    Testing,
    /// The stage goes into the engine folder (journal first).
    Installing,
    /// The chosen-downloaded-file path is open.
    FileChoice,
    /// The new engine answered the probe and is in place. Drawn, with the
    /// engine named, until Continue (unlike `NothingNeeded`).
    Ready,
    /// Nothing was needed (the best build already runs): never drawn.
    NothingNeeded,
    /// A downloaded engine was swapped in but never confirmed (the app
    /// stopped after the swap, before the user kept it): its own page, with
    /// the two buttons that decide it and nothing else.
    SwapPending { from_version: String, to_version: String, variant: selfupdate::Variant },
    /// Anything failed; `can_resume` is true when a part file can go on.
    Failed { message: String, can_resume: bool },
}

/// The events of the page (`Msg` of the iced view).
#[derive(Debug, Clone)]
pub enum FsEvent {
    /// The card and the release were read.
    Looked(Result<Machine, String>),
    /// The release list was read.
    ReleaseRead(Result<Option<Release>, String>),
    /// The machine is known and the release is known: build the offer.
    Build,
    /// *More engines* was pressed.
    ToggleMore,
    /// *Download the engine* (or *Download* behind *More*).
    Download(selfupdate::Variant),
    /// A download phase of `stage_resume`, tagged with its run number: a
    /// phase of an older (cancelled or superseded) run is ignored.
    Phase(u64, Phase),
    /// The run that owns the part file right now (its phases count).
    Run(u64),
    /// *Pause*.
    Pause,
    /// *Resume*.
    Resume,
    /// *Cancel* of a download: the part file goes.
    CancelDownload,
    /// *I already have the file ...*.
    HaveFile,
    /// The file path box changed (the typed path of the choice).
    FilePath(String),
    /// The pasted-sum box changed.
    FileSum(String),
    /// *Use this file without a checksum check* (after the refusal named it).
    UseUncheckedFile,
    /// *Use this file*.
    UseFile,
    /// *Try again* (offline and error states).
    Retry,
    /// *Continue without a download*.
    ContinueWithout,
    /// *Continue* of the ready state.
    Continue,
    /// The page was reopened from Settings (*Change engine*).
    Reopen,
    /// *Keep the new engine* (a pending swap is committed).
    SwapKeep,
    /// *Put the previous engine back* (a pending swap rolls back, then the page closes).
    SwapBack,
    /// An async step finished (tagged with its run where a run owns it).
    Done(u64, Result<(), String>),
}

/// The first-start pane: the offer, the state, and the run of a download.
#[derive(Debug, Clone, PartialEq)]
pub struct FirstStart {
    pub state: FsState,
    pub offer: Option<Offer>,
    pub machine: Option<Machine>,
    pub release: Option<Release>,
    pub show_more: bool,
    /// The variant whose download is running (or paused).
    pub downloading: Option<selfupdate::Variant>,
    /// The path typed in the file choice (also set by a dialog later).
    pub file_path: String,
    /// A checksum pasted in the file choice (optional).
    pub file_sum: String,
    /// The detail of the last error (behind *Details*).
    pub detail: String,
    /// Set when the user chose *Continue without a download*: the page goes.
    pub dismissed: bool,
    /// Set when the new engine is in place: the page may close.
    pub done: bool,
    /// The generation of the current download run. Every Download, Resume,
    /// Cancel and Continue-without-during-a-run advances it; events of an
    /// older run are ignored, so a cancelled download can never install.
    pub run: u64,
}

impl Default for FirstStart {
    fn default() -> Self {
        FirstStart {
            state: FsState::Looking,
            offer: None,
            machine: None,
            release: None,
            show_more: false,
            downloading: None,
            file_path: String::new(),
            file_sum: String::new(),
            detail: String::new(),
            dismissed: false,
            done: false,
            run: 0,
        }
    }
}

impl FirstStart {
    /// The recommended offer, when there is one.
    pub fn recommended(&self) -> Option<&Offer> {
        self.offer.as_ref().filter(|o| o.plan.is_some())
    }

    /// Whether the recommended build needs a download at all: the installed
    /// engine already is that build (the version file of the engine folder
    /// is at least the release version).
    pub fn already_fits(&self, root: &Path) -> bool {
        let (Some(o), Some(m)) = (&self.offer, &self.machine) else { return false };
        let Some(version) = crate::updates::parse_version(o.release_tag.trim_start_matches('v')) else { return false };
        let dir = variant_dir(root, o.decision.recommended);
        let Ok(text) = std::fs::read_to_string(dir.join("version.txt")) else { return false };
        let _ = (m, version);
        crate::updates::parse_version(text.trim()).is_some_and(|v| v >= version) && engine_binary(&dir).is_file()
    }

    /// The first card of the machine, for the page line.
    pub fn first_card(&self) -> Option<&gpudetect::Card> {
        self.machine.as_ref().and_then(|m| m.cards.iter().find(|c| c.kind != gpudetect::CardKind::None))
    }

    /// Whether a download of the recommended build fits the free space
    /// (download plus unpacked copy), when the system says how much is free.
    pub fn fits(&self) -> Option<bool> {
        let o = self.offer.as_ref()?;
        let plan = o.plan.as_ref()?;
        o.free_bytes.map(|free| free >= plan.size.saturating_mul(2).max(16 * 1024 * 1024))
    }

    /// The update of one event. Returns the name of the async step the app
    /// must run next (`"release"`, `"download"`, `"probe"`, `"install"`,
    /// `"file"`), or `None`: the app runs the step with its own tasks and
    /// sends the answer back as `Done`/`Phase`. Keeping the steps named
    /// here (instead of spawning inside the pane) is what the window tests
    /// drive.
    pub fn on(&mut self, event: FsEvent) -> Option<&'static str> {
        match event {
            FsEvent::Looked(Ok(m)) => {
                self.machine = Some(m);
                if self.release.is_some() {
                    // both halves are in: the caller sends Build next
                    Some("build")
                } else {
                    None
                }
            }
            FsEvent::Looked(Err(e)) => {
                // a waiting swap page stands above the offer flow (the same
                // rule the recovery in `with` applies): the probe result is
                // kept, the page is not moved
                if matches!(self.state, FsState::Looking) {
                    self.state = FsState::Error { detail: e.clone() };
                }
                self.detail = e;
                None
            }
            FsEvent::ReleaseRead(Ok(Some(r))) => {
                self.release = Some(r);
                if self.machine.is_some() {
                    Some("build")
                } else {
                    None
                }
            }
            FsEvent::ReleaseRead(Ok(None)) => {
                if matches!(self.state, FsState::Looking) {
                    self.state = FsState::NoRelease;
                }
                None
            }
            FsEvent::ReleaseRead(Err(e)) => {
                self.detail = e.clone();
                if matches!(self.state, FsState::Looking) {
                    self.state = if looks_offline(&e) { FsState::Offline { detail: crate::updates::display_error(&e) } } else { FsState::Error { detail: crate::updates::display_error(&e) } };
                }
                None
            }
            FsEvent::Build => {
                // sent too early (before card and release are both known) it
                // waits: the page stays Looking and the second half, when it
                // arrives, triggers Build again (Looked/ReleaseRead above)
                let (Some(r), Some(m)) = (self.release.clone(), self.machine.clone()) else { return None };
                // the stage root is known to the app; the offer needs only
                // a free-space figure, read by the caller into `free_bytes`
                let root = PathBuf::from(".");
                let mut offer = offer_from(&r, &m, &root);
                if let Some(free) = self.offer.as_ref().and_then(|o| o.free_bytes) {
                    offer.free_bytes = Some(free);
                }
                if let Some(prev) = &self.offer {
                    if prev.installed_fits {
                        offer.installed_fits = true;
                    }
                }
                let needs = offer.plan.as_ref().is_some() && !offer.installed_fits;
                self.offer = Some(offer);
                // the offer stands only while the page still looks for it; a
                // waiting swap (or any later page) is not moved by a late
                // build, the offer waits in `self.offer` for its turn
                if matches!(self.state, FsState::Looking) {
                    self.state = if needs { FsState::Offer } else { FsState::NothingNeeded };
                }
                None
            }
            FsEvent::ToggleMore => {
                self.show_more = !self.show_more;
                None
            }
            FsEvent::Download(variant) => {
                self.run += 1;
                self.downloading = Some(variant);
                let total = self.plan_of(variant).map_or(0, |p| p.size);
                self.state = FsState::Downloading { written: 0, total, paused: false };
                Some("download")
            }
            FsEvent::Run(r) => {
                self.run = r;
                None
            }
            FsEvent::Phase(run, Phase::Download { written, total }) => {
                if run != self.run {
                    return None;
                }
                if let FsState::Downloading { written: w, total: t, .. } = &mut self.state {
                    *w = written;
                    if *t == 0 {
                        *t = total;
                    }
                }
                None
            }
            FsEvent::Phase(run, Phase::Verify) => {
                if run != self.run {
                    return None;
                }
                self.state = FsState::Verifying;
                None
            }
            FsEvent::Phase(run, Phase::Unpack) => {
                if run != self.run {
                    return None;
                }
                self.state = FsState::Unpacking;
                None
            }
            FsEvent::Pause => {
                if let FsState::Downloading { paused, .. } = &mut self.state {
                    *paused = true;
                }
                Some("pause")
            }
            FsEvent::Resume => {
                self.run += 1;
                match &mut self.state {
                    FsState::Downloading { paused, .. } => *paused = false,
                    FsState::Failed { can_resume: true, .. } => {
                        let variant = self.downloading.unwrap_or(self.offer.as_ref().map(|o| o.decision.recommended).unwrap_or(selfupdate::Variant::Base));
                        let total = self.plan_of(variant).map_or(0, |p| p.size);
                        self.state = FsState::Downloading { written: 0, total, paused: false };
                    }
                    _ => {}
                }
                Some("download")
            }
            FsEvent::CancelDownload => {
                // the run number advances at once: every late phase or Done
                // of the cancelled run is ignored by the guards above
                self.run += 1;
                self.downloading = None;
                self.state = FsState::Offer;
                Some("cancel")
            }
            FsEvent::HaveFile => {
                self.state = FsState::FileChoice;
                None
            }
            FsEvent::FilePath(p) => {
                self.file_path = p;
                None
            }
            FsEvent::FileSum(sum) => {
                self.file_sum = sum;
                None
            }
            FsEvent::UseUncheckedFile => Some("file-unchecked"),
            FsEvent::UseFile => {
                if self.file_path.trim().is_empty() {
                    self.state = FsState::Failed { message: crate::firststart_strings::file_empty(), can_resume: false };
                    return None;
                }
                Some("file")
            }
            FsEvent::Retry => {
                self.state = FsState::Looking;
                self.detail.clear();
                Some("release")
            }
            FsEvent::ContinueWithout => {
                // leaving during a run retires that run too: its late events
                // must never install an engine behind the user's back
                self.run += 1;
                self.dismissed = true;
                Some("cancel")
            }
            FsEvent::Continue => {
                self.done = true;
                None
            }
            FsEvent::SwapKeep => Some("swap-keep"),
            FsEvent::SwapBack => Some("swap-back"),
            FsEvent::Reopen => {
                self.dismissed = false;
                self.done = false;
                if self.offer.is_some() {
                    self.state = FsState::Offer;
                    None
                } else {
                    self.state = FsState::Looking;
                    Some("release")
                }
            }
            FsEvent::Done(run, Ok(())) => {
                if run != self.run {
                    return None;
                }
                match self.state {
                    FsState::Downloading { .. } | FsState::Verifying | FsState::Unpacking => self.state = FsState::Testing,
                    FsState::Testing => self.state = FsState::Installing,
                    FsState::Installing => {
                        // drawn now; `done` is set only by Continue
                        self.state = FsState::Ready;
                    }
                    FsState::FileChoice => self.state = FsState::Testing,
                    _ => {}
                }
                None
            }
            FsEvent::Done(run, Err(e)) => {
                // an unchecked file goes straight back to the file page, the
                // reason above the checksum field (no third way)
                if e == crate::firststart_strings::origin_unchecked() && matches!(self.state, FsState::FileChoice | FsState::Failed { .. }) {
                    self.detail = e;
                    self.state = FsState::FileChoice;
                    return None;
                }
                if run != self.run {
                    return None;
                }
                let can_resume = matches!(self.state, FsState::Downloading { .. } | FsState::Verifying | FsState::Unpacking);
                self.detail = e.clone();
                self.state = FsState::Failed { message: e, can_resume };
                None
            }
        }
    }

    /// The plan of one build of the offer.
    pub fn plan_of(&self, variant: selfupdate::Variant) -> Option<&Plan> {
        let o = self.offer.as_ref()?;
        if o.decision.recommended == variant {
            o.plan.as_ref()
        } else {
            o.other_plans.iter().find(|(v, _)| *v == variant).map(|(_, p)| p)
        }
    }
}

/// Whether an error of the release question is the offline case (no route,
/// no answer, a refused connection), kept apart from a list that could not
/// be read (GitHub answered, the body was not a release list).
pub fn looks_offline(error: &str) -> bool {
    let e = error.to_ascii_lowercase();
    ["offline", "could not connect", "failed to connect", "connection refused", "timed out", "timeout", "network", "dns", "name or service not known", "no route to host", "did not answer"].iter().any(|w| e.contains(w))
}

/// The reasons of the first card as one page sentence (`None` when the
/// standard build needs no sentence: the page says so with `no_card`).
pub fn reason_line(decision: &Decision) -> Option<String> {
    use gpudetect::Reason as R;
    match &decision.reason {
        R::NvidiaFits { driver } => Some(crate::firststart_strings::driver_fits(&format!("{}.{}.{}", driver.0, driver.1, driver.2))),
        R::NvidiaDriverTooOld { have: Some(d), need } => Some(crate::firststart_strings::driver_too_old(&format!("{}.{}.{}", d.0, d.1, d.2), &format!("{}.{}.{}", need.0, need.1, need.2))),
        R::NvidiaDriverTooOld { have: None, .. } => Some(crate::firststart_strings::driver_unknown()),
        R::NvidiaDriverBetween { have, recommended } => Some(crate::firststart_strings::driver_between(&format!("{}.{}.{}", have.0, have.1, have.2), &format!("{}.{}.{}", recommended.0, recommended.1, recommended.2))),
        R::NvidiaArchTooOld { have } => Some(crate::firststart_strings::arch_too_old(&format!("{}.{}", have.0, have.1))),
        R::NvidiaArchUnknown => Some(crate::firststart_strings::arch_unknown()),
        R::AmdNoRuntime => Some(crate::firststart_strings::amd_no_runtime()),
        R::AmdFits { target } => Some(crate::firststart_strings::amd_fits(target)),
        R::AmdNoKernels { target: Some(t) } => Some(crate::firststart_strings::amd_not_built(t)),
        R::AmdNoKernels { target: None } => Some(crate::firststart_strings::amd_not_built("this card")),
        R::IntelVulkan => Some(crate::firststart_strings::intel_vulkan()),
        R::UnknownCard => Some(crate::firststart_strings::no_card()),
        R::AppleSilicon => Some(crate::firststart_strings::apple_only()),
        R::Forced(v) => Some(crate::firststart_strings::forced(v.label())),
        R::StandardOnly | R::NoBundleHere => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::updates::{Asset, Release};

    fn release(names: &[&str]) -> Release {
        Release {
            tag: "v0.3.0".into(),
            url: "page".into(),
            version: (0, 3, 0),
            assets: names.iter().map(|n| Asset { name: n.to_string(), url: format!("https://x/{n}"), size: 1000 }).collect(),
        }
    }

    fn machine() -> Machine {
        let mut n = gpudetect::Card { name: "NVIDIA GeForce RTX 4070".into(), kind: gpudetect::CardKind::Nvidia, vendor: "10de".into(), device: String::new(), target: None, compute: Some((8, 9)), driver: Some((575, 1, 0)), driver_text: "575.51.02".into(), hip_runtime: None };
        n.vendor = "10de".into();
        Machine { cards: vec![n], os: "linux".into(), arch: "x86_64".into(), gui: true }
    }

    #[test]
    fn the_offer_names_the_fitting_build_with_its_size() {
        let r = release(&[
            "fllm-desktop-linux-x86_64.tar.gz",
            "fllm-desktop-linux-x86_64.tar.gz.sha256",
            "fllm-desktop-linux-x86_64-cuda.tar.gz",
            "fllm-desktop-linux-x86_64-cuda.tar.gz.sha256",
            "fllm-desktop-linux-x86_64-rocm.tar.gz",
            "fllm-desktop-linux-x86_64-rocm.tar.gz.sha256",
        ]);
        let o = offer_from(&r, &machine(), Path::new("."));
        assert_eq!(o.decision.recommended, selfupdate::Variant::Cuda);
        assert_eq!(o.plan.as_ref().unwrap().name, "fllm-desktop-linux-x86_64-cuda.tar.gz");
        assert!(o.other_plans.iter().any(|(v, _)| *v == selfupdate::Variant::Base));
    }

    #[test]
    fn a_release_without_the_fitting_bundle_offers_no_plan() {
        let r = release(&["fllm-desktop-linux-x86_64.tar.gz", "fllm-desktop-linux-x86_64.tar.gz.sha256"]);
        let o = offer_from(&r, &machine(), Path::new("."));
        assert_eq!(o.decision.recommended, selfupdate::Variant::Cuda, "the decision stands");
        assert!(o.plan.is_none(), "but nothing downloadable is offered for it");
    }

    #[test]
    fn the_page_states_cover_download_pause_and_failure() {
        let mut fs = FirstStart::default();
        assert_eq!(fs.state, FsState::Looking);
        let r = release(&["fllm-desktop-linux-x86_64-cuda.tar.gz", "fllm-desktop-linux-x86_64-cuda.tar.gz.sha256"]);
        assert_eq!(fs.on(FsEvent::Looked(Ok(machine()))), None, "the release is still missing");
        assert_eq!(fs.on(FsEvent::ReleaseRead(Ok(Some(r)))), Some("build"));
        fs.on(FsEvent::Build);
        assert!(matches!(fs.state, FsState::Offer), "{:?}", fs.state);
        assert_eq!(fs.on(FsEvent::Download(selfupdate::Variant::Cuda)), Some("download"));
        assert!(matches!(fs.state, FsState::Downloading { paused: false, .. }));
        { let r = fs.run; fs.on(FsEvent::Phase(r, Phase::Download { written: 400, total: 1000 })); }
        assert!(matches!(fs.state, FsState::Downloading { written: 400, .. }));
        assert_eq!(fs.on(FsEvent::Pause), Some("pause"));
        assert!(matches!(fs.state, FsState::Downloading { paused: true, .. }));
        assert_eq!(fs.on(FsEvent::Resume), Some("download"));
        { let r = fs.run; fs.on(FsEvent::Phase(r, Phase::Verify)); }
        assert_eq!(fs.state, FsState::Verifying);
        { let r = fs.run; fs.on(FsEvent::Done(r, Err("broken".into()))); }
        assert!(matches!(&fs.state, FsState::Failed { can_resume: true, .. }), "a failure while verifying can resume from the part file: {:?}", fs.state);
        // offline is its own state, with the file path open
        let mut fs2 = FirstStart::default();
        fs2.on(FsEvent::ReleaseRead(Err("Could not look for updates: offline (no route)".into())));
        assert!(matches!(fs2.state, FsState::Offline { .. }), "{:?}", fs2.state);
        fs2.on(FsEvent::HaveFile);
        assert_eq!(fs2.state, FsState::FileChoice);
        fs2.on(FsEvent::UseFile);
        assert!(matches!(fs2.state, FsState::Failed { .. }), "an empty path is refused in the page, no step runs");
    }

    #[test]
    fn cancel_ends_the_run_and_late_events_of_that_run_are_ignored() {
        let mut fs = FirstStart::default();
        let r = release(&["fllm-desktop-linux-x86_64-cuda.tar.gz", "fllm-desktop-linux-x86_64-cuda.tar.gz.sha256"]);
        fs.on(FsEvent::Looked(Ok(machine())));
        fs.on(FsEvent::ReleaseRead(Ok(Some(r))));
        fs.on(FsEvent::Build);
        assert_eq!(fs.on(FsEvent::Download(selfupdate::Variant::Cuda)), Some("download"));
        let run = fs.run;
        assert_eq!(fs.on(FsEvent::CancelDownload), Some("cancel"));
        assert!(matches!(fs.state, FsState::Offer), "after Cancel the offer stands, not a download: {:?}", fs.state);
        // the cancelled run still reporting (Verify, then Done) must not move the page
        { let r = fs.run - 1; fs.on(FsEvent::Phase(r, Phase::Verify)); }
        assert!(matches!(fs.state, FsState::Offer), "a late Verify of the cancelled run is ignored: {:?}", fs.state);
        { let r = fs.run - 1; fs.on(FsEvent::Done(r, Ok(()))); }
        assert!(matches!(fs.state, FsState::Offer), "a late Done of the cancelled run is ignored: {:?}", fs.state);
        assert_ne!(fs.run, run, "a cancel advances the run number");
    }

    #[test]
    fn a_second_download_run_supersedes_the_first() {
        let mut fs = FirstStart::default();
        let r = release(&["fllm-desktop-linux-x86_64-cuda.tar.gz", "fllm-desktop-linux-x86_64-cuda.tar.gz.sha256"]);
        fs.on(FsEvent::Looked(Ok(machine())));
        fs.on(FsEvent::ReleaseRead(Ok(Some(r))));
        fs.on(FsEvent::Build);
        fs.on(FsEvent::Download(selfupdate::Variant::Cuda));
        let first = fs.run;
        fs.on(FsEvent::Pause);
        // Pause then Resume at once: the resume is a new run on the same part file
        assert_eq!(fs.on(FsEvent::Resume), Some("download"));
        assert_ne!(fs.run, first);
    }

    #[test]
    fn a_stored_engine_of_another_version_is_not_used_and_the_fitting_build_wins() {
        let root = tempfile::tempdir().unwrap();
        let put = |variant: selfupdate::Variant, version: &str| {
            let dir = variant_dir(root.path(), variant);
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(engine_binary(&dir), b"engine").unwrap();
            std::fs::write(dir.join("version.txt"), version).unwrap();
        };
        put(selfupdate::Variant::Cuda, "0.2.5");
        // app 0.2.6: the stored 0.2.5 CUDA engine is another version -> not used;
        // the fitting build for this machine is CUDA, so nothing stored wins
        let mut m = gpudetect::Machine { cards: vec![gpudetect::Card { name: "NVIDIA".into(), kind: gpudetect::CardKind::Nvidia, vendor: "10de".into(), device: String::new(), target: None, compute: Some((8, 9)), driver: Some((580, 0, 0)), driver_text: "580.1.0".into(), hip_runtime: None }], os: "linux".into(), arch: "x86_64".into(), gui: true };
        let _ = &mut m;
        assert_eq!(stored_engine_for(root.path(), "linux", "x86_64", "0.2.6", &m), None, "another version never wins (the engine beside the app runs instead)");
        put(selfupdate::Variant::Cuda, "0.2.6");
        let got = stored_engine_for(root.path(), "linux", "x86_64", "0.2.6", &m);
        assert_eq!(got.map(|(v, _)| v), Some(selfupdate::Variant::Cuda), "same version and fitting build wins");
    }

    #[test]
    fn the_offer_opens_when_the_best_build_is_not_in_use_even_on_an_old_data_folder() {
        // the CUDA-setup user updated to the one standard setup: data folder
        // exists (no first start), but the best build for this PC is not in use
        let mut fs = FirstStart::default();
        let r = release(&["fllm-desktop-linux-x86_64-cuda.tar.gz", "fllm-desktop-linux-x86_64-cuda.tar.gz.sha256"]);
        fs.on(FsEvent::Looked(Ok(machine())));
        fs.on(FsEvent::ReleaseRead(Ok(Some(r))));
        fs.on(FsEvent::Build);
        assert!(matches!(fs.state, FsState::Offer), "the offer depends on the build in use, not on a fresh folder: {:?}", fs.state);
    }

    #[test]
    fn offline_words_are_not_read_errors() {
        assert!(looks_offline("Could not look for updates: offline"));
        assert!(looks_offline("connection refused"));
        assert!(!looks_offline("GitHub answered 500"));
        assert!(!looks_offline("The checksum file of the release is not readable."));
    }

    fn staged_engine(dir: &Path, exe: &str, version: &str) {
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(dir.join(exe), version.as_bytes()).unwrap();
        std::fs::write(dir.join(".complete"), b"").unwrap();
    }

    #[test]
    fn an_engine_swap_rolls_back_and_commits_through_the_journal() {
        let exe = if cfg!(windows) { "fllm-rs.exe" } else { "fllm-rs" };
        let root = tempfile::tempdir().unwrap();
        let dir = variant_dir(root.path(), selfupdate::Variant::Cuda);
        staged_engine(&dir, exe, "old-engine");
        let stage = tempfile::tempdir().unwrap();
        staged_engine(stage.path(), exe, "new-engine");
        apply_engine(stage.path(), &dir, selfupdate::Variant::Cuda, "0.2.2", "0.3.0").unwrap();
        assert_eq!(std::fs::read(dir.join(exe)).unwrap(), b"new-engine");
        assert!(dir.join(format!("{exe}{}", selfupdate::OLD)).exists(), "the previous engine waits");
        let p = engine_pending(&dir).expect("the journal is there");
        assert_eq!(p.state, "installed");
        rollback_engine(&dir, &p).unwrap();
        assert_eq!(std::fs::read(dir.join(exe)).unwrap(), b"old-engine", "byte-identical back");
        // and kept: the previous files go
        let stage = tempfile::tempdir().unwrap();
        staged_engine(stage.path(), exe, "new-engine");
        apply_engine(stage.path(), &dir, selfupdate::Variant::Cuda, "0.2.2", "0.3.0").unwrap();
        commit_engine(&dir).unwrap();
        assert!(engine_pending(&dir).is_none());
        assert!(!dir.join(format!("{exe}{}", selfupdate::OLD)).exists());
        assert_eq!(std::fs::read(dir.join(exe)).unwrap(), b"new-engine");
    }

    #[test]
    fn a_rollback_restores_the_version_file_with_the_old_engine() {
        let exe = if cfg!(windows) { "fllm-rs.exe" } else { "fllm-rs" };
        let root = tempfile::tempdir().unwrap();
        let dir = variant_dir(root.path(), selfupdate::Variant::Cuda);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(exe), b"old-engine").unwrap();
        std::fs::write(dir.join("version.txt"), "0.2.5\n").unwrap();
        let stage = tempfile::tempdir().unwrap();
        std::fs::write(stage.path().join(exe), b"new-engine").unwrap();
        std::fs::write(stage.path().join(".complete"), b"").unwrap();
        apply_engine(stage.path(), &dir, selfupdate::Variant::Cuda, "0.2.5", "0.2.6").unwrap();
        assert_eq!(std::fs::read_to_string(dir.join("version.txt")).unwrap().trim(), "0.2.6");
        let p = engine_pending(&dir).expect("the journal is there");
        rollback_engine(&dir, &p).unwrap();
        assert_eq!(std::fs::read(dir.join(exe)).unwrap(), b"old-engine");
        assert_eq!(std::fs::read_to_string(dir.join("version.txt")).unwrap().trim(), "0.2.5", "the version number goes back with the old engine, never the new number beside it");
    }

    #[test]
    fn every_interruption_of_an_engine_swap_leaves_a_whole_engine() {
        let exe = if cfg!(windows) { "fllm-rs.exe" } else { "fllm-rs" };
        let make = |old: &str, new: &str| {
            let root = tempfile::tempdir().unwrap();
            let dir = variant_dir(root.path(), selfupdate::Variant::Cuda);
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join(exe), old.as_bytes()).unwrap();
            std::fs::write(dir.join("lib.dll"), b"old-lib").unwrap();
            let stage = tempfile::tempdir().unwrap();
            staged_engine(stage.path(), exe, new);
            std::fs::write(stage.path().join("lib.dll"), b"new-lib").unwrap();
            (root, dir, stage)
        };
        let crash_reset = || {
            STEP_COUNT.with(|c| c.set(0));
            CRASH_AT.with(|c| c.set(usize::MAX));
        };
        let crashed = |f: &dyn Fn()| std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).is_err();
        crash_reset();
        let (_r, dir, stage) = make("old", "new");
        apply_engine(stage.path(), &dir, selfupdate::Variant::Cuda, "0.2.2", "0.3.0").unwrap();
        let total = STEP_COUNT.with(|c| c.get());
        assert!(total >= 4, "steps counted: {total}");
        for k in 1..=total {
            let (root, dir, stage) = make("old-engine", "new-engine");
            STEP_COUNT.with(|c| c.set(0));
            CRASH_AT.with(|c| c.set(k));
            assert!(crashed(&|| {
                let _ = apply_engine(stage.path(), &dir, selfupdate::Variant::Cuda, "0.2.2", "0.3.0");
            }), "step {k}");
            CRASH_AT.with(|c| c.set(usize::MAX));
            recover_engine(root.path(), selfupdate::Variant::Cuda).unwrap();
            let got = std::fs::read(dir.join(exe)).unwrap();
            assert!(got == b"old-engine" || got == b"new-engine", "step {k}: {got:?}");
            // whole or not at all: exe and lib agree
            let lib = std::fs::read(dir.join("lib.dll")).unwrap_or_default();
            assert_eq!(got == b"new-engine", lib == b"new-lib", "step {k}: mixture (exe {got:?}, lib {lib:?})");
        }
        crash_reset();
    }

    #[test]
    fn a_probe_start_that_does_not_answer_leaves_the_old_engine() {
        // a binary that exits at once: the probe fails, and apply never runs,
        // so the stored engine is byte-identical afterwards (the order the
        // page enforces: probe first, swap only after /health)
        let root = tempfile::tempdir().unwrap();
        let dir = variant_dir(root.path(), selfupdate::Variant::Cuda);
        std::fs::create_dir_all(&dir).unwrap();
        let exe_name = if cfg!(windows) { "fllm-rs.exe" } else { "fllm-rs" };
        std::fs::write(dir.join(exe_name), b"old-engine").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let fake = root.path().join("fake-engine");
            std::fs::write(&fake, "#!/bin/sh\nexit 3\n").unwrap();
            std::fs::set_permissions(&fake, std::fs::Permissions::from_mode(0o755)).unwrap();
            let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
            let err = rt.block_on(probe_start(&fake, &root.path().join("probe.log"))).unwrap_err();
            assert!(err.contains("did not answer"), "{err}");
        }
        assert_eq!(std::fs::read(dir.join(exe_name)).unwrap(), b"old-engine");
    }
}
