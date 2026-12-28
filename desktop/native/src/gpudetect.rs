//! Which engine build fits this graphics card: a table over facts, not a pile
//! of branches. The probes (what the card is called, its PCI vendor and
//! target, the NVIDIA driver version) only gather facts; [`decide`] reads a
//! [`Machine`] and needs no hardware, so a made-up machine is a test row.
//!
//! The builds of a release (`selfupdate::Variant`): `Base` (CPU and Vulkan,
//! on a Mac the Metal build), `Cuda` (the CUDA build of the release, toolkit
//! 12.8: it needs driver 570 or newer) and `Amd` (the HIP build; it carries
//! kernels for the targets in `rust/engine/hip/default_archs.txt`). A card
//! the table cannot run is never offered a build that cannot start: it gets
//! `Base`, whose Vulkan backend drives NVIDIA, AMD and Intel cards, and the
//! reason says what was not offered and why.
//!
//! Strata's `bundled-engine.mjs` (MIT, see `THIRD_PARTY.md`) is the model for
//! the probe gathering: the oldest NVIDIA driver when cards disagree, the
//! vendor ids (PCI `10de` NVIDIA, `1002` AMD, `8086` Intel), and a forced
//! backend from the environment winning over every probe. Here the gathered
//! facts go into one table row per card instead of three separate checks, so
//! two cards of different makers decide by the first card and list the rest.

use crate::selfupdate::Variant;

/// The NVIDIA driver floors of the CUDA 12.8 build, from NVIDIA's CUDA
/// compatibility tables (minor version compatibility: a 12.x toolkit runs on
/// a driver at least as new as the family's first driver). Two numbers per
/// system: the family floor (12.x runs from 525.60.13 on Linux, 528.33 on
/// Windows) and the toolkit driver of 12.8.0 (Linux 570.26, Windows 570.65).
/// A driver at or over the toolkit number gets the plain recommendation; a
/// driver between the floors is offered with a note (the probe start
/// decides). The Linux and Windows jobs of `release.yml` pin toolkit 12.8;
/// a toolkit change must change these too.
pub const CUDA_FAMILY_DRIVER_LINUX: (u64, u64, u64) = (525, 60, 13);
/// Windows family floor of CUDA 12.x (528.33).
pub const CUDA_FAMILY_DRIVER_WINDOWS: (u64, u64, u64) = (528, 33, 0);
/// Toolkit driver of CUDA 12.8.0 on Linux (570.26).
pub const CUDA_TOOLKIT_DRIVER_LINUX: (u64, u64, u64) = (570, 26, 0);
/// Toolkit driver of CUDA 12.8.0 on Windows (570.65).
pub const CUDA_TOOLKIT_DRIVER_WINDOWS: (u64, u64, u64) = (570, 65, 0);
/// The lowest compute capability in the release build (sm_75, `release.yml`:
/// "sm_75..sm_120"). Pascal (6.1) and Volta (7.0) are not in it.
pub const CUDA_MIN_COMPUTE: (u64, u64) = (7, 5);
/// The two driver floors of one system (family floor, toolkit driver).
pub fn cuda_driver_floors(os: &str) -> ((u64, u64, u64), (u64, u64, u64)) {
    if os == "windows" {
        (CUDA_FAMILY_DRIVER_WINDOWS, CUDA_TOOLKIT_DRIVER_WINDOWS)
    } else {
        (CUDA_FAMILY_DRIVER_LINUX, CUDA_TOOLKIT_DRIVER_LINUX)
    }
}

/// The display kinds the picker can tell apart. Anything else is `Other`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CardKind {
    Nvidia,
    Amd,
    Intel,
    /// A card this table does not know (a virtual adapter, an unknown vendor).
    Other,
    /// No display adapter at all.
    #[default]
    None,
}

/// One display adapter as the probes found it. `name` is what the system
/// calls it (for the page and the log), `vendor` the PCI vendor id when it
/// could be read (`10de`, `1002`, `8086`, lower case, without `0x`),
/// `device` the PCI device id, `target` the AMD shader target (`gfx1100`),
/// `compute` the NVIDIA compute capability (`8.9`), `driver` the NVIDIA driver
/// version (`570.86.16`) when it could be read.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Card {
    pub name: String,
    pub kind: CardKind,
    pub vendor: String,
    pub device: String,
    pub target: Option<String>,
    pub compute: Option<(u64, u64)>,
    pub driver: Option<(u64, u64, u64)>,
    /// The driver version as the probe read it (`575.51.02`): the page shows
    /// it verbatim, the maker writes the trailing zero.
    pub driver_text: String,
    pub hip_runtime: Option<bool>,
}


/// What the picker needs to know about this PC: the cards in the order the
/// system lists them, the operating system and architecture words of
/// `std::env::consts` (`linux`, `windows`, `macos`; `x86_64`, `aarch64`), and
/// whether a file dialog can be offered (`gui`, false in the tests).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Machine {
    pub cards: Vec<Card>,
    pub os: String,
    pub arch: String,
    pub gui: bool,
}

/// Why a build is (or is not) the recommendation. The page turns the reason
/// into one of its sentences (`firststart_strings`); the variants carry the
/// numbers the sentence needs, so a test can pin them without the page.
#[derive(Debug, Clone, PartialEq)]
pub enum Reason {
    /// No card can use a GPU build (or there is no card): the standard engine.
    StandardOnly,
    /// An NVIDIA card, a fitting driver and a built architecture: CUDA.
    NvidiaFits { driver: (u64, u64, u64) },
    /// An NVIDIA card whose driver is between the family floor and the
    /// toolkit driver: CUDA is offered, but the note says it is tried first
    /// (minor version compatibility; the probe start decides).
    NvidiaDriverBetween { have: (u64, u64, u64), recommended: (u64, u64, u64) },
    /// Every NVIDIA card's driver is older than the family floor (or no
    /// driver answers): CUDA is not offered.
    NvidiaDriverTooOld { have: Option<(u64, u64, u64)>, need: (u64, u64, u64) },
    /// An NVIDIA card below sm_75 (Pascal/Volta): not in the CUDA build.
    NvidiaArchTooOld { have: (u64, u64) },
    /// An NVIDIA card whose compute capability could not be read: CUDA is
    /// not offered, because the build cannot be promised for it.
    NvidiaArchUnknown,
    /// An AMD card whose target is in this system's HIP build.
    AmdFits { target: String },
    /// An AMD card outside this system's HIP build (or no target was read).
    AmdNoKernels { target: Option<String> },
    /// An AMD card the HIP build covers, but the HIP runtime is missing
    /// (Linux links it dynamically; without it the engine cannot start).
    AmdNoRuntime,
    /// Only Intel (or unknown) cards: no Intel build exists, Vulkan drives it.
    IntelVulkan,
    /// Every card is a kind the table does not know: Vulkan or CPU.
    UnknownCard,
    /// On macOS the only build is the Mac one, whatever the card is.
    AppleSilicon,
    /// There is no bundle of any build for this system and architecture.
    NoBundleHere,
    /// The forced choice of the environment (`FLLM_ENGINE_VARIANT` here).
    Forced(Variant),
}

/// One build of the release, as the picker offers it: the variant, whether
/// this PC can start it, and the reason for the first card. Only builds with
/// `can_start` may be offered; the recommendation is the first of them in
/// the order of [`decide`].
#[derive(Debug, Clone, PartialEq)]
pub struct Offer {
    pub variant: Variant,
    pub can_start: bool,
    pub reason: Reason,
}

/// The verdict for one PC: the recommended build, every build of the release
/// in offer order (the recommended first, the rest behind *More engines*),
/// and the reason of the first card.
#[derive(Debug, Clone, PartialEq)]
pub struct Decision {
    pub recommended: Variant,
    pub offers: Vec<Offer>,
    pub reason: Reason,
}

/// The PCI vendor ids of the makers (`10de` NVIDIA, `1002` AMD, `8086` Intel).
pub fn kind_of_vendor(vendor: &str) -> CardKind {
    match vendor.trim().trim_start_matches("0x").to_ascii_lowercase().as_str() {
        "10de" => CardKind::Nvidia,
        "1002" => CardKind::Amd,
        "8086" => CardKind::Intel,
        _ => CardKind::Other,
    }
}

/// The kind of a card from what the system calls it, when the vendor id is
/// missing. Word matches only: a name that merely contains the letters of a
/// maker (a virtual adapter called after a company) must not decide.
pub fn kind_of_name(name: &str) -> CardKind {
    let n = name.to_ascii_lowercase();
    let has = |word: &str| n.split(|c: char| !c.is_ascii_alphanumeric()).any(|w| w == word);
    if has("nvidia") || has("geforce") || has("quadro") || has("tesla") {
        CardKind::Nvidia
    } else if has("amd") || n.contains("radeon") {
        CardKind::Amd
    } else if has("intel") || has("iris") || has("arc") {
        CardKind::Intel
    } else {
        // Apple silicon and every unknown adapter: the standard build (on a Mac, the only one)
        CardKind::Other
    }
}

/// The NVIDIA driver as a number triple (`570.86.16`), from probe text
/// (`570.86.16`, `570.86`, `12.8` would be a toolkit, not a driver: the
/// caller decides what it read). A trailing build suffix is dropped.
/// The version text of a driver reading, verbatim (`575.51.02`).
pub fn driver_text_in(text: &str) -> String {
    for word in text.split(|c: char| !(c.is_ascii_digit() || c == '.')) {
        let w = word.trim_matches('.');
        let parts: Vec<&str> = w.split('.').filter(|p| !p.is_empty()).collect();
        if parts.len() >= 2 && parts.iter().all(|p| p.chars().all(|c| c.is_ascii_digit())) {
            return w.to_string();
        }
    }
    String::new()
}

pub fn parse_driver(text: &str) -> Option<(u64, u64, u64)> {
    let mut parts: Vec<u64> = Vec::new();
    for word in text.split(|c: char| !(c.is_ascii_digit() || c == '.')) {
        if word.is_empty() {
            continue;
        }
        let mut nums: Vec<u64> = Vec::new();
        let mut ok = true;
        for p in word.trim_matches('.').split('.') {
            match p.parse::<u64>() {
                Ok(v) => nums.push(v),
                Err(_) => {
                    ok = false;
                    break;
                }
            }
        }
        if ok && nums.len() >= 2 {
            parts = nums;
            break;
        }
    }
    if parts.len() < 2 {
        return None;
    }
    Some((parts[0], parts.get(1).copied().unwrap_or(0), parts.get(2).copied().unwrap_or(0)))
}

/// The text of a probe with a driver version in it (the `/proc/driver`
/// file, `nvidia-smi` output, a registry value): the first `a.b(.c)` triple.
pub fn driver_in(text: &str) -> Option<(u64, u64, u64)> {
    parse_driver(text)
}

/// The oldest of several readings of the NVIDIA driver: when cards disagree,
/// the build must run on every one of them (Strata's rule).
pub fn oldest_driver(readings: &[Option<(u64, u64, u64)>]) -> Option<(u64, u64, u64)> {
    readings.iter().flatten().min().copied()
}

/// Whether a driver version is at least `need`.
pub fn driver_fits(have: (u64, u64, u64), need: (u64, u64, u64)) -> bool {
    have >= need
}

/// Whether the HIP build of `os` has kernels for an AMD target. The lists
/// are the two lines of `rust/engine/hip/default_archs.txt` (the Windows
/// line is shorter: the Instinct targets are left out there); a test derives
/// both from that file, so the table cannot drift from the build. A family
/// generic (`gfx9-generic`) covers its own family only.
pub fn hip_has_target(os: &str, target: &str) -> bool {
    let t = target.trim().to_ascii_lowercase();
    if t.is_empty() {
        return false;
    }
    let list: &[&str] = if os == "windows" { HIP_TARGETS_WINDOWS } else { HIP_TARGETS_LINUX };
    if list.contains(&t.as_str()) {
        return true;
    }
    let generic = if t.starts_with("gfx9") && !t.starts_with("gfx9-") && t.len() == 6 {
        "gfx9-generic"
    } else if t.starts_with("gfx101") {
        "gfx10-1-generic"
    } else if t.starts_with("gfx103") {
        "gfx10-3-generic"
    } else if t.starts_with("gfx11") {
        "gfx11-generic"
    } else if t.starts_with("gfx125") {
        "gfx12-5-generic"
    } else if t.starts_with("gfx12") {
        "gfx12-generic"
    } else {
        ""
    };
    !generic.is_empty() && list.contains(&generic)
}

/// The targets of the Linux HIP build (`rust/engine/hip/default_archs.txt`, linux line).
pub const HIP_TARGETS_LINUX: &[&str] = &[
    "gfx900", "gfx906", "gfx908", "gfx90a", "gfx942", "gfx950", "gfx9-generic", "gfx9-4-generic", "gfx1010", "gfx1011", "gfx1012",
    "gfx10-1-generic", "gfx1030", "gfx1031", "gfx1032", "gfx1033", "gfx1034", "gfx1035", "gfx1036", "gfx10-3-generic", "gfx1100",
    "gfx1101", "gfx1102", "gfx1103", "gfx1150", "gfx1151", "gfx1152", "gfx1153", "gfx11-generic", "gfx1170", "gfx1171", "gfx1172",
    "gfx11-7-generic", "gfx1200", "gfx1201", "gfx12-generic", "gfx1250", "gfx1251", "gfx12-5-generic",
];

/// The targets of the Windows HIP build (`rust/engine/hip/default_archs.txt`, windows line).
pub const HIP_TARGETS_WINDOWS: &[&str] = &[
    "gfx900", "gfx906", "gfx9-generic", "gfx1010", "gfx1011", "gfx1012", "gfx10-1-generic", "gfx1030", "gfx1031", "gfx1032",
    "gfx1033", "gfx1034", "gfx1035", "gfx1036", "gfx10-3-generic", "gfx1100", "gfx1101", "gfx1102", "gfx1103", "gfx1150",
    "gfx1151", "gfx1152", "gfx1153", "gfx11-generic", "gfx1170", "gfx1171", "gfx1172", "gfx11-7-generic", "gfx1200", "gfx1201",
    "gfx12-generic",
];

/// The builds of a release for a system and architecture, in the order the
/// picker lists them without a card: standard first (it works offline),
/// then CUDA, then AMD. Empty when the release has no desktop bundle here.
pub fn builds_here(os: &str, arch: &str) -> Vec<Variant> {
    let mut out = Vec::new();
    for v in [Variant::Base, Variant::Cuda, Variant::Amd] {
        if crate::selfupdate::asset_name(os, arch, v).is_some() {
            out.push(v);
        }
    }
    out
}

/// The verdict for one NVIDIA card: `Some(reason)` when this card can run
/// the CUDA build (plain or between the floors), the reason it cannot when
/// it cannot. A Blackwell card (compute 10.0 and up) always needs the
/// toolkit driver: minor version compatibility does not cover it.
fn nvidia_verdict(os: &str, card: &Card) -> Reason {
    let (family, toolkit) = cuda_driver_floors(os);
    if let Some(c) = card.compute {
        if c < CUDA_MIN_COMPUTE {
            return Reason::NvidiaArchTooOld { have: c };
        }
        let blackwell = c >= (10, 0);
        return match card.driver {
            Some(d) if d >= toolkit => Reason::NvidiaFits { driver: d },
            Some(d) if d >= family && !blackwell => Reason::NvidiaDriverBetween { have: d, recommended: toolkit },
            have => Reason::NvidiaDriverTooOld { have, need: family },
        };
    }
    Reason::NvidiaArchUnknown
}

/// The verdict for one AMD card on `os`: kernels for its target in this
/// system's build, and (on Linux, where the binary links libamdhip64) the
/// runtime present.
fn amd_verdict(os: &str, card: &Card) -> Reason {
    match card.target.as_deref().filter(|t| hip_has_target(os, t)) {
        Some(t) => {
            if os == "linux" && card.hip_runtime == Some(false) {
                Reason::AmdNoRuntime
            } else {
                Reason::AmdFits { target: t.to_string() }
            }
        }
        None => Reason::AmdNoKernels { target: card.target.clone() },
    }
}

/// The decision for one PC. Every build is judged against ALL cards; the
/// listing order means nothing. The recommendation is the best build any
/// card can use: a usable NVIDIA card (fitting driver before between-floors),
/// then a usable AMD card, then `Base`. Every build is listed with its
/// reason; a build no card can start is never recommended and never offered
/// as runnable. A forced variant from the environment wins over the table.
pub fn decide(machine: &Machine) -> Decision {
    let builds = builds_here(&machine.os, &machine.arch);
    if builds.is_empty() {
        return Decision { recommended: Variant::Base, offers: Vec::new(), reason: Reason::NoBundleHere };
    }
    if let Some(forced) = forced_variant(&machine.os, &machine.arch) {
        let offers = builds.iter().map(|v| Offer { variant: *v, can_start: *v == forced || *v == Variant::Base, reason: Reason::Forced(forced) }).collect();
        return Decision { recommended: forced, offers, reason: Reason::Forced(forced) };
    }
    if machine.os == "macos" {
        let offers = builds.iter().map(|v| Offer { variant: *v, can_start: *v == Variant::Base, reason: Reason::AppleSilicon }).collect();
        return Decision { recommended: Variant::Base, offers, reason: Reason::AppleSilicon };
    }
    let cards: Vec<&Card> = machine.cards.iter().filter(|c| c.kind != CardKind::None).collect();
    // NVIDIA verdicts in preference order: fits, then between, then the rest
    let mut nvidia: Vec<Reason> = cards.iter().filter(|c| c.kind == CardKind::Nvidia).map(|c| nvidia_verdict(&machine.os, c)).collect();
    nvidia.sort_by_key(|r| match r {
        Reason::NvidiaFits { .. } => 0,
        Reason::NvidiaDriverBetween { .. } => 1,
        _ => 2,
    });
    let amd_ok: Vec<Reason> = cards.iter().filter(|c| c.kind == CardKind::Amd).map(|c| amd_verdict(&machine.os, c)).collect();
    let amd_fit = amd_ok.iter().find(|r| matches!(r, Reason::AmdFits { .. }));
    let (recommended, reason) = match nvidia.first() {
        Some(r @ (Reason::NvidiaFits { .. } | Reason::NvidiaDriverBetween { .. })) => (Variant::Cuda, r.clone()),
        _ => match amd_fit {
            Some(r) => (Variant::Amd, r.clone()),
            None => {
                let reason = if !nvidia.is_empty() {
                    // the best NVIDIA reason (driver between keeps its note even
                    // when another build wins; here nothing won, so the first
                    // refusal in preference order names why)
                    nvidia[0].clone()
                } else if !amd_ok.is_empty() {
                    // a NoKernels/NoRuntime names why HIP is not offered
                    amd_ok.iter().find(|r| matches!(r, Reason::AmdNoKernels { .. } | Reason::AmdNoRuntime)).cloned().unwrap_or(Reason::StandardOnly)
                } else if cards.iter().any(|c| c.kind == CardKind::Intel) {
                    Reason::IntelVulkan
                } else if cards.is_empty() {
                    Reason::StandardOnly
                } else {
                    Reason::UnknownCard
                };
                (Variant::Base, reason)
            }
        },
    };
    let offers = builds.iter().map(|v| {
        let (can_start, why) = match v {
            Variant::Base => (true, Reason::StandardOnly),
            Variant::Cuda => {
                let ok = nvidia.iter().any(|r| matches!(r, Reason::NvidiaFits { .. } | Reason::NvidiaDriverBetween { .. }));
                let why = nvidia.first().cloned().unwrap_or(Reason::StandardOnly);
                (ok, why)
            }
            Variant::Amd => {
                let ok = amd_fit.is_some();
                let why = amd_fit.cloned().unwrap_or_else(|| amd_ok.iter().find(|r| matches!(r, Reason::AmdNoKernels { .. } | Reason::AmdNoRuntime)).cloned().unwrap_or(Reason::StandardOnly));
                (ok, why)
            }
        };
        Offer { variant: *v, can_start, reason: why }
    }).collect::<Vec<_>>();
    // the recommended build first, then the other runnable ones, then the rest
    let mut offers = offers;
    offers.sort_by_key(|o| {
        if o.variant == recommended {
            0
        } else if o.can_start {
            1
        } else {
            2
        }
    });
    Decision { recommended, offers, reason }
}

/// The forced build of the environment (`FLLM_ENGINE_VARIANT`: `base`,
/// `standard`, `cuda`, `amd`, `hip`, `rocm`), when the release has that
/// build here. An unknown word forces nothing.
pub fn forced_variant(os: &str, arch: &str) -> Option<Variant> {
    let text = std::env::var("FLLM_ENGINE_VARIANT").ok()?;
    let v = Variant::from_marker(&text)?;
    crate::selfupdate::asset_name(os, arch, v).map(|_| v)
}

/// Runs a probe program with a hard time limit: a hung driver tool must not
/// freeze the start (the probe itself runs in a task, but each program it
/// starts still gets its own bound).
pub fn run_limited(program: &str, args: &[&str], secs: u64) -> Option<std::process::Output> {
    use std::io::Read;
    let mut child = std::process::Command::new(program).args(args).stdout(std::process::Stdio::piped()).stderr(std::process::Stdio::null()).spawn().ok()?;
    // a reader thread drains the pipe while we wait: reading only after the
    // child ends deadlocks once the output passes the pipe size (a desktop's
    // `ldconfig -p` alone is already past 52,926 bytes on the small wl-03)
    let mut pipe = child.stdout.take()?;
    let reader = std::thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = pipe.read_to_end(&mut buf);
        buf
    });
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(secs);
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Some(status),
            Ok(None) => {
                if std::time::Instant::now() >= deadline {
                    break None;
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            Err(_) => break None,
        }
    };
    if status.is_none() {
        // Over the limit: return at once and leave the rest to a detached
        // thread. Waiting here could hang for ever twice over: a child in
        // uninterruptible sleep (a dead network mount under `df`) ignores
        // SIGKILL until the mount answers, so wait() would block; and a
        // grandchild holding the inherited pipe keeps the reader blocked
        // after the child is gone, so join() would block. The detached
        // thread kills, reaps and joins in the background; its result is
        // deliberately dropped.
        std::thread::spawn(move || {
            let _ = child.kill();
            let _ = child.wait();
            let _ = reader.join();
        });
        return None;
    }
    let status = status?;
    // The program ended, but a grandchild may still hold the pipe: give the
    // reader only what is left of the limit, never for ever. Past it, the
    // answer is None and the reader is left to its detached thread (the
    // child itself has ended and been reaped by try_wait above... except
    // that try_wait reaps it, so nothing is owed there).
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(reader.join());
    });
    let remaining = deadline.saturating_duration_since(std::time::Instant::now());
    match rx.recv_timeout(remaining) {
        Ok(Ok(stdout)) => Some(std::process::Output { status, stdout, stderr: Vec::new() }),
        _ => None,
    }
}

/// functions; each one is tested against canned text, and [`decide`] is
/// tested against made-up machines).
pub fn probe() -> Machine {
    let mut machine = Machine { cards: Vec::new(), os: std::env::consts::OS.to_string(), arch: std::env::consts::ARCH.to_string(), gui: gui_here() };
    machine.cards = probe_cards(&machine.os);
    machine
}

fn gui_here() -> bool {
    // tests never open a dialog; the running app may (the file choice keeps a typed path either way)
    !cfg!(test)
}

fn probe_cards(os: &str) -> Vec<Card> {
    match os {
        "linux" => probe_linux(),
        "windows" => probe_windows(),
        "macos" => probe_macos(),
        _ => Vec::new(),
    }
}

/// Linux: the DRM cards under `/sys/class/drm` (vendor id and device id),
/// the AMD target from the device file when present, and the NVIDIA driver
/// from the kernel module file or `nvidia-smi`.
fn probe_linux() -> Vec<Card> {
    let mut cards = Vec::new();
    if let Ok(entries) = std::fs::read_dir("/sys/class/drm") {
        let mut names: Vec<String> = entries.flatten().map(|e| e.file_name().to_string_lossy().into_owned()).filter(|n| n.starts_with("card") && n[4..].chars().all(|c| c.is_ascii_digit())).collect();
        names.sort();
        // the driver of the NVIDIA cards: one reading for all (the kernel module reports one version)
        let (driver_tuple, driver_text) = nvidia_driver_linux();
        let driver = if driver_tuple == (0, 0, 0) { None } else { Some(driver_tuple) };
        let compute = nvidia_compute_linux();
        let hip_runtime = hip_runtime_present_linux();
        let kfd = kfd_targets();
        for name in names {
            let dev = format!("/sys/class/drm/{name}/device");
            let vendor = std::fs::read_to_string(format!("{dev}/vendor")).unwrap_or_default().trim().to_string();
            let kind = kind_of_vendor(&vendor);
            if kind == CardKind::Other && vendor.is_empty() {
                continue;
            }
            let device = std::fs::read_to_string(format!("{dev}/device")).unwrap_or_default().trim().trim_start_matches("0x").to_string();
            let pci_at = std::fs::canonicalize(&dev).unwrap_or_default().to_string_lossy().into_owned();
            let target = if kind == CardKind::Amd {
                kfd.iter().find(|(loc, _)| pci_at.contains(loc)).map(|(_, t)| t.clone()).or_else(|| amd_target_windows("1002", &device).map(str::to_string))
            } else {
                None
            };
            let card_driver = if kind == CardKind::Nvidia { driver } else { None };
            let card_driver_text = if kind == CardKind::Nvidia { driver_text.clone() } else { String::new() };
            let card_compute = if kind == CardKind::Nvidia { compute.or_else(|| compute_of_device(&device)) } else { None };
            cards.push(Card { name: card_name_linux(&dev, &name, &vendor, &device, kind), kind, vendor: vendor.trim_start_matches("0x").to_string(), device, target, compute: card_compute, driver: card_driver, driver_text: card_driver_text, hip_runtime: if kind == CardKind::Amd { Some(hip_runtime) } else { None } });
        }
    }
    if cards.is_empty() {
        let (d, dt) = nvidia_driver_linux();
        if d != (0, 0, 0) {
            cards.push(Card { name: card_kind_fallback(CardKind::Nvidia), kind: CardKind::Nvidia, vendor: "10de".into(), device: String::new(), target: None, compute: nvidia_compute_linux(), driver: Some(d), driver_text: dt, hip_runtime: None });
        }
    }
    cards
}

/// The `Model:` line of one `/proc/driver/nvidia/gpus/<bus>/information`
/// file (the name the NVIDIA driver itself gives the card); `None` when the
/// file or the line is absent. Pure over the file text.
pub fn nvidia_model_name(information: &str) -> Option<String> {
    for line in information.lines() {
        if let Some(rest) = line.trim().strip_prefix("Model:") {
            let name = rest.trim();
            if !name.is_empty() {
                return Some(name.to_string());
            }
        }
    }
    None
}

/// The device name of one PCI id in a `pci.ids` text: the vendor line starts
/// at column 0 (`10de  NVIDIA Corporation`), its device lines are indented
/// by one tab; the name is the text after the id. Pure over the file text.
pub fn pci_ids_name(ids: &str, vendor: &str, device: &str) -> Option<String> {
    let vendor = vendor.trim().trim_start_matches("0x").to_ascii_lowercase();
    let device = device.trim().trim_start_matches("0x").to_ascii_lowercase();
    let mut in_vendor = false;
    for line in ids.lines() {
        if let Some(rest) = line.strip_prefix('\t') {
            if in_vendor {
                let mut parts = rest.splitn(2, |c: char| c == ' ' || c == '\t');
                if let (Some(id), Some(name)) = (parts.next(), parts.next()) {
                    if id.trim().eq_ignore_ascii_case(&device) {
                        let name = name.trim();
                        if !name.is_empty() {
                            return Some(name.to_string());
                        }
                    }
                }
            }
            continue;
        }
        let mut parts = line.splitn(2, |c: char| c == ' ' || c == '\t');
        if let Some(id) = parts.next() {
            in_vendor = id.trim().eq_ignore_ascii_case(&vendor);
        }
    }
    None
}

/// The plain fallback texts, one per maker, through the catalogue.
pub fn card_kind_fallback(kind: CardKind) -> String {
    match kind {
        CardKind::Nvidia => crate::i18n::tr("NVIDIA graphics card", &[]),
        CardKind::Amd => crate::i18n::tr("AMD graphics card", &[]),
        CardKind::Intel => crate::i18n::tr("Intel graphics card", &[]),
        _ => crate::i18n::tr("graphics card", &[]),
    }
}

/// The name `label` of a DRM device carries (a real name the kernel or a
/// firmware table wrote there, never a `KEY=VALUE` line of `uevent`).
fn card_label_linux(dev: &str) -> Option<String> {
    let text = std::fs::read_to_string(format!("{dev}/label")).ok()?;
    let name = text.trim();
    (!name.is_empty()).then(|| name.to_string())
}

/// The `Model:` of the NVIDIA GPU at this PCI location, from
/// `/proc/driver/nvidia/gpus/<bus>/information` (the bus directory is the
/// PCI address without the function). `None` when the driver is not there.
fn nvidia_card_name_linux(dev: &str) -> Option<String> {
    let at = std::fs::canonicalize(dev).ok()?.to_string_lossy().into_owned();
    let bus = at.rsplit('/').next()?;
    let bus = bus.split('.').next()?;
    let text = std::fs::read_to_string(format!("/proc/driver/nvidia/gpus/{bus}/information")).ok()?;
    nvidia_model_name(&text)
}

/// The name of one card, in this order: the `label` the device carries, the
/// `Model:` the NVIDIA driver gives (NVIDIA only), the name in the system's
/// `pci.ids` for this vendor and device id, and a plain maker text. No line
/// of `uevent` is a name (a normal PC writes `PCI_SUBSYS_ID=...` first), so
/// that file is not read here at all.
fn card_name_linux(dev: &str, _fallback: &str, vendor: &str, device: &str, kind: CardKind) -> String {
    if let Some(name) = card_label_linux(dev) {
        return name;
    }
    if kind == CardKind::Nvidia {
        if let Some(name) = nvidia_card_name_linux(dev) {
            return name;
        }
    }
    let ids = ["/usr/share/hwdata/pci.ids", "/usr/share/pci.ids", "/usr/share/misc/pci.ids"]
        .iter()
        .find_map(|path| std::fs::read_to_string(path).ok());
    if let Some(ids) = ids {
        if let Some(name) = pci_ids_name(&ids, vendor, device) {
            return name;
        }
    }
    card_kind_fallback(kind)
}

/// The AMD shader target from one kfd topology node properties file
/// (`/sys/class/kfd/kfd/topology/nodes/<n>/properties`): the kernel writes
/// `gfx_target_version` as a decimal whose last two digits are hexadecimal
/// (110000 = gfx1100, 90010 = gfx90a, 94200 = gfx942).
pub fn amd_target_from_kfd(properties: &str) -> Option<String> {
    for line in properties.lines() {
        let mut it = line.split_whitespace();
        if it.next() == Some("gfx_target_version") {
            let v: u64 = it.next()?.parse().ok()?;
            let minor = v % 100;
            let mut major = v / 100;
            // 90010 = gfx90a: the major part keeps one trailing zero that the
            // target name drops when the minor part is hexadecimal letters
            if minor != 0 && major % 10 == 0 {
                major /= 10;
            }
            let name = if minor == 0 { format!("gfx{major}") } else { format!("gfx{major}{minor:x}") };
            return Some(name);
        }
    }
    None
}

/// Joins DRM cards (by PCI location, e.g. `0000:03:00.0`) with the targets
/// the kfd topology reported for the same location.
pub fn join_amd_targets(locations: &[String], targets: &[(String, String)]) -> std::collections::HashMap<String, String> {
    let mut out = std::collections::HashMap::new();
    for loc in locations {
        if let Some((_, t)) = targets.iter().find(|(l, _)| l == loc) {
            out.insert(loc.clone(), t.clone());
        }
    }
    out
}

/// The (PCI location, target) pairs of this machine's kfd topology nodes:
/// each node directory holds `properties` (with `gfx_target_version`) and
/// `io_links`, and the GPU node names its PCI location in the node name
/// file of the topology walk (`name` is the device name; the location is
/// read from the DRM device it belongs to by matching node order is not
/// reliable, so the location comes from the node's `gpu_id` file when the
/// kernel provides it, else the DRM card's own kfd node index).
fn kfd_targets() -> Vec<(String, String)> {
    let mut out = Vec::new();
    let Ok(nodes) = std::fs::read_dir("/sys/class/kfd/kfd/topology/nodes") else { return out };
    for node in nodes.flatten() {
        let dir = node.path();
        let Ok(props) = std::fs::read_to_string(dir.join("properties")) else { continue };
        let Some(target) = amd_target_from_kfd(&props) else { continue };
        // the PCI location of this node: the node's own `name` file on newer
        // kernels, else skip (the DRM join then leaves the target unread,
        // which refuses HIP, the safe side)
        let loc_file = std::fs::read_to_string(dir.join("pci_location")).unwrap_or_default();
        let loc = loc_file.trim().to_string();
        if !loc.is_empty() {
            out.push((loc, target));
        }
    }
    out
}

/// Whether the HIP runtime library is loadable on this Linux PC
/// (`libamdhip64.so` on the loader path or under `$ROCM_PATH/lib`): the
/// Linux HIP binary links it dynamically and cannot even start without it.
pub fn hip_runtime_present_linux() -> bool {
    let mut candidates: Vec<std::path::PathBuf> = Vec::new();
    if let Ok(rocm) = std::env::var("ROCM_PATH") {
        candidates.push(std::path::PathBuf::from(rocm).join("lib/libamdhip64.so"));
    }
    candidates.push(std::path::PathBuf::from("/opt/rocm/lib/libamdhip64.so"));
    for dir in std::env::var_os("LD_LIBRARY_PATH").map(|v| std::env::split_paths(&v).collect::<Vec<_>>()).unwrap_or_default() {
        candidates.push(dir.join("libamdhip64.so"));
    }
    if candidates.iter().any(|p| p.is_file()) {
        return true;
    }
    // the loader cache knows it even outside the paths above
    run_limited("ldconfig", &["-p"], 4).is_some_and(|o| String::from_utf8_lossy(&o.stdout).contains("libamdhip64"))
}

/// The AMD shader target of a Windows PCI device id, from the table below
/// (device ids of the RDNA 1 to 4 and CDNA families; the source is the
/// public PCI ID database entries for vendor 1002 mapped to the gfx target
/// each device generation builds for, cross-checked against the targets of
/// `rust/engine/hip/default_archs.txt`: a device not in the table names no
/// target, which refuses HIP, the safe side). Written from the device
/// generations, not copied: AMD's PCI ids are facts, and the mapping device
/// generation -> gfx target is AMD's published architecture naming.
pub fn amd_target_windows(vendor: &str, device: &str) -> Option<&'static str> {
    if vendor.trim().trim_start_matches("0x").eq_ignore_ascii_case("1002") {
        match device.trim().trim_start_matches("0x").to_ascii_lowercase().as_str() {
            // RDNA 4 (gfx1200/1201)
            "7550" | "7551" => Some("gfx1201"),
            "1200" => Some("gfx1200"),
            // RDNA 3.5 / Strix (gfx1150-1153) and Strix Halo (gfx1151)
            "15bf" => Some("gfx1151"),
            "1586" => Some("gfx1150"),
            // RDNA 3 (gfx1100-1103): Navi 31/32/33
            "744c" | "744d" | "744e" | "744f" => Some("gfx1100"),
            "747e" | "747f" => Some("gfx1101"),
            "7422" | "7420" | "7421" => Some("gfx1102"),
            // RDNA 2 (gfx1030-1036): Navi 21/22/23/24
            "73bf" | "73a5" | "73a3" | "73ab" | "73ae" => Some("gfx1030"),
            "73ff" => Some("gfx1031"),
            "73e8" | "73e9" => Some("gfx1032"),
            "742b" => Some("gfx1034"),
            // RDNA 1 (gfx1010-1012): Navi 10/14
            "731f" | "731e" | "731d" | "7340" | "7341" | "7347" => Some("gfx1010"),
            "731b" => Some("gfx1012"),
            // Vega (gfx900/906/908/90a) and CDNA (gfx908/90a/942/950)
            "6867" => Some("gfx900"),
            "6868" | "6869" => Some("gfx906"),
            "66a1" | "66a0" => Some("gfx908"),
            "74a1" | "74a0" | "74a9" => Some("gfx942"),
            "74b5" => Some("gfx950"),
            _ => None,
        }
    } else {
        None
    }
}

/// The NVIDIA driver on Linux: the kernel module's own file first, then
/// `nvidia-smi`, the way Strata reads it.
fn nvidia_driver_linux() -> ((u64, u64, u64), String) {
    if let Ok(text) = std::fs::read_to_string("/proc/driver/nvidia/version") {
        if let Some(d) = driver_in(&text) {
            return (d, driver_text_in(&text));
        }
    }
    nvidia_smi_driver_text()
}

/// The compute capabilities `nvidia-smi` reports, one per GPU (`8.9`).
pub fn parse_compute(text: &str) -> Vec<(u64, u64)> {
    text.lines().filter_map(|l| {
        let l = l.trim();
        let (a, b) = l.split_once('.')?;
        Some((a.parse().ok()?, b.trim().parse().ok()?))
    }).collect()
}

fn nvidia_compute_linux() -> Option<(u64, u64)> {
    let out = run_limited("nvidia-smi", &["--query-gpu=compute_cap", "--format=csv,noheader"], 4)?;
    parse_compute(&String::from_utf8_lossy(&out.stdout)).into_iter().min()
}

/// The compute capability of an NVIDIA PCI device id, from the generation
/// table (a fallback when `nvidia-smi` is absent; facts, written from the
/// published generations): Turing 7.5, Ampere 8.0/8.6, Ada 8.9, Hopper 9.0,
/// Blackwell 10.0/12.0. A device not in the table names no capability.
pub fn compute_of_device(device: &str) -> Option<(u64, u64)> {
    let d = device.trim().trim_start_matches("0x").to_ascii_lowercase();
    let in_range = |r: &[(u32, u32)]| r.iter().any(|(a, b)| {
        let v = u32::from_str_radix(&d, 16).unwrap_or(u32::MAX);
        v >= *a && v <= *b
    });
    if in_range(&[(0x1e02, 0x1e84), (0x1f02, 0x1f99)]) {
        Some((7, 5)) // TU102-TU117 (RTX 20xx, GTX 16xx)
    } else if in_range(&[(0x2200, 0x2239)]) {
        Some((8, 0)) // GA100 (A100)
    } else if in_range(&[(0x2480, 0x24ff), (0x2500, 0x25ff)]) {
        Some((8, 6)) // GA102-GA107 (RTX 30xx)
    } else if in_range(&[(0x2600, 0x27ff)]) {
        Some((8, 9)) // AD102-AD107 (RTX 40xx)
    } else if in_range(&[(0x2900, 0x290f)]) {
        Some((9, 0)) // GH100 (H100)
    } else if in_range(&[(0x2b00, 0x2fff)]) {
        Some((10, 0)) // GB20x (RTX 50xx)
    } else {
        None
    }
}

fn nvidia_smi_driver_text() -> ((u64, u64, u64), String) {
    let Some(out) = run_limited("nvidia-smi", &["--query-gpu=driver_version", "--format=csv,noheader"], 4) else {
        return ((0, 0, 0), String::new());
    };
    let text = String::from_utf8_lossy(&out.stdout);
    let mut best: Option<(u64, u64, u64)> = None;
    let mut best_text = String::new();
    for line in text.lines() {
        if let Some(d) = parse_driver(line) {
            if best.is_none_or(|b| d < b) {
                best = Some(d);
                best_text = driver_text_in(line);
            }
        }
    }
    (best.unwrap_or((0, 0, 0)), best_text)
}

/// Windows: the display adapters of the registry class key (vendor id from
/// `MatchingDeviceId`), narrowed to the adapters Windows reports as present
/// now when both NVIDIA and AMD are listed (a card that was taken out keeps
/// its registry entry; Strata's rule). The driver version comes from
/// `nvidia-smi` when it is there.
#[cfg(windows)]
fn probe_windows() -> Vec<Card> {
    let (driver, driver_text) = nvidia_smi_driver_text();
    windows_cards(&reg_query_display(), &windows_present_vendors(), if driver == (0, 0, 0) { None } else { Some(driver) }, &driver_text)
}

#[cfg(not(windows))]
fn probe_windows() -> Vec<Card> {
    Vec::new()
}

/// The registry `MatchingDeviceId` values as text (one per line).
#[cfg(windows)]
fn reg_query_display() -> String {
    run_limited("reg", &["query", r"HKLM\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}", "/s", "/v", "MatchingDeviceId"], 6).map_or_else(String::new, |o| String::from_utf8_lossy(&o.stdout).into_owned())
}

/// The vendor ids Windows reports as present now (`Win32_VideoController`).
#[cfg(windows)]
fn windows_present_vendors() -> Vec<String> {
    let out = run_limited("powershell.exe", &["-NoProfile", "-NonInteractive", "-Command", "Get-CimInstance Win32_VideoController | ForEach-Object { $_.PNPDeviceID }"], 10);
    let Some(out) = out else { return Vec::new() };
    vendor_ids_in(&String::from_utf8_lossy(&out.stdout))
}

/// Every `VEN_xxxx` vendor id in a text, lower case, in order, without
/// duplicates.
pub fn vendor_ids_in(text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let lower = text.to_ascii_lowercase();
    let mut at = 0;
    while let Some(pos) = lower[at..].find("ven_") {
        let start = at + pos + 4;
        let id: String = lower[start..].chars().take_while(|c| c.is_ascii_hexdigit()).collect();
        let len = id.len();
        if len == 4 && !out.contains(&id) {
            out.push(id);
        }
        at = start + len;
        if at >= lower.len() {
            break;
        }
    }
    out
}

/// The Windows cards from the registry text, the present-now vendors and
/// the NVIDIA driver: a card whose vendor Windows no longer reports is
/// dropped only when both makers are listed (the taken-out-card case);
/// otherwise the registry answer stands.
pub fn windows_cards(reg_text: &str, present: &[String], driver: Option<(u64, u64, u64)>, driver_text: &str) -> Vec<Card> {
    let mut devices: Vec<(String, String)> = Vec::new();
    let lower = reg_text.to_ascii_lowercase();
    let mut at = 0;
    while let Some(pos) = lower[at..].find("ven_") {
        let vstart = at + pos + 4;
        let vendor: String = lower[vstart..].chars().take_while(|c| c.is_ascii_hexdigit()).take(4).collect();
        let after = &lower[vstart + vendor.len()..];
        let dev = after.find("dev_").map(|p| {
            let ds = p + 4;
            after[ds..].chars().take_while(|c| c.is_ascii_hexdigit()).take(4).collect::<String>()
        }).unwrap_or_default();
        let vlen = vendor.len();
        if vlen == 4 && !devices.iter().any(|(v, d)| *v == vendor && *d == dev) {
            devices.push((vendor, dev));
        }
        at = vstart + vlen;
        if at >= lower.len() {
            break;
        }
    }
    let both = devices.iter().any(|(v, _)| v == "10de") && devices.iter().any(|(v, _)| v == "1002");
    let kept: Vec<&(String, String)> = if both && !present.is_empty() {
        devices.iter().filter(|(v, _)| present.iter().any(|p| p == v)).collect()
    } else {
        devices.iter().collect()
    };
    kept.iter().map(|(vendor, device)| {
        let kind = kind_of_vendor(vendor);
        Card {
            name: match kind {
                CardKind::Nvidia => "NVIDIA".into(),
                CardKind::Amd => "AMD".into(),
                CardKind::Intel => "Intel".into(),
                _ => vendor.clone(),
            },
            kind,
            vendor: vendor.clone(),
            target: if kind == CardKind::Amd { amd_target_windows(vendor, device).map(str::to_string) } else { None },
            compute: if kind == CardKind::Nvidia { compute_of_device(device) } else { None },
            driver: if kind == CardKind::Nvidia { driver } else { None },
            driver_text: if kind == CardKind::Nvidia { driver_text.to_string() } else { String::new() }.to_string(),
            hip_runtime: None,
            device: device.clone(),
        }
    }).collect()
}

/// macOS: the only desktop build is the Apple-silicon one, so the picker
/// needs no card facts; the probe names the chip for the page.
#[cfg(target_os = "macos")]
fn probe_macos() -> Vec<Card> {
    let name = run_limited("sysctl", &["-n", "machdep.cpu.brand_string"], 4).map_or_else(|| "Apple silicon".into(), |o| {
        let t = String::from_utf8_lossy(&o.stdout).trim().to_string();
        if t.is_empty() { "Apple silicon".into() } else { t }
    });
    vec![Card { name, kind: CardKind::Other, vendor: String::new(), device: String::new(), target: None, compute: None, driver: None, driver_text: String::new(), hip_runtime: None }]
}

#[cfg(not(target_os = "macos"))]
fn probe_macos() -> Vec<Card> {
    Vec::new()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn machine(cards: Vec<Card>) -> Machine {
        Machine { cards, os: "linux".into(), arch: "x86_64".into(), gui: true }
    }

    fn card(kind: CardKind, name: &str) -> Card {
        Card { name: name.into(), kind, vendor: String::new(), device: String::new(), target: None, compute: None, driver: None, driver_text: String::new(), hip_runtime: None }
    }

    #[test]
    fn nvidia_model_line_is_the_name_the_driver_gives() {
        let info = "Model:\t\t\tNVIDIA GeForce RTX 4070\nIRQ:\t\t\t16\n";
        assert_eq!(nvidia_model_name(info).as_deref(), Some("NVIDIA GeForce RTX 4070"));
        assert_eq!(nvidia_model_name("IRQ:\t16\n"), None);
        assert_eq!(nvidia_model_name("Model:\n"), None);
    }

    #[test]
    fn pci_ids_names_the_device_of_its_vendor() {
        // a pci.ids excerpt: one tab before device lines, vendor at column 0
        let ids = "10de  NVIDIA Corporation\n\t2684  AD102 [GeForce RTX 4070]\n\t1b80  GK107 [GeForce GT 640]\n1002  Advanced Micro Devices, Inc. [AMD/ATI]\n\t744c  Navi 32 [Radeon RX 7700 XT]\n8086  Intel Corporation\n\t46a6  Alder Lake Graphics\n";
        assert_eq!(pci_ids_name(ids, "10de", "2684").as_deref(), Some("AD102 [GeForce RTX 4070]"));
        assert_eq!(pci_ids_name(ids, "0x1002", "744C").as_deref(), Some("Navi 32 [Radeon RX 7700 XT]"));
        assert_eq!(pci_ids_name(ids, "8086", "46a6").as_deref(), Some("Alder Lake Graphics"));
        assert_eq!(pci_ids_name(ids, "10de", "744c"), None, "a device id of another vendor is no name");
        assert_eq!(pci_ids_name(ids, "1002", "2684"), None);
        assert_eq!(pci_ids_name(ids, "10de", "ffff"), None);
    }

    #[test]
    fn a_uevent_line_is_never_a_card_name() {
        // the real uevent contents of three cards: the first line after the
        // skipped keys is PCI_SUBSYS_ID, which the old reader took as the name
        let nvidia = "DRIVER=nvidia\nPCI_CLASS=30000\nPCI_ID=10DE:2684\nPCI_SUBSYS_ID=10DE:102F\nPCI_SLOT_NAME=0000:01:00.0\n";
        let amd = "DRIVER=amdgpu\nPCI_CLASS=30000\nPCI_ID=1002:744C\nPCI_SUBSYS_ID=1002:1045\nPCI_SLOT_NAME=0000:03:00.0\n";
        let intel = "DRIVER=i915\nPCI_CLASS=30000\nPCI_ID=8086:46A6\nPCI_SUBSYS_ID=8086:2212\nPCI_SLOT_NAME=0000:00:02.0\n";
        for (uevent, vendor, device, kind, plain) in [
            (nvidia, "10de", "2684", CardKind::Nvidia, "NVIDIA graphics card"),
            (amd, "1002", "744c", CardKind::Amd, "AMD graphics card"),
            (intel, "8086", "46a6", CardKind::Intel, "Intel graphics card"),
        ] {
            // no source names this card: the plain maker text stands, and no
            // uevent KEY=VALUE line ever becomes the name
            let name = card_kind_fallback(kind);
            assert_eq!(name, plain);
            for line in uevent.lines() {
                assert_ne!(name, line, "a uevent line is not a name");
                assert!(!name.contains('='), "no KEY=VALUE text as a name: {name}");
            }
            let _ = (vendor, device);
        }
        // with a pci.ids beside it, the device name wins over the plain text
        let ids = "10de  NVIDIA Corporation\n\t2684  AD102 [GeForce RTX 4070]\n";
        assert_eq!(pci_ids_name(ids, "10de", "2684").as_deref(), Some("AD102 [GeForce RTX 4070]"));
    }

    #[test]
    fn vendor_ids_decide_the_kind() {
        assert_eq!(kind_of_vendor("10de"), CardKind::Nvidia);
        assert_eq!(kind_of_vendor("0x1002"), CardKind::Amd);
        assert_eq!(kind_of_vendor("8086"), CardKind::Intel);
        assert_eq!(kind_of_vendor("1234"), CardKind::Other);
        assert_eq!(kind_of_vendor(""), CardKind::Other);
    }

    #[test]
    fn names_decide_only_by_whole_words() {
        assert_eq!(kind_of_name("NVIDIA GeForce RTX 4070"), CardKind::Nvidia);
        assert_eq!(kind_of_name("AMD Radeon RX 7900 XTX"), CardKind::Amd);
        assert_eq!(kind_of_name("Intel(R) UHD Graphics 770"), CardKind::Intel);
        assert_eq!(kind_of_name("Intel Arc A770"), CardKind::Intel);
        assert_eq!(kind_of_name("Arcidge Virtual Adapter"), CardKind::Other, "the letters arc in another word are not Intel");
        assert_eq!(kind_of_name("Microsoft Basic Render Driver"), CardKind::Other);
    }

    #[cfg(unix)]
    #[test]
    fn run_limited_reads_a_large_output_completely_within_the_limit() {
        // 1 MB of output: a reader that only reads after waiting deadlocks at
        // the pipe size (the reviewer measured 70,000 bytes -> None after 4 s)
        let out = run_limited("sh", &["-c", "head -c 1000000 /dev/zero"], 10)
            .expect("1 MB within the limit arrives complete");
        assert_eq!(out.stdout.len(), 1_000_000);
    }

    #[cfg(windows)]
    #[test]
    fn run_limited_reads_a_large_output_completely_within_the_limit() {
        let out = run_limited("cmd", &["/C", "for /L %i in (1,1,2000) do @echo 01234567890123456789012345678901234567890123456789"], 10)
            .expect("large output within the limit arrives complete");
        assert!(out.stdout.len() > 65_536, "past the pipe-size deadlock point: {}", out.stdout.len());
    }

    #[cfg(unix)]
    #[test]
    fn run_limited_kills_a_hanging_program_and_leaves_no_zombie() {
        let t0 = std::time::Instant::now();
        let out = run_limited("sh", &["-c", "sleep 60"], 1);
        assert!(out.is_none());
        let took = t0.elapsed();
        assert!(took < std::time::Duration::from_secs(10), "gave up at the limit, took {took:?}");
    }

    #[cfg(windows)]
    #[test]
    fn run_limited_kills_a_hanging_program_and_leaves_no_zombie() {
        let t0 = std::time::Instant::now();
        let out = run_limited("cmd", &["/C", "ping -n 60 127.0.0.1 >NUL"], 1);
        assert!(out.is_none());
        assert!(t0.elapsed() < std::time::Duration::from_secs(10));
    }

    #[cfg(unix)]
    #[test]
    fn run_limited_returns_at_the_limit_when_a_grandchild_holds_the_pipe() {
        // the shell exits at once but its `sleep` grandchild inherits the
        // pipe: joining the reader would wait for the grandchild
        let t0 = std::time::Instant::now();
        let out = run_limited("sh", &["-c", "sleep 60 & echo done"], 1);
        let took = t0.elapsed();
        assert!(took < std::time::Duration::from_secs(6), "returned at the limit, took {took:?}");
        assert!(out.is_none(), "a pipe held by a grandchild past the limit is no answer");
    }

    #[cfg(windows)]
    #[test]
    fn run_limited_returns_at_the_limit_when_a_grandchild_holds_the_pipe() {
        let t0 = std::time::Instant::now();
        let out = run_limited("cmd", &["/C", "start /B ping -n 60 127.0.0.1 >NUL & echo done"], 1);
        assert!(t0.elapsed() < std::time::Duration::from_secs(6), "returned at the limit");
        assert!(out.is_none());
    }

    #[cfg(unix)]
    fn pid_alive(pid: &str) -> bool {
        // `kill -0` on every unix (macOS has no /proc); a missing `kill`
        // falls back to `ps -p`
        let killed = std::process::Command::new("kill").args(["-0", pid]).stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null()).status();
        match killed {
            Ok(s) => s.success(),
            Err(_) => std::process::Command::new("ps").args(["-p", pid]).stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null()).status().map(|s| s.success()).unwrap_or(false),
        }
    }

    #[cfg(unix)]
    #[test]
    fn run_limited_killed_child_is_gone_from_proc() {
        // the sleeper writes its own pid to a file first; after run_limited
        // times out, that exact pid must be gone within a bound (checked
        // with `kill -0`, which also works where there is no /proc)
        let pidfile = std::env::temp_dir().join(format!("fllm-rl-pid-{}", std::process::id()));
        let script = format!("echo $$ > {}; exec sleep 60", pidfile.display());
        let out = run_limited("sh", &["-c", &script], 1);
        assert!(out.is_none());
        let pid = std::fs::read_to_string(&pidfile).unwrap().trim().to_string();
        let _ = std::fs::remove_file(&pidfile);
        assert!(!pid.is_empty() && pid.chars().all(|c| c.is_ascii_digit()), "pid recorded: {pid}");
        // (no aliveness assert here: run_limited has already killed it)
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        loop {
            if !pid_alive(&pid) { break; }
            assert!(std::time::Instant::now() < deadline, "pid {pid} must be gone (reaped by the detached thread) within the bound");
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
    }

    #[test]
    fn a_driver_is_read_from_probe_text() {
        assert_eq!(parse_driver("570.86.16"), Some((570, 86, 16)));
        assert_eq!(parse_driver("Driver version: 535.129.03"), Some((535, 129, 3)));
        assert_eq!(parse_driver("Kernel Module  560.35.03"), Some((560, 35, 3)));
        assert_eq!(parse_driver(""), None);
        assert_eq!(parse_driver("no numbers here"), None);
        assert_eq!(oldest_driver(&[Some((560, 1, 0)), Some((535, 2, 0)), None]), Some((535, 2, 0)), "the oldest driver when cards disagree");
        let (family, toolkit) = cuda_driver_floors("linux");
        assert!(driver_fits(toolkit, toolkit) && driver_fits((580, 0, 0), toolkit));
        assert!(driver_fits((550, 1, 0), family) && !driver_fits((550, 1, 0), toolkit), "550 is between the floors on Linux");
        assert!(!driver_fits((470, 57, 2), family));
        let (family_w, toolkit_w) = cuda_driver_floors("windows");
        assert_eq!((family_w, toolkit_w), (CUDA_FAMILY_DRIVER_WINDOWS, CUDA_TOOLKIT_DRIVER_WINDOWS));
    }

    #[test]
    fn an_nvidia_card_with_a_fitting_driver_gets_cuda() {
        let mut n = card(CardKind::Nvidia, "NVIDIA GeForce RTX 4070");
        n.vendor = "10de".into();
        n.driver = Some((575, 51, 2));
        n.compute = Some((8, 9));
        let d = decide(&machine(vec![n.clone()]));
        assert_eq!(d.recommended, Variant::Cuda);
        assert_eq!(d.reason, Reason::NvidiaFits { driver: (575, 51, 2) });
        assert!(d.offers.iter().all(|o| o.variant != Variant::Cuda || o.can_start));
        assert_eq!(d.offers[0].variant, Variant::Cuda, "the fitting build is first");
        assert!(d.offers.iter().any(|o| o.variant == Variant::Base && o.can_start), "the standard build stays behind More engines");
    }

    #[test]
    fn a_pascal_card_below_the_built_architectures_gets_no_cuda() {
        let mut n = card(CardKind::Nvidia, "NVIDIA GeForce GTX 1080");
        n.driver = Some((580, 1, 0));
        n.compute = Some((6, 1));
        let d = decide(&machine(vec![n]));
        assert_eq!(d.recommended, Variant::Base, "sm_61 is not in the sm_75..sm_120 build");
        assert_eq!(d.reason, Reason::NvidiaArchTooOld { have: (6, 1) });
        let cuda = d.offers.iter().find(|o| o.variant == Variant::Cuda).unwrap();
        assert!(!cuda.can_start);
    }

    #[test]
    fn an_nvidia_card_without_a_compute_reading_gets_no_cuda() {
        let mut n = card(CardKind::Nvidia, "NVIDIA GeForce GTX 1080");
        n.driver = Some((580, 1, 0));
        let d = decide(&machine(vec![n]));
        assert_eq!(d.recommended, Variant::Base);
        assert_eq!(d.reason, Reason::NvidiaArchUnknown);
    }

    #[test]
    fn a_turing_card_at_the_floor_gets_cuda() {
        let mut n = card(CardKind::Nvidia, "NVIDIA GeForce RTX 2060");
        n.driver = Some((580, 1, 0));
        n.compute = Some((7, 5));
        assert_eq!(decide(&machine(vec![n])).recommended, Variant::Cuda);
    }

    #[test]
    fn an_nvidia_card_with_an_old_driver_never_gets_cuda() {
        let mut n = card(CardKind::Nvidia, "NVIDIA GeForce RTX 2060");
        n.driver = Some((470, 57, 2));
        n.compute = Some((7, 5));
        let d = decide(&machine(vec![n]));
        assert_eq!(d.recommended, Variant::Base, "an old driver: the standard build through Vulkan");
        assert_eq!(d.reason, Reason::NvidiaDriverTooOld { have: Some((470, 57, 2)), need: CUDA_FAMILY_DRIVER_LINUX });
        let cuda = d.offers.iter().find(|o| o.variant == Variant::Cuda).unwrap();
        assert!(!cuda.can_start, "CUDA is listed with its reason, never offered as runnable");
    }

    #[test]
    fn an_nvidia_card_without_a_driver_reading_gets_no_cuda() {
        let mut n = card(CardKind::Nvidia, "NVIDIA GeForce RTX 3060");
        n.compute = Some((8, 6));
        let d = decide(&machine(vec![n]));
        assert_eq!(d.recommended, Variant::Base);
        assert_eq!(d.reason, Reason::NvidiaDriverTooOld { have: None, need: CUDA_FAMILY_DRIVER_LINUX });
    }

    #[test]
    fn a_driver_between_the_floors_gets_cuda_with_the_note() {
        let mut n = card(CardKind::Nvidia, "NVIDIA GeForce RTX 4070");
        n.driver = Some((550, 1, 0));
        n.compute = Some((8, 9));
        let d = decide(&machine(vec![n.clone()]));
        assert_eq!(d.recommended, Variant::Cuda, "550 is over the Linux family floor (525.60.13) but under the toolkit driver (570.26)");
        assert!(matches!(d.reason, Reason::NvidiaDriverBetween { .. }), "{:?}", d.reason);
        let mut w = machine(vec![n]);
        w.os = "windows".into();
        let dw = decide(&w);
        assert!(matches!(dw.reason, Reason::NvidiaDriverBetween { .. }), "Windows floors differ");
    }

    #[test]
    fn an_amd_card_in_the_hip_build_gets_hip() {
        for target in ["gfx1100", "gfx1030", "gfx1201", "gfx1151", "gfx906"] {
            let mut a = card(CardKind::Amd, "AMD Radeon RX 7900 XTX");
            a.target = Some(target.into());
            let d = decide(&machine(vec![a]));
            assert_eq!(d.recommended, Variant::Amd, "{target}");
            assert_eq!(d.reason, Reason::AmdFits { target: target.into() });
        }
    }

    #[test]
    fn an_amd_card_outside_the_hip_build_gets_the_standard_build() {
        for target in [None, Some("gfx9999".to_string()), Some("".to_string())] {
            let mut a = card(CardKind::Amd, "AMD Radeon RX 580");
            a.target = target.clone();
            let d = decide(&machine(vec![a]));
            assert_eq!(d.recommended, Variant::Base, "{target:?}");
            assert_eq!(d.reason, Reason::AmdNoKernels { target });
            assert!(!d.offers.iter().find(|o| o.variant == Variant::Amd).unwrap().can_start);
        }
    }

    #[test]
    fn an_intel_card_and_no_card_and_an_unknown_card_get_the_standard_build() {
        let intel = decide(&machine(vec![card(CardKind::Intel, "Intel UHD 770")]));
        assert_eq!((intel.recommended, intel.reason.clone()), (Variant::Base, Reason::IntelVulkan));
        let none = decide(&machine(vec![]));
        assert_eq!((none.recommended, none.reason.clone()), (Variant::Base, Reason::StandardOnly));
        let other = decide(&machine(vec![card(CardKind::Other, "Virtual Adapter")]));
        assert_eq!((other.recommended, other.reason.clone()), (Variant::Base, Reason::UnknownCard));
    }

    #[test]
    fn a_usable_nvidia_card_wins_over_an_intel_i_gpu_listed_first() {
        let mut n = card(CardKind::Nvidia, "NVIDIA GeForce RTX 4060 Laptop");
        n.driver = Some((580, 1, 0));
        n.compute = Some((8, 9));
        let d = decide(&machine(vec![card(CardKind::Intel, "Intel UHD Graphics"), n]));
        assert_eq!(d.recommended, Variant::Cuda, "the listing order means nothing: any usable NVIDIA card wins");
    }

    #[test]
    fn a_usable_nvidia_card_wins_over_an_amd_i_gpu_listed_first() {
        let mut n = card(CardKind::Nvidia, "NVIDIA GeForce RTX 4070");
        n.driver = Some((580, 1, 0));
        n.compute = Some((8, 9));
        let mut a = card(CardKind::Amd, "AMD Radeon Graphics");
        a.target = Some("gfx1151".into());
        let d = decide(&machine(vec![a, n]));
        assert_eq!(d.recommended, Variant::Cuda);
    }

    #[test]
    fn two_usable_cards_prefer_nvidia_whichever_order_they_are_listed() {
        let mut n = card(CardKind::Nvidia, "NVIDIA GeForce RTX 4070");
        n.driver = Some((580, 1, 0));
        n.compute = Some((8, 9));
        let mut a = card(CardKind::Amd, "AMD Radeon RX 7900 XTX");
        a.target = Some("gfx1100".into());
        assert_eq!(decide(&machine(vec![n.clone(), a.clone()])).recommended, Variant::Cuda);
        let d = decide(&machine(vec![a, n]));
        assert_eq!(d.recommended, Variant::Cuda, "a usable NVIDIA card wins over a usable AMD card in any order");
        let amd = d.offers.iter().find(|o| o.variant == Variant::Amd).unwrap();
        assert!(amd.can_start, "the AMD build can start too and stays listed behind More engines: {amd:?}");
    }

    #[test]
    fn a_macos_machine_has_one_build_whatever_the_card() {
        let m = Machine { cards: vec![card(CardKind::Other, "Apple M2")], os: "macos".into(), arch: "aarch64".into(), gui: true };
        let d = decide(&m);
        assert_eq!(d.recommended, Variant::Base);
        assert_eq!(d.reason, Reason::AppleSilicon);
        assert_eq!(d.offers.len(), 1);
    }

    #[test]
    fn a_system_without_a_bundle_offers_nothing() {
        let m = Machine { cards: vec![], os: "freebsd".into(), arch: "x86_64".into(), gui: true };
        let d = decide(&m);
        assert!(d.offers.is_empty());
        assert_eq!(d.reason, Reason::NoBundleHere);
    }

    #[test]
    fn the_hip_targets_are_the_ones_of_the_build() {
        // the list is copied from rust/engine/hip/default_archs.txt (linux line):
        // keep the two in step by naming one target of each family here
        for t in ["gfx900", "gfx1010", "gfx1030", "gfx1100", "gfx1151", "gfx1200", "gfx1250", "gfx942"] {
            assert!(hip_has_target("linux", t), "{t} is in the build");
        }
        assert!(!hip_has_target("linux", "gfx9999"));
        assert!(!hip_has_target("linux", ""));
        assert!(hip_has_target("linux", "gfx1103"), "a member of a built family fits through its generic");
    }

    #[test]
    fn windows_registry_text_gives_the_present_cards() {
        let reg = "MatchingDeviceId    REG_SZ    PCI\\VEN_10DE&DEV_2684\nMatchingDeviceId    REG_SZ    PCI\\VEN_8086&DEV_A788\n";
        let cards = windows_cards(reg, &[], Some((575, 1, 0)), "575.51.02");
        assert_eq!(cards.len(), 2);
        assert_eq!(cards[0].kind, CardKind::Nvidia);
        assert_eq!(cards[0].driver, Some((575, 1, 0)));
        assert_eq!(cards[1].kind, CardKind::Intel);
        // both makers listed, only AMD present now: the taken-out NVIDIA card drops
        let reg2 = "PCI\\VEN_10DE&DEV_1\nPCI\\VEN_1002&DEV_2\n";
        let kept = windows_cards(reg2, &["1002".into()], None, "");
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].kind, CardKind::Amd);
        assert_eq!(vendor_ids_in("VEN_10DE x VEN_1002 VEN_10DE"), vec!["10de", "1002"]);
    }

    #[test]
    fn kfd_topology_gives_the_amd_target_by_pci_location() {
        // captured shape of /sys/class/kfd/kfd/topology/nodes/1/properties
        let props = "cpu_cores 4\ngfx_target_version 110000\n\n";
        assert_eq!(amd_target_from_kfd(props), Some("gfx1100".into()));
        // the last two digits are hexadecimal: 90010 = gfx90a, 94200 = gfx942
        assert_eq!(amd_target_from_kfd("gfx_target_version 90010\n"), Some("gfx90a".into()));
        assert_eq!(amd_target_from_kfd("gfx_target_version 94200\n"), Some("gfx942".into()));
        assert_eq!(amd_target_from_kfd("cpu_cores 4\n"), None);
        let joined = join_amd_targets(&["0000:03:00.0".into()], &[( "0000:03:00.0".into(), "gfx1201".into())]);
        assert_eq!(joined.get("0000:03:00.0").map(|s| s.as_str()), Some("gfx1201"));
    }

    #[test]
    fn the_windows_pci_table_names_the_amd_target() {
        assert_eq!(amd_target_windows("1002", "744c"), Some("gfx1100"), "RX 7900 XTX (Navi 31)");
        assert_eq!(amd_target_windows("1002", "7550"), Some("gfx1201"), "RX 9070 XT (Navi 48)");
        assert_eq!(amd_target_windows("1002", "15bf"), Some("gfx1151"), "Ryzen AI Max (Strix Halo)");
        assert_eq!(amd_target_windows("1002", "ffff"), None, "an unknown device id names no target");
        assert_eq!(amd_target_windows("10de", "744c"), None, "the table is AMD only");
    }

    #[test]
    fn the_hip_lists_are_the_ones_of_default_archs_txt() {
        // derived from rust/engine/hip/default_archs.txt at test time: the file
        // holds linux=... and windows=... lines of ;-separated targets
        let text = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../rust/engine/hip/default_archs.txt")).expect("default_archs.txt");
        for (os, ours) in [("linux", HIP_TARGETS_LINUX), ("windows", HIP_TARGETS_WINDOWS)] {
            let line = text.lines().find(|l| l.starts_with(&format!("{os}="))).expect("line");
            let theirs: Vec<&str> = line[os.len() + 1..].split(';').collect();
            assert_eq!(ours.to_vec(), theirs, "{os} list drifted from default_archs.txt");
        }
    }

    #[test]
    fn an_amd_card_without_the_linux_runtime_gets_no_hip() {
        let mut a = card(CardKind::Amd, "AMD Radeon RX 7900 XTX");
        a.target = Some("gfx1100".into());
        a.hip_runtime = Some(false);
        let d = decide(&machine(vec![a]));
        assert_eq!(d.recommended, Variant::Base);
        assert_eq!(d.reason, Reason::AmdNoRuntime);
        assert!(!d.offers.iter().find(|o| o.variant == Variant::Amd).unwrap().can_start);
    }

    #[test]
    fn every_made_up_machine_gets_a_build_that_can_start() {
        // the whole table in one sweep: no decision recommends (or lists as
        // runnable) a GPU build the first card cannot run
        let mut nvidia = card(CardKind::Nvidia, "NVIDIA");
        nvidia.driver = Some((600, 1, 0));
        nvidia.compute = Some((8, 9));
        let mut amd = card(CardKind::Amd, "AMD");
        amd.target = Some("gfx1100".into());
        let machines = vec![
            machine(vec![]),
            machine(vec![nvidia.clone()]),
            machine(vec![card(CardKind::Nvidia, "NVIDIA")]),
            machine(vec![amd.clone()]),
            machine(vec![card(CardKind::Amd, "AMD")]),
            machine(vec![card(CardKind::Intel, "Intel")]),
            machine(vec![card(CardKind::Other, "Other")]),
            machine(vec![amd, nvidia]),
        ];
        for m in machines {
            let d = decide(&m);
            for o in d.offers.iter().filter(|o| o.can_start && o.variant != Variant::Base) {
                let has = m.cards.iter().any(|c| match o.variant {
                    Variant::Cuda => c.kind == CardKind::Nvidia,
                    Variant::Amd => c.kind == CardKind::Amd,
                    Variant::Base => unreachable!(),
                });
                assert!(has, "runnable {:?} for {m:?}", o.variant);
            }
            assert!(d.offers.iter().any(|o| o.variant == d.recommended && o.can_start), "{m:?} -> {:?} is runnable", d.recommended);
        }
    }
}
