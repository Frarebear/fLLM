//! Every visible string of the first-start engine page (`firststart.rs`), one
//! function per string. A sibling task adds translations at the same time, so
//! the page words live only here: a translation wraps these functions, it does
//! not hunt for sentences through the page code. English is the source.

/// The heading of the page.
pub fn welcome_title() -> &'static str {
    "Welcome to fLLM"
}

/// While the graphics card is looked at.
pub fn looking() -> &'static str {
    "Looking at your graphics card ..."
}

/// The label over the card that was found.
pub fn found_card_label() -> &'static str {
    "Your graphics card:"
}

/// The note when more than one card was found: the recommendation is for the
/// first one; the rest stays reachable behind *More engines*.
pub fn multi_card_note(cards: usize) -> String {
    format!("{cards} cards were found. The recommended engine is for the first one listed; the others are behind More engines.")
}

/// No card the picker knows: the standard engine in the installer is the answer.
pub fn no_card() -> &'static str {
    "fLLM did not recognize a supported graphics card. The standard engine (CPU and Vulkan) in this installation is enough for this PC."
}

/// Over the recommended engine.
pub fn recommended_title() -> &'static str {
    "Recommended engine"
}

/// The sentence that names the download.
pub fn needs_download() -> &'static str {
    "To run models on your graphics card, fLLM needs one download:"
}

/// The same line when no graphics card was found: no card is promised.
pub fn needs_download_no_card() -> &'static str {
    "To run models, fLLM needs one download:"
}

/// The offer line's size part, from the release (the name stands before it).
pub fn engine_offer(megabytes: f64) -> String {
    format!("{megabytes:.1} MB")
}

/// Re-checks the free space after the user freed some.
pub fn check_again() -> &'static str {
    "Check again"
}

/// Why this PC cannot start an engine build, in the words of the decision.
pub fn cannot_start_reason(variant: crate::selfupdate::Variant, reason: &crate::gpudetect::Reason) -> String {
    use crate::gpudetect::Reason as R;
    match reason {
        R::AmdNoKernels { .. } => "no AMD card this build fits".into(),
        R::AmdNoRuntime => "the ROCm runtime is missing".into(),
        R::NvidiaDriverTooOld { need, .. } => format!("driver too old, needs {}.{}.{}", need.0, need.1, need.2),
        R::NvidiaArchTooOld { .. } => "the card is too old for this build (needs Turing or newer)".into(),
        R::StandardOnly => match variant {
            crate::selfupdate::Variant::Amd => "no AMD card found".into(),
            crate::selfupdate::Variant::Cuda => "no NVIDIA card found".into(),
            crate::selfupdate::Variant::Base => "this PC cannot start it".into(),
        },
        R::NvidiaArchUnknown | R::UnknownCard | R::NoBundleHere => "no fitting graphics card found".into(),
        R::AppleSilicon => "this build is not for Apple silicon".into(),
        _ => "this PC cannot start it".into(),
    }
}

/// Where it comes from and what happens with a wrong file.
pub fn checked_note() -> &'static str {
    "It comes from the fLLM release and is checked against its checksum before it is used. Your models and chats are never touched by it."
}

/// The NVIDIA driver fits the CUDA build.
pub fn driver_fits(driver: &str) -> String {
    format!("Driver {driver} fits this CUDA build.")
}

/// The NVIDIA driver version could not be read on this PC.
pub fn driver_unknown() -> &'static str {
    "The NVIDIA driver version could not be read here, so the CUDA engine can only be offered when the driver is known to fit."
}

/// The NVIDIA driver is older than the CUDA build needs.
pub fn driver_too_old(have: &str, need: &str) -> String {
    format!("Driver {have} is too old for this CUDA build (it needs {need} or newer). Update the NVIDIA driver, or use the standard engine through Vulkan.")
}

/// An NVIDIA card is there but no driver answers.
pub fn driver_missing() -> &'static str {
    "No NVIDIA driver was found. Install the NVIDIA driver and try again, or use the standard engine through Vulkan."
}

/// The AMD card's target is not in the HIP build.
pub fn amd_not_built(target: &str) -> String {
    format!("This HIP build has no kernels for {target} cards. The standard engine through Vulkan drives this card.")
}

/// The download button of the recommended engine.
pub fn download_engine() -> &'static str {
    "Download the engine"
}

/// The download button of an engine behind *More engines*.
pub fn download() -> &'static str {
    "Download"
}

/// Opens the list of the other engines.
pub fn more_engines() -> &'static str {
    "More engines"
}

/// Closes the list of the other engines.
pub fn fewer_engines() -> &'static str {
    "Fewer engines"
}

/// The offline path: a file the user downloaded elsewhere.
pub fn have_file() -> &'static str {
    "I already have the file ..."
}

/// Continues to the app.
pub fn continue_app() -> &'static str {
    "Continue"
}

/// Leaves the page with the engine that is installed now.
pub fn continue_without() -> &'static str {
    "Continue without a download"
}

/// Reads the card and the release again.
pub fn try_again() -> &'static str {
    "Try again"
}

/// Stops the download; the bytes written so far stay.
pub fn pause() -> &'static str {
    "Pause"
}

/// Goes on with a paused or broken download.
pub fn resume() -> &'static str {
    "Resume"
}

/// Gives a download up; the part file goes.
pub fn cancel_download() -> &'static str {
    "Cancel"
}

/// The heading while the engine comes down.
pub fn downloading() -> &'static str {
    "Downloading the engine"
}

/// The progress line: how much of how much, in percent.
pub fn progress_line(written_mb: f64, total_mb: f64, percent: u64) -> String {
    format!("{written_mb:.1} MB of {total_mb:.1} MB ({percent} %)")
}

/// Under the bar while paused or after the window was closed.
pub fn paused_line() -> &'static str {
    "Paused. You can close fLLM; the download picks up where it stopped."
}

/// While the checksum is compared.
pub fn verifying() -> &'static str {
    "Checking the download ..."
}

/// While the bundle is unpacked.
pub fn unpacking() -> &'static str {
    "Unpacking the engine ..."
}

/// While the new engine is started once on a side port.
pub fn testing() -> &'static str {
    "Starting the new engine once to check it ..."
}

/// While the stage goes into the engine folder.
pub fn installing() -> &'static str {
    "Putting the engine in place ..."
}

/// The heading when the new engine answered.
pub fn ready_title() -> &'static str {
    "The engine is ready."
}

/// The line under the ready heading.
pub fn ready_line() -> &'static str {
    "The app now starts this engine. You can change it later in Settings, Desktop app."
}

/// The download server could not be reached.
pub fn offline_body() -> &'static str {
    "fLLM could not reach the download server. Check your connection and try again, or download the engine file on another PC and choose it here."
}

/// The release has no bundle for this system and build.
pub fn no_release_body() -> &'static str {
    "This release has no engine bundle for this system. Try again later, or choose a downloaded file."
}

/// The download list could not be read (not the offline case).
pub fn error_body() -> &'static str {
    "fLLM could not read the download list, so it cannot pick an engine yet. Press Try again, or choose a downloaded file below."
}

/// The disclosure of the raw reason under an error.
pub fn details() -> &'static str {
    "Details"
}

/// Not enough room for the download and its unpacked copy.
pub fn no_space(need_mb: f64, free_mb: f64) -> String {
    format!("The engine needs about {need_mb:.1} MB of free space and only {free_mb:.1} MB is free. Free some space, then try again.")
}

/// The file is not the one the release published.
pub fn wrong_checksum() -> &'static str {
    "The file does not match the checksum of the release, so it was thrown away. Download it again, or choose another file."
}

/// The download broke off in the middle.
pub fn broken_download() -> &'static str {
    "The download broke off. Resume picks it up where it stopped."
}

/// The server sent more bytes than the release says the file has.
pub fn size_lie() -> &'static str {
    "The download sent more bytes than the release says. It was thrown away."
}

/// The heading of the file choice.
pub fn file_title() -> &'static str {
    "Choose the engine file you downloaded"
}

/// What kind of file the choice wants.
pub fn file_hint() -> &'static str {
    "It must be the desktop bundle of this release (a .zip on Windows, a .tar.gz on Linux and macOS). It is checked before it is used."
}

/// The chosen file is not a bundle of this release.
pub fn file_wrong_kind() -> &'static str {
    "That file is not a desktop bundle of this release."
}

/// The path box of the file choice is empty.
pub fn file_empty() -> &'static str {
    "Choose a file first."
}

/// The engine that is installed now.
pub fn current_engine(name: &str) -> String {
    format!("Currently installed: {name}")
}

/// The installed engine already fits this card: nothing to download.
pub fn already_fits() -> &'static str {
    "The installed engine already fits this card."
}

/// The heading of the list behind *More engines*.
pub fn other_engines() -> &'static str {
    "Other engines"
}

/// The text path box exists so the choice also works where no file dialog is
/// wired (tests, and systems without one): the label says what to type.
pub fn file_path_label() -> &'static str {
    "Path of the downloaded file:"
}

/// The new engine did not answer on the side port; the old one stays.
pub fn test_failed() -> &'static str {
    "The new engine did not answer when it was started to check it, so the engine that was installed stays in place."
}

/// The HIP build carries kernels for this AMD target.
pub fn amd_fits(target: &str) -> String {
    format!("HIP kernels for {target} are in this build.")
}

/// Intel cards run through Vulkan in the standard engine.
pub fn intel_vulkan() -> &'static str {
    "Intel cards run through Vulkan in the standard engine."
}

/// The Mac build is the only desktop build for Apple silicon.
pub fn apple_only() -> &'static str {
    "The Mac build is the only desktop build for Apple silicon."
}

/// The forced build of the environment.
pub fn forced(variant: &str) -> String {
    format!("Forced by FLLM_ENGINE_VARIANT: {variant}.")
}

/// The driver is between the family floor and the toolkit driver: CUDA is
/// offered, but the note says it is tried first (probe start decides).
pub fn driver_between(have: &str, recommended: &str) -> String {
    format!("Driver {have} is older than the driver this CUDA build was made with ({recommended} or newer), but new enough for CUDA 12 on this card. The engine is tried once before anything is replaced.")
}

/// The card is below sm_75 (Pascal/Volta): not in the CUDA build of the release.
pub fn arch_too_old(have: &str) -> String {
    format!("This card (compute capability {have}) is below the architectures of the CUDA build (sm_75 and newer; Pascal and Volta cards are not in it). The standard engine through Vulkan runs this card.")
}

/// The compute capability could not be read: CUDA is not offered.
pub fn arch_unknown() -> &'static str {
    "The compute capability of the NVIDIA card could not be read, so the CUDA engine cannot be promised for it. The standard engine through Vulkan runs this card."
}

/// The HIP runtime library is missing (Linux): the HIP engine cannot start.
pub fn amd_no_runtime() -> &'static str {
    "This HIP engine needs the ROCm runtime (libamdhip64), which was not found on this PC. Install ROCm, or use the standard engine through Vulkan."
}

/// No checksum beside the file and none pasted: the origin was not checked.
pub fn origin_unchecked() -> &'static str {
    "No checksum file lies beside this file and none was pasted, so its origin was not checked."
}

/// The button that confirms an unchecked file.
pub fn use_unchecked() -> &'static str {
    "Use this file without a checksum check"
}

/// The label of the pasted-sum box.
pub fn pasted_sum_label() -> &'static str {
    "Checksum from the release page (optional):"
}

/// Opens the file dialog of the chosen-file page.
pub fn choose_file() -> &'static str {
    "Choose file ..."
}

/// The probe engine does not see a device of the wanted backend.
pub fn probe_no_card(what: &str, devices: &str) -> String {
    format!("The new engine started but does not see a {what} card (it reports: {devices}), so it was not installed. The engine that was installed stays in place.")
}

/// The probe engine sees the card but its GPU check did not compute there.
pub fn probe_no_compute(what: &str) -> String {
    format!("The new engine sees the card but its check computation on the {what} device did not run, so it was not installed. The engine that was installed stays in place.")
}


/// The Settings card of the engine in use.
pub fn engine_card_title() -> &'static str {
    "Engine"
}

/// The engine in use line (build and version).
pub fn engine_in_use(build: &str, version: &str) -> String {
    format!("{build} engine, version {version}")
}

/// The engine beside the app (no stored download).
pub fn engine_bundled() -> &'static str {
    "the engine of this installation"
}

/// Reopens the engine page (change engine).
pub fn change_engine() -> &'static str {
    "Change engine ..."
}

/// Puts the previous engine back (rollback of a pending swap).
pub fn engine_rollback() -> &'static str {
    "Back to the previous engine"
}

/// Keeps the swapped engine (the previous files go).
pub fn engine_keep() -> &'static str {
    "Keep this engine"
}

/// The human name of an engine build (never a file name).
pub fn engine_name(variant: crate::selfupdate::Variant) -> &'static str {
    match variant {
        crate::selfupdate::Variant::Base => "Standard engine (CPU and Vulkan)",
        crate::selfupdate::Variant::Cuda => "NVIDIA (CUDA)",
        crate::selfupdate::Variant::Amd => "AMD (HIP)",
    }
}

/// The button that uses the chosen file.
pub fn use_file() -> &'static str {
    "Use this file"
}

/// Keeps the swapped-in engine.
pub fn swap_keep() -> &'static str {
    "Keep the new engine"
}

/// Puts the previous engine back.
pub fn swap_back() -> &'static str {
    "Go back to the previous engine"
}


/// The swap page's one sentence, first part: what happened, in the past tense.
pub fn swap_sentence(variant: crate::selfupdate::Variant, to_version: &str) -> String {
    format!("The new engine {} {} is installed.", engine_name(variant), to_version)
}

/// The swap page's second sentence while the started engine has not
/// answered yet: the previous engine is still there to go back to.
pub fn swap_not_answered() -> &'static str {
    "It has not answered yet, so the previous engine is still the safe one."
}

/// The swap page's second sentence once the started engine answered: the
/// swap is confirmed by the answer, and keeping or going back decides it.
pub fn swap_answered() -> &'static str {
    "It answered just now, so this swap is confirmed. Keep it, or go back to the previous engine."
}

