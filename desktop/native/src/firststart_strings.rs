//! Every visible string of the first-start engine page (`firststart.rs`), one
//! function per string. A sibling task adds translations at the same time, so
//! the page words live only here: a translation wraps these functions, it does
//! not hunt for sentences through the page code. English is the source.

/// The heading of the page.
pub fn welcome_title() -> String {
    crate::i18n::tr("Welcome to fLLM", &[])
}
/// While the graphics card is looked at.
pub fn looking() -> String {
    crate::i18n::tr("Looking at your graphics card ...", &[])
}
/// The label over the card that was found.
pub fn found_card_label() -> String {
    crate::i18n::tr("Your graphics card:", &[])
}
/// The note when more than one card was found: the recommendation is for the
/// first one; the rest stays reachable behind *More engines*.
pub fn multi_card_note(cards: usize) -> String {
    crate::i18n::tr("{0} cards were found. The recommended engine is for the first one listed; the others are behind More engines.", &[crate::i18n::format_number(crate::i18n::current(), cards as i64)])
}
/// No card the picker knows: the standard engine in the installer is the answer.
pub fn no_card() -> String {
    crate::i18n::tr("fLLM did not recognize a supported graphics card. The standard engine (CPU and Vulkan) in this installation is enough for this PC.", &[])
}
/// Over the recommended engine.
pub fn recommended_title() -> String {
    crate::i18n::tr("Recommended engine", &[])
}
/// The sentence that names the download.
pub fn needs_download() -> String {
    crate::i18n::tr("To run models on your graphics card, fLLM needs one download:", &[])
}
/// The same line when no graphics card was found: no card is promised.
pub fn needs_download_no_card() -> String {
    crate::i18n::tr("To run models, fLLM needs one download:", &[])
}
/// The offer line's size part, from the release (the name stands before it).
pub fn engine_offer(megabytes: f64) -> String {
    crate::i18n::tr("{0} MB", &[crate::i18n::format_fixed(crate::i18n::current(), megabytes, 1)])
}
/// Re-checks the free space after the user freed some.
pub fn check_again() -> String {
    crate::i18n::tr("Check again", &[])
}
/// Why this PC cannot start an engine build, in the words of the decision.
pub fn cannot_start_reason(variant: crate::selfupdate::Variant, reason: &crate::gpudetect::Reason) -> String {
    use crate::gpudetect::Reason as R;
    match reason {
        R::AmdNoKernels { .. } => crate::i18n::tr("no AMD card this build fits", &[]),
        R::AmdNoRuntime => crate::i18n::tr("the ROCm runtime is missing", &[]),
        R::NvidiaDriverTooOld { need, .. } => crate::i18n::tr("driver too old, needs {0}.{1}.{2}", &[need.0.to_string(), need.1.to_string(), need.2.to_string()]),
        R::NvidiaArchTooOld { .. } => crate::i18n::tr("the card is too old for this build (needs Turing or newer)", &[]),
        R::StandardOnly => match variant {
            crate::selfupdate::Variant::Amd => crate::i18n::tr("no AMD card found", &[]),
            crate::selfupdate::Variant::Cuda => crate::i18n::tr("no NVIDIA card found", &[]),
            crate::selfupdate::Variant::Base => crate::i18n::tr("this PC cannot start it", &[]),
        },
        R::NvidiaArchUnknown | R::UnknownCard | R::NoBundleHere => crate::i18n::tr("no fitting graphics card found", &[]),
        R::AppleSilicon => crate::i18n::tr("this build is not for Apple silicon", &[]),
        _ => crate::i18n::tr("this PC cannot start it", &[]),
    }
}
/// Where it comes from and what happens with a wrong file.
pub fn checked_note() -> String {
    crate::i18n::tr("It comes from the fLLM release and is checked against its checksum before it is used. Your models and chats are never touched by it.", &[])
}
/// The NVIDIA driver fits the CUDA build.
pub fn driver_fits(driver: &str) -> String {
    crate::i18n::tr("Driver {0} fits this CUDA build.", &[driver.to_string()])
}
/// The NVIDIA driver version could not be read on this PC.
pub fn driver_unknown() -> String {
    crate::i18n::tr("The NVIDIA driver version could not be read here, so the CUDA engine can only be offered when the driver is known to fit.", &[])
}
/// The NVIDIA driver is older than the CUDA build needs.
pub fn driver_too_old(have: &str, need: &str) -> String {
    crate::i18n::tr("Driver {0} is too old for this CUDA build (it needs {1} or newer). Update the NVIDIA driver, or use the standard engine through Vulkan.", &[have.to_string(), need.to_string()])
}
/// An NVIDIA card is there but no driver answers.
pub fn driver_missing() -> String {
    crate::i18n::tr("No NVIDIA driver was found. Install the NVIDIA driver and try again, or use the standard engine through Vulkan.", &[])
}
/// The AMD card's target is not in the HIP build.
pub fn amd_not_built(target: &str) -> String {
    crate::i18n::tr("This HIP build has no kernels for {0} cards. The standard engine through Vulkan drives this card.", &[target.to_string()])
}
/// The download button of the recommended engine.
pub fn download_engine() -> String {
    crate::i18n::tr("Download the engine", &[])
}
/// The download button of an engine behind *More engines*.
pub fn download() -> String {
    crate::i18n::tr("Download", &[])
}
/// Opens the list of the other engines.
pub fn more_engines() -> String {
    crate::i18n::tr("More engines", &[])
}
/// Closes the list of the other engines.
pub fn fewer_engines() -> String {
    crate::i18n::tr("Fewer engines", &[])
}
/// The offline path: a file the user downloaded elsewhere.
pub fn have_file() -> String {
    crate::i18n::tr("I already have the file ...", &[])
}
/// Continues to the app.
pub fn continue_app() -> String {
    crate::i18n::tr("Continue", &[])
}
/// Leaves the page with the engine that is installed now.
pub fn continue_without() -> String {
    crate::i18n::tr("Continue without a download", &[])
}
/// Reads the card and the release again.
pub fn try_again() -> String {
    crate::i18n::tr("Try again", &[])
}
/// Stops the download; the bytes written so far stay.
pub fn pause() -> String {
    crate::i18n::tr("Pause", &[])
}
/// Goes on with a paused or broken download.
pub fn resume() -> String {
    crate::i18n::tr("Resume", &[])
}
/// Gives a download up; the part file goes.
pub fn cancel_download() -> String {
    crate::i18n::tr("Cancel", &[])
}
/// The heading while the engine comes down.
pub fn downloading() -> String {
    crate::i18n::tr("Downloading the engine", &[])
}
/// The progress line: how much of how much, in percent.
pub fn progress_line(written_mb: f64, total_mb: f64, percent: u64) -> String {
    crate::i18n::tr("{0} MB of {1} MB ({2} %)", &[crate::i18n::format_fixed(crate::i18n::current(), written_mb, 1), crate::i18n::format_fixed(crate::i18n::current(), total_mb, 1), crate::i18n::format_number(crate::i18n::current(), percent as i64)])
}
/// Under the bar while paused or after the window was closed.
pub fn paused_line() -> String {
    crate::i18n::tr("Paused. You can close fLLM; the download picks up where it stopped.", &[])
}
/// While the checksum is compared.
pub fn verifying() -> String {
    crate::i18n::tr("Checking the download ...", &[])
}
/// While the bundle is unpacked.
pub fn unpacking() -> String {
    crate::i18n::tr("Unpacking the engine ...", &[])
}
/// While the new engine is started once on a side port.
pub fn testing() -> String {
    crate::i18n::tr("Starting the new engine once to check it ...", &[])
}
/// While the stage goes into the engine folder.
pub fn installing() -> String {
    crate::i18n::tr("Putting the engine in place ...", &[])
}
/// The heading when the new engine answered.
pub fn ready_title() -> String {
    crate::i18n::tr("The engine is ready.", &[])
}
/// The line under the ready heading.
pub fn ready_line() -> String {
    crate::i18n::tr("The app now starts this engine. You can change it later in Settings, Desktop app.", &[])
}
/// The download server could not be reached.
pub fn offline_body() -> String {
    crate::i18n::tr("fLLM could not reach the download server. Check your connection and try again, or download the engine file on another PC and choose it here.", &[])
}
/// The release has no bundle for this system and build.
pub fn no_release_body() -> String {
    crate::i18n::tr("This release has no engine bundle for this system. Try again later, or choose a downloaded file.", &[])
}
/// The download list could not be read (not the offline case).
pub fn error_body() -> String {
    crate::i18n::tr("fLLM could not read the download list, so it cannot pick an engine yet. Press Try again, or choose a downloaded file below.", &[])
}
/// The disclosure of the raw reason under an error.
pub fn details() -> String {
    crate::i18n::tr("Details", &[])
}
/// Not enough room for the download and its unpacked copy.
pub fn no_space(need_mb: f64, free_mb: f64) -> String {
    crate::i18n::tr("The engine needs about {0} MB of free space and only {1} MB is free. Free some space, then try again.", &[crate::i18n::format_fixed(crate::i18n::current(), need_mb, 1), crate::i18n::format_fixed(crate::i18n::current(), free_mb, 1)])
}
/// The file is not the one the release published.
pub fn wrong_checksum() -> String {
    crate::i18n::tr("The file does not match the checksum of the release, so it was thrown away. Download it again, or choose another file.", &[])
}
/// The download broke off in the middle.
pub fn broken_download() -> String {
    crate::i18n::tr("The download broke off. Resume picks it up where it stopped.", &[])
}
/// The server sent more bytes than the release says the file has.
pub fn size_lie() -> String {
    crate::i18n::tr("The download sent more bytes than the release says. It was thrown away.", &[])
}
/// The heading of the file choice.
pub fn file_title() -> String {
    crate::i18n::tr("Choose the engine file you downloaded", &[])
}
/// What kind of file the choice wants.
pub fn file_hint() -> String {
    crate::i18n::tr("It must be the desktop bundle of this release (a .zip on Windows, a .tar.gz on Linux and macOS). It is checked before it is used.", &[])
}
/// The chosen file is not a bundle of this release.
pub fn file_wrong_kind() -> String {
    crate::i18n::tr("That file is not a desktop bundle of this release.", &[])
}
/// The path box of the file choice is empty.
pub fn file_empty() -> String {
    crate::i18n::tr("Choose a file first.", &[])
}
/// The engine that is installed now.
pub fn current_engine(name: &str) -> String {
    crate::i18n::tr("Currently installed: {0}", &[name.to_string()])
}
/// The installed engine already fits this card: nothing to download.
pub fn already_fits() -> String {
    crate::i18n::tr("The installed engine already fits this card.", &[])
}
/// The heading of the list behind *More engines*.
pub fn other_engines() -> String {
    crate::i18n::tr("Other engines", &[])
}
/// The text path box exists so the choice also works where no file dialog is
/// wired (tests, and systems without one): the label says what to type.
pub fn file_path_label() -> String {
    crate::i18n::tr("Path of the downloaded file:", &[])
}
/// The new engine did not answer on the side port; the old one stays.
pub fn test_failed() -> String {
    crate::i18n::tr("The new engine did not answer when it was started to check it, so the engine that was installed stays in place.", &[])
}
/// The HIP build carries kernels for this AMD target.
pub fn amd_fits(target: &str) -> String {
    crate::i18n::tr("HIP kernels for {0} are in this build.", &[target.to_string()])
}
/// Intel cards run through Vulkan in the standard engine.
pub fn intel_vulkan() -> String {
    crate::i18n::tr("Intel cards run through Vulkan in the standard engine.", &[])
}
/// The Mac build is the only desktop build for Apple silicon.
pub fn apple_only() -> String {
    crate::i18n::tr("The Mac build is the only desktop build for Apple silicon.", &[])
}
/// The forced build of the environment.
pub fn forced(variant: &str) -> String {
    crate::i18n::tr("Forced by FLLM_ENGINE_VARIANT: {0}.", &[variant.to_string()])
}
/// The driver is between the family floor and the toolkit driver: CUDA is
/// offered, but the note says it is tried first (probe start decides).
pub fn driver_between(have: &str, recommended: &str) -> String {
    crate::i18n::tr("Driver {0} is older than the driver this CUDA build was made with ({1} or newer), but new enough for CUDA 12 on this card. The engine is tried once before anything is replaced.", &[have.to_string(), recommended.to_string()])
}
/// The card is below sm_75 (Pascal/Volta): not in the CUDA build of the release.
pub fn arch_too_old(have: &str) -> String {
    crate::i18n::tr("This card (compute capability {0}) is below the architectures of the CUDA build (sm_75 and newer; Pascal and Volta cards are not in it). The standard engine through Vulkan runs this card.", &[have.to_string()])
}
/// The compute capability could not be read: CUDA is not offered.
pub fn arch_unknown() -> String {
    crate::i18n::tr("The compute capability of the NVIDIA card could not be read, so the CUDA engine cannot be promised for it. The standard engine through Vulkan runs this card.", &[])
}
/// The HIP runtime library is missing (Linux): the HIP engine cannot start.
pub fn amd_no_runtime() -> String {
    crate::i18n::tr("This HIP engine needs the ROCm runtime (libamdhip64), which was not found on this PC. Install ROCm, or use the standard engine through Vulkan.", &[])
}
/// No checksum beside the file and none pasted: the origin was not checked.
pub fn origin_unchecked() -> String {
    crate::i18n::tr("No checksum file lies beside this file and none was pasted, so its origin was not checked.", &[])
}
/// The button that confirms an unchecked file.
pub fn use_unchecked() -> String {
    crate::i18n::tr("Use this file without a checksum check", &[])
}
/// The label of the pasted-sum box.
pub fn pasted_sum_label() -> String {
    crate::i18n::tr("Checksum from the release page (optional):", &[])
}
/// Opens the file dialog of the chosen-file page.
pub fn choose_file() -> String {
    crate::i18n::tr("Choose file ...", &[])
}
/// The probe engine does not see a device of the wanted backend.
pub fn probe_no_card(what: &str, devices: &str) -> String {
    crate::i18n::tr("The new engine started but does not see a {0} card (it reports: {1}), so it was not installed. The engine that was installed stays in place.", &[what.to_string(), devices.to_string()])
}
/// The probe engine sees the card but its GPU check did not compute there.
pub fn probe_no_compute(what: &str) -> String {
    crate::i18n::tr("The new engine sees the card but its check computation on the {0} device did not run, so it was not installed. The engine that was installed stays in place.", &[what.to_string()])
}
/// The Settings card of the engine in use.
pub fn engine_card_title() -> String {
    crate::i18n::tr("Engine", &[])
}
/// The engine in use line (build and version).
pub fn engine_in_use(build: &str, version: &str) -> String {
    crate::i18n::tr("{0} engine, version {1}", &[build.to_string(), version.to_string()])
}
/// The engine beside the app (no stored download).
pub fn engine_bundled() -> String {
    crate::i18n::tr("the engine of this installation", &[])
}
/// Reopens the engine page (change engine).
pub fn change_engine() -> String {
    crate::i18n::tr("Change engine ...", &[])
}
/// Puts the previous engine back (rollback of a pending swap).
pub fn engine_rollback() -> String {
    crate::i18n::tr("Back to the previous engine", &[])
}
/// Keeps the swapped engine (the previous files go).
pub fn engine_keep() -> String {
    crate::i18n::tr("Keep this engine", &[])
}
/// The human name of an engine build (never a file name).
pub fn engine_name(variant: crate::selfupdate::Variant) -> String {
    match variant {
        crate::selfupdate::Variant::Base => crate::i18n::tr("Standard engine (CPU and Vulkan)", &[]),
        crate::selfupdate::Variant::Cuda => crate::i18n::tr("NVIDIA (CUDA)", &[]),
        crate::selfupdate::Variant::Amd => crate::i18n::tr("AMD (HIP)", &[]),
    }
}
/// The button that uses the chosen file.
pub fn use_file() -> String {
    crate::i18n::tr("Use this file", &[])
}
/// Keeps the swapped-in engine.
pub fn swap_keep() -> String {
    crate::i18n::tr("Keep the new engine", &[])
}
/// Puts the previous engine back.
pub fn swap_back() -> String {
    crate::i18n::tr("Go back to the previous engine", &[])
}
/// The swap page's one sentence, first part: what happened, in the past tense.
pub fn swap_sentence(variant: crate::selfupdate::Variant, to_version: &str) -> String {
    crate::i18n::tr("The new engine {0} {1} is installed.", &[engine_name(variant).to_string(), to_version.to_string()])
}
/// The swap page's second sentence while the started engine has not
/// answered yet: the previous engine is still there to go back to.
pub fn swap_not_answered() -> String {
    crate::i18n::tr("It has not answered yet, so the previous engine is still the safe one.", &[])
}
/// One line of the swap page while the started engine is on its way up:
/// the page stays reachable, this line says why nothing has answered yet.
pub fn engine_starting_line() -> String {
    crate::i18n::tr("The engine is starting…", &[])
}
