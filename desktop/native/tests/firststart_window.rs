//! The first-start engine page in the window: every state of the page is
//! driven through `App::update` and looked at on the drawn window (iced_test).

use fllm_app::api::ModelInfo;
use fllm_app::app::{App, Message};
use fllm_app::firststart::{FsEvent, FsState};
use fllm_app::gpudetect::{Card, CardKind, Machine};
use fllm_app::selfupdate::{Phase, Variant};
use fllm_app::updates::{Asset, Release};
use iced_test::Simulator;

fn settings() -> iced::Settings {
    iced::Settings { fonts: vec![fllm_app::app::FONT_REGULAR.into(), fllm_app::app::FONT_SEMIBOLD.into()], default_font: fllm_app::app::UI_FONT, ..Default::default() }
}

fn fresh_app() -> (App, tempfile::TempDir) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("chats.json");
    fllm_app::store::Store { theme: "light".into(), ..Default::default() }.save(&path).unwrap();
    let (mut app, _task) = App::with("http://127.0.0.1:9".into(), path);
    let _ = app.update(Message::Connected(Ok(ModelInfo::new("qwen", 8192))));
    (app, dir)
}

fn nvidia_machine() -> Machine {
    Machine {
        cards: vec![Card { name: "NVIDIA GeForce RTX 4070".into(), kind: CardKind::Nvidia, vendor: "10de".into(), device: String::new(), target: None, compute: Some((8, 9)), driver: Some((575, 51, 2)), driver_text: "575.51.02".into(), hip_runtime: None }],
        os: "linux".into(),
        arch: "x86_64".into(),
        gui: true,
    }
}

fn release() -> Release {
    let names = [
        "fllm-desktop-linux-x86_64.tar.gz",
        "fllm-desktop-linux-x86_64.tar.gz.sha256",
        "fllm-desktop-linux-x86_64-cuda.tar.gz",
        "fllm-desktop-linux-x86_64-cuda.tar.gz.sha256",
        "fllm-desktop-linux-x86_64-rocm.tar.gz",
        "fllm-desktop-linux-x86_64-rocm.tar.gz.sha256",
    ];
    Release {
        tag: "v0.3.0".into(),
        url: "https://x/page".into(),
        version: (0, 3, 0),
        assets: names.iter().map(|n| Asset { name: n.to_string(), url: format!("https://x/{n}"), size: 240_000_000 }).collect(),
    }
}

fn to_offer(app: &mut App) {
    let _ = app.update(Message::Fs(FsEvent::Looked(Ok(nvidia_machine()))));
    let _ = app.update(Message::Fs(FsEvent::ReleaseRead(Ok(Some(release())))));
    let _ = app.update(Message::Fs(FsEvent::Build));
}

fn sim(app: &App) -> Simulator<'_, Message> {
    Simulator::with_size(settings(), iced::Size::new(1100.0, 900.0), app.view())
}

#[test]
fn the_offer_shows_the_card_the_engine_and_its_size() {
    let (mut app, _dir) = fresh_app();
    to_offer(&mut app);
    assert!(matches!(app.fs.state, FsState::Offer));
    assert!(app.fs_open());
    let mut ui = sim(&app);
    for words in [
        fllm_app::firststart_strings::welcome_title(),
        fllm_app::firststart_strings::found_card_label(),
        "NVIDIA GeForce RTX 4070 (NVIDIA), Driver: 575.51.02".to_string(),
        fllm_app::firststart_strings::download_engine(),
        fllm_app::firststart_strings::more_engines(),
        fllm_app::firststart_strings::have_file(),
        fllm_app::firststart_strings::continue_without(),
    ] {
        assert!(ui.find(words.as_str()).is_ok(), "{words}");
    }
    assert!(ui.find(fllm_app::firststart_strings::driver_fits("575.51.2")).is_ok());
    assert!(ui.find("Recommended engine: NVIDIA (CUDA): 240.0 MB").is_ok(), "the offer line carries the size");
    // the others are behind More engines
    assert!(ui.find("AMD (HIP) -- ").is_err(), "the AMD build is not listed before More");
    drop(ui);
    let _ = app.update(Message::Fs(FsEvent::ToggleMore));
    let mut ui = sim(&app);
    assert!(ui.find("AMD (HIP): 240.0 MB (no AMD card found)").is_ok(), "behind More engines the AMD build is listed, marked as not startable here: {:?}", app.fs.offer.as_ref().map(|o| o.decision.offers.iter().map(|x| (x.variant, x.can_start)).collect::<Vec<_>>()));
    assert!(ui.find(fllm_app::firststart_strings::fewer_engines()).is_ok());
}

#[test]
fn downloading_shows_progress_and_pause_and_resume() {
    let (mut app, _dir) = fresh_app();
    to_offer(&mut app);
    let _ = app.update(Message::Fs(FsEvent::Download(Variant::Cuda)));
    // the download task the app started is not run by the test; phases are fed as they arrive
    let _ = app.update(Message::FsPhase(app.fs.run, Phase::Download { written: 60_000_000, total: 240_000_000 }));
    let mut ui = sim(&app);
    assert!(ui.find(fllm_app::firststart_strings::downloading()).is_ok());
    assert!(ui.find(fllm_app::firststart_strings::progress_line(60.0, 240.0, 25)).is_ok());
    assert!(ui.find(fllm_app::firststart_strings::pause()).is_ok());
    drop(ui);
    let _ = app.update(Message::Fs(FsEvent::Pause));
    let mut ui = sim(&app);
    assert!(ui.find(fllm_app::firststart_strings::paused_line()).is_ok());
    assert!(ui.find(fllm_app::firststart_strings::resume()).is_ok());
    drop(ui);
    let _ = app.update(Message::FsPhase(app.fs.run, Phase::Verify));
    let mut ui = sim(&app);
    assert!(ui.find(fllm_app::firststart_strings::verifying()).is_ok());
}

#[test]
fn offline_and_error_states_offer_the_file_path_and_retry() {
    let (mut app, _dir) = fresh_app();
    let _ = app.update(Message::Fs(FsEvent::ReleaseRead(Err("Could not look for updates: offline".into()))));
    assert!(matches!(app.fs.state, FsState::Offline { .. }));
    let mut ui = sim(&app);
    assert!(ui.find(fllm_app::firststart_strings::offline_body()).is_ok());
    assert!(ui.find(fllm_app::firststart_strings::try_again()).is_ok());
    assert!(ui.find(fllm_app::firststart_strings::have_file()).is_ok());
    drop(ui);
    let (mut app2, _dir2) = fresh_app();
    let _ = app2.update(Message::Fs(FsEvent::ReleaseRead(Err("GitHub answered 500".into()))));
    assert!(matches!(app2.fs.state, FsState::Error { .. }));
    let mut ui = sim(&app2);
    assert!(ui.find(fllm_app::firststart_strings::error_body()).is_ok());
    assert!(ui.find("GitHub answered 500").is_ok(), "the raw reason stays visible behind Details");
    assert!(ui.find(fllm_app::firststart_strings::details()).is_ok());
}

#[test]
fn a_fresh_installation_without_a_model_opens_the_engine_page_then_the_tour() {
    // the case the review measured: fresh data folder, the engine answers but
    // no model is loaded. The old code only looked at Connected(Ok(..)).
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("chats.json");
    fllm_app::store::Store { theme: "light".into(), ..Default::default() }.save(&path).unwrap();
    // no data file yet: the very first start
    let fresh = dir.path().join("fresh-chats.json");
    let (mut app, _task) = App::with("http://127.0.0.1:9".into(), fresh);
    // the language picker of the first start is over the engine page
    let _ = app.update(Message::LangFirstStartDone);
    let _ = app.update(Message::Connected(Err(fllm_app::models::NO_MODEL.into())));
    // the probe task is not run by the test; the decision message is what
    // Connected(NO_MODEL) must produce: Looked machine arrives, then ReleaseRead
    let _ = app.update(Message::Fs(fllm_app::firststart::FsEvent::Looked(Ok(nvidia_machine()))));
    let _ = app.update(Message::Fs(fllm_app::firststart::FsEvent::ReleaseRead(Ok(Some(release())))));
    let _ = app.update(Message::Fs(fllm_app::firststart::FsEvent::Build));
    assert!(matches!(app.fs.state, FsState::Offer), "the page is open for a fresh no-model start: {:?}", app.fs.state);
    assert!(app.fs_open());
    let mut ui = sim(&app);
    assert!(ui.find(fllm_app::firststart_strings::recommended_title()).is_err());
    assert!(ui.find(fllm_app::firststart_strings::download_engine()).is_ok(), "the offer is drawn");
    drop(ui);
    // closing the page (continue without) releases the tour afterwards
    let _ = app.update(Message::Fs(fllm_app::firststart::FsEvent::ContinueWithout));
    assert!(app.tour.is_some(), "the tour follows the engine page: {:?}", app.tour);
}

#[test]
fn a_fresh_installation_whose_engine_does_not_start_opens_the_page_too() {
    let dir = tempfile::tempdir().unwrap();
    let fresh = dir.path().join("fresh-chats.json");
    let (mut app, _task) = App::with("http://127.0.0.1:9".into(), fresh);
    let _ = app.update(Message::Connected(Err("connection refused".into())));
    let _ = app.update(Message::Fs(fllm_app::firststart::FsEvent::Looked(Ok(nvidia_machine()))));
    let _ = app.update(Message::Fs(fllm_app::firststart::FsEvent::ReleaseRead(Ok(Some(release())))));
    let _ = app.update(Message::Fs(fllm_app::firststart::FsEvent::Build));
    assert!(matches!(app.fs.state, FsState::Offer), "Down is the most useful case for the offer: {:?}", app.fs.state);
}

#[test]
fn a_pending_swap_is_its_own_page_with_two_buttons_and_nothing_else() {
    let (mut app, _dir) = fresh_app();
    app.fs.state = FsState::SwapPending { from_version: "0.2.5".into(), to_version: "0.2.6".into(), variant: fllm_app::selfupdate::Variant::Cuda };
    let mut ui = sim(&app);
    assert!(ui.find(fllm_app::firststart_strings::swap_sentence(fllm_app::selfupdate::Variant::Cuda, "0.2.6")).is_ok(), "one sentence that says what happened");
    assert!(ui.find(fllm_app::firststart_strings::swap_keep()).is_ok());
    assert!(ui.find(fllm_app::firststart_strings::swap_back()).is_ok());
    assert!(ui.find(fllm_app::firststart_strings::download_engine()).is_err(), "no download button on the swap page");
    assert!(ui.find(fllm_app::firststart_strings::continue_without()).is_err(), "nothing else on the swap page");
    assert!(ui.find("An engine swap is waiting:").is_err(), "no dangling colon line");
    // the page says one true thing: the engine has not answered on this
    // page (an answer closes it), so the "answered" sentence must not stand here
    assert!(ui.find(fllm_app::firststart_strings::swap_not_answered()).is_ok(), "the not-answered sentence is on the page");
    assert!(ui.find("It answered just now, so this swap is confirmed. Keep it, or go back to the previous engine.").is_err(), "no sentence claims an answer that would have closed the page");
}

#[test]
fn an_unconfirmed_swap_from_the_last_start_opens_its_page_and_both_buttons_work() {
    // a journal on disk from a swap the last start never confirmed:
    // fllm-rs was replaced (old copy kept as .fllm-old), journal says installed
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("chats.json");
    fllm_app::store::Store { theme: "light".into(), ..Default::default() }.save(&path).unwrap();
    let root = fllm_app::firststart::engine_root(&path);
    let variant = platform_variant();
    let vdir = fllm_app::firststart::variant_dir(&root, variant);
    std::fs::create_dir_all(&vdir).unwrap();
    let exe = fllm_app::firststart::engine_binary(&vdir);
    let exe_name = exe.file_name().unwrap().to_str().unwrap().to_string();
    let old_exe = std::path::PathBuf::from(format!("{}{}", exe.display(), fllm_app::selfupdate::OLD));
    std::fs::write(&exe, b"new-engine").unwrap();
    std::fs::write(&old_exe, b"old-engine").unwrap();
    std::fs::write(vdir.join("version.txt"), "0.2.6").unwrap();
    let journal = format!(r#"{{"from_version":"0.2.5","to_version":"0.2.6","variant":"{}","exe_existed":true,"added":[],"replaced":["{exe_name}"],"state":"installed"}}"#, variant.marker());
    std::fs::write(vdir.join(fllm_app::firststart::ENGINE_PENDING), &journal).unwrap();
    // the real start: recovery in App::with finds the unconfirmed swap
    let (mut app, _t) = App::with("http://127.0.0.1:9".into(), path.clone());
    assert!(matches!(app.fs.state, FsState::SwapPending { .. }), "the swap page is open from the start: {:?}", app.fs.state);
    assert!(app.fs_open());
    // Go back: the old engine file is restored byte for byte, journal gone
    let _ = app.update(Message::Fs(FsEvent::SwapBack));
    assert_eq!(std::fs::read(&exe).unwrap(), b"old-engine", "previous engine back");
    assert!(!vdir.join(fllm_app::firststart::ENGINE_PENDING).exists(), "journal removed after rollback");
    // and the Keep direction on a fresh copy of the same setup
    std::fs::write(&exe, b"new-engine").unwrap();
    std::fs::write(&old_exe, b"old-engine").unwrap();
    std::fs::write(vdir.join(fllm_app::firststart::ENGINE_PENDING), &journal).unwrap();
    let _ = std::fs::remove_file(vdir.join("engine-seen"));
    let (mut app2, _t2) = App::with("http://127.0.0.1:9".into(), path.clone());
    assert!(matches!(app2.fs.state, FsState::SwapPending { .. }));
    let _ = app2.update(Message::Fs(FsEvent::SwapKeep));
    assert_eq!(std::fs::read(&exe).unwrap(), b"new-engine", "new engine kept");
    assert!(!vdir.join(fllm_app::firststart::ENGINE_PENDING).exists(), "journal removed after keep");
    assert!(!old_exe.exists(), "previous copy deleted on keep");
}

#[test]
fn an_unchecked_file_goes_back_to_the_file_page_with_the_reason_above_the_field() {
    let (mut app, _dir) = fresh_app();
    let _ = app.update(Message::Fs(FsEvent::HaveFile));
    let _ = app.update(Message::Fs(FsEvent::FilePath("/tmp/x.tar.gz".into())));
    let r = app.fs.run;
    let _ = app.update(Message::Fs(FsEvent::Done(r, Err(fllm_app::firststart_strings::origin_unchecked()))));
    assert!(matches!(app.fs.state, FsState::FileChoice), "back on the file page: {:?}", app.fs.state);
    let mut ui = sim(&app);
    assert!(ui.find(fllm_app::firststart_strings::origin_unchecked()).is_ok(), "the reason stands above the field");
    assert!(ui.find(fllm_app::firststart_strings::pasted_sum_label()).is_ok(), "the checksum field is on this page");
    assert!(ui.find(fllm_app::firststart_strings::use_file()).is_ok());
}

#[test]
fn no_download_is_offered_when_the_recommended_engine_is_the_installed_one() {
    // a stored standard engine of this app's version on disk (the real
    // first-start download result): a machine without a card recommends
    // exactly it, so nothing is offered and no page opens
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("chats.json");
    fllm_app::store::Store { theme: "light".into(), ..Default::default() }.save(&path).unwrap();
    let root = fllm_app::firststart::engine_root(&path);
    let vdir = fllm_app::firststart::variant_dir(&root, Variant::Base);
    std::fs::create_dir_all(&vdir).unwrap();
    std::fs::write(fllm_app::firststart::engine_binary(&vdir), b"stored").unwrap();
    std::fs::write(vdir.join("version.txt"), env!("CARGO_PKG_VERSION")).unwrap();
    let (mut app, _t) = App::with("http://127.0.0.1:9".into(), path);
    // the real way there: machine answer, then release answer (Build inside)
    let machine = Machine { cards: Vec::new(), os: "linux".into(), arch: "x86_64".into(), gui: false };
    let _ = app.update(Message::FsMachine(machine));
    let _ = app.update(Message::Fs(FsEvent::ReleaseRead(Ok(Some(release())))));
    let _ = app.update(Message::Fs(FsEvent::Build));
    assert!(matches!(app.fs.state, FsState::NothingNeeded), "no page, no download: {:?}", app.fs.state);
    assert!(!app.fs_open(), "the page stays closed");
}

#[test]
fn the_file_choice_needs_a_path_and_continue_leaves_the_page() {
    let (mut app, _dir) = fresh_app();
    to_offer(&mut app);
    let _ = app.update(Message::Fs(FsEvent::HaveFile));
    assert_eq!(app.fs.state, FsState::FileChoice);
    let mut ui = sim(&app);
    assert!(ui.find(fllm_app::firststart_strings::file_title()).is_ok());
    assert!(ui.find(fllm_app::firststart_strings::file_hint()).is_ok());
    drop(ui);
    // an empty path is refused in the page, no step runs
    let _ = app.update(Message::Fs(FsEvent::UseFile));
    assert!(matches!(app.fs.state, FsState::Failed { .. }));
    let mut ui = sim(&app);
    assert!(ui.find(fllm_app::firststart_strings::file_empty()).is_ok());
    drop(ui);
    // continue without a download closes the page, the installed engine stays
    let _ = app.update(Message::Fs(FsEvent::ContinueWithout));
    assert!(app.fs.dismissed);
    assert!(!app.fs_open());
}

#[test]
fn a_failed_download_can_be_resumed_and_a_finished_one_ends_ready() {
    let (mut app, _dir) = fresh_app();
    to_offer(&mut app);
    let _ = app.update(Message::Fs(FsEvent::Download(Variant::Cuda)));
    let _ = app.update(Message::FsDone(app.fs.run, Err(fllm_app::firststart_strings::broken_download())));
    assert!(matches!(&app.fs.state, FsState::Failed { can_resume: true, .. }), "{:?}", app.fs.state);
    let _ = app.update(Message::Fs(FsEvent::Resume));
    assert!(matches!(app.fs.state, FsState::Downloading { .. }));
    let _ = app.update(Message::FsDone(app.fs.run, Ok(())));
    assert_eq!(app.fs.state, FsState::Testing, "the staged engine is started once before it replaces anything");
    let mut ui = sim(&app);
    assert!(ui.find(fllm_app::firststart_strings::testing()).is_ok());
}

/// The variant this system starts alone (macOS has one build; elsewhere the
/// tests use CUDA, whose folder the fitting-build order prefers).
pub(crate) fn platform_variant() -> Variant {
    if cfg!(target_os = "macos") { Variant::Base } else { Variant::Cuda }
}

/// Whether this system has two starter variants for the two-swap tests
/// (macOS starts only the standard one, so a second waiting swap of another
/// variant can never be confirmed there and has no page).
fn two_variants_here() -> bool {
    !cfg!(target_os = "macos")
}

fn stored_swap(dir: &tempfile::TempDir) -> (std::path::PathBuf, std::path::PathBuf, std::path::PathBuf) {
    let path = dir.path().join("chats.json");
    fllm_app::store::Store { theme: "light".into(), ..Default::default() }.save(&path).unwrap();
    let root = fllm_app::firststart::engine_root(&path);
    let variant = platform_variant();
    let vdir = fllm_app::firststart::variant_dir(&root, variant);
    std::fs::create_dir_all(&vdir).unwrap();
    let exe = fllm_app::firststart::engine_binary(&vdir);
    let old_exe = std::path::PathBuf::from(format!("{}{}", exe.display(), fllm_app::selfupdate::OLD));
    std::fs::write(&exe, b"new-engine").unwrap();
    std::fs::write(&old_exe, b"old-engine").unwrap();
    std::fs::write(vdir.join("version.txt"), "0.2.6").unwrap();
    let exe_name = exe.file_name().unwrap().to_str().unwrap().to_string();
    let journal = format!(r#"{{"from_version":"0.2.5","to_version":"0.2.6","variant":"{}","exe_existed":true,"added":[],"replaced":["{exe_name}"],"state":"installed"}}"#, variant.marker());
    std::fs::write(vdir.join(fllm_app::firststart::ENGINE_PENDING), journal).unwrap();
    let _journal_path = vdir.join(fllm_app::firststart::ENGINE_PENDING);
    (path, exe, old_exe)
}

#[test]
fn an_answer_from_the_started_engine_confirms_the_swap_and_closes_the_page() {
    // After a normal swap the new engine answers (Connected Ok, and for
    // another run Connected Err(NO_MODEL)); the journal is committed and
    // the page is closed. A start alone never confirms. "Page closed" here
    // means all of: `fs_open()` is false, the journal is gone and the
    // previous copy is deleted; the state leaves `SwapPending`.
    let dir = tempfile::tempdir().unwrap();
    let (path, exe, old_exe) = answering_swap(&dir);
    let journal_path = exe.parent().unwrap().join(fllm_app::firststart::ENGINE_PENDING);
    let (mut app, _t) = fllm_app::app::start(path.clone(), None, false);
    assert!(matches!(app.fs.state, FsState::SwapPending { .. }), "first start: page open: {:?}", app.fs.state);
    assert!(journal_path.exists(), "a start alone never confirms");
    assert!(old_exe.exists(), "a start alone never deletes the previous engine");
    // the app started exactly this binary (the real `start` chose it from
    // the variant folder): only its answer confirms
    assert_eq!(app.owned_binary(), Some(exe.clone()), "the app started the swapped engine");
    let _ = app.update(Message::Connected(Ok(ModelInfo::new("qwen", 8192))));
    assert!(!app.fs_open(), "the page is closed after the answer");
    assert!(!matches!(app.fs.state, FsState::SwapPending { .. }), "the state leaves SwapPending: {:?}", app.fs.state);
    assert!(!journal_path.exists(), "the answer commits the swap: journal gone");
    assert!(!old_exe.exists(), "the answer deletes the previous engine");
    // NO_MODEL is an answer too
    let dir2 = tempfile::tempdir().unwrap();
    let (path2, exe2, old_exe2) = answering_swap(&dir2);
    let journal2 = exe2.parent().unwrap().join(fllm_app::firststart::ENGINE_PENDING);
    let (mut app2, _t2) = fllm_app::app::start(path2, None, false);
    assert!(matches!(app2.fs.state, FsState::SwapPending { .. }));
    let _ = app2.update(Message::Connected(Err(fllm_app::models::NO_MODEL.into())));
    assert!(!app2.fs_open(), "NO_MODEL from the started engine closes the page");
    assert!(!journal2.exists(), "NO_MODEL commits: journal gone");
    assert!(!old_exe2.exists(), "NO_MODEL deletes the previous engine");
}

/// A stored swap whose new engine is a fake that answers (unix) or a plain
/// file (elsewhere): the real `start` picks it from the variant folder.
fn answering_swap(dir: &tempfile::TempDir) -> (std::path::PathBuf, std::path::PathBuf, std::path::PathBuf) {
    let (path, exe, old_exe) = stored_swap(dir);
    let vdir = exe.parent().unwrap().to_path_buf();
    fake_engine(&vdir, exe.file_name().unwrap().to_str().unwrap(), true);
    std::fs::write(vdir.join("version.txt"), env!("CARGO_PKG_VERSION")).unwrap();
    (path, exe, old_exe)
}

/// The task `start()` returns is the question to the chosen server: with
/// a swap pending and the swapped engine answering, running that task
/// must deliver the started engine's Connected answer (and so confirm).
/// The old start returned `with`'s task against the empty base, whose
/// error answer needlessly ended the switching state before the engine
/// was chosen.
#[test]
fn the_first_question_of_a_start_goes_to_the_chosen_server() {
    let dir = tempfile::tempdir().unwrap();
    let (path, exe, old_exe) = answering_swap(&dir);
    let journal_path = exe.parent().unwrap().join(fllm_app::firststart::ENGINE_PENDING);
    let (mut app, task) = fllm_app::app::start(path, None, false);
    assert!(matches!(app.fs.state, FsState::SwapPending { .. }), "the page stands: {:?}", app.fs.state);
    assert_eq!(app.owned_binary(), Some(exe.clone()), "the app started the swapped engine");
    // the started engine needs its moment before it listens; the window's
    // own retry covers that in the program, here the test waits for the
    // port instead of racing the start
    let base = app.base_url().to_string();
    for _ in 0..100 {
        if fllm_app::sidecar::answers(&base) {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    assert!(fllm_app::sidecar::answers(&base), "the started engine listens on {base}");
    use futures::StreamExt as _;
    let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    let messages: Vec<Message> = runtime.block_on(async move {
        let mut out = Vec::new();
        let mut stream = iced_runtime::task::into_stream(task).expect("the start task is a stream");
        // the task is a single fetch; run it to its one message
        while let Some(action) = stream.next().await {
            if let iced_runtime::Action::Output(m) = action {
                out.push(m);
            }
        }
        out
    });
    assert_eq!(messages.len(), 1, "the start task answers once: {messages:?}");
    for m in messages {
        let _ = app.update(m);
    }
    assert!(!app.fs_open(), "the started engine's answer (from the task itself) closed the page");
    assert!(!journal_path.exists(), "the answer commits the swap");
    assert!(!old_exe.exists(), "the previous engine is deleted by the answer");
}

#[test]
fn an_update_check_failure_is_classified_in_english_and_shown_in_german() {
    // The compared update error (point 3): the page classifies the canonical
    // English (offline vs error) and shows the German line; the status code
    // survives, and an error that is not one of the two shapes passes through.
    fllm_app::i18n::set_language_here("de");
    let mut fs = fllm_app::firststart::FirstStart::default();
    let _ = fs.on(fllm_app::firststart::FsEvent::ReleaseRead(Err("Could not look for updates: GitHub answered 500".into())));
    match &fs.state {
        fllm_app::firststart::FsState::Error { detail } => assert_eq!(detail, "Konnte nicht nach Updates suchen: GitHub antwortete mit 500", "the HTTP shape is shown in German: {detail}"),
        other => panic!("a GitHub answer is an error page, got {other:?}"),
    }
    let mut fs = fllm_app::firststart::FirstStart::default();
    let _ = fs.on(fllm_app::firststart::FsEvent::ReleaseRead(Err("Could not look for updates: offline (no route)".into())));
    assert!(matches!(fs.state, fllm_app::firststart::FsState::Offline { .. }), "still classified offline on the canonical text: {:?}", fs.state);
    let shown = fllm_app::updates::display_error("Could not look for updates: offline (no route)");
    assert!(shown.starts_with("Konnte nicht nach Updates suchen: "), "shown in German: {shown}");
    assert_eq!(fllm_app::updates::display_error("the server's own words"), "the server's own words");
}

#[test]
fn a_press_right_after_the_swap_page_closes_by_itself_does_nothing() {
    // The started engine answers: the swap page closes by itself between
    // the user's looking at it and their press. A press landing within
    // about half a second at the page's place must not reach what stands
    // under the page (a starter chip in the live run sent a question
    // nobody wrote). Background life (Tick) is not a press and passes.
    let dir = tempfile::tempdir().unwrap();
    let (path, _exe, _old_exe) = answering_swap(&dir);
    let (mut app, _t) = fllm_app::app::start(path.clone(), None, false);
    assert!(matches!(app.fs.state, FsState::SwapPending { .. }), "the page stands: {:?}", app.fs.state);
    let _ = app.update(Message::Connected(Ok(ModelInfo::new("qwen", 8192))));
    assert!(!app.fs_open(), "the answer closed the page by itself");
    let press_starter = |app: &App| -> Vec<String> {
        let mut ui = sim(app);
        ui.click("Explain in simple words how a language model writes a text word by word.").expect("the starter chip is drawn");
        ui.into_messages().map(|m| format!("{m:?}")).collect()
    };
    let early = press_starter(&app);
    assert!(!early.iter().any(|m| m.starts_with("Starter")), "the late press reached the starter chip: {early:?}");
    // only presses are taken: what the app reads in the background arrives
    let _ = app.update(Message::Fs(FsEvent::Looked(Ok(nvidia_machine()))));
    assert!(app.fs.machine.is_some(), "the cards that were read in that half second are lost");
    let _ = app.update(Message::LatePressGuardOver);
    let later = press_starter(&app);
    assert!(later.iter().any(|m| m.starts_with("Starter")), "the chip works again after the guard: {later:?}");
}

#[test]
fn the_messages_to_the_model_are_the_same_in_english_and_in_german() {
    // Prompts of ours stay English: a translated system prompt, tool
    // result or memory block would change the answers. Build the same
    // app (about-me, memory, project instructions, an assistant appending
    // its system text, rich answers on, a tool round in the chat) in both
    // languages and compare everything that would be sent.
    fn rec(role: fllm_app::store::Role, content: &str) -> fllm_app::store::Record {
        fllm_app::store::Record { role, content: content.into(), reasoning: String::new(), stats: None, passages: None, images: Vec::new(), files: Vec::new(), tool_calls: None, tool_call_id: None, tool_cards: Vec::new(), sources: Vec::new(), research: None, logprobs: Vec::new() }
    }
    fn build(lang: &str) -> (App, tempfile::TempDir) {
        fllm_app::i18n::set_language_here(lang);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("chats.json");
        let mut store = fllm_app::store::Store::default();
        store.prefs.ui_lang = lang.to_string();
        store.prefs.personal.about = "I am a nurse.".into();
        store.prefs.personal.use_about = true;
        store.prefs.personal.use_memory = true;
        store.prefs.personal.memories.push(fllm_app::memory::Memory { id: "m1".into(), text: "likes metric units".into(), created_at: 1, updated_at: 1, uses: 0, category: None });
        store.prefs.rich_answers = true;
        if let Some(a) = store.assistants.iter_mut().find(|a| a.id == "default") {
            a.system = "Answer as a support engineer.".into();
        }
        store.projects.push(fllm_app::store::Project { id: "p1".into(), name: "Ward".into(), instructions: "Keep answers short.".into(), ..Default::default() });
        store.chats.push(fllm_app::store::ChatRecord {
            id: 4242,
            title: "t".into(),
            project: Some("p1".into()),
            messages: vec![
                rec(fllm_app::store::Role::User, "What is 2+2?"),
                rec(fllm_app::store::Role::Assistant, ""),
                rec(fllm_app::store::Role::Tool, "Error: no time source"),
                rec(fllm_app::store::Role::Assistant, "It is noon."),
            ],
            ..Default::default()
        });
        store.save(&path).unwrap();
        let (mut app, _t) = App::with("http://127.0.0.1:9".into(), path);
        let _ = app.update(Message::Connected(Ok(ModelInfo::new("qwen", 8192))));
        let _ = app.update(Message::OpenChat(4242));
        (app, dir)
    }
    let (en, _d1) = build("en");
    let (de, _d2) = build("de");
    assert_eq!(en.system_prompt(), de.system_prompt(), "the system prompt is the same in both languages");
    let en_wire: Vec<String> = en.wire_messages().iter().map(serde_json::to_string).collect::<Result<_, _>>().unwrap();
    let de_wire: Vec<String> = de.wire_messages().iter().map(serde_json::to_string).collect::<Result<_, _>>().unwrap();
    assert_eq!(en_wire, de_wire, "the wire messages are byte for byte the same");
    // a clicked starter is sent as it is read: the chip shows the German
    // sentence, so the German sentence is the user message (a user message
    // is the words of the user, not a prompt of ours)
    let (mut de2, _d3) = build("de");
    let shown = de2.starter_list()[0].clone();
    let _ = de2.update(Message::Starter(0));
    let sent: Vec<String> = de2.wire_messages().iter().map(|m| m.content.clone()).collect();
    assert!(sent.iter().any(|c| c == &shown), "the starter reaches the model as the chip shows it: {sent:?} vs {shown:?}");
    // App::with set the process-wide language from the store; put it back,
    // or the tests beside this one read their own texts in German
    fllm_app::i18n::set_language("en");
}

/// Point 3: a German user finds palette commands and settings pages by
/// German words. Ten words that the English keyword bags do not contain:
/// the translated keyword keys must carry each of them to its row/page.
#[test]
fn german_words_find_the_palette_commands_and_the_settings_pages() {
    fllm_app::i18n::set_language_here("de");
    // settings pages: rank over the real PAGES index (translated label +
    // English text + the text through the lookup)
    let pages = fllm_app::settingssearch::pages();
    let finds = |word: &str| -> Vec<String> {
        fllm_app::settingssearch::rank_settings_pages(word, &pages)
            .iter()
            .map(|r| r.id.to_string())
            .collect()
    };
    assert!(finds("Sprache").contains(&"general".to_string()), "Sprache finds General: {:?}", finds("Sprache"));
    assert!(finds("Grafikkarte").contains(&"hardware".to_string()), "Grafikkarte finds Hardware: {:?}", finds("Grafikkarte"));
    assert!(finds("Gedächtnis").contains(&"personalization".to_string()), "Gedächtnis finds Personalization: {:?}", finds("Gedächtnis"));
    assert!(finds("Diktat").contains(&"dictation".to_string()), "Diktat finds Dictation: {:?}", finds("Diktat"));
    // the palette: a chat is open, so the regenerate row stands
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("chats.json");
    let mut store = fllm_app::store::Store::default();
    store.prefs.ui_lang = "de".into();
    store.chats.push(fllm_app::store::ChatRecord::new(
        1,
        "Docker networks",
        vec![fllm_app::store::Record { role: fllm_app::store::Role::User, content: "How do I bridge a container?".into(), reasoning: String::new(), stats: None, passages: None, images: Vec::new(), files: Vec::new(), tool_calls: None, tool_call_id: None, tool_cards: Vec::new(), sources: Vec::new(), research: None, logprobs: Vec::new() }],
    ));
    store.save(&path).unwrap();
    let (mut app, _t) = App::with("http://127.0.0.1:9".into(), path);
    let _ = app.update(Message::PaletteOpen);
    let row_ids = |app: &mut fllm_app::app::App, q: &str| -> Vec<String> {
        let _ = app.update(Message::PaletteQuery(q.to_string()));
        app.palette_rows.iter().map(|(i, _)| i.id.clone()).collect()
    };
    let mut check = |q: &str, id: &str| {
        let ids = row_ids(&mut app, q);
        assert!(ids.iter().any(|r| r == id), "{q} finds {id}: {ids:?}");
    };
    check("Unterhaltung", "new");
    check("Tasten", "shortcuts");
    check("Drucktasten", "shortcuts");
    check("Erscheinungsbild", "theme");
    check("wiederholen", "regen");
    check("herunterladen", "models");
    // App::with set the process-wide language from the store; put it back
    fllm_app::i18n::set_language("en");
}

#[test]
fn a_request_failure_is_named_in_german_and_other_errors_pass_through() {
    // The compared error texts: the typed FetchError decides by variant
    // (request failed, no server), never by the translated wording, so the
    // friendly line comes out in the language of the interface and every
    // other error passes through unchanged.
    fllm_app::i18n::set_language_here("de");
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("chats.json");
    let mut store = fllm_app::store::Store::default();
    store.prefs.ui_lang = "de".into();
    store.save(&path).unwrap();
    let (mut app, _t) = App::with("http://127.0.0.1:9".into(), path);
    let _ = app.update(Message::RegFound(Err("Request failed (404)".into())));
    assert_eq!(app.reg_status.as_str(), "Das Verzeichnis hat nicht geantwortet.");
    let _ = app.update(Message::RegFound(Err("the registry is a teapot".into())));
    assert_eq!(app.reg_status.as_str(), "the registry is a teapot", "an error that is not the compared one passes through unchanged");
    let _ = app.update(Message::LibInstalled("x".into(), Err(fllm_app::api::FetchError::RequestFailed("Request failed (500)".into()))));
    assert_eq!(app.lib_status.as_str(), "Konnte es nicht installieren.");
    let _ = app.update(Message::LibInstalled("x".into(), Err(fllm_app::api::FetchError::no_server("http://127.0.0.1:9", "refused".into()))));
    assert_eq!(app.lib_status.as_str(), "Es konnte nicht installiert werden: kein Server unter http://127.0.0.1:9: refused", "the typed no-server error is shown through the lookup, whole in German");
    let _ = app.update(Message::RepoLoaded(Err("Request failed (403)".into())));
    assert_eq!(app.repo_say.as_str(), "Das Repository konnte nicht gelesen werden.");
    // App::with set the process-wide language from the store; put it back
    fllm_app::i18n::set_language("en");
}

#[test]
fn sizes_and_rates_take_the_decimal_of_the_language() {
    // Point 4: "0.2 MB" was written with a point in German while "8.192" was
    // right. Every size and rate the app shows takes the decimal separator
    // of the interface language.
    fllm_app::i18n::set_language_here("de");
    assert_eq!(fllm_app::firststart_strings::engine_offer(0.2), "0,2 MB");
    assert_eq!(fllm_app::firststart_strings::progress_line(0.2, 420.0, 0), "0,2 MB von 420,0 MB (0 %)");
    assert!(fllm_app::firststart_strings::no_space(0.2, 1.5).contains("0,2 MB"), "no_space: {}", fllm_app::firststart_strings::no_space(0.2, 1.5));
    assert_eq!(fllm_app::models::size(4_900_000_000), "4,9 GB");
    assert_eq!(fllm_app::models::size(420_000_000), "420 MB");
    assert_eq!(fllm_app::hero::size_text(1_500_000_000), "1,5 GB");
    fllm_app::i18n::set_language_here("en");
    assert_eq!(fllm_app::firststart_strings::engine_offer(0.2), "0.2 MB");
    assert_eq!(fllm_app::models::size(4_900_000_000), "4.9 GB");
}

#[test]
fn a_broken_engine_survives_two_starts_and_never_deletes_the_previous_engine() {
    // (b): the started engine never answers (Down): the page stands on the
    // first start and on the second, and the previous engine file stays.
    let dir = tempfile::tempdir().unwrap();
    let (path, exe, old_exe) = stored_swap(&dir);
    let journal_path = exe.parent().unwrap().join(fllm_app::firststart::ENGINE_PENDING);
    let (mut app, _t) = App::with("http://127.0.0.1:9".into(), path.clone());
    assert!(matches!(app.fs.state, FsState::SwapPending { .. }), "first start: {:?}", app.fs.state);
    let _ = app.update(Message::Connected(Err("connection refused".into())));
    assert!(matches!(app.fs.state, FsState::SwapPending { .. }), "no answer, no confirmation: {:?}", app.fs.state);
    assert!(journal_path.exists(), "journal stays while nothing answered");
    drop(app);
    let (app2, _t2) = App::with("http://127.0.0.1:9".into(), path);
    assert!(matches!(app2.fs.state, FsState::SwapPending { .. }), "second start still shows the page (a start alone never commits): {:?}", app2.fs.state);
    assert!(old_exe.exists(), "the previous engine file is still there after two starts");
}

#[test]
fn an_answer_from_another_server_does_not_confirm_the_swap() {
    // a foreign server on the port (app started none) must not confirm
    let dir = tempfile::tempdir().unwrap();
    let (path, exe, old_exe) = stored_swap(&dir);
    let journal_path = exe.parent().unwrap().join(fllm_app::firststart::ENGINE_PENDING);
    let (mut app, _t) = App::with("http://127.0.0.1:9".into(), path);
    assert!(matches!(app.fs.state, FsState::SwapPending { .. }));
    let _ = app.update(Message::Connected(Ok(ModelInfo::new("qwen", 8192))));
    assert!(matches!(app.fs.state, FsState::SwapPending { .. }), "foreign answer does not close the page: {:?}", app.fs.state);
    assert!(app.fs_open(), "the page is still open after a foreign answer");
    assert!(journal_path.exists(), "foreign answer does not commit");
    assert!(old_exe.exists(), "previous engine stays after a foreign answer");
}

#[test]
fn a_swap_of_a_variant_this_system_never_starts_has_no_page() {
    // A pending swap in a variant folder this system never starts (on macOS:
    // CUDA/AMD) must not open a page that no answer can close: its journal
    // is repaired like any other, but no swap waits and no page opens; the
    // files stay untouched.
    let never = [Variant::Cuda, Variant::Amd, Variant::Base].into_iter().find(|v| fllm_app::selfupdate::asset_name(std::env::consts::OS, std::env::consts::ARCH, *v).is_none());
    let Some(variant) = never else { return };
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("chats.json");
    fllm_app::store::Store { theme: "light".into(), ..Default::default() }.save(&path).unwrap();
    let root = fllm_app::firststart::engine_root(&path);
    let vdir = fllm_app::firststart::variant_dir(&root, variant);
    std::fs::create_dir_all(&vdir).unwrap();
    let exe = fllm_app::firststart::engine_binary(&vdir);
    let exe_name = exe.file_name().unwrap().to_str().unwrap().to_string();
    let old_exe = std::path::PathBuf::from(format!("{}{}", exe.display(), fllm_app::selfupdate::OLD));
    std::fs::write(&exe, b"new-engine").unwrap();
    std::fs::write(&old_exe, b"old-engine").unwrap();
    let journal = format!(r#"{{"from_version":"0.2.5","to_version":"0.2.6","variant":"{}","exe_existed":true,"added":[],"replaced":["{exe_name}"],"state":"installed"}}"#, variant.marker());
    std::fs::write(vdir.join(fllm_app::firststart::ENGINE_PENDING), &journal).unwrap();
    let (app, _t) = fllm_app::app::start(path, None, false);
    assert_eq!(app.fs_pending_count(), 0, "no swap waits for a system that never starts it");
    assert!(!matches!(app.fs.state, FsState::SwapPending { .. }), "no page that no answer can close: {:?}", app.fs.state);
    assert!(!app.fs_open(), "the page stays closed");
    assert!(vdir.join(fllm_app::firststart::ENGINE_PENDING).exists(), "the journal is left where it is");
    assert_eq!(std::fs::read(&exe).unwrap(), b"new-engine", "the files are untouched");
}

fn write_journal(vdir: &std::path::Path, variant: Variant, state: &str, exe_name: &str) {
    let journal = format!(r#"{{"from_version":"0.2.5","to_version":"0.2.6","variant":"{}","exe_existed":true,"added":[],"replaced":["{exe_name}"],"state":"{state}"}}"#, variant.marker());
    std::fs::write(vdir.join(fllm_app::firststart::ENGINE_PENDING), journal).unwrap();
}

#[test]
fn recovery_runs_before_a_server_is_chosen() {
    // An interrupted swap (journal `installing`) must be rolled back before
    // the half-installed engine is started: the recovery runs first.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("chats.json");
    fllm_app::store::Store { theme: "light".into(), ..Default::default() }.save(&path).unwrap();
    let root = fllm_app::firststart::engine_root(&path);
    let variant = platform_variant();
    let vdir = fllm_app::firststart::variant_dir(&root, variant);
    std::fs::create_dir_all(&vdir).unwrap();
    let exe = fllm_app::firststart::engine_binary(&vdir);
    let exe_name = exe.file_name().unwrap().to_str().unwrap().to_string();
    let old_exe = std::path::PathBuf::from(format!("{}{}", exe.display(), fllm_app::selfupdate::OLD));
    std::fs::write(&exe, b"half-installed").unwrap();
    std::fs::write(&old_exe, b"previous-engine").unwrap();
    write_journal(&vdir, variant, "installing", &exe_name);
    let (app, _t) = fllm_app::app::start(path, None, false);
    assert!(app.owned_binary().is_none() || app.owned_binary() == Some(exe.clone()), "no half-installed engine was started: {:?}", app.owned_binary());
    assert_eq!(std::fs::read(&exe).unwrap(), b"previous-engine", "recovery restored the previous engine before any start");
    assert!(!vdir.join(fllm_app::firststart::ENGINE_PENDING).exists(), "journal repaired");
}

#[test]
fn every_pending_variant_is_kept_and_a_recovery_error_is_shown() {
    // Two variants pending at once: both stay reachable; an error while
    // recovering one is shown and does not drop the others.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("chats.json");
    fllm_app::store::Store { theme: "light".into(), ..Default::default() }.save(&path).unwrap();
    let root = fllm_app::firststart::engine_root(&path);
    // the variants this system starts (on macOS only the standard one: a
    // swap of a variant it never starts gets no page there by design)
    let starters: Vec<Variant> = [Variant::Base, Variant::Cuda, Variant::Amd].into_iter().filter(|v| fllm_app::selfupdate::asset_name(std::env::consts::OS, std::env::consts::ARCH, *v).is_some()).collect();
    let mut pendings = Vec::new();
    for variant in &starters {
        let variant = *variant;
        if variant == Variant::Base {
            continue; // Base carries the unreadable journal below
        }
        let vdir = fllm_app::firststart::variant_dir(&root, variant);
        std::fs::create_dir_all(&vdir).unwrap();
        let exe = fllm_app::firststart::engine_binary(&vdir);
        let exe_name = exe.file_name().unwrap().to_str().unwrap().to_string();
        let old_exe = std::path::PathBuf::from(format!("{}{}", exe.display(), fllm_app::selfupdate::OLD));
        std::fs::write(&exe, b"new-engine").unwrap();
        std::fs::write(&old_exe, b"old-engine").unwrap();
        let label = variant.marker();
        let journal = format!(r#"{{"from_version":"0.2.5","to_version":"0.2.6","variant":"{label}","exe_existed":true,"added":[],"replaced":["{exe_name}"],"state":"installed"}}"#);
        std::fs::write(vdir.join(fllm_app::firststart::ENGINE_PENDING), journal).unwrap();
        pendings.push(variant);
    }
    // the standard variant's journal cannot be read: it must be named, not dropped
    let bdir = fllm_app::firststart::variant_dir(&root, Variant::Base);
    std::fs::create_dir_all(&bdir).unwrap();
    std::fs::write(bdir.join(fllm_app::firststart::ENGINE_PENDING), "not json").unwrap();
    let (app, _t) = fllm_app::app::start(path, None, false);
    assert_eq!(app.fs_pending_count(), pendings.len(), "each pending variant is handled, got {} for {} seeded", app.fs_pending_count(), pendings.len());
    assert!(app.toast().is_some_and(|t| t.contains("engine")), "a recovery note is shown: {:?}", app.toast());
}

#[test]
fn an_install_in_this_session_leaves_the_settings_card_the_way_back() {
    // After `fs_installed` the Settings card must offer *Back to the
    // previous engine*: `dk.engine_pending` is set from the journal, not
    // from a stale in-memory copy.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("chats.json");
    fllm_app::store::Store { theme: "light".into(), ..Default::default() }.save(&path).unwrap();
    let root = fllm_app::firststart::engine_root(&path);
    let variant = platform_variant();
    let vdir = fllm_app::firststart::variant_dir(&root, variant);
    std::fs::create_dir_all(&vdir).unwrap();
    let exe = fllm_app::firststart::engine_binary(&vdir);
    let exe_name = exe.file_name().unwrap().to_str().unwrap().to_string();
    let old_exe = std::path::PathBuf::from(format!("{}{}", exe.display(), fllm_app::selfupdate::OLD));
    std::fs::write(&exe, b"new-engine").unwrap();
    std::fs::write(&old_exe, b"old-engine").unwrap();
    std::fs::write(vdir.join("version.txt"), "0.2.6").unwrap();
    let journal = format!(r#"{{"from_version":"0.2.5","to_version":"0.2.6","variant":"{}","exe_existed":true,"added":[],"replaced":["{exe_name}"],"state":"installed"}}"#, variant.marker());
    std::fs::write(vdir.join(fllm_app::firststart::ENGINE_PENDING), journal).unwrap();
    let (mut app, _t) = App::with("http://127.0.0.1:9".into(), path);
    // simulate the install having just finished in this session: the page
    // state says Cuda was downloading, then FsInstalled(Ok) arrives
    app.fs.downloading = Some(variant);
    let run = app.fs.run;
    let _task = app.fs_installed(run, Ok(()));
    assert!(app.dk.engine_pending.is_some(), "the settings card offers the way back");
    assert_eq!(app.dk.engine_pending.as_ref().map(|p| p.variant), Some(platform_variant()));
}

/// Copies the real fake-engine test binary to `dir/name` (the engine file of
/// a swap) and returns that path. With `answered` false the copy never
/// answers (the `<exe>.never` marker the binary reads).
pub(crate) fn fake_engine(dir: &std::path::Path, name: &str, answered: bool) -> std::path::PathBuf {
    let src = std::path::PathBuf::from(env!("CARGO_BIN_EXE_fllm-fake-engine"));
    let p = dir.join(name);
    std::fs::copy(&src, &p).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    if !answered {
        std::fs::write(format!("{}.never", p.display()), "").unwrap();
    }
    p
}

/// Whether a started process still runs: `kill -0` on unix (macOS has no
/// /proc), `tasklist` on Windows.
fn pid_alive(pid: &str) -> bool {
    #[cfg(unix)]
    {
        let killed = std::process::Command::new("kill").args(["-0", pid]).stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null()).status();
        match killed {
            Ok(s) => s.success(),
            Err(_) => std::process::Command::new("ps").args(["-p", pid]).stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null()).status().map(|s| s.success()).unwrap_or(false),
        }
    }
    #[cfg(not(unix))]
    {
        std::process::Command::new("tasklist").args(["/FI", &format!("PID eq {pid}"), "/NH"]).output().map(|o| {
            let s = String::from_utf8_lossy(&o.stdout);
            o.status.success() && s.contains(pid)
        }).unwrap_or(false)
    }
}

#[test]
fn go_back_stops_the_started_engine_rolls_back_and_starts_the_previous_one() {
    // The page's *Go back*: the engine this app started is stopped, the
    // previous engine is put back and started again; the connecting state
    // shows. A foreign server is never stopped.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("chats.json");
    fllm_app::store::Store { theme: "light".into(), ..Default::default() }.save(&path).unwrap();
    let root = fllm_app::firststart::engine_root(&path);
    let variant = platform_variant();
    let vdir = fllm_app::firststart::variant_dir(&root, variant);
    std::fs::create_dir_all(&vdir).unwrap();
    let exe = fllm_app::firststart::engine_binary(&vdir);
    let exe_name = exe.file_name().unwrap().to_str().unwrap().to_string();
    let old_exe = std::path::PathBuf::from(format!("{}{}", exe.display(), fllm_app::selfupdate::OLD));
    // new engine (never answers), previous engine (answers)
    let new_bin = fake_engine(&vdir, &exe_name, false);
    let old_bin = fake_engine(&vdir, &format!("{exe_name}.prev"), true);
    std::fs::copy(&old_bin, &old_exe).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&old_exe, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    let journal = format!(r#"{{"from_version":"0.2.5","to_version":"0.2.6","variant":"{}","exe_existed":true,"added":[],"replaced":["{exe_name}"],"state":"installed"}}"#, variant.marker());
    std::fs::write(vdir.join(fllm_app::firststart::ENGINE_PENDING), journal).unwrap();
    // the app started the new engine through the real start (the folder's
    // fake engine never answers; version.txt is this app's version)
    std::fs::write(vdir.join("version.txt"), env!("CARGO_PKG_VERSION")).unwrap();
    let _ = &new_bin;
    let (mut app, _t) = fllm_app::app::start(path.clone(), None, false);
    assert_eq!(app.owned_binary(), Some(new_bin.clone()), "the real start chose the folder engine");
    assert!(matches!(app.fs.state, FsState::SwapPending { .. }));
    // wait until the started engine wrote its pid
    let pid_file = vdir.join(format!("{exe_name}.pid"));
    let mut pid_before = String::new();
    for _ in 0..40 {
        if let Ok(s) = std::fs::read_to_string(&pid_file) { pid_before = s.trim().to_string(); if !pid_before.is_empty() { break; } }
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    assert!(!pid_before.is_empty(), "the started engine is running");
    // the never-marker belongs to the harness copy of the new engine, not to
    // the product files: the restored previous engine must answer again
    let _ = std::fs::remove_file(format!("{}.never", exe.display()));
    let _task = app.update(Message::Fs(FsEvent::SwapBack));
    // previous engine file restored
    assert_eq!(std::fs::read(&exe).unwrap(), std::fs::read(&old_bin).unwrap(), "previous engine back in place");
    // the started engine was stopped (its pid is gone)
    let gone = !pid_alive(&pid_before);
    assert!(gone, "the started engine was stopped before the exchange (pid {pid_before})");
    // connecting state, page closed
    assert!(!app.fs_open(), "the page closes after Go back");
    assert!(matches!(app.server_state(), fllm_app::app::Server::Connecting), "connecting state after Go back: {:?}", app.server_state());
    // the previous engine answers without an app restart
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    let base = app.base_url().to_string();
    let mut last_err = String::new();
    let ans = rt.block_on(async {
        for _ in 0..40 {
            match fllm_app::api::fetch_model(&base).await {
                Ok(r) => return Some(r),
                Err(e) => last_err = e.shown(),
            }
            tokio::time::sleep(std::time::Duration::from_millis(250)).await;
        }
        None
    });
    assert!(ans.is_some(), "the previous engine answers after Go back (base {base}, last error: {last_err}; owned: {:?})", app.owned_binary());
    assert_eq!(app.owned_binary(), Some(exe.clone()), "the app now runs the previous engine binary");
}

#[test]
fn two_waiting_swaps_end_with_a_running_engine() {
    // Two variants pending at once: Back on the first page, Keep on the
    // second -- after both decisions an engine answers. (The first decision
    // stops the started engine; nothing may be left unstarted.)
    if !two_variants_here() {
        // macOS starts one variant only: a second waiting swap has no page
        // there (see a_swap_of_a_variant_this_system_never_starts_has_no_page)
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("chats.json");
    fllm_app::store::Store { theme: "light".into(), ..Default::default() }.save(&path).unwrap();
    let root = fllm_app::firststart::engine_root(&path);
    // both variants: new engine answers, previous engine also present
    let mut exes = Vec::new();
    for variant in [Variant::Cuda, Variant::Amd] {
        let vdir = fllm_app::firststart::variant_dir(&root, variant);
        std::fs::create_dir_all(&vdir).unwrap();
        let exe = fllm_app::firststart::engine_binary(&vdir);
        let exe_name = exe.file_name().unwrap().to_str().unwrap().to_string();
        let old_exe = std::path::PathBuf::from(format!("{}{}", exe.display(), fllm_app::selfupdate::OLD));
        let new_bin = fake_engine(&vdir, &exe_name, true);
        let old_bin = fake_engine(&vdir, &format!("{exe_name}.prev"), true);
        std::fs::copy(&old_bin, &old_exe).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&old_exe, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        std::fs::write(vdir.join("version.txt"), env!("CARGO_PKG_VERSION")).unwrap();
        let label = variant.marker();
        let journal = format!(r#"{{"from_version":"0.2.5","to_version":"0.2.6","variant":"{label}","exe_existed":true,"added":[],"replaced":["{exe_name}"],"state":"installed"}}"#);
        std::fs::write(vdir.join(fllm_app::firststart::ENGINE_PENDING), journal).unwrap();
        let _ = new_bin;
        exes.push((variant, exe, old_exe));
    }
    let (mut app, _t) = fllm_app::app::start(path, None, false);
    assert_eq!(app.fs_pending_count(), 2, "both swaps wait");
    // Back on the current page (the newest pending), then Keep on the next
    let _ = app.update(Message::Fs(FsEvent::SwapBack));
    let _ = app.update(Message::Fs(FsEvent::SwapKeep));
    assert_eq!(app.fs_pending_count(), 0, "both decisions are done");
    assert!(!app.fs_open(), "the page is closed after both decisions");
    // an engine answers without an app restart
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    let base = app.base_url().to_string();
    let mut last_err = String::new();
    let ans = rt.block_on(async {
        for _ in 0..40 {
            match fllm_app::api::fetch_model(&base).await {
                Ok(r) => return Some(r),
                Err(e) => last_err = e.shown(),
            }
            tokio::time::sleep(std::time::Duration::from_millis(250)).await;
        }
        None
    });
    assert!(ans.is_some(), "an engine answers after Back then Keep (base {base}, last error: {last_err}; owned: {:?})", app.owned_binary());
}

#[test]
fn an_answer_confirms_the_swap_of_the_started_variant_not_only_the_last_one() {
    // Two swaps wait; the app started the CUDA engine (not the newest
    // pending, AMD): its answer confirms the CUDA swap exactly.
    if !two_variants_here() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("chats.json");
    fllm_app::store::Store { theme: "light".into(), ..Default::default() }.save(&path).unwrap();
    let root = fllm_app::firststart::engine_root(&path);
    let mut dirs = Vec::new();
    for variant in [Variant::Cuda, Variant::Amd] {
        let vdir = fllm_app::firststart::variant_dir(&root, variant);
        std::fs::create_dir_all(&vdir).unwrap();
        let exe = fllm_app::firststart::engine_binary(&vdir);
        let exe_name = exe.file_name().unwrap().to_str().unwrap().to_string();
        let old_exe = std::path::PathBuf::from(format!("{}{}", exe.display(), fllm_app::selfupdate::OLD));
        std::fs::write(&exe, b"new-engine").unwrap();
        std::fs::write(&old_exe, b"old-engine").unwrap();
        std::fs::write(vdir.join("version.txt"), env!("CARGO_PKG_VERSION")).unwrap();
        let label = variant.marker();
        let journal = format!(r#"{{"from_version":"0.2.5","to_version":"0.2.6","variant":"{label}","exe_existed":true,"added":[],"replaced":["{exe_name}"],"state":"installed"}}"#);
        std::fs::write(vdir.join(fllm_app::firststart::ENGINE_PENDING), journal).unwrap();
        dirs.push((variant, vdir, exe, old_exe));
    }
    // the app started the CUDA engine through the real start (its folder
    // holds a fake that answers; AMD has a plain file and is not chosen
    // because the fitting build for this machine-free decision is CUDA)
    {
        let vdir = dirs[0].1.clone();
        fake_engine(&vdir, dirs[0].2.file_name().unwrap().to_str().unwrap(), true);
    }
    let (mut app, _t) = fllm_app::app::start(path, None, false);
    assert_eq!(app.fs_pending_count(), 2, "both swaps wait: {:?}", app.fs_pending_count());
    // the app started the CUDA engine (the first pending, not the last)
    let (cuda, cuda_dir, _e, cuda_old) = &dirs[0];
    let _ = cuda;
    let _ = app.update(Message::Connected(Ok(ModelInfo::new("qwen", 8192))));
    assert!(!cuda_dir.join(fllm_app::firststart::ENGINE_PENDING).exists(), "the CUDA swap is committed by its answer");
    assert!(!cuda_old.exists(), "the CUDA previous copy is deleted");
    let (_amd, amd_dir, _e2, amd_old) = &dirs[1];
    assert!(amd_dir.join(fllm_app::firststart::ENGINE_PENDING).exists(), "the AMD swap still waits");
    assert!(amd_old.exists(), "the AMD previous copy stays");
    assert_eq!(app.fs_pending_count(), 1, "exactly the answered swap was confirmed");
}

#[test]
fn go_back_with_a_foreign_server_changes_only_the_files() {
    // The app did not start the server it uses (a foreign one answers on
    // 8080): Go back puts the previous engine back and stays connected to
    // that server -- no second engine is started beside it.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("chats.json");
    fllm_app::store::Store { theme: "light".into(), ..Default::default() }.save(&path).unwrap();
    let root = fllm_app::firststart::engine_root(&path);
    let variant = platform_variant();
    let vdir = fllm_app::firststart::variant_dir(&root, variant);
    std::fs::create_dir_all(&vdir).unwrap();
    let exe = fllm_app::firststart::engine_binary(&vdir);
    let exe_name = exe.file_name().unwrap().to_str().unwrap().to_string();
    let old_exe = std::path::PathBuf::from(format!("{}{}", exe.display(), fllm_app::selfupdate::OLD));
    std::fs::write(&exe, b"new-engine").unwrap();
    std::fs::write(&old_exe, b"old-engine").unwrap();
    std::fs::write(vdir.join("version.txt"), env!("CARGO_PKG_VERSION")).unwrap();
    let journal = format!(r#"{{"from_version":"0.2.5","to_version":"0.2.6","variant":"{}","exe_existed":true,"added":[],"replaced":["{exe_name}"],"state":"installed"}}"#, variant.marker());
    std::fs::write(vdir.join(fllm_app::firststart::ENGINE_PENDING), journal).unwrap();
    // the foreign server the app uses (started by the test, not held by the app)
    let foreign_bin = fake_engine(&vdir, "foreign-engine", true);
    let log = dir.path().join("server.log");
    let (foreign, _pipe) = fllm_app::sidecar::Sidecar::start_managed(&foreign_bin, fllm_app::sidecar::probe_port(), &log).unwrap();
    let foreign_url = foreign.url.clone();
    let (mut app, _t) = App::with(foreign_url.clone(), path);
    assert!(matches!(app.fs.state, FsState::SwapPending { .. }));
    assert!(app.owned_binary().is_none(), "the app owns no server here");
    let _task = app.update(Message::Fs(FsEvent::SwapBack));
    assert_eq!(std::fs::read(&exe).unwrap(), b"old-engine", "the files were exchanged");
    assert_eq!(app.base_url(), foreign_url.as_str(), "still connected to the server the app was using");
    assert!(app.owned_binary().is_none(), "no second engine was started beside it");
    // the foreign server still answers (it may need a moment after its own start)
    let mut alive = false;
    for _ in 0..20 {
        if fllm_app::sidecar::answers(&foreign_url) { alive = true; break; }
        std::thread::sleep(std::time::Duration::from_millis(200));
    }
    assert!(alive, "the foreign server still runs");
    drop(foreign);
}

#[test]
fn the_swap_page_stays_clickable_while_the_engine_is_starting() {
    // A swap is waiting and the started engine has not answered yet, so the
    // app is switching: the swap page must stay on top and its buttons must
    // take a real click; the switching card must not be drawn over it.
    let (mut app, _dir) = fresh_app();
    app.fs.state = FsState::SwapPending { from_version: "0.2.5".into(), to_version: "0.2.6".into(), variant: fllm_app::selfupdate::Variant::Cuda };
    let _ = app.update(Message::LoadModel("/models/qwen.gguf".into()));
    assert!(app.switching(), "the engine is starting behind the page");
    let mut ui = sim(&app);
    assert!(ui.find("The server is starting\u{2026}").is_err(), "no switching card over the swap page");
    assert!(ui.find(fllm_app::firststart_strings::swap_keep()).is_ok(), "keep button present");
    assert!(ui.find(fllm_app::firststart_strings::swap_back()).is_ok(), "go-back button present");
    // the page itself says the engine is starting now
    assert!(ui.find(fllm_app::firststart_strings::engine_starting_line()).is_ok(), "the page says the engine is starting");
    drop(ui);
    let mut ui = sim(&app);
    ui.click(fllm_app::firststart_strings::swap_back()).expect("go back takes a click while switching");
    let msgs: Vec<Message> = ui.into_messages().collect();
    assert!(msgs.iter().any(|m| matches!(m, Message::Fs(FsEvent::SwapBack))), "the click reached the page: {msgs:?}");
}

#[test]
fn the_offer_flow_does_not_close_a_waiting_swap_page() {
    // A swap waits (its page stands from the recovery); then the card probe
    // and the release read of the first answer arrive: Looked, ReleaseRead,
    // Build must not move the page away from the waiting swap.
    let dir = tempfile::tempdir().unwrap();
    let (path, _exe, _old_exe) = stored_swap(&dir);
    let (mut app, _t) = App::with("http://127.0.0.1:9".into(), path);
    assert!(matches!(app.fs.state, FsState::SwapPending { .. }), "the swap page stands: {:?}", app.fs.state);
    let machine = nvidia_machine();
    let _ = app.update(Message::Fs(FsEvent::Looked(Ok(machine))));
    assert!(matches!(app.fs.state, FsState::SwapPending { .. }), "after Looked: {:?}", app.fs.state);
    let release = release();
    let _ = app.update(Message::Fs(FsEvent::ReleaseRead(Ok(Some(release)))));
    assert!(matches!(app.fs.state, FsState::SwapPending { .. }), "after ReleaseRead: {:?}", app.fs.state);
    let _ = app.update(Message::Fs(FsEvent::Build));
    assert!(matches!(app.fs.state, FsState::SwapPending { .. }), "after Build: {:?}", app.fs.state);
    assert!(app.fs_open(), "the swap page is still open");
    // and an error of the card probe does not eat it either
    let _ = app.update(Message::Fs(FsEvent::Looked(Err("no card".into()))));
    assert!(matches!(app.fs.state, FsState::SwapPending { .. }), "after Looked(Err): {:?}", app.fs.state);
}
