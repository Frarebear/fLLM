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
        cards: vec![Card { name: "NVIDIA GeForce RTX 4070".into(), kind: CardKind::Nvidia, vendor: "10de".into(), device: String::new(), target: None, compute: Some((8, 9)), driver: Some((575, 51, 2)), hip_runtime: None }],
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
        "NVIDIA GeForce RTX 4070 (NVIDIA), driver 575.51.2",
        fllm_app::firststart_strings::download_engine(),
        fllm_app::firststart_strings::more_engines(),
        fllm_app::firststart_strings::have_file(),
        fllm_app::firststart_strings::continue_without(),
    ] {
        assert!(ui.find(words).is_ok(), "{words}");
    }
    assert!(ui.find(fllm_app::firststart_strings::driver_fits("575.51.2")).is_ok());
    assert!(ui.find("Recommended engine: fllm-desktop-linux-x86_64-cuda.tar.gz: 240.0 MB").is_ok(), "the offer line carries the size");
    // the others are behind More engines
    assert!(ui.find("AMD (HIP) -- ").is_err(), "the AMD build is not listed before More");
    drop(ui);
    let _ = app.update(Message::Fs(FsEvent::ToggleMore));
    let mut ui = sim(&app);
    assert!(ui.find("AMD (HIP) -- fllm-desktop-linux-x86_64-rocm.tar.gz: 240.0 MB (this PC cannot start it)").is_ok(), "behind More engines the AMD build is listed, marked as not startable here: {:?}", app.fs.offer.as_ref().map(|o| o.decision.offers.iter().map(|x| (x.variant, x.can_start)).collect::<Vec<_>>()));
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
    let _ = app.update(Message::FsDone(app.fs.run, Err(fllm_app::firststart_strings::broken_download().into())));
    assert!(matches!(&app.fs.state, FsState::Failed { can_resume: true, .. }), "{:?}", app.fs.state);
    let _ = app.update(Message::Fs(FsEvent::Resume));
    assert!(matches!(app.fs.state, FsState::Downloading { .. }));
    let _ = app.update(Message::FsDone(app.fs.run, Ok(())));
    assert_eq!(app.fs.state, FsState::Testing, "the staged engine is started once before it replaces anything");
    let mut ui = sim(&app);
    assert!(ui.find(fllm_app::firststart_strings::testing()).is_ok());
}
