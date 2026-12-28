//! Settings > Runtime in the window: the two cards of `runtime.js` with the lines the server
//! sent, the question before the turbo switch goes on, and the line that says a save worked
//! (the `spane-runtime` pane of `shell.html`).

use fllm_app::app::{App, Message, View};
use fllm_app::runtime::{Confirm, Status};
use fllm_app::store::Store;
use iced::Size;
use iced_test::Simulator;
use serde_json::json;

fn settings() -> iced::Settings {
    iced::Settings {
        fonts: vec![fllm_app::app::FONT_REGULAR.into(), fllm_app::app::FONT_SEMIBOLD.into()],
        default_font: fllm_app::app::UI_FONT,
        ..Default::default()
    }
}

fn app(theme: &str) -> (App, tempfile::TempDir) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("chats.json");
    Store { theme: theme.into(), ..Default::default() }.save(&path).unwrap();
    let (mut app, _task) = App::with("http://127.0.0.1:9".into(), path);
    let _ = app.update(Message::Connected(Err("no server at http://127.0.0.1:9: connection refused".into())));
    (app, dir)
}

fn sim(app: &App) -> Simulator<'_, Message> {
    Simulator::with_size(settings(), Size::new(1280.0, 1600.0), app.view())
}

/// Writes the drawing under `ui-snapshots/<name>.png`: the two cards of the pane on their own,
/// with the question over them when there is one. The settings page is taller than a texture the
/// CI GPUs accept — wgpu refuses more than 4096 there, which is what turned the wide drawing of
/// the whole page red on Windows and macOS — and the drawing is of the section either way; the
/// `find` assertions of the tests walk the whole page, whatever the window is.
fn save_png(app: &App, name: &str, say: &str, confirm: Option<Confirm>) {
    let t = app.tokens();
    let theme = app.theme();
    let status = answer(false);
    let view = fllm_app::runtime::RuntimeView { status: Some(&status), say };
    let mut content = fllm_app::runtime::section(t, view);
    if let Some(kind) = confirm {
        content = iced::widget::stack![
            content,
            fllm_app::app::backdrop(Message::RuntimeConfirmCancel),
            fllm_app::runtime::confirm_window(t, kind)
        ]
        .into();
    }
    let mut ui = Simulator::with_size(settings(), Size::new(1100.0, 1700.0), content);
    let shot = ui.snapshot(&theme).expect("the software renderer draws the view");
    let dir = std::path::PathBuf::from(
        std::env::var("FLLM_SNAPSHOT_DIR").unwrap_or_else(|_| format!("{}/ui-snapshots", env!("CARGO_TARGET_TMPDIR"))),
    );
    std::fs::create_dir_all(&dir).unwrap();
    let prefix = format!("{name}-");
    for old in std::fs::read_dir(&dir).unwrap().flatten().filter(|e| e.file_name().to_string_lossy().starts_with(&prefix)) {
        let _ = std::fs::remove_file(old.path());
    }
    shot.matches_image(dir.join(format!("{name}.png"))).expect("the picture is written");
}

/// The answer of `GET /api/studio/runtime` as the server sends it now: the turbo switch and
/// the file it lives in. (An older installation's answer carried the sandbox fields too; the
/// removed keys are simply not read.)
fn answer(turbo: bool) -> Status {
    serde_json::from_value(json!({
        "turbo": turbo,
        "file": "/home/marco/.fllm/runtime.json"
    }))
    .expect("the answer of the server")
}

/// The Runtime page: the one card that is left, with its switch and its line.
#[test]
fn the_turbo_card_says_what_the_server_said() {
    let _lang = fllm_app::i18n::LANG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    fllm_app::i18n::set_language("en");
    let (mut app, _dir) = app("dark");
    let _ = app.update(Message::Go(View::Settings));
    let _ = app.update(Message::RuntimeLoaded(Ok(answer(false))));

    let mut ui = sim(&app);
    ui.find("Enable turbo").expect("its switch");
    ui.find(fllm_app::runtime::TURBO_HELP).expect("its description");
    save_png(&app, "runtime-cards", "", None);
}

/// A switch asks before it goes on, and the answer of the save is drawn and said (`Saved.` of
/// `rtStatus`).
#[test]
fn a_switch_asks_before_it_goes_on_and_the_answer_says_so() {
    let _lang = fllm_app::i18n::LANG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    fllm_app::i18n::set_language("en");
    let (mut app, _dir) = app("light");
    let _ = app.update(Message::Go(View::Settings));
    let _ = app.update(Message::RuntimeLoaded(Ok(answer(false))));

    let _ = app.update(Message::RuntimeTurbo(true));
    assert_eq!(app.runtime_confirm, Some(Confirm::Turbo), "the Studio asks first");
    let mut ui = sim(&app);
    ui.find("Turbo removes every permission question. Continue?")
        .expect("the question of `confirmDialog`");
    save_png(&app, "runtime-confirm", "", Some(Confirm::Turbo));
    drop(ui);

    // the dialog is answered with Cancel: nothing is asked of the server again
    let _ = app.update(Message::RuntimeConfirmCancel);
    assert!(app.runtime_confirm.is_none(), "the dialog is closed");


    // the answer of the save draws the card again and says it worked
    let _ = app.update(Message::RuntimeSaved(Ok(answer(true))));
    let mut ui = sim(&app);
    ui.find("Saved.").expect("the line of rtStatus");
    ui.find("Turbo").expect("the card follows the answer");
}

/// A server that does not answer says so in the line of `rtStatus` (`Could not read the
/// setting: …` of `load()`).
#[test]
fn a_read_that_failed_says_what_went_wrong() {
    let _lang = fllm_app::i18n::LANG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    fllm_app::i18n::set_language("en");
    let (mut app, _dir) = app("light");
    let _ = app.update(Message::Go(View::Settings));
    let _ = app.update(Message::RuntimeLoaded(Err("no server at http://127.0.0.1:9: connection refused".into())));

    let mut ui = sim(&app);
    ui.find("Could not read the setting: no server at http://127.0.0.1:9: connection refused")
        .expect("the line of rtStatus");
    // nothing of the card is drawn before an answer came (`status: None`)
    assert!(ui.find("Turbo is on").is_err(), "no line of a status that was never read");
}
