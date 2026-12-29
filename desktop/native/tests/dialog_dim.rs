//! A dialog of the window: the click beside it closes it, a click on it does not, and the page
//! behind it is dimmed once. Every dialog that stands on a `backdrop()` in `view()` is walked:
//! the click beside it must reach that backdrop (its close message), and the shade behind it
//! must be the shade of a single dim, not of two stacked ones.

use fllm_app::api::ModelInfo;
use fllm_app::app::{App, Message};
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

fn click_at(app: &App, x: f32, y: f32) -> Vec<Message> {
    let mut ui = Simulator::with_size(settings(), iced::Size::new(1100.0, 900.0), app.view());
    ui.point_at(iced::Point::new(x, y));
    let _ = ui.simulate(iced_test::simulator::click());
    ui.into_messages().collect()
}

/// (name, open it, the message a click beside the dialog must give)
type DialogCase = (&'static str, Box<dyn Fn(&mut App)>, &'static str);

fn dialogs() -> Vec<DialogCase> {
    vec![
        ("shortcuts", Box::new(|a: &mut App| { let _ = a.update(Message::ShortcutsOpen); }), "ShortcutsClose"),
        ("palette", Box::new(|a: &mut App| { let _ = a.update(Message::PaletteOpen); }), "PaletteClose"),
        ("remove the NPU model", Box::new(|a: &mut App| { let _ = a.update(Message::NpuRemove); }), "NpuRemoveCancel"),
        ("clear memory", Box::new(|a: &mut App| {
            a.store_mut().prefs.personal.memories.push(fllm_app::memory::Memory { id: "m1".into(), text: "fact".into(), created_at: 1, updated_at: 1, uses: 0, category: None });
            let _ = a.update(Message::MemClear);
        }), "MemClearCancel"),
        ("remember", Box::new(|a: &mut App| {
            a.store_mut().chats.push(fllm_app::store::ChatRecord { id: 1, title: "t".into(), ..Default::default() });
            let _ = a.update(Message::OpenChat(1));
            let _ = a.update(Message::Starter(0));
            let _ = a.update(Message::RememberOpen(0));
        }), "RememberCancel"),
        ("delete project", Box::new(|a: &mut App| {
            a.store_mut().projects.push(fllm_app::store::Project { id: "x".into(), name: "P".into(), ..Default::default() });
            let _ = a.update(Message::PrjDelete("x".into()));
        }), "PrjDeleteCancel"),
        ("pick project", Box::new(|a: &mut App| {
            a.store_mut().chats.push(fllm_app::store::ChatRecord { id: 1, title: "t".into(), ..Default::default() });
            let _ = a.update(Message::List(fllm_app::chatlist::ListMsg::SelectAll));
            let _ = a.update(Message::List(fllm_app::chatlist::ListMsg::MoveSelected));
        }), "PrjPick(None)"),
        ("diagnostics", Box::new(|a: &mut App| { let _ = a.update(Message::DiagnosticsBuilt(Ok("bundle".into()))); }), "DiagnosticsCancel"),
        ("temporary chat", Box::new(|a: &mut App| {
            let _ = a.update(Message::TempToggle);
            let _ = a.update(Message::Starter(0));
            let _ = a.update(Message::TempToggle);
        }), "TempCloseCancel"),
        ("clear past", Box::new(|a: &mut App| { let _ = a.update(Message::PastClearAsk); }), "PastClearCancel"),
        ("delete all chats", Box::new(|a: &mut App| {
            a.store_mut().chats.push(fllm_app::store::ChatRecord { id: 1, title: "t".into(), ..Default::default() });
            let _ = a.update(Message::ChatsDeleteAsk);
        }), "ChatsDeleteCancel"),
        ("engine ask", Box::new(|a: &mut App| { let _ = a.update(Message::EngineAsk(fllm_app::engine_settings::Ask::Reset)); }), "EngineAskCancel"),
        ("model picker", Box::new(|a: &mut App| { let _ = a.update(Message::Mp(fllm_app::modelpicker::MpMsg::Open(String::new()))); }), "Mp(Cancel)"),
        ("tour", Box::new(|a: &mut App| { let _ = a.update(Message::TourShow); }), "TourSkip"),
        ("turbo confirm", Box::new(|a: &mut App| { let _ = a.update(Message::RuntimeConfirm(fllm_app::runtime::Confirm::Turbo)); }), "RuntimeConfirmCancel"),
        ("remove provider", Box::new(|a: &mut App| { a.prov_remove = Some("x".into()); }), "ProvRemoveCancel"),
        ("remove MCP server", Box::new(|a: &mut App| { a.mcp_remove = Some("x".into()); }), "McpRemoveCancel"),
        ("delete skill", Box::new(|a: &mut App| { a.sk_remove = Some("x".into()); }), "SkDeleteCancel"),
        ("delete task", Box::new(|a: &mut App| { a.sc_remove = Some(("a".into(), "x".into())); }), "ScDeleteCancel"),
        ("first-start page", Box::new(|a: &mut App| {
            a.fs.state = fllm_app::firststart::FsState::SwapPending { from_version: "0.2.5".into(), to_version: "0.2.6".into(), variant: fllm_app::selfupdate::Variant::Cuda };
        }), "FsBackdrop"),
    ]
}

#[test]
fn the_click_beside_a_dialog_closes_it() {
    let mut wrong = Vec::new();
    for (name, open, close) in dialogs() {
        let (mut app, _dir) = fresh_app();
        open(&mut app);
        let got = click_at(&app, 6.0, 450.0);
        if !got.iter().any(|m| format!("{m:?}") == close) {
            wrong.push(format!("{name}: a click beside the dialog gave {got:?}"));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// The colour of the page far away from the dialog: the dim of one backdrop, not of two.
#[test]
fn the_page_behind_a_dialog_is_dimmed_once() {
    let shade = |app: &App| {
        let mut ui = Simulator::with_size(settings(), iced::Size::new(1100.0, 900.0), app.view());
        let shot = ui.snapshot(&app.theme()).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("shot");
        let _ = shot.matches_image(&path);
        let file = std::fs::read_dir(dir.path()).unwrap().next().unwrap().unwrap().path();
        let img = image::open(file).unwrap().to_rgb8();
        img.get_pixel(img.width() * 6 / 10, img.height() / 40).0[1] as i32
    };
    let (mut app, _dir) = fresh_app();
    let _ = app.update(Message::ShortcutsOpen);
    let one = shade(&app);
    let mut wrong = Vec::new();
    for (name, open, _close) in dialogs() {
        if name == "shortcuts" {
            continue;
        }
        let (mut app, _dir) = fresh_app();
        open(&mut app);
        let got = shade(&app);
        if (one - got).abs() > 3 {
            wrong.push(format!("{name}: the page behind it has shade {got}, behind shortcuts {one}"));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}
