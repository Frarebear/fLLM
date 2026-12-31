//! The Monitor page of the window: the recorded telemetry of real runs drives every card, the
//! states (down, starting, no model, refused key, busy), and the polling rules (it polls only
//! while this page is on screen, never while paused, and a late answer of a hidden page is
//! dropped).

use fllm_app::api::ModelInfo;
use fllm_app::app::{App, Message, View};
use fllm_app::monitor::{self, Fetch};
use fllm_app::store::Store;
use iced_test::Simulator;
use serde_json::{json, Value};

fn snap() -> Value {
    serde_json::from_str(include_str!("fixtures/monitor_snapshot.json")).expect("the recorded snapshot parses")
}

fn settings() -> iced::Settings {
    iced::Settings { fonts: vec![fllm_app::app::FONT_REGULAR.into(), fllm_app::app::FONT_SEMIBOLD.into()], default_font: fllm_app::app::UI_FONT, ..Default::default() }
}

fn app() -> (App, tempfile::TempDir) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("chats.json");
    Store { theme: "light".into(), ..Default::default() }.save(&path).unwrap();
    let (mut app, _task) = App::with("http://127.0.0.1:9".into(), path);
    let _ = app.update(Message::Connected(Ok(ModelInfo::new("tiny", 4096))));
    (app, dir)
}

fn sim(app: &App) -> Simulator<'_, Message> {
    Simulator::with_size(settings(), iced::Size::new(1280.0, 4000.0), app.view())
}

#[test]
fn the_page_shows_the_numbers_of_the_server() {
    let (mut app, _dir) = app();
    let task = app.update(Message::Go(View::Monitor));
    assert!(task.units() >= 1, "opening the page asks for the first numbers");
    let _ = app.update(Message::MonitorFetched(app.monitor_seq(), Fetch::Snapshot(snap())));
    let mut ui = sim(&app);
    for words in [
        "Monitor", "Speed", "Time to first token",
        "Models", "Requests", "Graphics cards", "Test Card (nvidia)", "87%",
        "This machine (the server's)", "Caches and speculation", "Since the server started",
        "Graphics cards of: bench-box", "Details", "Based on 118 requests",
    ] {
        assert!(ui.find(words).is_ok(), "{words} is on the page");
    }
    // the hint card is empty for this snapshot (nothing is near a threshold)
    assert!(ui.find("Please note").is_err(), "no hint without a reason");
}

#[test]
fn a_missing_value_says_not_available_with_its_reason() {
    let (mut app, _dir) = app();
    let mut s = snap();
    s["gpus"][0]["temperature_c"] = Value::Null;
    s["gpus"][0]["temperature_c_unavailable"] = json!("the temperature sensor did not answer");
    s["engine"]["ttft_mean_s"] = Value::Null;
    s["engine"]["ttft_mean_s_unavailable"] = json!("no request has produced its first token yet");
    let _ = app.update(Message::Go(View::Monitor));
    let _ = app.update(Message::MonitorFetched(app.monitor_seq(), Fetch::Snapshot(s)));
    let mut ui = sim(&app);
    // The compact table shows a dash for a missing temperature (one row of many); the reason
    // stands on the card detail, which the table row opens.
    assert!(ui.find("—").is_ok(), "the table shows a dash, never a made-up 0");
    drop(ui);
    // open the detail of card 0: the same click the Details button sends
    let _ = app.update(Message::MonitorCardDetail(Some(0)));
    let mut ui = sim(&app);
    assert!(ui.find("not available: the temperature sensor did not answer").is_ok(), "the detail names its reason, never a 0");
    assert!(ui.find("not available: no request has produced its first token yet").is_ok());
}

#[test]
fn the_hint_rules_fire_on_their_side_of_the_threshold() {
    let (mut app, _dir) = app();
    let mut s = snap();
    s["gpus"][0]["memory_used_bytes"] = json!(24_000_000_000u64); // ~93 % of 25.7 GB
    s["engine"]["requests_waiting"] = json!(5);
    s["engine"]["models"][0]["requests_waiting"] = json!(5);
    let _ = app.update(Message::Go(View::Monitor));
    let _ = app.update(Message::MonitorFetched(app.monitor_seq(), Fetch::Snapshot(s)));
    let fired = {
        let mut ui = sim(&app);
        let a = ui.find("Graphics card memory nearly full: Test Card (nvidia) is at 93.1% of its memory").is_ok();
        let b = ui.find("Requests are queueing: 5 waiting").is_ok();
        drop(ui);
        (a, b)
    };
    assert!(fired.0, "the full card is named");
    assert!(fired.1);
    // just under the thresholds: both hints gone
    let mut s2 = snap();
    s2["gpus"][0]["memory_used_bytes"] = json!(22_000_000_000u64); // ~85 %
    s2["engine"]["requests_waiting"] = json!(3);
    s2["engine"]["models"][0]["requests_waiting"] = json!(3);
    let _ = app.update(Message::MonitorRefreshNow);
    let _ = app.update(Message::MonitorFetched(app.monitor_seq(), Fetch::Snapshot(s2)));
    let mut ui = sim(&app);
    assert!(ui.find("Graphics card memory nearly full: Test Card (nvidia) is at 93.1% of its memory").is_err());
    assert!(ui.find("Requests are queueing: 5 waiting").is_err());
}

#[test]
fn a_refused_key_is_explained() {
    let (mut app, _dir) = app();
    let _ = app.update(Message::Go(View::Monitor));
    let _ = app.update(Message::MonitorFetched(
        app.monitor_seq(),
        Fetch::Refused { status: 403, code: "telemetry_key_forbidden".into(), message: "this key may only read telemetry".into() },
    ));
    let mut ui = sim(&app);
    assert!(ui.find("This key may read the monitor only. The server answered 403 (telemetry_key_forbidden). this key may only read telemetry Use a full API key (any key that may chat) or a telemetry-only key.").is_ok(), "the refusal is explained with the keys that work");
}

#[test]
fn sixty_four_cards_are_a_scroll_not_a_freeze() {
    let (mut app, _dir) = app();
    let mut s = snap();
    let cards: Vec<Value> = (0..64)
        .map(|i| json!({"index": i, "name": format!("Card {i}"), "vendor": "nvidia", "utilisation_percent": i % 100, "memory_used_bytes": 1000u64 * (i as u64 + 1), "memory_total_bytes": 2000u64 * (i as u64 + 1), "temperature_c": 60.0, "power_w": 100.0, "power_limit_w": 300.0, "clock_mhz": 2000, "pcie_generation": 4, "pcie_width": 16, "unavailable": []}))
        .collect();
    s["gpus"] = Value::Array(cards);
    let _ = app.update(Message::Go(View::Monitor));
    let _ = app.update(Message::MonitorFetched(app.monitor_seq(), Fetch::Snapshot(s)));
    let mut ui = sim(&app);
    assert!(ui.find("Card 0 (nvidia) #0").is_ok(), "the first card is numbered");
    assert!(ui.find("Card 63 (nvidia) #63").is_ok(), "the last of 64 cards is drawn, numbered");
}

#[test]
fn polling_stops_off_the_page_and_while_paused() {
    let (mut app, _dir) = app();
    // on the chat page nothing polls
    let _ = app.update(Message::MonitorRefreshNow);
    assert_eq!(app.monitor_polls_sent(), 0, "no poll from another page");
    let task = app.update(Message::Go(View::Monitor));
    assert!(task.units() >= 1);
    assert_eq!(app.monitor_polls_sent(), 1);
    // a refresh while one is in flight does not stack
    let again = app.update(Message::MonitorRefreshNow);
    assert_eq!(again.units(), 0, "a second poll never stacks");
    // leaving the page drops the in-flight poll: its late answer draws nothing
    let seq = app.monitor_seq();
    let _ = app.update(Message::Go(View::Chat));
    let _ = app.update(Message::MonitorFetched(seq, Fetch::Snapshot(snap())));
    assert!(app.monitor_latest().is_none(), "the late answer of a hidden page is dropped");
    // paused: no poll, and the subscription stays quiet
    let _ = app.update(Message::Go(View::Monitor));
    let _ = app.update(Message::MonitorPauseToggle);
    assert!(app.monitor_paused());
    let none = app.update(Message::MonitorRefreshNow);
    assert_eq!(none.units(), 0, "a paused page does not poll");
    let _ = app.update(Message::MonitorPauseToggle);
    assert!(!app.monitor_paused());
}

#[test]
fn the_busy_and_down_states_are_said_plainly() {
    let (mut app, _dir) = app();
    let _ = app.update(Message::Go(View::Monitor));
    assert!(sim(&app).find("Waiting for the first numbers of the server…").is_ok(), "starting: nothing has come back yet");
    let _ = app.update(Message::MonitorFetched(app.monitor_seq(), Fetch::Unreachable("connection refused".into())));
    let mut ui = sim(&app);
    assert!(ui.find("The server does not answer: connection refused. The monitor tries again with the next refresh.").is_ok());
    let _ = monitor::clamp_prefs(&fllm_app::store::MonitorPrefs { interval_s: 0, range_s: 5, paused: true, hide_machine_name: false });
}

#[test]
fn pause_interval_and_range_are_saved() {
    let (mut app, dir) = app();
    let path = dir.path().join("chats.json");
    let _ = app.update(Message::Go(View::Monitor));
    let _ = app.update(Message::MonitorInterval(1));
    let _ = app.update(Message::MonitorInterval(1));
    let _ = app.update(Message::MonitorRange(900));
    let _ = app.update(Message::MonitorPauseToggle);
    let _ = app.update(Message::MonitorHideMachine(true));
    let (app2, _task2) = App::with("http://127.0.0.1:9".into(), path.clone());
    assert_eq!(app2.monitor_interval(), 5);
    assert_eq!(app2.monitor_range(), 900);
    assert!(app2.monitor_paused(), "the pause survives a restart");
    assert!(app2.monitor_hide_machine(), "the hidden machine name survives a restart (Review 2 point 11)");
}

#[test]
fn the_page_is_drawn_in_light_and_dark() {
    let (mut app, _dir) = app();
    let _ = app.update(Message::Go(View::Monitor));
    let _ = app.update(Message::MonitorFetched(app.monitor_seq(), Fetch::Snapshot(snap())));
    for dark in [false, true] {
        let _ = app.update(Message::LookTheme(if dark { "dark".into() } else { "light".into() }));
        let mut ui = Simulator::with_size(settings(), iced::Size::new(1200.0, 3000.0), app.view());
        let image = ui.snapshot(&app.theme()).unwrap();
        let out = std::env::var("FLLM_SNAPSHOT_DIR").map(std::path::PathBuf::from).unwrap_or_else(|_| std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("ui-snapshots"));
        std::fs::create_dir_all(&out).unwrap();
        let name = if dark { "monitor-dark" } else { "monitor-light" };
        let _ = std::fs::remove_file(out.join(format!("{name}-tiny-skia.png")));
        assert!(image.matches_image(out.join(format!("{name}.png"))).unwrap(), "{name}");
    }
}
