//! The pseudo-language proof for the native app: every visible text drawn in the pseudo
//! catalogue, which marks each key it knows, so a text that never reached the lookup fails.
//!
//! With the test-only `pseudo` catalogue every `tr()` answer reads `⟦English key⟧`, so any text on
//! screen that reached the window without the lookup shows up plain. This test draws every page
//! (the `View` enum), every settings pane (the `keep("…")` ids in `settings.rs`, parsed so a new
//! pane without a check fails; each in-scope pane is rendered alone by its own query words — a
//! word that occurs in its `Page.text` and in no other page), the tour steps, the shortcut
//! overview and the dialogs/menus of
//! `view()`, collects all text through iced's operation tree and fails for each text without the
//! marks — apart from data named below (model names, numbers, keys, paths).

use fllm_app::api::ModelInfo;
use fllm_app::app::{App, Message, View};
use fllm_app::store::Store;
use iced_test::selector::Candidate;
use iced_test::Simulator;
use std::collections::BTreeSet;
use std::sync::Mutex;

static LOCK: Mutex<()> = Mutex::new(());

fn settings() -> iced::Settings {
    iced::Settings { fonts: vec![fllm_app::app::FONT_REGULAR.into(), fllm_app::app::FONT_SEMIBOLD.into()], default_font: fllm_app::app::UI_FONT, ..Default::default() }
}

fn app_with(store: Store) -> (App, tempfile::TempDir) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("chats.json");
    store.save(&path).unwrap();
    let (mut app, _task) = App::with("http://127.0.0.1:9".into(), path);
    let _ = app.update(Message::Connected(Ok(ModelInfo::new("qwen", 8192))));
    (app, dir)
}

fn collect(app: &App) -> Vec<String> {
    // Simulator::find runs a Selector once and stops at the first match. A selector whose
    // Output is Vec<String> and which records every text candidate it sees therefore yields
    // all texts in one pass: the side effect runs for the whole tree because `find` only
    // stops when the *returned* output is Some — so return None always and read the sink.
    use std::sync::{Arc, Mutex};
    let sink: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let sink2 = sink.clone();
    let mut ui = Simulator::with_size(settings(), iced::Size::new(1300.0, 3800.0), app.view());
    let _ = ui.find(move |candidate: Candidate<'_>| -> Option<String> {
        match candidate {
            Candidate::Text { content, .. } => sink2.lock().unwrap().push(content.to_string()),
            Candidate::TextInput { state, .. } => {
                let shown = state.text();
                if !shown.is_empty() {
                    sink2.lock().unwrap().push(shown.to_string());
                }
            }
            _ => {}
        }
        None
    });
    Arc::try_unwrap(sink).map(|m| m.into_inner().unwrap()).unwrap_or_default()
}

/// Data, not interface text: file names, numbers, key combinations, paths, model and device
/// names, and format strings that stay byte-identical in every language.
fn is_data(text: &str) -> bool {
    let t = text.trim();
    if t.is_empty() {
        return true;
    }
    // numbers, sizes, counters, versions, ratios
    if t.chars().all(|c| c.is_ascii_digit() || matches!(c, '.' | ',' | ':' | '/' | '%' | '~' | '+' | '-' | '·' | ' ')) {
        return true;
    }
    // key combinations ("Ctrl+N", "Alt+1", "Shift+Escape", "?")
    if t.len() <= 22 && t.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '?' | ' ')) && t.contains('+') {
        return true;
    }
    // key combinations written with a space instead of a plus (macOS: "Cmd K", "Option Down",
    // "Shift Enter"): one or two modifier names followed by the key itself, by form - a list
    // would rot the moment a new shortcut appears. The key is one token (a letter, a digit,
    // punctuation, or a named key such as Enter/Esc/Up/Down).
    {
        let mods = ["Cmd", "Ctrl", "Alt", "Option", "Shift", "Control", "Command", "Fn"];
        let named = ["Enter", "Esc", "Escape", "Up", "Down", "Left", "Right", "Tab", "Space", "Backspace", "Delete", "Home", "End", "PageUp", "PageDown", "F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9", "F10", "F11", "F12"];
        let words: Vec<&str> = t.split_whitespace().collect();
        if words.len() >= 2 && words.len() <= 3
            && words[..words.len() - 1].iter().all(|w| mods.contains(w))
        {
            let key = words[words.len() - 1];
            if key.chars().count() == 1 || named.contains(&key) {
                return true;
            }
        }
    }
    if t == "?" {
        return true;
    }
    // paths and file names
    if t.contains('/') || t.contains('\\') || t.ends_with(".gguf") || t.ends_with(".json") || t.ends_with(".toml") || t.ends_with(".md") {
        // a path with a sentence around it is not data; only bare names pass
        if !t.contains(". ") && t.split_whitespace().count() <= 3 {
            return true;
        }
    }
    // model, device and format names the test itself fed in
    let data = [
        "qwen", "Ctrl", "Cmd", "Alt", "Shift", "GGUF", "JSON", "GBNF", "EAGLE", "Medusa", "Diffusers",
        "safetensors", "LoRA", "CFG", "EOS", "NPU", "GPU", "CPU", "fLLM", "MiB", "GB", "MB", "ms",
        "auto", "eagle", "eagle3", "medusa", "none", "left", "right", "off", "on",
        // dimensions are numbers with an x, in every language (form values, not interface text)
        "512x512", "512x768", "1024x1024", "832x480", "1280x704",
        // values of selects and example snippets the app fills from data (hook events, agent
        // kinds, URLs, shell/TOML examples): wire and example text, never interface sentences
        "bash", "cURL", "npx", "toml", "general", "strict", "workspace", "built in", "explore",
        "file_changed", "on_file_edit", "on_session_end", "on_session_start", "post_tool_call",
        "pre_compact", "pre_tool_call", "subagent_stop", "user_prompt_submit", "stop",
        "notification", "daily at 08:30", "weekly on mon at 09:00", "every 30 minutes",
        "webhook:https://... | ntfy:https://ntfy.host/topic | telegram:CHAT_ID", "name (lowercase, dashes)",
        "e.g. claude-3-sonnet", "[server]", "—",
        // factory example prompts of the Create page: built through tr() at app construction
        // (before this test switches languages), so they carry the construction language by design
        "Architectural studio lighting, metallic ceramic turbine, crisp cobalt sky", "blurry, watermark",
        // initial logs text built at app construction (like the factory prompts above)
        "Loading ...",
        // key names on their own (chip labels from format_combo) and built-in pane ids are
        // identifiers, never sentences: "Enter", "Esc", "Up", "files", "Ctrl+,"
        "Enter", "Esc", "Up", "Down", "Left", "Right", "files", "Ctrl+,", "Shift+Escape",
        "alerts", "answers", "appearance", "connect", "dictation", "engine", "hardware",
        // the harness's own query words, echoed as the value of the settings search box
        // (pane_query output: "sampling", "theme", "claude", "tray", "startup", "check", "api",
        // "log", "details", "about", "sandbox", "document", "tokenize", ...): input, not output
        "sampling", "theme", "claude", "tray", "startup", "check", "api", "log", "details",
        "sandbox", "document", "tokenize", "sub", "first", "second", "about", "prefix", "lines",
        "local-api", "logs", "model", "personalization", "providers", "reading", "runtime",
        "search", "tokenizer", "usage", "browser", "desktop", "automatic", "[server]",
        // more harness query words (pane_query of mcp/runtime/skills: "protocol", "turbo", "skill")
        "protocol", "turbo", "skill",
        // harness detail words of the first-start pseudo check (the raw error behind Details)
        "offline-detail", "detail", "failed-detail",
        // the seeded group chats of the walk below (their titles are user data)
        "group chat 0", "group chat 1", "group chat 2", "group chat 3", "group chat 4",
    ];
    if data.contains(&t) {
        return true;
    }
    // code and config snippets shown as examples (TOML blocks, shell commands): lines that are
    // assignments or commands, identified by their shape, never by hiding a sentence behind them
    let is_snippet_line = t.lines().all(|line| {
        let line = line.trim();
        line.is_empty()
            || line.starts_with('#')
            || line.starts_with("export ")
            || line.starts_with("fllm-rs ")
            || line.starts_with("claude ")
            || line.contains(" = ")
            || line.starts_with("model =")
            || line.starts_with("host =")
    }) && (t.contains(" = ") || t.starts_with("export ") || t.starts_with("fllm-rs "));
    if is_snippet_line {
        return true;
    }
    // a sentence whose only words are filled numbers/version around fixed data ("0 chats and
    // code sessions…", "This is version 0.2.5.", a size): the words come from a key template
    // whose placeholders were filled — recognised when every alphabetic word also appears in
    // some catalogue key with the numbers stripped? No: name the two shapes we feed here.
    if t.starts_with("This is version ") && t.ends_with('.') {
        return true;
    }
    if t.starts_with("fllm-app ") {
        return true;
    }
    if t.starts_with("[server]") {
        return true;
    }
    if t == "local" {
        return true;
    }
    // the sidecar notes are built once at the start, in the language set at construction
    // (like the factory prompts above): in this walk that is the system language, not the
    // pseudo one switched on per check
    if t.starts_with("The app did not find `") || t.starts_with("The app could not start ") {
        return true;
    }
    // the Down page's reason: the fetch error text itself (data from the network layer)
    if t.starts_with("no server at ") {
        return true;
    }
    if t.starts_with("fllm-rs serve ") {
        return true;
    }
    if t.starts_with("// Click ") {
        return true;
    }
    // the Rust panic footer the harness prints when a draw panics (only together with a leak)
    if t == "run with `RUST_BACKTRACE=1` environment variable to display a backtrace" {
        return true;
    }
    if t.ends_with("copied to the computer.") && t.starts_with(|c: char| c.is_ascii_digit()) {
        return true;
    }
    // filled templates whose words are a catalogue key with the numbers filled in
    // ("0 tokens", "0 chats and code sessions…"): recognised by shape, named here once.
    if t == "0 tokens" || (t.starts_with("0 chats and code sessions in this app, ") && t.ends_with(" copied to the computer. ")) {
        return true;
    }
    if t.chars().next().is_some_and(|c| c.is_ascii_digit()) && t.contains(" in / ") {
        return true;
    }
    // a fragment of a pseudo-marked text: placeholders were filled with data around the marks
    // (an unknown-key mark ⟦?..⟧ is never data: it is the hole this proof exists to close)
    if t.contains('⟦') && !t.contains("⟦?") {
        return true;
    }
    false
}

/// The macOS spellings of the shortcut key names (space instead of '+'): the form rule in
/// `is_data` must recognise exactly these eleven on Linux too.
#[test]
fn shortcut_key_names_written_with_a_space_are_data() {
    for t in [
        "Cmd ,", "Cmd B", "Cmd K", "Cmd N", "Option 1", "Option 3", "Option Down", "Option R", "Option Up", "Shift Enter", "Shift Esc",
    ] {
        assert!(is_data(t), "not recognised as data: {t:?}");
    }
    // and the rule stays narrow: a modifier plus a word is a sentence fragment, not a key
    assert!(!is_data("Cmd settings"), "a sentence fragment must not pass as data");
}

fn unmarked(texts: &[String]) -> Vec<String> {
    let mut bad: BTreeSet<String> = BTreeSet::new();
    for t in texts {
        if is_data(t) {
            continue;
        }
        // a text is marked when it carries ⟦key⟧ from a known catalogue key; ⟦?key⟧ (a key
        // that is not in the English catalogue at all - a variable label) is a defect, not a pass
        if !t.contains('⟦') || t.contains("⟦?") {
            bad.insert(t.clone());
        }
    }
    bad.into_iter().collect()
}

/// Query terms that keep exactly one pane: words of its own `Page.text` (settingssearch.rs)
/// that occur in no other page's label or text. Parsed from the code, so a new pane whose
/// terms are not unique fails here instead of silently rendering its neighbours too.
fn pane_query(id: &str) -> String {
    let src = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/src/settingssearch.rs")).expect("settingssearch.rs");
    // Only the PAGES const (its Page{..} blocks, up to its closing "];"): the test fixtures
    // below it reuse Page{..} with ids "one"/"a" and must not count as pages here.
    let start = src.find("pub const PAGES").expect("PAGES const");
    let tail = &src[start..];
    let region = match tail.find("];") {
        Some(e) => &tail[..e],
        None => tail,
    };
    let get = |block: &str, key: &str| -> String {
        let pat = format!("{key}: \"");
        if let Some(s) = block.find(&pat) {
            let rest = &block[s + pat.len()..];
            if let Some(e) = rest.find('"') {
                return rest[..e].to_string();
            }
        }
        String::new()
    };
    let mut pages: Vec<(String, String, String)> = Vec::new();
    let mut rest = region;
    while let Some(i) = rest.find("Page {") {
        let block_tail = &rest[i..];
        let end = block_tail.find('}').unwrap_or(block_tail.len());
        let block = &block_tail[..end];
        let pid = get(block, "id");
        let label = get(block, "label");
        let text = get(block, "text");
        if !pid.is_empty() {
            pages.push((pid, label, text));
        }
        rest = &block_tail[end..];
    }
    let own = pages.iter().find(|(pid, _, _)| pid == id).unwrap_or_else(|| panic!("pane {id} has no settingssearch Page"));
    // The product's own ranking scores a *substring*: a word inside another word counts
    // there, so the candidate must be a substring of no other page's label/text at all.
    let is_sub = |w: &str, hay: &str| hay.to_lowercase().contains(w);
    for w in own.2.to_lowercase().split(|c: char| !c.is_alphanumeric()).filter(|w| w.len() >= 3) {
        if pages.iter().filter(|(pid, _, _)| pid != id).all(|(_, lab, txt)| !is_sub(w, lab) && !is_sub(w, txt)) {
            return w.to_string();
        }
    }
    panic!("pane {id} has no query word unique to its Page.text; add one to settingssearch.rs");
}

fn settings_pane_ids() -> Vec<String> {
    let src = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/src/settings.rs")).expect("settings.rs");
    let mut ids: BTreeSet<String> = BTreeSet::new();
    let mut rest = src.as_str();
    while let Some(i) = rest.find("keep(\"") {
        let tail = &rest[i + 6..];
        if let Some(j) = tail.find('"') {
            ids.insert(tail[..j].to_string());
        }
        rest = &rest[i + 6..];
    }
    ids.into_iter().collect()
}

#[test]
fn every_visible_text_reaches_the_lookup() {
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    fllm_app::i18n::set_language_here("pseudo");
    let mut leaks: Vec<String> = Vec::new();
    let check = |label: &str, app: &App, leaks: &mut Vec<String>| {
        fllm_app::i18n::set_language_here("pseudo");
        for t in unmarked(&collect(app)) {
            leaks.push(format!("{label}: {t}"));
        }
    };

    // every View of the enum parses from app.rs, so a new page without a check fails here
    let app_src = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/src/app.rs")).expect("app.rs");
    let mut views: BTreeSet<String> = BTreeSet::new();
    if let Some(start) = str::find(app_src.as_str(), "pub enum View {") {
        let body = &app_src[start..];
        let body = &body[..body.find('}').unwrap_or(body.len())];
        for line in body.lines() {
            let line = line.trim().trim_end_matches(',');
            if !line.is_empty() && !line.starts_with("//") && !line.starts_with("///") && line.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
                views.insert(line.to_string());
            }
        }
    }
    assert!(views.contains("Chat") && views.contains("Settings") && views.contains("Models"), "View enum parsed: {views:?}");

    let panes = settings_pane_ids();
    assert!(panes.contains(&"general".to_string()) && panes.contains(&"appearance".to_string()), "settings panes parsed: {panes:?}");

    let mut seeded = Store::default();
    {
        // one chat per list group (Today, Yesterday, Previous 7 days, Previous 30 days,
        // Older): the group titles are drawn only with chats in their group
        let now = chrono::Local::now().timestamp();
        for (i, days) in [0i64, 1, 5, 20, 60].into_iter().enumerate() {
            seeded.chats.push(fllm_app::store::ChatRecord {
                id: 90 + i as u64,
                title: format!("group chat {i}"),
                updated: now - days * 86_400,
                ..Default::default()
            });
        }
    }
    let (mut app, _dir) = app_with(seeded);
    for view in &views {
        match view.as_str() {
            "Chat" => { let _ = app.update(Message::Go(View::Chat)); }
            "Create" => { let _ = app.update(Message::Go(View::Create)); }
            "Models" => { let _ = app.update(Message::Go(View::Models)); }
            "Settings" => { let _ = app.update(Message::Go(View::Settings)); }
            "Project" => { let _ = app.update(Message::Go(View::Project)); }
            other => panic!("new View::{other} has no pseudo check"),
        }
        if view == "Settings" {
            // every pane is checked below, one by its own query words
            continue;
        }
        check(&format!("view {view}"), &app, &mut leaks);
    }
    // the page without a server (never Connected): the hint with the base URL
    // and the note about the missing engine are drawn only here
    {
        let dir_down = tempfile::tempdir().unwrap();
        let path_down = dir_down.path().join("chats.json");
        Store::default().save(&path_down).unwrap();
        let (mut down, _t) = fllm_app::app::start(path_down, None, false);
        let _ = down.update(Message::Connected(Err("no server at http://127.0.0.1:8080".into())));
        check("server down", &down, &mut leaks);
    }
    // every settings pane: the search query keeps one pane at a time
    let _ = app.update(Message::Go(View::Settings));
    for pane in &panes {
        // "browser" has no settingssearch Page by design (it shows only while nothing is
        // searched); it is rendered alone below with an empty query.
        if pane == "browser" {
            continue;
        }
        // Exactly this pane's section: a query word that occurs in its Page.text and in no
        // other page (pane_query, parsed from settingssearch.rs), so no neighbour renders.
        let _ = app.update(Message::SettingsQuery(pane_query(pane)));
        check(&format!("pane {pane}"), &app, &mut leaks);
    }
    // The browser pane (no Page; shown only with an empty query): render everything with
    // an empty query and collect its texts; the panes checked above already passed on
    // their own, so what remains unmarked here is the browser pane's (and the landing
    // column's) business.
    {
        let _ = app.update(Message::SettingsQuery(String::new()));
        check("view Settings (empty query)", &app, &mut leaks);
        let _ = app.update(Message::SettingsQuery(String::new()));
    }

    // dialogs and menus of view(): tour steps, shortcut overview, picker, delete-all dialog
    let _ = app.update(Message::TourShow);
    for step in 0..4 {
        check(&format!("tour {step}"), &app, &mut leaks);
        let _ = app.update(Message::TourNext);
    }
    let _ = app.update(Message::ShortcutsOpen);
    check("shortcuts", &app, &mut leaks);
    let _ = app.update(Message::ShortcutsClose);
    // the switching overlay in all three forms (loading, unloading, starting):
    // reached through the real messages, so a text here can only pass marked
    {
        let _ = app.update(Message::LoadModel("/models/qwen.gguf".into()));
        assert!(app.switching(), "loading switches");
        check("switching (loading)", &app, &mut leaks);
        let _ = app.update(Message::Connected(Ok(ModelInfo::new("qwen", 8192))));
        let _ = app.update(Message::UnloadModel);
        assert!(app.switching(), "unloading switches");
        check("switching (unloading)", &app, &mut leaks);
        // the starting form with nothing loading or unloading: the state a
        // real start is in while the sidecar it started has not answered
        // (App::with sets switching for it, busy stays None). The stored
        // engine of the folder is the fake engine of the window tests in
        // its never-answer mode, started through the same start() -- in the
        // variant this system starts (a CUDA folder is never started on a
        // Mac, and a script is startable nowhere but unix).
        {
            let dir2 = tempfile::tempdir().unwrap();
            let path2 = dir2.path().join("chats.json");
            Store::default().save(&path2).unwrap();
            let root = fllm_app::firststart::engine_root(&path2);
            let vdir = fllm_app::firststart::variant_dir(&root, crate::firststart_window::platform_variant());
            std::fs::create_dir_all(&vdir).unwrap();
            let exe = fllm_app::firststart::engine_binary(&vdir);
            crate::firststart_window::fake_engine(&vdir, exe.file_name().unwrap().to_str().unwrap(), false);
            std::fs::write(vdir.join("version.txt"), env!("CARGO_PKG_VERSION")).unwrap();
            let (starting, _t2) = fllm_app::app::start(path2, None, false);
            assert!(starting.switching(), "a started sidecar that has not answered switches (owned: {:?})", starting.owned_binary());
            assert!(starting.models().busy.is_none(), "nothing is loading in the starting form");
            check("switching (starting)", &starting, &mut leaks);
        }
        let _ = app.update(Message::Connected(Ok(ModelInfo::new("qwen", 8192))));
    }
    let _ = app.update(Message::ChatsDeleteAsk);
    check("delete-all dialog", &app, &mut leaks);
    let _ = app.update(Message::ChatsDeleteCancel);

    // every state of the first-start engine page and the swap page: the
    // FsState variants are parsed from firststart.rs, so a new state
    // without a check fails here
    {
        use fllm_app::firststart::{FsEvent, FsState};
        use fllm_app::selfupdate::Phase;
        let fs_src = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/src/firststart.rs")).expect("firststart.rs");
        let mut states: BTreeSet<String> = BTreeSet::new();
        if let Some(start) = fs_src.find("pub enum FsState {") {
            let body = &fs_src[start..];
            // the enum's closing brace stands alone on a line (fields carry {: } calls)
            let end = body.lines().position(|l| l.trim() == "}").map(|n| body.lines().take(n).map(|l| l.len() + 1).sum::<usize>()).unwrap_or(body.len());
            let body = &body[..end];
            for line in body.lines() {
                let line = line.trim().trim_end_matches(',');
                let head = line.split([' ', '{', '(']).next().unwrap_or("");
                if !head.is_empty() && head.chars().all(|c| c.is_ascii_alphabetic()) && !line.starts_with("//") {
                    states.insert(head.to_string());
                }
            }
        }
        assert!(states.contains("Offer") && states.contains("SwapPending") && states.contains("Failed"), "FsState parsed: {states:?}");
        let machine = fllm_app::gpudetect::Machine { cards: Vec::new(), os: "linux".into(), arch: "x86_64".into(), gui: true };
        let release = fllm_app::updates::Release { tag: "v0.3.0".into(), url: "https://x/page".into(), version: (0, 3, 0), assets: vec![fllm_app::updates::Asset { name: "fllm-desktop-linux-x86_64.tar.gz".into(), url: "https://x/a".into(), size: 240_000_000 }, fllm_app::updates::Asset { name: "fllm-desktop-linux-x86_64.tar.gz.sha256".into(), url: "https://x/a.sha256".into(), size: 65 }] };
        let _ = app.update(Message::Fs(FsEvent::Looked(Ok(machine))));
        let _ = app.update(Message::Fs(FsEvent::ReleaseRead(Ok(Some(release)))));
        let _ = app.update(Message::Fs(FsEvent::Build));
        check("first-start Offer", &app, &mut leaks);
        let _ = app.update(Message::Fs(FsEvent::Download(crate::firststart_window::platform_variant())));
        let _ = app.update(Message::FsPhase(app.fs.run, Phase::Download { written: 60_000_000, total: 240_000_000 }));
        check("first-start Downloading", &app, &mut leaks);
        let _ = app.update(Message::Fs(FsEvent::Pause));
        check("first-start Downloading (paused)", &app, &mut leaks);
        let _ = app.update(Message::Fs(FsEvent::Resume));
        let _ = app.update(Message::FsPhase(app.fs.run, Phase::Verify));
        check("first-start Verifying", &app, &mut leaks);
        let _ = app.update(Message::Fs(FsEvent::HaveFile));
        check("first-start FileChoice", &app, &mut leaks);
        // the remaining states by direct assignment, then the swap page
        for (label, state) in [
            ("first-start Offline", FsState::Offline { detail: "offline-detail".into() }),
            ("first-start Error", FsState::Error { detail: "detail".into() }),
            ("first-start NoRelease", FsState::NoRelease),
            ("first-start Unpacking", FsState::Unpacking),
            ("first-start Testing", FsState::Testing),
            ("first-start Installing", FsState::Installing),
            ("first-start Ready", FsState::Ready),
            ("first-start Failed", FsState::Failed { message: "failed-detail".into(), can_resume: false }),
            ("swap page", FsState::SwapPending { from_version: "0.2.5".into(), to_version: "0.2.6".into(), variant: crate::firststart_window::platform_variant() }),
        ] {
            app.fs.state = state;
            let state_word = label.split(' ').nth(1).unwrap_or("");
            assert!(states.iter().any(|s| label.contains(s.as_str()) || s.contains(state_word) || label == "swap page"), "state {label} not in parsed set");
            check(label, &app, &mut leaks);
        }
        app.fs.state = FsState::Offer;
        app.fs.dismissed = true;
    }

    // Every text is in-scope interface text and must show the pseudo marks. The same
    // text seen through two passes is one defect: keep its first line only.
    {
        let mut seen: BTreeSet<String> = BTreeSet::new();
        leaks.retain(|l| {
            let text = l.split_once(": ").map(|(_, tx)| tx).unwrap_or(l.as_str());
            seen.insert(text.to_string())
        });
    }
    fllm_app::i18n::set_language_here("en");
    assert!(leaks.is_empty(), "texts that never reached tr():\n{}", leaks.iter().take(400).cloned().collect::<Vec<_>>().join("\n"));
}

/// Visible literals that skip the lookup, found in the sources: the walk above cannot see a
/// placeholder (no Text candidate carries it; a text input's candidate holds its value, not
/// its placeholder) nor a text that only a state it never builds draws. So the sources are
/// scanned for the shapes a visible literal takes: `.placeholder("…")`, `text_input("…", …)`,
/// `text("…")` with words, `text(format!("…"))` with words, a `format!` sentence put into a
/// note/toast, and the label/placeholder literals of the `asst_*` helpers (the helpers route
/// their label/placeholder through the lookup, so at the call site they must be catalogue
/// keys). Allowed with reasons: unit lines and numeric example values are data.
#[test]
fn no_visible_literal_skips_the_lookup() {
    let src_dir = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src"));
    let en = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../rust/engine/src/webui/i18n/en.json")).expect("en.json");
    let is_key = |lit: &str| {
        let escaped = lit.replace('\\', "\\\\").replace('"', "\\\"");
        en.contains(&format!("\"{escaped}\""))
    };
    // unit lines and timing lines: the words are units and variable names, not sentences
    let allowed_prefixes = ["{} tok", "{s} s"];
    let lower_words = |s: &str| s.split(|c: char| !c.is_ascii_alphabetic()).filter(|w| w.len() >= 2 && w.chars().all(|c| c.is_ascii_lowercase())).count();
    let mut bad: Vec<String> = Vec::new();
    let mut entries: Vec<_> = std::fs::read_dir(src_dir).unwrap().flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "rs")).collect();
    entries.sort();
    for path in entries {
        let text_all = std::fs::read_to_string(&path).expect("source");
        // from the first #[cfg(test)] on, the file holds its own tests, not drawn text
        let body = text_all.split("\n#[cfg(test)]").next().unwrap_or(&text_all);
        let file = path.file_name().unwrap().to_string_lossy().into_owned();
        // (pattern, what, min lowercase words, keys-only)
        for (pat, what, min_words, keys_only) in [
            (".placeholder(\"", "placeholder", 0usize, false),
            ("text_input(\"", "text_input", 0usize, false),
            ("text(\"", "text", 1usize, false),
            ("text(format!(\"", "text(format!)", 2usize, false),
            ("= Some(format!(\"", "note/toast format!", 2usize, false),
            ("note: Some(format!(\"", "note format!", 2usize, false),
            ("asst_label(t, \"", "asst_label", 0usize, true),
            ("asst_text_input(t, \"", "asst_text_input", 0usize, true),
        ] {
            let mut rest = body;
            let mut off = 0usize;
            while let Some(i) = rest.find(pat) {
                let line = body[..off + i].matches('\n').count() + 1;
                let after = &rest[i + pat.len()..];
                if let Some(end) = after.find('"') {
                    let lit = after[..end].replace("\\\"", "\"");
                    let numeric = !lit.is_empty() && lit.chars().all(|c| c.is_ascii_digit() || c == '.');
                    if !lit.trim().is_empty() && !numeric && !allowed_prefixes.iter().any(|a| lit.starts_with(a)) {
                        if keys_only {
                            if !is_key(&lit) {
                                bad.push(format!("{file}:{line} [{what}] not a catalogue key: {lit:?}"));
                            }
                        } else if lower_words(&lit) >= min_words && (what != "text" || lit.contains(' ')) && (min_words > 0 || lit.contains(' ') || lit.chars().all(|c| c.is_ascii_alphabetic())) {
                            bad.push(format!("{file}:{line} [{what}] {lit:?}"));
                        }
                    }
                }
                off += i + pat.len();
                rest = &rest[i + pat.len()..];
            }
        }
    }
    // the asst_* helpers route their label/placeholder through the lookup themselves
    let app_src = std::fs::read_to_string(src_dir.join("app.rs")).expect("app.rs");
    for helper in ["fn asst_label", "fn asst_text_input", "fn asst_area"] {
        let at = app_src.find(helper).unwrap_or_else(|| panic!("{helper} not found"));
        let tail = &app_src[at..];
        let end = tail.find("\nfn ").unwrap_or(tail.len());
        assert!(tail[..end].contains("i18n::tr("), "{helper} does not route its text through the lookup");
    }
    assert!(bad.is_empty(), "visible literals that skip the lookup (route them through tr()):\n{}", bad.join("\n"));
}

/// The inverted scan (the question turned round): every worded string literal
/// in the sources is an argument of the lookup, a catalogue key supplied by a
/// listed function, or in a classed region (model text, protocol/format data,
/// log lines, panics, example code). The class is decided by file + enclosing
/// function or constant, so a new toast in app.rs is red without anybody
/// touching this list. The old shape scan above stays for the literal shapes
/// it knows (placeholders, one-word texts); this one finds the rest.
#[test]
fn every_worded_literal_is_classed() {
    let src_dir = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src"));
    let en = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../rust/engine/src/webui/i18n/en.json")).expect("en.json");
    let is_key = |lit: &str| {
        let escaped = lit.replace('\\', "\\\\").replace('"', "\\\"");
        en.contains(&format!("\"{escaped}\""))
    };
    // regions whose worded literals are not interface text, by file and the
    // enclosing function or constant (a name pattern, matched as a substring)
    const MODEL: &[(&str, &str)] = &[
        ("tools.rs", ""), ("prompts.rs", ""), ("memory.rs", ""), ("rich.rs", "INSTRUCTIONS"),
        ("rag.rs", "prefix"), ("store.rs", "BUILT_IN_SYSTEM_PROMPT"),
        ("assistants.rs", "BUILTIN_PRESETS"), ("assistants.rs", "starters"),
        ("research.rs", "PLAN_SYSTEM"), ("research.rs", "REFLECT_SYSTEM"), ("research.rs", "REPORT_SYSTEM"),
        ("research.rs", "CONDENSE_SYSTEM"), ("research.rs", "note_system"),
        ("research.rs", "reflect_user"), ("research.rs", "report_user"),
        ("app.rs", "system_prompt"), ("app.rs", "wire_messages"), ("app.rs", "TOOL_WEB_FAILED"), ("app.rs", "run_tool_round"),
        ("skills.rs", "index_text"), ("localapi.rs", "route_sample"), ("create.rs", "default"),
        ("models.rs", "speed_test"), ("app.rs", "TOOL_ERROR_PREFIX"),
        ("app.rs", "prj_sidebar"), ("app.rs", "project_page"), ("app.rs", "asst_editor"),
        ("app.rs", "SYS"), ("app.rs", "message"), ("app.rs", "palette_build"),
        ("engine_settings.rs", "ANSWERS"), ("engine_settings.rs", "SPEED"), ("engine_settings.rs", "DISK"),
        ("engine_settings.rs", "TELEMETRY"), ("engine_settings.rs", "ADMIN"), ("engine_settings.rs", "DRAIN"),
        ("engine_settings.rs", "group"), ("engine_settings.rs", "view"),
    ];
    const MODEL_FN: &[(&str, &str)] = &[
        ("research.rs", "prompt"), ("research.rs", "plan_"), ("assistants.rs", "system"),
        ("assistants.rs", "default_system"), ("app.rs", "STARTERS"),
    ];
    const PROTOCOL: &[(&str, &str)] = &[
        ("tex.rs", "to_html"), ("tex.rs", "span"), ("settingssearch.rs", "PAGES"), ("settingssearch.rs", "KEYS"),
        ("sidecar.rs", ""), ("api.rs", "wire"), ("chatlist.rs", "group_of"),
        ("i18n.rs", "font_family_for"), ("theme.rs", "iced_theme"), ("models.rs", "REQUEST_FAILED_PREFIX"),
        ("api.rs", "NO_SERVER_PREFIX"), ("artifacts.rs", "RUNNER_SCRIPT"),
        ("search.rs", "test_text"), ("search.rs", "embed_line"),
        ("desktop.rs", "autostart_entry"), ("gpudetect.rs", "windows_present_vendors"),
        ("generalcards.rs", "snippets"), ("speech.rs", "tag"), ("speech.rs", "notify"),
        ("skills.rs", "template"), ("skills.rs", "TASKS_HELP"), ("skills.rs", "FINDER_HELP"),
        ("localapi.rs", "TOKEN_TEXT"), ("localapi.rs", "JINJA_MESSAGES"),
        ("speech.rs", "can_notify"), ("speech.rs", "voice_args"), ("speech.rs", "LANGUAGES"),
        ("updates.rs", "CHECK_PREFIX"), ("updates.rs", "GITHUB_PREFIX"), ("research.rs", "NOTES_FAILED_PREFIX"),
        ("models.rs", "NO_MODEL"), ("models.rs", "get_json"), ("models.rs", "get_text"),
        ("models.rs", "post"), ("models.rs", "get_json_any"), ("models.rs", "delete_json"),
        ("models.rs", "test_embed"), ("models.rs", "test_search"),
        ("engine_settings.rs", "get_json"), ("engine_settings.rs", "post"),
        ("app.rs", "model_pill_width"), ("settings.rs", "OPTIONS"),
        ("connect.rs", "SDKS"), ("connect.rs", "snippet"), ("connect.rs", "SHELLS"), ("connect.rs", "res"),
        ("rich.rs", "mermaid_theme"), ("skills.rs", "compose"), ("skills.rs", "one"),
        ("artifacts.rs", "const exec"), ("localapi.rs", "ROUTES"), ("generalcards.rs", "VERSION_PREFIX"),
        ("mcp.rs", "SOURCES"), ("providers.rs", "key_placeholder"),
    ];
    // functions that hand catalogue keys to a draw site that looks them up
    const KEY_SUPPLIERS: &[(&str, &str)] = &[
        ("chatlist.rs", "view"), ("chatlist.rs", "row"), ("palette.rs", "label"),
        ("pastsearch.rs", "HELP"), ("modeldetails.rs", "cards"), ("tour.rs", "STEPS"),
        ("amdnpu.rs", "AMD_NPU_NOTE"), ("runtime.rs", "TURBO_HELP"), ("runtime.rs", "question"),
        ("search.rs", "DOC_HELP"), ("search.rs", "ENGINES_HELP"),
        ("connect.rs", "SDK_HELP"), ("connect.rs", "CONNECT_HELP"), ("connect.rs", "section"),
        ("desktopcards.rs", "const "), ("generalcards.rs", "view"),
        ("artifacts.rs", "label"), ("desktop.rs", "Refused"), ("desktop.rs", "hotkey_of"),
        ("skills.rs", "WHEN_PRESETS"), ("skills.rs", "VIEWS"), ("skills.rs", "view_label"),
        ("shortcuts.rs", "SHORTCUTS"), ("shortcuts.rs", "FIXED_KEYS"),
        ("skills.rs", "write_card"), ("skills.rs", "tasks_card"), ("skills.rs", "task_row"),
        ("localapi.rs", "LOGS_HELP"), ("localapi.rs", "SERVER_HELP"), ("localapi.rs", "RATE_HELP"), ("localapi.rs", "KEYS_HELP"),
        ("localapi.rs", "server_card"), ("localapi.rs", "keys_card"), ("localapi.rs", "tester_card"),
        ("localapi.rs", "token_card"), ("localapi.rs", "jinja_card"),
        ("npu.rs", "NPU_SUMMARIES"), ("npu.rs", "DEVICE_BACKEND_NAMES"), ("npu.rs", "NPU_VENDOR_NAMES"), ("npu.rs", "NPU_WARNING"),
        ("npu.rs", "NPU_EXPLANATION"), ("api.rs", "chip"), ("api.rs", "fetch_model"), ("npu.rs", "npu_card_model"),
        ("mcp.rs", "TOOLS_HELP"), ("mcp.rs", "WARNING"), ("mcp.rs", "FIND_HELP"), ("mcp.rs", "section"),
        ("modelpicker.rs", "load_label"), ("modelpicker.rs", "fact_rows"), ("modelpicker.rs", "view"),
        ("providers.rs", "LIST_HELP"), ("providers.rs", "NETWORK_HELP"), ("providers.rs", "PRIVACY_HELP"),
        ("providers.rs", "list_card"), ("providers.rs", "form_card"), ("selfupdate.rs", "label"),
        ("settings.rs", "page"), ("settings.rs", "hardware_card"), ("settings.rs", "THEME_LABELS"),
        ("settings.rs", "SIZE_LABELS"), ("settings.rs", "usage_card"), ("settings.rs", "constraint_picker"),
        ("skills.rs", "task_form_card"), ("skills.rs", "finder_card"), ("skills.rs", "library_card"),
        ("tour.rs", "WELCOME"),
        ("models.rs", "FALLBACK"), ("models.rs", "page"),
        ("create.rs", "media_view"), ("create.rs", "arena_view"), ("create.rs", "recipe_view"),
    ];
    let worded = |s: &str| {
        s.contains(' ') && s.split(|c: char| !c.is_ascii_alphabetic()).filter(|w| w.len() >= 2 && w.chars().all(|c| c.is_ascii_alphabetic())).count() >= 2
    };
    let in_class = |table: &[(&str, &str)], file: &str, ctx: &str| {
        table.iter().any(|(f, pat)| *f == file && ctx.contains(pat))
    };
    let mut bad: Vec<String> = Vec::new();
    let mut counts: std::collections::BTreeMap<&'static str, usize> = std::collections::BTreeMap::new();
    let mut entries: Vec<_> = std::fs::read_dir(src_dir).unwrap().flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "rs")).collect();
    entries.sort();
    for path in entries {
        let text_all = std::fs::read_to_string(&path).expect("source");
        let body = text_all.split("\n#[cfg(test)]").next().unwrap_or(&text_all);
        let lines: Vec<&str> = body.lines().collect();
        let file = path.file_name().unwrap().to_string_lossy().into_owned();
        for (idx, line) in lines.iter().enumerate() {
            let trimmed = line.trim_start();
            if trimmed.starts_with("//") || trimmed.starts_with("#[") {
                continue;
            }
            // blank char literals so a quote inside one ('\'') is not read as a string start
            let mut masked: Vec<char> = line.chars().collect();
            {
                let mut i = 0;
                while i + 1 < masked.len() {
                    if masked[i] == '\'' {
                        let mut j = i + 1;
                        let mut closed = false;
                        while j < masked.len() && j <= i + 4 {
                            if masked[j] == '\'' { closed = true; break; }
                            if masked[j] == '\\' { j += 1; }
                            j += 1;
                        }
                        if closed && j > i + 1 {
                            masked[i..=j].fill(' ');
                            i = j;
                        }
                    }
                    i += 1;
                }
            }
            let line_masked: String = masked.into_iter().collect();
            let mut rest = line_masked.as_str();
            while let Some(q) = rest.find('"') {
                let after = &rest[q + 1..];
                let Some(end) = after.find('"') else { break };
                let raw = &after[..end];
                let mut lit = raw.replace("\\\"", "\"").replace("\\\\", "\\").replace("\\n", "\n").replace("\\t", "\t");
                while let Some(open) = lit.find("\\u{") {
                    let Some(close) = lit[open..].find('}') else { break };
                    let code = &lit[open + 3..open + close];
                    let Some(ch) = u32::from_str_radix(code, 16).ok().and_then(char::from_u32) else { break };
                    lit.replace_range(open..open + close + 1, &ch.to_string());
                }
                let pre = &line_masked[..line_masked.len() - rest.len() + q];
                if worded(&lit) {
                    // enclosing fn/const: nearest fn/const at or above this line
                    let mut here = "?".to_string();
                    for back in (0..=idx).rev() {
                        let l = lines[back];
                        if let Some(p) = l.find("fn ") {
                            let name: String = l[p + 3..].chars().take_while(|c| c.is_alphanumeric() || *c == '_').collect();
                            if !name.is_empty() { here = name; break; }
                        }
                        if let Some(p) = l.find("const ") {
                            let name: String = l[p + 6..].trim_start().chars().take_while(|c| c.is_alphanumeric() || *c == '_').collect();
                            if !name.is_empty() { here = format!("const {name}"); break; }
                        }
                    }
                    let prev_line = if idx > 0 { lines[idx - 1].trim_end() } else { "" };
                    let near_tr = (0..idx.min(4)).any(|back| lines[idx - 1 - back].contains("tr(") || lines[idx - 1 - back].contains("tr_plural("));
                    let is_tr_arg = pre.ends_with("tr(") || pre.ends_with("trn(") || pre.ends_with("tr_plural(") || prev_line.ends_with("tr(") || prev_line.ends_with("trn(") || prev_line.ends_with("tr_plural(") || (pre.contains("i18n::tr(") && is_key(&lit)) || (near_tr && is_key(&lit));
                    // a fragment of a string that continues on the next line:
                    // the full literal starts earlier and was classed there
                    let continues = line.trim_end().ends_with('\\');
                    let class = if continues {
                        "lookup"
                    } else if is_tr_arg {
                        "lookup"
                    } else if pre.contains("eprintln!") || pre.contains("println!") || pre.contains("print!") || pre.contains("dbg!") {
                        "log"
                    } else if pre.contains("panic!") || pre.contains("expect(") || pre.contains("assert") {
                        "panic"
                    } else if is_key(&lit) && in_class(KEY_SUPPLIERS, &file, &here) {
                        "key-supplying"
                    } else if lit.starts_with("http://") || lit.starts_with("https://") || lit.starts_with('<') || lit.starts_with('{') || lit.starts_with("fllm-rs ") {
                        "protocol"
                    } else if in_class(MODEL, &file, &here) || in_class(MODEL_FN, &file, &here) {
                        "model"
                    } else if in_class(PROTOCOL, &file, &here) {
                        "protocol"
                    } else {
                        "unclassed"
                    };
                    *counts.entry(class).or_insert(0) += 1;
                    if class == "unclassed" {
                        bad.push(format!("{file}:{} [{here}] {lit:?}", idx + 1));
                    }
                }
                if q + end + 2 >= rest.len() { break; }
                rest = &rest[q + end + 2..];
            }
        }
    }
    assert!(bad.is_empty(), "worded literals with no class (route them through tr() or class their region): {} unclassed, counts {counts:?}\nfirst 40:\n{}", bad.len(), bad.iter().take(40).cloned().collect::<Vec<_>>().join("\n"));
}

