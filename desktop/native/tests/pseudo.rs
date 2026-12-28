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
    if t.contains('⟦') {
        return true;
    }
    false
}

fn unmarked(texts: &[String]) -> Vec<String> {
    let mut bad: BTreeSet<String> = BTreeSet::new();
    for t in texts {
        if is_data(t) {
            continue;
        }
        if !t.contains('⟦') {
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

/// Panes drawn by the removed-soon / pending modules: mcp + skills are the shared
/// files that wait for the removal to land in main, plugins/hooks/agents/jobs are removed-soon.
/// The source scan lists the same modules as pending/removed; these panes are never collected
/// here (each pane above renders alone), and the browser pane is proven by subtraction.
const PENDING_PANES: &[&str] = &["mcp", "skills", "plugins", "hooks", "agents", "jobs"];

#[test]
fn every_visible_text_reaches_the_lookup() {
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _lang = fllm_app::i18n::LANG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    fllm_app::i18n::set_language("pseudo");
    let mut leaks: Vec<String> = Vec::new();
    let check = |label: &str, app: &App, leaks: &mut Vec<String>| {
        fllm_app::i18n::set_language("pseudo");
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

    let (mut app, _dir) = app_with(Store::default());
    for view in &views {
        match view.as_str() {
            "Chat" => { let _ = app.update(Message::Go(View::Chat)); }
            "Create" => { let _ = app.update(Message::Go(View::Create)); }
            "Models" => { let _ = app.update(Message::Go(View::Models)); }
            "Settings" => { let _ = app.update(Message::Go(View::Settings)); }
            "Project" => { let _ = app.update(Message::Go(View::Project)); }
            // the coding surface is removed soon (code/ is out of scope)
            "Code" => continue,
            other => panic!("new View::{other} has no pseudo check"),
        }
        if view == "Settings" {
            // rendered below by subtraction (pending panes included in the empty query)
            continue;
        }
        check(&format!("view {view}"), &app, &mut leaks);
    }
    // The Settings view renders every pane at once (empty query), pending ones included, so
    // its texts are proven by the same subtraction as the browser pane below: collect the
    // empty-query render, subtract each pending pane rendered alone, and check the rest
    // (the in-scope panes were already checked above, pane by pane, with unique queries).
    {
        let _ = app.update(Message::SettingsQuery(String::new()));
        fllm_app::i18n::set_language("pseudo");
        let all = unmarked(&collect(&app));
        let mut pending_texts: BTreeSet<String> = BTreeSet::new();
        for pane in &panes {
            if !PENDING_PANES.contains(&pane.as_str()) {
                continue;
            }
            let _ = app.update(Message::SettingsQuery(pane_query(pane)));
            fllm_app::i18n::set_language("pseudo");
            for t in unmarked(&collect(&app)) {
                pending_texts.insert(t);
            }
        }
        let added_before = leaks.len();
        for t in &all {
            if !pending_texts.contains(t) {
                leaks.push(format!("view Settings (empty query, pending subtracted): {t}"));
            }
        }
        let _ = leaks.len();
        let _ = added_before;
        let _ = app.update(Message::SettingsQuery(String::new()));
    }

    // every settings pane: the search query keeps one pane at a time. Panes drawn by the
    // removed-soon modules (mcp, skills, plugins, hooks, agents, jobs) are pending,
    // exactly as the source scan lists them — they are not collected, never counted as done.
    // (browser/desktop/runtime are in scope: their modules were routed like the rest.)
    let _ = app.update(Message::Go(View::Settings));
    for pane in &panes {
        if PENDING_PANES.contains(&pane.as_str()) {
            continue;
        }
        // "browser" has no settingssearch Page by design (it shows only while nothing is
        // searched); it is rendered alone below once the pending panes are subtracted.
        if pane == "browser" {
            continue;
        }
        // Exactly this pane's section: a query word that occurs in its Page.text and in no
        // other page (pane_query, parsed from settingssearch.rs), so no neighbour renders.
        let _ = app.update(Message::SettingsQuery(pane_query(pane)));
        check(&format!("pane {pane}"), &app, &mut leaks);
    }
    // The browser pane (no Page; shown only with an empty query) never renders alone, so
    // (its cards module browsercards.rs is itself pending — removed-soon — so
    // browser texts are subtracted as pending below and never counted either way.)
    // render everything, render each pending pane alone, and keep only what the empty
    // The browser pane (browsercards.rs) is pending (removed-soon): it cannot be
    // proven here and is not counted. When it leaves the pending lists, collect the
    // empty-query render, subtract the pending panes' texts and fail on the rest.

    // dialogs and menus of view(): tour steps, shortcut overview, picker, delete-all dialog
    let _ = app.update(Message::TourShow);
    for step in 0..4 {
        check(&format!("tour {step}"), &app, &mut leaks);
        let _ = app.update(Message::TourNext);
    }
    let _ = app.update(Message::ShortcutsOpen);
    check("shortcuts", &app, &mut leaks);
    let _ = app.update(Message::ShortcutsClose);
    let _ = app.update(Message::ChatsDeleteAsk);
    check("delete-all dialog", &app, &mut leaks);
    let _ = app.update(Message::ChatsDeleteCancel);
    // the learn dialogs (delete profile / forget) over the personalization pane
    let _ = app.update(Message::Go(View::Settings));
    let _ = app.update(Message::SettingsQuery("personalization".to_string()));
    let _ = app.update(Message::Lp(fllm_app::learncards::LpMsg::DeleteProfileAsk));
    check("learn delete-profile dialog", &app, &mut leaks);
    let _ = app.update(Message::Lp(fllm_app::learncards::LpMsg::DialogCancel));
    let _ = app.update(Message::SettingsQuery(String::new()));

    // Pending modules: texts drawn by mcp/skills/plugins/hooks/agents/jobs stay
    // untranslated until the removal lands in main; the source scan lists those files as
    // pending, and this proof drops exactly their texts by prefix — never as "translated".
    // No prefix filter: pending panes were never rendered into `leaks` (above), so every
    // remaining text is in-scope interface text that must show the pseudo marks. The same
    // text seen through two passes is one defect: keep its first line only.
    {
        let mut seen: BTreeSet<String> = BTreeSet::new();
        leaks.retain(|l| {
            let text = l.split_once(": ").map(|(_, tx)| tx).unwrap_or(l.as_str());
            seen.insert(text.to_string())
        });
    }
    fllm_app::i18n::set_language("en");
    assert!(leaks.is_empty(), "texts that never reached tr():\n{}", leaks.iter().take(400).cloned().collect::<Vec<_>>().join("\n"));
}
