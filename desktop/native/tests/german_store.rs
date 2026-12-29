//! Tests that open the app with a saved language. Opening it sets the language of the whole process,
//! so they are a program of their own: beside the other window tests they would turn the texts of
//! those into German now and then. Every test here opens the app or sets the language of its thread
//! before it reads a text.

use fllm_app::api::ModelInfo;
use fllm_app::app::{App, Message};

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
}

/// A German user finds palette commands and settings pages by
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
}
