//! Data Recipes page of the native app: the block chain card is on the Create > Data Recipes
//! page in English and German, with the check/test/run/cancel/resume controls and the dataset
//! view. The page is driven through the real App + Simulator, like the other window tests.

use fllm_app::api::ModelInfo;
use fllm_app::app::{App, Message, View};
use fllm_app::create::{CreateMsg, CreateTab};
use iced_test::Simulator;

fn settings() -> iced::Settings {
    iced::Settings { fonts: vec![fllm_app::app::FONT_REGULAR.into(), fllm_app::app::FONT_SEMIBOLD.into()], default_font: fllm_app::app::UI_FONT, ..Default::default() }
}

fn recipes_app() -> (App, tempfile::TempDir) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("chats.json");
    fllm_app::store::Store { theme: "light".into(), ..Default::default() }.save(&path).unwrap();
    let (mut app, _task) = App::with("http://127.0.0.1:9".into(), path);
    let _ = app.update(Message::Connected(Ok(ModelInfo::new("qwen", 8192))));
    let _ = app.update(Message::Go(View::Create));
    let _ = app.update(Message::Create(CreateMsg::Tab(CreateTab::Recipes)));
    (app, dir)
}

#[test]
fn the_recipes_page_shows_the_block_chain_controls_in_english() {
    let (app, _dir) = recipes_app();
    let mut ui = Simulator::with_size(settings(), iced::Size::new(1300.0, 20000.0), app.view());
    for words in ["Data Recipes", "Check recipe", "Test run (few rows)", "Run recipe", "Cancel run", "Resume run", "Dataset view", "Upload to Hub"] {
        assert!(ui.find(words).is_ok(), "{words}");
    }
}

#[test]
fn the_recipes_page_shows_the_block_chain_controls_in_german() {
    let (mut app, _dir) = recipes_app();
    // The language is process-wide in the catalogue lookup; set it the way the app start does.
    fllm_app::i18n::set_language_here("de");
    let _ = app.update(Message::Create(CreateMsg::Tab(CreateTab::Recipes)));
    let mut ui = Simulator::with_size(settings(), iced::Size::new(1300.0, 20000.0), app.view());
    for words in ["Rezept prüfen", "Rezept ausführen", "Lauf abbrechen", "Datensatzansicht"] {
        assert!(ui.find(words).is_ok(), "{words}");
    }
    // set_language_here is thread-local for this test thread; nothing to reset.
}

#[test]
fn typing_a_recipe_and_checking_it_without_a_server_reports_the_error_in_the_card() {
    let (mut app, _dir) = recipes_app();
    let _ = app.update(Message::Create(CreateMsg::RecipeJson("{\"version\": 1, \"blocks\": []}".into())));
    let _ = app.update(Message::Create(CreateMsg::RecipeCheck));
    let mut ui = Simulator::with_size(settings(), iced::Size::new(1300.0, 20000.0), app.view());
    // No server at :9: the check text card must not claim success.
    let found = ui.find("Recipe checks out").is_ok();
    assert!(!found, "a failed check must not read as success");
}

#[test]
fn the_new_recipe_texts_are_translated_in_every_language() {
    // Review point 18: the recipe keys must not read English outside en/de. The key set is the
    // fixed list of recipe strings added with this feature (the same list the catalogues carry).
    let keys: &[&str] = &[
        "Recipe blocks", "Ready-made recipe", "Choose a ready-made recipe…", "Questions from a document", "Clean a dataset",
        "Preference pairs", "Extract fields", "Check recipe", "Test run (few rows)", "Run recipe", "Cancel run", "Resume run",
        "Dataset", "Search rows", "Previous page", "Next page", "Statistics", "Hub dataset (owner/name)", "Upload to Hub",
        "The recipe is not valid JSON.", "Running a test with a few rows…", "Test run: {0} rows, {1} problems",
        "Running: {0} ({1}) — {2} kept, {3} problems", "No cancelled run to resume.", "Page {0} of {1} · {2} rows match",
        "No rows on this page.", "Edit", "Delete", "Edit row {0} as JSON", "The row is not valid JSON.",
        "Build or pick a dataset first.", "Name the Hub dataset (owner/name) first.", "Uploaded to {0}",
        "Recipe checks out. It will use: {0}", "no web addresses, providers or extra files",
        "{0} tokens in total, {1} per row on average; {2} rows ({3}) are over {4} tokens",
        "No model is loaded, so token counts use characters: {0} characters in {1} rows",
        "Recipe blocks (check, test run, full run)", "Dataset view", "Dataset name",
        "Row {0} loaded into the edit box; change it and press Edit row again.", "Row {0} saved.",
        "The row edit is not a JSON object.",
        "{0} rows · {1} tokens in total, {2} per row on average; {3} rows ({4}%) are over {5} tokens",
        "{0} rows · no model is loaded, so token counts use characters: {1} characters",
        "Edit row (JSON)", "Row line", "Edit row", "Delete row", "The recipe is not valid JSON: {0}",
    ];
    // Note Edit/Delete are short words that exist in other languages too; they are in the list
    // because the catalogues carry translations for them (Editar/Supprimer/...), verified below
    // by inequality with the English string where the translation differs — for cognates the
    // inequality still holds in every shipped catalogue.
    let value = |lang: &str, key: &str| -> String {
        let cats: std::collections::HashMap<String, serde_json::Value> = match lang {
            "en" => serde_json::from_str(include_str!("../../../rust/engine/src/webui/i18n/en.json")).unwrap(),
            "es" => serde_json::from_str(include_str!("../../../rust/engine/src/webui/i18n/es.json")).unwrap(),
            "fr" => serde_json::from_str(include_str!("../../../rust/engine/src/webui/i18n/fr.json")).unwrap(),
            "pt" => serde_json::from_str(include_str!("../../../rust/engine/src/webui/i18n/pt.json")).unwrap(),
            "ru" => serde_json::from_str(include_str!("../../../rust/engine/src/webui/i18n/ru.json")).unwrap(),
            "zh" => serde_json::from_str(include_str!("../../../rust/engine/src/webui/i18n/zh.json")).unwrap(),
            "ja" => serde_json::from_str(include_str!("../../../rust/engine/src/webui/i18n/ja.json")).unwrap(),
            "ko" => serde_json::from_str(include_str!("../../../rust/engine/src/webui/i18n/ko.json")).unwrap(),
            _ => serde_json::from_str(include_str!("../../../rust/engine/src/webui/i18n/he.json")).unwrap(),
        };
        cats.get(key).and_then(|v| v.as_str()).unwrap_or("").to_owned()
    };
    for lang in ["es", "fr", "pt", "ru", "zh", "ja", "ko", "he"] {
        for key in keys {
            assert_ne!(value(lang, key), value("en", key), "{lang}: {key} is still English");
        }
    }
}
