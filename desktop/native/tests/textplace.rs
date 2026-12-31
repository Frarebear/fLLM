//! Where the glyphs of a text land. A row measures its texts without a width limit; a line that is aligned inside "no limit" lands at
//! infinity and is never seen, which happens to right-to-left texts first.

use iced_graphics::core::text::{Alignment, LineHeight, Paragraph as _, Shaping, Text, Wrapping};
use iced_graphics::core::{alignment::Vertical, Font, Pixels, Size};
use iced_graphics::text::{font_system, Paragraph};
use std::collections::BTreeMap;

#[test]
fn no_text_of_any_language_lands_out_of_sight() {
    // into_inner: a panicked test beside this one must not poison this one's font loading
    // and hide the next failure behind a lock error.
    let _ = fllm_app::i18n::clean_font_database();
    let mut system = font_system().write().unwrap_or_else(|e| e.into_inner());
    for font in [fllm_app::app::FONT_REGULAR, fllm_app::app::FONT_SEMIBOLD, fllm_app::i18n::FONT_HEBREW] {
        system.load_font(font.into());
    }
    drop(system);
    let mut bad: BTreeMap<String, (usize, String)> = BTreeMap::new();
    for lang in fllm_app::i18n::LANGUAGES {
        let keys: Vec<String> = fllm_app::i18n::catalogue(lang).unwrap().keys().cloned().collect();
        for key in keys {
            let content = fllm_app::i18n::text_in(lang, &key);
            for (font_name, font) in [("ui", fllm_app::app::UI_FONT), ("language", fllm_app::i18n::font_for(lang)), ("mono", Font::MONOSPACE)] {
                // Default only: a centred text inside "no limit" is the iced fault this file
                // documents (Center lands glyphs at infinity for right-to-left text). The
                // product must never set align_x on a text (source guard below), so only the
                // alignment the app actually uses is asserted.
                let paragraph = Paragraph::with_text(Text {
                    content: content.as_str(),
                    bounds: Size::INFINITE,
                    size: Pixels(13.0),
                    line_height: LineHeight::default(),
                    font,
                    align_x: Alignment::Default,
                    align_y: Vertical::Top,
                    shaping: Shaping::Auto,
                    wrapping: Wrapping::default(),
                });
                let width = paragraph.min_bounds().width;
                let far = paragraph.buffer().layout_runs().flat_map(|run| run.glyphs).any(|g| !(-1.0..=width + 40.0).contains(&g.x));
                if far || !width.is_finite() {
                    // Default is the only alignment under test, so the key names it plainly
                    let entry = bad.entry(format!("{lang} {font_name}")).or_insert((0, content.clone()));
                    entry.0 += 1;
                }
            }
        }
    }
    assert!(bad.is_empty(), "texts out of sight: {bad:#?}");
}

/// The name a method chain starts with: `text` for `text("..").size(13).align_x(..)`, over any number of lines. `dot` is the dot of the call.
fn chain_head(src: &[u8], dot: usize) -> String {
    let mut i = dot;
    loop {
        while i > 0 && src[i - 1].is_ascii_whitespace() {
            i -= 1;
        }
        // back over the arguments of this call; brackets inside a string do not count
        if i > 0 && matches!(src[i - 1], b')' | b']') {
            let mut depth = 0i32;
            while i > 0 {
                i -= 1;
                match src[i] {
                    b')' | b']' | b'}' => depth += 1,
                    b'(' | b'[' | b'{' => depth -= 1,
                    b'"' => {
                        while i > 0 {
                            i -= 1;
                            if src[i] == b'"' && (i == 0 || src[i - 1] != b'\\') {
                                break;
                            }
                        }
                    }
                    _ => {}
                }
                if depth == 0 {
                    break;
                }
            }
        }
        let end = i;
        while i > 0 && (src[i - 1].is_ascii_alphanumeric() || matches!(src[i - 1], b'_' | b':' | b'!')) {
            i -= 1;
        }
        let name = String::from_utf8_lossy(&src[i..end]).into_owned();
        let mut before = i;
        while before > 0 && src[before - 1].is_ascii_whitespace() {
            before -= 1;
        }
        if before == 0 || src[before - 1] != b'.' || i == 0 {
            return name.rsplit("::").next().unwrap_or_default().to_string();
        }
        i = before - 1;
    }
}

/// The lines of `src` where `align_x` is set on a text.
fn aligned_texts(src: &str) -> Vec<usize> {
    src.match_indices(".align_x(")
        .filter(|(at, _)| matches!(chain_head(src.as_bytes(), *at).as_str(), "text" | "text!" | "rich_text" | "rich_text!"))
        .map(|(at, _)| src[..at].lines().count())
        .collect()
}

/// iced loses the second layout of a right-to-left line when `align_x` is set on the text itself, and the text lands beside its place.
/// Put it into a container and align that.
#[test]
fn no_text_carries_align_x() {
    assert_eq!(aligned_texts("text(tr(\"a (b\", &[])).size(13).align_x(Center)"), [1]);
    assert_eq!(aligned_texts("container(iced::widget::text(x)\n    .size(13)\n    .align_x(Center))"), [3]);
    assert!(aligned_texts("container(text(x).size(13))\n    .width(Fill)\n    .align_x(Center); column![text(a), text(b)].align_x(Start)").is_empty());
    fn walk(dir: &std::path::Path, bad: &mut Vec<String>) {
        for entry in std::fs::read_dir(dir).unwrap().flatten() {
            let path = entry.path();
            if path.is_dir() {
                walk(&path, bad);
            } else if path.extension().is_some_and(|e| e == "rs") {
                let src = std::fs::read_to_string(&path).unwrap();
                bad.extend(aligned_texts(&src).iter().map(|line| format!("{}:{line}", path.display())));
            }
        }
    }
    let mut bad = Vec::new();
    walk(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src"), &mut bad);
    assert!(bad.is_empty(), "align_x on a text; align a container around it: {bad:#?}");
}

/// The sidebar at the normal window size (1280x820), in every language and server state:
/// the status line is one line and does not run under the theme toggle, and the chat search
/// placeholder fits its field. Long words (the German toggle, the Russian status) must not
/// overlap or wrap -- the footer and the search header stack instead of squeezing.
#[test]
fn the_sidebar_fits_every_language_at_the_normal_window_size() {
    use fllm_app::api::ModelInfo;
    use fllm_app::app::{App, Message};
    use fllm_app::store::Store;
    use iced_test::selector::Candidate;
    use iced_test::Simulator;
    use std::sync::{Arc, Mutex};

    let settings = iced::Settings { fonts: vec![fllm_app::app::FONT_REGULAR.into(), fllm_app::app::FONT_SEMIBOLD.into()], default_font: fllm_app::app::UI_FONT, ..Default::default() };
    let mut bad: Vec<String> = Vec::new();
    for lang in fllm_app::i18n::LANGUAGES {
        fllm_app::i18n::set_language_here(lang);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("chats.json");
        Store::default().save(&path).unwrap();
        for (state, key) in [("ready", "Connected"), ("down", "No server"), ("nomodel", "No model loaded")] {
            let (mut app, _t) = App::with("http://127.0.0.1:9".into(), path.clone());
            match state {
                "ready" => { let _ = app.update(Message::Connected(Ok(ModelInfo::new("qwen", 8192)))); }
                "down" => { let _ = app.update(Message::Connected(Err("no server at http://127.0.0.1:9".into()))); }
                _ => { let _ = app.update(Message::Connected(Err(fllm_app::models::NO_MODEL.into()))); }
            }
            // eight chats: the long-list case whose footer was cut off at 1280x800
            for _i in 0..8 {
                let _ = app.update(fllm_app::app::Message::NewChat);
            }
            // App::with set the process language from the (empty) store; this thread wins
            fllm_app::i18n::set_language_here(lang);
            let texts: Arc<Mutex<Vec<(String, iced::Rectangle)>>> = Arc::new(Mutex::new(Vec::new()));
            let inputs: Arc<Mutex<Vec<(iced::Rectangle, String)>>> = Arc::new(Mutex::new(Vec::new()));
            let texts2 = texts.clone();
            let inputs2 = inputs.clone();
            let mut ui = Simulator::with_size(settings.clone(), iced::Size::new(1280.0, 800.0), app.view());
            let _ = ui.find(move |c: Candidate<'_>| -> Option<String> {
                match c {
                    Candidate::Text { content, bounds, .. } => texts2.lock().unwrap().push((content.to_string(), bounds)),
                    Candidate::TextInput { bounds, state, .. } => inputs2.lock().unwrap().push((bounds, state.text().to_string())),
                    _ => {}
                }
                None
            });
            let texts = Arc::try_unwrap(texts).map(|m| m.into_inner().unwrap()).unwrap_or_default();
            let inputs = Arc::try_unwrap(inputs).map(|m| m.into_inner().unwrap()).unwrap_or_default();
            let want_status = fllm_app::i18n::text_in(lang, key);
            let want_toggle = fllm_app::i18n::text_in(lang, "Switch to dark");
            let status = texts.iter().find(|(c, _)| c == &want_status).map(|(_, b)| *b);
            let toggle = texts.iter().find(|(c, _)| c == &want_toggle).map(|(_, b)| *b);
            let (Some(status), Some(toggle)) = (status, toggle) else {
                bad.push(format!("{lang}/{state}: status or toggle text not drawn ({want_status:?} / {want_toggle:?})"));
                continue;
            };
            if status.height > 20.0 {
                bad.push(format!("{lang}/{state}: the status {want_status:?} wraps (height {})", status.height));
            }
            let overlap = status.x < toggle.x + toggle.width && toggle.x < status.x + status.width && status.y < toggle.y + toggle.height && toggle.y < status.y + status.height;
            if overlap {
                bad.push(format!("{lang}/{state}: the status {want_status:?} overlaps the toggle {want_toggle:?}"));
            }
            if toggle.y + toggle.height > 800.0 || toggle.y < 0.0 {
                bad.push(format!("{lang}/{state}: the theme toggle {want_toggle:?} is cut off at 1280x800 (y={} h={})", toggle.y, toggle.height));
            }
            // the chat search field: its candidate carries the placeholder as its text while empty
            let want_ph = fllm_app::i18n::text_in(lang, "Search chats");
            let search = inputs.iter().find(|(b, v)| b.x < 248.0 && v == &want_ph);
            match search {
                Some((field, _)) => {
                    let ph = fllm_app::i18n::text_in(lang, "Search chats");
                    let para = Paragraph::with_text(Text {
                        content: ph.as_str(),
                        bounds: Size::INFINITE,
                        size: Pixels(13.0),
                        line_height: LineHeight::default(),
                        font: fllm_app::app::UI_FONT,
                        align_x: Alignment::Default,
                        align_y: Vertical::Top,
                        shaping: Shaping::Auto,
                        wrapping: Wrapping::default(),
                    });
                    let w = para.min_bounds().width;
                    if w > field.width - 24.0 {
                        bad.push(format!("{lang}/{state}: the search placeholder {ph:?} ({w:.0}px) does not fit its field ({}px)", field.width));
                    }
                }
                None => bad.push(format!("{lang}/{state}: no search field found")),
            }
        }
    }
    assert!(bad.is_empty(), "sidebar does not fit:\n{}", bad.join("\n"));
}

/// The toast is a layer over the page (bottom right, like the Studio's
/// toast-stack), not a row under it: its whole box stands inside the
/// window at 1280x800 and at the smallest size, on the chat page and on
/// a settings page, and the text is drawn there.
#[test]
fn the_toast_stands_inside_the_window_on_every_page() {
    use fllm_app::api::ModelInfo;
    use fllm_app::app::{App, Message, View};
    use iced_test::selector::Candidate;
    use iced_test::Simulator;
    use std::sync::{Arc, Mutex};
    let _ = fllm_app::i18n::clean_font_database();
    let mut system = font_system().write().unwrap_or_else(|e| e.into_inner());
    system.load_font(fllm_app::app::FONT_REGULAR.into());
    drop(system);
    let settings = iced::Settings {
        fonts: vec![fllm_app::app::FONT_REGULAR.into(), fllm_app::app::FONT_SEMIBOLD.into()],
        default_font: fllm_app::app::UI_FONT,
        ..Default::default()
    };
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("chats.json");
    // the longest toast a user gets: the export line with a long path, in German
    fllm_app::i18n::set_language_here("de");
    let long_path = "/home/example/Documents/fllm-Unterhaltung-mit-einem-sehr-langen-Titel-2026-12-29.md";
    let toast_line = fllm_app::i18n::tr("Saved to {0}", std::slice::from_ref(&long_path.to_string()));
    let pages: [(&str, View); 5] = [("chat", View::Chat), ("create", View::Create), ("models", View::Models), ("settings", View::Settings), ("project", View::Project)];
    for (label, size) in [("1280x800", iced::Size::new(1280.0, 800.0)), ("smallest", iced::Size::new(1024.0, 640.0))] {
        for (page_name, page) in pages {
            let (mut app, _t) = App::with("http://127.0.0.1:9".into(), path.clone());
            let _ = app.update(Message::Connected(Ok(ModelInfo::new("qwen", 8192))));
            // a fresh store opens the first-start language layer over
            // every page; dismiss it the way a click beside it does. That
            // saves the language of the moment, and the next App::with on
            // this file sets it for the whole process: so it is English
            fllm_app::i18n::set_language_here("en");
            let _ = app.update(Message::LangFirstStartDone);
            // App::with set the language from the store; this test thread wins
            fllm_app::i18n::set_language_here("de");
            if page == View::Project {
                let _ = app.update(Message::PrjNew);
                let _ = app.update(Message::PrjNewInput("Work notes".into()));
                let _ = app.update(Message::PrjNewEnd(true));
            } else {
                let _ = app.update(Message::Go(page));
            }
            assert_eq!(app.page(), page, "{label}/{page_name}: the page stands");
            // CopyWithToast looks its key up; an already-German line is not a
            // key and comes back unchanged, exactly as a long export line does
            let key: &'static str = Box::leak(toast_line.clone().into_boxed_str());
            let _ = app.update(Message::CopyWithToast("x".into(), key));
            assert_eq!(app.toast(), Some(toast_line.as_str()), "{label}/{page_name}: the toast stands");
            let texts: Arc<Mutex<Vec<(String, iced::Rectangle)>>> = Arc::new(Mutex::new(Vec::new()));
            let texts2 = texts.clone();
            {
                let mut ui = Simulator::with_size(settings.clone(), size, app.view());
                let _ = ui.find(move |c: Candidate<'_>| -> Option<String> {
                    if let Candidate::Text { content, bounds, .. } = c {
                        texts2.lock().unwrap().push((content.to_string(), bounds));
                    }
                    None
                });
            }
            let texts = Arc::try_unwrap(texts).map(|m| m.into_inner().unwrap()).unwrap_or_default();
            let hit = texts.iter().find(|(c, _)| c.starts_with("Gespeichert nach")).map(|(_, b)| *b);
            let hit = hit.unwrap_or_else(|| panic!("{label}/{page_name}: the toast text is drawn (got {:?})", texts.iter().map(|(c, _)| c.as_str()).collect::<Vec<_>>()));
            assert!(
                hit.x >= 0.0 && hit.y >= 0.0 && hit.x + hit.width <= size.width && hit.y + hit.height <= size.height,
                "{label}/{page_name}: the toast box {hit:?} stands inside {}x{}", size.width, size.height);
            assert!(hit.width <= 380.0, "{label}/{page_name}: the toast is a card, not a row (width {})", hit.width);
            let foot = if page == View::Chat { 220.0 } else { 60.0 };
            assert!(hit.y + hit.height >= size.height - foot, "{label}/{page_name}: the toast stands near the bottom (box {hit:?} of {})", size.height);
            // the word beside the text: the project page has a "Schließen" of its own
            let dismiss = texts.iter().find(|(c, b)| (c == "Schließen" || c == "Dismiss") && b.center_y() > hit.y && b.center_y() < hit.y + hit.height).map(|(_, b)| *b).expect("the dismiss text is drawn");
            // the word itself needs this room at its size; a box squeezed by a long path is narrower
            // and the word is drawn out of the card and the window
            assert!(dismiss.width >= 45.0 && dismiss.height <= 20.0, "{label}/{page_name}: the dismiss word does not fit its box {dismiss:?}");
            assert!(hit.x + hit.width <= dismiss.x, "{label}/{page_name}: the text {hit:?} runs into the dismiss word {dismiss:?}");
            if page == View::Chat {
                // the send button stands at the bottom right of the composer: the card is above the composer
                let hint = texts.iter().find(|(c, _)| c.starts_with("Enter sendet")).map(|(_, b)| *b).expect("the hint of the composer is drawn");
                assert!(hit.y + hit.height < hint.y - 30.0, "{label}: the toast {hit:?} covers the composer (its hint {hint:?})");
            }
            assert!(dismiss.y + dismiss.height <= size.height && dismiss.x + dismiss.width <= size.width, "{label}/{page_name}: the dismiss box {dismiss:?} stands inside");
            // a press beside the toast reaches the page: the sidebar's
            // New chat button (far from the bottom-right card) answers
            // after the click, and the toast is still standing
            let new_chat = texts.iter().find(|(c, _)| c == "Neue Unterhaltung").map(|(_, b)| b.center()).expect("the new-chat button is drawn");
            let mut ui = Simulator::with_size(settings.clone(), size, app.view());
            ui.point_at(new_chat);
            let _ = ui.simulate(iced_test::simulator::click());
            let pressed: Vec<Message> = ui.into_messages().collect();
            assert!(pressed.iter().any(|m| matches!(m, Message::NewChat)), "{label}/{page_name}: a press beside the toast reaches the page (got {pressed:?})");
            for m in pressed {
                let _ = app.update(m);
            }
            assert_eq!(app.toast(), Some(toast_line.as_str()), "{label}/{page_name}: the toast still stands after the press beside it");
        }
    }
    fllm_app::i18n::set_language_here("en");
}
