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
