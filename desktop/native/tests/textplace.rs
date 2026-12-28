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
                for align_x in [Alignment::Default] {
                    let paragraph = Paragraph::with_text(Text {
                        content: content.as_str(),
                        bounds: Size::INFINITE,
                        size: Pixels(13.0),
                        line_height: LineHeight::default(),
                        font,
                        align_x,
                        align_y: Vertical::Top,
                        shaping: Shaping::Auto,
                        wrapping: Wrapping::default(),
                    });
                    let width = paragraph.min_bounds().width;
                    let far = paragraph.buffer().layout_runs().flat_map(|run| run.glyphs).any(|g| !(-1.0..=width + 40.0).contains(&g.x));
                    if far || !width.is_finite() {
                        let entry = bad.entry(format!("{lang} {font_name} {align_x:?}")).or_insert((0, content.clone()));
                        entry.0 += 1;
                    }
                }
            }
        }
    }
    assert!(bad.is_empty(), "texts out of sight: {bad:#?}");
}

/// Source guard: no `align_x` on a text anywhere in `desktop/native/src`. iced loses the
/// second layout of a right-to-left line when `align_x` is set (iced_graphics text.rs,
/// `align()`: `needs_relayout = line.set_align(None)` overwrites `has_rtl`), so a centred
/// or left-aligned text lands beside its place - at infinity without a width limit.
/// Centre or align with a container instead. Columns, rows and containers keep their own
/// `align_x`; only a `text(...).align_x(...)` call is refused. Allow-list: none.
#[test]
fn no_text_carries_align_x() {
    let src_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut bad: Vec<String> = Vec::new();
    fn walk(dir: &std::path::Path, bad: &mut Vec<String>) {
        for entry in std::fs::read_dir(dir).unwrap().flatten() {
            let p = entry.path();
            if p.is_dir() {
                walk(&p, bad);
            } else if p.extension().is_some_and(|e| e == "rs") {
                let src = std::fs::read_to_string(&p).unwrap_or_default();
                for (i, line) in src.lines().enumerate() {
                    // a text(...) call whose statement sets align_x before the line ends
                    if line.contains(".align_x(") && (line.contains("text(") || line.trim_start().starts_with(".align_x")) {
                        // the container/column/row forms are fine: they align a box, not glyphs
                        let before = &line[..line.find(".align_x(").unwrap()];
                        if before.contains("text(") && !before.contains("container(") && !before.contains("column!") && !before.contains("row!") {
                            bad.push(format!("{}:{}: {}", p.display(), i + 1, line.trim()));
                        }
                    }
                }
            }
        }
    }
    walk(&src_dir, &mut bad);
    assert!(bad.is_empty(), "align_x on a text (iced drops the RTL second layout):\n{}", bad.join("\n"));
}
