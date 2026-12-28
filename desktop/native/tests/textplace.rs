//! Where the glyphs of a text land. A row measures its texts without a width limit; a line that is aligned inside "no limit" lands at
//! infinity and is never seen, which happens to right-to-left texts first.

use iced_graphics::core::text::{Alignment, LineHeight, Paragraph as _, Shaping, Text, Wrapping};
use iced_graphics::core::{alignment::Vertical, Font, Pixels, Size};
use iced_graphics::text::{font_system, Paragraph};
use std::collections::BTreeMap;

#[test]
fn no_text_of_any_language_lands_out_of_sight() {
    for font in [fllm_app::app::FONT_REGULAR, fllm_app::app::FONT_SEMIBOLD, fllm_app::i18n::FONT_HEBREW] {
        font_system().write().unwrap().load_font(font.into());
    }
    let mut bad: BTreeMap<String, (usize, String)> = BTreeMap::new();
    for lang in fllm_app::i18n::LANGUAGES {
        let keys: Vec<String> = fllm_app::i18n::catalogue(lang).unwrap().keys().cloned().collect();
        for key in keys {
            let content = fllm_app::i18n::text_in(lang, &key);
            for (font_name, font) in [("ui", fllm_app::app::UI_FONT), ("language", fllm_app::i18n::font_for(lang)), ("mono", Font::MONOSPACE)] {
                for align_x in [Alignment::Default, Alignment::Center] {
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
