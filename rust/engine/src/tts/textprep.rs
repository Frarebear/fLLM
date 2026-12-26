//! Text preparation for speech: turn written text (what `/v1/audio/speech`
//! receives, or what a language model streams) into text the talker speaks
//! correctly in German and English.
//!
//! What is handled here, with tests:
//! - Markdown signs are removed (code spans keep their text, links keep
//!   their label, heading/quote/list markers and emphasis go), so `**Hallo**`
//!   is spoken as "Hallo", not as stars.
//! - Numbers are expanded to words in German and English: integers
//!   (including thousands separators `1.234` / `1,234` and grouped forms),
//!   decimals with a comma or a point (`3,5` / `3.5`), ranges (`2020-2024`),
//!   years read as ranges, percentages (`50 %` / `50%`), common units after
//!   a number, dates (`12.03.2024`, `March 3, 2024`), times (`14:30`),
//!   currency (`12 Euro`, `$5`), ordinals (`1.` / `1st`), and simple
//!   fractions (`1/2`). German decimal comma and thousands point follow
//!   German rules; English follows English rules. The language is chosen by
//!   the caller (the requested TTS language) and defaults to German-friendly
//!   detection when unset (see [`detect_lang`]).
//! - Abbreviations are expanded where they would otherwise be read wrongly
//!   or split a sentence: `z. B.`, `bzw.`, `ca.`, `Dr.`, `bzw`, English
//!   `Mr.`, `Mrs.`, `Dr.`, `e.g.`, `i.e.`, `etc.` (the abbreviation list is
//!   shared with sentence splitting in `fllm-audio`). Unknown dotted words
//!   are left alone.
//! - URLs, e-mail addresses and file paths are dropped (they are not
//!   speakable), as is emoji and other pictographic text.
//!
//! Everything else, including sentence punctuation, is kept: the talker's
//! prosody follows punctuation. The transform is pure and per-piece:
//! [`prepare`] on a whole string is the same as preparing its pieces and
//! joining, except across number/abbreviation boundaries, which the
//! streaming speaker ([`super::stream`]) handles by preparing only complete
//! speakable pieces.

/// Languages the preparation knows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lang {
    German,
    English,
    /// Any other language of the checkpoint: signs are cleaned, numbers and abbreviations stay as written.
    Other,
}

impl Lang {
    /// `None` when the caller left the choice open.
    pub fn parse(s: &str) -> Option<Lang> {
        match s.to_lowercase().as_str() {
            "de" | "german" | "deutsch" => Some(Lang::German),
            "en" | "english" => Some(Lang::English),
            "" | "auto" => None,
            _ => Some(Lang::Other),
        }
    }
}

/// Language guess for when the caller did not pick one: German letters or more German than English function words mean
/// German, letters of another script mean neither.
pub fn detect_lang(text: &str) -> Lang {
    let lower = text.to_lowercase();
    if lower.contains(['ä', 'ö', 'ü', 'ß']) {
        return Lang::German;
    }
    // everything behind the extended Latin letters: Cyrillic, Chinese, Japanese, Korean
    if lower.chars().any(|c| c.is_alphabetic() && c > '\u{24f}') {
        return Lang::Other;
    }
    const DE: &[&str] = &[
        "der", "die", "das", "den", "dem", "des", "und", "ist", "sind", "nicht", "ein", "eine", "einen", "einem", "einer", "werden", "wird", "ich", "du", "er", "sie",
        "es", "wir", "ihr", "um", "im", "vom", "zum", "zur", "mit", "von", "auf", "bei", "aus", "nach", "oder", "aber", "auch", "noch", "nur", "wie", "wo", "wann",
        "uhr", "kostet", "hallo", "guten", "danke", "bitte", "heute", "ja", "nein", "haben", "kann",
    ];
    const EN: &[&str] = &[
        "the", "and", "is", "are", "you", "this", "that", "with", "from", "of", "to", "in", "it", "a", "an", "i", "he", "she", "we", "they", "at", "on", "for", "not",
        "was", "have", "has", "will", "or", "but", "hello", "please", "thanks", "yes", "no", "costs",
    ];
    let count = |list: &[&str]| lower.split(|c: char| !c.is_alphabetic()).filter(|w| list.contains(w)).count();
    if count(DE) > count(EN) { Lang::German } else { Lang::English }
}

/// Prepares one piece of text for the talker.
pub fn prepare(text: &str, lang: Lang) -> String {
    let mut s = strip_markdown(text);
    s = drop_unspeakable(&s);
    s = expand_abbreviations(&s, lang);
    s = super::numbers::expand(&s, lang);
    s = collapse_spaces(&s);
    s.trim().to_string()
}

/// Strips Markdown formatting signs, keeping the spoken text.
pub fn strip_markdown(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        // Code span: keep content, drop the backticks.
        if c == '`' {
            let mut j = i + 1;
            while j < chars.len() && chars[j] != '`' {
                j += 1;
            }
            if j < chars.len() {
                out.extend(&chars[i + 1..j]);
                i = j + 1;
                continue;
            }
            i += 1;
            continue;
        }
        // Link/image: [label](url) -> label.
        if c == '[' {
            let mut j = i + 1;
            while j < chars.len() && chars[j] != ']' {
                j += 1;
            }
            if j < chars.len() && chars.get(j + 1) == Some(&'(') {
                out.extend(&chars[i + 1..j]);
                let mut k = j + 2;
                while k < chars.len() && chars[k] != ')' {
                    k += 1;
                }
                i = (k + 1).min(chars.len());
                continue;
            }
            out.push(c);
            i += 1;
            continue;
        }
        // Line-leading markers: #, >, -, *, +, digits+". " lists.
        if c == '\n' {
            out.push('\n');
            i += 1;
            let mut j = i;
            while j < chars.len() && chars[j] == ' ' {
                j += 1;
            }
            if j < chars.len() && matches!(chars[j], '#' | '>' | '-' | '*' | '+') {
                let mut k = j;
                while k < chars.len() && matches!(chars[k], '#' | '>' | '-' | '*' | '+' | ' ') {
                    k += 1;
                }
                i = k;
                continue;
            }
            // Numbered list "1. text" / "1) text".
            let mut k = j;
            while k < chars.len() && chars[k].is_ascii_digit() {
                k += 1;
            }
            if k > j && k < chars.len() && (chars[k] == '.' || chars[k] == ')') && chars.get(k + 1) == Some(&' ') {
                i = k + 2;
                continue;
            }
            continue;
        }
        // Emphasis / strikethrough markers themselves are dropped; a lone
        // '*' used as multiplication between digits is kept (handled by
        // numbers later only if spaced; here '*' is always a marker).
        if matches!(c, '*' | '~' | '_') {
            // Keep underscores inside words (identifiers read acceptably).
            let prev_word = out.chars().last().is_some_and(|p| p.is_alphanumeric());
            let next_word = chars.get(i + 1).is_some_and(|n| n.is_alphanumeric());
            if c == '_' && prev_word && next_word {
                out.push(' ');
            }
            i += 1;
            continue;
        }
        out.push(c);
        i += 1;
    }
    out
}

/// A file path: `/etc/hosts`, `./run.sh`, `src/main.rs`. A full stop that only ends the sentence does not make one, so
/// "km/h." and "und/oder." stay.
fn is_file_path(word: &str) -> bool {
    let word = word.trim_matches(|c: char| matches!(c, '.' | ',' | ';' | ':' | '!' | '?' | '(' | ')' | '"' | '\'') && !word.starts_with("./") && !word.starts_with("../"));
    word.contains('/') && (word.contains('.') || word.starts_with('~') || (word.starts_with('/') && word.len() > 1))
}

/// Drops URLs, e-mail addresses, file paths, emoji and control characters.
fn drop_unspeakable(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for token in text.split_inclusive(char::is_whitespace) {
        let core = token.trim_end();
        // By byte offset: `core.len()` counts bytes, and counting it off in characters swallowed the space after
        // every word with an umlaut ("für das" was spoken as "fürdas").
        let tail = &token[core.len()..];
        let low = core.to_lowercase();
        let drop = low.starts_with("http://")
            || low.starts_with("https://")
            || low.starts_with("www.")
            || (core.contains('@') && core.contains('.') && !core.contains(' '))
            || is_file_path(core);
        if !drop {
            let cleaned: String = core
                .chars()
                .filter(|c| {
                    let cp = *c as u32;
                    // Drop pictographs / emoji blocks, private use, control.
                    !((0x1F000..=0x1FAFF).contains(&cp)
                        || (0x2600..=0x27BF).contains(&cp)
                        || (0xFE00..=0xFE0F).contains(&cp)
                        || *c == '\u{200D}'
                        || c.is_control() && *c != '\n')
                })
                .collect();
            out.push_str(&cleaned);
        }
        out.push_str(tail);
    }
    out
}

fn expand_abbreviations(text: &str, lang: Lang) -> String {
    let table: &[(&str, &str)] = match lang {
        Lang::German => &[
            ("z. b.", "zum Beispiel"),
            ("z.b.", "zum Beispiel"),
            ("d. h.", "das heißt"),
            ("d.h.", "das heißt"),
            ("u. a.", "unter anderem"),
            ("u.a.", "unter anderem"),
            ("usw.", "und so weiter"),
            ("etc.", "et cetera"),
            ("bzw.", "beziehungsweise"),
            ("bzw", "beziehungsweise"),
            ("ca.", "circa"),
            ("inkl.", "inklusive"),
            ("ggf.", "gegebenenfalls"),
            ("evtl.", "eventuell"),
            ("max.", "maximal"),
            ("vgl.", "vergleiche"),
            ("mio.", "Millionen"),
            ("mrd.", "Milliarden"),
            ("nr.", "Nummer"),
            ("dr.", "Doktor"),
            ("prof.", "Professor"),
        ],
        Lang::English => &[
            ("e.g.", "for example"),
            ("i.e.", "that is"),
            ("etc.", "and so on"),
            ("mr.", "Mister"),
            ("mrs.", "Missus"),
            ("ms.", "Miss"),
            ("dr.", "Doctor"),
            ("prof.", "Professor"),
            ("vs.", "versus"),
            ("approx.", "approximately"),
        ],
        Lang::Other => &[],
    };
    table.iter().fold(text.to_string(), |s, (abbr, repl)| replace_word(&s, abbr, repl))
}

/// Replaces `needle` (ASCII, any case) where it stands as a word of its own.
fn replace_word(text: &str, needle: &str, repl: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(ch) = rest.chars().next() {
        // Compared in the text itself: a lower-cased copy can have other byte offsets ("\u{130}" grows by one byte).
        if rest.get(..needle.len()).is_some_and(|head| head.eq_ignore_ascii_case(needle)) {
            let before = text[..text.len() - rest.len()].chars().next_back();
            let after = rest[needle.len()..].chars().next();
            if !before.is_some_and(char::is_alphanumeric) && !after.is_some_and(char::is_alphanumeric) {
                out.push_str(repl);
                rest = &rest[needle.len()..];
                // the dot of "usw." at the end closes the sentence as well
                if needle.ends_with('.') && rest.trim_start_matches(' ').chars().next().is_none_or(|c| c == '\n') {
                    out.push('.');
                }
                continue;
            }
        }
        out.push(ch);
        rest = &rest[ch.len_utf8()..];
    }
    out
}

fn collapse_spaces(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut last_space = false;
    for c in text.chars() {
        if c == ' ' || c == '\t' {
            if !last_space {
                out.push(' ');
            }
            last_space = true;
        } else {
            out.push(c);
            last_space = false;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_sentences_stay_as_they_are() {
        // Umlauts and sharp s take two bytes, quotes and dashes three.
        for text in [
            "Der Zug kommt um vierzehn Uhr dreißig am Bahnhof an.",
            "Vielen Dank für Ihre Hilfe und Ihre freundliche Unterstützung.",
            "Bitte rufen Sie mich morgen früh um neun Uhr an.",
            "Er sagte: „Schön, dass Sie da sind“ – und ging.",
            "Über Äpfel, Öl und Übungen reden wir später.\nGrüße an alle, tschüß dann.",
        ] {
            assert_eq!(prepare(text, Lang::German), text);
        }
        let text = "The café is open, the naïve façade is not.";
        assert_eq!(prepare(text, Lang::English), text);
    }

    #[test]
    fn white_space_survives_every_kind_of_word() {
        assert_eq!(drop_unspeakable("für  das\tÖl\nnächste \u{a0}Zeile ß "), "für  das\tÖl\nnächste \u{a0}Zeile ß ");
        assert_eq!(drop_unspeakable("schön \u{1F600} und gut"), "schön  und gut");
    }

    #[test]
    fn abbreviations_beside_letters_that_change_their_length_in_lower_case() {
        assert_eq!(prepare("Äpfel, Birnen usw.", Lang::German), "Äpfel, Birnen und so weiter.");
        assert_eq!(prepare("\u{130}stanbul, z.B. Dr. Öz.", Lang::German), "\u{130}stanbul, zum Beispiel Doktor Öz.");
        assert_eq!(replace_word("üdr. DR. Dr.x dr.", "dr.", "Doktor"), "üdr. Doktor Dr.x Doktor.");
    }

    #[test]
    fn language_of_short_texts() {
        for (text, lang) in [
            ("Das kostet 5 Euro.", Lang::German),
            ("Er kam um 14:30.", Lang::German),
            ("It costs 5 dollars.", Lang::English),
            ("The train is late.", Lang::English),
            ("Сейчас 14:30.", Lang::Other),
        ] {
            assert_eq!(detect_lang(text), lang, "{text}");
        }
        assert_eq!((Lang::parse("french"), Lang::parse("auto")), (Some(Lang::Other), None));
    }

    #[test]
    fn a_slash_before_the_full_stop_is_no_path() {
        assert_eq!(drop_unspeakable("Kaffee und/oder Tee. Tee und/oder. Ja"), "Kaffee und/oder Tee. Tee und/oder. Ja");
        assert_eq!(drop_unspeakable("Siehe src/main.rs und /etc/hosts und ./run.sh nach"), "Siehe  und  und  nach");
    }
}
