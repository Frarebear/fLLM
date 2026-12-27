//! The catalogue of the native app: every language carries every English key, no entry is empty, the
//! placeholders match, and the plurals of Russian and Hebrew carry their special forms. The same files
//! the Studio embeds (`rust/engine/src/webui/i18n/*.json`) are parsed here, so both interfaces share one text.

use fllm_app::i18n::{catalogue, english, is_rtl, plural_category, Entry, LANGUAGES};
use std::collections::BTreeSet;

fn placeholders(text: &str) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '{' {
            let mut num = String::new();
            while let Some(&n) = chars.peek() {
                if n.is_ascii_digit() {
                    num.push(chars.next().unwrap());
                } else {
                    break;
                }
            }
            if chars.peek() == Some(&'}') && !num.is_empty() {
                chars.next();
                out.insert(num);
            }
        }
    }
    out
}

fn entry_placeholders(entry: &Entry) -> BTreeSet<String> {
    match entry {
        Entry::Text(s) => placeholders(s),
        Entry::Plural(forms) => {
            let mut first: Option<BTreeSet<String>> = None;
            for (form, text) in forms {
                if form == "two" {
                    continue;
                }
                let set = placeholders(text);
                match &first {
                    None => first = Some(set),
                    Some(f) => assert_eq!(&set, f, "plural forms disagree on placeholders"),
                }
            }
            first.unwrap_or_default()
        }
    }
}

fn is_empty(entry: &Entry) -> bool {
    match entry {
        Entry::Text(s) => s.trim().is_empty(),
        Entry::Plural(forms) => forms.values().any(|s| s.trim().is_empty()),
    }
}

#[test]
fn every_language_has_exactly_the_english_keys() {
    let want: Vec<&String> = english().keys().collect();
    for code in LANGUAGES {
        let cat = catalogue(code).unwrap_or_else(|| panic!("catalogue for {code}"));
        let got: Vec<&String> = cat.keys().collect();
        assert_eq!(got, want, "keys of {code}.json differ from en.json");
    }
}

#[test]
fn no_entry_is_empty_or_mismatched() {
    for code in LANGUAGES {
        let cat = catalogue(code).unwrap();
        for (key, entry) in cat {
            assert!(!is_empty(entry), "{code}: empty text for {key:?}");
            assert_eq!(
                entry_placeholders(entry),
                entry_placeholders(&english()[key]),
                "{code}: placeholders of {key:?} differ from English"
            );
        }
    }
}

#[test]
fn plurals_carry_the_special_forms() {
    for (key, entry) in english() {
        if let Entry::Plural(_) = entry {
            for code in ["ru", "he"] {
                if let Entry::Plural(forms) = &catalogue(code).unwrap()[key] {
                    assert!(forms.contains_key("one") && forms.contains_key("other"), "{code}: {key:?} lacks one/other");
                } else {
                    panic!("{code}: {key:?} is not a plural object");
                }
            }
            if let Entry::Plural(ru) = &catalogue("ru").unwrap()[key] {
                assert!(ru.contains_key("few") && ru.contains_key("many"), "ru: {key:?} lacks few/many");
            }
            if let Entry::Plural(he) = &catalogue("he").unwrap()[key] {
                assert!(he.contains_key("two") && he.contains_key("many"), "he: {key:?} lacks two/many");
            }
        }
    }
}

#[test]
fn hebrew_is_the_only_right_to_left_language() {
    assert!(is_rtl("he"));
    for code in LANGUAGES {
        if code != "he" {
            assert!(!is_rtl(code), "{code} is not right to left");
        }
    }
}

#[test]
fn the_lookup_falls_back_and_fills() {
    use fllm_app::i18n::{set_language, tr, tr_plural, LANG_LOCK};
    let _guard = LANG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // the tests run side by side in one process, so the language is set and read in one test
    set_language("de");
    let got = tr("Rewound: {0} message(s) after this one are hidden.", &["3".into()]);
    assert_eq!(got, "Zurückgespult: 3 Nachricht(en) danach sind ausgeblendet.");
    assert_eq!(tr("Cancel", &[]), "Abbrechen");
    assert_eq!(tr("No such key anywhere", &[]), "No such key anywhere");
    set_language("ru");
    assert_eq!(tr_plural("files.count", 5, &[]), "5 файлов");
    assert_eq!(tr_plural("files.count", 2, &[]), "2 файла");
    set_language("en");
    assert_eq!(plural_category("ru", 21), "one");
}

#[test]
fn numbers_and_sizes_follow_the_language() {
    use fllm_app::i18n::{format_bytes, format_number};
    assert_eq!(format_number("en", 1234567), "1,234,567");
    assert_eq!(format_number("de", 1234567), "1.234.567");
    assert_eq!(format_number("ru", 1234567), "1 234 567");
    assert_eq!(format_bytes("en", 0), "0 B");
    assert_eq!(format_bytes("de", 1536), "1,5 KB");
    assert_eq!(format_bytes("en", 1536), "1.5 KB");
}

/// The strings the window tests look for are English: the language is set explicitly so a machine whose
/// system language is German (or whose saved choice is) does not turn them red. (`FLLM_UI_LANG=en` on
/// the command line does the same for a whole run.)
#[test]
fn the_tests_run_in_english() {
    use fllm_app::i18n::{current, set_language, system_language, LANG_LOCK};
    let _guard = LANG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    set_language("en");
    assert_eq!(current(), "en");
    let _ = system_language();
}
