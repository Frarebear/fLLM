//! Native window snapshots in five languages (en, de, ru, ja, he) for review.
//! Writes PNGs into `FLLM_SNAPSHOT_DIR` (or the run's ui-snapshots) for vision review; the
//! height is 1800 logical px (3600 physical at the simulator's scale 2, at or below the
//! 4096 limit the snapshot rule names). Asserts only that each picture is written and fresh;
//! what the pictures show is judged in the report, defects are fixed in code, not here.

use fllm_app::api::ModelInfo;
use fllm_app::app::{App, Message, View};
use fllm_app::store::Store;
use iced_test::Simulator;

/// A CJK face found on the machine running the test, so Japanese renders letters instead of
/// boxes for the review. The app itself bundles no CJK face (they are 9-18 MB; the picker
/// note names the gap on a system without one), so this is test-environment only.
fn system_cjk_font() -> Option<&'static [u8]> {
    fn walk(dir: &std::path::Path, depth: usize, out: &mut Vec<std::path::PathBuf>) {
        if depth == 0 {
            return;
        }
        let Ok(rd) = std::fs::read_dir(dir) else { return };
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                walk(&p, depth - 1, out);
            } else if let Some(name) = p.file_name().and_then(|n| n.to_str()) {
                let lower = name.to_lowercase();
                if (lower.contains("cjk") || lower.contains("notosansjp") || lower.contains("notosanskr") || lower.contains("notosanssc"))
                    && (lower.ends_with(".ttf") || lower.ends_with(".otf") || lower.ends_with(".ttc"))
                {
                    out.push(p);
                }
            }
        }
    }
    let mut found = Vec::new();
    for root in ["/usr/share/fonts", "/usr/local/share/fonts"] {
        walk(std::path::Path::new(root), 4, &mut found);
    }
    found.sort();
    let path = found.first()?;
    let bytes = std::fs::read(path).ok()?;
    Some(Box::leak(bytes.into_boxed_slice()))
}

fn settings() -> iced::Settings {
    let _ = fllm_app::i18n::clean_font_database();
    let mut fonts: Vec<std::borrow::Cow<'static, [u8]>> =
        vec![fllm_app::app::FONT_REGULAR.into(), fllm_app::app::FONT_SEMIBOLD.into(), fllm_app::i18n::FONT_HEBREW.into()];
    if let Some(cjk) = system_cjk_font() {
        fonts.push(cjk.into());
    }
    iced::Settings { fonts, default_font: fllm_app::app::UI_FONT, ..Default::default() }
}

fn app_with() -> (App, tempfile::TempDir) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("chats.json");
    Store::default().save(&path).unwrap();
    let (mut app, _task) = App::with("http://127.0.0.1:9".into(), path);
    let _ = app.update(Message::Connected(Ok(ModelInfo::new("qwen", 8192))));
    (app, dir)
}

/// Which pictures this run renders: all five languages on request, one (en) inside CI.
/// The full set costs 100+ s in a debug build (font loading and rasterising per picture);
/// CI only needs the proof that every page renders without panicking, the language set is
/// for the review on demand. Set FLLM_SNAPSHOT_ALL=1 for the full set.
/// (The test name keeps its history: it entered as the picture proof of the page work.)
#[test]
fn native_snapshots() {
    let out = std::env::var("FLLM_SNAPSHOT_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("ui-snapshots"));
    std::fs::create_dir_all(&out).unwrap();
    let langs: [&str; 5] = ["en", "de", "ru", "ja", "he"];
    let langs = if std::env::var_os("FLLM_SNAPSHOT_ALL").is_some() { &langs[..] } else { &langs[..1] };
    for lang in langs {
        fllm_app::i18n::set_language_here(lang);
        let (mut app, _dir) = app_with();
        // App::with reads the saved/system language; set ours again so the draw is in it.
        fllm_app::i18n::set_language_here(lang);
        for (view_name, view) in [("chat", View::Chat), ("models", View::Models), ("create", View::Create), ("settings", View::Settings)] {
            let _ = app.update(Message::Go(view));
            fllm_app::i18n::set_language_here(lang);
            let mut ui = Simulator::with_size(settings(), iced::Size::new(1280.0, 1800.0), app.view());
            let shot = ui.snapshot(&app.theme()).expect("snapshot renders");
            let file = out.join(format!("native-{lang}-{view_name}.png"));
            // Save through matches_image to a fresh temp name so the renderer suffix lands
            // on a file we then rename to the plain name (matches_image only compares when
            // the file exists; removing first forces the write, then rename to plain).
            let tmp = out.join(format!("native-{lang}-{view_name}-shot.png"));
            let _ = std::fs::remove_file(&tmp);
            let _ = std::fs::remove_file(out.join(format!("native-{lang}-{view_name}-shot-tiny-skia.png")));
            let _ = std::fs::remove_file(out.join(format!("native-{lang}-{view_name}-shot-wgpu.png")));
            shot.matches_image(&tmp).expect("picture written");
            let written_name = ["tiny-skia", "wgpu"].iter().map(|r| out.join(format!("native-{lang}-{view_name}-shot-{r}.png"))).find(|p| p.exists()).expect("renderer png written");
            std::fs::rename(&written_name, &file).expect("rename to plain name");
            assert!(file.exists() && std::fs::metadata(&file).map(|m| m.len()).unwrap_or(0) > 1000, "a real png for {lang}/{view_name}");
        }
    }
    fllm_app::i18n::set_language_here("en");
}
