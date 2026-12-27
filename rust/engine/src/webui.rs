//! Self-contained browser app (the Studio). One page built from the files in `webui/`: the shell markup, the
//! stylesheet and the script parts, all embedded in the binary and inlined, so the page needs nothing from the
//! network. API credentials never enter the page source.
use axum::{
    http::header,
    response::{Html, IntoResponse, Response},
};
use std::sync::OnceLock;

const SHELL: &str = include_str!("webui/shell.html");
const STYLE: [&str; 5] = [
    include_str!("webui/style.css"),
    include_str!("webui/chat.css"),
    include_str!("webui/code.css"),
    // the design system v2 refines the older sheets without rewriting every selector, v3 ("calm native") refines v2
    include_str!("webui/theme.css"),
    include_str!("webui/refine.css"),
];
/// The script parts, joined in this order inside one function scope. `i18n.js` comes first (the lookup the
/// rest call); the catalogue JSON of `webui/i18n/*.json` is embedded by `catalogue_script` right after it.
const SCRIPT: [&str; 45] = [
    include_str!("webui/i18n.js"),
    include_str!("webui/core.js"),
    include_str!("webui/prompts.js"),
    include_str!("webui/markdown.js"),
    include_str!("webui/sampler.js"),
    include_str!("webui/chat.js"),
    include_str!("webui/artifacts.js"),
    include_str!("webui/rag.js"),
    include_str!("webui/projects.js"),
    include_str!("webui/research.js"),
    include_str!("webui/tools.js"),
    include_str!("webui/codeprompts.js"),
    include_str!("webui/code.js"),
    include_str!("webui/computer.js"),
    include_str!("webui/panels.js"),
    include_str!("webui/mcp.js"),
    include_str!("webui/hooks.js"),
    include_str!("webui/agents.js"),
    include_str!("webui/usage.js"),
    include_str!("webui/plugins.js"),
    include_str!("webui/inbox.js"),
    include_str!("webui/runtime.js"),
    include_str!("webui/browser.js"),
    include_str!("webui/searchengines.js"),
    include_str!("webui/skilllibrary.js"),
    include_str!("webui/providers.js"),
    include_str!("webui/skills.js"),
    include_str!("webui/learn.js"),
    include_str!("webui/sessions.js"),
    include_str!("webui/npu.js"),
    include_str!("webui/amdnpu.js"),
    include_str!("webui/gpucheck.js"),
    include_str!("webui/connect.js"),
    include_str!("webui/models.js"),
    include_str!("webui/modelpicker.js"),
    include_str!("webui/engine.js"),
    include_str!("webui/create.js"),
    include_str!("webui/listeners-panels.js"),
    include_str!("webui/settingssearch.js"),
    include_str!("webui/desktop.js"),
    include_str!("webui/voice.js"),
    include_str!("webui/widgets.js"),
    include_str!("webui/palette.js"),
    include_str!("webui/dialogs.js"),
    include_str!("webui/boot.js"),
];

/// One catalogue file of `webui/i18n/<lang>.json` (the same files the native app reads).
const CATALOGUES: [(&str, &str); 10] = [
    ("en", include_str!("webui/i18n/en.json")),
    ("de", include_str!("webui/i18n/de.json")),
    ("fr", include_str!("webui/i18n/fr.json")),
    ("es", include_str!("webui/i18n/es.json")),
    ("pt", include_str!("webui/i18n/pt.json")),
    ("ru", include_str!("webui/i18n/ru.json")),
    ("zh", include_str!("webui/i18n/zh.json")),
    ("ja", include_str!("webui/i18n/ja.json")),
    ("ko", include_str!("webui/i18n/ko.json")),
    ("he", include_str!("webui/i18n/he.json")),
];

/// The catalogue as one script that hands `i18n.js` its tables: `uiCatalog = {en: {...}, ...}; uiCatalogReady = true;`.
/// The JSON is already valid JavaScript object syntax, so it is embedded verbatim.
fn catalogue_script() -> String {
    let mut out = String::from("uiCatalog = {\n");
    for (index, (lang, json)) in CATALOGUES.iter().enumerate() {
        if index > 0 {
            out.push_str(",\n");
        }
        out.push_str(&format!("\"{lang}\": {json}"));
    }
    out.push_str("\n};\nuiCatalogReady = true;\n");
    out
}

fn built() -> &'static str {
    static PAGE: OnceLock<String> = OnceLock::new();
    PAGE.get_or_init(|| {
        // `i18n.js` first, then the catalogue tables it declares, then the rest of the script.
        let script = format!("(() => {{\n'use strict';\n{}\n{}\n{}}}\n}})();", SCRIPT[0], catalogue_script(), SCRIPT[1..].concat());
        SHELL.replace("/*__STYLE__*/", &STYLE.concat()).replace("/*__SCRIPT__*/", &script)
    })
}

/// Development mode: `FLLM_STUDIO_DEV=<dir>` serves the page from that directory on every request instead of the
/// copy embedded at build time, so a change to a CSS or JS file shows up on reload without a rebuild. The embedded
/// copy stays the default (a release binary carries the page and needs nothing on disk).
fn dev_file(dir: &std::path::Path, name: &str) -> Option<String> {
    std::fs::read_to_string(dir.join(name)).ok()
}

fn dev_page(dir: &std::path::Path) -> Option<String> {
    let shell = dev_file(dir, "shell.html")?;
    let mut style = String::new();
    for name in ["style.css", "chat.css", "code.css", "theme.css", "refine.css"] {
        style.push_str(&dev_file(dir, name)?);
    }
    let mut script = String::new();
    script.push_str(&dev_file(dir, "i18n.js")?);
    script.push_str(&catalogue_script());
    for name in [
        "core.js", "prompts.js", "markdown.js", "sampler.js", "chat.js", "artifacts.js", "rag.js",
        "projects.js", "research.js", "tools.js", "codeprompts.js", "code.js", "computer.js", "panels.js", "mcp.js",
        "hooks.js", "agents.js", "usage.js", "plugins.js", "inbox.js", "runtime.js", "browser.js", "searchengines.js", "skilllibrary.js", "providers.js", "skills.js", "learn.js", "sessions.js", "npu.js", "amdnpu.js", "gpucheck.js", "connect.js", "models.js", "modelpicker.js", "engine.js", "create.js", "listeners-panels.js",
        "settingssearch.js", "desktop.js", "voice.js", "widgets.js", "palette.js", "dialogs.js", "boot.js",
    ] {
        script.push_str(&dev_file(dir, name)?);
    }
    Some(
        shell
            .replace("/*__STYLE__*/", &style)
            .replace("/*__SCRIPT__*/", &format!("(() => {{\n'use strict';\n{}\n}})();", script)),
    )
}

fn dev_dir() -> Option<std::path::PathBuf> {
    std::env::var_os("FLLM_STUDIO_DEV").map(std::path::PathBuf::from).filter(|p| p.is_dir())
}

pub fn page(api_key_required: bool) -> Response {
    let dev = dev_dir().and_then(|dir| dev_page(&dir));
    let page = match dev {
        Some(page) => page,
        None => built().to_string(),
    }
    .replace("__API_KEY_REQUIRED__", if api_key_required { "true" } else { "false" });
    ([
        (header::CACHE_CONTROL, "no-store"),
        (header::X_CONTENT_TYPE_OPTIONS, "nosniff"),
        (header::CONTENT_SECURITY_POLICY, "default-src 'none'; connect-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src 'self' data: blob:; worker-src 'self'; font-src 'self' data:; base-uri 'none'; frame-ancestors 'none'; form-action 'none'"),
    ], Html(page)).into_response()
}

/// The Web Worker that runs JavaScript code blocks of the chat. It is a separate script (not a Blob) so that it carries
/// its own policy: it may evaluate code but can load and connect to nothing, while the page keeps a policy without
/// `unsafe-eval`.
pub fn runner() -> Response {
    ([
        (header::CONTENT_TYPE, "text/javascript; charset=utf-8"),
        (header::CACHE_CONTROL, "no-store"),
        (header::X_CONTENT_TYPE_OPTIONS, "nosniff"),
        (header::CONTENT_SECURITY_POLICY, "default-src 'none'; script-src 'unsafe-eval'"),
    ], include_str!("webui/runner.js")).into_response()
}