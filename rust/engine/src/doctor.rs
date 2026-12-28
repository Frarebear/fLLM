//! `fllm-rs doctor`, `fllm-rs update --check` and `fllm-rs sessions search`: the everyday
//! commands around the *server*, restored after the coding agent went. They were removed by
//! mistake with the agent's ops module, but none of them is an agent feature: `--gpu` says
//! whether the card does the work or the CPU, `--bundle` writes the redacted bug-report text
//! (the desktop app starts exactly that), plain `doctor` checks the server, the model, device
//! fallbacks and a newer release, `update --check` only asks GitHub, and `sessions search`
//! searches the stored chats through the server's kept search route.

use serde_json::Value;
use std::path::Path;

pub const DOCTOR_HELP: &str = "usage: fllm-rs doctor [--url http://127.0.0.1:8000] [--api-key KEY] [--folder DIR]\nChecks what the server needs: the Studio folder, git, skills, the running server and its model,\ndevice fallbacks (a model on the GPU that computes on the CPU) and a newer release. Exit code 1\nwhen a check fails.\n`fllm-rs doctor --gpu` checks the graphics cards instead: does the GPU do the work, or does the CPU?\n`fllm-rs doctor --bundle [--out PATH]` writes one diagnostics text file (versions, devices,\nconfiguration, doctor output, last log lines) with keys, tokens and home paths removed; --print shows it instead of writing.";

pub const UPDATE_HELP: &str = "usage: fllm-rs update [--check]\nAsks GitHub for the newest release and says whether it is newer than this build. It never\ndownloads or replaces anything: the desktop app installs updates (Settings > About), or\ndownload the release from the page shown.";

pub const SESSIONS_HELP: &str = "usage: fllm-rs sessions search QUERY [--url URL] [--api-key KEY] [--limit N]\nSearches the chats and code sessions the server has indexed (the Studio's chat search) and\nprints the hits. The agent-session verbs (list, fork, resume) went with the coding agent.";

#[derive(Debug, PartialEq)]
pub struct Check {
    pub level: &'static str,
    pub text: String,
}

fn check(level: &'static str, text: impl Into<String>) -> Check {
    Check { level, text: text.into() }
}

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
}

fn program_exists(name: &str) -> bool {
    let path_var = std::env::var_os("PATH").unwrap_or_default();
    std::env::split_paths(&path_var).any(|dir| dir.join(name).is_file() || dir.join(name).with_extension("exe").is_file())
}

/// The local checks (no server needed): version, the Studio folder, git, the skills on disk.
pub fn local_checks(studio: &Path, folder: &Path) -> Vec<Check> {
    let mut out = Vec::new();
    out.push(check("ok", format!("fllm-rs {}", env!("CARGO_PKG_VERSION"))));
    match std::fs::create_dir_all(studio).and_then(|()| std::fs::write(studio.join(".doctor-write-test"), "x")) {
        Ok(()) => {
            let _ = std::fs::remove_file(studio.join(".doctor-write-test"));
            out.push(check("ok", format!("Studio folder is writable: {}", studio.display())));
        }
        Err(e) => out.push(check("fail", format!("Studio folder {} is not writable: {e}", studio.display()))),
    }
    out.push(if program_exists("git") { check("ok", "git is installed") } else { check("warn", "git was not found") });
    let skills = crate::skills_cli::find_skills(&studio.join("skills")).len() + crate::skills_cli::find_skills(&folder.join(".fllm").join("skills")).len();
    out.push(check("ok", format!("{skills} skill(s)")));
    out
}

fn backend(args: &[String]) -> Result<crate::server_client::HttpBackend, String> {
    let url = arg(args, "--url").unwrap_or_else(|| "http://127.0.0.1:8000".into());
    let key = arg(args, "--api-key").or_else(|| std::env::var("FLLM_API_KEY").ok()).filter(|k| !k.trim().is_empty());
    crate::server_client::HttpBackend::new(&url, key)
}

pub fn doctor(args: &[String]) -> Result<i32, String> {
    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!("{DOCTOR_HELP}");
        println!("{}", crate::gpu_check::HELP);
        return Ok(0);
    }
    // `doctor --bundle`: one redacted text file for a bug report (see diagnostics.rs).
    if args.iter().any(|a| a == "--bundle") {
        return crate::diagnostics::run_bundle(args);
    }
    // `doctor --gpu`: one line per GPU, does it do the work or does the CPU.
    if args.iter().any(|a| a == "--gpu") {
        return crate::gpu_check::run_cli(args);
    }
    let folder = arg(args, "--folder").map(std::path::PathBuf::from).map_or_else(std::env::current_dir, Ok).map_err(|e| e.to_string())?;
    let studio = crate::hub::studio_data_file("");
    let mut checks = local_checks(&studio, &folder);
    match backend(args) {
        Err(e) => checks.push(check("fail", e)),
        Ok(http) => {
            match http.model_info() {
                Ok((id, ctx)) => checks.push(check("ok", format!("server reachable, model {id}{}", ctx.map_or(String::new(), |c| format!(", context {c}"))))),
                Err(e) => checks.push(check("fail", format!("{e} (start one with `fllm-rs serve --model ...` or the desktop app)"))),
            }
            // a model that is on the GPU but computes on the CPU is the most common reason for "it is slow";
            // the status it is read from is the server's own (`device_fallbacks` of /api/studio/status)
            if let Ok(s) = http.call(reqwest::Method::GET, "/api/studio/status", None) {
                let f = &s["device_fallbacks"];
                if f["fallback"].as_bool().unwrap_or(false) {
                    checks.push(check("warn", format!("{} (details: /api/studio/status, `fllm-rs doctor --gpu`)", f["headline"].as_str().unwrap_or("part of the model runs on the CPU"))));
                }
            }
            if let Ok(s) = http.call(reqwest::Method::GET, "/api/studio/update", None) {
                if s["newer"].as_bool().unwrap_or(false) {
                    checks.push(check("warn", format!("a newer release exists: {}", s["latest"].as_str().unwrap_or("?"))));
                }
            }
        }
    }
    let mut failed = false;
    for c in &checks {
        println!("[{:<4}] {}", c.level, c.text);
        failed |= c.level == "fail";
    }
    Ok(i32::from(failed))
}

// ---------------------------------------------------------------------------------------------------------------
// update --check: only asks GitHub for the newest release
// ---------------------------------------------------------------------------------------------------------------

fn version_parts(version: &str) -> Vec<u64> {
    version.trim_start_matches('v').split(['.', '-']).map_while(|p| p.parse().ok()).collect()
}

/// `(newest tag, is it newer than current, page)` from the releases GitHub returned (drafts and
/// prereleases are ignored).
pub fn newest_release(releases: &[Value], current: &str) -> Option<(String, bool, String)> {
    let best = releases
        .iter()
        .filter(|r| !r["draft"].as_bool().unwrap_or(false) && !r["prerelease"].as_bool().unwrap_or(false))
        .max_by_key(|r| version_parts(r["tag_name"].as_str().unwrap_or("")))?;
    let tag = best["tag_name"].as_str()?.to_owned();
    let newer = version_parts(&tag) > version_parts(current);
    Some((tag, newer, best["html_url"].as_str().unwrap_or("").to_owned()))
}

pub fn update(args: &[String]) -> Result<i32, String> {
    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!("{UPDATE_HELP}");
        return Ok(0);
    }
    let client = reqwest::blocking::Client::builder().connect_timeout(std::time::Duration::from_secs(15)).timeout(std::time::Duration::from_secs(30)).user_agent("fllm-update-check/0.1").build().map_err(|e| e.to_string())?;
    let releases: Vec<Value> = client
        .get("https://api.github.com/repos/Marco-Lu2508/fLLM/releases?per_page=10")
        .send()
        .and_then(|r| r.error_for_status())
        .map_err(|e| format!("cannot ask GitHub for updates: {e}"))?
        .json()
        .map_err(|e| e.to_string())?;
    let current = env!("CARGO_PKG_VERSION");
    match newest_release(&releases, current) {
        None => println!("fllm-rs {current}: no release found"),
        Some((tag, true, page)) => {
            println!("fllm-rs {current}: a newer release exists: {tag}\n{page}");
            return Ok(10);
        }
        Some((tag, false, _)) => println!("fllm-rs {current} is up to date (newest release {tag})"),
    }
    Ok(0)
}

// ---------------------------------------------------------------------------------------------------------------
// sessions search: the stored chats, through the server's kept search route
// ---------------------------------------------------------------------------------------------------------------

pub fn sessions(args: &[String]) -> Result<i32, String> {
    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!("{SESSIONS_HELP}");
        return Ok(0);
    }
    if args.first().map(String::as_str) != Some("search") {
        return Err("fllm-rs sessions only has `search` left: the agent-session verbs (list, fork) went with the coding agent. Try `fllm-rs sessions search QUERY`.".into());
    }
    let query = args.get(1).cloned().ok_or("give the words to search for")?;
    let limit: usize = arg(args, "--limit").and_then(|v| v.parse().ok()).unwrap_or(20).clamp(1, 100);
    let http = backend(args)?;
    let encoded = query.split_whitespace().map(urlencode).collect::<Vec<_>>().join("%20");
    let answer = http.call(reqwest::Method::GET, &format!("/api/studio/sessions/search?q={encoded}&limit={limit}"), None)?;
    let hits = answer["hits"].as_array().cloned().unwrap_or_default();
    if hits.is_empty() {
        println!("no stored chat matches \"{query}\"");
        return Ok(0);
    }
    for h in &hits {
        let when = h["updated"].as_f64().map(|t| format!("{:.0}", t / 1000.0)).unwrap_or_default();
        println!("{}\t{}\t{}\t{}", h["id"].as_str().unwrap_or(""), h["title"].as_str().unwrap_or(""), when, h["snippet"].as_str().unwrap_or(""));
    }
    Ok(0)
}

fn urlencode(text: &str) -> String {
    let mut out = String::new();
    for byte in text.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            out.push(byte as char);
        } else {
            out.push_str(&format!("%{byte:02X}"));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_newest_release_ignores_drafts_and_prereleases() {
        let releases = vec![
            json!({"tag_name": "v0.3.0", "draft": true}),
            json!({"tag_name": "v0.2.9", "prerelease": true}),
            json!({"tag_name": "v0.2.8"}),
            json!({"tag_name": "v0.2.7"}),
        ];
        assert_eq!(newest_release(&releases, "0.2.8"), Some(("v0.2.8".into(), false, String::new())));
        assert_eq!(newest_release(&releases, "0.2.0").map(|(t, newer, _)| (t, newer)), Some(("v0.2.8".into(), true)));
        assert!(newest_release(&[], "0.2.0").is_none());
    }

    #[test]
    fn the_local_checks_name_the_folder_git_and_skills() {
        let dir = std::env::temp_dir().join(format!("fllm-doctor-{}-{}", std::process::id(), std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.subsec_nanos())));
        std::fs::create_dir_all(dir.join("skills")).unwrap();
        let checks = local_checks(&dir, &dir);
        assert!(checks.iter().any(|c| c.text.contains("Studio folder is writable")), "{checks:?}");
        assert!(checks.iter().any(|c| c.text.contains("skill(s)")), "{checks:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
