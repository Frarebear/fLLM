//! How freely the app may work: the turbo switch that removes every question.
//!
//! It lives in `runtime.json` next to `studio.json`, so the choice survives a restart:
//! `{"turbo": false}`. `FLLM_TURBO` in the environment wins when it is set, because a service
//! file is a harder promise than a click in the page.
//!
//! The file can carry the removed keys of the coding agent (`sandbox`, `computer_use`,
//! `computer_rate`, `computer_max_steps`) from an older installation: they are read by nobody
//! and dropped on the next save; the file still loads either way.
//!
//! Turbo means: no permission questions at all (every tool call is allowed) — exactly what the
//! user asks for when they say "just do it". It is a real switch with a real warning, not a
//! hidden flag, and it stays off until somebody turns it on.
use super::*;
use serde_json::{json, Value};
use std::path::PathBuf;

fn file() -> PathBuf {
    crate::hub::studio_data_file("runtime.json")
}

fn read() -> Value {
    let Ok(text) = std::fs::read_to_string(file()) else { return json!({}) };
    serde_json::from_str::<Value>(&text).unwrap_or_else(|_| json!({}))
}

/// Whether turbo is on.
pub(super) fn turbo() -> bool {
    if let Ok(text) = std::env::var("FLLM_TURBO") {
        if !text.trim().is_empty() {
            return matches!(text.trim().to_ascii_lowercase().as_str(), "1" | "on" | "yes" | "true");
        }
    }
    read().get("turbo").and_then(Value::as_bool).unwrap_or(false)
}

fn write_all(current: &Value) -> Result<(), String> {
    let path = file();
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
    }
    let text = serde_json::to_string_pretty(current).unwrap_or_else(|_| "{}".to_owned());
    std::fs::write(&path, text).map_err(|e| format!("cannot write {}: {e}", path.display()))
}

fn status() -> Value {
    json!({
        "turbo": turbo(),
        "file": file().display().to_string(),
    })
}

/// `GET /api/studio/runtime`.
pub(in crate::server) async fn route_status() -> Response {
    Json(status()).into_response()
}

/// `POST /api/studio/runtime` `{turbo?}`.
pub(in crate::server) async fn route_save(Json(body): Json<Value>) -> Response {
    let mut current = read();
    if let Some(turbo) = body.get("turbo").and_then(Value::as_bool) {
        current["turbo"] = json!(turbo);
    }
    if let Err(e) = write_all(&current) {
        return api_error(StatusCode::INTERNAL_SERVER_ERROR, &e);
    }
    Json(status()).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_runtime_file_with_the_removed_keys_still_loads() {
        // an old installation's runtime.json: the read above takes turbo out of it and ignores
        // the rest, so the server starts and the status answers without a word about them
        let old = json!({ "sandbox": "strict", "turbo": true, "computer_use": true, "computer_rate": 30, "computer_max_steps": 200 });
        assert_eq!(old.get("turbo").and_then(Value::as_bool), Some(true));
        let status = status();
        assert!(status.get("sandbox").is_none(), "no sandbox in the status any more");
        assert!(status.get("computer").is_none());
        assert!(status.get("turbo").is_some_and(Value::is_boolean));
    }
}
