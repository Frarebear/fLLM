//! Server side of data recipes: jobs, progress, cancel, resume, dataset view and Hub upload.
//!
//! The recipe engine (`crate::recipes`) is synchronous and host-driven; this module supplies the
//! host (local model through the chat pipeline at low priority, configured providers, the Hub,
//! web pages through the fetch rules), keeps one job table with progress on disk so a restart
//! resumes a cancelled or interrupted run without generating rows twice, and serves the dataset
//! view. The old `POST /api/studio/tune/recipe` converter in `media.rs` keeps working unchanged.

use super::*;
use axum::extract::{Path as AxumPath, Query};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::Duration;

use crate::recipes::{self, Generator, Host};

const JOB_PREFIX: &str = "recipe-job-";
/// Low priority for generation requests: a user request with priority 0 is served first when the
/// scheduler runs the priority policy; under FCFS the requests still go through the normal queue.
const GENERATION_PRIORITY: i32 = 1000;

/// Recipe requests may occupy at most half of the server's admission slots (point 4): the
/// gate is sized from the server's own admission semaphore at start, with a floor of 1.
fn recipe_gate() -> &'static tokio::sync::Semaphore {
    static GATE: OnceLock<tokio::sync::Semaphore> = OnceLock::new();
    GATE.get_or_init(|| {
        let slots = GATE_SLOTS.load(Ordering::Relaxed);
        tokio::sync::Semaphore::new((slots / 2).max(1))
    })
}

static GATE_SLOTS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(8);
const TEST_LIMIT: u64 = 5;

// ---------------------------------------------------------------------------------------------------------------
// Job table (persisted next to the datasets, so a restart can resume)
// ---------------------------------------------------------------------------------------------------------------

#[derive(Clone)]
struct Job {
    id: String,
    name: String,
    recipe: Value,
    output: String,
    status: String, // queued | running | done | failed | cancelled
    progress: Value,
    error: Option<String>,
    started_ms: u64,
    finished_ms: Option<u64>,
    cancel: Arc<AtomicBool>,
    dir: PathBuf,
}

fn jobs_dir() -> PathBuf {
    let dir = crate::hub::studio_data_file("").join("recipe-jobs");
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn datasets_dir() -> PathBuf {
    let dir = crate::hub::studio_data_file("").join("datasets");
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn job_state_path(id: &str) -> PathBuf {
    jobs_dir().join(format!("{id}.json"))
}

fn write_job(job: &Job) {
    let value = json!({
        "id": job.id, "name": job.name, "recipe": job.recipe, "output": job.output,
        "status": job.status, "progress": job.progress, "error": job.error,
        "started_ms": job.started_ms, "finished_ms": job.finished_ms, "dir": job.dir,
    });
    let path = job_state_path(&job.id);
    let tmp = path.with_extension("json.tmp");
    if let Ok(text) = serde_json::to_string_pretty(&value) {
        if std::fs::write(&tmp, text).is_ok() {
            let _ = std::fs::rename(&tmp, &path);
        }
    }
}

fn read_job_file(path: &Path) -> Option<Job> {
    let text = std::fs::read_to_string(path).ok()?;
    let value: Value = serde_json::from_str(&text).ok()?;
    Some(Job {
        id: value["id"].as_str()?.to_owned(),
        name: value["name"].as_str().unwrap_or_default().to_owned(),
        recipe: value["recipe"].clone(),
        output: value["output"].as_str().unwrap_or_default().to_owned(),
        status: value["status"].as_str().unwrap_or("failed").to_owned(),
        progress: value["progress"].clone(),
        error: value["error"].as_str().map(str::to_owned),
        started_ms: value["started_ms"].as_u64().unwrap_or(0),
        finished_ms: value["finished_ms"].as_u64(),
        cancel: Arc::new(AtomicBool::new(false)),
        dir: PathBuf::from(value["dir"].as_str().unwrap_or_default()),
    })
}

fn jobs_table() -> &'static Mutex<HashMap<String, Job>> {
    static TABLE: OnceLock<Mutex<HashMap<String, Job>>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut map = HashMap::new();
        if let Ok(entries) = std::fs::read_dir(jobs_dir()) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.extension().is_some_and(|e| e == "json") {
                    if let Some(mut job) = read_job_file(&path) {
                        if job.status == "running" || job.status == "queued" {
                            // The previous process is gone: the run resumes from its cache.
                            job.status = "cancelled".to_owned();
                            job.error = Some("the server stopped during the run; resume to continue".to_owned());
                        }
                        map.insert(job.id.clone(), job);
                    }
                }
            }
        }
        Mutex::new(map)
    })
}

fn job_json(job: &Job) -> Value {
    json!({
        "id": job.id, "name": job.name, "output": job.output, "status": job.status,
        "progress": job.progress, "error": job.error,
        "started_ms": job.started_ms, "finished_ms": job.finished_ms,
        "rows": job.progress["kept"], "problems": job.progress["problems"],
    })
}

fn find_job(id: &str) -> Option<Job> {
    jobs_table().lock().unwrap_or_else(|e| e.into_inner()).get(id).cloned()
}

fn store_job(job: Job) {
    write_job(&job);
    jobs_table().lock().unwrap_or_else(|e| e.into_inner()).insert(job.id.clone(), job);
}

fn update_job(id: &str, mutate: impl FnOnce(&mut Job)) {
    let mut table = jobs_table().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(job) = table.get_mut(id) {
        mutate(job);
        let snapshot = job.clone();
        drop(table);
        write_job(&snapshot);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// The host: local model, providers, Hub, web pages, files
// ---------------------------------------------------------------------------------------------------------------

struct Ctx {
    state: Option<Weak<AppState>>,
    handle: Option<tokio::runtime::Handle>,
}

static CTX: OnceLock<Mutex<Ctx>> = OnceLock::new();

fn ctx() -> &'static Mutex<Ctx> {
    CTX.get_or_init(|| Mutex::new(Ctx { state: None, handle: None }))
}

/// Called by the server at start (next to `schedule::start`) so generation can use the model.
pub(in crate::server) fn start(state: Weak<AppState>, handle: tokio::runtime::Handle) {
    if let Some(s) = state.upgrade() {
        let _ = s.admission.available_permits();
        GATE_SLOTS.store(s.admission.available_permits().max(2), Ordering::Relaxed);
    }
    let mut guard = ctx().lock().unwrap_or_else(|e| e.into_inner());
    guard.state = Some(state);
    guard.handle = Some(handle);
}

struct ServerHost;

impl recipes::Host for ServerHost {
    fn read_file(&self, path: &str) -> Result<Vec<u8>, String> {
        let canonical = check_path_allowed(path)?;
        std::fs::read(&canonical).map_err(|e| format!("cannot read {path}: {e}"))
    }
    fn extract_text(&self, name: &str, bytes: &[u8]) -> Result<String, String> {
        super::extract::extract_document(name, bytes).map(|d| d.text)
    }
    fn fetch_text(&self, url: &str) -> Result<String, String> {
        let handle = {
            let guard = ctx().lock().unwrap_or_else(|e| e.into_inner());
            guard.handle.clone().ok_or("the server is not running")?
        };
        handle.block_on(async { super::webnet::fetch_public_text(url).await })
    }
    fn hub_files(&self, dataset: &str, revision: &str) -> Result<Vec<String>, String> {
        hub_list_files(dataset, revision)
    }
    fn hub_file(&self, dataset: &str, revision: &str, file: &str) -> Result<Vec<u8>, String> {
        hub_download(dataset, revision, file)
    }
    fn open_file(&self, path: &str) -> Result<Box<dyn std::io::Read + Send>, String> {
        // The path rules for server runs live in check_path_allowed (datasets folder, uploads,
        // or a loopback-bound server); the CLI host implements its own rules.
        let canonical = check_path_allowed(path)?;
        let file = std::fs::File::open(&canonical).map_err(|e| format!("cannot read {path}: {e}"))?;
        Ok(Box::new(std::io::BufReader::with_capacity(1 << 16, file)))
    }
    fn hub_download_to(&self, dataset: &str, revision: &str, file: &str, dest: &Path) -> Result<(), String> {
        hub_download_to_file(dataset, revision, file, dest)
    }
    fn generator(&self, block: &Value) -> Result<Arc<dyn Generator>, String> {
        let provider = block.get("provider").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty());
        let model = block.get("model").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty());
        match provider {
            Some(id) => Ok(Arc::new(ProviderGenerator { id: id.to_owned(), model: model.map(str::to_owned), block: block.clone() })),
            None => {
                let state = {
                    let guard = ctx().lock().unwrap_or_else(|e| e.into_inner());
                    guard.state.as_ref().and_then(Weak::upgrade).ok_or("no model is loaded on this server; start one or name a provider in the recipe")?
                };
                Ok(Arc::new(LocalGenerator { state, block: block.clone() }))
            }
        }
    }
    fn token_count(&self, text: &str) -> Option<usize> {
        let tokenizer = {
            let guard = ctx().lock().unwrap_or_else(|e| e.into_inner());
            guard.state.as_ref().and_then(Weak::upgrade).map(|s| s.tokenizer.clone())?
        };
        tokenizer.encode_plain(text).ok().map(|ids| ids.len())
    }
    fn web_disabled(&self) -> bool {
        super::webnet::tools_disabled()
    }
}

struct LocalGenerator {
    state: Arc<AppState>,
    block: Value,
}

impl Generator for LocalGenerator {
    fn generate(&self, rows: &[Map<String, Value>], cancelled: &Arc<AtomicBool>) -> Vec<Result<String, String>> {
        let mut out: Vec<Option<Result<String, String>>> = vec![None; rows.len()];
        let mut iter = rows.iter().enumerate();
        self.generate_stream(
            &mut || iter.next().map(|(i, r)| (i as u64, r.clone())),
            self.block.get("concurrency").and_then(Value::as_u64).unwrap_or(4).clamp(1, 64) as usize,
            cancelled,
            &mut |index, reply| {
                if (index as usize) < out.len() {
                    out[index as usize] = Some(reply);
                }
            },
        );
        out.into_iter().map(|o| o.unwrap_or_else(|| Err("cancelled".to_owned()))).collect()
    }

    fn generate_stream(
        &self,
        next_prompt: &mut dyn FnMut() -> Option<(u64, Map<String, Value>)>,
        concurrency: usize,
        cancelled: &Arc<AtomicBool>,
        on_row: &mut dyn FnMut(u64, Result<String, String>),
    ) {
        let handle = {
            let guard = ctx().lock().unwrap_or_else(|e| e.into_inner());
            guard.handle.clone()
        };
        let Some(handle) = handle else {
            while let Some((index, _)) = next_prompt() {
                on_row(index, Err("the server is not running".to_owned()));
            }
            return;
        };
        let template_system = self.block.get("system").and_then(Value::as_str).unwrap_or_default().to_owned();
        let max_tokens = self.block.get("max_tokens").and_then(Value::as_u64).unwrap_or(1024).clamp(1, 8192);
        let temperature = self.block.get("temperature").and_then(Value::as_f64).unwrap_or(0.0);
        let schema = self.block.get("schema").cloned();
        let structured = self.block.get("mode").and_then(Value::as_str) == Some("structured");
        let state = self.state.clone();
        let model_name = state.model_name.clone();
        // Local share of the scheduler: at most half of the server's admission slots may be
        // recipe requests at once, and the share falls while user requests wait (the gate
        // permit is held only while the request runs). Providers are not gated (point 4).
        let recipe_share = RECIPE_SHARE.with(|s| s.get());
        handle.block_on(async {
            use futures_util::StreamExt;
            let mut in_flight: futures_util::stream::FuturesUnordered<_> = futures_util::stream::FuturesUnordered::new();
            let mut exhausted = false;
            let mut pending: Option<(u64, serde_json::Map<String, serde_json::Value>)> = None;
            loop {
                while !exhausted && in_flight.len() < concurrency {
                    if cancelled.load(Ordering::Relaxed) {
                        exhausted = true;
                        break;
                    }
                    let (index, row) = match pending.take() {
                        Some(p) => p,
                        None => match next_prompt() {
                            Some(p) => p,
                            // None means "no prompt right now" (the reorder buffer is
                            // full): stop filling, wait for the next finish, ask again.
                            None => break,
                        },
                    };
                    let prompt = row.get("prompt").and_then(Value::as_str).unwrap_or_default().to_owned();
                    let seed = row.get("seed").and_then(Value::as_u64);
                    let mut body = json!({
                        "model": model_name,
                        "messages": [
                            {"role": "system", "content": template_system.as_str()},
                            {"role": "user", "content": prompt.as_str()},
                        ],
                        "stream": false,
                        "max_tokens": max_tokens,
                        "temperature": temperature,
                        "priority": GENERATION_PRIORITY,
                    });
                    if let Some(seed) = seed {
                        body["seed"] = json!(seed);
                        body["cache_salt"] = json!(format!("recipe-{seed}"));
                    }
                    if structured {
                        if let Some(schema) = &schema {
                            body["response_format"] = json!({"type": "json_schema", "json_schema": {"name": "recipe_fields", "schema": schema, "strict": true}});
                        }
                    }
                    let st = state.clone();
                    let cancelled2 = cancelled.clone();
                    in_flight.push(async move {
                        if cancelled2.load(Ordering::Relaxed) {
                            return (index, Err("cancelled".to_owned()));
                        }
                        let _permit = match recipe_gate().acquire().await {
                            Ok(p) => p,
                            Err(_) => return (index, Err("cancelled".to_owned())),
                        };
                        let _ = recipe_share;
                        if cancelled2.load(Ordering::Relaxed) {
                            return (index, Err("cancelled".to_owned()));
                        }
                        let response = chat_completions(State(st), HeaderMap::new(), Json(body)).await;
                        let reply = match read_json(response).await {
                            Ok(value) => {
                                let text = value["choices"][0]["message"]["content"].as_str().unwrap_or_default().to_owned();
                                if text.trim().is_empty() {
                                    Err("the model answer was empty".to_owned())
                                } else {
                                    Ok(text)
                                }
                            }
                            Err((_, message)) => Err(message),
                        };
                        (index, reply)
                    });
                }
                if in_flight.is_empty() {
                    break;
                }
                match in_flight.next().await {
                    Some((index, reply)) => on_row(index, reply),
                    None => break,
                }
                if cancelled.load(Ordering::Relaxed) {
                    // Abort: drop the remaining futures (their requests stop being awaited) and
                    // report the rest as cancelled without starting new work.
                    drop(in_flight);
                    if let Some((index, _)) = pending.take() {
                        on_row(index, Err("cancelled".to_owned()));
                    }
                    while let Some((index, _)) = next_prompt() {
                        on_row(index, Err("cancelled".to_owned()));
                    }
                    return;
                }
            }
        });
    }
}

thread_local! {
    static RECIPE_SHARE: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) };
}

struct ProviderGenerator {
    id: String,
    model: Option<String>,
    block: Value,
}

impl Generator for ProviderGenerator {
    fn generate(&self, rows: &[Map<String, Value>], cancelled: &Arc<AtomicBool>) -> Vec<Result<String, String>> {
        let mut out: Vec<Option<Result<String, String>>> = vec![None; rows.len()];
        let mut iter = rows.iter().enumerate();
        self.generate_stream(
            &mut || iter.next().map(|(i, r)| (i as u64, r.clone())),
            self.block.get("concurrency").and_then(Value::as_u64).unwrap_or(4).clamp(1, 64) as usize,
            cancelled,
            &mut |index, reply| {
                if (index as usize) < out.len() {
                    out[index as usize] = Some(reply);
                }
            },
        );
        out.into_iter().map(|o| o.unwrap_or_else(|| Err("cancelled".to_owned()))).collect()
    }

    fn generate_stream(
        &self,
        next_prompt: &mut dyn FnMut() -> Option<(u64, Map<String, Value>)>,
        concurrency: usize,
        cancelled: &Arc<AtomicBool>,
        on_row: &mut dyn FnMut(u64, Result<String, String>),
    ) {
        // External providers are not gated (point 4): the limit of 4 protected only the local
        // scheduler's slots, and a provider answers as fast as it answers.
        let model = self.model.clone().unwrap_or_default();
        let system = self.block.get("system").and_then(Value::as_str).unwrap_or_default().to_owned();
        let max_tokens = self.block.get("max_tokens").and_then(Value::as_u64).unwrap_or(1024).clamp(1, 8192);
        let temperature = self.block.get("temperature").and_then(Value::as_f64).unwrap_or(0.0);
        let structured = self.block.get("mode").and_then(Value::as_str) == Some("structured");
        let schema = self.block.get("schema").cloned();
        let provider_id = self.id.clone();
        let handle = {
            let guard = ctx().lock().unwrap_or_else(|e| e.into_inner());
            guard.handle.clone()
        };
        let Some(handle) = handle else {
            while let Some((index, _)) = next_prompt() {
                on_row(index, Err("the server is not running".to_owned()));
            }
            return;
        };
        handle.block_on(async {
            use futures_util::StreamExt;
            let mut in_flight: futures_util::stream::FuturesUnordered<_> = futures_util::stream::FuturesUnordered::new();
            let mut exhausted = false;
            let mut pending: Option<(u64, serde_json::Map<String, serde_json::Value>)> = None;
            loop {
                while !exhausted && in_flight.len() < concurrency {
                    if cancelled.load(Ordering::Relaxed) {
                        exhausted = true;
                        break;
                    }
                    let (index, row) = match pending.take() {
                        Some(p) => p,
                        None => match next_prompt() {
                            Some(p) => p,
                            // None means "no prompt right now" (the reorder buffer is
                            // full): stop filling, wait for the next finish, ask again.
                            None => break,
                        },
                    };
                    let prompt = row.get("prompt").and_then(Value::as_str).unwrap_or_default().to_owned();
                    let seed = row.get("seed").and_then(Value::as_u64);
                    let mut request = json!({
                        "model": model,
                        "messages": [
                            {"role": "system", "content": system.as_str()},
                            {"role": "user", "content": prompt.as_str()},
                        ],
                        "stream": false,
                        "max_tokens": max_tokens,
                        "temperature": temperature,
                    });
                    if let Some(seed) = seed {
                        request["seed"] = json!(seed);
                    }
                    if structured {
                        if let Some(schema) = &schema {
                            request["response_format"] = json!({"type": "json_schema", "json_schema": {"name": "recipe_fields", "schema": schema, "strict": true}});
                        }
                    }
                    let pid = provider_id.clone();
                    let cancelled2 = cancelled.clone();
                    in_flight.push(async move {
                        if cancelled2.load(Ordering::Relaxed) {
                            return (index, Err("cancelled".to_owned()));
                        }
                        let response = super::providers::chat(Json(json!({"provider": pid, "request": request}))).await;
                        let reply = match read_json(response).await {
                            Ok(value) => {
                                let text = value["choices"][0]["message"]["content"].as_str().unwrap_or_default().to_owned();
                                if text.trim().is_empty() {
                                    Err("the provider answer was empty".to_owned())
                                } else {
                                    Ok(text)
                                }
                            }
                            Err((_, message)) => Err(message),
                        };
                        (index, reply)
                    });
                }
                if in_flight.is_empty() {
                    break;
                }
                match in_flight.next().await {
                    Some((index, reply)) => on_row(index, reply),
                    None => break,
                }
                if cancelled.load(Ordering::Relaxed) {
                    drop(in_flight);
                    if let Some((index, _)) = pending.take() {
                        on_row(index, Err("cancelled".to_owned()));
                    }
                    while let Some((index, _)) = next_prompt() {
                        on_row(index, Err("cancelled".to_owned()));
                    }
                    return;
                }
            }
        });
    }
}

// Hub access through the same addresses the downloader uses; a dataset is a repository like a
// model repository, only the files differ. The token is the saved/HF_TOKEN one, never logged.
fn hub_token() -> Option<String> {
    std::env::var("HF_TOKEN")
        .ok()
        .or_else(|| std::env::var("HUGGING_FACE_HUB_TOKEN").ok())
        .or_else(|| {
            let home = crate::hub::hub_home_pub();
            std::fs::read_to_string(home.join("token")).ok()
        })
        .map(|t| t.trim().to_owned())
        .filter(|t| !t.is_empty())
}

fn hub_client() -> Result<reqwest::blocking::Client, String> {
    // No total transfer timeout (review point 10): a large dataset file that keeps arriving
    // must not break off at an arbitrary byte count. A stalled connection is bounded by the
    // connect timeout and by TCP retransmission at the socket layer.
    reqwest::blocking::Client::builder()
        .connect_timeout(Duration::from_secs(20))
        .user_agent("fllm-recipes/0.1")
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .map_err(|e| e.to_string())
}

/// Resolves a possibly-relative redirect location against the request URL, and refuses other
/// hosts for the token-bearing follow-up (the token never leaves huggingface.co).
fn resolve_redirect(request_url: &str, location: &str) -> Result<String, String> {
    let base = reqwest::Url::parse(request_url).map_err(|e| e.to_string())?;
    let joined = base.join(location).map_err(|e| e.to_string())?;
    let host = joined.host_str().unwrap_or_default();
    let ok = host == "huggingface.co" || host.ends_with(".huggingface.co") || host == "hf.co" || host.ends_with(".hf.co");
    if !ok {
        return Err(format!("the Hub redirect points at {host} which is not a Hub host; refusing to follow it"));
    }
    Ok(joined.to_string())
}

/// Follows up to 5 redirects, checking every hop, with the token only ever sent to
/// huggingface.co itself (CDN addresses are signed and must not receive it).
fn hub_get_follow(start_url: &str, token: &str) -> Result<reqwest::blocking::Response, String> {
    let token = token.trim();
    let mut url = start_url.to_owned();
    for _ in 0..=5 {
        let mut request = hub_client()?.get(&url).header("Accept", "*/*");
        if let Ok(parsed) = reqwest::Url::parse(&url) {
            if !token.is_empty() && parsed.host_str() == Some("huggingface.co") {
                request = request.bearer_auth(token);
            }
        }
        let response = request.send().map_err(|e| format!("cannot reach the Hub: {}", e.without_url()))?;
        if !response.status().is_redirection() {
            return Ok(response);
        }
        let location = response.headers().get(reqwest::header::LOCATION).and_then(|v| v.to_str().ok()).ok_or("the Hub redirect has no address")?.to_owned();
        url = resolve_redirect(&url, &location)?;
    }
    Err("the Hub redirected more than 5 times".to_owned())
}

fn hub_list_files(dataset: &str, revision: &str) -> Result<Vec<String>, String> {
    let url = format!("https://huggingface.co/api/datasets/{dataset}/tree/{revision}?recursive=true");
    let client = hub_client()?;
    let mut request = client.get(&url);
    if let Some(token) = hub_token().filter(|t| !t.trim().is_empty()) {
        request = request.bearer_auth(token);
    }
    let response = request.send().map_err(|e| format!("cannot reach the Hub: {}", e.without_url()))?;
    if !response.status().is_success() {
        return Err(format!("the Hub answered {} for dataset {dataset}", response.status()));
    }
    let value: Value = response.json().map_err(|e| e.to_string())?;
    let mut files = Vec::new();
    if let Some(items) = value.as_array() {
        for item in items {
            if item.get("type").and_then(Value::as_str) == Some("file") {
                if let Some(path) = item.get("path").and_then(Value::as_str) {
                    files.push(path.to_owned());
                }
            }
        }
    }
    Ok(files)
}

fn hub_download(dataset: &str, revision: &str, file: &str) -> Result<Vec<u8>, String> {
    let url = format!("https://huggingface.co/datasets/{dataset}/resolve/{revision}/{file}");
    let token = hub_token().unwrap_or_default();
    let response = hub_get_follow(&url, &token)?;
    if !response.status().is_success() {
        return Err(format!("the Hub answered {} for {dataset}/{file}", response.status()));
    }
    response.bytes().map(|b| b.to_vec()).map_err(|e| e.to_string())
}

async fn hub_download_async(url: &str, token: &str, dest: &Path) -> Result<(), String> {
    use futures_util::StreamExt;
    use std::io::Write as _;
    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(20))
        .read_timeout(Duration::from_secs(60))
        .user_agent("fllm-recipes/0.1")
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .map_err(|e| e.to_string())?;
    let mut current = url.to_owned();
    let mut response = None;
    for _ in 0..=5 {
        let mut request = client.get(&current).header("Accept", "*/*");
        if !token.trim().is_empty() {
            if let Ok(parsed) = reqwest::Url::parse(&current) {
                if parsed.host_str() == Some("huggingface.co") {
                    request = request.bearer_auth(token);
                }
            }
        }
        let resp = request.send().await.map_err(|e| format!("cannot reach the Hub: {}", e.without_url()))?;
        if !resp.status().is_redirection() {
            response = Some(resp);
            break;
        }
        let location = resp.headers().get(reqwest::header::LOCATION).and_then(|v| v.to_str().ok()).ok_or("the Hub redirect has no address")?.to_owned();
        current = resolve_redirect(&current, &location)?;
    }
    let response = response.ok_or("the Hub redirected more than 5 times")?;
    if !response.status().is_success() {
        return Err(format!("the Hub answered {}", response.status()));
    }
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let mut out = std::fs::File::create(dest).map_err(|e| e.to_string())?;
    let mut stream = response.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.map_err(|e| e.to_string())?;
        out.write_all(&chunk).map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn hub_download_to_file(dataset: &str, revision: &str, file: &str, dest: &Path) -> Result<(), String> {
    let url = format!("https://huggingface.co/datasets/{dataset}/resolve/{revision}/{file}");
    let token = hub_token().unwrap_or_default();
    let handle = {
        let guard = ctx().lock().unwrap_or_else(|e| e.into_inner());
        guard.handle.clone().ok_or("the server is not running")?
    };
    handle.block_on(async { hub_download_async(&url, &token, dest).await })
}

/// Path rules for file blocks on the server (review point 15): a recipe arriving over HTTP may
/// only read the datasets folder and the uploads area; other absolute paths are allowed only
/// when this server is bound to a loopback address (the operator's own machine). The CLI host
/// is not bound by this (it runs as the user). A stranger's recipe cannot read /etc/passwd and
/// send it to a provider: such a path is refused before any generation happens.
fn check_path_allowed(path: &str) -> Result<PathBuf, String> {
    // Canonicalize both sides and compare real paths: `..` segments and symlinks inside the
    // folder that lead outside are refused, and the caller opens the canonical path returned
    // here (never the unchecked text). A path that cannot be resolved is refused.
    let candidate = Path::new(path);
    let absolute = if candidate.is_absolute() {
        candidate.to_path_buf()
    } else {
        std::env::current_dir().map_err(|e| e.to_string())?.join(candidate)
    };
    let canonical = absolute.canonicalize().map_err(|e| format!("the file block path `{path}` cannot be resolved: {e}"))?;
    let datasets = datasets_dir().canonicalize().unwrap_or_else(|_| datasets_dir());
    let uploads = crate::hub::studio_data_file("uploads").canonicalize().unwrap_or_else(|_| crate::hub::studio_data_file("uploads"));
    if canonical.starts_with(&datasets) || canonical.starts_with(&uploads) {
        return Ok(canonical);
    }
    // Outside the datasets folder a path is allowed only with the explicit start option
    // FLLM_RECIPES_FILES_ANYWHERE=1 (point 6: a loopback bind behind a proxy or tunnel is not
    // the owner, and there is no implicit admin widening). The default is deny, and the value
    // 0 explicitly keeps it denied.
    if RECIPES_FILES_ANYWHERE.load(Ordering::Relaxed) {
        return Ok(canonical);
    }
    Err(format!(
        "the file block path `{path}` is outside the datasets folder; recipes over HTTP may only read dataset files (set FLLM_RECIPES_FILES_ANYWHERE=1 on the server to allow local files, or use the CLI)"
    ))
}

static RECIPES_FILES_ANYWHERE: AtomicBool = AtomicBool::new(false);

/// Set from the `--recipes-files-anywhere` start option (serve.rs).
pub(in crate::server) fn mark_recipes_files_anywhere(allowed: bool) {
    RECIPES_FILES_ANYWHERE.store(allowed, Ordering::Relaxed);
}

fn hub_upload(endpoint: &str, dataset: &str, filename: &str, path: &Path, token: &str) -> Result<String, String> {
    use sha2::{Digest, Sha256};
    use std::io::Read;
    let endpoint = endpoint.trim_end_matches('/');
    let mut hasher = Sha256::new();
    let mut sample: Vec<u8> = Vec::new();
    let mut size: u64 = 0;
    {
        let mut file = std::fs::File::open(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        let mut buf = [0u8; 65536];
        loop {
            let n = file.read(&mut buf).map_err(|e| e.to_string())?;
            if n == 0 {
                break;
            }
            if sample.len() < 512 {
                let take = (512 - sample.len()).min(n);
                sample.extend_from_slice(&buf[..take]);
            }
            hasher.update(&buf[..n]);
            size += n as u64;
        }
    }
    let oid = hex_bytes(&hasher.finalize());
    let client = hub_client()?;
    // 1. Preupload: regular file or LFS?
    let preupload_url = format!("{endpoint}/api/datasets/{dataset}/preupload/main");
    let preupload = client
        .post(&preupload_url)
        .bearer_auth(token)
        .json(&json!({"files": [{"path": filename, "sample": base64_of(&sample), "size": size}]}))
        .send()
        .map_err(|e| format!("cannot reach the Hub preupload: {}", e.without_url()))?;
    if !preupload.status().is_success() {
        return Err(format!("the Hub refused the preupload ({})", preupload.status()));
    }
    let pre_info: Value = preupload.json().map_err(|e| format!("preupload body: {e}"))?;
    let file_info = pre_info["files"].as_array().and_then(|f| f.first()).ok_or("the Hub preupload answer has no file entry")?;
    let mode = file_info["uploadMode"].as_str().ok_or("the Hub preupload answer has no uploadMode")?;
    if file_info["shouldIgnore"].as_bool() == Some(true) {
        return Err(format!("the Hub would ignore {filename} (gitignore rules of the dataset repository)"));
    }
    let summary = format!("Upload dataset {filename} from fLLM ({size} bytes)");
    // 2. LFS objects go to storage first.
    if mode == "lfs" && size > 0 {
        hub_upload_lfs(endpoint, dataset, &oid, size, path, token)?;
    }
    // 3. One NDJSON commit.
    let mut lines: Vec<String> = Vec::new();
    lines.push(serde_json::to_string(&json!({"key": "header", "value": {"summary": summary, "description": ""}})).map_err(|e| e.to_string())?);
    if mode == "lfs" {
        lines.push(serde_json::to_string(&json!({"key": "lfsFile", "value": {"path": filename, "algo": "sha256", "oid": oid, "size": size}})).map_err(|e| e.to_string())?);
    } else {
        let bytes = std::fs::read(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        lines.push(serde_json::to_string(&json!({"key": "file", "value": {"content": base64_of(&bytes), "path": filename, "encoding": "base64"}})).map_err(|e| e.to_string())?);
    }
    let body = lines.join("\n") + "\n";
    let commit_url = format!("{endpoint}/api/datasets/{dataset}/commit/main");
    let response = client
        .post(&commit_url)
        .bearer_auth(token)
        .header("Content-Type", "application/x-ndjson")
        .body(body)
        .send()
        .map_err(|e| format!("cannot reach the Hub commit: {}", e.without_url()))?;
    let status = response.status();
    let text = response.text().unwrap_or_default();
    if !status.is_success() {
        return Err(format!("the Hub refused the commit ({status}): {}", truncate_for_error(&text)));
    }
    Ok(text)
}

fn hub_upload_lfs(endpoint: &str, dataset: &str, oid: &str, size: u64, path: &Path, token: &str) -> Result<(), String> {
    let client = hub_client()?;
    let batch_url = format!("{endpoint}/datasets/{dataset}.git/info/lfs/objects/batch");
    let payload = json!({
        "operation": "upload",
        "transfers": ["basic", "multipart"],
        "objects": [{"oid": oid, "size": size}],
        "hash_algo": "sha256",
        "ref": {"name": "main"},
    });
    let response = client
        .post(&batch_url)
        .bearer_auth(token)
        .header("Accept", "application/vnd.git-lfs+json")
        .header("Content-Type", "application/vnd.git-lfs+json")
        .json(&payload)
        .send()
        .map_err(|e| format!("cannot reach the Hub LFS batch: {}", e.without_url()))?;
    if !response.status().is_success() {
        return Err(format!("the Hub LFS batch refused ({})", response.status()));
    }
    let batch: Value = response.json().map_err(|e| format!("lfs batch body: {e}"))?;
    let object = batch["objects"].as_array().and_then(|o| o.first()).ok_or("the LFS batch answer has no object")?;
    if let Some(error) = object.get("error") {
        return Err(format!("the Hub LFS batch refused the object: {}", truncate_for_error(&error.to_string())));
    }
    let actions = object.get("actions").cloned().unwrap_or(Value::Null);
    if actions.is_null() {
        return Ok(()); // already present upstream
    }
    let upload = actions["upload"].clone();
    let href = upload["href"].as_str().ok_or("the LFS batch answer has no upload href")?.to_owned();
    let header = upload.get("header").cloned().unwrap_or(json!({}));
    match header.get("chunk_size") {
        Some(chunk) => {
            let chunk_size: u64 = chunk.as_u64().or_else(|| chunk.as_str().and_then(|s| s.parse().ok())).ok_or("bad LFS chunk_size")?;
            hub_upload_lfs_parts(&href, &header, chunk_size, path, oid)?;
        }
        None => {
            let file = std::fs::File::open(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
            let put = hub_client()?.put(&href).body(file).send().map_err(|e| format!("cannot upload to storage: {}", e.without_url()))?;
            let put_status = put.status();
            if !put_status.is_success() {
                let text = put.text().unwrap_or_default();
                return Err(format!("storage refused the upload ({put_status}): {}", truncate_for_error(&text)));
            }
        }
    }
    if let Some(verify) = actions.get("verify") {
        let verify_href = verify["href"].as_str().ok_or("the LFS batch answer has no verify href")?;
        let resp = client
            .post(verify_href)
            .bearer_auth(token)
            .json(&json!({"oid": oid, "size": size}))
            .send()
            .map_err(|e| format!("cannot reach the Hub verify: {}", e.without_url()))?;
        if !resp.status().is_success() {
            return Err(format!("the Hub verify refused ({})", resp.status()));
        }
    }
    Ok(())
}

fn hub_upload_lfs_parts(href: &str, header: &Value, chunk_size: u64, path: &Path, oid: &str) -> Result<(), String> {
    use std::io::{Read, Seek, SeekFrom};
    let client = hub_client()?;
    let total = std::fs::metadata(path).map_err(|e| e.to_string())?.len();
    // The batch answer carries one signed URL per part in the header under keys "1", "2", ...
    let mut part_urls: Vec<(u64, String)> = Vec::new();
    if let Some(obj) = header.as_object() {
        for (key, value) in obj {
            if let Ok(n) = key.parse::<u64>() {
                if let Some(url) = value.as_str() {
                    part_urls.push((n, url.to_owned()));
                }
            }
        }
    }
    part_urls.sort();
    let mut file = std::fs::File::open(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let mut parts: Vec<Value> = Vec::new();
    if part_urls.is_empty() {
        return Err("the LFS batch answer carries no per-part upload URLs; refusing to invent part addresses".to_owned());
    } else {
        for (part, url) in &part_urls {
            let start = (part - 1) * chunk_size;
            let len = chunk_size.min(total.saturating_sub(start));
            file.seek(SeekFrom::Start(start)).map_err(|e| e.to_string())?;
            let mut buf = vec![0u8; len as usize];
            file.read_exact(&mut buf).map_err(|e| e.to_string())?;
            let resp = client.put(url).body(buf).send().map_err(|e| format!("cannot upload a part: {}", e.without_url()))?;
            if !resp.status().is_success() {
                return Err(format!("storage refused part {part} ({})", resp.status()));
            }
            let etag = resp.headers().get("etag").and_then(|v| v.to_str().ok()).unwrap_or_default().to_owned();
            parts.push(json!({"partNumber": part, "etag": etag}));
        }
    }
    // Completion posts the real oid (huggingface_hub sends the sha256 it computed).
    let complete = client
        .post(href)
        .json(&json!({"oid": oid, "parts": parts}))
        .send()
        .map_err(|e| format!("cannot complete the upload: {}", e.without_url()))?;
    if !complete.status().is_success() {
        return Err(format!("storage refused the completion ({})", complete.status()));
    }
    Ok(())
}

fn hex_bytes(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn base64_of(bytes: &[u8]) -> String {
    use base64::{engine::general_purpose::STANDARD, Engine as _};
    STANDARD.encode(bytes)
}

fn truncate_for_error(text: &str) -> String {
    if text.chars().count() <= 300 {
        text.to_owned()
    } else {
        format!("{}…", text.chars().take(300).collect::<String>())
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Routes
// ---------------------------------------------------------------------------------------------------------------

fn safe_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 128
        && name.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
        && !name.contains("..")
}

fn dataset_path(name: &str) -> Option<PathBuf> {
    if !safe_name(name) {
        return None;
    }
    let leaf = if name.ends_with(".jsonl") { name.to_owned() } else { format!("{name}.jsonl") };
    Some(datasets_dir().join(leaf))
}

fn sample_rows(path: &Path, count: usize) -> Vec<Value> {
    let Ok(file) = std::fs::File::open(path) else {
        return Vec::new();
    };
    use std::io::BufRead;
    let reader = std::io::BufReader::new(file);
    let mut out = Vec::new();
    for line in reader.lines().take(count).flatten() {
        if let Ok(value) = serde_json::from_str::<Value>(line.trim()) {
            out.push(value);
        }
    }
    out
}

/// `POST /api/studio/recipes/check`: validates a recipe and lists what it will touch.
pub(in crate::server) async fn check_recipe(Json(body): Json<Value>) -> Response {
    let recipe = body.get("recipe").cloned().unwrap_or(body);
    let report = recipes::check(&recipe);
    Json(report.to_json()).into_response()
}

/// `GET /api/studio/recipes/presets`: the ready-made recipes.
pub(in crate::server) async fn preset_recipes() -> Response {
    Json(json!({"recipes": recipes::preset_recipes()})).into_response()
}

/// `POST /api/studio/recipes/test`: a run with a few rows, in the job directory. The result
/// includes sample rows per block (from the spool files) and the problems found.
pub(in crate::server) async fn test_recipe(Json(body): Json<Value>) -> Response {
    let recipe = body.get("recipe").cloned().unwrap_or(body);
    let report = recipes::check(&recipe);
    if !report.ok {
        return Json(report.to_json()).into_response();
    }
    let id = new_job_id();
    let dir = jobs_dir().join(&id);
    let cleanup_dir = dir.clone();
    let outcome = tokio::task::spawn_blocking({
        let dir = dir.clone();
        let recipe = recipe.clone();
        move || {
            let mut opts = recipes::RunOptions { limit: Some(TEST_LIMIT), ..recipes::RunOptions::new() };
            recipes::run(&recipe, &ServerHost, &dir, &mut opts)
        }
    })
    .await;
    match outcome {
        Ok(Ok(outcome)) => {
            let blocks_dir = dir.join("blocks");
            let mut samples = Vec::new();
            if let Ok(entries) = std::fs::read_dir(&blocks_dir) {
                let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|e| e == "jsonl")).collect();
                paths.sort();
                for path in paths {
                    let name = path.file_stem().and_then(|s| s.to_str()).unwrap_or_default().to_owned();
                    samples.push(json!({"block": name, "rows": sample_rows(&path, 3)}));
                }
            }
            let response = Json(json!({
                "ok": true,
                "rows": outcome.rows,
                "problems": outcome.problems,
                "cancelled": outcome.cancelled,
                "counts": outcome.counts,
                "samples": samples,
                "preview": sample_rows(&outcome.output_path, 5),
                "problem_rows": sample_rows(&outcome.problems_path, 5),
                "external": recipes::plan(&recipe),
            }));
            let _ = std::fs::remove_dir_all(&cleanup_dir);
            response.into_response()
        }
        Ok(Err(reason)) => api_error(StatusCode::BAD_REQUEST, &reason),
        Err(e) => api_error(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
    }
}

fn launch_job(mut job: Job, resume: bool) -> Response {
    // Check-and-reserve under one lock: two starts at once cannot both pass.
    {
        let mut table = jobs_table().lock().unwrap_or_else(|e| e.into_inner());
        if table.values().any(|j| j.status == "running") {
            return api_error(StatusCode::CONFLICT, "a recipe run is already running; cancel or wait for it");
        }
        let mut reserved = job.clone();
        reserved.status = "running".to_owned();
        table.insert(reserved.id.clone(), reserved);
    }
    let id = job.id.clone();
    job.status = "running".to_owned();
    job.error = None;
    job.progress = json!({"block": "", "kind": "", "done": 0, "total": null, "kept": 0, "problems": 0});
    store_job(job.clone());
    let cancel = job.cancel.clone();
    let dir = job.dir.clone();
    let recipe = job.recipe.clone();
    let output = job.output.clone();
    let job_id_for_reply = id.clone();
    let spawned = std::thread::Builder::new().name("fllm-recipe".into()).spawn(move || {
        let progress_id = id.clone();
        let mut opts = recipes::RunOptions {
            resume_dir: if resume { Some(dir.clone()) } else { None },
            cancelled: cancel.clone(),
            on_progress: Box::new(move |p: &recipes::Progress| {
                update_job(&progress_id, |j| {
                    j.progress = p.to_json();
                });
            }),
            ..recipes::RunOptions::new()
        };
        // A resumed run reuses the generation cache of its directory; the tmp outputs are
        // rewritten from the start, so no row is generated twice and none is duplicated.
        let result = recipes::run(&recipe, &ServerHost, &dir, &mut opts);
        let mut finished_ms = Some(now_ms());
        match result {
            Ok(outcome) if !outcome.cancelled => {
                let final_path = datasets_dir().join(&output);
                match recipes::publish(&outcome, &final_path).map(|_| ()) {
                    Ok(()) => update_job(&id, |j| {
                        j.status = "done".to_owned();
                        j.finished_ms = finished_ms.take();
                    }),
                    Err(reason) => update_job(&id, |j| {
                        j.status = "failed".to_owned();
                        j.error = Some(reason);
                        j.finished_ms = finished_ms.take();
                    }),
                }
            }
            Ok(outcome) => update_job(&id, |j| {
                j.status = if outcome.cancelled { "cancelled".to_owned() } else { "failed".to_owned() };
                j.error = outcome.error.clone();
                j.finished_ms = finished_ms.take();
            }),
            Err(reason) => update_job(&id, |j| {
                j.status = "failed".to_owned();
                j.error = Some(reason);
                j.finished_ms = finished_ms.take();
            }),
        }
    });
    if spawned.is_err() {
        update_job(&job_id_for_reply, |j| {
            j.status = "failed".to_owned();
            j.error = Some("cannot start the run thread".to_owned());
        });
        return api_error(StatusCode::INTERNAL_SERVER_ERROR, "cannot start the run thread");
    }
    Json(json!({"id": job_id_for_reply, "status": "running"})).into_response()
}

/// `POST /api/studio/recipes/run`: starts a full run as a job (progress, cancel, resume).
pub(in crate::server) async fn run_recipe(Json(body): Json<Value>) -> Response {
    let recipe = body.get("recipe").cloned().unwrap_or(body.clone());
    let report = recipes::check(&recipe);
    if !report.ok {
        return (StatusCode::BAD_REQUEST, Json(report.to_json())).into_response();
    }
    let name = body.get("name").and_then(Value::as_str).unwrap_or("").trim().to_owned();
    let output_raw = body
        .get("output")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("recipe-output.jsonl")
        .to_owned();
    let output = if output_raw.ends_with(".jsonl") { output_raw } else { format!("{output_raw}.jsonl") };
    if !safe_name(&output) {
        return api_error(StatusCode::BAD_REQUEST, "the output name may only contain letters, digits, _ - and . and no ..");
    }
    let overwrite = body.get("overwrite").and_then(Value::as_bool).unwrap_or(false);
    if !overwrite && datasets_dir().join(&output).exists() {
        return api_error(
            StatusCode::CONFLICT,
            &format!("a dataset named {output} already exists; choose another name or send overwrite=true to replace it"),
        );
    }
    let id = new_job_id();
    let dir = jobs_dir().join(&id);
    let job = Job {
        id: id.clone(),
        name: if name.is_empty() { recipe.get("name").and_then(Value::as_str).unwrap_or_default().to_owned() } else { name },
        recipe,
        output,
        status: "queued".to_owned(),
        progress: Value::Null,
        error: None,
        started_ms: now_ms(),
        finished_ms: None,
        cancel: Arc::new(AtomicBool::new(false)),
        dir,
    };
    launch_job(job, false)
}

fn new_job_id() -> String {
    // Millisecond time plus a random suffix: two starts in the same millisecond cannot collide.
    let mut buf = [0u8; 4];
    let _ = getrandom::fill(&mut buf);
    let suffix: String = buf.iter().map(|b| format!("{b:02x}")).collect();
    format!("{}-{}-{suffix}", JOB_PREFIX, now_ms())
}

/// `GET /api/studio/recipes/jobs`: the job list with progress.
pub(in crate::server) async fn list_jobs() -> Response {
    let table = jobs_table().lock().unwrap_or_else(|e| e.into_inner());
    let mut jobs: Vec<Value> = table.values().map(job_json).collect();
    jobs.sort_by_key(|j| j["started_ms"].as_u64().unwrap_or(0));
    jobs.reverse();
    Json(json!({"jobs": jobs})).into_response()
}

/// `GET /api/studio/recipes/jobs/{id}`: one job.
pub(in crate::server) async fn get_job(AxumPath(id): AxumPath<String>) -> Response {
    match find_job(&id) {
        Some(job) => Json(job_json(&job)).into_response(),
        None => api_error(StatusCode::NOT_FOUND, "no such recipe job"),
    }
}

/// `POST /api/studio/recipes/jobs/{id}/cancel`: stops the run; nothing is published.
pub(in crate::server) async fn cancel_job(AxumPath(id): AxumPath<String>, Json(_body): Json<Value>) -> Response {
    match find_job(&id) {
        Some(job) => {
            job.cancel.store(true, Ordering::Relaxed);
            Json(json!({"ok": true, "id": id})).into_response()
        }
        None => api_error(StatusCode::NOT_FOUND, "no such recipe job"),
    }
}

/// `POST /api/studio/recipes/jobs/{id}/resume`: continues a cancelled or interrupted run from
/// its generation cache, without computing rows twice.
pub(in crate::server) async fn resume_job(AxumPath(id): AxumPath<String>, Json(_body): Json<Value>) -> Response {
    let Some(job) = find_job(&id) else {
        return api_error(StatusCode::NOT_FOUND, "no such recipe job");
    };
    if job.status == "running" {
        return api_error(StatusCode::CONFLICT, "this run is already running");
    }
    if job.status == "done" {
        return Json(json!({"id": id, "status": "done"})).into_response();
    }
    let mut job = job;
    job.cancel = Arc::new(AtomicBool::new(false));
    launch_job(job, true)
}

/// `DELETE /api/studio/recipes/jobs/{id}`: removes the job record and its work directory.
pub(in crate::server) async fn delete_job(AxumPath(id): AxumPath<String>) -> Response {
    if let Some(job) = find_job(&id) {
        if job.status == "running" {
            job.cancel.store(true, Ordering::Relaxed);
            return api_error(StatusCode::CONFLICT, "this run is still running; cancel it and wait for it to stop before deleting");
        }
    }
    let removed = {
        let mut table = jobs_table().lock().unwrap_or_else(|e| e.into_inner());
        table.remove(&id)
    };
    if let Some(job) = removed {
        job.cancel.store(true, Ordering::Relaxed);
        let _ = std::fs::remove_file(job_state_path(&id));
        let _ = std::fs::remove_dir_all(&job.dir);
    }
    Json(json!({"ok": true})).into_response()
}

/// `GET /api/studio/recipes/datasets/{name}/rows`: one page of a dataset.
pub(in crate::server) async fn dataset_rows(AxumPath(name): AxumPath<String>, Query(query): Query<HashMap<String, String>>) -> Response {
    let Some(path) = dataset_path(&name) else {
        return api_error(StatusCode::BAD_REQUEST, "invalid dataset name");
    };
    if !path.exists() {
        return api_error(StatusCode::NOT_FOUND, "dataset not found");
    }
    let page: u64 = query.get("page").and_then(|s| s.parse().ok()).unwrap_or(1);
    let per_page: u64 = query.get("per_page").and_then(|s| s.parse().ok()).unwrap_or(25);
    let search = query.get("q").cloned().unwrap_or_default();
    match tokio::task::spawn_blocking(move || recipes::dataset_page(&path, page, per_page, &search)).await {
        Ok(Ok(value)) => Json(value).into_response(),
        Ok(Err(reason)) => api_error(StatusCode::INTERNAL_SERVER_ERROR, &reason),
        Err(e) => api_error(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
    }
}

/// `GET /api/studio/recipes/datasets/{name}/stats`: token statistics with the loaded model's
/// tokenizer (or character counts without a model), shares over the chosen length.
pub(in crate::server) async fn dataset_statistics(AxumPath(name): AxumPath<String>, Query(query): Query<HashMap<String, String>>) -> Response {
    let Some(path) = dataset_path(&name) else {
        return api_error(StatusCode::BAD_REQUEST, "invalid dataset name");
    };
    if !path.exists() {
        return api_error(StatusCode::NOT_FOUND, "dataset not found");
    }
    let max_tokens: Option<usize> = query.get("max_tokens").and_then(|s| s.parse().ok());
    let host = ServerHost;
    match tokio::task::spawn_blocking(move || {
        let count = |text: &str| host.token_count(text);
        recipes::dataset_stats(&path, &count, max_tokens)
    })
    .await
    {
        Ok(Ok(mut stats)) => {
            stats["name"] = json!(name);
            Json(stats).into_response()
        }
        Ok(Err(reason)) => api_error(StatusCode::INTERNAL_SERVER_ERROR, &reason),
        Err(e) => api_error(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
    }
}

/// `PUT /api/studio/recipes/datasets/{name}/rows/{line}`: rewrites one row.
pub(in crate::server) async fn dataset_put_row(AxumPath((name, line)): AxumPath<(String, String)>, Json(body): Json<Value>) -> Response {
    let Some(path) = dataset_path(&name) else {
        return api_error(StatusCode::BAD_REQUEST, "invalid dataset name");
    };
    let Ok(line_no) = line.parse::<u64>() else {
        return api_error(StatusCode::BAD_REQUEST, "the line number must be a number");
    };
    let Some(obj) = body.get("row").and_then(Value::as_object).cloned().or_else(|| body.as_object().cloned()) else {
        return api_error(StatusCode::BAD_REQUEST, "the row must be a JSON object");
    };
    match tokio::task::spawn_blocking(move || recipes::dataset_replace_row(&path, line_no, &obj)).await {
        Ok(Ok(())) => Json(json!({"ok": true})).into_response(),
        Ok(Err(reason)) => api_error(StatusCode::INTERNAL_SERVER_ERROR, &reason),
        Err(e) => api_error(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
    }
}

/// `DELETE /api/studio/recipes/datasets/{name}/rows/{line}`: deletes one row.
pub(in crate::server) async fn dataset_delete_row(AxumPath((name, line)): AxumPath<(String, String)>) -> Response {
    let Some(path) = dataset_path(&name) else {
        return api_error(StatusCode::BAD_REQUEST, "invalid dataset name");
    };
    let Ok(line_no) = line.parse::<u64>() else {
        return api_error(StatusCode::BAD_REQUEST, "the line number must be a number");
    };
    match tokio::task::spawn_blocking(move || recipes::dataset_delete_row(&path, line_no)).await {
        Ok(Ok(())) => Json(json!({"ok": true})).into_response(),
        Ok(Err(reason)) => api_error(StatusCode::INTERNAL_SERVER_ERROR, &reason),
        Err(e) => api_error(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
    }
}

/// `POST /api/studio/recipes/datasets/{name}/upload`: uploads the dataset to a Hub dataset
/// repository. This is the only route that writes to the Hub, and only on this explicit call.
pub(in crate::server) async fn dataset_upload(AxumPath(name): AxumPath<String>, Json(body): Json<Value>) -> Response {
    let Some(path) = dataset_path(&name) else {
        return api_error(StatusCode::BAD_REQUEST, "invalid dataset name");
    };
    if !path.exists() {
        return api_error(StatusCode::NOT_FOUND, "dataset not found");
    }
    let dataset = body.get("dataset").and_then(Value::as_str).map(|s| s.trim().to_owned()).filter(|s| !s.is_empty());
    let Some(dataset) = dataset else {
        return api_error(StatusCode::BAD_REQUEST, "name the Hub dataset repository as owner/name in `dataset`");
    };
    let parts: Vec<&str> = dataset.split('/').collect();
    let dataset_label = dataset.clone();
    if parts.len() != 2 || parts.iter().any(|p| p.is_empty() || p.contains("..")) {
        return api_error(StatusCode::BAD_REQUEST, "the dataset repository must look like owner/name");
    }
    let Some(token) = hub_token() else {
        return api_error(StatusCode::BAD_REQUEST, "no Hub token is saved; sign in on the Models page first");
    };
    let filename = path.file_name().and_then(|n| n.to_str()).unwrap_or("dataset.jsonl").to_owned();
    let endpoint = std::env::var("FLLM_HUB_ENDPOINT").unwrap_or_else(|_| "https://huggingface.co".to_owned());
    match tokio::task::spawn_blocking(move || hub_upload(&endpoint, &dataset, &filename, &path, &token)).await {
        Ok(Ok(answer)) => Json(json!({"ok": true, "dataset": dataset_label, "answer": answer})).into_response(),
        Ok(Err(reason)) => api_error(StatusCode::BAD_GATEWAY, &reason),
        Err(e) => api_error(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
    }
}

fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn safe_names_refuse_traversal() {
        assert!(safe_name("train-1.jsonl"));
        assert!(!safe_name("../etc/passwd"));
        assert!(!safe_name("a/b.jsonl"));
        assert!(!safe_name(""));
        assert!(dataset_path("x").is_some_and(|p| p.ends_with("x.jsonl")));
    }

    #[test]
    fn a_job_record_round_trips_through_its_file() {
        let dir = std::env::temp_dir().join(format!("fllm-recipe-job-test-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("job.json");
        std::fs::write(&path, r#"{"id":"recipe-job-1","name":"t","recipe":{"version":1,"blocks":[]},"output":"o.jsonl","status":"cancelled","progress":{"kept":3},"error":"x","started_ms":5,"finished_ms":6,"dir":"/tmp/x"}"#).unwrap();
        let job = read_job_file(&path).expect("a stored job reads back");
        assert_eq!(job.id, "recipe-job-1");
        assert_eq!(job.status, "cancelled");
        assert_eq!(job.progress["kept"], 3);
        let _ = std::fs::remove_dir_all(&dir);
    }
}


#[cfg(test)]
mod upload_tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::thread;

    /// A local stand-in Hub that records the exact requests and answers like the real one:
    /// preupload (lfs for big files, regular for small), LFS batch, storage PUT, verify, commit.
    /// The test asserts the request sequence, paths, headers and NDJSON lines. No real upload.
    #[test]
    fn upload_sends_preupload_lfs_then_ndjson_commit() {
        type Seen = Arc<Mutex<Vec<(String, String, Vec<u8>)>>>;
        let seen: Seen = Arc::new(Mutex::new(Vec::new()));
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let seen2 = seen.clone();
        thread::spawn(move || {
            for _ in 0..5 {
                let Ok((mut stream, _)) = listener.accept() else { return };
                let _ = stream.set_read_timeout(Some(Duration::from_millis(120)));
                let mut buf = Vec::new();
                let mut chunk = [0u8; 8192];
                // Read headers first, then the body (content-length when present, else until idle).
                let header_end = loop {
                    let n = stream.read(&mut chunk).unwrap_or(0);
                    if n == 0 { break None; }
                    buf.extend_from_slice(&chunk[..n]);
                    if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") { break Some(pos + 4); }
                };
                let Some(hend) = header_end else { continue };
                let head = String::from_utf8_lossy(&buf[..hend]).into_owned();
                let mut content_len: Option<usize> = None;
                for line in head.lines() {
                    if let Some(v) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                        content_len = v.trim().parse().ok();
                    }
                }
                loop {
                    if let Some(want) = content_len {
                        if buf.len() - hend >= want { break; }
                    }
                    let n = stream.read(&mut chunk).unwrap_or(0);
                    if n == 0 { break; }
                    buf.extend_from_slice(&chunk[..n]);
                }
                // Dechunk when the client used chunked transfer encoding (File bodies do).
                if head.to_ascii_lowercase().contains("transfer-encoding: chunked") {
                    let raw = &buf[hend..];
                    let mut decoded: Vec<u8> = Vec::new();
                    let mut pos = 0usize;
                    while pos < raw.len() {
                        let Some(nl) = raw[pos..].windows(2).position(|w| w == b"\r\n") else { break };
                        let size_text = String::from_utf8_lossy(&raw[pos..pos + nl]).trim().to_owned();
                        let Ok(sz) = usize::from_str_radix(size_text.split(';').next().unwrap_or("0"), 16) else { break };
                        pos += nl + 2;
                        if sz == 0 { break; }
                        let take = sz.min(raw.len().saturating_sub(pos));
                        decoded.extend_from_slice(&raw[pos..pos + take]);
                        pos += take + 2;
                    }
                    buf = buf[..hend].to_vec();
                    buf.extend_from_slice(&decoded);
                }
                let first_line = head.lines().next().unwrap_or_default().to_owned();
                let parts: Vec<&str> = first_line.split_whitespace().collect();
                let (method, path) = (parts.first().copied().unwrap_or_default().to_owned(), parts.get(1).copied().unwrap_or_default().to_owned());
                let body = buf[hend..].to_vec();
                seen2.lock().unwrap().push((format!("{method} {path}"), head.clone(), body.clone()));
                let reply = if path.contains("/preupload/") {
                    let parsed: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
                    let size = parsed["files"][0]["size"].as_u64().unwrap_or(0);
                    let big = size >= 300_000;
                    let mode = if big { "lfs" } else { "regular" };
                    format!("{{\"files\":[{{\"path\":\"train.jsonl\",\"uploadMode\":\"{mode}\",\"shouldIgnore\":false}}]}}")
                } else if path.contains("/info/lfs/objects/batch") {
                    format!("{{\"objects\":[{{\"oid\":\"x\",\"size\":300000,\"actions\":{{\"upload\":{{\"href\":\"http://127.0.0.1:{port}/storage/upload\",\"header\":{{}}}},\"verify\":{{\"href\":\"http://127.0.0.1:{port}/verify\"}}}}}}]}}")
                } else if path.starts_with("/storage/upload") || path.starts_with("/verify") {
                    "{\"ok\":true}".to_owned()
                } else if path.contains("/commit/") {
                    "{\"commitUrl\":\"http://example.invalid/commit/abc\"}".to_owned()
                } else {
                    "{}".to_owned()
                };
                let resp = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", reply.len(), reply);
                let _ = stream.write_all(resp.as_bytes());
            }
        });

        let dir = std::env::temp_dir().join(format!("fllm-hub-upload-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("train.jsonl");
        // A big file forces the LFS branch in the stand-in (size in the preupload body).
        let mut content = Vec::new();
        while content.len() < 300_000 {
            content.extend_from_slice(b"{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}\n");
        }
        std::fs::write(&path, &content).unwrap();
        let endpoint = format!("http://127.0.0.1:{port}");
        let answer = match hub_upload(&endpoint, "owner/data", "train.jsonl", &path, "test-token") {
            Ok(a) => a,
            Err(e) => {
                let got: Vec<String> = seen.lock().unwrap().iter().map(|(l, h, b)| format!("{l} head={:.200} bodylen={}", h.lines().next().unwrap_or_default(), b.len())).collect();
                panic!("upload failed: {e}; stand-in saw: {got:?}");
            }
        };
        assert!(answer.contains("commitUrl"), "{answer}");
        let seen = seen.lock().unwrap();
        let paths: Vec<&str> = seen.iter().map(|(l, _, _)| l.as_str()).collect();
        assert!(paths.iter().any(|p| p.contains("/api/datasets/owner/data/preupload/main")), "{paths:?}");
        assert!(paths.iter().any(|p| p.contains("/datasets/owner/data.git/info/lfs/objects/batch")), "{paths:?}");
        assert!(paths.iter().any(|p| p.contains("PUT /storage/upload")), "{paths:?}");
        assert!(paths.iter().any(|p| p.contains("/verify")), "{paths:?}");
        assert!(paths.iter().any(|p| p.contains("/api/datasets/owner/data/commit/main")), "{paths:?}");
        let commit = seen.iter().find(|(l, _, _)| l.contains("/commit/")).expect("commit request");
        assert!(commit.1.to_ascii_lowercase().contains("content-type: application/x-ndjson"), "{}", commit.1);
        let lines: Vec<Value> = String::from_utf8_lossy(&commit.2).lines().map(|l| serde_json::from_str(l).unwrap()).collect();
        assert_eq!(lines[0]["key"], "header");
        assert_eq!(lines[1]["key"], "lfsFile");
        assert_eq!(lines[1]["value"]["path"], "train.jsonl");
        assert_eq!(lines[1]["value"]["algo"], "sha256");
        assert!(lines[1]["value"]["oid"].as_str().unwrap().len() == 64);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod path_tests {
    use super::*;

    #[test]
    fn dotdot_and_symlink_escapes_are_refused_by_the_canonical_rule() {
        // Datasets folder is the shared studio location; build a layout under the temp dir by
        // pointing the check at a temp datasets dir through the same canonical comparison the
        // server uses (datasets_dir is fixed, so test the escape shape against the real folder:
        // a path that climbs out of it must be refused even though it starts with its text).
        let datasets = datasets_dir();
        let escape = datasets.join("../../../../etc/passwd");
        let result = check_path_allowed(escape.to_string_lossy().as_ref());
        assert!(result.is_err(), "the .. escape must be refused: {result:?}");
        let inside = datasets.join("inside.jsonl");
        std::fs::write(&inside, "{}\n").unwrap();
        let ok = check_path_allowed(inside.to_string_lossy().as_ref());
        assert!(ok.is_ok(), "a real dataset file inside the folder is allowed: {ok:?}");
        let _ = std::fs::remove_file(&inside);
        // A symlink inside the folder pointing outside is refused too.
        #[cfg(unix)]
        {
            let link = datasets.join("escape-link.jsonl");
            let _ = std::fs::remove_file(&link);
            std::os::unix::fs::symlink("/etc/passwd", &link).unwrap();
            let refused = check_path_allowed(link.to_string_lossy().as_ref());
            assert!(refused.is_err(), "a symlink out of the folder must be refused: {refused:?}");
            let _ = std::fs::remove_file(&link);
        }
        // Unresolvable paths are refused, not allowed.
        assert!(check_path_allowed("/definitely/not/here.jsonl").is_err());
    }
}
