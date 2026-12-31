//! `fllm-rs recipe` — run a data recipe from the command line.
//!
//! Subcommands: `check FILE`, `test FILE` (a few rows), `run FILE --out NAME.jsonl`,
//! `presets`. Generation uses a local server (`--url`, default http://127.0.0.1:8000) or a
//! configured provider? The CLI host talks to a running server's chat endpoint for the local
//! model and to the provider's OpenAI-compatible address for a `provider` block name that is a
//! URL instead of a configured id. Hub datasets are read through the public Hub API with the
//! saved token when present; nothing is uploaded by the CLI (upload is an explicit server action).

use serde_json::{json, Map, Value};
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::recipes::{self, Generator, Host};

pub fn run(args: &[String]) -> Result<i32, String> {
    let parsed = parse_args(args)?;
    let global_url = parsed.url.clone().unwrap_or_else(|| "http://127.0.0.1:8000".to_owned());
    match args.first().map(String::as_str) {
        Some("check") => {
            let file = parsed.file.clone().ok_or_else(|| "name the recipe file".to_owned())?;
            let recipe = read_recipe(&file)?;
            let report = recipes::check(&recipe);
            println!("{}", serde_json::to_string_pretty(&report.to_json()).map_err(|e| e.to_string())?);
            Ok(if report.ok { 0 } else { 1 })
        }
        Some("presets") => {
            for recipe in recipes::preset_recipes() {
                let name = recipe["name"].as_str().unwrap_or_default();
                println!("{name}");
            }
            Ok(0)
        }
        Some("test") => {
            let file = parsed.file.clone().ok_or_else(|| "name the recipe file".to_owned())?;
            let recipe = read_recipe(&file)?;
            let host = CliHost { base: global_url.clone(), local_model: parsed.model.clone() };
            let dir = PathBuf::from(".fllm-recipe-test");
            let mut opts = recipes::RunOptions { limit: Some(5), ..recipes::RunOptions::new() };
            let outcome = recipes::run(&recipe, &host, &dir, &mut opts)?;
            println!(
                "{}",
                json!({"rows": outcome.rows, "problems": outcome.problems, "counts": outcome.counts})
            );
            Ok(0)
        }
        Some("run") => {
            let file = parsed.file.clone().ok_or_else(|| "name the recipe file".to_owned())?;
            let recipe = read_recipe(&file)?;
            let out = parsed.out.clone().unwrap_or_else(|| "recipe-output.jsonl".to_owned());
            let final_path = PathBuf::from(&out);
            if final_path.exists() && !parsed.overwrite {
                return Err(format!("{} already exists; refusing to overwrite it (pass --overwrite to replace it)", final_path.display()));
            }
            let host = CliHost { base: global_url.clone(), local_model: parsed.model.clone() };
            let cancelled = install_ctrlc();
            let work_parent = final_path.parent().filter(|p| !p.as_os_str().is_empty()).map(|p| p.to_path_buf()).unwrap_or_else(|| PathBuf::from("."));
            let dir = work_parent.join(".fllm-recipe-run");
            let resume = parsed.resume && dir.exists();
            let printer = Arc::new(Mutex::new(ProgressPrinter::new(std::io::IsTerminal::is_terminal(&std::io::stderr()))));
            let reports = printer.clone();
            let mut opts = recipes::RunOptions {
                resume_dir: if resume { Some(dir.clone()) } else { None },
                cancelled: cancelled.clone(),
                on_progress: Box::new(move |p: &recipes::Progress| {
                    if let Ok(mut printer) = reports.lock() {
                        let _ = printer.report(p, std::time::Instant::now(), &mut std::io::stderr());
                    }
                }),
                ..recipes::RunOptions::new()
            };
            let outcome = recipes::run(&recipe, &host, &dir, &mut opts);
            if let Ok(mut printer) = printer.lock() {
                let _ = printer.finish(&mut std::io::stderr());
            }
            let outcome = outcome?;
            if outcome.cancelled {
                eprintln!("cancelled: no file was written under {out} (run again with --resume to continue from the cache in {})", dir.display());
                return Ok(130);
            }
            if outcome.rows == 0 {
                // Nothing is published for an empty run; the problems file stays in the
                // work folder (kept for --resume) and the error names that exact path.
                eprintln!("no rows were written ({} problems in {} kept for --resume)", outcome.problems, outcome.problems_path.display());
                return Err("the run wrote zero rows".to_owned());
            }
            // Publish first, then remove the work folder: the problems file moves beside
            // the output (NAME.problems.jsonl) DURING publish, so the path printed below
            // exists with exactly `outcome.problems` lines. Only when there are no
            // problems is no problems file published.
            let published_problems = recipes::publish(&outcome, &final_path)?;
            let _ = std::fs::remove_dir_all(&dir);
            match published_problems {
                Some(path) => println!("{} rows -> {} ({} problems in {})", outcome.rows, final_path.display(), outcome.problems, path.display()),
                None => println!("{} rows -> {}", outcome.rows, final_path.display()),
            }
            Ok(0)
        }
        Some(other) => Err(format!("unknown recipe command `{other}` (check, test, run, presets)")),
        None => {
            eprintln!("usage: fllm-rs recipe check FILE | test FILE [--url URL] [--model NAME] | run FILE --out NAME.jsonl [--overwrite] [--resume] [--url URL] [--model NAME] | presets");
            Ok(2)
        }
    }
}

fn install_ctrlc() -> std::sync::Arc<AtomicBool> {
    let cancelled = std::sync::Arc::new(AtomicBool::new(false));
    let flag = cancelled.clone();
    std::thread::spawn(move || {
        // A tiny dedicated runtime just for the signal: Ctrl-C (and SIGTERM on Unix) set the
        // flag instead of killing the process, so the run stops between rows with its cache
        // kept for --resume. `tokio::signal::ctrl_c()` exists on every platform; the unix
        // module does not, so SIGTERM is added only under cfg(unix).
        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build();
        if let Ok(rt) = rt {
            rt.block_on(async {
                #[cfg(unix)]
                {
                    let mut sigterm = match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
                        Ok(s) => s,
                        Err(_) => return,
                    };
                    tokio::select! {
                        _ = tokio::signal::ctrl_c() => {}
                        _ = sigterm.recv() => {}
                    }
                }
                #[cfg(not(unix))]
                {
                    let _ = tokio::signal::ctrl_c().await;
                }
                flag.store(true, std::sync::atomic::Ordering::Relaxed);
            });
        }
    });
    cancelled
}

/// One parser for every recipe subcommand (review point 3): returns the positional file (the
/// first non-option word after the subcommand, wherever it stands), the known options, and
/// rejects everything else by name. `--name value`, `--name=value`, and boolean flags
/// (`--overwrite`, `--resume`, which never consume the next word) are all supported in any
/// order, so `run --out y.jsonl r.json` reads `r.json`, not `y.jsonl`.
struct Parsed {
    file: Option<String>,
    url: Option<String>,
    model: Option<String>,
    out: Option<String>,
    overwrite: bool,
    resume: bool,
}

const KNOWN_FLAGS: [&str; 5] = ["--url", "--model", "--out", "--overwrite", "--resume"];

fn parse_args(args: &[String]) -> Result<Parsed, String> {
    let mut parsed = Parsed { file: None, url: None, model: None, out: None, overwrite: false, resume: false };
    let mut i = 1usize;
    while i < args.len() {
        let arg = &args[i];
        let (name, inline_value) = match arg.find('=') {
            Some(eq) if arg.starts_with("--") => (&arg[..eq], Some(arg[eq + 1..].to_owned())),
            _ => (arg.as_str(), None),
        };
        match name {
            "--url" | "--model" | "--out" => {
                let value = match inline_value {
                    Some(v) => v,
                    None => {
                        i += 1;
                        args.get(i).cloned().ok_or_else(|| format!("{name} needs a value"))?
                    }
                };
                match name {
                    "--url" => parsed.url = Some(value),
                    "--model" => parsed.model = Some(value),
                    _ => parsed.out = Some(value),
                }
            }
            "--overwrite" => parsed.overwrite = true,
            "--resume" => parsed.resume = true,
            _ if name.starts_with("--") => {
                return Err(format!("unknown option `{name}` (known: {})", KNOWN_FLAGS.join(", ")));
            }
            _ => {
                if parsed.file.is_none() {
                    parsed.file = Some(arg.clone());
                } else {
                    return Err(format!("unexpected extra argument `{arg}`"));
                }
            }
        }
        i += 1;
    }
    Ok(parsed)
}




fn read_recipe(file: &str) -> Result<Value, String> {
    let text = std::fs::read_to_string(file).map_err(|e| format!("cannot read {file}: {e}"))?;
    serde_json::from_str(&text).map_err(|e| format!("{file} is not valid JSON: {e}"))
}

struct CliHost {
    base: String,
    local_model: Option<String>,
}

impl Host for CliHost {
    fn read_file(&self, path: &str) -> Result<Vec<u8>, String> {
        std::fs::read(path).map_err(|e| format!("cannot read {path}: {e}"))
    }
    fn extract_text(&self, name: &str, bytes: &[u8]) -> Result<String, String> {
        // The CLI has no document extractor of its own: reuse the server text path by reading
        // text files directly and refusing binary formats with the reason.
        let ext = name.rsplit('.').next().unwrap_or("").to_ascii_lowercase();
        match ext.as_str() {
            "txt" | "md" | "markdown" | "html" | "htm" => Ok(String::from_utf8_lossy(bytes).into_owned()),
            "pdf" | "docx" | "xlsx" | "epub" => Err(format!(
                "the CLI reads {name} only through a running server; start the server and run the recipe there, or convert {name} to text first"
            )),
            _ => {
                if bytes.iter().take(8192).any(|&b| b == 0) {
                    Err(format!("{name} is not a text file and the CLI cannot extract it"))
                } else {
                    Ok(String::from_utf8_lossy(bytes).into_owned())
                }
            }
        }
    }
    fn fetch_text(&self, url: &str) -> Result<String, String> {
        // Through the server's fetch rules when a server base is configured; otherwise direct.
        let page_url = format!("{}/api/studio/web/fetch", self.base.trim_end_matches('/'));
        let client = http_client()?;
        let response = client
            .post(&page_url)
            .json(&json!({"url": url}))
            .send()
            .map_err(|e| format!("cannot reach {page_url}: {}", e.without_url()))?;
        if !response.status().is_success() {
            return Err(format!("the server refused to fetch {url} ({})", response.status()));
        }
        let value: Value = response.json().map_err(|e| e.to_string())?;
        value.get("text").and_then(Value::as_str).map(str::to_owned).ok_or_else(|| format!("the server returned no text for {url}"))
    }
    fn hub_files(&self, dataset: &str, revision: &str) -> Result<Vec<String>, String> {
        let url = format!("https://huggingface.co/api/datasets/{dataset}/tree/{revision}?recursive=true");
        let client = http_client()?;
        let mut request = client.get(&url);
        if let Some(token) = hub_token() {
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
    fn hub_file(&self, dataset: &str, revision: &str, file: &str) -> Result<Vec<u8>, String> {
        let url = format!("https://huggingface.co/datasets/{dataset}/resolve/{revision}/{file}");
        let client = http_client()?;
        let mut request = client.get(&url);
        if let Some(token) = hub_token() {
            request = request.bearer_auth(token);
        }
        let response = request.send().map_err(|e| format!("cannot reach the Hub: {}", e.without_url()))?;
        if !response.status().is_success() && !response.status().is_redirection() {
            return Err(format!("the Hub answered {} for {dataset}/{file}", response.status()));
        }
        response.bytes().map(|b| b.to_vec()).map_err(|e| e.to_string())
    }
    fn generator(&self, block: &Value) -> Result<std::sync::Arc<dyn Generator>, String> {
        let provider = block.get("provider").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty());
        if let Some(p) = provider {
            // A provider block in a CLI run names a base URL (the server resolves configured ids).
            return Ok(std::sync::Arc::new(UrlGenerator { base: p.to_owned(), block: block.clone(), model: None }));
        }
        let model = block
            .get("model")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .or_else(|| self.local_model.clone());
        Ok(std::sync::Arc::new(ServerGenerator { base: self.base.clone(), model, block: block.clone() }))
    }
    fn token_count(&self, _text: &str) -> Option<usize> {
        None
    }
}

fn http_client() -> Result<reqwest::blocking::Client, String> {
    reqwest::blocking::Client::builder()
        .connect_timeout(Duration::from_secs(20))
        .timeout(Duration::from_secs(600))
        .user_agent("fllm-recipe/0.1")
        .build()
        .map_err(|e| e.to_string())
}

fn hub_token() -> Option<String> {
    std::env::var("HF_TOKEN")
        .ok()
        .or_else(|| std::env::var("HUGGING_FACE_HUB_TOKEN").ok())
        .or_else(|| std::fs::read_to_string(crate::hub::hub_home_pub().join("token")).ok())
        .map(|t| t.trim().to_owned())
        .filter(|t| !t.is_empty())
}


type MakeBody = dyn Fn(&Map<String, Value>) -> (String, Value, Option<String>) + Send + Sync;

/// One streaming refill implementation for the CLI HTTP hosts: prompts are pulled as slots
/// free, each request runs on its own thread, on_row fires per finished row.
fn http_stream(
    make_body: &MakeBody,
    concurrency: usize,
    cancelled: &std::sync::Arc<std::sync::atomic::AtomicBool>,
    next_prompt: &mut dyn FnMut() -> Option<(u64, Map<String, Value>)>,
    on_row: &mut dyn FnMut(u64, Result<String, String>),
) {
    // Refill loop that honours the "None means try again after the next finish" contract:
    // when the prompt source holds rows back (its reorder buffer is full), this loop stops
    // filling, waits for one finish, and asks again, instead of treating None as the end.
    // A prompt pulled when no slot can take it is parked in `parked` and used first at the
    // next refill, so no handed-out row is ever dropped.
    use std::sync::mpsc;
    let (tx, rx) = mpsc::channel::<(u64, Result<String, String>)>();
    let mut outstanding: usize = 0;
    let mut handles: Vec<std::thread::JoinHandle<()>> = Vec::new();
    let mut parked: Option<(u64, Map<String, Value>)> = None;
    loop {
        while outstanding < concurrency && !cancelled.load(std::sync::atomic::Ordering::Relaxed) {
            let next = match parked.take() {
                Some(p) => Some(p),
                None => next_prompt(),
            };
            let Some((index, row)) = next else {
                break;
            };
            if outstanding >= concurrency {
                parked = Some((index, row));
                break;
            }
            let (url, body, key) = make_body(&row);
            let tx2 = tx.clone();
            handles.push(std::thread::spawn(move || {
                let _ = tx2.send((index, chat_once(&url, body, key.as_deref())));
            }));
            outstanding += 1;
        }
        if outstanding == 0 {
            break;
        }
        match rx.recv() {
            Ok((index, reply)) => {
                outstanding -= 1;
                on_row(index, reply);
                if cancelled.load(std::sync::atomic::Ordering::Relaxed) {
                    drop(tx);
                    for h in handles {
                        let _ = h.join();
                    }
                    if let Some((index, _)) = parked.take() {
                        on_row(index, Err("cancelled".to_owned()));
                    }
                    while let Some((index, _)) = next_prompt() {
                        on_row(index, Err("cancelled".to_owned()));
                    }
                    return;
                }
            }
            Err(_) => break,
        }
    }
    for h in handles {
        let _ = h.join();
    }
    if let Some((index, _)) = parked.take() {
        on_row(index, Err("cancelled".to_owned()));
    }
}
struct ServerGenerator {
    base: String,
    model: Option<String>,
    block: Value,
}

impl Generator for ServerGenerator {
    fn generate_stream(
        &self,
        next_prompt: &mut dyn FnMut() -> Option<(u64, Map<String, Value>)>,
        concurrency: usize,
        cancelled: &std::sync::Arc<std::sync::atomic::AtomicBool>,
        on_row: &mut dyn FnMut(u64, Result<String, String>),
    ) {
        let system = self.block.get("system").and_then(Value::as_str).unwrap_or_default().to_owned();
        let max_tokens = self.block.get("max_tokens").and_then(Value::as_u64).unwrap_or(1024).clamp(1, 8192);
        let temperature = self.block.get("temperature").and_then(Value::as_f64).unwrap_or(0.0);
        let base = self.base.clone();
        let model = self.model.clone();
        let schema = self.block.get("schema").cloned();
        let structured = self.block.get("mode").and_then(Value::as_str) == Some("structured");
        let make_body = move |row: &Map<String, Value>| -> (String, Value, Option<String>) {
            let prompt = row.get("prompt").and_then(Value::as_str).unwrap_or_default().to_owned();
            let seed = row.get("seed").and_then(Value::as_u64);
            let mut body = json!({
                "messages": [
                    {"role": "system", "content": system.as_str()},
                    {"role": "user", "content": prompt.as_str()},
                ],
                "stream": false,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "priority": 1000,
            });
            if let Some(model) = &model {
                body["model"] = json!(model);
            }
            if let Some(seed) = seed {
                body["seed"] = json!(seed);
                body["cache_salt"] = json!(format!("recipe-{seed}"));
            }
            if structured {
                if let Some(schema) = &schema {
                    body["response_format"] = json!({"type": "json_schema", "json_schema": {"name": "recipe_fields", "schema": schema, "strict": true}});
                }
            }
            (format!("{}/v1/chat/completions", base.trim_end_matches('/')), body, None)
        };
        http_stream(&make_body, concurrency, cancelled, next_prompt, on_row);
    }
}

struct UrlGenerator {
    base: String,
    block: Value,
    model: Option<String>,
}

impl Generator for UrlGenerator {
    fn generate_stream(
        &self,
        next_prompt: &mut dyn FnMut() -> Option<(u64, Map<String, Value>)>,
        concurrency: usize,
        cancelled: &std::sync::Arc<std::sync::atomic::AtomicBool>,
        on_row: &mut dyn FnMut(u64, Result<String, String>),
    ) {
        let model = self
            .block
            .get("model")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .or_else(|| self.model.clone());
        let system = self.block.get("system").and_then(Value::as_str).unwrap_or_default().to_owned();
        let max_tokens = self.block.get("max_tokens").and_then(Value::as_u64).unwrap_or(1024).clamp(1, 8192);
        let temperature = self.block.get("temperature").and_then(Value::as_f64).unwrap_or(0.0);
        let base = self.base.clone();
        let key = std::env::var(format!("{}_API_KEY", env_key(&self.base))).ok().filter(|s| !s.is_empty());
        let make_body = move |row: &Map<String, Value>| -> (String, Value, Option<String>) {
            let prompt = row.get("prompt").and_then(Value::as_str).unwrap_or_default().to_owned();
            let seed = row.get("seed").and_then(Value::as_u64);
            let mut body = json!({
                "messages": [
                    {"role": "system", "content": system.as_str()},
                    {"role": "user", "content": prompt.as_str()},
                ],
                "stream": false,
                "max_tokens": max_tokens,
                "temperature": temperature,
            });
            if let Some(model) = &model {
                body["model"] = json!(model);
            }
            if let Some(seed) = seed {
                body["seed"] = json!(seed);
                body["cache_salt"] = json!(format!("recipe-{seed}"));
            }
            (format!("{}/chat/completions", base.trim_end_matches('/')), body, key.clone())
        };
        http_stream(&make_body, concurrency, cancelled, next_prompt, on_row);
    }
}

fn env_key(base: &str) -> String {
    base.chars()
        .map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_uppercase() } else { '_' })
        .collect()
}

fn chat_once(url: &str, body: Value, key: Option<&str>) -> Result<String, String> {
    let client = http_client()?;
    let mut request = client.post(url).json(&body);
    if let Some(key) = key {
        request = request.bearer_auth(key);
    }
    let response = request.send().map_err(|e| format!("cannot reach {url}: {}", e.without_url()))?;
    if !response.status().is_success() {
        return Err(format!("{url} answered {}", response.status()));
    }
    let value: Value = response.json().map_err(|e| e.to_string())?;
    let text = value["choices"][0]["message"]["content"].as_str().unwrap_or_default().to_owned();
    if text.trim().is_empty() {
        Err("the model answer was empty".to_owned())
    } else {
        Ok(text)
    }
}



#[cfg(test)]
mod parse_tests {
    use super::*;

    fn args(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn every_order_picks_the_recipe_file() {
        // Review point 3: `run --out y.jsonl r.json` reads r.json, never y.jsonl.
        let p = parse_args(&args(&["run", "--out", "y.jsonl", "r.json"])).unwrap();
        assert_eq!(p.file.as_deref(), Some("r.json"));
        assert_eq!(p.out.as_deref(), Some("y.jsonl"));
        let p = parse_args(&args(&["run", "r.json", "--out", "y.jsonl"])).unwrap();
        assert_eq!(p.file.as_deref(), Some("r.json"));
        let p = parse_args(&args(&["run", "--resume", "--out=y.jsonl", "--overwrite", "r.json"])).unwrap();
        assert_eq!(p.file.as_deref(), Some("r.json"));
        assert!(p.resume && p.overwrite);
        let p = parse_args(&args(&["run", "--out", "y.jsonl", "--resume", "r.json"])).unwrap();
        assert_eq!(p.file.as_deref(), Some("r.json"));
        assert!(parse_args(&args(&["run", "--outptu", "x.jsonl", "r.json"])).is_err());
        assert!(parse_args(&args(&["run", "--resume", "--outptu", "x"])).is_err());
        assert!(parse_args(&args(&["run", "a.json", "b.json"])).is_err());
        assert!(parse_args(&args(&["run", "--out"])).is_err());
    }
}

/// Prints the progress of a run. A terminal gets one line per block that changes in place; a file or a pipe
/// gets a line when a block starts, one every two seconds, and always the final numbers of each block.
struct ProgressPrinter {
    terminal: bool,
    /// The newest report, and whether it is on the screen already.
    last: Option<(recipes::Progress, bool)>,
    printed_at: Option<std::time::Instant>,
}

impl ProgressPrinter {
    const EVERY: std::time::Duration = std::time::Duration::from_secs(2);

    fn new(terminal: bool) -> Self {
        Self { terminal, last: None, printed_at: None }
    }

    fn report(&mut self, p: &recipes::Progress, now: std::time::Instant, out: &mut dyn std::io::Write) -> std::io::Result<()> {
        let new_block = self.last.as_ref().is_none_or(|(last, _)| last.block != p.block);
        if new_block {
            self.finish(out)?;
        }
        let show = self.terminal || new_block || self.printed_at.is_none_or(|at| now.duration_since(at) >= Self::EVERY);
        if show {
            self.print(p, out)?;
            self.printed_at = Some(now);
        }
        self.last = Some((p.clone(), show));
        Ok(())
    }

    /// Ends the line of the current block with its final numbers.
    fn finish(&mut self, out: &mut dyn std::io::Write) -> std::io::Result<()> {
        if let Some((last, shown)) = self.last.take() {
            if !shown {
                self.print(&last, out)?;
            }
            if self.terminal {
                writeln!(out)?;
            }
        }
        out.flush()
    }

    fn print(&self, p: &recipes::Progress, out: &mut dyn std::io::Write) -> std::io::Result<()> {
        let total = p.total.map_or_else(|| "?".to_owned(), |t| t.to_string());
        let line = format!("{} {}: {} of {total} done, {} kept, {} problems", p.block, p.kind, p.done, p.kept, p.problems);
        if self.terminal {
            write!(out, "\r{line}   ")?;
        } else {
            writeln!(out, "{line}")?;
        }
        out.flush()
    }
}

#[cfg(test)]
mod progress_tests {
    use super::*;

    fn at(block: &str, done: u64) -> recipes::Progress {
        recipes::Progress { block: block.to_owned(), kind: "generate".to_owned(), done, total: Some(200), kept: done, problems: 0 }
    }

    #[test]
    fn a_pipe_gets_the_first_the_timed_and_the_final_line_of_each_block() {
        let start = std::time::Instant::now();
        let ms = std::time::Duration::from_millis;
        let mut out = Vec::new();
        let mut printer = ProgressPrinter::new(false);
        for (block, done, after) in [("a", 1, 0), ("a", 50, 500), ("a", 90, 2100), ("a", 200, 2600), ("b", 7, 2700)] {
            printer.report(&at(block, done), start + ms(after), &mut out).unwrap();
        }
        printer.finish(&mut out).unwrap();
        let text = String::from_utf8(out).unwrap();
        let seen: Vec<&str> = text.lines().map(|l| l.split(" of ").next().unwrap()).collect();
        assert_eq!(seen, ["a generate: 1", "a generate: 90", "a generate: 200", "b generate: 7"]);
    }

    #[test]
    fn a_terminal_keeps_one_line_per_block() {
        let now = std::time::Instant::now();
        let mut out = Vec::new();
        let mut printer = ProgressPrinter::new(true);
        for (block, done) in [("a", 1), ("a", 200), ("b", 7)] {
            printer.report(&at(block, done), now, &mut out).unwrap();
        }
        printer.finish(&mut out).unwrap();
        let text = String::from_utf8(out).unwrap();
        assert_eq!(text.matches('\n').count(), 2, "{text:?}");
        assert_eq!(text.matches('\r').count(), 3, "{text:?}");
    }
}
