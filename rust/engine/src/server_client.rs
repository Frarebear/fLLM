//! A small blocking HTTP client for talking to a running fLLM server from the command line
//! tools that stay (the engine tools of the MCP bridge and the diagnostics bundle). It moved
//! here from the coding agent's CLI module when the agent went; the requests, limits and error
//! words are unchanged.

use serde_json::Value;
use std::time::Duration;

pub(crate) fn clip(text: &str, max: usize) -> String {
    if text.chars().count() <= max {
        return text.to_owned();
    }
    let head: String = text.chars().take(max * 2 / 3).collect();
    let tail: String = text.chars().rev().take(max / 3).collect::<Vec<_>>().into_iter().rev().collect();
    format!("{head}\n[... {} characters cut ...]\n{tail}", text.chars().count() - head.chars().count() - tail.chars().count())
}

pub(crate) struct HttpBackend {
    client: reqwest::blocking::Client,
    base: String,
    key: Option<String>,
}

impl HttpBackend {
    /// The API key of this connection, for a child process that talks to the same server
    /// (the benchmark tool); never written anywhere else.
    pub(crate) fn api_key(&self) -> Option<&str> {
        self.key.as_deref()
    }

    pub(crate) fn new(url: &str, key: Option<String>) -> Result<Self, String> {
        let base = url.trim_end_matches('/').trim_end_matches("/v1").to_owned();
        if !(base.starts_with("http://") || base.starts_with("https://")) {
            return Err("--url must begin with http:// or https://".into());
        }
        let client = reqwest::blocking::Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .timeout(Duration::from_secs(3600))
            .user_agent("fllm-agent-cli/0.1")
            .build()
            .map_err(|e| format!("cannot initialize HTTP client: {e}"))?;
        Ok(Self { client, base, key })
    }

    /// One request with an optional JSON body (the engine tools' POSTs go here).
    pub(crate) fn call(&self, method: reqwest::Method, path: &str, body: Option<&Value>) -> Result<Value, String> {
        self.call_within(method, path, body, None)
    }

    /// Like `call`, with its own time limit (the reflective steps must not hold a run up for long).
    fn call_within(&self, method: reqwest::Method, path: &str, body: Option<&Value>, limit: Option<Duration>) -> Result<Value, String> {
        let mut request = self.client.request(method, format!("{}{path}", self.base));
        if let Some(limit) = limit {
            request = request.timeout(limit);
        }
        if let Some(key) = &self.key {
            request = request.bearer_auth(key);
        }
        if let Some(body) = body {
            request = request.json(body);
        }
        let response = request.send().map_err(|e| format!("cannot reach the server at {}: {e}", self.base))?;
        let status = response.status();
        let text = response.text().map_err(|e| e.to_string())?;
        let parsed = serde_json::from_str::<Value>(&text).unwrap_or(Value::Null);
        if !status.is_success() {
            let message = parsed["error"]["message"].as_str().map_or_else(|| clip(&text, 300), str::to_owned);
            return Err(format!("{path}: HTTP {status}: {message}"));
        }
        Ok(parsed)
    }

    pub(crate) fn get_json(&self, path: &str) -> Result<Value, String> {
        self.call(reqwest::Method::GET, path, None)
    }

    /// The served model's id and its context length (`max_model_len`), when the server tells it.
    pub(crate) fn model_info(&self) -> Result<(String, Option<u64>), String> {
        let models = self.call(reqwest::Method::GET, "/v1/models", None)?;
        let first = &models["data"][0];
        let id = first["id"].as_str().map(str::to_owned).ok_or_else(|| "the server lists no model; load one first".to_owned())?;
        Ok((id, first["max_model_len"].as_u64()))
    }

}
