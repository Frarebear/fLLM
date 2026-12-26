//! End-to-end tests of `POST /v1/audio/speech` against the built binary
//! with a tiny Qwen3-TTS checkpoint assembled in-test (seeded weights from
//! the committed fixture description, the tiny codec fixture from
//! `fllm-audio`). Covers the speech-only server's security wiring (API
//! key, bind rule), file integrity (one container per body, decoded with
//! an independent decoder), streaming formats, long-input splitting,
//! disconnect cancellation, and error reporting.
//!
//! These tests spawn the real binary with a loaded model, so they run
//! through the run slot like every loaded-model run: `cargo test -- --ignored`.

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

fn bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_fllm-rs"))
}

fn manifest_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

/// The documented shared RNG stream (SplitMix64 + Box-Muller with spare),
/// identical in `scripts/make_tiny_tts.py` and the in-crate parity tests.
struct FillRng {
    state: u64,
    spare: Option<f64>,
}
impl FillRng {
    fn new(seed: u64) -> Self {
        Self { state: seed, spare: None }
    }
    fn next_u64(&mut self) -> u64 {
        let mut z = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        self.state = z;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 40) as f64 / (1u64 << 24) as f64
    }
    fn next_normal(&mut self) -> f64 {
        if let Some(v) = self.spare.take() {
            return v;
        }
        let u1 = self.next_f64().max(1e-12);
        let u2 = self.next_f64();
        let r = (-2.0f64 * u1.ln()).sqrt();
        let t = 2.0 * std::f64::consts::PI * u2;
        self.spare = Some(r * t.sin());
        r * t.cos()
    }
}

/// Writes a tiny Qwen3-TTS checkpoint directory: fixture config and
/// tokenizer, talker/predictor weights regenerated from the fixture seed,
/// and the tiny `fllm-audio` codec fixture as `speech_tokenizer/`.
fn tiny_checkpoint() -> PathBuf {
    let fixture = manifest_dir().join("tests/fixtures_tiny_tts");
    let dir = std::env::temp_dir().join(format!("fllm-tts-e2e-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("speech_tokenizer")).unwrap();
    for f in ["config.json", "generation_config.json", "tokenizer.json"] {
        std::fs::copy(fixture.join(f), dir.join(f)).unwrap();
    }
    let golden: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(fixture.join("golden.json")).unwrap()).unwrap();
    let shapes: BTreeMap<String, Vec<usize>> = golden["shapes"]
        .as_object()
        .map(|o| o.iter().map(|(k, v)| (k.clone(), v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect())).collect())
        .unwrap_or_default();
    let stds: BTreeMap<String, f64> = golden["stds"]
        .as_object()
        .map(|o| o.iter().map(|(k, v)| (k.clone(), v.as_f64().unwrap_or(0.02))).collect())
        .unwrap_or_default();
    let consts: BTreeMap<String, f64> = golden["consts"]
        .as_object()
        .map(|o| o.iter().map(|(k, v)| (k.clone(), v.as_f64().unwrap_or(0.0))).collect())
        .unwrap_or_default();
    let mut rng = FillRng::new(golden["seed"].as_u64().unwrap_or(1234));
    let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    for (name, shape) in &shapes {
        let n: usize = shape.iter().product();
        if let Some(&c) = consts.get(name) {
            tensors.push((name.clone(), shape.clone(), vec![c as f32; n]));
            continue;
        }
        let mut std = stds.get(name).copied().unwrap_or(0.02) as f32;
        if std.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) || !std.is_finite() || std > 1e6 {
            std = 0.02;
        }
        let vals: Vec<f32> = (0..n).map(|_| (rng.next_normal() * std as f64) as f32).collect();
        tensors.push((name.clone(), shape.clone(), vals));
    }
    fllm_audio::codec::safetensors::Safetensors::write_f32_file(dir.join("model.safetensors").to_str().unwrap(), &tensors).unwrap();
    // Tiny codec (four quantizers; the decoder reads the first four
    // codebooks of each frame and clamps the rest away).
    let codec_fixture = manifest_dir().join("../audio/tests/fixtures/tiny.safetensors");
    std::fs::copy(&codec_fixture, dir.join("speech_tokenizer/model.safetensors")).unwrap();
    let st_config = serde_json::json!({
        "decoder_config": {
            "codebook_dim": 16, "vector_quantization_hidden_dimension": 16, "codebook_size": 32,
            "num_quantizers": 4, "num_semantic_quantizers": 1, "latent_dim": 32, "hidden_size": 16,
            "intermediate_size": 24, "num_hidden_layers": 2, "num_attention_heads": 2,
            "num_key_value_heads": 2, "head_dim": 8, "sliding_window": 5, "decoder_dim": 64,
            "upsample_rates": [2, 3], "upsampling_ratios": [2], "rms_norm_eps": 1e-5
        },
        "encoder_config": {
            "num_filters": 8, "hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 2,
            "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 8, "sliding_window": 9,
            "upsampling_ratios": [2, 3], "codebook_dim": 8, "num_quantizers": 4
        }
    });
    std::fs::write(dir.join("speech_tokenizer/config.json"), st_config.to_string()).unwrap();
    dir
}

struct Server {
    child: Child,
    port: u16,
}

impl Server {
    fn start(model_dir: &Path, extra: &[&str], envs: &[(&str, &str)]) -> Server {
        let port = free_port();
        let mut cmd = Command::new(bin());
        cmd.args(["serve", "--model", model_dir.to_str().unwrap(), "--host", "127.0.0.1", "--port", &port.to_string(), "--threads", "2", "--tts-quant", "f32"]) // fixture weights are FP32-generated; pin the fixture precision
            .args(extra)
            .envs(envs.iter().copied())
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        #[allow(clippy::zombie_processes)]
        let child = cmd.spawn().unwrap();
        let deadline = Instant::now() + Duration::from_secs(60);
        loop {
            if TcpStream::connect(("127.0.0.1", port)).is_ok() {
                let _ = TcpStream::connect(("127.0.0.1", port));
                return Server { child, port };
            }
            assert!(Instant::now() < deadline, "server did not start");
            std::thread::sleep(Duration::from_millis(100));
        }
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port()
}

struct Reply {
    status: u16,
    body: Vec<u8>,
}

fn http(port: u16, method: &str, path: &str, body: Option<&serde_json::Value>, key: Option<&str>) -> Reply {
    let payload = body.map(|b| b.to_string()).unwrap_or_default();
    let mut req = format!("{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {}\r\nConnection: close\r\n", payload.len());
    if let Some(k) = key {
        req.push_str(&format!("Authorization: Bearer {k}\r\n"));
    }
    if body.is_some() {
        req.push_str("Content-Type: application/json\r\n");
    }
    req.push_str("\r\n");
    req.push_str(&payload);
    let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
    stream.set_read_timeout(Some(Duration::from_secs(180))).unwrap();
    stream.write_all(req.as_bytes()).unwrap();
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).unwrap_or(0);
    parse_reply(&raw)
}

fn parse_reply(raw: &[u8]) -> Reply {
    let text = String::from_utf8_lossy(raw);
    let status: u16 = text.split_whitespace().nth(1).and_then(|s| s.parse().ok()).unwrap_or(0);
    let (head, body) = match text.find("\r\n\r\n") {
        Some(i) => (&text[..i], &raw[i + 4..]),
        None => ("", raw),
    };
    // Chunked transfer decoding (streamed bodies).
    let body = if head.to_lowercase().contains("transfer-encoding: chunked") {
        decode_chunks(body)
    } else if let Some(cl) = head.lines().find_map(|l| {
        let l = l.to_lowercase();
        l.starts_with("content-length:").then(|| l["content-length:".len()..].trim().parse::<usize>().ok()).flatten()
    }) {
        body[..cl.min(body.len())].to_vec()
    } else {
        body.to_vec()
    };
    Reply { status, body }
}

fn decode_chunks(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while let Some(end) = find(data, pos, b"\r\n") {
        let size_str = String::from_utf8_lossy(&data[pos..end]);
        let Ok(size) = usize::from_str_radix(size_str.trim(), 16) else { break };
        if size == 0 {
            break;
        }
        let start = end + 2;
        out.extend_from_slice(&data[start..(start + size).min(data.len())]);
        pos = start + size + 2;
        if pos > data.len() {
            break;
        }
    }
    out
}

fn find(data: &[u8], from: usize, needle: &[u8]) -> Option<usize> {
    data[from..].windows(needle.len()).position(|w| w == needle).map(|p| p + from)
}

/// Decodes a WAV body with the Python `wave` module (an independent
/// decoder) and returns the sample count. Frames are read in a loop:
/// `getnframes()` reports the 0xFFFFFFFF stream header value instead of
/// the true count for an unknown-length stream.
fn wav_sample_count(bytes: &[u8]) -> usize {
    let script = "import sys,wave,io\nd=sys.stdin.buffer.read()\nw=wave.open(io.BytesIO(d))\nn=0\nwhile True:\n    raw=w.readframes(100000)\n    if not raw: break\n    n+=len(raw)//2\nprint(n)\n";
    let mut child = Command::new("python3")
        .args(["-c", script])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("python3");
    child.stdin.as_mut().unwrap().write_all(bytes).unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success(), "python wave failed: {}", String::from_utf8_lossy(&out.stderr));
    String::from_utf8_lossy(&out.stdout).trim().parse().unwrap()
}

fn speech_body(extra: serde_json::Value) -> serde_json::Value {
    let mut b = serde_json::json!({
        "input": "Hallo, dies ist ein Test.",
        "voice": "serena",
        "response_format": "wav",
        "temperature": 0,
        "seed": 7
    });
    if let serde_json::Value::Object(m) = &mut b {
        if let serde_json::Value::Object(e) = extra {
            m.extend(e);
        }
    }
    b
}

#[test]
#[ignore = "needs a loaded model: run through the run slot with --ignored"]
fn speech_endpoint_covers_security_files_and_streaming() {
    let dir = tiny_checkpoint();
    let server = Server::start(&dir, &["--api-key", "testkey", "--quant", "bf16"], &[("FLLM_TTS_CONCURRENCY", "1")]);
    let port = server.port;
    let key = Some("testkey");

    // Health is public; speech needs the key.
    let h = http(port, "GET", "/health", None, None);
    assert_eq!(h.status, 200, "health");
    let no_key = http(port, "POST", "/v1/audio/speech", Some(&speech_body(serde_json::json!({}))), None);
    assert_eq!(no_key.status, 401, "no key must be 401: {}", String::from_utf8_lossy(&no_key.body));
    let bad_key = http(port, "POST", "/v1/audio/speech", Some(&speech_body(serde_json::json!({}))), Some("wrong"));
    assert_eq!(bad_key.status, 401, "wrong key must be 401");

    // Buffered WAV: one RIFF header, decodes fully.
    let wav = http(port, "POST", "/v1/audio/speech", Some(&speech_body(serde_json::json!({}))), key);
    assert_eq!(wav.status, 200, "wav: {}", String::from_utf8_lossy(&wav.body));
    assert_eq!(wav.body.windows(4).filter(|w| *w == b"RIFF").count(), 1, "one RIFF header");
    let wav_frames = wav_sample_count(&wav.body);
    assert!(wav_frames > 0, "wav has samples");

    // PCM of the same request: same sample count (same seed).
    let pcm = http(port, "POST", "/v1/audio/speech", Some(&speech_body(serde_json::json!({"response_format": "pcm"}))), key);
    assert_eq!(pcm.status, 200);
    assert_eq!(pcm.body.len() / 2, wav_frames, "pcm samples match wav");

    // Streamed WAV: one RIFF header, same sample count.
    let streamed = http(port, "POST", "/v1/audio/speech", Some(&speech_body(serde_json::json!({"stream_format": "audio"}))), key);
    assert_eq!(streamed.status, 200, "streamed: {}", String::from_utf8_lossy(&streamed.body));
    assert_eq!(streamed.body.windows(4).filter(|w| *w == b"RIFF").count(), 1, "one RIFF header in stream");
    assert_eq!(wav_sample_count(&streamed.body), wav_frames, "streamed samples match buffered");

    // SSE: begin, deltas tile one container, done, [DONE].
    let sse = http(port, "POST", "/v1/audio/speech", Some(&speech_body(serde_json::json!({"stream_format": "sse"}))), key);
    assert_eq!(sse.status, 200);
    let text = String::from_utf8_lossy(&sse.body);
    assert!(text.contains("speech.begin"), "sse begin event");
    assert!(text.contains("[DONE]"), "sse terminator");
    let mut joined = Vec::new();
    for line in text.lines() {
        if let Some(data) = line.strip_prefix("data: ") {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(data) {
                if v.get("type").and_then(|t| t.as_str()) == Some("audio.delta") {
                    use base64::{engine::general_purpose::STANDARD as B64, Engine as _};
                    joined.extend(B64.decode(v["audio"].as_str().unwrap()).unwrap());
                }
            }
        }
    }
    assert_eq!(joined.windows(4).filter(|w| *w == b"RIFF").count(), 1, "sse deltas are one container");
    assert_eq!(wav_sample_count(&joined), wav_frames, "sse samples match buffered");

    // FLAC buffered and streamed: one fLaC header each.
    for extra in [serde_json::json!({"response_format": "flac"}), serde_json::json!({"response_format": "flac", "stream_format": "audio"})] {
        let r = http(port, "POST", "/v1/audio/speech", Some(&speech_body(extra)), key);
        assert_eq!(r.status, 200, "flac: {}", String::from_utf8_lossy(&r.body));
        assert_eq!(r.body.windows(4).filter(|w| *w == b"fLaC").count(), 1, "one fLaC header");
    }

    // Voice handling: alloy works (first preset), unknown is a 400.
    let alloy = http(port, "POST", "/v1/audio/speech", Some(&speech_body(serde_json::json!({"voice": "alloy"}))), key);
    assert_eq!(alloy.status, 200, "alloy: {}", String::from_utf8_lossy(&alloy.body));
    let bogus = http(port, "POST", "/v1/audio/speech", Some(&speech_body(serde_json::json!({"voice": "no-such-voice"}))), key);
    assert_eq!(bogus.status, 400, "unknown voice must be 400");

    // Errors: mp3, overlong input, cloning without the switch.
    let mp3 = http(port, "POST", "/v1/audio/speech", Some(&speech_body(serde_json::json!({"response_format": "mp3"}))), key);
    assert_eq!(mp3.status, 400);
    let long = "Hallo. ".repeat(3000);
    let too_long = http(port, "POST", "/v1/audio/speech", Some(&speech_body(serde_json::json!({"input": long.clone()}))), key);
    assert_eq!(too_long.status, 400, "over the cap must be 400");
    let clone = http(port, "POST", "/v1/audio/speech", Some(&speech_body(serde_json::json!({"reference_audio": "AAAA", "consent": true}))), key);
    assert_eq!(clone.status, 403, "cloning without the switch must be 403");

    // Long but allowed input (5000 chars) is split and spoken completely.
    let five_k = "Hallo, dies ist ein langer Satz zum Vorlesen. ".repeat(105);
    assert!(five_k.chars().count() > 4500 && five_k.chars().count() <= 5000);
    let r = http(port, "POST", "/v1/audio/speech", Some(&speech_body(serde_json::json!({"input": five_k}))), key);
    assert_eq!(r.status, 200, "5000 chars: {}", String::from_utf8_lossy(&r.body));
    assert!(wav_sample_count(&r.body) > wav_frames * 5, "long input speaks more samples: {} vs short {}", wav_sample_count(&r.body), wav_frames);

    // Speed: duration follows the factor.
    let fast = http(port, "POST", "/v1/audio/speech", Some(&speech_body(serde_json::json!({"speed": 2.0}))), key);
    assert_eq!(fast.status, 200);
    let fast_n = wav_sample_count(&fast.body);
    assert!((fast_n as f64 / wav_frames as f64 - 0.5).abs() < 0.15, "speed 2 frames {fast_n} vs {wav_frames}");

    // Disconnect frees the permit (concurrency 1): start a long SSE job,
    // read the first bytes, hang up, then a normal request must succeed.
    let long_text = "Dies ist ein sehr langer Satz, der genug Arbeit macht. ".repeat(300);
    let payload = speech_body(serde_json::json!({"input": long_text, "stream_format": "sse", "max_frames": 30000})).to_string();
    let req = format!(
        "POST /v1/audio/speech HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {}\r\nConnection: close\r\nAuthorization: Bearer testkey\r\nContent-Type: application/json\r\n\r\n{}",
        payload.len(),
        payload
    );
    let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
    stream.write_all(req.as_bytes()).unwrap();
    let mut buf = [0u8; 4096];
    let _ = stream.read(&mut buf);
    drop(stream);
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let r = http(port, "POST", "/v1/audio/speech", Some(&speech_body(serde_json::json!({}))), key);
        if r.status == 200 {
            break;
        }
        assert!(Instant::now() < deadline, "permit never freed after disconnect (last status {})", r.status);
        std::thread::sleep(Duration::from_millis(200));
    }
}

#[test]
#[ignore = "needs a loaded model: run through the run slot with --ignored"]
fn speech_only_refuses_public_bind_without_a_key() {
    let dir = tiny_checkpoint();
    let port = free_port();
    let mut cmd = Command::new(bin());
    cmd.args(["serve", "--model", dir.to_str().unwrap(), "--host", "0.0.0.0", "--port", &port.to_string(), "--threads", "2"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    let mut child = cmd.spawn().unwrap();
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        match child.try_wait().unwrap() {
            Some(status) => {
                assert!(!status.success(), "public bind without a key must refuse to start");
                return;
            }
            None => assert!(Instant::now() < deadline, "server neither exited nor refused"),
        }
        std::thread::sleep(Duration::from_millis(200));
    }
}

#[test]
#[ignore = "needs a loaded model: run through the run slot with --ignored"]
fn tts_model_flag_must_load_at_startup() {
    let dir = tiny_checkpoint();
    let port = free_port();
    // A bogus --tts-model beside a text model must stop the start.
    let mut cmd = Command::new(bin());
    cmd.args(["serve", "--model", dir.to_str().unwrap(), "--tts-model", "/nonexistent/tts-dir", "--host", "127.0.0.1", "--port", &port.to_string()])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    let mut child = cmd.spawn().unwrap();
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        match child.try_wait().unwrap() {
            Some(status) => {
                assert!(!status.success(), "bad --tts-model must stop the start");
                return;
            }
            None => assert!(Instant::now() < deadline, "bad --tts-model did not stop the start"),
        }
        std::thread::sleep(Duration::from_millis(200));
    }
}

#[test]
#[ignore = "needs a loaded model: run through the run slot with --ignored"]
fn quant_q4_k_m_does_not_break_the_start() {
    // Regression: --quant q4_k_m (a text-model quant) must never be read
    // as the voice precision. With the voice as main model it falls back
    // to the BF16 default and the server answers; beside a text model it
    // keeps its text meaning.
    let dir = tiny_checkpoint();
    // Voice is the main model: --quant q4_k_m must not stop the start.
    let server = Server::start(&dir, &["--quant", "q4_k_m"], &[]);
    let r = http(server.port, "POST", "/v1/audio/speech", Some(&speech_body(serde_json::json!({}))), None);
    assert_eq!(r.status, 200, "speech after --quant q4_k_m: {}", String::from_utf8_lossy(&r.body));
    drop(server);
    // Beside a text model the start must get past argument validation
    // (it then fails or succeeds on the text load, never on TTS precision).
    let port = free_port();
    let mut cmd = Command::new(bin());
    cmd.args(["serve", "--model", "/nonexistent/text.gguf", "--tts-model", dir.to_str().unwrap(), "--quant", "q4_k_m", "--host", "127.0.0.1", "--port", &port.to_string()])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(std::process::Stdio::piped());
    let mut child = cmd.spawn().unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    let mut err = child.stderr.take().unwrap();
    std::thread::spawn(move || {
        let mut buf = String::new();
        let _ = err.read_to_string(&mut buf);
        let _ = tx.send(buf);
    });
    let deadline = Instant::now() + Duration::from_secs(20);
    let exited = loop {
        match child.try_wait().unwrap() {
            Some(_) => break true,
            None if Instant::now() > deadline => break false,
            None => std::thread::sleep(Duration::from_millis(200)),
        }
    };
    if !exited {
        let _ = child.kill();
    }
    let text = rx.recv_timeout(Duration::from_secs(5)).unwrap_or_default();
    assert!(!text.contains("does not name a TTS precision"), "--quant leaked into voice precision: {text}");
}
