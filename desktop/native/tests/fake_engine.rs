//! A stand-in engine for the window tests: a real program every system can
//! start (`fllm-rs` beside the app is one on Windows too). It speaks just
//! enough of the server for the app's answers: `/v1/models` (Connected Ok),
//! `/health`, the hardware and gpu-check reads of the install probe, the
//! studio status, and a streamed chat completion. `--help` exits at once,
//! like the real engine. Modes, chosen by the arguments the app passes:
//! - `studio --no-open --host H --port P` (how the app starts it): listen,
//!   one thread per connection like the real server;
//!   with `FLLM_FAKE_ENGINE_NEVER=1` (or a `<exe>.never` marker file
//!   beside the copy, which the window tests and the live swap proof use)
//!   it listens but never answers -- except under the install probe
//!   (its path then holds `engine-stage`): the probe must pass for the
//!   swap to happen at all, and only the installed engine, started by
//!   the app, stays silent;
//!   with `FLLM_EXIT_ON_STDIN_EOF=1` it ends when stdin closes (how the app
//!   stops a started engine: dropping the pipe). `FLLM_FAKE_DELAY_MS` delays
//!   the `/v1/models` answer by that many milliseconds (the live run d: the
//!   swap page must still stand when Keep is pressed).
//! - anything else: print the pid file next to itself and exit.
//!
//! It writes its pid to `<exe>.pid` and, when `FLLM_FAKE_LOG` names a file,
//! one line per request (its first line) to that file. Built only for the
//! tests (see Cargo.toml); it is never packaged with the app.
use std::io::{Read, Write};
use std::net::TcpListener;
use std::net::TcpStream;
use std::path::PathBuf;

fn handle(mut stream: TcpStream, never: bool, exe: &std::path::Path) {
    if never {
        // hold the connection open without answering (the port answers a
        // connect, never a request)
        let mut buf = [0u8; 8192];
        let _ = stream.read(&mut buf);
        std::thread::sleep(std::time::Duration::from_secs(60));
        return;
    }
    let mut buf = [0u8; 16384];
    let n = stream.read(&mut buf).unwrap_or(0);
    let req = String::from_utf8_lossy(&buf[..n]).to_string();
    {
        let line = req.lines().next().unwrap_or("");
        let logp = std::env::var("FLLM_FAKE_LOG").unwrap_or_else(|_| format!("{}.req.log", exe.display()));
        let _ = std::fs::OpenOptions::new().create(true).append(true).open(logp).map(|mut f| {
            let _ = writeln!(f, "{line}");
        });
    }
    let body: String = if req.contains("/api/studio/hardware") {
        "{\"compiled_backends\":[\"cuda\",\"hip\",\"vulkan\",\"cpu\"],\"devices\":[{\"id\":\"cuda:0\",\"name\":\"Fake CUDA\"},{\"id\":\"hip:0\",\"name\":\"Fake HIP\"}]}".to_string()
    } else if req.contains("/api/studio/gpu-check") {
        "{\"results\":[{\"device\":\"cuda:0\",\"status\":\"ok\"},{\"device\":\"hip:0\",\"status\":\"ok\"}]}".to_string()
    } else if req.contains("/api/studio/status") {
        "{\"setup\":true,\"model\":{\"name\":\"m\",\"arch\":\"qwen2\",\"parameters\":\"8B\"}}".to_string()
    } else if req.contains("/v1/models") {
        if let Ok(ms) = std::env::var("FLLM_FAKE_DELAY_MS").unwrap_or_default().parse::<u64>() {
            std::thread::sleep(std::time::Duration::from_millis(ms.min(4500)));
        }
        "{\"object\":\"list\",\"data\":[{\"id\":\"m\",\"max_model_len\":8192}]}".to_string()
    } else if req.contains("/health") {
        "{\"status\":\"ok\"}".to_string()
    } else if req.contains("/v1/chat/completions") {
        // streamed like the real server: one delta line, then [DONE]
        "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"Hello from the fake engine.\"},\"finish_reason\":null}]}\n\ndata: [DONE]\n\n".to_string()
    } else {
        "{}".to_string()
    };
    let resp = if req.contains("/v1/chat/completions") && body.starts_with("data:") {
        format!("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", body.len(), body)
    } else {
        format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", body.len(), body)
    };
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let exe = std::env::current_exe().unwrap_or_else(|_| PathBuf::from(&args[0]));
    let pid_file = PathBuf::from(format!("{}.pid", exe.display()));
    let _ = std::fs::write(&pid_file, std::process::id().to_string());
    if args.iter().any(|a| a == "--help") {
        println!("fllm-rs fake engine (test binary)");
        return;
    }
    let mut port: u32 = 8080;
    let mut host = "127.0.0.1".to_string();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--port" if i + 1 < args.len() => {
                port = args[i + 1].parse().unwrap_or(8080);
                i += 2;
            }
            "--host" if i + 1 < args.len() => {
                host = args[i + 1].clone();
                i += 2;
            }
            _ => i += 1,
        }
    }
    let never = (std::env::var_os("FLLM_FAKE_ENGINE_NEVER").is_some()
        || PathBuf::from(format!("{}.never", exe.display())).exists())
        && !exe.to_string_lossy().contains("engine-stage");
    if std::env::var_os("FLLM_EXIT_ON_STDIN_EOF").is_some() {
        std::thread::spawn(|| {
            let mut buf = [0u8; 4096];
            let mut stdin = std::io::stdin();
            loop {
                match stdin.read(&mut buf) {
                    Ok(0) | Err(_) => std::process::exit(0),
                    Ok(_) => {}
                }
            }
        });
    }
    let listener = match TcpListener::bind((host.as_str(), port as u16)) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("fake engine: cannot listen on {host}:{port}: {e}");
            std::process::exit(1);
        }
    };
    for stream in listener.incoming() {
        let Ok(stream) = stream else { continue };
        let exe = exe.clone();
        std::thread::spawn(move || handle(stream, never, &exe));
    }
}
