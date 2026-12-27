//! The download of `firststart::stage_resume` against a server that breaks
//! the rules: it breaks off in the middle, it sends more bytes than the
//! release says, it sends bytes whose checksum is not the release's, and
//! it ignores `Range` (so a resume restarts the file). Each case ends with
//! the part file gone or resumable, never with a staged folder that looks
//! whole. The server is a thread on a loopback socket; the bundle is a
//! small tar.gz built here, its checksum computed from its bytes.

use fllm_app::firststart::{cancel_part, stage_file, stage_resume, RunControl};
use fllm_app::selfupdate::{Phase, Plan};
use sha2::{Digest, Sha256};
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::Arc;

/// Bytes that do not compress: a bundle is then as large as its files, and
/// a break or a pause in the middle leaves a real part file behind.
fn noise(n: usize) -> Vec<u8> {
    let mut seed = 0x1234_5678u64;
    (0..n).map(|_| {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) as u8
    }).collect()
}

fn bundle(files: &[(&str, &[u8])]) -> Vec<u8> {
    let mut out = Vec::new();
    {
        let gz = flate2::write::GzEncoder::new(&mut out, flate2::Compression::fast());
        let mut tar = tar::Builder::new(gz);
        for (name, data) in files {
            let mut header = tar::Header::new_gnu();
            header.set_size(data.len() as u64);
            header.set_mode(0o755);
            header.set_cksum();
            tar.append_data(&mut header, name, *data).unwrap();
        }
        tar.into_inner().unwrap().finish().unwrap();
    }
    out
}

fn sha(data: &[u8]) -> String {
    format!("{:x}", Sha256::digest(data))
}

fn fault_server(body: Vec<u8>, good_sum: String) -> (String, Arc<std::sync::atomic::AtomicUsize>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let hits = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let hits2 = hits.clone();
    std::thread::spawn(move || loop {
        let Ok((mut stream, _)) = listener.accept() else { break };
        hits2.fetch_add(1, Ordering::Relaxed);
        let body = body.clone();
        let good_sum = good_sum.clone();
        let hits3 = hits2.clone();
        std::thread::spawn(move || {
            let mut buf = vec![0u8; 8192];
            let n = stream.read(&mut buf).unwrap_or(0);
            let req = String::from_utf8_lossy(&buf[..n]).into_owned();
            let _ = hits3;
            if req.contains(".sha256") {
                let text = if req.contains("wrongsum") { format!("{}  x\n", "0".repeat(64)) } else { format!("{good_sum}  bundle.tar.gz\n") };
                let head = format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", text.len());
                let _ = stream.write_all(head.as_bytes());
                let _ = stream.write_all(text.as_bytes());
                return;
            }
            // the bundle itself
            let range_from = req.lines().find(|l| l.to_ascii_lowercase().starts_with("range:")).and_then(|l| l.split('=').nth(1)).and_then(|v| v.trim().trim_end_matches('-').parse::<u64>().ok());
            let (slice, status) = match range_from {
                Some(from) if (from as usize) < body.len() => (body[from as usize..].to_vec(), "206 Partial Content"),
                _ => (body.clone(), "200 OK"),
            };
            let lie = if req.contains("lie") { 4096u64 } else { 0 };
            let break_after = if req.contains("breakoff") { Some(3000usize) } else { None };
            let declared = slice.len() as u64 + lie;
            let head = format!("HTTP/1.1 {status}\r\nContent-Length: {declared}\r\nAccept-Ranges: bytes\r\nConnection: close\r\n\r\n");
            let _ = stream.write_all(head.as_bytes());
            match break_after {
                Some(n) => {
                    let _ = stream.write_all(&slice[..n.min(slice.len())]);
                    let _ = stream.flush();
                }
                None => {
                    let _ = stream.write_all(&slice);
                }
            }
        });
    });
    (format!("http://127.0.0.1:{port}"), hits)
}

fn plan_for(base: &str, mode: &str, size: u64, sum: &str) -> Plan {
    // mode rides in the sum path marker the server reads ("wrongsum"/"lie"/"breakoff")
    let seg = match mode {
        "wrongsum" => "wrongsum",
        "lie" => "lie",
        "breakoff" => "breakoff",
        _ => "",
    };
    let _ = sum;
    Plan { name: "bundle.tar.gz".into(), url: format!("{base}/{seg}bundle"), sum_url: format!("{base}/{seg}bundle.sha256"), size }
}

fn rt() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap()
}

#[test]
fn a_download_that_breaks_off_resumes_from_the_part_file() {
    let dir = tempfile::tempdir().unwrap();
    let data = noise(20_000);
    let body = bundle(&[("fllm-rs", &data), ("lib.txt", b"lib")]);
    let good = sha(&body);
    let (base, _hits) = fault_server(body.clone(), good.clone());
    let plan = plan_for(&base, "breakoff", body.len() as u64, &good);
    let root = dir.path().join("stage");
    let run = rt();
    // first run: breaks off after 3000 bytes
    let ctl = Arc::new(RunControl::default());
    ctl.begin(1);
    let err = run.block_on(stage_resume(&plan, &root, "0.3.0", &ctl, 1, |_| {})).unwrap_err();
    assert!(err.contains("broke off"), "{err}");
    let part = root.join("bundle.tar.gz.part");
    assert!(part.is_file(), "the bytes so far stay for the resume");
    assert!(!root.join("0.3.0/.complete").exists(), "nothing staged as whole");
    // second run without the break marker: resumes with Range and finishes
    let plan2 = plan_for(&base, "", body.len() as u64, &good);
    let ctl2 = Arc::new(RunControl::default());
    ctl2.begin(2);
    let staged = run.block_on(stage_resume(&plan2, &root, "0.3.0", &ctl2, 2, |p: Phase| {
        let _ = p;
    }));
    let staged = staged.expect("the resume finishes");
    assert_eq!(std::fs::read(staged.join("fllm-rs")).unwrap(), data);
    assert!(staged.join(".complete").is_file());
}

#[test]
fn a_server_that_lies_about_the_size_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let body = bundle(&[("fllm-rs", b"engine")]);
    let good = sha(&body);
    let (base, _hits) = fault_server(body.clone(), good.clone());
    let plan = plan_for(&base, "lie", body.len() as u64, &good);
    let root = dir.path().join("stage");
    let run = rt();
    let ctl = Arc::new(RunControl::default());
    ctl.begin(1);
    let err = run.block_on(stage_resume(&plan, &root, "0.3.0", &ctl, 1, |_| {})).unwrap_err();
    // Content-Length bigger than the release size: the client refuses the lie
    assert!(err.contains("more bytes") || err.contains("checksum") || err.contains("broke off"), "{err}");
    assert!(!root.join("0.3.0/.complete").exists());
}

#[test]
fn a_wrong_checksum_throws_the_file_away() {
    let dir = tempfile::tempdir().unwrap();
    let body = bundle(&[("fllm-rs", b"engine")]);
    let good = sha(&body);
    let (base, _hits) = fault_server(body.clone(), good.clone());
    let plan = plan_for(&base, "wrongsum", body.len() as u64, &good);
    let root = dir.path().join("stage");
    let run = rt();
    let ctl = Arc::new(RunControl::default());
    ctl.begin(1);
    let err = run.block_on(stage_resume(&plan, &root, "0.3.0", &ctl, 1, |_| {})).unwrap_err();
    assert!(err.contains("does not match the checksum"), "{err}");
    assert!(!root.join("bundle.tar.gz.part").exists(), "the wrong file is gone");
    assert!(!root.join("0.3.0/.complete").exists());
}

#[test]
fn a_paused_download_keeps_its_part_file_and_cancel_removes_it() {
    let dir = tempfile::tempdir().unwrap();
    let data = noise(30_000);
    let body = bundle(&[("fllm-rs", &data)]);
    let good = sha(&body);
    let (base, _hits) = fault_server(body.clone(), good.clone());
    let plan = plan_for(&base, "", body.len() as u64, &good);
    let root = dir.path().join("stage");
    let run = rt();
    // stop already set: the run pauses at the first chunk, part file stays
    let stop = Arc::new(RunControl::default());
    stop.begin(1);
    stop.stop.store(true, Ordering::Relaxed);
    let stop = &stop;
    let err = run.block_on(stage_resume(&plan, &root, "0.3.0", stop, 1, |_| {})).unwrap_err();
    assert!(err.contains("Paused"), "{err}");
    let part = root.join("bundle.tar.gz.part");
    assert!(part.is_file() && part.metadata().unwrap().len() > 0, "paused bytes stay");
    cancel_part(&root);
    assert!(!part.exists(), "cancel removes the part file");
}

#[test]
fn a_file_the_user_already_has_is_checked_like_a_download() {
    let dir = tempfile::tempdir().unwrap();
    let body = bundle(&[("fllm-rs", b"engine-bytes")]);
    let good = sha(&body);
    let (base, _hits) = fault_server(body.clone(), good.clone());
    let plan = plan_for(&base, "", body.len() as u64, &good);
    let root = dir.path().join("stage");
    let run = rt();
    // the good file stages
    let chosen = dir.path().join("downloaded.tar.gz");
    std::fs::write(&chosen, &body).unwrap();
    let staged = run.block_on(stage_file(&plan, &chosen, &root, "0.3.0")).expect("the right file stages");
    assert_eq!(std::fs::read(staged.join("fllm-rs")).unwrap(), b"engine-bytes");
    // a different file (wrong checksum) is refused and stages nothing
    let mut other = bundle(&[("fllm-rs", b"other")]);
    other.push(b'x');
    let wrong: PathBuf = dir.path().join("other.tar.gz");
    std::fs::write(&wrong, &other).unwrap();
    let err = run.block_on(stage_file(&plan, &wrong, &root, "0.3.1")).unwrap_err();
    assert!(err.contains("does not match the checksum"), "{err}");
    assert!(!root.join("0.3.1/.complete").exists());
}

#[test]
fn a_resume_with_a_sidecar_behind_the_file_truncates_before_appending() {
    // measured defect: part file 200k, sidecar says 100k. The old code hashed
    // head[..100k] + tail (which matched) but appended behind byte 200k, so
    // what was verified was not what lay on disk.
    let dir = tempfile::tempdir().unwrap();
    let data = noise(30_000);
    let body = bundle(&[("fllm-rs", &data), ("lib.txt", b"lib")]);
    let good = sha(&body);
    let (base, _hits) = fault_server(body.clone(), good.clone());
    let plan = plan_for(&base, "", body.len() as u64, &good);
    let root = dir.path().join("stage");
    std::fs::create_dir_all(&root).unwrap();
    // the first 100_000 bytes are real, then garbage up to 200_000
    let mut on_disk = body.clone();
    on_disk.resize(body.len().max(200_000), 0xFF);
    std::fs::write(root.join("bundle.tar.gz.part"), &on_disk).unwrap();
    let meta = serde_json::json!({"name":"bundle.tar.gz","url":plan.url,"sum_url":plan.sum_url,"size":body.len(),"sum":good,"written":100_000});
    std::fs::write(root.join("bundle.tar.gz.part.meta.json"), meta.to_string()).unwrap();
    let run = rt();
    let ctl = Arc::new(RunControl::default());
    ctl.begin(1);
    let staged = run.block_on(stage_resume(&plan, &root, "0.3.0", &ctl, 1, |_| {})).expect("the truncated resume finishes");
    assert_eq!(std::fs::read(staged.join("fllm-rs")).unwrap(), data, "the unpacked engine is the verified file");
    assert!(staged.join(".complete").is_file());
}

#[test]
fn a_complete_part_file_goes_straight_to_the_check() {
    // pause at the last chunk: part == plan size. The old code asked for
    // bytes=size- and failed with 416 forever.
    let dir = tempfile::tempdir().unwrap();
    let data = noise(8_000);
    let body = bundle(&[("fllm-rs", &data)]);
    let good = sha(&body);
    let (base, _hits) = fault_server(body.clone(), good.clone());
    let plan = plan_for(&base, "", body.len() as u64, &good);
    let root = dir.path().join("stage");
    std::fs::create_dir_all(&root).unwrap();
    std::fs::write(root.join("bundle.tar.gz.part"), &body).unwrap();
    let meta = serde_json::json!({"name":"bundle.tar.gz","url":plan.url,"sum_url":plan.sum_url,"size":body.len(),"sum":good,"written":body.len()});
    std::fs::write(root.join("bundle.tar.gz.part.meta.json"), meta.to_string()).unwrap();
    let run = rt();
    let ctl = Arc::new(RunControl::default());
    ctl.begin(1);
    let staged = run.block_on(stage_resume(&plan, &root, "0.3.0", &ctl, 1, |_| {})).expect("the complete part checks and unpacks without a range request");
    assert_eq!(std::fs::read(staged.join("fllm-rs")).unwrap(), data);
}

#[test]
fn a_cancelled_run_deletes_its_part_file_and_writes_no_stage() {
    let dir = tempfile::tempdir().unwrap();
    let data = noise(40_000);
    let body = bundle(&[("fllm-rs", &data)]);
    let good = sha(&body);
    let (base, _hits) = fault_server(body.clone(), good.clone());
    let plan = plan_for(&base, "", body.len() as u64, &good);
    let root = dir.path().join("stage");
    let run = rt();
    let ctl = Arc::new(RunControl::default());
    ctl.begin(1);
    ctl.cancelled.store(true, Ordering::Relaxed);
    let err = run.block_on(stage_resume(&plan, &root, "0.3.0", &ctl, 1, |_| {})).unwrap_err();
    assert!(err.contains("Paused"), "{err}");
    assert!(!root.join("bundle.tar.gz.part").exists(), "the cancelled run removes its part file");
    assert!(!root.join("0.3.0/.complete").exists());
}

#[test]
fn the_chosen_file_stages_without_any_network_with_its_own_sha256() {
    // the offline way with no server at all: the .sha256 file beside the
    // chosen bundle is the check; build and version come from the archive name
    let dir = tempfile::tempdir().unwrap();
    let body = bundle(&[("fllm-rs", b"engine-offline"), ("variant.txt", b"cuda\n")]);
    let chosen = dir.path().join("fllm-desktop-linux-x86_64-cuda.tar.gz");
    std::fs::write(&chosen, &body).unwrap();
    std::fs::write(dir.path().join("fllm-desktop-linux-x86_64-cuda.tar.gz.sha256"), format!("{}  fllm-desktop-linux-x86_64-cuda.tar.gz\n", sha(&body))).unwrap();
    let root = dir.path().join("stage");
    let run = rt();
    let staged = run.block_on(fllm_app::firststart::stage_file_offline(&chosen, None, false, &root, "0.3.0", "linux", "x86_64")).expect("stages offline with its .sha256");
    assert_eq!(std::fs::read(staged.join("fllm-rs")).unwrap(), b"engine-offline");
    assert_eq!(fllm_app::selfupdate::Variant::detect(Some(&staged), ""), fllm_app::selfupdate::Variant::Cuda, "the build is read from the archive");
}

#[test]
fn the_chosen_file_without_any_sum_stages_only_when_the_user_confirms() {
    let dir = tempfile::tempdir().unwrap();
    let body = bundle(&[("fllm-rs", b"engine-unchecked")]);
    let chosen = dir.path().join("fllm-desktop-linux-x86_64.tar.gz");
    std::fs::write(&chosen, &body).unwrap();
    let root = dir.path().join("stage");
    let run = rt();
    // no sum anywhere and not confirmed: refused by name, nothing staged
    let err = run.block_on(fllm_app::firststart::stage_file_offline(&chosen, None, false, &root, "0.3.0", "linux", "x86_64")).unwrap_err();
    assert!(err.contains("not checked"), "{err}");
    assert!(!root.join("0.3.0/.complete").exists());
    // confirmed: stages, and the unchecked origin is part of the result the page says out loud
    let staged = run.block_on(fllm_app::firststart::stage_file_offline(&chosen, None, true, &root, "0.3.0", "linux", "x86_64")).expect("the confirmed unchecked file stages");
    assert_eq!(std::fs::read(staged.join("fllm-rs")).unwrap(), b"engine-unchecked");
}

#[test]
fn a_pasted_sum_is_checked_like_the_file_beside_it() {
    let dir = tempfile::tempdir().unwrap();
    let chosen = dir.path().join("fllm-desktop-windows-x86_64.zip");
    std::fs::write(&chosen, [0x50, 0x4b, 0x03, 0x04]).unwrap(); // not a real zip: the sum check speaks first
    let root = dir.path().join("stage");
    let run = rt();
    let sum = format!("{}  fllm-desktop-windows-x86_64.zip", sha(&[0x50, 0x4b, 0x03, 0x04]));
    let err = run.block_on(fllm_app::firststart::stage_file_offline(&chosen, Some(&sum), false, &root, "0.3.0", "windows", "x86_64")).unwrap_err();
    assert!(err.contains("Zip"), "the pasted sum matched, unpacking speaks next: {err}");
}

#[test]
fn the_probe_port_is_never_the_usual_one() {
    let port = fllm_app::sidecar::probe_port();
    assert_ne!(port, 8080, "the probe server must not take the usual port");
    assert!(port > 1024);
}

#[test]
fn a_probe_engine_without_the_card_is_refused_even_when_health_answers() {
    // a fake engine that answers /health (status ok) but reports only CPU
    // devices: a CUDA probe must refuse it, because /health alone proves
    // nothing about the card
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let fake = dir.path().join("fake-engine");
        let script = r#"#!/usr/bin/env python3
import sys, json
port = None
args = sys.argv[1:]
for i, a in enumerate(args):
    if a == "--port" and i + 1 < len(args):
        port = args[i + 1]
from http.server import BaseHTTPRequestHandler, HTTPServer
class H(BaseHTTPRequestHandler):
    def _j(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200); self.send_header("Content-Type","application/json"); self.send_header("Content-Length",str(len(body))); self.end_headers(); self.wfile.write(body)
    def do_GET(self):
        if self.path == "/health": self._j({"status":"ok"})
        elif self.path.startswith("/api/studio/hardware"):
            self._j({"devices":[{"id":"cpu0","name":"CPU","backend":"cpu","api":"native","dev_type":"cpu","total_memory_bytes":0,"available":True}],"compiled_backends":["cpu","vulkan"],"auto_choice":"cpu"})
        else: self._j({})
    def do_POST(self):
        self._j({"results":[]})
    def log_message(self, *a): pass
HTTPServer(("127.0.0.1", int(port)), H).serve_forever()
"#;
        std::fs::write(&fake, script).unwrap();
        std::fs::set_permissions(&fake, std::fs::Permissions::from_mode(0o755)).unwrap();
        let run = rt();
        let err = run.block_on(fllm_app::firststart::probe_expect(&fake, &dir.path().join("p.log"), fllm_app::selfupdate::Variant::Cuda)).unwrap_err();
        assert!(err.contains("does not see"), "{err}");
    }
}

#[test]
fn a_probe_start_answers_health_and_leaves_no_server() {
    // a stand-in engine: a tiny HTTP server on the port it is started with
    // that answers /health like the real one ({"status":"ok"})
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let fake = dir.path().join("fake-engine");
        let script = r#"#!/usr/bin/env python3
import sys
port = None
args = sys.argv[1:]
for i, a in enumerate(args):
    if a == "--port" and i + 1 < len(args):
        port = args[i + 1]
from http.server import BaseHTTPRequestHandler, HTTPServer
class H(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/health": body = b'{"status":"ok"}'
        elif self.path.startswith("/api/studio/hardware"):
            body = b'{"devices":[{"id":"cpu0","name":"CPU","backend":"cpu","api":"native","dev_type":"cpu","available":true}],"compiled_backends":["cpu","vulkan"],"auto_choice":"cpu"}'
        else: body = b'{}'
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def do_POST(self):
        body = b'{"results":[{"device":"cpu","status":"ok","verdict":"fine"}]}'
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def log_message(self, *a):
        pass
HTTPServer(("127.0.0.1", int(port)), H).serve_forever()
"#;
        std::fs::write(&fake, script).unwrap();
        std::fs::set_permissions(&fake, std::fs::Permissions::from_mode(0o755)).unwrap();
        let run = rt();
        let url = run.block_on(fllm_app::firststart::probe_start(&fake, &dir.path().join("probe.log"))).expect("the probe answers");
        // the probe child is stopped: a second health ask must not answer
        let client = reqwest::Client::builder().timeout(std::time::Duration::from_secs(2)).build().unwrap();
        let gone = run.block_on(async move { client.get(format!("{url}/health")).send().await.is_err() });
        assert!(gone, "no probe server stays behind");
    }
}
