//! The server that comes with the app. Opening the app starts `fllm-rs studio` next to it when no server answers, and closing the app stops it,
//! so there is nothing to start by hand. (Later the engine moves into this process; the window talks to it the same way.)
//!
//! The rules, in order: `FLLM_URL` set: that server, nothing started. A server already answers on the usual address (a Docker container, a
//! server of your own): that one. Otherwise the binary is looked for (`FLLM_RS`, next to the app, on the PATH) and started on a free port.

use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::time::Duration;

pub const DEFAULT_URL: &str = "http://127.0.0.1:8080";

/// A server this app started; it is stopped when this value is dropped.
pub struct Sidecar {
    child: Child,
    pub url: String,
    /// The binary this process started: an answer from this server proves
    /// that this engine answered, whatever else listens on the same port.
    pub binary: PathBuf,
}

impl std::fmt::Debug for Sidecar {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Sidecar({}, pid {})", self.url, self.child.id())
    }
}

fn binary_name() -> &'static str {
    if cfg!(windows) {
        "fllm-rs.exe"
    } else {
        "fllm-rs"
    }
}

/// Where the server binary is: `FLLM_RS`, then next to this program, then the PATH.
pub fn locate() -> Option<PathBuf> {
    locate_for(&crate::store::data_file())
}

pub fn locate_in(explicit: Option<PathBuf>, beside: Option<PathBuf>, path: Option<std::ffi::OsString>) -> Option<PathBuf> {
    locate_in_stored(explicit, beside, path, None)
}

/// [`locate_in`] with the downloaded-engine store (`firststart::stored_engine`):
/// a stored engine that is whole and of this app's release wins over the binary
/// beside the app, so a first-start download takes effect at the next start
/// (and a packaged, read-only install folder is never written).
pub fn locate_in_stored(explicit: Option<PathBuf>, beside: Option<PathBuf>, path: Option<std::ffi::OsString>, stored: Option<PathBuf>) -> Option<PathBuf> {
    if let Some(p) = explicit.filter(|p| p.is_file()) {
        return Some(p);
    }
    if let Some(p) = stored.filter(|p| p.is_file()) {
        return Some(p);
    }
    if let Some(p) = beside.map(|d| d.join(binary_name())).filter(|p| p.is_file()) {
        return Some(p);
    }
    std::env::split_paths(&path?).map(|d| d.join(binary_name())).find(|p| p.is_file())
}

/// Whether something listens on the address of `url` (a quick connect; no request is made).
pub fn answers(url: &str) -> bool {
    let host = url.trim_start_matches("http://").trim_start_matches("https://").trim_end_matches('/');
    let Ok(addr) = host.parse::<SocketAddr>() else { return false };
    // connecting to a closed port in the range of the system's own ports can connect the socket to itself (TCP simultaneous open): not a server
    TcpStream::connect_timeout(&addr, Duration::from_millis(300)).is_ok_and(|s| s.local_addr().ok() != s.peer_addr().ok())
}

/// A port for a probe server: never the usual 8080 (a real server may live
/// there, and the probe must not take it over), never a privileged port.
pub fn probe_port() -> u16 {
    for _ in 0..8 {
        let port = TcpListener::bind(("127.0.0.1", 0)).and_then(|l| l.local_addr()).map(|a| a.port()).unwrap_or(0);
        if port > 1024 && port != 8080 {
            return port;
        }
    }
    18080
}

/// A port nobody listens on: the usual 8080 when it is free, else one the system picks.
pub fn free_port() -> u16 {
    if TcpListener::bind(("127.0.0.1", 8080)).is_ok() {
        return 8080;
    }
    TcpListener::bind(("127.0.0.1", 0)).and_then(|l| l.local_addr()).map(|a| a.port()).unwrap_or(8080)
}

/// Starts a program that may have been written a moment ago (an installed engine, an updated app).
/// It can still be open for writing in a process that another thread is just starting ("text file
/// busy" on Linux); that ends within moments, so the start is tried again for up to two seconds.
pub fn spawn_fresh(cmd: &mut Command) -> std::io::Result<Child> {
    let mut tries = 0;
    loop {
        match cmd.spawn() {
            Err(e) if e.kind() == std::io::ErrorKind::ExecutableFileBusy && tries < 40 => {
                tries += 1;
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
            started => return started,
        }
    }
}

impl Sidecar {
    /// Starts `binary studio --no-open --host 127.0.0.1 --port PORT` with its output in `log`.
    pub fn start(binary: &Path, port: u16, log: &Path) -> std::io::Result<Sidecar> {
        let (s, _) = Self::start_inner(binary, port, log, false)?;
        Ok(s)
    }

    /// Starts `binary studio --no-open` with a piped stdin and `FLLM_EXIT_ON_STDIN_EOF=1` so replacement servers exit when the app drops the pipe.
    pub fn start_managed(binary: &Path, port: u16, log: &Path) -> std::io::Result<(Sidecar, Option<ChildStdin>)> {
        Self::start_inner(binary, port, log, true)
    }

    fn start_inner(binary: &Path, port: u16, log: &Path, eof_pipe: bool) -> std::io::Result<(Sidecar, Option<ChildStdin>)> {
        if let Some(dir) = log.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let out = std::fs::File::create(log)?;
        let err = out.try_clone()?;
        let mut cmd = Command::new(binary);
        cmd.args(["studio", "--no-open", "--host", "127.0.0.1", "--port", &port.to_string()])
            .stdin(if eof_pipe { Stdio::piped() } else { Stdio::null() })
            .stdout(out)
            .stderr(err);
        if eof_pipe {
            cmd.env("FLLM_EXIT_ON_STDIN_EOF", "1");
        }
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
        }
        let mut child = spawn_fresh(&mut cmd)?;
        let pipe = child.stdin.take();
        Ok((Sidecar { child, url: format!("http://127.0.0.1:{port}"), binary: binary.to_path_buf() }, pipe))
    }

    /// Whether the process still runs (it ends by itself when the binary refuses its arguments).
    pub fn running(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }

    pub fn pid(&self) -> u32 {
        self.child.id()
    }
}

impl Drop for Sidecar {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// What the app does at start: the server to use, the sidecar it started (if any), and a sentence for the "no server" screen.
pub fn choose(log: &Path) -> (String, Option<Sidecar>, Option<String>) {
    let c = choose_managed(log);
    (c.url, c.sidecar, c.note)
}

pub fn choose_managed(log: &Path) -> Chosen {
    let (url, eighty) = env_inputs();
    choose_for(&crate::store::data_file(), url, eighty, log)
}

/// The server choice with its inputs named: the data file (for the stored
/// engine), the explicit URL, whether the usual port answers, and the log.
/// The app passes the environment; a test passes its own folder with a fake
/// engine in the variant folder -- the same function either way.
pub fn choose_for(data_file: &Path, explicit_url: Option<String>, eighty_answers: bool, log: &Path) -> Chosen {
    choose_from(explicit_url, eighty_answers, locate_for(data_file), log)
}

/// The environment's inputs for `choose_for` (what the app passes).
pub fn env_inputs() -> (Option<String>, bool) {
    (env_url(), answers(DEFAULT_URL))
}

/// The engine binary for `data_file`: a stored engine of its folder first,
/// then `FLLM_RS`, beside the app, then the PATH.
pub fn locate_for(data_file: &Path) -> Option<PathBuf> {
    let stored = crate::firststart::stored_engine(&crate::firststart::engine_root(data_file), std::env::consts::OS, std::env::consts::ARCH).map(|(_, p)| p);
    locate_in_stored(std::env::var_os("FLLM_RS").map(PathBuf::from), std::env::current_exe().ok().and_then(|p| p.parent().map(Path::to_path_buf)), std::env::var_os("PATH"), stored)
}

fn env_url() -> Option<String> {
    std::env::var("FLLM_URL").ok().map(|u| u.trim_end_matches('/').to_string())
}

/// What the app starts with: the server to talk to, the sidecar it started
/// (if any), its stdin pipe and a note for the "no server" screen. The binary
/// the sidecar runs is on the sidecar itself, so an answer can be told
/// apart from a foreign server on the same port.
pub struct Chosen {
    pub url: String,
    pub sidecar: Option<Sidecar>,
    pub stdin: Option<ChildStdin>,
    pub note: Option<String>,
}

pub fn choose_from(explicit_url: Option<String>, eighty_answers: bool, binary: Option<PathBuf>, log: &Path) -> Chosen {
    if let Some(url) = explicit_url.filter(|u| !u.is_empty()) {
        return Chosen { url, sidecar: None, stdin: None, note: None };
    }
    if eighty_answers {
        return Chosen { url: DEFAULT_URL.to_string(), sidecar: None, stdin: None, note: None };
    }
    match binary {
        None => Chosen { url: DEFAULT_URL.to_string(), sidecar: None, stdin: None, note: Some(crate::i18n::tr("The app did not find `{0}` next to itself or on the PATH, so it could not start a server of its own.", &[binary_name().to_string()])) },
        Some(binary) => match Sidecar::start_managed(&binary, free_port(), log) {
            Ok((s, pipe)) => Chosen { url: s.url.clone(), sidecar: Some(s), stdin: pipe, note: None },
            Err(e) => Chosen { url: DEFAULT_URL.to_string(), sidecar: None, stdin: None, note: Some(crate::i18n::tr("The app could not start {0}: {1}.", &[binary.display().to_string(), e.to_string()])) },
        },
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    /// The tests start processes and watch sockets: a process that is forked while another test holds a listener keeps that socket open until
    /// it has exec'd, which makes a closed port look open for a moment. So they run one after the other.
    static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn script(dir: &Path, name: &str, body: &str) -> PathBuf {
        let p = dir.join(name);
        std::fs::write(&p, format!("#!/bin/sh\n{body}\n")).unwrap();
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755)).unwrap();
        p
    }

    #[test]
    fn the_binary_is_found_explicit_first_then_beside_the_app_then_on_the_path() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let a = tempfile::tempdir().unwrap();
        let b = tempfile::tempdir().unwrap();
        let c = tempfile::tempdir().unwrap();
        let (pa, pb, pc) = (script(a.path(), "fllm-rs", ""), script(b.path(), "fllm-rs", ""), script(c.path(), "fllm-rs", ""));
        let path = std::env::join_paths([c.path()]).unwrap();
        assert_eq!(locate_in(Some(pa.clone()), Some(b.path().into()), Some(path.clone())), Some(pa));
        assert_eq!(locate_in(Some("/nowhere/fllm-rs".into()), Some(b.path().into()), Some(path.clone())), Some(pb), "a wrong FLLM_RS falls through");
        assert_eq!(locate_in(None, Some(a.path().join("missing")), Some(path)), Some(pc));
        assert_eq!(locate_in(None, None, None), None);
    }

    #[test]
    fn a_started_server_gets_the_arguments_and_a_log_and_ends_with_the_app() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let d = tempfile::tempdir().unwrap();
        // a stand-in that writes its arguments and waits, like a server
        let fake = script(d.path(), "fllm-rs", "echo \"args: $@\"\nexec sleep 30");
        let log = d.path().join("logs/server.log");
        let mut s = Sidecar::start(&fake, 8123, &log).unwrap();
        assert_eq!(s.url, "http://127.0.0.1:8123");
        std::thread::sleep(Duration::from_millis(300));
        assert!(s.running());
        let pid = s.pid();
        assert!(std::fs::read_to_string(&log).unwrap().contains("args: studio --no-open --host 127.0.0.1 --port 8123"));
        drop(s);
        // the process is gone (a killed and reaped child has no /proc entry)
        assert!(!Path::new(&format!("/proc/{pid}")).exists(), "the server ends when the app lets go of it");
    }

    #[test]
    fn a_binary_that_cannot_run_is_an_error_and_one_that_exits_is_noticed() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let d = tempfile::tempdir().unwrap();
        assert!(Sidecar::start(&d.path().join("nope"), 8124, &d.path().join("l.log")).is_err());
        let quick = script(d.path(), "fllm-rs", "exit 3");
        let mut s = Sidecar::start(&quick, 8125, &d.path().join("l2.log")).unwrap();
        std::thread::sleep(Duration::from_millis(400));
        assert!(!s.running());
    }

    /// A program that was written a moment ago can still be open for writing: another thread that
    /// starts a process hands the open file to it until that process runs. The start waits for it.
    #[test]
    fn a_binary_that_is_still_open_for_writing_starts_a_moment_later() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let d = tempfile::tempdir().unwrap();
        let fresh = script(d.path(), "fllm-rs", "exec sleep 30");
        let open = std::fs::OpenOptions::new().append(true).open(&fresh).unwrap();
        let closer = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(200));
            drop(open);
        });
        let started = Sidecar::start(&fresh, 8126, &d.path().join("l.log"));
        closer.join().unwrap();
        assert!(started.expect("the start gave up on a busy file").running());
    }

    #[test]
    fn a_free_port_is_free_and_an_answering_one_is_seen() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let port = free_port();
        assert!(TcpListener::bind(("127.0.0.1", port)).is_ok());
        // A released port need not stay free: a parallel test (search.rs
        // binds port 0 in the same binary) can take the same ephemeral
        // port at once, and on macOS a process started in that moment can
        // inherit the listening socket before exec. So try a fresh port
        // each time; one of ten must be silent, while an `answers` that
        // always says yes still fails every try.
        let mut silent = false;
        for _ in 0..10 {
            let l = TcpListener::bind(("127.0.0.1", 0)).unwrap();
            let busy = l.local_addr().unwrap().port();
            assert!(answers(&format!("http://127.0.0.1:{busy}")));
            drop(l);
            if !answers(&format!("http://127.0.0.1:{busy}/")) {
                silent = true;
                break;
            }
        }
        assert!(silent, "a released port stayed taken ten times: answers always says yes, or every port was retaken");
        assert!(!answers("not a url"));
    }
}
