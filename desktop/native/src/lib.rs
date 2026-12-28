//! fLLM desktop app, native: the Studio written in Rust with iced, without a web view.
//!
//! The window talks to an fLLM server over HTTP (the same `/v1` API every client uses), so everything the server can do is in reach and the
//! window stays small. This first stage is the chat; Models, Settings and Code follow (see `README.md`).

pub mod api;
pub mod amdnpu;
pub mod app;
pub mod assistants;
pub mod artifacts;
pub mod chatlist;
pub mod code;
pub mod create;
pub mod engine_settings;
pub mod gpucheck;
pub mod hero;
pub mod md;
pub mod npu;
pub mod models;
pub mod palette;
pub mod prompts;
pub mod providers;
pub mod connect;
pub mod mcp;
pub mod runtime;
pub mod agents;
pub mod autoapprove;
pub mod commands;
pub mod review;
pub mod specs;
pub mod browser;
pub mod generalcards;
pub mod modeldetails;
pub mod modelpicker;
pub mod clipboard_image;
pub mod instance;
pub mod pastsearch;
pub mod selfupdate;
pub mod firststart;
pub mod firststart_strings;
pub mod firststart_view;
pub mod gpudetect;
pub mod updates;
pub mod sessions;
pub mod browsercards;
pub mod desktop;
pub mod desktopcards;
pub mod shell;
pub mod computer;
pub mod jobs;
pub mod learn;
pub mod toolcard;
pub mod learncards;
pub mod loopguard;
pub mod subagents;
pub mod hooks;
pub mod plugins;
pub mod settingssearch;
pub mod skills;
pub mod search;
pub mod localapi;
pub mod memory;
pub mod promptlib;
pub mod speech;
pub mod tools;
pub mod usage;
pub mod research;
pub mod rag;
pub mod rich;
pub mod settings;
pub mod tex;
pub mod shortcuts;
pub mod tour;
pub mod sidecar;
pub mod store;
pub mod theme;

/// Starts the window.
/// Restores the user's own `LD_LIBRARY_PATH` at the very start of the
/// program. Inside the AppImage, AppRun puts our bundled libraries first
/// (in `$FLLM_APPIMAGE_LIB`, see packaging/build-linux-installers.sh) so the
/// app binary itself finds them at load time; but that value must not leak
/// into the engine, the probe programs, the file dialog or a browser the
/// app starts. Called before any thread or child exists, it puts the
/// variable back to the user's own value (or removes it), so every child
/// this process ever starts sees the user's environment, not ours. The
/// libraries already loaded stay loaded (the dynamic loader has done its
/// work before main); only the environment is restored.
pub fn restore_library_path() {
    if let Ok(ours) = std::env::var("FLLM_APPIMAGE_LIB") {
        if ours.is_empty() {
            std::env::remove_var("LD_LIBRARY_PATH");
        } else {
            std::env::set_var("LD_LIBRARY_PATH", ours);
        }
        std::env::remove_var("FLLM_APPIMAGE_LIB");
    }
}

/// The stand-in program of the `run_limited` tests: re-invoking this very
/// binary (or the test harness under `harness = false` setups is not used
/// here; the lib test binary's own entry is `main` of the harness, so the
/// helper is driven through the real binary in the tests that need a
/// process). Returns true when this invocation was the helper.
pub fn run_limited_helper() -> bool {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("--run-limited-helper") {
        match args.get(2).map(String::as_str) {
            Some("print-library-path") => {
                crate::restore_library_path();
                let _ = std::io::Write::flush(&mut std::io::stdout());
                match std::env::var("LD_LIBRARY_PATH") {
                    Ok(v) => println!("{v}"),
                    Err(_) => println!("(none)"),
                }
            }
            Some("sleep") => std::thread::sleep(std::time::Duration::from_secs(60)),
            Some("spawn-grandchild") => {
                // hold the inherited stdout pipe open from a grandchild
                let exe = args[0].clone();
                let _ = std::process::Command::new(&exe).args(["--run-limited-helper", "hold-pipe"]).spawn();
            }
            Some("hold-pipe") => std::thread::sleep(std::time::Duration::from_secs(60)),
            Some("big") => {
                use std::io::Write;
                let out = "x".repeat(1_000_000);
                let _ = std::io::stdout().write_all(out.as_bytes());
            }
            _ => {}
        }
        true
    } else {
        false
    }
}

pub fn run() -> iced::Result {
    restore_library_path();
    app::run()
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_child_sees_the_users_library_path_not_the_appimages() {
        // Runs in its own child process (the app binary with the helper
        // argument): the AppImage environment is set on the child only, so
        // this test process's environment is never touched while other
        // tests start programs.
        let exe = std::env::current_exe().unwrap();
        // the helper lives in run_limited_helper (gpudetect tests use it too)
        let dir = exe.parent().unwrap().to_path_buf();
        let mut found = None;
        let mut d = dir.clone();
        for _ in 0..6 {
            let c = d.join(if cfg!(windows) { "fllm-app.exe" } else { "fllm-app" });
            if c.is_file() {
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt;
                    if std::fs::metadata(&c).map(|m| m.permissions().mode() & 0o111 != 0).unwrap_or(false) { found = Some(c); break; }
                }
                #[cfg(not(unix))]
                { found = Some(c); break; }
            }
            if !d.pop() { break; }
        }
        let bindir = found.unwrap_or_else(|| {
            // build it into this target dir first (the slot copies the tree;
            // --bins alone does not leave the binary where the walk looks)
            let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
            let status = std::process::Command::new(std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into()))
                .args(["build", "--locked", "--manifest-path"]).arg(&manifest).arg("--bin").arg("fllm-app")
                .status().expect("cargo build for the helper binary");
            assert!(status.success(), "cargo build --bin fllm-app failed");
            let mut d = dir.clone();
            let mut got = None;
            for _ in 0..6 {
                let c = d.join(if cfg!(windows) { "fllm-app.exe" } else { "fllm-app" });
                if c.is_file() { got = Some(c); break; }
                if !d.pop() { break; }
            }
            got.expect("the fllm-app binary after building it")
        });
        // child: AppRun's environment, helper prints its LD_LIBRARY_PATH after restore
        let child = std::process::Command::new(&bindir)
            .args(["--run-limited-helper", "print-library-path"])
            .env("LD_LIBRARY_PATH", "/appimage/usr/lib:/home/user/lib")
            .env("FLLM_APPIMAGE_LIB", "/home/user/lib")
            .output()
            .unwrap();
        assert!(child.status.success(), "helper ran: {}", String::from_utf8_lossy(&child.stderr));
        assert_eq!(String::from_utf8_lossy(&child.stdout).trim(), "/home/user/lib");
        // empty user value: the variable is gone in the child
        let child = std::process::Command::new(&bindir)
            .args(["--run-limited-helper", "print-library-path"])
            .env("LD_LIBRARY_PATH", "/appimage/usr/lib")
            .env("FLLM_APPIMAGE_LIB", "")
            .output()
            .unwrap();
        assert_eq!(String::from_utf8_lossy(&child.stdout).trim(), "(none)");
        // no marker (plain install): untouched
        let child = std::process::Command::new(&bindir)
            .args(["--run-limited-helper", "print-library-path"])
            .env("LD_LIBRARY_PATH", "/keep/me")
            .env_remove("FLLM_APPIMAGE_LIB")
            .output()
            .unwrap();
        assert_eq!(String::from_utf8_lossy(&child.stdout).trim(), "/keep/me");
    }
}
// (helper arm for the env test)
