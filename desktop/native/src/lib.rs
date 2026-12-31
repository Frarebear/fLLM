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
pub mod create;
pub mod engine_settings;
pub mod gpucheck;
pub mod hero;
pub mod md;
pub mod npu;
pub mod models;
pub mod monitor;
pub mod palette;
pub mod prompts;
pub mod providers;
pub mod connect;
pub mod mcp;
pub mod runtime;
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
pub mod desktop;
pub mod desktopcards;
pub mod shell;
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
pub mod i18n;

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

pub fn run() -> iced::Result {
    restore_library_path();
    app::run()
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_child_sees_the_users_library_path_not_the_appimages() {
        // The child branch: re-invoked own test binary with the marker env.
        // It restores the library path and prints it; the parent below only
        // reads. This process's environment is never touched.
        if std::env::var_os("FLLM_TEST_CHILD_RESTORE").is_some() {
            restore_library_path();
            match std::env::var("LD_LIBRARY_PATH") {
                Ok(v) => println!("{v}"),
                Err(_) => println!("(none)"),
            }
            return;
        }
        let exe = std::env::current_exe().unwrap();
        let run_child = |ld: Option<&str>, ours: Option<&str>| -> String {
            let mut cmd = std::process::Command::new(&exe);
            cmd.args(["--exact", "tests::a_child_sees_the_users_library_path_not_the_appimages", "--nocapture"]);
            cmd.env("FLLM_TEST_CHILD_RESTORE", "1");
            match ld { Some(v) => { cmd.env("LD_LIBRARY_PATH", v); } None => { cmd.env_remove("LD_LIBRARY_PATH"); } }
            match ours { Some(v) => { cmd.env("FLLM_APPIMAGE_LIB", v); } None => { cmd.env_remove("FLLM_APPIMAGE_LIB"); } }
            let out = cmd.output().unwrap();
            assert!(out.status.success(), "child ran: {}", String::from_utf8_lossy(&out.stderr));
            let text = String::from_utf8_lossy(&out.stdout);
            // the harness prints test-result lines too; our line is a bare value on its own line
            text.lines().find(|l| *l == "/home/user/lib" || *l == "/keep/me" || *l == "(none)").unwrap_or("").to_string()
        };
        assert_eq!(run_child(Some("/appimage/usr/lib:/home/user/lib"), Some("/home/user/lib")), "/home/user/lib");
        assert_eq!(run_child(Some("/appimage/usr/lib"), Some("")), "(none)");
        assert_eq!(run_child(Some("/keep/me"), None), "/keep/me");
    }
}
