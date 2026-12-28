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

pub fn run() -> iced::Result {
    restore_library_path();
    app::run()
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_child_sees_the_users_library_path_not_the_appimages() {
        // what AppRun sets: ours first, the user's kept in FLLM_APPIMAGE_LIB
        std::env::set_var("LD_LIBRARY_PATH", "/appimage/usr/lib:/home/user/lib");
        std::env::set_var("FLLM_APPIMAGE_LIB", "/home/user/lib");
        restore_library_path();
        assert_eq!(std::env::var("LD_LIBRARY_PATH").unwrap(), "/home/user/lib");
        assert!(std::env::var_os("FLLM_APPIMAGE_LIB").is_none(), "our marker is gone");
        // and a child started now inherits the user's value, never ours
        let out = std::process::Command::new("python3").args(["-c", "import os; print(os.environ.get('LD_LIBRARY_PATH', ''))"]).output().unwrap();
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "/home/user/lib");
        // an empty user value removes the variable entirely
        std::env::set_var("LD_LIBRARY_PATH", "/appimage/usr/lib");
        std::env::set_var("FLLM_APPIMAGE_LIB", "");
        restore_library_path();
        assert!(std::env::var_os("LD_LIBRARY_PATH").is_none());
        // no marker (plain install): untouched
        std::env::set_var("LD_LIBRARY_PATH", "/keep/me");
        restore_library_path();
        assert_eq!(std::env::var("LD_LIBRARY_PATH").unwrap(), "/keep/me");
        std::env::remove_var("LD_LIBRARY_PATH");
    }
}
