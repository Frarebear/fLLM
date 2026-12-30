//! `fllm-rs run` from the first word to the answer: the real program starts its own server with a tiny model and gets a
//! question through a pipe. The chat once sent a placeholder as the model name, which every server refuses.

use std::io::Write as _;
use std::process::{Command, Stdio};

/// A folder of its own per test, removed at the end.
struct Home(std::path::PathBuf);

impl Home {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("fllm-run-chat-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        Home(dir)
    }
    fn path(&self) -> &std::path::Path {
        &self.0
    }
}

impl Drop for Home {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn program(home: &std::path::Path) -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_fllm-rs"));
    // its own temporary folder too: the server log of `run` has a fixed name there
    c.env("HOME", home).env("USERPROFILE", home).env("FLLM_HOME", home).env("TMPDIR", home).env("TEMP", home).env("TMP", home).env_remove("FLLM_RUN_MODEL").env_remove("FLLM_API_KEY");
    c
}

fn ask(command: &mut Command) -> std::process::Output {
    let mut child = command.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
    child.stdin.take().unwrap().write_all(b"hello there\n").unwrap();
    child.wait_with_output().unwrap()
}

#[test]
fn run_answers_a_question_with_default_options() {
    let home = Home::new("answer");
    let model = home.path().join("some-model.gguf");
    assert!(program(home.path()).arg("make-tiny-model").arg(&model).output().unwrap().status.success());
    // a context smaller than any fixed answer length
    let out = ask(program(home.path()).arg("run").arg(&model).args(["--device", "cpu", "--ctx", "256"]));
    let (text, err) = (String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    assert!(out.status.success(), "{text}\n{err}");
    assert!(!err.contains("HTTP"), "{err}");
    let answer = text.split_once("> ").expect("the prompt sign").1.trim().trim_end_matches('>').trim();
    assert!(!answer.is_empty(), "no answer: {text}\n{err}");
}

#[test]
fn a_piped_question_that_fails_is_an_error() {
    let home = Home::new("error");
    // nothing listens on port 9 (discard) of this computer
    let out = ask(program(home.path()).args(["chat", "--url", "http://127.0.0.1:9", "--model", "m"]));
    assert!(!out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
}
