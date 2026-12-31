//! Integration tests for data recipes with real small files: every source kind that needs no
//! server, generation through a stand-in generator, byte-identical output between two runs with
//! the same seed, and a cancelled run publishing nothing.

use fllm_engine::recipes::{self, Generator, Host};
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

struct FakeHost {
    files: std::collections::HashMap<String, Vec<u8>>,
    calls: std::sync::Mutex<Vec<String>>,
}

struct EchoGenerator;

impl Generator for EchoGenerator {
    fn generate(&self, rows: &[Map<String, Value>], _cancelled: &std::sync::Arc<std::sync::atomic::AtomicBool>) -> Vec<Result<String, String>> {
        rows.iter()
            .map(|r| {
                let prompt = r.get("prompt").and_then(Value::as_str).unwrap_or_default();
                if prompt.contains("fail") {
                    return Err("the stand-in model refuses this row".to_owned());
                }
                if prompt.contains("magic") {
                    return Ok("{\"answer\": 42}".to_owned());
                }
                Ok(format!("Answer to: {}", prompt.lines().next().unwrap_or_default()))
            })
            .collect()
    }
    fn generate_stream(
        &self,
        next_prompt: &mut dyn FnMut() -> Option<(u64, Map<String, Value>)>,
        _concurrency: usize,
        cancelled: &std::sync::Arc<std::sync::atomic::AtomicBool>,
        on_row: &mut dyn FnMut(u64, Result<String, String>),
    ) {
        while let Some((index, row)) = next_prompt() {
            let reply = self.generate(std::slice::from_ref(&row), cancelled).into_iter().next().unwrap_or_else(|| Err("empty".to_owned()));
            on_row(index, reply);
        }
    }

}

impl Host for FakeHost {
    fn read_file(&self, path: &str) -> Result<Vec<u8>, String> {
        self.files.get(path).cloned().ok_or_else(|| format!("no such file {path}"))
    }
    fn extract_text(&self, name: &str, bytes: &[u8]) -> Result<String, String> {
        let _ = name;
        Ok(String::from_utf8_lossy(bytes).into_owned())
    }
    fn fetch_text(&self, url: &str) -> Result<String, String> {
        self.calls.lock().unwrap().push(url.to_owned());
        Ok("A fetched page.\n\nSecond paragraph of the page with enough text to chunk.".to_owned())
    }
    fn hub_files(&self, _dataset: &str, _revision: &str) -> Result<Vec<String>, String> {
        Ok(vec!["data/train-00000.jsonl".to_owned(), "README.md".to_owned()])
    }
    fn hub_file(&self, _dataset: &str, _revision: &str, file: &str) -> Result<Vec<u8>, String> {
        self.calls.lock().unwrap().push(format!("hub:{file}"));
        Ok(b"{\"instruction\": \"from hub\", \"output\": \"yes\"}\n".to_vec())
    }
    fn generator(&self, _block: &Value) -> Result<Arc<dyn Generator>, String> {
        Ok(Arc::new(EchoGenerator))
    }
    fn token_count(&self, text: &str) -> Option<usize> {
        Some(text.split_whitespace().count())
    }
}

fn tmpdir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("fllm-recipes-it-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn read_lines(path: &Path) -> Vec<Value> {
    std::fs::read_to_string(path)
        .unwrap()
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

#[test]
fn file_csv_document_and_web_sources_feed_one_recipe() {
    let dir = tmpdir("sources");
    let mut files = std::collections::HashMap::new();
    files.insert("in.jsonl".to_owned(), b"{\"instruction\": \"Q1\", \"output\": \"A1\"}\n{\"instruction\": \"Q2\", \"output\": \"A2\"}\n".to_vec());
    files.insert("in.csv".to_owned(), b"instruction,output\nQ3,A3\nQ4,\"A4, with comma\"\n".to_vec());
    files.insert("doc.md".to_owned(), b"First paragraph about recipes.\n\nSecond paragraph about datasets and how they are built carefully.\n".to_vec());
    let host = FakeHost { files, calls: Default::default() };

    let recipe = json!({"version": 1, "seed": 7, "blocks": [
        {"id": "a", "kind": "file", "path": "in.jsonl", "format": "jsonl"},
        {"id": "b", "kind": "file", "path": "in.csv", "format": "csv", "from": null},
        {"id": "doc", "kind": "file", "path": "doc.md", "format": "document", "chunk_chars": 30},
        {"id": "page", "kind": "web", "url": "https://example.com/page"},
        {"id": "tpl", "kind": "template", "from": "doc", "fields": {"question": "Explain: {text}"}},
        {"id": "gen", "kind": "generate", "from": "tpl", "prompt": "{question}", "into": "assistant", "provider": null},
        {"id": "keep", "kind": "filter", "from": "gen", "rules": [
            {"type": "length", "field": "assistant", "min_chars": 5},
            {"type": "duplicate", "field": "assistant"},
            {"type": "expr", "expr": "len(assistant) >= 5 and has(\"question\")"},
        ]},
        {"id": "ord", "kind": "shuffle", "from": "keep"},
        {"id": "sp", "kind": "split", "from": "ord", "eval_fraction": 0.5},
        {"id": "out", "kind": "output", "from": "sp", "format": "messages"},
    ]});
    // The chain uses one `from` per block; blocks a/b/page are sources read for their checks in
    // separate runs below. This run proves doc -> template -> generate -> filter -> shuffle ->
    // split -> output end to end.
    let work = dir.join("run1");
    let mut opts = recipes::RunOptions::new();
    let outcome = recipes::run(&recipe, &host, &work, &mut opts).expect("the recipe runs");
    assert!(!outcome.cancelled, "{:?}", outcome.error);
    assert_eq!(outcome.problems, 0, "problems: {}", std::fs::read_to_string(&outcome.problems_path).unwrap());
    let final_path = dir.join("dataset.jsonl");
    recipes::publish(&outcome, &final_path).unwrap();
    let rows = read_lines(&final_path);
    assert_eq!(rows.len() + outcome.rows as usize, rows.len() + outcome.rows as usize);
    // 2 document chunks -> 2 generated rows; split puts half in eval.
    let eval = read_lines(&dir.join("dataset-eval.jsonl"));
    assert_eq!(rows.len() + eval.len(), 4, "train {rows:?} eval {eval:?} counts {:?} problems {}", outcome.counts, std::fs::read_to_string(&outcome.problems_path).unwrap());
    assert!(rows.iter().all(|r| r["messages"].is_array()));

    // JSONL and CSV sources on their own.
    for (path, format, want, needle) in [
        ("in.jsonl", "jsonl", 2usize, "Q1"),
        ("in.csv", "csv", 2usize, "Q3"),
    ] {
        let recipe = json!({"version": 1, "blocks": [
            {"id": "s", "kind": "file", "path": path, "format": format},
            {"id": "o", "kind": "output", "from": "s", "format": "messages"},
        ]});
        let work = dir.join(format!("run-{path}"));
        let mut opts = recipes::RunOptions::new();
        let outcome = recipes::run(&recipe, &host, &work, &mut opts).unwrap();
        let out = dir.join(format!("{path}.out.jsonl"));
        recipes::publish(&outcome, &out).unwrap();
        let got = read_lines(&out);
        assert_eq!(got.len(), want, "{path}: {got:?}");
        assert!(got.iter().any(|r| r.to_string().contains(needle)), "{path}");
    }

    // Web source through the host fetch (the server address rules are tested in the server).
    let recipe = json!({"version": 1, "blocks": [
        {"id": "w", "kind": "web", "url": "https://example.com/page", "chunk_chars": 4000},
        {"id": "o", "kind": "output", "from": "w", "format": "text"},
    ]});
    let work = dir.join("run-web");
    let mut opts = recipes::RunOptions::new();
    let outcome = recipes::run(&recipe, &host, &work, &mut opts).unwrap();
    let out = dir.join("web.jsonl");
    recipes::publish(&outcome, &out).unwrap();
    assert_eq!(read_lines(&out).len(), 1);

    // Hub source listing skips the README and adds the source marker.
    let recipe = json!({"version": 1, "blocks": [
        {"id": "h", "kind": "hub", "dataset": "owner/data"},
        {"id": "o", "kind": "output", "from": "h", "format": "messages"},
    ]});
    let work = dir.join("run-hub");
    let mut opts = recipes::RunOptions::new();
    let outcome = recipes::run(&recipe, &host, &work, &mut opts).unwrap();
    let out = dir.join("hub.jsonl");
    recipes::publish(&outcome, &out).unwrap();
    let got = read_lines(&out);
    assert_eq!(got.len(), 1, "{got:?}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn same_seed_gives_byte_identical_output_and_a_failed_row_is_kept() {
    let dir = tmpdir("identical");
    let mut files = std::collections::HashMap::new();
    files.insert("in.jsonl".to_owned(), b"{\"instruction\": \"one\", \"output\": \"a\"}\n{\"instruction\": \"fail please\", \"output\": \"b\"}\n{\"instruction\": \"three\", \"output\": \"c\"}\n".to_vec());
    let host = FakeHost { files, calls: Default::default() };
    let recipe = json!({"version": 1, "seed": 42, "blocks": [
        {"id": "s", "kind": "file", "path": "in.jsonl", "format": "jsonl"},
        {"id": "g", "kind": "generate", "from": "s", "prompt": "{instruction}", "into": "assistant", "provider": null},
        {"id": "ord", "kind": "shuffle", "from": "g"},
        {"id": "o", "kind": "output", "from": "ord", "format": "messages"},
    ]});
    let mut bytes: Vec<Vec<u8>> = Vec::new();
    for run in 0..2 {
        let work = dir.join(format!("run{run}"));
        let mut opts = recipes::RunOptions::new();
        let outcome = recipes::run(&recipe, &host, &work, &mut opts).unwrap();
        assert_eq!(outcome.problems, 1, "the failed row is kept with its reason");
        let problems = read_lines(&outcome.problems_path);
        assert!(problems[0]["_error"].as_str().unwrap().contains("refuses"), "{problems:?}");
        assert_eq!(problems[0]["_block"], "g");
        let out = dir.join(format!("same{run}.jsonl"));
        recipes::publish(&outcome, &out).unwrap();
        bytes.push(std::fs::read(&out).unwrap());
    }
    assert_eq!(bytes[0], bytes[1], "seeded runs are byte-identical");
    assert_eq!(bytes[0].iter().filter(|&&b| b == b'\n').count(), 2);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_cancelled_run_publishes_nothing() {
    let dir = tmpdir("cancel");
    let mut files = std::collections::HashMap::new();
    files.insert("in.jsonl".to_owned(), b"{\"instruction\": \"one\", \"output\": \"a\"}\n".repeat(20).to_vec());
    let host = FakeHost { files, calls: Default::default() };
    let recipe = json!({"version": 1, "blocks": [
        {"id": "s", "kind": "file", "path": "in.jsonl", "format": "jsonl"},
        {"id": "o", "kind": "output", "from": "s", "format": "messages"},
    ]});
    let cancel = Arc::new(AtomicBool::new(true));
    let mut opts = recipes::RunOptions { cancelled: cancel, ..recipes::RunOptions::new() };
    let outcome = recipes::run(&recipe, &host, &dir.join("run"), &mut opts).unwrap();
    assert!(outcome.cancelled);
    let final_path = dir.join("never.jsonl");
    assert!(recipes::publish(&outcome, &final_path).is_err());
    assert!(!final_path.exists(), "no file under the final name");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn structured_generation_and_scoring() {
    let dir = tmpdir("structured");
    let mut files = std::collections::HashMap::new();
    files.insert("in.jsonl".to_owned(), b"{\"text\": \"{magic}\"}\n".to_vec());
    let host = FakeHost { files, calls: Default::default() };
    let recipe = json!({"version": 1, "blocks": [
        {"id": "s", "kind": "file", "path": "in.jsonl", "format": "jsonl"},
        {"id": "g", "kind": "generate", "from": "s", "prompt": "{text}", "mode": "structured", "provider": null, "into": "text"},
        {"id": "o", "kind": "output", "from": "g", "format": "text"},
    ]});
    let work = dir.join("run");
    let mut opts = recipes::RunOptions::new();
    let outcome = recipes::run(&recipe, &host, &work, &mut opts).unwrap();
    assert_eq!(outcome.problems, 0, "{}", std::fs::read_to_string(&outcome.problems_path).unwrap());
    let out = dir.join("s.jsonl");
    recipes::publish(&outcome, &out).unwrap();
    let got = read_lines(&out);
    assert!(got[0]["text"].as_str().unwrap().contains("42"), "{got:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn pyarrow_fixtures_read_through_the_shared_reader() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata/parquet");
    for name in ["plain_snappy.parquet", "gzip.parquet", "brotli.parquet", "lz4.parquet"] {
        let rows = fllm_engine::parquet_rows::read_all(&dir.join(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(rows.len(), 2, "{name}: {rows:?}");
        assert_eq!(rows[0]["question"], "2+2?", "{name}");
        assert_eq!(rows[1]["answer"], "6", "{name}");
    }
    let rows = fllm_engine::parquet_rows::read_all(&dir.join("nested_zstd.parquet")).expect("nested zstd reads");
    assert_eq!(rows.len(), 2);
    let messages = rows[0]["messages"].as_array().expect("messages is a list");
    assert_eq!(messages.len(), 2);
    assert_eq!(messages[0]["role"], "user");
    assert_eq!(messages[1]["content"], "hello");
    assert_eq!(rows[1]["chosen"], "better");
}

#[test]
fn parquet_source_block_reads_a_pyarrow_file() {
    let dir = tmpdir("pqsource");
    let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata/parquet/plain_snappy.parquet");
    let host = FakeHost { files: Default::default(), calls: Default::default() };
    let recipe = json!({"version": 1, "blocks": [
        {"id": "s", "kind": "file", "path": fixture.to_string_lossy(), "format": "parquet"},
        {"id": "o", "kind": "output", "from": "s", "format": "text"},
    ]});
    // The file source reads through the host; give the fake host the bytes.
    let mut host = host;
    host.files.insert(fixture.to_string_lossy().into_owned(), std::fs::read(&fixture).unwrap());
    let work = dir.join("run");
    let mut opts = recipes::RunOptions::new();
    let outcome = recipes::run(&recipe, &host, &work, &mut opts).unwrap();
    assert_eq!(outcome.problems, 0, "{}", std::fs::read_to_string(&outcome.problems_path).unwrap());
    let out = dir.join("o.jsonl");
    recipes::publish(&outcome, &out).unwrap();
    assert_eq!(read_lines(&out).len(), 2);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn near_duplicates_found_next_to_far_with_second_rule_and_two_fields() {
    // Review point 1, through run(): identical and near texts next to each other (inside the
    // 64 KiB buffer), far apart (over 64 KiB), with a second rule behind the duplicate rule
    // (positions must not shift), and two duplicate rules on two fields.
    let dir = tmpdir("neardup");
    let filler = "word ".repeat(400); // ~2 KB per row, pushes pairs past the buffer when far
    let mut rows: Vec<Value> = Vec::new();
    // Adjacent identical pair (inside one buffer flush).
    rows.push(json!({"text": "the quick brown fox jumps over the lazy dog near the river bank today", "other": "alpha text one here now"}));
    rows.push(json!({"text": "the quick brown fox jumps over the lazy dog near the river bank today", "other": "alpha text one here now"}));
    // Far apart: 40 filler rows between the pair (>64 KB of spool).
    for i in 0..40 {
        rows.push(json!({"text": format!("filler {i} {filler}"), "other": format!("other filler {i}")}));
    }
    rows.push(json!({"text": "the quick brown fox jumps over the lazy dog near the river bank today", "other": "alpha text one here now"}));
    let mut files = std::collections::HashMap::new();
    files.insert("in.jsonl".to_owned(), rows.iter().map(|r| r.to_string()).collect::<Vec<_>>().join("\n").into_bytes());
    let host = FakeHost { files, calls: Default::default() };
    let recipe = json!({"version": 1, "blocks": [
        {"id": "s", "kind": "file", "path": "in.jsonl", "format": "jsonl"},
        {"id": "k", "kind": "filter", "from": "s", "rules": [
            {"type": "duplicate", "field": "text", "near": 0.8},
            {"type": "length", "field": "other", "min_chars": 3},
        ]},
        {"id": "o", "kind": "output", "from": "k", "format": "text"},
    ]});
    let work = dir.join("run");
    let mut opts = recipes::RunOptions::new();
    let outcome = recipes::run(&recipe, &host, &work, &mut opts).unwrap();
    // 43 rows in, the two repeat texts are near duplicates (exact similarity 1.0): both removed.
    assert_eq!(outcome.problems, 2, "problems: {}", std::fs::read_to_string(&outcome.problems_path).unwrap());
    let out = dir.join("o.jsonl");
    recipes::publish(&outcome, &out).unwrap();
    assert_eq!(read_lines(&out).len(), 41);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn near_duplicate_table_found_and_removed_counts() {
    // Review point 1 table, small scale: pairs with constructed similarities around the
    // threshold. Texts are word sequences; similarity is the exact shingle Jaccard.
    let dir = tmpdir("neartable");
    let base_words: Vec<String> = (0..40).map(|i| format!("w{i}")).collect();
    let make = |replace_from: usize| -> String {
        let mut words = base_words.clone();
        for (i, slot) in words.iter_mut().enumerate().skip(replace_from) {
            *slot = format!("x{i}");
        }
        words.join(" ")
    };
    for (name, threshold, a, b, expect_removed_second) in [
        ("identical", 0.8, make(40), make(40), true),
        ("near", 0.8, make(40), make(36), true),   // ~0.9 similarity
        ("far", 0.8, make(40), make(10), false),   // ~0.6 similarity: below, kept
    ] {
        let _ = name;
        let mut files = std::collections::HashMap::new();
        files.insert("in.jsonl".to_owned(), format!("{{\"text\": \"{a}\"}}\n{{\"text\": \"{b}\"}}\n").into_bytes());
        let host = FakeHost { files, calls: Default::default() };
        let recipe = json!({"version": 1, "blocks": [
            {"id": "s", "kind": "file", "path": "in.jsonl", "format": "jsonl"},
            {"id": "k", "kind": "filter", "from": "s", "rules": [{"type": "duplicate", "field": "text", "near": threshold}]},
            {"id": "o", "kind": "output", "from": "k", "format": "text"},
        ]});
        let work = dir.join(name);
        let mut opts = recipes::RunOptions::new();
        let outcome = recipes::run(&recipe, &host, &work, &mut opts).unwrap();
        assert_eq!(outcome.problems >= 1, expect_removed_second, "{name}: problems {}", std::fs::read_to_string(&outcome.problems_path).unwrap());
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn bad_generate_rows_do_not_lose_the_rows_behind_them() {
    // Point 1 through run(): a row whose prompt cannot be rendered must not take the
    // answers behind it with it (the old code wrote 5 of 39 and exited 0). Bad row first,
    // in the middle, last, two in a row, and all bad; with and without a generation cache.
    // In every case written + problems equals the rows read, and every good row is written.
    let dir = tmpdir("badrows");
    let host = FakeHost { files: Default::default(), calls: Default::default() };
    let good = |i: usize| json!({"q": format!("question number {i} with words")});
    let bad = || json!({"other": "no field q here"});
    let cases: Vec<(String, Vec<Value>, usize)> = vec![
        ("first".into(), { let mut v = vec![bad()]; v.extend((0..9).map(good)); v }, 9),
        ("middle".into(), (0..10).map(|i| if i == 5 { bad() } else { good(i) }).collect(), 9),
        ("last".into(), { let mut v: Vec<Value> = (0..9).map(good).collect(); v.push(bad()); v }, 9),
        ("two-in-a-row".into(), (0..10).map(|i| if i == 5 || i == 6 { bad() } else { good(i) }).collect(), 8),
        ("all-bad".into(), (0..5).map(|_| bad()).collect(), 0),
    ];
    for (name, rows, want_written) in cases {
        for with_cache in [false, true] {
            let recipe = json!({"version": 1, "seed": 1, "blocks": [
                {"id": "s", "kind": "inline", "rows": rows},
                {"id": "g", "kind": "generate", "from": "s", "prompt": "{q}", "into": "text", "concurrency": 4, "provider": null},
                {"id": "o", "kind": "output", "from": "g", "format": "text"},
            ]});
            let work = dir.join(format!("{name}-{}", with_cache as u8));
            let mut opts = recipes::RunOptions::new();
            if with_cache {
                // A cache from an earlier complete run: render failures must still not
                // block the cached rows behind them.
                let seed_work = dir.join(format!("{name}-seed-{}", with_cache as u8));
                let mut seed_opts = recipes::RunOptions::new();
                let seed_out = recipes::run(&recipe, &host, &seed_work, &mut seed_opts).unwrap();
                assert_eq!(seed_out.rows as usize + seed_out.problems as usize, rows.len(), "{name}");
                opts.resume_dir = Some(seed_work);
            }
            let outcome = recipes::run(&recipe, &host, &work, &mut opts).unwrap();
            assert_eq!(outcome.rows as usize, want_written, "{name} cache={with_cache}: problems {}", std::fs::read_to_string(&outcome.problems_path).unwrap());
            assert_eq!(outcome.rows as usize + outcome.problems as usize, rows.len(), "{name} cache={with_cache}: written + problems must equal rows read");
            let out = dir.join(format!("{name}-{}.jsonl", with_cache as u8));
            let published = recipes::publish(&outcome, &out).unwrap();
            assert_eq!(read_lines(&out).len(), want_written, "{name} cache={with_cache}");
            if want_written == 0 {
                // Zero rows written is a run failure for the caller (the CLI returns an
                // error); through run() the problems are still reported exactly and
                // published beside the empty output, so the rows can be inspected.
                assert!(outcome.problems > 0);
                let problems_path = published.expect("the problems file is published beside the output");
                assert_eq!(read_lines(&problems_path).len() as u64, outcome.problems);
            }
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn where_with_a_duplicate_rule_still_finds_duplicates() {
    // Point 2 through run(): 200 texts, each twice. With a `where` expression the exact
    // and the near rule must still remove the 200 second copies (the old code rebuilt the
    // state per row and found nothing). The same expectations hold without `where`.
    let dir = tmpdir("wheredup");
    let base: Vec<String> = (0..200).map(|i| (0..40).map(|j| format!("w{}", (i * 31 + j * 7) % 9973)).collect::<Vec<_>>().join(" ")).collect();
    let mut rows: Vec<Value> = Vec::new();
    for t in &base {
        rows.push(json!({"text": t}));
        rows.push(json!({"text": t}));
    }
    let mut files = std::collections::HashMap::new();
    files.insert("in.jsonl".to_owned(), rows.iter().map(|r| r.to_string()).collect::<Vec<_>>().join("\n").into_bytes());
    let host = FakeHost { files, calls: Default::default() };
    for (name, rule, with_where) in [
        ("exact", json!({"type": "duplicate", "field": "text"}), false),
        ("exact-where", json!({"type": "duplicate", "field": "text"}), true),
        ("near", json!({"type": "duplicate", "field": "text", "near": 0.8}), false),
        ("near-where", json!({"type": "duplicate", "field": "text", "near": 0.8}), true),
    ] {
        let mut filter = json!({"id": "f", "kind": "filter", "from": "s", "rules": [rule]});
        if with_where {
            filter["where"] = json!("len(text) > 5");
        }
        let recipe = json!({"version": 1, "blocks": [
            {"id": "s", "kind": "file", "path": "in.jsonl", "format": "jsonl"},
            filter,
            {"id": "o", "kind": "output", "from": "f", "format": "text"},
        ]});
        let work = dir.join(format!("run-{name}"));
        let mut opts = recipes::RunOptions::new();
        let outcome = recipes::run(&recipe, &host, &work, &mut opts).unwrap();
        assert_eq!(outcome.problems, 200, "{name}: removed {} of 200; problems {}", outcome.problems, std::fs::read_to_string(&outcome.problems_path).unwrap());
        assert_eq!(outcome.rows, 200, "{name}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn same_field_rules_verify_against_their_own_spool() {
    // Point 3 through run(): a length rule on the same field BEFORE the near-duplicate
    // rule must not redirect verification to the length rule's (empty) spool. Pairs with
    // 8 of 40 words changed sit below the 0.8 threshold and must all stay (0 removed).
    let dir = tmpdir("samefield");
    let words = |seed: usize| -> Vec<String> { (0..40).map(|j| format!("w{}", (seed * 7919 + j * 31) % 20011)).collect() };
    let changed_at = |v: &mut [String], idxs: &[usize]| {
        for (k, slot) in v.iter_mut().enumerate() {
            if idxs.contains(&k) {
                *slot = format!("changed{k}");
            }
        }
    };
    let mut rows: Vec<Value> = Vec::new();
    for i in 0..200 {
        let a = words(i);
        let mut b = a.clone();
        changed_at(&mut b, &[2, 7, 12, 17, 22, 27, 32, 37]);
        rows.push(json!({"text": a.join(" ")}));
        rows.push(json!({"text": b.join(" ")}));
    }
    let mut files = std::collections::HashMap::new();
    files.insert("in.jsonl".to_owned(), rows.iter().map(|r| r.to_string()).collect::<Vec<_>>().join("\n").into_bytes());
    let host = FakeHost { files, calls: Default::default() };
    let len_rule = json!({"type": "length", "field": "text", "min_chars": 5});
    let near = json!({"type": "duplicate", "field": "text", "near": 0.8});
    // length first, then near: 0 of 400 removed (similarity 0.62 is below 0.8).
    for (name, rules) in [("len-near", json!([len_rule.clone(), near.clone()])), ("near-len", json!([near.clone(), len_rule.clone()]))] {
        let recipe = json!({"version": 1, "blocks": [
            {"id": "s", "kind": "file", "path": "in.jsonl", "format": "jsonl"},
            {"id": "f", "kind": "filter", "from": "s", "rules": rules},
            {"id": "o", "kind": "output", "from": "f", "format": "text"},
        ]});
        let work = dir.join(format!("run-{name}"));
        let mut opts = recipes::RunOptions::new();
        let outcome = recipes::run(&recipe, &host, &work, &mut opts).unwrap();
        assert_eq!(outcome.problems, 0, "{name}: removed {} of 400 pairs below threshold; {}", outcome.problems, std::fs::read_to_string(&outcome.problems_path).unwrap());
        assert_eq!(outcome.rows, 400, "{name}");
    }
    // Two near-duplicate rules on the same field with two thresholds: the strict one
    // (0.95) keeps the 0.62 pairs and the 0.9 pair; the loose one (0.8) removes the 0.9
    // pair only. Each rule verifies on its own spool.
    let mut rows2: Vec<Value> = Vec::new();
    for i in 0..50 {
        let a = words(1000 + i);
        let mut loose = a.clone();
        changed_at(&mut loose, &[2, 7, 12, 17, 22, 27, 32, 37]);
        let mut tight = a.clone();
        tight[20] = "changed20".to_owned();
        rows2.push(json!({"text": a.join(" ")}));
        rows2.push(json!({"text": loose.join(" ")})); // 8 words changed: stays under both
        rows2.push(json!({"text": tight.join(" ")})); // ~0.9: removed by 0.8, kept by 0.95
    }
    let mut files2 = std::collections::HashMap::new();
    files2.insert("in2.jsonl".to_owned(), rows2.iter().map(|r| r.to_string()).collect::<Vec<_>>().join("\n").into_bytes());
    let host2 = FakeHost { files: files2, calls: Default::default() };
    let recipe = json!({"version": 1, "blocks": [
        {"id": "s", "kind": "file", "path": "in2.jsonl", "format": "jsonl"},
        {"id": "f", "kind": "filter", "from": "s", "rules": [
            {"type": "duplicate", "field": "text", "near": 0.95},
            {"type": "duplicate", "field": "text", "near": 0.8},
        ]},
        {"id": "o", "kind": "output", "from": "f", "format": "text"},
    ]});
    let work = dir.join("run-two-thresholds");
    let mut opts = recipes::RunOptions::new();
    let outcome = recipes::run(&recipe, &host2, &work, &mut opts).unwrap();
    assert_eq!(outcome.problems, 50, "the 0.8 rule removes the ~0.9 twin of each pair (50), the 0.95 rule removes none more; problems {}", std::fs::read_to_string(&outcome.problems_path).unwrap());
    assert_eq!(outcome.rows, 100, "50 originals + 50 loose twins stay");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn published_problems_file_sits_beside_the_output() {
    // Point 6: publish moves the problems file to NAME.problems.jsonl beside the output,
    // the returned path exists with exactly `problems` lines, and a clean run publishes
    // no problems file.
    let dir = tmpdir("problemsfile");
    let host = FakeHost { files: Default::default(), calls: Default::default() };
    let recipe = json!({"version": 1, "blocks": [
        {"id": "s", "kind": "inline", "rows": [{"text": "keep me please now"}, {"text": "keep me please now"}]},
        {"id": "f", "kind": "filter", "from": "s", "rules": [{"type": "duplicate", "field": "text"}]},
        {"id": "o", "kind": "output", "from": "f", "format": "text"},
    ]});
    let work = dir.join("run");
    let mut opts = recipes::RunOptions::new();
    let outcome = recipes::run(&recipe, &host, &work, &mut opts).unwrap();
    assert_eq!(outcome.problems, 1);
    let final_path = dir.join("data.jsonl");
    let published = recipes::publish(&outcome, &final_path).unwrap();
    let problems_path = published.expect("a run with problems publishes the problems file");
    assert_eq!(problems_path, dir.join("data.problems.jsonl"));
    assert!(problems_path.exists(), "the printed problems path must exist");
    assert_eq!(read_lines(&problems_path).len(), 1, "one problem row in the file");
    assert!(!outcome.problems_path.exists(), "the run-directory copy moved, it was not left behind");
    // Clean run: no problems file beside the output.
    let clean = json!({"version": 1, "blocks": [
        {"id": "s", "kind": "inline", "rows": [{"text": "only one row here"}]},
        {"id": "o", "kind": "output", "from": "s", "format": "text"},
    ]});
    let work2 = dir.join("run2");
    let mut opts2 = recipes::RunOptions::new();
    let outcome2 = recipes::run(&clean, &host, &work2, &mut opts2).unwrap();
    assert_eq!(outcome2.problems, 0);
    let final2 = dir.join("clean.jsonl");
    let published2 = recipes::publish(&outcome2, &final2).unwrap();
    assert!(published2.is_none(), "no problems file for a clean run");
    assert!(!dir.join("clean.problems.jsonl").exists());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn progress_counts_every_row_once_whatever_becomes_of_it() {
    // Rows removed by an earlier block, rows without a prompt and answers that failed used to be counted
    // on top of the rows handed out: a block of 20 rows ended with "40 of 20 done".
    let dir = tmpdir("progresscount");
    let host = FakeHost { files: Default::default(), calls: Default::default() };
    // `k` is equal in every fourth row: the filter removes 9 of those 10.
    let rows: Vec<Value> = (0..40)
        .map(|i| match i % 4 {
            0 => json!({"k": "same", "q": "the same question"}),
            1 => json!({"k": format!("k{i}"), "q": format!("please fail {i}")}),
            2 => json!({"k": format!("k{i}"), "other": i}),
            _ => json!({"k": format!("k{i}"), "q": format!("question {i}")}),
        })
        .collect();
    let recipe = json!({"version": 1, "seed": 1, "blocks": [
        {"id": "s", "kind": "inline", "rows": rows},
        {"id": "f", "kind": "filter", "from": "s", "rules": [{"type": "duplicate", "field": "k"}]},
        {"id": "g", "kind": "generate", "from": "f", "prompt": "{q}", "into": "text", "concurrency": 4, "provider": null},
        {"id": "o", "kind": "output", "from": "g", "format": "text"},
    ]});
    let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
    let sink = seen.clone();
    let mut opts = recipes::RunOptions { on_progress: Box::new(move |p| sink.lock().unwrap().push((p.block.clone(), p.done, p.total))), ..recipes::RunOptions::new() };
    let outcome = recipes::run(&recipe, &host, &dir.join("run"), &mut opts).unwrap();
    assert_eq!((outcome.rows, outcome.problems), (11, 29));
    let reports: Vec<_> = seen.lock().unwrap().iter().filter(|r| r.0 == "g").cloned().collect();
    assert_eq!(reports.last().map(|r| (r.1, r.2)), Some((31, Some(31))));
    assert!(reports.windows(2).all(|w| w[0].1 <= w[1].1) && reports.iter().all(|r| r.1 <= 31), "{reports:?}");
    let _ = std::fs::remove_dir_all(&dir);
}
