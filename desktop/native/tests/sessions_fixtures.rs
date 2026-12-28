//! The kept half of the Code page's session files: an old `code-sessions.json` (one
//! conversation per folder, or the newer list shape) still loads, and `answer_of` still
//! takes the `<think>` block out of a reply, because the chat search reads both. The
//! compaction/export/title arithmetic of the page went with the page and with it the
//! fixture cases that compared it.

use fllm_app::sessions::Sessions;

#[test]
fn an_older_file_of_one_conversation_per_folder_is_read_as_one_session() {
    let old = r#"{"\/w":[{"kind":"user","text":"hi","sent":null},{"kind":"assistant","text":"hello"}],"/empty":[]}"#;
    let all: Sessions = serde_json::from_str(old).unwrap();
    assert_eq!(all.0["/w"].len(), 1);
    assert_eq!(all.0["/w"][0].items.len(), 2);
    assert!(all.0["/empty"].is_empty());
    let new = serde_json::to_string(&all).unwrap();
    let again: Sessions = serde_json::from_str(&new).unwrap();
    assert_eq!(again.0["/w"][0].items.len(), 2);
}

#[test]
fn the_newer_list_shape_loads_with_its_fields() {
    let text = r#"{"\/w":[{"id":"s1","title":"T","titleLocked":true,"time":42.0,"items":[{"kind":"user","text":"hi"}],"todos":[],"marks":[],"compaction":null}]}"#;
    let all: Sessions = serde_json::from_str(text).unwrap();
    let rec = &all.0["/w"][0];
    assert_eq!((rec.id.as_str(), rec.title.as_str()), ("s1", "T"));
    assert_eq!(rec.items.len(), 1);
}
