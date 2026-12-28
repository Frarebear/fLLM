//! The kept session files of the removed Code page: their shape on disk, so an old
//! `code-sessions.json` still loads and the chat search can read its words
//! (`pastsearch.rs`, `app.rs`). Only the loading half stays: nothing writes these files
//! any more, and the compaction/export/title arithmetic of the page went with the page.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

/// One task of the list, as it is kept with a session.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SavedTodo {
    pub content: String,
    pub status: String,
}

/// A picture or file an MCP tool answered with, by reference only (the cache of the server
/// holds the bytes). Kept with the saved sessions so an old Code session file still loads.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MediaItem {
    pub kind: String,
    pub mime: String,
    #[serde(default)]
    pub bytes: u64,
    #[serde(default)]
    pub width: u64,
    #[serde(default)]
    pub height: u64,
    pub url: String,
    #[serde(default)]
    pub sha256: String,
}

/// An item of a saved Code session as it is kept on disk. The Code page is gone, but its session
/// files stay where the user left them and the search index still reads their words, so the
/// shape stays exactly as it was written.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Saved {
    User {
        text: String,
        /// Kept with the session like the messages of the page are kept separately from its view.
        #[serde(default)]
        sent: Option<String>,
    },
    Assistant { text: String },
    Call {
        id: String,
        name: String,
        args: String,
        permission: String,
        ok: bool,
        output: String,
        #[serde(default)]
        sent: Option<String>,
        /// A `task` card keeps the conversation of its sub-agent and its type.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        children: Vec<Saved>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        agent: Option<String>,
        /// A computer card whose screenshot was not kept (`c.gone` of the page).
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        gone: bool,
        /// The media of an MCP answer, by reference only (the cache of the server holds the bytes).
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        media: Vec<MediaItem>,
    },
    Note { text: String },
    /// Kept with the session like the messages of the page are, so the review rounds survive it.
    ReviewFeedback { text: String },
    /// The same for the message of a blocked stop hook.
    StopHook { text: String },
}

/// What the window remembers of the moment a message of yours was sent (the page's `msgIndex`,
/// `todosBefore` and `changeMark` of a user item): the item and the wire message it stands at,
/// the newest change of the server then and the task list then. A revert and a fork cut here.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Mark {
    /// The index of the user item among the items.
    pub item: usize,
    /// The id of the newest change the server knew when the message was sent.
    #[serde(default)]
    pub changes: u64,
    #[serde(default)]
    pub todos: Vec<SavedTodo>,
}

/// The summary that stands for the first `covered` messages of a conversation after
/// `/compact` (`code.messages` of the page is replaced; here the items stay and the wire is cut).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Compaction {
    /// The messages that stand in for the covered ones: the summary and, when the next message is
    /// yours, the line `Understood. …`.
    pub prefix: Vec<(String, String)>,
    pub covered: usize,
    /// The first message of yours that is not summarised: a fork or a revert can go back to it and
    /// to every later one, not to an earlier one (the page forgets their `msgIndex`).
    #[serde(default)]
    pub from_item: usize,
}

/// A session as it is kept: the page's `{ id, title, titleLocked, time, view, messages, todos }`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Record {
    pub id: String,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub title_locked: bool,
    /// Milliseconds since 1970 (`Date.now()`).
    #[serde(default)]
    pub time: f64,
    pub items: Vec<Saved>,
    #[serde(default)]
    pub todos: Vec<SavedTodo>,
    #[serde(default)]
    pub marks: Vec<Mark>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compaction: Option<Compaction>,
}

pub(crate) fn utf16_len(s: &str) -> usize {
    s.encode_utf16().count()
}

pub(crate) fn utf16_slice(s: &str, from: usize, to: usize) -> String {
    let units: Vec<u16> = s.encode_utf16().collect();
    let to = to.min(units.len());
    let from = from.min(to);
    String::from_utf16_lossy(&units[from..to])
}

/// `splitReasoning(text).answer` of the page: what stands outside the `<think>` block.
pub fn answer_of(text: &str) -> String {
    match text.find("<think>") {
        None => text.to_string(),
        Some(open) => match text.find("</think>") {
            None => text[..open].to_string(),
            Some(close) => format!("{}{}", &text[..open], &text[close + "</think>".len()..]),
        },
    }
}

// ---- the file ----------------------------------------------------------------------------------

/// Sessions by folder, in one file next to the chats. An older file kept one conversation per
/// folder; it is read as one session.
#[derive(Debug, Default, Serialize, Deserialize)]
#[serde(from = "RawSessions")]
pub struct Sessions(pub BTreeMap<String, Vec<Record>>);

#[derive(Deserialize)]
#[serde(untagged)]
enum Folder {
    New(Vec<Record>),
    Old(Vec<Saved>),
}

#[derive(Deserialize)]
struct RawSessions(BTreeMap<String, Folder>);

impl From<RawSessions> for Sessions {
    fn from(raw: RawSessions) -> Sessions {
        Sessions(
            raw.0
                .into_iter()
                .map(|(root, folder)| {
                    let list = match folder {
                        Folder::New(list) => list,
                        Folder::Old(items) if items.is_empty() => Vec::new(),
                        Folder::Old(items) => vec![Record { id: format!("kept-{}", root.len()), title: String::new(), title_locked: false, time: 0.0, items, todos: Vec::new(), marks: Vec::new(), compaction: None }],
                    };
                    (root, list)
                })
                .collect(),
        )
    }
}

impl Sessions {
    pub fn load(path: &Path) -> Sessions {
        let Ok(text) = std::fs::read_to_string(path) else { return Sessions::default() };
        match serde_json::from_str(&text) {
            Ok(s) => s,
            Err(_) => {
                let _ = std::fs::rename(path, path.with_extension("damaged.json"));
                Sessions::default()
            }
        }
    }

}

