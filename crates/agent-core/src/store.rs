//! What the app remembers between launches, as small JSON files in its data
//! folder: settings, the chats (each with the folder it worked in), and per
//! workspace folder the undo history.
//! Writes go to a temp file first, so a crash never leaves half a file.

use std::path::{Path, PathBuf};

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::agent::Turn;
use crate::changes::ChangeLog;

/// Chat turns kept per folder (older ones are dropped from disk and from the
/// model's context alike).
pub const MAX_TURNS: usize = 200;
/// Undo steps kept per folder.
pub const MAX_UNDO: usize = 50;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Settings {
    /// The model the user chose; `None` until they pick one on first launch.
    #[serde(default)]
    pub model_id: Option<String>,
    /// Last folder, reopened on launch.
    #[serde(default)]
    pub workspace: Option<PathBuf>,
    #[serde(default)]
    pub auto_apply: bool,
    #[serde(default)]
    pub thinking: bool,
    #[serde(default = "yes")]
    pub web: bool,
    /// The chat that was open, reopened on launch.
    #[serde(default)]
    pub current_chat: Option<String>,
}

fn yes() -> bool {
    true
}

impl Default for Settings {
    fn default() -> Self {
        Self { model_id: None, workspace: None, auto_apply: false, thinking: false, web: true, current_chat: None }
    }
}

/// One chat. Saved once it has a first turn.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Chat {
    pub id: String,
    /// The first message, shortened; shown in the sidebar.
    pub title: String,
    /// The folder this chat works in.
    pub workspace: Option<PathBuf>,
    pub turns: Vec<Turn>,
    /// Seconds since 1970, for sorting.
    pub updated: u64,
}

/// What the sidebar needs about a chat.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct ChatSummary {
    pub id: String,
    pub title: String,
    pub workspace: Option<PathBuf>,
    pub updated: u64,
}

impl Chat {
    pub fn new(workspace: Option<PathBuf>) -> Self {
        // Milliseconds plus a per-process counter: unique even for two chats
        // created in the same millisecond.
        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed) & 0xffff;
        let millis =
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64);
        Self { id: format!("{millis:x}{seq:04x}"), title: String::new(), workspace, turns: vec![], updated: now() }
    }

    /// Record a finished exchange; the first one names the chat.
    pub fn push(&mut self, turn: Turn) {
        if self.title.is_empty() {
            self.title = title_from(&turn.user);
        }
        self.turns.push(turn);
        self.updated = now();
    }
}

fn now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

/// "fix the spelling mistakes in notes.md please" → "fix the spelling mistakes in notes.md…"
fn title_from(text: &str) -> String {
    let one_line = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut t: String = one_line.chars().take(40).collect();
    if one_line.chars().count() > 40 {
        t = t.trim_end().to_string() + "…";
    }
    t
}

pub struct Store {
    root: PathBuf,
}

impl Store {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    pub fn load_settings(&self) -> Settings {
        read_json(&self.root.join("settings.json")).unwrap_or_default()
    }

    pub fn save_settings(&self, s: &Settings) -> anyhow::Result<()> {
        write_json(&self.root.join("settings.json"), s)
    }

    fn chat_path(&self, id: &str) -> Option<PathBuf> {
        // Ids are hex; anything else could be a path trick.
        (!id.is_empty() && id.chars().all(|c| c.is_ascii_hexdigit()))
            .then(|| self.root.join("chats").join(format!("{id}.json")))
    }

    /// All saved chats, most recent first.
    pub fn list_chats(&self) -> Vec<ChatSummary> {
        let Ok(rd) = std::fs::read_dir(self.root.join("chats")) else { return vec![] };
        let mut chats: Vec<ChatSummary> = rd
            .flatten()
            .filter(|e| e.path().extension().is_some_and(|x| x == "json"))
            .filter_map(|e| read_json::<Chat>(&e.path()))
            .map(|c| ChatSummary { id: c.id, title: c.title, workspace: c.workspace, updated: c.updated })
            .collect();
        chats.sort_by(|a, b| b.updated.cmp(&a.updated).then(b.id.cmp(&a.id)));
        chats
    }

    pub fn load_chat(&self, id: &str) -> Option<Chat> {
        read_json(&self.chat_path(id)?)
    }

    pub fn save_chat(&self, chat: &Chat) -> anyhow::Result<()> {
        let path = self.chat_path(&chat.id).ok_or_else(|| anyhow::anyhow!("bad chat id"))?;
        let mut c = chat.clone();
        let start = c.turns.len().saturating_sub(MAX_TURNS);
        c.turns.drain(..start);
        write_json(&path, &c)
    }

    pub fn delete_chat(&self, id: &str) {
        if let Some(p) = self.chat_path(id) {
            let _ = std::fs::remove_file(p);
        }
    }

    pub fn load_undo(&self, workspace: &Path) -> ChangeLog {
        read_json(&self.folder_file(workspace, "undo.json")).unwrap_or_default()
    }

    pub fn save_undo(&self, workspace: &Path, log: &mut ChangeLog) -> anyhow::Result<()> {
        log.keep_last(MAX_UNDO);
        write_json(&self.folder_file(workspace, "undo.json"), log)
    }

    /// `folders/<hash of the folder path>/<name>`; `folder.txt` beside it
    /// records which folder it was, for anyone looking at the data folder.
    fn folder_file(&self, workspace: &Path, name: &str) -> PathBuf {
        let canon = workspace.canonicalize().unwrap_or_else(|_| workspace.to_path_buf());
        let key = hex::encode(&Sha256::digest(canon.to_string_lossy().as_bytes())[..8]);
        let dir = self.root.join("folders").join(key);
        if !dir.join("folder.txt").exists() {
            let _ = std::fs::create_dir_all(&dir);
            let _ = std::fs::write(dir.join("folder.txt"), canon.to_string_lossy().as_bytes());
        }
        dir.join(name)
    }
}

fn read_json<T: DeserializeOwned>(path: &Path) -> Option<T> {
    let bytes = std::fs::read(path).ok()?;
    serde_json::from_slice(&bytes).ok()
}

fn write_json<T: Serialize + ?Sized>(path: &Path, value: &T) -> anyhow::Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, serde_json::to_vec(value)?)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::changes::ProposedChange;

    #[test]
    fn settings_round_trip_and_default() {
        let d = tempfile::tempdir().unwrap();
        let st = Store::new(d.path());
        assert_eq!(st.load_settings(), Settings::default());
        assert!(st.load_settings().web, "web is on by default");
        let s = Settings {
            model_id: Some("m".into()),
            workspace: Some("/x".into()),
            auto_apply: true,
            ..Default::default()
        };
        st.save_settings(&s).unwrap();
        assert_eq!(st.load_settings(), s);
        // A corrupt file falls back to defaults instead of breaking startup.
        std::fs::write(d.path().join("settings.json"), "{not json").unwrap();
        assert_eq!(st.load_settings(), Settings::default());
    }

    #[test]
    fn chats_are_saved_listed_and_deleted() {
        let d = tempfile::tempdir().unwrap();
        let st = Store::new(d.path());
        assert!(st.list_chats().is_empty());
        let mut a = Chat::new(Some("/a".into()));
        a.push(Turn {
            user: "  write a haiku about the sea\nin haiku.txt please, thanks a lot".into(),
            assistant: "Done.".into(),
        });
        assert_eq!(a.title, "write a haiku about the sea in haiku.txt…");
        st.save_chat(&a).unwrap();
        let mut b = Chat::new(None);
        b.push(Turn { user: "hi".into(), assistant: "Hello.".into() });
        b.updated = a.updated + 10;
        st.save_chat(&b).unwrap();
        assert_ne!(a.id, b.id);
        let list = st.list_chats();
        assert_eq!(list.iter().map(|c| c.title.as_str()).collect::<Vec<_>>(), ["hi", a.title.as_str()], "newest first");
        assert_eq!(st.load_chat(&a.id).unwrap(), a);
        st.delete_chat(&a.id);
        assert_eq!(st.list_chats().len(), 1);
        assert!(st.load_chat("../settings").is_none(), "ids can't escape the chats folder");
        // Capped on disk.
        let mut big = Chat::new(None);
        for i in 0..MAX_TURNS + 5 {
            big.push(Turn { user: format!("q{i}"), assistant: "a".into() });
        }
        st.save_chat(&big).unwrap();
        let back = st.load_chat(&big.id).unwrap();
        assert_eq!(back.turns.len(), MAX_TURNS);
        assert_eq!(back.turns.last().unwrap().user, format!("q{}", MAX_TURNS + 4));
    }

    #[test]
    fn undo_survives_a_restart() {
        let d = tempfile::tempdir().unwrap();
        let ws = d.path().join("ws");
        std::fs::create_dir_all(&ws).unwrap();
        let file = ws.join("notes.md");
        std::fs::write(&file, "old\n").unwrap();
        let st = Store::new(d.path().join("data"));

        let mut log = ChangeLog::new();
        let c = ProposedChange {
            delete: false,
            id: log.next_id(),
            path: "notes.md".into(),
            abs: file.clone(),
            before: Some("old\n".into()),
            after: "new\n".into(),
        };
        log.apply(&c).unwrap();
        st.save_undo(&ws, &mut log).unwrap();
        drop(log);

        let mut restored = st.load_undo(&ws);
        assert_eq!(restored.applied_count(), 1);
        assert!(restored.next_id() > 1, "ids keep counting, so approvals never collide");
        assert_eq!(restored.undo_last().unwrap().as_deref(), Some("notes.md"));
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "old\n");
    }
}
