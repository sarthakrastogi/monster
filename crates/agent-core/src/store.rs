//! What the app remembers between launches, as small JSON files in its data
//! folder: settings, and per workspace folder the chat and the undo history.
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
}

fn yes() -> bool {
    true
}

impl Default for Settings {
    fn default() -> Self {
        Self { model_id: None, workspace: None, auto_apply: false, thinking: false, web: true }
    }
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

    pub fn load_chat(&self, workspace: &Path) -> Vec<Turn> {
        read_json(&self.folder_file(workspace, "chat.json")).unwrap_or_default()
    }

    pub fn save_chat(&self, workspace: &Path, turns: &[Turn]) -> anyhow::Result<()> {
        let start = turns.len().saturating_sub(MAX_TURNS);
        write_json(&self.folder_file(workspace, "chat.json"), &turns[start..])
    }

    pub fn clear_chat(&self, workspace: &Path) {
        let _ = std::fs::remove_file(self.folder_file(workspace, "chat.json"));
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
    fn chat_is_per_folder_and_capped() {
        let d = tempfile::tempdir().unwrap();
        let (a, b) = (d.path().join("a"), d.path().join("b"));
        std::fs::create_dir_all(&a).unwrap();
        std::fs::create_dir_all(&b).unwrap();
        let st = Store::new(d.path().join("data"));
        let turns: Vec<Turn> =
            (0..MAX_TURNS + 5).map(|i| Turn { user: format!("q{i}"), assistant: format!("a{i}") }).collect();
        st.save_chat(&a, &turns).unwrap();
        let back = st.load_chat(&a);
        assert_eq!(back.len(), MAX_TURNS);
        assert_eq!(back.last().unwrap().user, format!("q{}", MAX_TURNS + 4));
        assert!(st.load_chat(&b).is_empty());
        st.clear_chat(&a);
        assert!(st.load_chat(&a).is_empty());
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
