//! File changes the agent wants to make. Nothing touches disk until a change
//! is approved and applied; every applied change can be undone.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

/// A change proposed by a tool call, waiting for approval.
#[derive(Debug, Clone)]
pub struct ProposedChange {
    pub id: u64,
    /// Workspace-relative path, for display.
    pub path: String,
    pub abs: PathBuf,
    /// File content when the change was proposed; `None` = new file.
    pub before: Option<String>,
    pub after: String,
    /// Move the file to the Trash instead of writing `after` (which is then empty).
    pub delete: bool,
}

/// What the UI shows for a change.
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct ChangeView {
    pub id: u64,
    pub path: String,
    pub is_new_file: bool,
    pub is_delete: bool,
    pub diff: String,
    pub added: usize,
    pub removed: usize,
}

impl ProposedChange {
    pub fn view(&self) -> ChangeView {
        let before = self.before.as_deref().unwrap_or("");
        let diff = similar::TextDiff::from_lines(before, &self.after);
        let (mut added, mut removed) = (0, 0);
        for op in diff.iter_all_changes() {
            match op.tag() {
                similar::ChangeTag::Insert => added += 1,
                similar::ChangeTag::Delete => removed += 1,
                similar::ChangeTag::Equal => {}
            }
        }
        let old_name = if self.before.is_some() { format!("a/{}", self.path) } else { "/dev/null".into() };
        let unified = diff.unified_diff().context_radius(3).header(&old_name, &format!("b/{}", self.path)).to_string();
        ChangeView {
            id: self.id,
            path: self.path.clone(),
            is_new_file: self.before.is_none(),
            is_delete: self.delete,
            diff: unified,
            added,
            removed,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Applied {
    path: String,
    abs: PathBuf,
    before: Option<String>,
    after: String,
    #[serde(default)]
    delete: bool,
}

/// Applied changes, newest last. Saved per workspace so undo survives a restart.
#[derive(Debug, Default, Serialize, Deserialize)]
pub struct ChangeLog {
    next_id: u64,
    applied: Vec<Applied>,
}

impl ChangeLog {
    pub fn new() -> Self {
        Self::default()
    }

    /// Keep only the newest `n` applied changes (older ones can no longer be undone).
    pub fn keep_last(&mut self, n: usize) {
        let extra = self.applied.len().saturating_sub(n);
        self.applied.drain(..extra);
    }

    pub fn next_id(&mut self) -> u64 {
        self.next_id += 1;
        self.next_id
    }

    /// Write the change to disk. Fails if the file changed since the change
    /// was proposed (e.g. the user edited it), so we never clobber their work.
    pub fn apply(&mut self, change: &ProposedChange) -> anyhow::Result<()> {
        let current = read_if_exists(&change.abs)?;
        anyhow::ensure!(
            current == change.before,
            "{} changed on disk since this edit was proposed; not applying it",
            change.path
        );
        if change.delete {
            // The Trash / Recycle Bin, not a permanent delete: the user can
            // always get it back from Finder or Explorer, even without undo.
            move_to_trash(&change.abs)
                .map_err(|e| anyhow::anyhow!("couldn't move {} to the Trash: {e}", change.path))?;
        } else {
            if let Some(parent) = change.abs.parent() {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::write(&change.abs, &change.after)?;
        }
        self.applied.push(Applied {
            path: change.path.clone(),
            abs: change.abs.clone(),
            before: change.before.clone(),
            after: change.after.clone(),
            delete: change.delete,
        });
        Ok(())
    }

    /// Revert the most recent applied change. Returns the path it restored.
    /// Refuses if the file was modified after our change.
    pub fn undo_last(&mut self) -> anyhow::Result<Option<String>> {
        let Some(last) = self.applied.last() else { return Ok(None) };
        let current = read_if_exists(&last.abs)?;
        let untouched = if last.delete { current.is_none() } else { current.as_deref() == Some(last.after.as_str()) };
        anyhow::ensure!(untouched, "{} was modified after the agent's change; undo it by hand", last.path);
        match &last.before {
            Some(content) => std::fs::write(&last.abs, content)?,
            None => std::fs::remove_file(&last.abs)?,
        }
        let last = self.applied.pop().expect("checked above");
        Ok(Some(last.path))
    }

    pub fn applied_count(&self) -> usize {
        self.applied.len()
    }
}

/// Move a file to the Trash / Recycle Bin. On macOS this uses NSFileManager
/// directly: the trash crate's default asks Finder over Apple Events, which
/// pops up an "allow Monstera to control Finder" prompt and fails if denied.
fn move_to_trash(path: &std::path::Path) -> Result<(), trash::Error> {
    #[allow(unused_mut)]
    let mut ctx = trash::TrashContext::default();
    #[cfg(target_os = "macos")]
    {
        use trash::macos::{DeleteMethod, TrashContextExtMacos};
        ctx.set_delete_method(DeleteMethod::NsFileManager);
    }
    ctx.delete(path)
}

pub(crate) fn read_if_exists(path: &std::path::Path) -> anyhow::Result<Option<String>> {
    match std::fs::read_to_string(path) {
        Ok(s) => Ok(Some(s)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e.into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn change(dir: &std::path::Path, name: &str, before: Option<&str>, after: &str, id: u64) -> ProposedChange {
        ProposedChange {
            delete: false,
            id,
            path: name.into(),
            abs: dir.join(name),
            before: before.map(String::from),
            after: after.into(),
        }
    }

    #[test]
    fn apply_and_undo_edit() {
        let d = tempfile::tempdir().unwrap();
        std::fs::write(d.path().join("a.txt"), "one\n").unwrap();
        let mut log = ChangeLog::new();
        log.apply(&change(d.path(), "a.txt", Some("one\n"), "two\n", 1)).unwrap();
        assert_eq!(std::fs::read_to_string(d.path().join("a.txt")).unwrap(), "two\n");
        assert_eq!(log.undo_last().unwrap().as_deref(), Some("a.txt"));
        assert_eq!(std::fs::read_to_string(d.path().join("a.txt")).unwrap(), "one\n");
        assert_eq!(log.undo_last().unwrap(), None);
    }

    #[test]
    fn undo_new_file_deletes_it() {
        let d = tempfile::tempdir().unwrap();
        let mut log = ChangeLog::new();
        log.apply(&change(d.path(), "sub/new.md", None, "x", 1)).unwrap();
        assert!(d.path().join("sub/new.md").exists());
        log.undo_last().unwrap();
        assert!(!d.path().join("sub/new.md").exists());
    }

    #[test]
    fn refuses_to_clobber_external_edits() {
        let d = tempfile::tempdir().unwrap();
        std::fs::write(d.path().join("a.txt"), "user edited\n").unwrap();
        let mut log = ChangeLog::new();
        assert!(log.apply(&change(d.path(), "a.txt", Some("one\n"), "two\n", 1)).is_err());
        assert_eq!(std::fs::read_to_string(d.path().join("a.txt")).unwrap(), "user edited\n");

        std::fs::write(d.path().join("b.txt"), "one\n").unwrap();
        log.apply(&change(d.path(), "b.txt", Some("one\n"), "two\n", 2)).unwrap();
        std::fs::write(d.path().join("b.txt"), "user again\n").unwrap();
        assert!(log.undo_last().is_err());
        assert_eq!(std::fs::read_to_string(d.path().join("b.txt")).unwrap(), "user again\n");
    }

    #[test]
    fn view_counts_lines_and_marks_new_files() {
        let d = tempfile::tempdir().unwrap();
        let v = change(d.path(), "a.txt", Some("a\nb\n"), "a\nc\nd\n", 7).view();
        assert_eq!((v.added, v.removed, v.is_new_file), (2, 1, false));
        assert!(v.diff.contains("-b") && v.diff.contains("+c"));
        let v = change(d.path(), "n.txt", None, "x\n", 8).view();
        assert!(v.is_new_file && v.diff.contains("/dev/null"));
    }
}
