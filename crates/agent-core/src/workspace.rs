//! The workspace folder the user picked. Every file tool goes through
//! [`Workspace::resolve`], which is the only place paths from the model are
//! turned into real filesystem paths.

use std::path::{Component, Path, PathBuf};

use crate::error::ToolError;

#[derive(Debug, Clone)]
pub struct Workspace {
    root: PathBuf,
}

impl Workspace {
    /// `root` must be an existing directory. It is canonicalised once so that
    /// later prefix checks compare real paths (symlinks resolved).
    pub fn new(root: impl AsRef<Path>) -> anyhow::Result<Self> {
        let root = std::fs::canonicalize(root.as_ref())?;
        anyhow::ensure!(root.is_dir(), "workspace is not a directory: {}", root.display());
        Ok(Self { root })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Turn a model-supplied path (relative to the workspace, or absolute
    /// inside it) into a real path, refusing anything that escapes the root
    /// via `..`, an absolute path elsewhere, or a symlink pointing outside.
    /// Works for paths that don't exist yet (new files), as long as their
    /// nearest existing ancestor is inside the root.
    pub fn resolve(&self, input: &str) -> Result<PathBuf, ToolError> {
        let input = input.trim();
        let input = if input.is_empty() { "." } else { input };
        let candidate = Path::new(input);
        let joined = if candidate.is_absolute() { candidate.to_path_buf() } else { self.root.join(candidate) };

        // Lexical normalisation first, so "a/../../etc" is caught even when
        // the intermediate directories don't exist.
        let mut normal = PathBuf::new();
        for comp in joined.components() {
            match comp {
                Component::ParentDir => {
                    if !normal.pop() {
                        return Err(self.outside(input));
                    }
                }
                Component::CurDir => {}
                other => normal.push(other.as_os_str()),
            }
        }

        // Then resolve symlinks on the longest existing prefix.
        let mut existing = normal.as_path();
        let mut rest: Vec<&std::ffi::OsStr> = Vec::new();
        while !existing.exists() && existing.symlink_metadata().is_err() {
            match (existing.parent(), existing.file_name()) {
                (Some(parent), Some(name)) => {
                    rest.push(name);
                    existing = parent;
                }
                _ => return Err(self.outside(input)),
            }
        }
        let mut real = std::fs::canonicalize(existing).map_err(|_| self.outside(input))?;
        for name in rest.into_iter().rev() {
            real.push(name);
        }

        if real.starts_with(&self.root) { Ok(real) } else { Err(self.outside(input)) }
    }

    /// Path relative to the workspace root, with `/` separators, for showing
    /// to the model and the user.
    pub fn display(&self, path: &Path) -> String {
        let rel = path.strip_prefix(&self.root).unwrap_or(path);
        let s = rel.to_string_lossy().replace('\\', "/");
        if s.is_empty() { ".".into() } else { s }
    }

    fn outside(&self, input: &str) -> ToolError {
        ToolError::new(format!(
            "'{input}' is outside the workspace folder. Use a path relative to the workspace, e.g. 'notes.md' or 'docs/plan.md'."
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ws() -> (tempfile::TempDir, Workspace) {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("docs")).unwrap();
        std::fs::write(dir.path().join("docs/a.md"), "hi").unwrap();
        let ws = Workspace::new(dir.path()).unwrap();
        (dir, ws)
    }

    #[test]
    fn resolves_relative_and_dot() {
        let (_d, ws) = ws();
        assert_eq!(ws.resolve("docs/a.md").unwrap(), ws.root().join("docs/a.md"));
        assert_eq!(ws.resolve(".").unwrap(), ws.root());
        assert_eq!(ws.resolve("").unwrap(), ws.root());
        assert_eq!(ws.resolve("./docs/../docs/a.md").unwrap(), ws.root().join("docs/a.md"));
    }

    #[test]
    fn allows_new_files_inside() {
        let (_d, ws) = ws();
        assert_eq!(ws.resolve("docs/new/b.md").unwrap(), ws.root().join("docs/new/b.md"));
    }

    #[test]
    fn rejects_parent_escape() {
        let (_d, ws) = ws();
        assert!(ws.resolve("../x").is_err());
        assert!(ws.resolve("docs/../../x").is_err());
        assert!(ws.resolve("nope/../../x").is_err());
    }

    #[test]
    fn rejects_absolute_outside_allows_absolute_inside() {
        let (_d, ws) = ws();
        assert!(ws.resolve("/etc/passwd").is_err());
        let inside = ws.root().join("docs/a.md");
        assert_eq!(ws.resolve(inside.to_str().unwrap()).unwrap(), inside);
    }

    #[cfg(unix)]
    #[test]
    fn rejects_symlink_escapes() {
        let (_d, ws) = ws();
        let outside = tempfile::tempdir().unwrap();
        std::fs::write(outside.path().join("secret.txt"), "s").unwrap();
        std::os::unix::fs::symlink(outside.path(), ws.root().join("link")).unwrap();
        std::os::unix::fs::symlink(outside.path().join("secret.txt"), ws.root().join("f")).unwrap();
        assert!(ws.resolve("link/secret.txt").is_err());
        assert!(ws.resolve("link/new.txt").is_err(), "new file through symlinked dir");
        assert!(ws.resolve("f").is_err());
    }

    #[test]
    fn display_is_relative() {
        let (_d, ws) = ws();
        assert_eq!(ws.display(&ws.root().join("docs/a.md")), "docs/a.md");
        assert_eq!(ws.display(ws.root()), ".");
    }
}
