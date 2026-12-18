//! The tools the model can call. Kept deliberately few and simple for a
//! small model: short descriptions, flat arguments, and error messages that
//! say exactly what to do next.

use serde::Deserialize;
use serde_json::{Value, json};

use crate::changes::{ChangeLog, ProposedChange, read_if_exists};
use crate::error::ToolError;
use crate::workspace::Workspace;

/// Largest tool result we put back into the model's context (characters).
pub const MAX_RESULT_CHARS: usize = 6_000;
const DEFAULT_READ_LINES: usize = 200;
const MAX_FILE_BYTES: u64 = 2 * 1024 * 1024;
const MAX_LIST_ENTRIES: usize = 200;
const SKIP_DIRS: &[&str] = &[".git", "node_modules", "target", ".venv", "__pycache__", ".DS_Store"];

/// Result of running a tool.
#[derive(Debug)]
pub enum ToolOutcome {
    /// Text to hand back to the model.
    Text(String),
    /// A file change that needs approval before it is written.
    Change(ProposedChange),
}

const MAX_SEARCH_HITS: usize = 40;
const MAX_SEARCH_FILES: usize = 5_000;

/// OpenAI-style `tools` array sent with every executor request. Web tools
/// are only offered when the user has the web turned on.
pub fn tool_specs(web: bool) -> Value {
    let mut specs = file_tool_specs();
    if web {
        let a = specs.as_array_mut().expect("array");
        a.push(json!({"type": "function", "function": {
            "name": "web_search",
            "description": "Search the web. Returns titles, addresses and short snippets of the top results.",
            "parameters": {"type": "object", "properties": {
                "query": {"type": "string", "description": "A few search words"}
            }, "required": ["query"]}
        }}));
        a.push(json!({"type": "function", "function": {
            "name": "fetch_page",
            "description": "Read a web page as plain text. Long pages come in parts; use page to read further.",
            "parameters": {"type": "object", "properties": {
                "url": {"type": "string", "description": "Full address starting with https://"},
                "page": {"type": "integer", "description": "Part of the page to read, starting at 1 (default 1)"}
            }, "required": ["url"]}
        }}));
    }
    specs
}

pub fn tool_names(web: bool) -> String {
    tool_specs(web)
        .as_array()
        .map(|a| a.iter().filter_map(|t| t.pointer("/function/name").and_then(Value::as_str)).collect::<Vec<_>>())
        .unwrap_or_default()
        .join(", ")
}

fn file_tool_specs() -> Value {
    json!([
        {"type": "function", "function": {
            "name": "list_dir",
            "description": "List files and folders. Use '.' for the workspace root.",
            "parameters": {"type": "object", "properties": {
                "path": {"type": "string", "description": "Folder path relative to the workspace"},
                "recursive": {"type": "boolean", "description": "Also list subfolders (default false)"}
            }, "required": ["path"]}
        }},
        {"type": "function", "function": {
            "name": "read_file",
            "description": "Read a text file, Word document (.docx) or PDF. Lines are numbered. Long files are returned in pages; use start_line to read further. Word and PDF files are read-only.",
            "parameters": {"type": "object", "properties": {
                "path": {"type": "string"},
                "start_line": {"type": "integer", "description": "First line to read, starting at 1 (default 1)"}
            }, "required": ["path"]}
        }},
        {"type": "function", "function": {
            "name": "search_files",
            "description": "Find text in the workspace files (not case sensitive). Returns matching lines with file and line number. Use it to find which file mentions something.",
            "parameters": {"type": "object", "properties": {
                "query": {"type": "string", "description": "Word or phrase to look for"},
                "path": {"type": "string", "description": "Folder or file to search in (default: the whole workspace)"}
            }, "required": ["query"]}
        }},
        {"type": "function", "function": {
            "name": "edit_file",
            "description": "Replace one exact piece of text in a file. old_text must be copied exactly from the file (without line numbers) and must appear only once; include a few surrounding words if needed.",
            "parameters": {"type": "object", "properties": {
                "path": {"type": "string"},
                "old_text": {"type": "string"},
                "new_text": {"type": "string"}
            }, "required": ["path", "old_text", "new_text"]}
        }},
        {"type": "function", "function": {
            "name": "write_file",
            "description": "Create a new file, or replace a whole file, with the given content.",
            "parameters": {"type": "object", "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"}
            }, "required": ["path", "content"]}
        }},
        {"type": "function", "function": {
            "name": "delete_file",
            "description": "Delete a file by moving it to the Trash. The user approves it first and can undo it.",
            "parameters": {"type": "object", "properties": {
                "path": {"type": "string"}
            }, "required": ["path"]}
        }}
    ])
}

pub fn is_write_tool(name: &str) -> bool {
    matches!(name, "edit_file" | "write_file" | "delete_file")
}

/// Run a tool call. `arguments` is the raw JSON string from the model.
pub fn run_tool(name: &str, arguments: &str, ws: &Workspace, log: &mut ChangeLog) -> Result<ToolOutcome, ToolError> {
    let args: Value = serde_json::from_str(if arguments.trim().is_empty() { "{}" } else { arguments })
        .map_err(|e| ToolError::new(format!("Arguments were not valid JSON ({e}). Send a JSON object.")))?;
    match name {
        "list_dir" => list_dir(parse(args)?, ws).map(ToolOutcome::Text),
        "read_file" => read_file(parse(args)?, ws).map(ToolOutcome::Text),
        "search_files" => search_files(parse(args)?, ws).map(ToolOutcome::Text),
        "edit_file" => edit_file(parse(args)?, ws, log).map(ToolOutcome::Change),
        "write_file" => write_file(parse(args)?, ws, log).map(ToolOutcome::Change),
        "delete_file" => delete_file(parse(args)?, ws, log).map(ToolOutcome::Change),
        other => Err(ToolError::new(format!("There is no tool called '{other}'."))),
    }
}

fn parse<T: for<'de> Deserialize<'de>>(args: Value) -> Result<T, ToolError> {
    serde_json::from_value(args).map_err(|e| ToolError::new(format!("Bad arguments: {e}.")))
}

#[derive(Deserialize)]
struct ListArgs {
    #[serde(default)]
    path: String,
    #[serde(default)]
    recursive: bool,
}

fn list_dir(a: ListArgs, ws: &Workspace) -> Result<String, ToolError> {
    let dir = ws.resolve(&a.path)?;
    if !dir.is_dir() {
        return Err(ToolError::new(format!("'{}' is not a folder. Use read_file for files.", a.path)));
    }
    let mut out = Vec::new();
    let mut truncated = false;
    walk(&dir, ws, a.recursive, 0, &mut out, &mut truncated);
    if out.is_empty() {
        return Ok(format!("{} is empty.", ws.display(&dir)));
    }
    let mut text = format!("Contents of {}:\n{}", ws.display(&dir), out.join("\n"));
    if truncated {
        text.push_str(&format!("\n... (stopped after {MAX_LIST_ENTRIES} entries)"));
    }
    Ok(text)
}

fn walk(
    dir: &std::path::Path,
    ws: &Workspace,
    recursive: bool,
    depth: usize,
    out: &mut Vec<String>,
    truncated: &mut bool,
) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    let mut entries: Vec<_> = rd.flatten().collect();
    entries.sort_by_key(|e| e.file_name());
    for e in entries {
        if out.len() >= MAX_LIST_ENTRIES {
            *truncated = true;
            return;
        }
        let name = e.file_name().to_string_lossy().to_string();
        if SKIP_DIRS.contains(&name.as_str()) {
            continue;
        }
        let path = e.path();
        // Don't follow symlinks out of the workspace when listing.
        if ws.resolve(&path.to_string_lossy()).is_err() {
            continue;
        }
        let indent = "  ".repeat(depth);
        if path.is_dir() {
            out.push(format!("{indent}{name}/"));
            if recursive && depth < 4 {
                walk(&path, ws, recursive, depth + 1, out, truncated);
            }
        } else {
            let size = e.metadata().map(|m| m.len()).unwrap_or(0);
            out.push(format!("{indent}{name} ({})", human_size(size)));
        }
    }
}

/// Short recursive listing put into prompts, so the model rarely needs to
/// spend a tool call on `list_dir`.
pub fn workspace_overview(ws: &Workspace, max_entries: usize) -> String {
    let mut out = Vec::new();
    let mut truncated = false;
    walk(ws.root(), ws, true, 0, &mut out, &mut truncated);
    if out.is_empty() {
        return "(the folder is empty)".into();
    }
    let more = out.len() > max_entries || truncated;
    out.truncate(max_entries);
    let mut s = out.join("\n");
    if more {
        s.push_str("\n... (more files; use list_dir)");
    }
    s
}

fn human_size(n: u64) -> String {
    match n {
        n if n < 1024 => format!("{n} B"),
        n if n < 1024 * 1024 => format!("{:.1} KB", n as f64 / 1024.0),
        n => format!("{:.1} MB", n as f64 / 1024.0 / 1024.0),
    }
}

#[derive(Deserialize)]
struct ReadArgs {
    path: String,
    #[serde(default)]
    start_line: Option<i64>,
}

fn read_text(path: &std::path::Path, shown: &str) -> Result<String, ToolError> {
    if let Some(k) = crate::docs::kind(path) {
        return crate::docs::extract_text(path, shown, k);
    }
    let meta = std::fs::metadata(path)
        .map_err(|_| ToolError::new(format!("'{shown}' does not exist. Use list_dir to see what files there are.")))?;
    if meta.is_dir() {
        return Err(ToolError::new(format!("'{shown}' is a folder. Use list_dir instead.")));
    }
    if meta.len() > MAX_FILE_BYTES {
        return Err(ToolError::new(format!("'{shown}' is too large to read ({}).", human_size(meta.len()))));
    }
    let bytes = std::fs::read(path).map_err(|e| ToolError::new(format!("Could not read '{shown}': {e}")))?;
    if bytes.contains(&0) {
        return Err(ToolError::new(format!("'{shown}' is not a text file; it can't be read or edited here.")));
    }
    String::from_utf8(bytes).map_err(|_| ToolError::new(format!("'{shown}' is not UTF-8 text.")))
}

fn read_file(a: ReadArgs, ws: &Workspace) -> Result<String, ToolError> {
    let path = ws.resolve(&a.path)?;
    let shown = ws.display(&path);
    let text = read_text(&path, &shown)?;
    let lines: Vec<&str> = text.lines().collect();
    let total = lines.len();
    if total == 0 {
        return Ok(format!("{shown} is empty."));
    }
    let start = a.start_line.unwrap_or(1).max(1) as usize;
    if start > total {
        return Err(ToolError::new(format!("{shown} only has {total} lines.")));
    }
    let mut body = String::new();
    let mut end = start - 1;
    for (i, line) in lines.iter().enumerate().skip(start - 1).take(DEFAULT_READ_LINES) {
        let next = format!("{:>5}| {}\n", i + 1, line);
        if body.len() + next.len() > MAX_RESULT_CHARS - 200 {
            break;
        }
        body.push_str(&next);
        end = i + 1;
    }
    let note = crate::docs::kind(&path).map_or(String::new(), |k| format!(", text of a {}; read-only", k.label()));
    let mut header = format!("{shown} (lines {start}-{end} of {total}{note})\n");
    if end < total {
        body.push_str(&format!("... more below: call read_file with start_line={}\n", end + 1));
    }
    header.push_str(&body);
    Ok(header)
}

#[derive(Deserialize)]
struct SearchArgs {
    query: String,
    #[serde(default)]
    path: String,
}

fn search_files(a: SearchArgs, ws: &Workspace) -> Result<String, ToolError> {
    let q = a.query.trim();
    if q.is_empty() {
        return Err(ToolError::new("query is empty. Give a word or phrase to look for."));
    }
    let base = ws.resolve(if a.path.trim().is_empty() { "." } else { &a.path })?;
    if !base.exists() {
        return Err(ToolError::new(format!("'{}' does not exist. Use list_dir to see what there is.", a.path)));
    }
    let mut files = Vec::new();
    if base.is_dir() {
        collect_files(&base, ws, 0, &mut files);
    } else {
        files.push(base.clone());
    }
    let needle = q.to_lowercase();
    let mut hits = Vec::new();
    let mut matched_files = 0;
    let mut more = false;
    for f in &files {
        let shown = ws.display(f);
        let name_hit = f.file_name().is_some_and(|n| n.to_string_lossy().to_lowercase().contains(&needle));
        let Ok(text) = read_text(f, &shown) else {
            if name_hit {
                hits.push(format!("{shown} (file name matches; not a text file)"));
            }
            continue;
        };
        let before = hits.len();
        if name_hit {
            hits.push(format!("{shown} (file name matches)"));
        }
        for (i, line) in text.lines().enumerate() {
            if line.to_lowercase().contains(&needle) {
                if hits.len() >= MAX_SEARCH_HITS {
                    more = true;
                    break;
                }
                hits.push(format!("{shown}:{}: {}", i + 1, truncate(line.trim(), 160)));
            }
        }
        if hits.len() > before {
            matched_files += 1;
        }
        if more {
            break;
        }
    }
    if hits.is_empty() {
        return Ok(format!(
            "No matches for \"{q}\" in {} ({} files searched). Try a shorter or different word.",
            ws.display(&base),
            files.len()
        ));
    }
    let mut out = format!("Matches for \"{q}\" in {matched_files} file(s):\n{}", hits.join("\n"));
    if more {
        out.push_str(&format!("\n... (stopped after {MAX_SEARCH_HITS} matches; search for something more specific)"));
    }
    Ok(out)
}

fn collect_files(dir: &std::path::Path, ws: &Workspace, depth: usize, out: &mut Vec<std::path::PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    let mut entries: Vec<_> = rd.flatten().collect();
    entries.sort_by_key(|e| e.file_name());
    for e in entries {
        if out.len() >= MAX_SEARCH_FILES {
            return;
        }
        let name = e.file_name().to_string_lossy().to_string();
        let path = e.path();
        if SKIP_DIRS.contains(&name.as_str()) || ws.resolve(&path.to_string_lossy()).is_err() {
            continue;
        }
        if path.is_dir() {
            if depth < 8 {
                collect_files(&path, ws, depth + 1, out);
            }
        } else {
            out.push(path);
        }
    }
}

#[derive(Deserialize)]
struct EditArgs {
    path: String,
    old_text: String,
    new_text: String,
}

fn edit_file(a: EditArgs, ws: &Workspace, log: &mut ChangeLog) -> Result<ProposedChange, ToolError> {
    let path = ws.resolve(&a.path)?;
    let shown = ws.display(&path);
    if let Some(k) = crate::docs::kind(&path) {
        return Err(crate::docs::read_only_error(&shown, k));
    }
    let text = read_text(&path, &shown)?;
    if a.old_text.is_empty() {
        return Err(ToolError::new("old_text is empty. Copy the exact text you want to replace from the file."));
    }
    if a.old_text == a.new_text {
        return Err(ToolError::new("old_text and new_text are the same, so nothing would change."));
    }
    let old = strip_line_numbers(&a.old_text);
    let (start, end) = find_unique(&text, &old, &shown)?;
    let mut after = String::with_capacity(text.len() + a.new_text.len());
    after.push_str(&text[..start]);
    after.push_str(&strip_line_numbers(&a.new_text));
    after.push_str(&text[end..]);
    Ok(ProposedChange { id: log.next_id(), path: shown, abs: path, before: Some(text), after, delete: false })
}

/// Small models often paste the `   12| ` prefixes from read_file output.
/// Strip them only when *every* line has one.
fn strip_line_numbers(s: &str) -> String {
    let is_numbered = |l: &str| {
        let t = l.trim_start();
        let digits = t.chars().take_while(|c| c.is_ascii_digit()).count();
        digits > 0 && t[digits..].starts_with("| ")
    };
    let lines: Vec<&str> = s.split('\n').collect();
    if lines.iter().filter(|l| !l.is_empty()).all(|l| is_numbered(l)) && lines.iter().any(|l| !l.is_empty()) {
        lines
            .iter()
            .map(|l| {
                if l.is_empty() {
                    return String::new();
                }
                let t = l.trim_start();
                let digits = t.chars().take_while(|c| c.is_ascii_digit()).count();
                t[digits + 2..].to_string()
            })
            .collect::<Vec<_>>()
            .join("\n")
    } else {
        s.to_string()
    }
}

/// Find `needle` exactly once in `hay` (byte range). Falls back to a match
/// that ignores trailing whitespace / CRLF differences per line. Errors tell
/// the model how to fix its next attempt.
fn find_unique(hay: &str, needle: &str, shown: &str) -> Result<(usize, usize), ToolError> {
    let exact: Vec<usize> = hay.match_indices(needle).map(|(i, _)| i).collect();
    match exact.len() {
        1 => return Ok((exact[0], exact[0] + needle.len())),
        n if n > 1 => {
            let lines: Vec<String> = exact.iter().take(5).map(|&i| line_of(hay, i).to_string()).collect();
            return Err(ToolError::new(format!(
                "old_text appears {n} times in {shown} (lines {}). Include more surrounding text so it matches only once.",
                lines.join(", ")
            )));
        }
        _ => {}
    }

    // Whitespace-tolerant match on whole lines.
    let norm = |s: &str| s.lines().map(|l| l.trim_end().to_string()).collect::<Vec<_>>();
    let needle_lines = norm(needle);
    let hay_lines: Vec<&str> = hay.split_inclusive('\n').collect();
    if !needle_lines.is_empty() && needle_lines.len() <= hay_lines.len() {
        let mut hits = Vec::new();
        for i in 0..=hay_lines.len() - needle_lines.len() {
            if needle_lines.iter().enumerate().all(|(k, nl)| hay_lines[i + k].trim_end() == nl) {
                hits.push(i);
            }
        }
        if hits.len() == 1 {
            let i = hits[0];
            let start: usize = hay_lines[..i].iter().map(|l| l.len()).sum();
            let last = hay_lines[i + needle_lines.len() - 1];
            let end = start + hay_lines[i..i + needle_lines.len()].iter().map(|l| l.len()).sum::<usize>()
                - (last.len() - last.trim_end_matches(['\n', '\r']).len());
            return Ok((start, end));
        }
    }

    // No match: point at the closest line so the model can re-read it.
    let first = needle.lines().find(|l| !l.trim().is_empty()).unwrap_or(needle).trim();
    let best = hay
        .lines()
        .enumerate()
        .map(|(i, l)| (i, similar::TextDiff::from_chars(first, l.trim()).ratio()))
        .max_by(|a, b| a.1.total_cmp(&b.1));
    let hint = match best {
        Some((i, r)) if r > 0.5 => {
            let line = hay.lines().nth(i).unwrap_or("");
            format!(
                " The closest text is on line {}: \"{}\". Copy the text exactly as it appears in the file.",
                i + 1,
                truncate(line, 160)
            )
        }
        _ => " Read the file again with read_file and copy the text exactly.".into(),
    };
    Err(ToolError::new(format!("old_text was not found in {shown}.{hint}")))
}

fn line_of(hay: &str, byte: usize) -> usize {
    hay[..byte].matches('\n').count() + 1
}

pub fn truncate(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        return s.to_string();
    }
    let cut: String = s.chars().take(max).collect();
    format!("{cut}…")
}

#[derive(Deserialize)]
struct WriteArgs {
    path: String,
    content: String,
}

fn write_file(a: WriteArgs, ws: &Workspace, log: &mut ChangeLog) -> Result<ProposedChange, ToolError> {
    let path = ws.resolve(&a.path)?;
    let shown = ws.display(&path);
    // Plain text written into a .docx/.pdf would only produce a broken file.
    if let Some(k) = crate::docs::kind(&path) {
        return Err(crate::docs::read_only_error(&shown, k));
    }
    if path.is_dir() {
        return Err(ToolError::new(format!("'{shown}' is a folder. Give a file path, e.g. '{shown}/notes.md'.")));
    }
    let before = read_if_exists(&path)
        .map_err(|_| ToolError::new(format!("'{shown}' exists but is not a text file; it can't be replaced.")))?;
    if before.as_deref() == Some(a.content.as_str()) {
        return Err(ToolError::new(format!("{shown} already has exactly this content.")));
    }
    Ok(ProposedChange { id: log.next_id(), path: shown, abs: path, before, after: a.content, delete: false })
}

#[derive(Deserialize)]
struct DeleteArgs {
    path: String,
}

fn delete_file(a: DeleteArgs, ws: &Workspace, log: &mut ChangeLog) -> Result<ProposedChange, ToolError> {
    let path = ws.resolve(&a.path)?;
    let shown = ws.display(&path);
    if path.is_dir() {
        return Err(ToolError::new(format!("'{shown}' is a folder; only files can be deleted.")));
    }
    if !path.exists() {
        return Err(ToolError::new(format!("'{shown}' doesn't exist, so there is nothing to delete.")));
    }
    // Undo restores the old content, so only text files (whose content we can keep) are deletable.
    let before = read_if_exists(&path)
        .ok()
        .flatten()
        .ok_or_else(|| ToolError::new(format!("'{shown}' isn't a text file; only text files can be deleted here.")))?;
    Ok(ProposedChange {
        id: log.next_id(),
        path: shown,
        abs: path,
        before: Some(before),
        after: String::new(),
        delete: true,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn setup(files: &[(&str, &str)]) -> (tempfile::TempDir, Workspace, ChangeLog) {
        let d = tempfile::tempdir().unwrap();
        for (p, c) in files {
            let full = d.path().join(p);
            std::fs::create_dir_all(full.parent().unwrap()).unwrap();
            std::fs::write(full, c).unwrap();
        }
        let ws = Workspace::new(d.path()).unwrap();
        (d, ws, ChangeLog::new())
    }

    fn text(o: Result<ToolOutcome, ToolError>) -> String {
        match o.unwrap() {
            ToolOutcome::Text(t) => t,
            ToolOutcome::Change(_) => panic!("expected text"),
        }
    }

    fn change(o: Result<ToolOutcome, ToolError>) -> ProposedChange {
        match o.unwrap() {
            ToolOutcome::Change(c) => c,
            ToolOutcome::Text(t) => panic!("expected change, got {t}"),
        }
    }

    #[test]
    fn list_dir_sorted_and_skips_noise() {
        let (_d, ws, mut log) = setup(&[("b.md", "x"), ("a/c.txt", "yy"), (".git/HEAD", "z")]);
        let out = text(run_tool("list_dir", r#"{"path":"."}"#, &ws, &mut log));
        assert!(out.contains("a/\n") && out.contains("b.md (1 B)"), "{out}");
        assert!(!out.contains(".git"));
        let out = text(run_tool("list_dir", r#"{"path":".","recursive":true}"#, &ws, &mut log));
        assert!(out.contains("  c.txt"), "{out}");
    }

    #[test]
    fn read_file_numbers_and_pages() {
        let body: String = (1..=450).map(|i| format!("line {i}\n")).collect();
        let (_d, ws, mut log) = setup(&[("big.txt", &body)]);
        let out = text(run_tool("read_file", r#"{"path":"big.txt"}"#, &ws, &mut log));
        assert!(out.starts_with("big.txt (lines 1-200 of 450)"), "{out}");
        assert!(out.contains("    1| line 1\n") && out.contains("start_line=201"));
        let out = text(run_tool("read_file", r#"{"path":"big.txt","start_line":401}"#, &ws, &mut log));
        assert!(out.starts_with("big.txt (lines 401-450 of 450)") && !out.contains("more below"));
    }

    #[test]
    fn read_file_errors_are_actionable() {
        let (_d, ws, mut log) = setup(&[("bin.dat", "a\0b")]);
        let e = run_tool("read_file", r#"{"path":"missing.md"}"#, &ws, &mut log).unwrap_err();
        assert!(e.message.contains("list_dir"));
        let e = run_tool("read_file", r#"{"path":"bin.dat"}"#, &ws, &mut log).unwrap_err();
        assert!(e.message.contains("not a text file"));
        let e = run_tool("read_file", r#"{"path":"../x"}"#, &ws, &mut log).unwrap_err();
        assert!(e.message.contains("outside the workspace"));
        let e = run_tool("read_file", "{not json", &ws, &mut log).unwrap_err();
        assert!(e.message.contains("not valid JSON"));
        let e = run_tool("format_disk", "{}", &ws, &mut log).unwrap_err();
        assert!(e.message.contains("no tool called 'format_disk'"));
    }

    #[test]
    fn search_files_finds_lines_and_names() {
        let (_d, ws, mut log) = setup(&[
            ("notes.md", "Budget is 40k\nnothing here\nBUDGET review Friday"),
            ("budget.txt", "x"),
            ("other.md", "no match"),
        ]);
        let out = text(run_tool("search_files", r#"{"query":"budget"}"#, &ws, &mut log));
        assert!(out.contains("notes.md:1: Budget is 40k"), "{out}");
        assert!(out.contains("notes.md:3: BUDGET review Friday"), "{out}");
        assert!(out.contains("budget.txt (file name matches)"), "{out}");
        assert!(out.contains("in 2 file(s)"), "{out}");
        assert!(!out.contains("other.md"));
        let none = text(run_tool("search_files", r#"{"query":"zebra"}"#, &ws, &mut log));
        assert!(none.starts_with("No matches"), "{none}");
        let one = text(run_tool("search_files", r#"{"query":"budget","path":"notes.md"}"#, &ws, &mut log));
        assert!(!one.contains("budget.txt"));
        assert!(run_tool("search_files", r#"{"query":"x","path":"../"}"#, &ws, &mut log).is_err());
    }

    #[test]
    fn documents_are_readable_searchable_and_read_only() {
        let (d, ws, mut log) = setup(&[]);
        let body = r#"<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Contract</w:t></w:r></w:p>
                      <w:p><w:r><w:t>Renewal owner: Priya</w:t></w:r></w:p>"#;
        std::fs::write(d.path().join("plan.docx"), crate::docs::fixtures::docx(body)).unwrap();
        std::fs::write(d.path().join("report.pdf"), crate::docs::fixtures::pdf(&["Revenue grew 12%"])).unwrap();

        let out = text(run_tool("read_file", r#"{"path":"plan.docx"}"#, &ws, &mut log));
        assert!(out.contains("text of a Word document; read-only"), "{out}");
        assert!(out.contains("    1| # Contract") && out.contains("    2| Renewal owner: Priya"), "{out}");
        let out = text(run_tool("read_file", r#"{"path":"report.pdf"}"#, &ws, &mut log));
        assert!(out.contains("Revenue grew 12%") && out.contains("PDF; read-only"), "{out}");

        let hits = text(run_tool("search_files", r#"{"query":"priya"}"#, &ws, &mut log));
        assert!(hits.contains("plan.docx:2: Renewal owner: Priya"), "{hits}");

        let e = run_tool("edit_file", r#"{"path":"plan.docx","old_text":"Priya","new_text":"Sam"}"#, &ws, &mut log)
            .unwrap_err();
        assert!(e.message.contains("can only be read"), "{}", e.message);
        let e = run_tool("write_file", r#"{"path":"new.pdf","content":"x"}"#, &ws, &mut log).unwrap_err();
        assert!(e.message.contains("new .md or .txt"), "{}", e.message);
        assert!(!d.path().join("new.pdf").exists());
    }

    #[test]
    fn delete_is_a_change_that_can_be_undone() {
        let (d, ws, mut log) = setup(&[("old.md", "draft\n")]);
        let c = change(run_tool("delete_file", r#"{"path":"old.md"}"#, &ws, &mut log));
        assert!(c.delete && c.view().is_delete && c.view().removed == 1);
        assert!(d.path().join("old.md").exists(), "nothing happens before approval");
        log.apply(&c).unwrap();
        assert!(!d.path().join("old.md").exists());
        log.undo_last().unwrap();
        assert_eq!(std::fs::read_to_string(d.path().join("old.md")).unwrap(), "draft\n");
        let e = run_tool("delete_file", r#"{"path":"missing.md"}"#, &ws, &mut log).unwrap_err();
        assert!(e.message.contains("doesn't exist"));
        assert!(run_tool("delete_file", r#"{"path":"."}"#, &ws, &mut log).is_err());
        assert!(run_tool("delete_file", r#"{"path":"../x"}"#, &ws, &mut log).is_err());
    }

    #[test]
    fn web_tools_only_offered_when_enabled() {
        assert!(!tool_names(false).contains("web_search"));
        assert!(tool_names(true).contains("web_search") && tool_names(true).contains("fetch_page"));
        assert!(tool_names(false).contains("search_files"));
    }

    #[test]
    fn edit_exact_unique() {
        let (_d, ws, mut log) = setup(&[("n.md", "Teh cat sat.\nThe dog ran.\n")]);
        let c = change(run_tool(
            "edit_file",
            r#"{"path":"n.md","old_text":"Teh cat","new_text":"The cat"}"#,
            &ws,
            &mut log,
        ));
        assert_eq!(c.after, "The cat sat.\nThe dog ran.\n");
        assert_eq!(c.before.as_deref(), Some("Teh cat sat.\nThe dog ran.\n"));
        // Proposing does not write.
        assert_eq!(std::fs::read_to_string(&c.abs).unwrap(), "Teh cat sat.\nThe dog ran.\n");
    }

    #[test]
    fn edit_ambiguous_and_missing() {
        let (_d, ws, mut log) = setup(&[("n.md", "the end\nthe end\nThe quick brown fox\n")]);
        let e =
            run_tool("edit_file", r#"{"path":"n.md","old_text":"the end","new_text":"x"}"#, &ws, &mut log).unwrap_err();
        assert!(e.message.contains("appears 2 times") && e.message.contains("lines 1, 2"), "{}", e.message);
        let e =
            run_tool("edit_file", r#"{"path":"n.md","old_text":"The quick brwn fox","new_text":"x"}"#, &ws, &mut log)
                .unwrap_err();
        assert!(e.message.contains("closest text is on line 3"), "{}", e.message);
    }

    #[test]
    fn edit_tolerates_trailing_whitespace_and_crlf() {
        let (_d, ws, mut log) = setup(&[("n.md", "alpha  \r\nbeta\r\ngamma\r\n")]);
        let c = change(run_tool(
            "edit_file",
            r#"{"path":"n.md","old_text":"alpha\nbeta","new_text":"ALPHA\nBETA"}"#,
            &ws,
            &mut log,
        ));
        assert_eq!(c.after, "ALPHA\nBETA\r\ngamma\r\n");
    }

    #[test]
    fn edit_strips_pasted_line_numbers() {
        let (_d, ws, mut log) = setup(&[("n.md", "one\ntwo\nthree\n")]);
        let c = change(run_tool(
            "edit_file",
            r#"{"path":"n.md","old_text":"    2| two\n    3| three","new_text":"    2| 2\n    3| 3"}"#,
            &ws,
            &mut log,
        ));
        assert_eq!(c.after, "one\n2\n3\n");
    }

    #[test]
    fn write_new_and_overwrite() {
        let (_d, ws, mut log) = setup(&[("a.md", "old")]);
        let c = change(run_tool("write_file", r#"{"path":"out/s.md","content":"hi"}"#, &ws, &mut log));
        assert!(c.before.is_none() && c.path == "out/s.md");
        let c2 = change(run_tool("write_file", r#"{"path":"a.md","content":"new"}"#, &ws, &mut log));
        assert_eq!(c2.before.as_deref(), Some("old"));
        assert_ne!(c.id, c2.id);
        let e = run_tool("write_file", r#"{"path":"a.md","content":"old"}"#, &ws, &mut log).unwrap_err();
        assert!(e.message.contains("already has"));
    }
}
