//! Task-based evals: copy a fixture folder, run the agent on a prompt with
//! auto-approve, then check the resulting files and answer with plain code
//! (no LLM judge). Tasks live in `evals/tasks/<name>/{task.json,files/}`.
//!
//! Web tasks (`"web": true`) also have a `web/` folder served on localhost:
//! `search.html` answers every search, and `/<path>` serves `web/<path>.html`.
//! `{BASE}` in the prompt and in served pages becomes the server's address,
//! so the run is repeatable and needs no internet.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Deserialize)]
pub struct Task {
    pub prompt: String,
    pub checks: Vec<Check>,
    /// Turn on the web tools, backed by the task's `web/` folder.
    #[serde(default)]
    pub web: bool,
    /// The model is slow, so wasted tool calls are failures too.
    #[serde(default)]
    pub max_tool_calls: Option<usize>,
    /// Tools this task must not need (e.g. the web for writing a poem).
    #[serde(default)]
    pub forbidden_tools: Vec<String>,
    /// Answers should be brief: fail if longer than this many words.
    #[serde(default)]
    pub max_answer_words: Option<usize>,
}

/// Fails if the answer is longer than the task allows.
pub fn check_answer_length(task: &Task, answer: &str) -> Vec<String> {
    let words = answer.split_whitespace().count();
    match task.max_answer_words {
        Some(max) if words > max => vec![format!("answer is {words} words, at most {max} wanted")],
        _ => vec![],
    }
}

/// Failures from how the task was done: too many tool calls, or tools it
/// shouldn't have needed. `calls` is the tool names in order.
pub fn check_tool_use(task: &Task, calls: &[String]) -> Vec<String> {
    let mut failed = Vec::new();
    if let Some(max) = task.max_tool_calls
        && calls.len() > max
    {
        failed.push(format!("used {} tool calls, at most {max} needed: {}", calls.len(), calls.join(", ")));
    }
    for t in &task.forbidden_tools {
        if calls.iter().any(|c| c == t) {
            failed.push(format!("called {t}, which this task doesn't need"));
        }
    }
    failed
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Check {
    Exists {
        path: String,
    },
    /// The file is gone (deleted).
    Missing {
        path: String,
    },
    Contains {
        path: String,
        text: String,
        #[serde(default)]
        ignore_case: bool,
    },
    NotContains {
        path: String,
        text: String,
        #[serde(default)]
        ignore_case: bool,
    },
    /// `then` appears somewhere after the first `first`.
    After {
        path: String,
        first: String,
        then: String,
    },
    Count {
        path: String,
        text: String,
        n: usize,
    },
    /// File content is identical to the fixture.
    Unchanged {
        path: String,
    },
    /// No file in the workspace was created, changed or deleted.
    NoChanges,
    /// The final answer contains at least one of these (case-insensitive).
    AnswerContains {
        any: Vec<String>,
    },
}

pub fn load_task(dir: &Path) -> anyhow::Result<Task> {
    Ok(serde_json::from_str(&std::fs::read_to_string(dir.join("task.json"))?)?)
}

/// All files under `root` as relative path → content.
pub fn snapshot(root: &Path) -> BTreeMap<String, Vec<u8>> {
    fn go(base: &Path, dir: &Path, out: &mut BTreeMap<String, Vec<u8>>) {
        let Ok(rd) = std::fs::read_dir(dir) else { return };
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                go(base, &p, out);
            } else if let Ok(bytes) = std::fs::read(&p) {
                let rel = p.strip_prefix(base).unwrap_or(&p).to_string_lossy().replace('\\', "/");
                out.insert(rel, bytes);
            }
        }
    }
    let mut out = BTreeMap::new();
    go(root, root, &mut out);
    out
}

pub fn copy_dir(src: &Path, dst: &Path) -> anyhow::Result<()> {
    std::fs::create_dir_all(dst)?;
    for e in std::fs::read_dir(src)? {
        let e = e?;
        let to: PathBuf = dst.join(e.file_name());
        if e.path().is_dir() {
            copy_dir(&e.path(), &to)?;
        } else {
            std::fs::copy(e.path(), to)?;
        }
    }
    Ok(())
}

/// Returns a description of every failed check (empty = pass).
pub fn run_checks(checks: &[Check], before: &BTreeMap<String, Vec<u8>>, root: &Path, answer: &str) -> Vec<String> {
    let read = |p: &str| std::fs::read_to_string(root.join(p)).ok();
    let fold = |s: &str, ic: bool| if ic { s.to_lowercase() } else { s.to_string() };
    let mut failed = Vec::new();
    for c in checks {
        let ok = match c {
            Check::Exists { path } => root.join(path).is_file(),
            Check::Missing { path } => !root.join(path).exists(),
            Check::Contains { path, text, ignore_case } => {
                read(path).is_some_and(|s| fold(&s, *ignore_case).contains(&fold(text, *ignore_case)))
            }
            Check::NotContains { path, text, ignore_case } => {
                read(path).is_some_and(|s| !fold(&s, *ignore_case).contains(&fold(text, *ignore_case)))
            }
            Check::After { path, first, then } => read(path).is_some_and(|s| match s.find(first.as_str()) {
                Some(i) => s[i + first.len()..].contains(then.as_str()),
                None => false,
            }),
            Check::Count { path, text, n } => read(path).is_some_and(|s| s.matches(text.as_str()).count() == *n),
            Check::Unchanged { path } => std::fs::read(root.join(path)).ok().as_ref() == before.get(path),
            Check::NoChanges => &snapshot(root) == before,
            Check::AnswerContains { any } => {
                let a = answer.to_lowercase();
                any.iter().any(|x| a.contains(&x.to_lowercase()))
            }
        };
        if !ok {
            failed.push(serde_json::to_string(c).unwrap_or_default());
        }
    }
    failed
}

/// Serve a task's `web/` folder on 127.0.0.1. Returns the base URL; the
/// server runs until the process exits. Search URL: `{base}/html/`.
pub async fn serve_web_fixture(dir: PathBuf) -> anyhow::Result<String> {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let base = format!("http://{}", listener.local_addr()?);
    let b = base.clone();
    tokio::spawn(async move {
        while let Ok((mut sock, _)) = listener.accept().await {
            let (dir, base) = (dir.clone(), b.clone());
            tokio::spawn(async move {
                let mut buf = vec![0u8; 8192];
                let Ok(n) = sock.read(&mut buf).await else { return };
                let req = String::from_utf8_lossy(&buf[..n]).to_string();
                let path = req.split_whitespace().nth(1).unwrap_or("/");
                let path = path.split(['?', '#']).next().unwrap_or("/").trim_matches('/');
                let file = if path.starts_with("html") {
                    Some(dir.join("search.html"))
                } else if path.split('/').any(|c| c == ".." || c.is_empty()) {
                    None
                } else {
                    [dir.join(path), dir.join(format!("{path}.html"))].into_iter().find(|p| p.is_file())
                };
                let reply = match file.and_then(|f| std::fs::read_to_string(&f).ok().map(|b| (f, b))) {
                    Some((f, body)) => {
                        let body = body.replace("{BASE}", &base);
                        let html = f.extension().is_some_and(|e| e == "html");
                        let ctype = if html { "text/html; charset=utf-8" } else { "text/plain; charset=utf-8" };
                        format!(
                            "HTTP/1.1 200 OK\r\ncontent-type: {ctype}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                            body.len()
                        )
                    }
                    None => "HTTP/1.1 404 Not Found\r\ncontent-length: 9\r\nconnection: close\r\n\r\nnot found".into(),
                };
                let _ = sock.write_all(reply.as_bytes()).await;
            });
        }
    });
    Ok(base)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checks_behave() {
        let d = tempfile::tempdir().unwrap();
        std::fs::write(d.path().join("a.md"), "## Home\n- x\n- Buy milk\ncolor color\n").unwrap();
        let before = snapshot(d.path());
        let checks: Vec<Check> = serde_json::from_str(
            r###"[
            {"type":"exists","path":"a.md"},
            {"type":"contains","path":"a.md","text":"BUY MILK","ignore_case":true},
            {"type":"not_contains","path":"a.md","text":"colour"},
            {"type":"after","path":"a.md","first":"## Home","then":"Buy milk"},
            {"type":"count","path":"a.md","text":"color","n":2},
            {"type":"unchanged","path":"a.md"},
            {"type":"no_changes"},
            {"type":"answer_contains","any":["nope","42,000"]}
        ]"###,
        )
        .unwrap();
        assert!(run_checks(&checks, &before, d.path(), "It is $42,000").is_empty());

        std::fs::write(d.path().join("b.md"), "new").unwrap();
        let failed = run_checks(&checks, &before, d.path(), "no idea");
        assert_eq!(failed.len(), 2, "{failed:?}"); // no_changes + answer_contains
    }

    #[test]
    fn bundled_tasks_parse() {
        let tasks = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../evals/tasks");
        let mut n = 0;
        for e in std::fs::read_dir(tasks).unwrap().flatten() {
            let t = load_task(&e.path()).unwrap_or_else(|err| panic!("{}: {err}", e.path().display()));
            assert!(!t.checks.is_empty());
            assert!(e.path().join("files").is_dir());
            if t.web {
                assert!(
                    e.path().join("web/search.html").is_file(),
                    "{}: web task needs web/search.html",
                    e.path().display()
                );
            }
            n += 1;
        }
        assert!(n >= 5);
    }

    #[tokio::test]
    async fn web_fixture_serves_pages_and_search() {
        let d = tempfile::tempdir().unwrap();
        std::fs::write(d.path().join("search.html"), "<a href=\"{BASE}/news\">n</a>").unwrap();
        std::fs::write(d.path().join("news.html"), "<p>hello</p>").unwrap();
        let base = serve_web_fixture(d.path().to_path_buf()).await.unwrap();
        let web = crate::web::WebTools::for_tests(format!("{base}/html/"));
        let page = web.fetch(&format!("{base}/news"), 1).await.unwrap();
        assert!(page.contains("hello"), "{page}");
        let e = web.fetch(&format!("{base}/../secret"), 1).await.unwrap_err();
        assert!(e.message.contains("404"), "{}", e.message);
        let http = reqwest::Client::new();
        let body = http.get(format!("{base}/html/?q=x")).send().await.unwrap().text().await.unwrap();
        assert_eq!(body, format!("<a href=\"{base}/news\">n</a>"));
    }
}
