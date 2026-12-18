//! Agent loop behaviour with a scripted fake model: no network, no GPU.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use agent_core::agent::{Agent, AgentConfig, AgentEvent, Approver, AutoApprove, CancelToken};
use agent_core::changes::{ChangeLog, ChangeView};
use agent_core::llm::{ChatModel, ChatRequest, ChatResponse, ToolCall};
use agent_core::workspace::Workspace;
use serde_json::json;

#[derive(Default)]
struct Scripted {
    replies: Mutex<VecDeque<ChatResponse>>,
    seen: Mutex<Vec<ChatRequest>>,
}

impl Scripted {
    fn new(replies: Vec<ChatResponse>) -> Arc<Self> {
        Arc::new(Self { replies: Mutex::new(replies.into()), seen: Mutex::default() })
    }
    fn requests(&self) -> Vec<ChatRequest> {
        self.seen.lock().unwrap().clone()
    }
}

#[async_trait::async_trait]
impl ChatModel for Scripted {
    async fn chat(&self, req: ChatRequest) -> anyhow::Result<ChatResponse> {
        self.seen.lock().unwrap().push(req);
        self.replies.lock().unwrap().pop_front().ok_or_else(|| anyhow::anyhow!("script exhausted"))
    }
}

fn say(text: &str) -> ChatResponse {
    ChatResponse { content: text.into(), ..Default::default() }
}

fn call(name: &str, args: serde_json::Value) -> ChatResponse {
    ChatResponse { tool_calls: vec![ToolCall::new("", name, args)], ..Default::default() }
}

fn plan(steps: &[&str]) -> ChatResponse {
    say(&json!({"needs_files": !steps.is_empty(), "steps": steps}).to_string())
}

struct Reject;
#[async_trait::async_trait]
impl Approver for Reject {
    async fn approve(&self, _: &ChangeView, _: bool) -> bool {
        false
    }
    async fn approve_web(&self, _: u64, _: &str, _: &str) -> bool {
        false
    }
}

struct Harness {
    _dir: tempfile::TempDir,
    root: std::path::PathBuf,
    events: Arc<Mutex<Vec<AgentEvent>>>,
}

impl Harness {
    fn new(files: &[(&str, &str)]) -> Self {
        let dir = tempfile::tempdir().unwrap();
        for (p, c) in files {
            std::fs::write(dir.path().join(p), c).unwrap();
        }
        let root = dir.path().to_path_buf();
        Self { _dir: dir, root, events: Arc::default() }
    }

    fn agent(&self, model: Arc<Scripted>, cfg: AgentConfig) -> Agent {
        Agent::new(model, Workspace::new(&self.root).unwrap(), Arc::new(Mutex::new(ChangeLog::new())), cfg)
    }

    async fn run(&self, model: Arc<Scripted>, task: &str, approver: &dyn Approver) -> String {
        self.run_with(model, task, approver, AgentConfig::default(), &CancelToken::new()).await
    }

    async fn run_with(
        &self,
        model: Arc<Scripted>,
        task: &str,
        approver: &dyn Approver,
        cfg: AgentConfig,
        cancel: &CancelToken,
    ) -> String {
        let events = self.events.clone();
        let sink = move |e: AgentEvent| events.lock().unwrap().push(e);
        self.agent(model, cfg).run(task, &[], &sink, approver, cancel).await.unwrap()
    }

    fn read(&self, p: &str) -> String {
        std::fs::read_to_string(self.root.join(p)).unwrap()
    }

    fn events(&self) -> Vec<AgentEvent> {
        self.events.lock().unwrap().clone()
    }
}

fn tool_messages(req: &ChatRequest) -> Vec<String> {
    req.messages.iter().filter(|m| m.role == "tool").filter_map(|m| m.content.clone()).collect()
}

#[tokio::test]
async fn plans_reads_edits_and_summarises() {
    let h = Harness::new(&[("notes.md", "Teh meeting is on Monday.\n")]);
    let model = Scripted::new(vec![
        plan(&["Fix the typo in notes.md"]),
        call("read_file", json!({"path": "notes.md"})),
        call("edit_file", json!({"path": "notes.md", "old_text": "Teh meeting", "new_text": "The meeting"})),
        say("Fixed 'Teh' to 'The' in notes.md."),
    ]);
    let answer = h.run(model.clone(), "fix the typo in notes.md", &AutoApprove).await;

    // One step: its own sentence is the answer, with no extra summary call.
    assert_eq!(answer, "Fixed 'Teh' to 'The' in notes.md.");
    assert_eq!(h.read("notes.md"), "The meeting is on Monday.\n");

    let reqs = model.requests();
    assert_eq!(reqs.len(), 4, "plan + 3 executor calls, no summariser");
    // Planner: grammar-constrained, no tools, no thinking.
    assert!(reqs[0].json_schema.is_some() && reqs[0].tools.is_none() && !reqs[0].thinking);
    // Executor sees the tools and the workspace listing.
    assert!(reqs[1].tools.is_some());
    assert!(reqs[1].messages[1].content.as_ref().unwrap().contains("notes.md"));
    // The model got numbered file content back, then a save confirmation.
    assert!(tool_messages(&reqs[2])[0].contains("    1| Teh meeting is on Monday."));
    let saved = &tool_messages(&reqs[3])[1];
    assert!(saved.starts_with("Saved notes.md (+1 -1 lines)") && saved.contains("reply now"), "{saved}");

    let ev = h.events();
    assert!(ev.iter().any(|e| matches!(e, AgentEvent::Plan { steps } if steps.len() == 1)));
    assert!(ev.iter().any(|e| matches!(e, AgentEvent::ChangeProposed { change, .. } if change.path == "notes.md")));
    assert!(ev.iter().any(|e| matches!(e, AgentEvent::ChangeResolved { applied: true, .. })));
    assert!(matches!(ev.last(), Some(AgentEvent::Answer { .. })));
}

#[tokio::test]
async fn rejected_change_is_not_written_and_model_is_told() {
    let h = Harness::new(&[("a.md", "keep me\n")]);
    let model = Scripted::new(vec![
        plan(&["Rewrite a.md"]),
        call("write_file", json!({"path": "a.md", "content": "gone\n"})),
        say("The change was rejected."),
        say("You rejected the change, so a.md is unchanged."),
    ]);
    h.run(model.clone(), "rewrite a.md", &Reject).await;
    assert_eq!(h.read("a.md"), "keep me\n");
    assert!(tool_messages(&model.requests()[2])[0].contains("rejected"));
    assert!(h.events().iter().any(|e| matches!(e, AgentEvent::ChangeResolved { applied: false, error: None, .. })));
}

#[tokio::test]
async fn general_questions_skip_tools() {
    let h = Harness::new(&[]);
    let model = Scripted::new(vec![plan(&[]), say("Hello! How can I help?")]);
    let answer = h.run(model.clone(), "hi", &AutoApprove).await;
    assert_eq!(answer, "Hello! How can I help?");
    let reqs = model.requests();
    assert_eq!(reqs.len(), 2);
    assert!(reqs[1].tools.is_none());
}

#[tokio::test]
async fn bad_edit_gets_actionable_error_then_succeeds() {
    let h = Harness::new(&[("t.md", "The quick brown fox\n")]);
    let model = Scripted::new(vec![
        plan(&["Change fox to cat in t.md"]),
        call("edit_file", json!({"path": "t.md", "old_text": "quick brwn fox", "new_text": "quick brown cat"})),
        call("edit_file", json!({"path": "t.md", "old_text": "quick brown fox", "new_text": "quick brown cat"})),
        say("Changed fox to cat."),
        say("Done."),
    ]);
    h.run(model.clone(), "change fox to cat", &AutoApprove).await;
    assert_eq!(h.read("t.md"), "The quick brown cat\n");
    let err = &tool_messages(&model.requests()[2])[0];
    assert!(err.starts_with("Error: old_text was not found") && err.contains("line 1"), "{err}");
}

#[tokio::test]
async fn runaway_tool_calls_are_capped() {
    let h = Harness::new(&[("a.md", "x")]);
    let mut script = vec![plan(&["Look around"])];
    for _ in 0..3 {
        script.push(call("list_dir", json!({"path": "."})));
    }
    script.push(say("Listed the folder."));
    script.push(say("I looked at the folder."));
    let model = Scripted::new(script);
    let cfg = AgentConfig { max_tool_calls_per_step: 3, ..AgentConfig::default() };
    h.run_with(model.clone(), "look", &AutoApprove, cfg, &CancelToken::new()).await;
    let reqs = model.requests();
    let wrap_up = &reqs[4];
    assert!(wrap_up.tools.is_none(), "wrap-up must not offer tools");
    assert!(wrap_up.messages.last().unwrap().content.as_ref().unwrap().contains("maximum number of tool calls"));
}

#[tokio::test]
async fn repeated_errors_end_the_step() {
    let h = Harness::new(&[]);
    let mut script = vec![plan(&["Read missing.md"])];
    for _ in 0..3 {
        script.push(call("read_file", json!({"path": "missing.md"})));
    }
    script.push(say("I couldn't find missing.md."));
    let model = Scripted::new(script);
    h.run(model, "read missing.md", &AutoApprove).await;
    let note = h.events().into_iter().find_map(|e| match e {
        AgentEvent::StepFinished { note, .. } => Some(note),
        _ => None,
    });
    assert!(note.unwrap().contains("last 3 tool calls failed"));
}

#[tokio::test]
async fn each_step_gets_fresh_context_with_notes() {
    let h = Harness::new(&[("a.md", "alpha\n"), ("b.md", "beta\n")]);
    let model = Scripted::new(vec![
        plan(&["Note the word in a.md", "Write that word into b.md"]),
        call("read_file", json!({"path": "a.md"})),
        say("a.md contains the word 'alpha'."),
        call("write_file", json!({"path": "b.md", "content": "alpha\n"})),
        say("Wrote alpha into b.md."),
        say("Copied the word into b.md."),
    ]);
    h.run(model.clone(), "copy the word", &AutoApprove).await;
    assert_eq!(h.read("b.md"), "alpha\n");
    let step2 = &model.requests()[3];
    let prompt = step2.messages[1].content.clone().unwrap();
    assert!(prompt.contains("- a.md contains the word 'alpha'."), "{prompt}");
    assert!(prompt.contains("1. [done]") && prompt.contains("2. [NOW]"));
    assert!(tool_messages(step2).is_empty(), "step 1's tool results must not leak into step 2");
    // Step 1 changed nothing, so step 2 isn't told about any saved changes.
    assert!(!prompt.contains("Changes already saved"));
}

#[tokio::test]
async fn later_steps_are_told_about_earlier_changes() {
    let h = Harness::new(&[("todo.md", "## Home\n- Call the plumber\n")]);
    let model = Scripted::new(vec![
        plan(&["Add 'Buy milk' to the Home list in todo.md", "Make sure the Home list is tidy"]),
        call(
            "edit_file",
            json!({"path": "todo.md", "old_text": "- Call the plumber", "new_text": "- Call the plumber\n- Buy milk"}),
        ),
        say("Added Buy milk."),
        say("Nothing to tidy."),
        say("Added Buy milk to todo.md."),
    ]);
    h.run(model.clone(), "add buy milk", &AutoApprove).await;
    let prompt = model.requests()[3].messages[1].content.clone().unwrap();
    assert!(
        prompt.contains(
            "Changes already saved in this task (do not make them again):\n- todo.md (+1 -0 lines, in step 1)"
        ),
        "{prompt}"
    );
}

#[tokio::test]
async fn missing_tool_call_ids_are_filled_in() {
    let h = Harness::new(&[("a.md", "x\n")]);
    let model = Scripted::new(vec![
        plan(&["Read a.md"]),
        call("read_file", json!({"path": "a.md"})),
        say("Read it."),
        say("ok"),
    ]);
    h.run(model.clone(), "read a.md", &AutoApprove).await;
    let req = &model.requests()[2];
    let assistant = req.messages.iter().find(|m| m.role == "assistant").unwrap();
    let tool = req.messages.iter().find(|m| m.role == "tool").unwrap();
    assert!(!assistant.tool_calls[0].id.is_empty());
    assert_eq!(tool.tool_call_id.as_deref(), Some(assistant.tool_calls[0].id.as_str()));
}

/// A model that never answers, to test cancelling mid-request.
struct Hang;
#[async_trait::async_trait]
impl ChatModel for Hang {
    async fn chat(&self, _: ChatRequest) -> anyhow::Result<ChatResponse> {
        std::future::pending().await
    }
}

#[tokio::test]
async fn cancel_interrupts_a_running_request() {
    let dir = tempfile::tempdir().unwrap();
    let agent = Agent::new(Arc::new(Hang), Workspace::new(dir.path()).unwrap(), Arc::default(), AgentConfig::default());
    let cancel = CancelToken::new();
    let c = cancel.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(50)).await;
        c.cancel();
    });
    let events: Arc<Mutex<Vec<AgentEvent>>> = Arc::default();
    let e2 = events.clone();
    let sink = move |e: AgentEvent| e2.lock().unwrap().push(e);
    let out = tokio::time::timeout(Duration::from_secs(2), agent.run("x", &[], &sink, &AutoApprove, &cancel))
        .await
        .expect("cancel must stop the run")
        .unwrap();
    assert_eq!(out, "Stopped.");
    assert!(matches!(events.lock().unwrap().last(), Some(AgentEvent::Cancelled)));
}

#[tokio::test]
async fn long_steps_stay_inside_the_context() {
    // Four ~5,000-character files read in one step, with a context that only
    // holds about two of them: every request must still fit.
    let body = |n: usize| (0..60).map(|i| format!("file {n} line {i}: {}\n", "word ".repeat(15))).collect::<String>();
    let files: Vec<(String, String)> = (1..=4).map(|n| (format!("f{n}.md"), body(n))).collect();
    let refs: Vec<(&str, &str)> = files.iter().map(|(p, c)| (p.as_str(), c.as_str())).collect();
    let h = Harness::new(&refs);
    let mut script = vec![plan(&["Compare the four files"])];
    for n in 1..=4 {
        script.push(call("read_file", json!({"path": format!("f{n}.md")})));
    }
    script.push(say("They are similar."));
    let model = Scripted::new(script);
    let cfg = AgentConfig { context_tokens: 6_000, max_tokens: 1_000, ..AgentConfig::default() };
    let answer = h.run_with(model.clone(), "compare the files", &AutoApprove, cfg.clone(), &CancelToken::new()).await;
    assert_eq!(answer, "They are similar.");

    let budget = (cfg.context_tokens - cfg.max_tokens - 256) as usize;
    let reqs = model.requests();
    for (i, r) in reqs.iter().enumerate() {
        let est = agent_core::agent::estimate_tokens(&r.messages, r.tools.as_ref());
        assert!(est <= budget, "request {i}: {est} > {budget}");
    }
    // The last executor request still has the newest file in full and a note for the oldest.
    let last = tool_messages(&reqs[5]);
    assert!(last[0].starts_with("[Removed to save space:") && last[0].contains("f1.md"), "{}", last[0]);
    assert!(last[3].contains("file 4 line 0"));
}

#[tokio::test]
async fn steps_see_the_chat_so_it_can_mean_a_file() {
    let h = Harness::new(&[("haiku.txt", "Red leaves drift and fall\n")]);
    let model = Scripted::new(vec![
        plan(&["Delete haiku.txt"]),
        call("delete_file", json!({"path": "haiku.txt"})),
        say("Moved haiku.txt to the Trash."),
    ]);
    let history = [agent_core::agent::Turn {
        user: "write a haiku about autumn in haiku.txt".into(),
        assistant: "Wrote a haiku to haiku.txt.".into(),
    }];
    let events = h.events.clone();
    let sink = move |e: AgentEvent| events.lock().unwrap().push(e);
    let answer = h
        .agent(model.clone(), AgentConfig::default())
        .run("delete it", &history, &sink, &AutoApprove, &CancelToken::new())
        .await
        .unwrap();
    assert_eq!(answer, "Moved haiku.txt to the Trash.");
    assert!(!h.root.join("haiku.txt").exists(), "moved to the Trash");
    let step_prompt = model.requests()[1].messages[1].content.clone().unwrap();
    assert!(
        step_prompt.contains("Earlier in this conversation") && step_prompt.contains("Wrote a haiku to haiku.txt"),
        "{step_prompt}"
    );
    assert!(h.events().iter().any(|e| matches!(e, AgentEvent::ChangeProposed { change, .. } if change.is_delete)));
}
