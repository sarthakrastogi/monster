//! Run the eval tasks against a real model.
//!
//!   la-eval --url http://127.0.0.1:8080              # an already running llama-server
//!   la-eval --server path/to/llama-server --model path/to/model.gguf
//!   options: --tasks evals/tasks  --only typo-fix  --thinking  --ctx 16384
//!
//! Prints PASS/FAIL per task with failed checks, time and tool-call counts.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use agent_core::agent::{Agent, AgentConfig, AgentEvent, AutoApprove, CancelToken};
use agent_core::changes::ChangeLog;
use agent_core::engine::{Engine, EngineOptions};
use agent_core::eval::{
    check_answer_length, check_tool_use, copy_dir, load_task, run_checks, serve_web_fixture, snapshot,
};
use agent_core::llm::OpenAiCompat;
use agent_core::web::WebTools;
use agent_core::workspace::Workspace;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let get = |flag: &str| args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1)).cloned();
    let has = |flag: &str| args.iter().any(|a| a == flag);
    if has("--help") || has("-h") {
        println!(
            "usage: la-eval (--url URL | --server BIN --model GGUF) [--tasks DIR] [--only NAME] [--thinking] [--ctx N]"
        );
        return Ok(());
    }

    let tasks_dir = PathBuf::from(get("--tasks").unwrap_or_else(|| "evals/tasks".into()));
    let ctx: u32 = get("--ctx").map(|c| c.parse()).transpose()?.unwrap_or(16_384);
    let mut _engine: Option<Engine> = None;
    let url = match (get("--url"), get("--server"), get("--model")) {
        (Some(u), _, _) => u,
        (None, Some(bin), Some(model)) => {
            let mut opts = EngineOptions::new(bin, model, ctx);
            opts.log_file = Some(std::env::temp_dir().join("la-eval-llama-server.log"));
            opts.pid_file = Some(std::env::temp_dir().join("la-eval-llama-server.pid"));
            eprintln!("starting llama-server…");
            let e = Engine::start(opts).await?;
            let u = e.base_url().to_string();
            _engine = Some(e);
            u
        }
        _ => anyhow::bail!("give --url, or --server and --model (see --help)"),
    };

    let mut names: Vec<String> = std::fs::read_dir(&tasks_dir)?
        .flatten()
        .filter(|e| e.path().join("task.json").is_file())
        .map(|e| e.file_name().to_string_lossy().to_string())
        .collect();
    names.sort();
    if let Some(only) = get("--only") {
        names.retain(|n| only.split(',').any(|o| o == n));
    }

    let cfg = AgentConfig { thinking: has("--thinking"), context_tokens: ctx, ..AgentConfig::default() };
    let model = Arc::new(OpenAiCompat::new(url));
    let mut passed = 0;
    let started_all = Instant::now();

    for name in &names {
        let dir = tasks_dir.join(name);
        let task = load_task(&dir)?;
        let work = tempfile_dir(name)?;
        copy_dir(&dir.join("files"), &work)?;
        let before = snapshot(&work);

        let events: Arc<Mutex<Vec<AgentEvent>>> = Arc::default();
        let ev = events.clone();
        let verbose = has("--verbose");
        let sink = move |e: AgentEvent| {
            if verbose {
                eprintln!("    {}", serde_json::to_string(&e).unwrap_or_default());
            }
            ev.lock().unwrap().push(e);
        };
        let mut agent =
            Agent::new(model.clone(), Workspace::new(&work)?, Arc::new(Mutex::new(ChangeLog::new())), cfg.clone());
        let mut prompt = task.prompt.clone();
        if task.web {
            let base = serve_web_fixture(dir.join("web")).await?;
            prompt = prompt.replace("{BASE}", &base);
            agent = agent.with_web(WebTools::for_tests(format!("{base}/html/")));
        }
        let t0 = Instant::now();
        let result = agent.run(&prompt, &[], &sink, &AutoApprove, &CancelToken::new()).await;
        let secs = t0.elapsed().as_secs_f64();

        let events = events.lock().unwrap().clone();
        let tool_calls = events.iter().filter(|e| matches!(e, AgentEvent::ToolCall { .. })).count();
        let tool_errors = events.iter().filter(|e| matches!(e, AgentEvent::ToolResult { ok: false, .. })).count();
        let mut used: Vec<&str> = events
            .iter()
            .filter_map(|e| match e {
                AgentEvent::ToolCall { name, .. } => Some(name.as_str()),
                _ => None,
            })
            .collect();
        used.sort();
        used.dedup();
        let steps = events.iter().find_map(|e| match e {
            AgentEvent::Plan { steps } => Some(steps.len()),
            _ => None,
        });
        let calls: Vec<String> = events
            .iter()
            .filter_map(|e| match e {
                AgentEvent::ToolCall { name, .. } => Some(name.clone()),
                _ => None,
            })
            .collect();
        let (answer, failed) = match &result {
            Ok(a) => {
                let mut f = run_checks(&task.checks, &before, &work, a);
                f.extend(check_tool_use(&task, &calls));
                f.extend(check_answer_length(&task, a));
                (a.clone(), f)
            }
            Err(e) => (String::new(), vec![format!("agent error: {e:#}")]),
        };
        let ok = failed.is_empty();
        passed += ok as usize;
        println!(
            "{} {name:<20} {secs:>6.0}s  steps={} tools={tool_calls} tool_errors={tool_errors}  used={}",
            if ok { "PASS" } else { "FAIL" },
            steps.map_or("-".into(), |s| s.to_string()),
            used.join(","),
        );
        if !ok {
            for f in &failed {
                println!("       ✗ {f}");
            }
            println!("       answer: {}", answer.replace('\n', " "));
            println!("       files kept in {}", work.display());
        } else {
            let _ = std::fs::remove_dir_all(&work);
        }
        // A dead server would fail every remaining task with "connection refused".
        if let Some(e) = _engine.as_mut()
            && !e.is_running()
        {
            println!("\nllama-server stopped (most likely out of memory); not running the remaining tasks.");
            println!("Close other memory-hungry apps and rerun with --only <the tasks that didn't run>.");
            break;
        }
    }
    println!(
        "\n{passed}/{} passed in {:.0}s{}",
        names.len(),
        started_all.elapsed().as_secs_f64(),
        if cfg.thinking { " (thinking on)" } else { "" }
    );
    Ok(())
}

fn tempfile_dir(name: &str) -> anyhow::Result<PathBuf> {
    let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_millis();
    let d = std::env::temp_dir().join(format!("la-eval-{name}-{stamp}"));
    std::fs::create_dir_all(&d)?;
    Ok(d)
}
