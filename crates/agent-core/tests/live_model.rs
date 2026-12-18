//! Tests against a real llama-server + model. Skipped unless both are given:
//!
//!   LA_SERVER=/path/to/llama-server LA_MODEL=/path/to/model.gguf \
//!     cargo test -p agent-core --test live_model -- --ignored --nocapture

use agent_core::engine::{Engine, EngineOptions};
use agent_core::llm::{ChatModel, ChatRequest, Message, OpenAiCompat};
use agent_core::tools::tool_specs;
use serde_json::{Value, json};

async fn engine() -> Option<Engine> {
    let (bin, model) = (std::env::var("LA_SERVER").ok()?, std::env::var("LA_MODEL").ok()?);
    let mut opts = EngineOptions::new(bin, model, 8192);
    opts.log_file = Some(std::env::temp_dir().join("la-live-test.log"));
    Some(Engine::start(opts).await.expect("engine should start"))
}

#[tokio::test]
#[ignore = "needs LA_SERVER and LA_MODEL"]
async fn engine_starts_answers_and_calls_tools() {
    let Some(mut e) = engine().await else { return };
    assert!(e.is_running());
    let m = OpenAiCompat::new(e.base_url());

    // Plain answer, thinking off.
    let r = m
        .chat(ChatRequest {
            messages: vec![Message::user("Reply with just the word: ready")],
            max_tokens: 50,
            ..Default::default()
        })
        .await
        .unwrap();
    assert!(r.content.to_lowercase().contains("ready"), "{r:?}");
    assert!(!r.content.contains("<think>"));

    // Grammar-constrained plan always parses.
    let schema = json!({"type":"object","properties":{"needs_files":{"type":"boolean"},"steps":{"type":"array","items":{"type":"string"},"maxItems":3}},"required":["needs_files","steps"],"additionalProperties":false});
    let r = m
        .chat(ChatRequest {
            messages: vec![Message::user("Plan: fix the typos in notes.md")],
            json_schema: Some(schema),
            max_tokens: 300,
            ..Default::default()
        })
        .await
        .unwrap();
    let v: Value = serde_json::from_str(&r.content).expect("plan must be valid JSON");
    assert!(v["steps"].is_array());

    // A tool call comes back in OpenAI format with parseable arguments.
    let r = m
        .chat(ChatRequest {
            messages: vec![
                Message::system("Use the tools to work on files."),
                Message::user("Read the file notes.md."),
            ],
            tools: Some(tool_specs(false)),
            max_tokens: 300,
            ..Default::default()
        })
        .await
        .unwrap();
    let tc = r.tool_calls.first().expect("expected a tool call");
    assert_eq!(tc.function.name, "read_file");
    let args: Value = serde_json::from_str(&tc.function.arguments).unwrap();
    assert_eq!(args["path"], "notes.md");

    e.stop().await;
}
