//! Talking to the model. The agent only depends on the [`ChatModel`] trait,
//! so tests use a scripted fake and the app uses [`OpenAiCompat`] pointed at
//! the local llama-server.

use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Message {
    pub role: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

impl Message {
    pub fn system(s: impl Into<String>) -> Self {
        Self { role: "system".into(), content: Some(s.into()), tool_calls: vec![], tool_call_id: None }
    }
    pub fn user(s: impl Into<String>) -> Self {
        Self { role: "user".into(), content: Some(s.into()), tool_calls: vec![], tool_call_id: None }
    }
    pub fn assistant(content: impl Into<String>, tool_calls: Vec<ToolCall>) -> Self {
        let content = content.into();
        Self {
            role: "assistant".into(),
            content: if content.is_empty() && !tool_calls.is_empty() { None } else { Some(content) },
            tool_calls,
            tool_call_id: None,
        }
    }
    pub fn tool(id: impl Into<String>, content: impl Into<String>) -> Self {
        Self { role: "tool".into(), content: Some(content.into()), tool_calls: vec![], tool_call_id: Some(id.into()) }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ToolCall {
    #[serde(default)]
    pub id: String,
    #[serde(rename = "type", default = "function_type")]
    pub kind: String,
    pub function: FunctionCall,
}

fn function_type() -> String {
    "function".into()
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FunctionCall {
    pub name: String,
    /// JSON-encoded arguments, as the OpenAI API sends them.
    #[serde(default)]
    pub arguments: String,
}

impl ToolCall {
    pub fn new(id: impl Into<String>, name: impl Into<String>, arguments: Value) -> Self {
        Self {
            id: id.into(),
            kind: "function".into(),
            function: FunctionCall { name: name.into(), arguments: arguments.to_string() },
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct ChatRequest {
    pub messages: Vec<Message>,
    /// OpenAI `tools` array, if the model may call tools.
    pub tools: Option<Value>,
    /// Constrain output to this JSON schema (llama.cpp turns it into a grammar).
    pub json_schema: Option<Value>,
    pub thinking: bool,
    pub max_tokens: u32,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct ChatResponse {
    pub content: String,
    pub tool_calls: Vec<ToolCall>,
    pub completion_tokens: u32,
}

/// Receives the visible reply so far (thinking removed) while it streams.
pub type OnText<'a> = &'a (dyn Fn(&str) + Send + Sync);

#[async_trait::async_trait]
pub trait ChatModel: Send + Sync {
    async fn chat(&self, req: ChatRequest) -> anyhow::Result<ChatResponse>;

    /// Like [`chat`](Self::chat), but reports the visible text as it is
    /// written. Tool calls are collected and returned at the end. The default
    /// doesn't stream.
    async fn chat_stream(&self, req: ChatRequest, on_text: OnText<'_>) -> anyhow::Result<ChatResponse> {
        let _ = on_text;
        self.chat(req).await
    }
}

/// Accumulates an OpenAI server-sent-events stream, one `data:` line at a time.
#[derive(Default)]
pub struct StreamAcc {
    content: String,
    tokens: u32,
    /// Tool calls arrive in pieces: an id and name first, then argument chunks.
    calls: Vec<ToolCall>,
    pub done: bool,
}

impl StreamAcc {
    /// Feed one line. Returns true when new visible text arrived.
    pub fn feed(&mut self, line: &str) -> anyhow::Result<bool> {
        let Some(data) = line.trim().strip_prefix("data:") else { return Ok(false) };
        let data = data.trim();
        if data == "[DONE]" {
            self.done = true;
            return Ok(false);
        }
        let v: Value = serde_json::from_str(data)?;
        if let Some(err) = v.get("error") {
            anyhow::bail!(
                "model server error: {}",
                err.get("message").and_then(Value::as_str).unwrap_or(&err.to_string())
            );
        }
        if let Some(n) = v.pointer("/usage/completion_tokens").and_then(Value::as_u64) {
            self.tokens = n as u32;
        }
        if let Some(parts) = v.pointer("/choices/0/delta/tool_calls").and_then(Value::as_array) {
            for part in parts {
                let i = part
                    .get("index")
                    .and_then(Value::as_u64)
                    .map_or(self.calls.len().saturating_sub(1), |i| i as usize);
                while self.calls.len() <= i {
                    self.calls.push(ToolCall::new("", "", Value::Null));
                    self.calls.last_mut().expect("just pushed").function.arguments.clear();
                }
                let c = &mut self.calls[i];
                if let Some(id) = part.get("id").and_then(Value::as_str) {
                    c.id = id.to_string();
                }
                if let Some(n) = part.pointer("/function/name").and_then(Value::as_str) {
                    c.function.name.push_str(n);
                }
                if let Some(a) = part.pointer("/function/arguments").and_then(Value::as_str) {
                    c.function.arguments.push_str(a);
                }
            }
        }
        match v.pointer("/choices/0/delta/content").and_then(Value::as_str) {
            Some(d) if !d.is_empty() => {
                self.content.push_str(d);
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    pub fn visible(&self) -> String {
        strip_think(&self.content).trim().to_string()
    }

    pub fn finish(self) -> ChatResponse {
        let content = self.visible();
        let tool_calls = self.calls.into_iter().filter(|c| !c.function.name.is_empty()).collect();
        ChatResponse { content, tool_calls, completion_tokens: self.tokens }
    }
}

/// Any OpenAI-compatible `/v1/chat/completions` endpoint; in the app, the
/// bundled llama-server on localhost.
pub struct OpenAiCompat {
    base_url: String,
    http: reqwest::Client,
}

impl OpenAiCompat {
    pub fn new(base_url: impl Into<String>) -> Self {
        let http = reqwest::Client::builder()
            // Slow machines + long outputs: generous, but not infinite.
            .timeout(Duration::from_secs(900))
            .build()
            .expect("reqwest client");
        Self { base_url: base_url.into().trim_end_matches('/').to_string(), http }
    }
}

/// Build the request body. Separate from sending so it can be unit tested.
pub fn request_body(req: &ChatRequest) -> Value {
    let mut body = json!({
        "model": "local",
        "messages": req.messages,
        "max_tokens": req.max_tokens,
        "temperature": if req.thinking { 0.6 } else { 0.3 },
        "top_p": 0.95,
        "chat_template_kwargs": {"enable_thinking": req.thinking},
        "stream": false,
    });
    if let Some(tools) = &req.tools {
        body["tools"] = tools.clone();
        body["tool_choice"] = json!("auto");
    }
    if let Some(schema) = &req.json_schema {
        body["response_format"] = json!({
            "type": "json_schema",
            "json_schema": {"name": "output", "strict": true, "schema": schema}
        });
    }
    body
}

/// Parse an OpenAI chat completion. Strips any `<think>…</think>` that the
/// server didn't already move into `reasoning_content`.
pub fn parse_response(v: &Value) -> anyhow::Result<ChatResponse> {
    if let Some(err) = v.get("error") {
        anyhow::bail!("model server error: {}", err.get("message").and_then(Value::as_str).unwrap_or(&err.to_string()));
    }
    let msg =
        v.pointer("/choices/0/message").ok_or_else(|| anyhow::anyhow!("model server returned no message: {v}"))?;
    let content = msg.get("content").and_then(Value::as_str).unwrap_or("");
    let tool_calls: Vec<ToolCall> = match msg.get("tool_calls") {
        Some(Value::Array(a)) => a.iter().filter_map(|t| serde_json::from_value(t.clone()).ok()).collect(),
        _ => vec![],
    };
    let completion_tokens = v.pointer("/usage/completion_tokens").and_then(Value::as_u64).unwrap_or(0) as u32;
    Ok(ChatResponse { content: strip_think(content).trim().to_string(), tool_calls, completion_tokens })
}

pub fn strip_think(s: &str) -> String {
    let mut out = s.to_string();
    while let Some(start) = out.find("<think>") {
        match out[start..].find("</think>") {
            Some(end) => out.replace_range(start..start + end + "</think>".len(), ""),
            None => out.truncate(start),
        }
    }
    // A stray closing tag with no opener: drop everything before it.
    if let Some(end) = out.find("</think>") {
        out = out[end + "</think>".len()..].to_string();
    }
    out
}

#[async_trait::async_trait]
impl ChatModel for OpenAiCompat {
    async fn chat(&self, req: ChatRequest) -> anyhow::Result<ChatResponse> {
        let resp =
            self.http.post(format!("{}/v1/chat/completions", self.base_url)).json(&request_body(&req)).send().await?;
        let status = resp.status();
        let v: Value = resp.json().await?;
        if !status.is_success() && v.get("error").is_none() {
            anyhow::bail!("model server returned HTTP {status}");
        }
        parse_response(&v)
    }

    async fn chat_stream(&self, req: ChatRequest, on_text: OnText<'_>) -> anyhow::Result<ChatResponse> {
        use futures_util::StreamExt;
        let mut body = request_body(&req);
        body["stream"] = json!(true);
        let resp = self.http.post(format!("{}/v1/chat/completions", self.base_url)).json(&body).send().await?;
        let status = resp.status();
        if !status.is_success() {
            let v: Value = resp.json().await.unwrap_or(Value::Null);
            if v.get("error").is_some() {
                parse_response(&v)?;
            }
            anyhow::bail!("model server returned HTTP {status}");
        }
        let mut acc = StreamAcc::default();
        let mut buf: Vec<u8> = Vec::new();
        let mut stream = resp.bytes_stream();
        while let Some(chunk) = stream.next().await {
            buf.extend_from_slice(&chunk?);
            while let Some(pos) = buf.iter().position(|&b| b == b'\n') {
                let line: Vec<u8> = buf.drain(..=pos).collect();
                if acc.feed(&String::from_utf8_lossy(&line))? {
                    on_text(&acc.visible());
                }
            }
            if acc.done {
                break;
            }
        }
        Ok(acc.finish())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn body_has_tools_schema_and_thinking_switch() {
        let req = ChatRequest {
            messages: vec![Message::user("hi")],
            tools: Some(json!([{"type": "function"}])),
            json_schema: None,
            thinking: false,
            max_tokens: 100,
        };
        let b = request_body(&req);
        assert_eq!(b["chat_template_kwargs"]["enable_thinking"], json!(false));
        assert_eq!(b["tool_choice"], json!("auto"));
        assert!(b.get("response_format").is_none());
        assert_eq!(b["messages"][0], json!({"role": "user", "content": "hi"}));

        let req = ChatRequest { json_schema: Some(json!({"type": "object"})), tools: None, thinking: true, ..req };
        let b = request_body(&req);
        assert_eq!(b["response_format"]["json_schema"]["schema"], json!({"type": "object"}));
        assert!(b.get("tools").is_none());
        assert_eq!(b["chat_template_kwargs"]["enable_thinking"], json!(true));
    }

    #[test]
    fn assistant_tool_call_message_serialises_like_openai() {
        let m = Message::assistant("", vec![ToolCall::new("c1", "read_file", json!({"path": "a"}))]);
        let v = serde_json::to_value(&m).unwrap();
        assert!(v.get("content").is_none());
        assert_eq!(v["tool_calls"][0]["type"], "function");
        assert_eq!(v["tool_calls"][0]["function"]["arguments"], r#"{"path":"a"}"#);
        let t = serde_json::to_value(Message::tool("c1", "ok")).unwrap();
        assert_eq!(t, json!({"role": "tool", "content": "ok", "tool_call_id": "c1"}));
    }

    #[test]
    fn parses_llama_server_tool_call_response() {
        // Shape captured from llama-server b13435 with Nanbeige4.3-3B.
        let v = json!({"choices": [{"finish_reason": "tool_calls", "message": {
            "role": "assistant", "content": "I'll read the notes.md file for you.",
            "tool_calls": [{"type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"notes.md\"}"}, "id": "A3ew"}]
        }}], "usage": {"completion_tokens": 44}});
        let r = parse_response(&v).unwrap();
        assert_eq!(r.tool_calls.len(), 1);
        assert_eq!(r.tool_calls[0].function.name, "read_file");
        assert_eq!(r.tool_calls[0].id, "A3ew");
        assert_eq!(r.completion_tokens, 44);
    }

    #[test]
    fn stream_accumulates_visible_text() {
        let mut acc = StreamAcc::default();
        let chunk = |c: &str| format!("data: {}\n", json!({"choices": [{"delta": {"content": c}}]}));
        assert!(!acc.feed(": keep-alive").unwrap());
        assert!(!acc.feed(r#"data: {"choices":[{"delta":{"role":"assistant"}}]}"#).unwrap());
        assert!(acc.feed(&chunk("<think>hmm")).unwrap());
        assert_eq!(acc.visible(), "", "thinking is hidden while it streams");
        acc.feed(&chunk("</think>Hello")).unwrap();
        acc.feed(&chunk(" world")).unwrap();
        assert_eq!(acc.visible(), "Hello world");
        acc.feed(r#"data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"completion_tokens":7}}"#).unwrap();
        acc.feed("data: [DONE]").unwrap();
        assert!(acc.done);
        let r = acc.finish();
        assert_eq!((r.content.as_str(), r.completion_tokens), ("Hello world", 7));
        let mut bad = StreamAcc::default();
        assert!(
            bad.feed(r#"data: {"error":{"message":"context full"}}"#).unwrap_err().to_string().contains("context full")
        );
    }

    #[test]
    fn stream_collects_tool_calls_sent_in_pieces() {
        // The shape llama-server streams: id + name first, then argument chunks.
        let mut acc = StreamAcc::default();
        let tc = |v: Value| format!("data: {}", json!({"choices": [{"delta": {"tool_calls": [v]}}]}));
        acc.feed(&format!("data: {}", json!({"choices": [{"delta": {"content": "I'll write it."}}]}))).unwrap();
        acc.feed(&tc(
            json!({"index": 0, "id": "c1", "type": "function", "function": {"name": "write_file", "arguments": ""}}),
        ))
        .unwrap();
        acc.feed(&tc(json!({"index": 0, "function": {"arguments": "{\"path\":\"h"}}))).unwrap();
        acc.feed(&tc(json!({"index": 0, "function": {"arguments": "aiku.txt\"}"}}))).unwrap();
        acc.feed(&tc(json!({"index": 1, "id": "c2", "function": {"name": "read_file", "arguments": "{}"}}))).unwrap();
        acc.feed("data: [DONE]").unwrap();
        let r = acc.finish();
        assert_eq!(r.content, "I'll write it.");
        assert_eq!(r.tool_calls.len(), 2);
        assert_eq!((r.tool_calls[0].id.as_str(), r.tool_calls[0].function.name.as_str()), ("c1", "write_file"));
        assert_eq!(r.tool_calls[0].function.arguments, r#"{"path":"haiku.txt"}"#);
        assert_eq!(r.tool_calls[1].function.name, "read_file");
    }

    #[test]
    fn parse_errors_and_think_stripping() {
        assert!(parse_response(&json!({"error": {"message": "boom"}})).unwrap_err().to_string().contains("boom"));
        assert!(parse_response(&json!({})).is_err());
        assert_eq!(strip_think("<think>hmm</think>Answer"), "Answer");
        assert_eq!(strip_think("a<think>x</think>b<think>y</think>c"), "abc");
        assert_eq!(strip_think("Answer<think>unfinished"), "Answer");
        assert_eq!(strip_think("leaked reasoning</think>Answer"), "Answer");
    }
}
