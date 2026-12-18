//! Core of local-agent: everything except the window.
//!
//! - [`workspace`]: the folder sandbox every file path goes through
//! - [`tools`]: the tools the model can call
//! - [`changes`]: proposed / applied file changes, with undo
//! - [`llm`]: the chat model interface and the llama-server client
//! - [`agent`]: the plan → step → summarise loop
//! - [`engine`]: starting and stopping llama-server
//! - [`setup`]: downloading the engine and model, picking a model for the machine

pub mod agent;
pub mod changes;
pub mod docs;
pub mod engine;
pub mod error;
pub mod eval;
pub mod hardware;
pub mod llm;
pub mod setup;
pub mod store;
pub mod tools;
pub mod web;
pub mod workspace;

pub use agent::{Agent, AgentConfig, AgentEvent, Approver, AutoApprove, CancelToken, EventSink, Turn};
pub use changes::{ChangeLog, ChangeView};
pub use workspace::Workspace;
