//! The window around agent-core. The UI can only call the commands below;
//! all file access, model calls and approvals happen here in Rust.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use agent_core::agent::{Agent, AgentConfig, AgentEvent, Approver, CancelToken, Turn};
use agent_core::changes::{ChangeLog, ChangeView};
use agent_core::engine::{Engine, EngineOptions};
use agent_core::hardware::{self, MemoryCheck, Specs};
use agent_core::llm::OpenAiCompat;
use agent_core::setup::{self, Fit, ModelSpec, Paths};
use agent_core::store::{Chat, ChatSummary, Settings, Store};
use agent_core::web::WebTools;
use agent_core::workspace::Workspace;
use serde::Serialize;
use tauri::{AppHandle, Emitter, Manager, RunEvent, State};
use tokio::sync::{Mutex as AsyncMutex, oneshot};

const ENGINE_DIED: &str = "The model stopped while working, most likely because the computer ran out of memory. Close some other apps (browsers and builds use a lot) and try again.";

type Approvals = Arc<Mutex<HashMap<u64, oneshot::Sender<bool>>>>;

struct AppState {
    paths: Paths,
    store: Store,
    /// Detected once at launch; free memory is re-checked before loading a model.
    specs: Specs,
    inner: AsyncMutex<Inner>,
    changes: Arc<Mutex<ChangeLog>>,
    approvals: Approvals,
    cancel: Mutex<Option<CancelToken>>,
}

struct Inner {
    engine: Option<Engine>,
    workspace: Option<Workspace>,
    /// The open chat; saved once it has a first turn.
    chat: Chat,
    busy: bool,
    /// Chosen model, folder and options; saved whenever they change.
    settings: Settings,
    /// Why the engine went down mid-task, shown until the next task starts.
    engine_stopped: Option<String>,
    /// Set when loading the model was held back for lack of free memory.
    memory: Option<MemoryCheck>,
}

/// One row of the model picker.
#[derive(Serialize)]
struct ModelChoice {
    model: ModelSpec,
    fit: Fit,
    recommended: bool,
    installed: bool,
    memory_needed: u64,
}

#[derive(Serialize)]
struct Status {
    specs: Specs,
    /// Every model, best first, with whether it suits this computer.
    models: Vec<ModelChoice>,
    /// The model the user picked (None on first launch).
    model: Option<ModelSpec>,
    platform_supported: bool,
    engine_installed: bool,
    model_installed: bool,
    engine_running: bool,
    workspace: Option<String>,
    busy: bool,
    can_undo: bool,
    auto_apply: bool,
    thinking: bool,
    web: bool,
    data_dir: String,
    engine_stopped: Option<String>,
    memory: Option<MemoryCheck>,
    /// Saved chats for the sidebar, newest first.
    chats: Vec<ChatSummary>,
    /// The open chat's id, if it has been saved.
    current_chat: Option<String>,
}

#[derive(Clone, Serialize)]
struct SetupProgress {
    stage: &'static str,
    done: u64,
    total: u64,
}

fn chosen_model(inner: &Inner) -> Option<&'static ModelSpec> {
    inner.settings.model_id.as_deref().and_then(setup::find_model)
}

fn model_choices(state: &AppState) -> Vec<ModelChoice> {
    let installed = |m: &ModelSpec| state.paths.installed_model(m).is_some();
    let total = state.specs.total_ram;
    let free_disk = hardware::free_disk(&state.paths.root);
    let best = setup::recommended_model(total, free_disk, &installed).id;
    let ctx = setup::recommended_ctx(total);
    setup::MODELS
        .iter()
        .map(|m| ModelChoice {
            model: *m,
            fit: setup::fit(m, total, free_disk, installed(m)),
            recommended: m.id == best,
            installed: installed(m),
            memory_needed: setup::memory_needed(m, ctx),
        })
        .collect()
}

async fn status(state: &AppState) -> Status {
    let mut inner = state.inner.lock().await;
    let engine_running = inner.engine.as_mut().is_some_and(|e| e.is_running());
    let spec = chosen_model(&inner);
    Status {
        specs: state.specs.clone(),
        models: model_choices(state),
        model: spec.copied(),
        platform_supported: setup::engine_asset(std::env::consts::OS, std::env::consts::ARCH).is_some(),
        engine_installed: state.paths.server_binary().is_some(),
        model_installed: spec.is_some_and(|m| state.paths.installed_model(m).is_some()),
        engine_running,
        workspace: inner.workspace.as_ref().map(|w| w.root().to_string_lossy().to_string()),
        busy: inner.busy,
        can_undo: state.changes.lock().unwrap().applied_count() > 0,
        auto_apply: inner.settings.auto_apply,
        thinking: inner.settings.thinking,
        web: inner.settings.web,
        data_dir: state.paths.root.to_string_lossy().to_string(),
        engine_stopped: inner.engine_stopped.clone(),
        memory: inner.memory.clone(),
        chats: state.store.list_chats(),
        current_chat: (!inner.chat.turns.is_empty()).then(|| inner.chat.id.clone()),
    }
}

fn save_settings(state: &AppState, inner: &Inner) {
    if let Err(e) = state.store.save_settings(&inner.settings) {
        eprintln!("could not save settings: {e:#}");
    }
}

fn save_undo(state: &AppState, inner: &Inner) {
    if let Some(ws) = &inner.workspace
        && let Err(e) = state.store.save_undo(ws.root(), &mut state.changes.lock().unwrap())
    {
        eprintln!("could not save undo history: {e:#}");
    }
}

#[tauri::command]
async fn get_status(state: State<'_, AppState>) -> Result<Status, String> {
    Ok(status(&state).await)
}

/// Download the engine and model (if missing), then start the engine.
#[tauri::command]
async fn run_setup(app: AppHandle, state: State<'_, AppState>) -> Result<Status, String> {
    let spec = chosen_model(&*state.inner.lock().await).ok_or("Choose a model first.")?;
    let a = app.clone();
    setup::install_engine(&state.paths, &move |done, total| {
        let _ = a.emit("setup-progress", SetupProgress { stage: "engine", done, total });
    })
    .await
    .map_err(|e| format!("Downloading the engine failed: {e:#}"))?;
    let a = app.clone();
    setup::install_model(&state.paths, spec, &move |done, total| {
        let _ = a.emit("setup-progress", SetupProgress { stage: "model", done, total });
    })
    .await
    .map_err(|e| format!("Downloading the model failed: {e:#}"))?;
    start_engine_inner(&state, false).await?;
    Ok(status(&state).await)
}

/// Load the model. Unless `force`, first checks there's enough free memory;
/// if not, nothing is started and `Status.memory` says what to close.
#[tauri::command]
async fn start_engine(force: bool, state: State<'_, AppState>) -> Result<Status, String> {
    start_engine_inner(&state, force).await?;
    Ok(status(&state).await)
}

async fn start_engine_inner(state: &AppState, force: bool) -> Result<(), String> {
    let mut inner = state.inner.lock().await;
    if inner.engine.as_mut().is_some_and(|e| e.is_running()) {
        return Ok(());
    }
    let bin = state.paths.server_binary().ok_or("The engine is not installed yet.")?;
    let spec = chosen_model(&inner).ok_or("Choose a model first.")?;
    let model = state.paths.installed_model(spec).ok_or("The model is not downloaded yet.")?;
    let ctx = setup::recommended_ctx(state.specs.total_ram);
    let check = hardware::check_memory(setup::memory_needed(spec, ctx));
    if !check.ok && !force {
        inner.memory = Some(check);
        return Ok(());
    }
    inner.memory = None;
    let mut opts = EngineOptions::new(bin, model, ctx);
    opts.log_file = Some(state.paths.log_dir().join("llama-server.log"));
    opts.pid_file = Some(state.paths.root.join("engine.pid"));
    let engine = Engine::start(opts).await.map_err(|e| format!("Could not start the model: {e:#}"))?;
    inner.engine = Some(engine);
    Ok(())
}

/// Pick the model to download/use. Doesn't download anything yet.
#[tauri::command]
async fn choose_model(id: String, state: State<'_, AppState>) -> Result<Status, String> {
    setup::find_model(&id).ok_or("Unknown model.")?;
    {
        let mut inner = state.inner.lock().await;
        if inner.busy {
            return Err("Wait for the current task to finish first.".into());
        }
        if inner.settings.model_id.as_deref() != Some(&id) {
            if let Some(e) = inner.engine.as_mut() {
                e.kill_now();
            }
            inner.engine = None;
        }
        inner.settings.model_id = Some(id);
        inner.memory = None;
        save_settings(&state, &inner);
    }
    Ok(status(&state).await)
}

/// Back to the model picker: stops the model. Downloaded models are kept.
#[tauri::command]
async fn change_model(state: State<'_, AppState>) -> Result<Status, String> {
    {
        let mut inner = state.inner.lock().await;
        if inner.busy {
            return Err("Wait for the current task to finish first.".into());
        }
        if let Some(e) = inner.engine.as_mut() {
            e.kill_now();
        }
        inner.engine = None;
        inner.settings.model_id = None;
        inner.memory = None;
        save_settings(&state, &inner);
    }
    Ok(status(&state).await)
}

/// The open chat's turns, to show after a restart or switching chats.
#[tauri::command]
async fn get_history(state: State<'_, AppState>) -> Result<Vec<Turn>, String> {
    Ok(state.inner.lock().await.chat.turns.clone())
}

/// Switch folder: save the old folder's undo history and load the new one's.
/// A chat belongs to one folder, so a chat that already has messages is
/// left as it is and a new one starts.
fn open_workspace(state: &AppState, inner: &mut Inner, ws: Workspace) {
    save_undo(state, inner);
    *state.changes.lock().unwrap() = state.store.load_undo(ws.root());
    let root = ws.root().to_path_buf();
    if inner.chat.turns.is_empty() {
        inner.chat.workspace = Some(root.clone());
    } else if inner.chat.workspace.as_deref() != Some(root.as_path()) {
        inner.chat = Chat::new(Some(root.clone()));
        inner.settings.current_chat = None;
    }
    inner.settings.workspace = Some(root);
    inner.workspace = Some(ws);
}

/// Open a saved chat, switching to its folder if it still exists.
#[tauri::command]
async fn open_chat(id: String, state: State<'_, AppState>) -> Result<Status, String> {
    {
        let mut inner = state.inner.lock().await;
        if inner.busy {
            return Err("Wait for the current task to finish first.".into());
        }
        let chat = state.store.load_chat(&id).ok_or("That chat no longer exists.")?;
        let ws = chat.workspace.as_deref().and_then(|p| Workspace::new(p).ok());
        inner.chat = chat;
        if let Some(ws) = ws
            && inner.workspace.as_ref().map(|w| w.root()) != Some(ws.root())
        {
            save_undo(&state, &inner);
            *state.changes.lock().unwrap() = state.store.load_undo(ws.root());
            inner.settings.workspace = Some(ws.root().to_path_buf());
            inner.workspace = Some(ws);
        }
        inner.settings.current_chat = Some(id);
        save_settings(&state, &inner);
    }
    Ok(status(&state).await)
}

/// Delete a saved chat. If it was open, a new one starts.
#[tauri::command]
async fn delete_chat(id: String, state: State<'_, AppState>) -> Result<Status, String> {
    {
        let mut inner = state.inner.lock().await;
        if inner.busy && inner.chat.id == id {
            return Err("Wait for the current task to finish first.".into());
        }
        state.store.delete_chat(&id);
        if inner.chat.id == id {
            inner.chat = Chat::new(inner.workspace.as_ref().map(|w| w.root().to_path_buf()));
            inner.settings.current_chat = None;
            save_settings(&state, &inner);
        }
    }
    Ok(status(&state).await)
}

#[tauri::command]
async fn set_workspace(path: String, state: State<'_, AppState>) -> Result<Status, String> {
    let ws = Workspace::new(&path).map_err(|e| format!("Can't use that folder: {e}"))?;
    {
        let mut inner = state.inner.lock().await;
        if inner.busy {
            return Err("Wait for the current task to finish first.".into());
        }
        open_workspace(&state, &mut inner, ws);
        save_settings(&state, &inner);
    }
    Ok(status(&state).await)
}

/// Make (or reuse) a "Monstera" folder in Downloads and work in it, for
/// people who don't want to pick an existing folder.
#[tauri::command]
async fn create_monstera_folder(app: AppHandle, state: State<'_, AppState>) -> Result<Status, String> {
    let base = app.path().download_dir().or_else(|_| app.path().home_dir()).map_err(|e| e.to_string())?;
    let dir = base.join("Monstera");
    std::fs::create_dir_all(&dir).map_err(|e| format!("Couldn't create {}: {e}", dir.display()))?;
    let ws = Workspace::new(&dir).map_err(|e| format!("Can't use that folder: {e}"))?;
    {
        let mut inner = state.inner.lock().await;
        if inner.busy {
            return Err("Wait for the current task to finish first.".into());
        }
        open_workspace(&state, &mut inner, ws);
        save_settings(&state, &inner);
    }
    Ok(status(&state).await)
}

#[tauri::command]
async fn set_options(
    auto_apply: bool,
    thinking: bool,
    web: bool,
    state: State<'_, AppState>,
) -> Result<Status, String> {
    {
        let mut inner = state.inner.lock().await;
        inner.settings.auto_apply = auto_apply;
        inner.settings.thinking = thinking;
        inner.settings.web = web;
        save_settings(&state, &inner);
    }
    Ok(status(&state).await)
}

#[tauri::command]
async fn new_chat(state: State<'_, AppState>) -> Result<Status, String> {
    {
        let mut inner = state.inner.lock().await;
        if inner.busy {
            return Err("Wait for the current task to finish first.".into());
        }
        inner.chat = Chat::new(inner.workspace.as_ref().map(|w| w.root().to_path_buf()));
        inner.settings.current_chat = None;
        save_settings(&state, &inner);
    }
    Ok(status(&state).await)
}

/// Sends the UI's approve/reject decision to the waiting agent.
struct UiApprover {
    approvals: Approvals,
    auto: bool,
}

#[async_trait::async_trait]
impl Approver for UiApprover {
    async fn approve(&self, change: &ChangeView, from_web: bool) -> bool {
        // Web pages can carry instructions aimed at the model, so changes
        // made after reading one are always shown, even in auto-apply mode.
        if self.auto && !from_web {
            return true;
        }
        let (tx, rx) = oneshot::channel();
        self.approvals.lock().unwrap().insert(change.id, tx);
        rx.await.unwrap_or(false)
    }

    /// Always asks, even in auto-apply mode: the task has read files, and a
    /// search query or address could carry their contents out.
    async fn approve_web(&self, id: u64, _tool: &str, _target: &str) -> bool {
        let (tx, rx) = oneshot::channel();
        self.approvals.lock().unwrap().insert(id, tx);
        rx.await.unwrap_or(false)
    }
}

#[derive(Clone, Serialize)]
struct Done {
    answer: Option<String>,
    error: Option<String>,
}

/// Start a task. Progress arrives as `agent-event`, the end as `agent-done`.
#[tauri::command]
async fn send_message(text: String, app: AppHandle, state: State<'_, AppState>) -> Result<(), String> {
    let text = text.trim().to_string();
    if text.is_empty() {
        return Err("Type a message first.".into());
    }
    let (base_url, ws, history, auto, thinking, web) = {
        let mut inner = state.inner.lock().await;
        if inner.busy {
            return Err("Already working on something.".into());
        }
        let base_url = match inner.engine.as_mut() {
            Some(e) => {
                if !e.is_running() {
                    return Err(ENGINE_DIED.into());
                }
                e.base_url().to_string()
            }
            None => return Err("The model isn't running yet.".into()),
        };
        let ws = inner.workspace.clone().ok_or("Pick a workspace folder first.")?;
        inner.busy = true;
        inner.engine_stopped = None;
        let o = &inner.settings;
        let (auto, thinking, web) = (o.auto_apply, o.thinking, o.web);
        (base_url, ws, inner.chat.turns.clone(), auto, thinking, web)
    };

    let cancel = CancelToken::new();
    *state.cancel.lock().unwrap() = Some(cancel.clone());
    let changes = state.changes.clone();
    let approvals = state.approvals.clone();

    tauri::async_runtime::spawn(async move {
        let agent = Agent::new(
            Arc::new(OpenAiCompat::new(base_url)),
            ws,
            changes,
            AgentConfig {
                thinking,
                // Same value the engine was started with (start_engine_inner).
                context_tokens: setup::recommended_ctx(setup::total_ram_bytes()),
                ..AgentConfig::default()
            },
        );
        let agent = if web { agent.with_web(WebTools::new()) } else { agent };
        let approver = UiApprover { approvals, auto };
        let a = app.clone();
        let sink = move |e: AgentEvent| {
            let _ = a.emit("agent-event", e);
        };
        let result = agent.run(&text, &history, &sink, &approver, &cancel).await;

        let state = app.state::<AppState>();
        let done = {
            let mut inner = state.inner.lock().await;
            inner.busy = false;
            match result {
                Ok(answer) => {
                    inner.chat.push(Turn { user: text, assistant: answer.clone() });
                    if let Err(e) = state.store.save_chat(&inner.chat) {
                        eprintln!("could not save chat: {e:#}");
                    }
                    inner.settings.current_chat = Some(inner.chat.id.clone());
                    save_settings(&state, &inner);
                    Done { answer: Some(answer), error: None }
                }
                Err(e) => {
                    // A dead engine shows up as "connection closed/refused"; say what actually happened.
                    let died = inner.engine.as_mut().is_some_and(|e| !e.is_running());
                    let error = if died {
                        inner.engine_stopped = Some(ENGINE_DIED.into());
                        ENGINE_DIED.to_string()
                    } else {
                        format!("{e:#}")
                    };
                    Done { answer: None, error: Some(error) }
                }
            }
        };
        save_undo(&state, &*state.inner.lock().await);
        *state.cancel.lock().unwrap() = None;
        let _ = app.emit("agent-done", done);
    });
    Ok(())
}

#[tauri::command]
fn resolve_change(id: u64, approve: bool, state: State<'_, AppState>) -> Result<(), String> {
    let tx = state.approvals.lock().unwrap().remove(&id).ok_or("That change is no longer pending.")?;
    let _ = tx.send(approve);
    Ok(())
}

#[tauri::command]
fn cancel_task(state: State<'_, AppState>) -> Result<(), String> {
    if let Some(c) = state.cancel.lock().unwrap().as_ref() {
        c.cancel();
    }
    // Anything still waiting for approval counts as rejected.
    for (_, tx) in state.approvals.lock().unwrap().drain() {
        let _ = tx.send(false);
    }
    Ok(())
}

#[tauri::command]
async fn undo_last(state: State<'_, AppState>) -> Result<String, String> {
    let inner = state.inner.lock().await;
    if inner.busy {
        return Err("Wait for the current task to finish first.".into());
    }
    let result = state.changes.lock().unwrap().undo_last();
    save_undo(&state, &inner);
    match result {
        Ok(Some(path)) => Ok(format!("Restored {path}.")),
        Ok(None) => Err("Nothing to undo.".into()),
        Err(e) => Err(e.to_string()),
    }
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .setup(|app| {
            let dir = app.path().app_data_dir()?;
            std::fs::create_dir_all(&dir)?;
            let store = Store::new(&dir);
            let settings = store.load_settings();
            let state = AppState {
                specs: hardware::detect(&dir),
                paths: Paths::new(&dir),
                inner: AsyncMutex::new(Inner {
                    engine: None,
                    workspace: None,
                    chat: settings
                        .current_chat
                        .as_deref()
                        .and_then(|id| store.load_chat(id))
                        .unwrap_or_else(|| Chat::new(settings.workspace.clone())),
                    busy: false,
                    settings: settings.clone(),
                    engine_stopped: None,
                    memory: None,
                }),
                changes: Arc::new(Mutex::new(ChangeLog::new())),
                approvals: Arc::new(Mutex::new(HashMap::new())),
                cancel: Mutex::new(None),
                store,
            };
            // Reopen the last chat's folder (or the last folder), with its undo history.
            let reopen =
                state.inner.try_lock().expect("not shared yet").chat.workspace.clone().or(settings.workspace.clone());
            if let Some(ws) = reopen.as_deref().and_then(|p| Workspace::new(p).ok()) {
                let mut inner = state.inner.try_lock().expect("not shared yet");
                open_workspace(&state, &mut inner, ws);
            }
            app.manage(state);
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            get_status,
            run_setup,
            start_engine,
            choose_model,
            change_model,
            get_history,
            open_chat,
            delete_chat,
            set_workspace,
            create_monstera_folder,
            set_options,
            new_chat,
            send_message,
            resolve_change,
            cancel_task,
            undo_last
        ])
        .build(tauri::generate_context!())
        .expect("error while building the app");

    app.run(|app, event| {
        if let RunEvent::Exit = event {
            // Don't leave llama-server (and its ~3 GB) running after quit.
            if let Some(state) = app.try_state::<AppState>()
                && let Ok(mut inner) = state.inner.try_lock()
                && let Some(engine) = inner.engine.as_mut()
            {
                engine.kill_now();
            }
        }
    });
}
