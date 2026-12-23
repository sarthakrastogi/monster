// Typed wrappers around the Rust commands and events (src-tauri/src/lib.rs).
import { invoke } from "@tauri-apps/api/core";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";

export type ModelSpec = {
  id: string;
  name: string;
  quant: string;
  maker: string;
  summary: string;
  score: number;
  size: number;
  resident: number;
};

export type Fit =
  | { kind: "fits" }
  | { kind: "needs_more_memory"; ram_needed: number }
  | { kind: "needs_disk_space"; disk_needed: number };

export type ModelChoice = { model: ModelSpec; fit: Fit; recommended: boolean; installed: boolean; memory_needed: number };

export type Specs = {
  os: string;
  cpu: string;
  cores: number;
  total_ram: number;
  available_ram: number;
  free_disk: number | null;
  unified_memory: boolean;
};

export type MemoryCheck = { ok: boolean; needed: number; available: number; top_apps: { name: string; bytes: number }[] };

export type Turn = { user: string; assistant: string };

export type Status = {
  specs: Specs;
  models: ModelChoice[];
  model: ModelSpec | null;
  platform_supported: boolean;
  engine_installed: boolean;
  model_installed: boolean;
  engine_running: boolean;
  workspace: string | null;
  busy: boolean;
  can_undo: boolean;
  auto_apply: boolean;
  thinking: boolean;
  web: boolean;
  data_dir: string;
  engine_stopped: string | null;
  memory: MemoryCheck | null;
  chats: ChatSummary[];
  current_chat: string | null;
};

export type ChatSummary = { id: string; title: string; workspace: string | null; updated: number };

export type ChangeView = {
  id: number;
  path: string;
  is_new_file: boolean;
  is_delete: boolean;
  diff: string;
  added: number;
  removed: number;
};

// Mirrors agent_core::agent::AgentEvent (serde tag = "type").
export type AgentEvent =
  | { type: "status"; text: string }
  | { type: "plan"; steps: string[] }
  | { type: "step_started"; index: number; text: string }
  | { type: "tool_call"; step: number; name: string; summary: string }
  | { type: "tool_result"; step: number; name: string; ok: boolean; preview: string }
  | { type: "change_proposed"; change: ChangeView; from_web: boolean }
  | { type: "change_resolved"; id: number; applied: boolean; error: string | null }
  | { type: "step_finished"; index: number; note: string }
  | { type: "web_request_proposed"; id: number; step: number; tool: string; target: string }
  | { type: "web_request_resolved"; id: number; allowed: boolean }
  | { type: "answer_partial"; text: string }
  | { type: "answer"; text: string }
  | { type: "cancelled" };

export type Done = { answer: string | null; error: string | null };
export type SetupProgress = { stage: "engine" | "model"; done: number; total: number };

export const api = {
  status: () => invoke<Status>("get_status"),
  setup: () => invoke<Status>("run_setup"),
  startEngine: (force = false) => invoke<Status>("start_engine", { force }),
  chooseModel: (id: string) => invoke<Status>("choose_model", { id }),
  changeModel: () => invoke<Status>("change_model"),
  history: () => invoke<Turn[]>("get_history"),
  setWorkspace: (path: string) => invoke<Status>("set_workspace", { path }),
  createMonsteraFolder: () => invoke<Status>("create_monstera_folder"),
  setOptions: (autoApply: boolean, thinking: boolean, web: boolean) =>
    invoke<Status>("set_options", { autoApply, thinking, web }),
  newChat: () => invoke<Status>("new_chat"),
  openChat: (id: string) => invoke<Status>("open_chat", { id }),
  deleteChat: (id: string) => invoke<Status>("delete_chat", { id }),
  send: (text: string) => invoke<void>("send_message", { text }),
  resolveChange: (id: number, approve: boolean) => invoke<void>("resolve_change", { id, approve }),
  cancel: () => invoke<void>("cancel_task"),
  undo: () => invoke<string>("undo_last"),
};

export const events = {
  agent: (f: (e: AgentEvent) => void): Promise<UnlistenFn> => listen<AgentEvent>("agent-event", (e) => f(e.payload)),
  done: (f: (d: Done) => void): Promise<UnlistenFn> => listen<Done>("agent-done", (e) => f(e.payload)),
  setup: (f: (p: SetupProgress) => void): Promise<UnlistenFn> => listen<SetupProgress>("setup-progress", (e) => f(e.payload)),
};

export function errText(e: unknown): string {
  return typeof e === "string" ? e : e instanceof Error ? e.message : JSON.stringify(e);
}

/** Bytes as "2.8 GB" (decimal, like Finder and Explorer's disk sizes). */
export function gb(n: number, digits = 1): string {
  return `${(n / 1e9).toFixed(digits)} GB`;
}

/** RAM as "8 GB" (binary, like "About this Mac"). */
export function ramGb(n: number): string {
  return `${Math.round(n / 1024 ** 3)} GB`;
}
