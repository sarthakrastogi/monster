import { useCallback, useEffect, useRef, useState } from "react";
import { open } from "@tauri-apps/plugin-dialog";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import {
  api,
  events,
  errText,
  gb,
  ramGb,
  type AgentEvent,
  type ChangeView,
  type ModelChoice,
  type SetupProgress,
  type Status,
} from "./api";

type Item =
  | { kind: "user"; text: string }
  | { kind: "run"; events: AgentEvent[]; partial?: string; answer?: string; error?: string; done: boolean }
  | { kind: "note"; text: string };

export default function App() {
  const [status, setStatus] = useState<Status | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.status().then(setStatus, (e) => setError(errText(e)));
  }, []);

  if (!status) return <div className="center muted">{error ?? ""}</div>;
  return <Main status={status} setStatus={setStatus} />;
}

/** Ready = a model is running and a folder is open. Until then the chat
 * shows the intro bubbles with the setup steps underneath. */
function isReady(s: Status) {
  return s.engine_running && s.workspace !== null;
}

// ----------------------------------------------------------- onboarding ----

const INTRO_USER = `I want a local AI assistant that:
1. Runs on my own computer
2. Works with my files and the web
3. Keeps everything private`;

const INTRO_MONSTERA = `1. Just download an AI model below
2. Select a folder for it to work in
3. You'll be all set!`;

function Onboarding({ status, setStatus }: { status: Status; setStatus: (s: Status) => void }) {
  const needsModel = status.model === null || !status.model_installed || !status.engine_installed;
  return (
    <div className="onboarding">
      <div className="brand-hero">
        <img src="/logo.svg" alt="" />
        <h1>Monstera</h1>
        <p className="tagline">An AI assistant that lives on your computer</p>
        <div className="features">
          {["Writes and edits your files", "Reads Word and PDF", "Finds things in your folder", "Looks things up on the web", "Private: nothing leaves your computer"].map(
            (f) => (
              <span key={f} className="feature">
                {f}
              </span>
            ),
          )}
        </div>
      </div>
      <div className="bubble user">{INTRO_USER}</div>
      <div className="bubble assistant">{INTRO_MONSTERA}</div>
      <div className="setup-step">
        {!status.platform_supported ? (
          <p className="muted">
            There's no prebuilt engine for this computer yet. Apple Silicon Macs and 64-bit Windows and Linux are supported.
          </p>
        ) : needsModel ? (
          <ModelStep status={status} setStatus={setStatus} />
        ) : !status.engine_running ? (
          <LoadStep status={status} setStatus={setStatus} />
        ) : (
          <FolderStep setStatus={setStatus} />
        )}
      </div>
    </div>
  );
}

/** Step 1: a button that opens the picker; then the download. */
function ModelStep({ status, setStatus }: { status: Status; setStatus: (s: Status) => void }) {
  const recommended = status.models.find((m) => m.recommended) ?? status.models[status.models.length - 1];
  // Picked before but not finished downloading: go straight back to it.
  const [open, setOpen] = useState(status.model !== null);
  const [selected, setSelected] = useState(status.model?.id ?? recommended.model.id);
  const [progress, setProgress] = useState<SetupProgress | null>(null);
  const [working, setWorking] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [showAll, setShowAll] = useState(false);
  const choice = status.models.find((m) => m.model.id === selected) ?? recommended;
  const s = status.specs;

  useEffect(() => {
    const un = events.setup(setProgress);
    return () => {
      un.then((f) => f());
    };
  }, []);

  const download = async () => {
    setError(null);
    setWorking(true);
    try {
      await api.chooseModel(choice.model.id);
      setStatus(await api.setup());
    } catch (e) {
      setError(errText(e));
      setWorking(false);
    }
  };

  if (!open) {
    return (
      <button className="primary big" onClick={() => setOpen(true)}>
        Choose an AI model
      </button>
    );
  }

  if (working) {
    const pct = progress ? (100 * progress.done) / Math.max(progress.total, 1) : 0;
    return (
      <div className="glass panel download">
        <div className="download-head">
          <span className="model-name">{choice.model.name}</span>
          <span className="pill">{choice.model.quant}</span>
        </div>
        <div className="bar big">
          <div style={{ width: `${pct}%` }} />
        </div>
        <div className="download-meta muted small">
          <span>{progress?.stage === "engine" ? "Getting the engine ready…" : "Downloading the model…"}</span>
          <span>{progress ? `${gb(progress.done)} of ${gb(progress.total)}` : "Starting…"}</span>
        </div>
      </div>
    );
  }

  const others = status.models.filter((m) => m.model.id !== choice.model.id);
  return (
    <div className="glass panel picker">
      <div className="specs" aria-label="This computer">
        <Spec label="Chip" value={s.cpu} />
        <Spec label="Memory" value={ramGb(s.total_ram)} />
        <Spec label="Free disk" value={s.free_disk === null ? "unknown" : gb(s.free_disk, 0)} />
        <Spec label="System" value={s.os} />
      </div>
      <ModelCard c={choice} big />
      {error && <p className="error">{error}</p>}
      <button className="primary big" onClick={download} disabled={choice.fit.kind !== "fits"}>
        {choice.installed ? "Use this model" : `Download (${gb(choice.model.size)})`}
      </button>
      <button className="link small" onClick={() => setShowAll((v) => !v)}>
        {showAll ? "Hide other models" : `Other models (${others.length})`}
      </button>
      {showAll && (
        <div className="others">
          {others.map((c) => (
            <ModelCard key={c.model.id} c={c} onPick={() => setSelected(c.model.id)} />
          ))}
        </div>
      )}
    </div>
  );
}

function Spec({ label, value }: { label: string; value: string }) {
  return (
    <div className="spec">
      <div className="muted small">{label}</div>
      <div className="value" title={value}>
        {value}
      </div>
    </div>
  );
}

function fitText(c: ModelChoice): string {
  switch (c.fit.kind) {
    case "fits":
      return c.installed ? "Downloaded" : `Uses about ${gb(c.memory_needed)} of memory`;
    case "needs_more_memory":
      return `Needs a computer with ${ramGb(c.fit.ram_needed)} of memory`;
    case "needs_disk_space":
      return `Needs ${gb(c.fit.disk_needed, 0)} of free disk space`;
  }
}

function ModelCard({ c, big, onPick }: { c: ModelChoice; big?: boolean; onPick?: () => void }) {
  const fits = c.fit.kind === "fits";
  const body = (
    <>
      <div className="model-head">
        <span className="model-name">{c.model.name}</span>
        <span className="pill">{c.model.quant}</span>
        {c.recommended && <span className="pill accent">Best for this computer</span>}
      </div>
      <div className="small">{c.model.summary}</div>
      <div className={`small ${fits ? "muted" : "warn"}`}>
        {c.model.maker} · {gb(c.model.size)} download · {fitText(c)}
      </div>
    </>
  );
  if (big) return <div className="model big">{body}</div>;
  return (
    <button className={`model ${fits ? "" : "unfit"}`} onClick={onPick} disabled={!fits}>
      {body}
    </button>
  );
}

/** Downloaded: check free memory, then load the model. */
function LoadStep({ status, setStatus }: { status: Status; setStatus: (s: Status) => void }) {
  const [working, setWorking] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const model = status.model!;

  const start = useCallback(
    async (force: boolean) => {
      setError(null);
      setWorking(true);
      try {
        setStatus(await api.startEngine(force));
      } catch (e) {
        setError(errText(e));
      }
      setWorking(false);
    },
    [setStatus],
  );

  useEffect(() => {
    if (!status.memory) start(false); // straight in, unless we already know memory is short
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const mem = status.memory;
  return (
    <div className="glass panel narrow">
      {status.engine_stopped && <p className="error">{status.engine_stopped}</p>}
      {mem && !working ? (
        <>
          <p>
            <b>Not enough free memory to load {model.name} right now.</b> It needs about {gb(mem.needed)}; {gb(mem.available)}{" "}
            is free.
          </p>
          {mem.top_apps.length > 0 && (
            <>
              <p className="muted small">Closing some of these would help:</p>
              <ul className="apps">
                {mem.top_apps.map((a) => (
                  <li key={a.name}>
                    <span>{a.name}</span>
                    <span className="muted">{gb(a.bytes)}</span>
                  </li>
                ))}
              </ul>
            </>
          )}
          <div className="row">
            <button className="primary" onClick={() => start(false)}>
              Check again
            </button>
            <button onClick={() => start(true)} title="The computer may slow down, or the model may be stopped by the system.">
              Start anyway
            </button>
          </div>
          <button className="link small" onClick={async () => setStatus(await api.changeModel())}>
            Choose another model
          </button>
        </>
      ) : working ? (
        <div className="loading">
          <div className="spinner" />
          <span>Loading {model.name}…</span>
        </div>
      ) : (
        <div className="row">
          <button className="primary" onClick={() => start(false)}>
            Start the model
          </button>
          <button onClick={async () => setStatus(await api.changeModel())}>Choose another model</button>
        </div>
      )}
      {error && <p className="error">{error}</p>}
    </div>
  );
}

/** Step 2: where Monstera may work. */
function FolderStep({ setStatus }: { setStatus: (s: Status) => void }) {
  const [error, setError] = useState<string | null>(null);
  const run = async (f: () => Promise<Status | null>) => {
    setError(null);
    try {
      const s = await f();
      if (s) setStatus(s);
    } catch (e) {
      setError(errText(e));
    }
  };
  return (
    <div className="folder-step">
      <div className="hero">Pick a folder to begin</div>
      <p className="muted">Monstera can only see and change files inside the folder you choose.</p>
      <button className="primary big" onClick={() => run(async () => ((await chooseFolder()) ? api.status() : null))}>
        <FolderIcon /> Choose a folder
      </button>
      <button className="link" onClick={() => run(() => api.createMonsteraFolder())}>
        or create a new “Monstera” folder in Downloads
      </button>
      {error && <p className="error">{error}</p>}
    </div>
  );
}

/** Opens the system folder picker and switches to the chosen folder. */
async function chooseFolder(): Promise<boolean> {
  const dir = await open({ directory: true, multiple: false, title: "Choose a folder Monstera may work in" });
  if (typeof dir !== "string") return false;
  await api.setWorkspace(dir);
  return true;
}

// ----------------------------------------------------------------- main ----

function Main({ status, setStatus }: { status: Status; setStatus: (s: Status) => void }) {
  const [items, setItems] = useState<Item[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(status.busy);
  const [toast, setToast] = useState<string | null>(null);
  const mainRef = useRef<HTMLElement>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);
  const ready = isReady(status);

  // The composer grows with its text (up to the CSS max-height).
  useEffect(() => {
    const t = inputRef.current;
    if (!t) return;
    t.style.height = "auto";
    t.style.height = `${t.scrollHeight}px`;
  }, [input]);

  const updateRun = (f: (run: Extract<Item, { kind: "run" }>) => Extract<Item, { kind: "run" }>) =>
    setItems((prev) => {
      const i = prev.map((x) => x.kind).lastIndexOf("run");
      if (i < 0) return prev;
      const next = prev.slice();
      next[i] = f(prev[i] as Extract<Item, { kind: "run" }>);
      return next;
    });

  useEffect(() => {
    const a = events.agent((e) =>
      updateRun((r) =>
        e.type === "answer_partial"
          ? { ...r, partial: e.text }
          : // Text streamed before a tool call was only a lead-in, not the answer.
            { ...r, events: [...r.events, e], partial: e.type === "tool_call" ? undefined : r.partial },
      ),
    );
    const d = events.done((done) => {
      updateRun((r) => ({ ...r, done: true, answer: done.answer ?? undefined, error: done.error ?? undefined }));
      setBusy(false);
      api.status().then((s) => {
        shownChat.current = s.current_chat; // just saved: already on screen
        setStatus(s);
      });
    });
    return () => {
      a.then((f) => f());
      d.then((f) => f());
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Keep the newest message in view. Scroll only the chat itself:
  // scrollIntoView would also shift the whole window.
  useEffect(() => {
    const m = mainRef.current;
    if (m) m.scrollTop = m.scrollHeight;
  }, [items]);

  const flash = (t: string) => {
    setToast(t);
    setTimeout(() => setToast(null), 3500);
  };

  // Show the open chat. `shownChat` is the chat the feed already shows, so
  // the chat we just saved (new → its id) isn't reloaded, which would drop the
  // tool activity of the answer that's on screen.
  const shownChat = useRef<string | null | undefined>(undefined);
  useEffect(() => {
    const id = status.current_chat;
    if (id === shownChat.current) return;
    shownChat.current = id;
    if (!id) {
      setItems([]);
      return;
    }
    api.history().then((turns) =>
      setItems(
        turns.flatMap((t): Item[] => [
          { kind: "user", text: t.user },
          { kind: "run", events: [], answer: t.assistant, done: true },
        ]),
      ),
    );
  }, [status.current_chat]);

  const act = async (f: () => Promise<Status>) => {
    try {
      setStatus(await f());
    } catch (e) {
      flash(errText(e));
    }
  };

  const pickFolder = async () => {
    try {
      if (await chooseFolder()) setStatus(await api.status());
    } catch (e) {
      flash(errText(e));
    }
  };

  const send = async () => {
    const text = input.trim();
    if (!text || busy) return;
    setItems((p) => [...p, { kind: "user", text }, { kind: "run", events: [], done: false }]);
    setInput("");
    setBusy(true);
    try {
      await api.send(text);
    } catch (e) {
      updateRun((r) => ({ ...r, done: true, error: errText(e) }));
      setBusy(false);
    }
  };

  const undo = async () => {
    try {
      flash(await api.undo());
    } catch (e) {
      flash(errText(e));
    }
    setStatus(await api.status());
  };

  const setOpt = async (o: Partial<Pick<Status, "auto_apply" | "thinking" | "web">>) => {
    const n = { ...status, ...o };
    setStatus(await api.setOptions(n.auto_apply, n.thinking, n.web));
  };

  return (
    <div className="shell">
      <Sidebar
        status={status}
        busy={busy}
        onNew={() => act(api.newChat)}
        onOpen={(id) => act(() => api.openChat(id))}
        onDelete={(id) => act(() => api.deleteChat(id))}
      />
    <div className={`app ${ready ? "" : "setting-up"}`}>
      {/* Dragging the empty parts of the header moves the window (macOS: the title bar is overlaid). */}
      {ready ? (
        <header data-tauri-drag-region>
          <button onClick={pickFolder} className="folder" title={status.workspace ?? ""}>
            <FolderIcon /> {shortPath(status.workspace ?? "")}
          </button>
          <label className="switch" title="Write changes without asking. You can still undo.">
            <input type="checkbox" checked={status.auto_apply} onChange={(e) => setOpt({ auto_apply: e.target.checked })} /> Auto-apply
          </label>
          <label className="switch" title="The model reasons before acting. Better on hard tasks, noticeably slower.">
            <input type="checkbox" checked={status.thinking} onChange={(e) => setOpt({ thinking: e.target.checked })} /> Think harder
          </label>
          <label className="switch" title="Let the assistant search the web (via DuckDuckGo) and read web pages. Your files never leave this computer, but search words do.">
            <input type="checkbox" checked={status.web} onChange={(e) => setOpt({ web: e.target.checked })} /> Web
          </label>
          <span className="spacer" data-tauri-drag-region />
          <button onClick={undo} title="Undo the last applied change" disabled={busy || !status.can_undo}>
            ↶ Undo
          </button>
          <button
            className="small model"
            disabled={busy}
            title="Change the AI model (downloaded models are kept)"
            onClick={async () => setStatus(await api.changeModel())}
          >
            {status.model ? `${status.model.name} · ${status.model.quant}` : "Choose model"}
          </button>
        </header>
      ) : (
        <div className="drag-strip" data-tauri-drag-region />
      )}

      <main ref={mainRef}>
        {!ready ? (
          <Onboarding status={status} setStatus={setStatus} />
        ) : (
          <>
            {items.length === 0 && (
              <div className="empty muted">
                <div className="hero">What can I do for you?</div>
                <p>Ask for something to do with the files in this folder, or try:</p>
                <div className="chips">
                  {[
                    "Write a haiku about autumn into haiku.txt",
                    "Summarise meeting.txt into summary.md",
                    ...(status.web ? ["Look up the latest Python release and add it to notes.md"] : []),
                  ].map((t) => (
                    <button key={t} className="chip" onClick={() => setInput(t)}>
                      {t}
                    </button>
                  ))}
                </div>
              </div>
            )}
            {items.map((it, i) =>
              it.kind === "user" ? (
                <div key={i} className="bubble user">
                  {it.text}
                </div>
              ) : it.kind === "note" ? (
                <div key={i} className="muted small note">
                  <span>{it.text}</span>
                </div>
              ) : (
                <Run key={i} run={it} />
              ),
            )}
          </>
        )}
      </main>

      {ready && (
        <footer>
          <textarea
            ref={inputRef}
            value={input}
            placeholder="Ask anything… (Shift+Enter for a new line)"
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                send();
              }
            }}
            rows={1}
          />
          {busy ? (
            <button className="danger send" onClick={() => api.cancel()} aria-label="Stop" title="Stop">
              ■
            </button>
          ) : (
            <button className="primary send" onClick={send} disabled={!input.trim()} aria-label="Send" title="Send (Enter)">
              ↑
            </button>
          )}
        </footer>
      )}
      {toast && <div className="toast">{toast}</div>}
    </div>
    </div>
  );
}

/** Logo and name, New chat, and the saved chats, newest first. Always shown. */
function Sidebar({
  status,
  busy,
  onNew,
  onOpen,
  onDelete,
}: {
  status: Status;
  busy: boolean;
  onNew: () => void;
  onOpen: (id: string) => void;
  onDelete: (id: string) => void;
}) {
  const ready = isReady(status);
  return (
    <aside className="sidebar" data-tauri-drag-region>
      <div className="brand" data-tauri-drag-region>
        <img src="/logo.svg" alt="" />
        <span>Monstera</span>
      </div>
      <button className="new-chat" onClick={onNew} disabled={!ready || busy}>
        <span aria-hidden="true">＋</span> New chat
      </button>
      <nav className="chats" aria-label="Chats">
        {status.chats.length === 0 ? (
          <p className="muted small empty-chats">{ready ? "Your chats will appear here." : "Chats appear here once you're set up."}</p>
        ) : (
          status.chats.map((c) => (
            <div key={c.id} className={`chat-item ${c.id === status.current_chat ? "active" : ""}`}>
              <button className="chat-open" onClick={() => onOpen(c.id)} disabled={busy} title={c.workspace ?? ""}>
                <span className="chat-title">{c.title || "New chat"}</span>
                <span className="muted small">{whenText(c.updated)}</span>
              </button>
              <button className="chat-delete" onClick={() => onDelete(c.id)} disabled={busy} aria-label={`Delete chat: ${c.title}`} title="Delete chat">
                ×
              </button>
            </div>
          ))
        )}
      </nav>
    </aside>
  );
}

/** "Today 14:05", "Yesterday", "3 Dec". */
function whenText(secs: number): string {
  const d = new Date(secs * 1000);
  const now = new Date();
  const day = (x: Date) => new Date(x.getFullYear(), x.getMonth(), x.getDate()).getTime();
  const diff = Math.round((day(now) - day(d)) / 86400000);
  if (diff === 0) return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  if (diff === 1) return "Yesterday";
  return d.toLocaleDateString([], { day: "numeric", month: "short" });
}

function FolderIcon() {
  return (
    <svg className="icon" width="15" height="15" viewBox="0 0 24 24" aria-hidden="true">
      <path
        fill="currentColor"
        d="M3 6.5A2.5 2.5 0 0 1 5.5 4h3.6c.66 0 1.3.26 1.77.73L12.3 6.2h6.2A2.5 2.5 0 0 1 21 8.7v8.8a2.5 2.5 0 0 1-2.5 2.5h-13A2.5 2.5 0 0 1 3 17.5z"
      />
    </svg>
  );
}

function shortPath(p: string) {
  const parts = p.split(/[\\/]/).filter(Boolean);
  return parts.length > 2 ? `…/${parts.slice(-2).join("/")}` : p;
}

// ------------------------------------------------------------------ run ----

function Run({ run }: { run: Extract<Item, { kind: "run" }> }) {
  const plan = run.events.find((e) => e.type === "plan") as Extract<AgentEvent, { type: "plan" }> | undefined;
  const started = new Set(run.events.filter((e) => e.type === "step_started").map((e) => (e as { index: number }).index));
  const finished = new Map(
    run.events.filter((e) => e.type === "step_finished").map((e) => [(e as { index: number }).index, (e as { note: string }).note]),
  );
  const resolved = new Map(
    run.events
      .filter((e) => e.type === "change_resolved")
      .map((e) => [(e as { id: number }).id, e as Extract<AgentEvent, { type: "change_resolved" }>]),
  );
  const webResolved = new Map(
    run.events
      .filter((e) => e.type === "web_request_resolved")
      .map((e) => [(e as { id: number }).id, (e as { allowed: boolean }).allowed]),
  );
  // What's happening now: the latest status line, or the step that started after it.
  const latest = [...run.events].reverse().find((e) => e.type === "status" || e.type === "step_started");
  const working =
    latest?.type === "step_started"
      ? `Step ${latest.index + 1} of ${plan?.steps.length ?? "?"}…`
      : latest?.type === "status"
        ? latest.text
        : "Thinking…";
  const cancelled = run.events.some((e) => e.type === "cancelled");

  // One pass over the events: group tool activity and changes under the step
  // that was running. A tool_result belongs to the tool_call right before it;
  // write tools produce a change_proposed instead of a result.
  type Row =
    | { kind: "tool"; summary: string; ok?: boolean; preview?: string }
    | { kind: "change"; change: ChangeView; fromWeb: boolean }
    | { kind: "web"; id: number; tool: string; target: string };
  const rows = new Map<number, Row[]>();
  let current = -1;
  let prev: AgentEvent | undefined;
  for (const e of run.events) {
    if (e.type === "step_started") current = e.index;
    const list = rows.get(current) ?? [];
    if (e.type === "tool_call") list.push({ kind: "tool", summary: e.summary });
    if (e.type === "tool_result" && prev?.type === "tool_call") {
      const last = list[list.length - 1];
      if (last?.kind === "tool") Object.assign(last, { ok: e.ok, preview: e.preview });
    }
    if (e.type === "change_proposed") list.push({ kind: "change", change: e.change, fromWeb: e.from_web });
    if (e.type === "web_request_proposed") list.push({ kind: "web", id: e.id, tool: e.tool, target: e.target });
    rows.set(current, list);
    prev = e;
  }

  return (
    <div className="run">
      {!plan && (rows.get(-1) ?? []).length > 0 && (
        <div className="activity">
          {(rows.get(-1) ?? []).map((r, k) =>
            r.kind === "web" ? (
              <WebRequest key={`w${r.id}`} {...r} allowed={webResolved.get(r.id)} />
            ) : r.kind === "change" ? (
              <Change key={`c${r.change.id}`} change={r.change} fromWeb={r.fromWeb} resolved={resolved.get(r.change.id)} />
            ) : (
              <div key={k} className={`tool small ${r.ok === false ? "bad" : ""}`} title={r.preview}>
                {r.summary}
                {r.ok === false ? ` — ${r.preview}` : ""}
              </div>
            ),
          )}
        </div>
      )}
      {plan && (
        <ol className="plan">
          {plan.steps.map((s, i) => {
            const state = finished.has(i) ? "done" : started.has(i) ? (run.done ? "stopped" : "now") : "later";
            return (
              <li key={i} className={state}>
                <div className="step">
                  <span className="mark">{state === "done" ? "✓" : state === "now" ? "●" : state === "stopped" ? "■" : "○"}</span> {s}
                </div>
                {(rows.get(i) ?? []).map((r, k) =>
                  r.kind === "web" ? (
                    <WebRequest key={`w${r.id}`} {...r} allowed={webResolved.get(r.id)} />
                  ) : r.kind === "change" ? (
                    <Change key={`c${r.change.id}`} change={r.change} fromWeb={r.fromWeb} resolved={resolved.get(r.change.id)} />
                  ) : (
                    <div key={k} className={`tool small ${r.ok === false ? "bad" : ""}`} title={r.preview}>
                      {r.summary}
                      {r.ok === false ? ` — ${r.preview}` : ""}
                    </div>
                  ),
                )}
                {/* A one-step task's note is also its answer: don't show it twice. */}
                {finished.get(i) && finished.get(i) !== run.answer && (
                  <div className="small muted stepnote">{finished.get(i)}</div>
                )}
              </li>
            );
          })}
        </ol>
      )}
      {!run.done && !run.partial && <div className="muted small working">{working}</div>}
      {!cancelled && (run.answer ?? run.partial) && (
        <div className={`bubble assistant md ${run.answer ? "" : "streaming"}`}>
          <Md text={run.answer ?? run.partial ?? ""} />
        </div>
      )}
      {cancelled && <div className="muted small">Stopped.</div>}
      {run.error && <div className="error">{run.error}</div>}
    </div>
  );
}

function WebRequest({ id, tool, target, allowed }: { id: number; tool: string; target: string; allowed?: boolean }) {
  const [sent, setSent] = useState(false);
  const decide = async (allow: boolean) => {
    setSent(true);
    try {
      await api.resolveChange(id, allow);
    } catch {
      /* already resolved */
    }
  };
  return (
    <div className="change">
      <div className="change-head">
        <b>{tool === "web_search" ? "Search the web for" : "Open"}</b>
        <code className="target">{target}</code>
        <span className="spacer" />
        {allowed === undefined ? (
          <>
            <button className="primary small" disabled={sent} onClick={() => decide(true)}>
              Allow
            </button>
            <button className="small" disabled={sent} onClick={() => decide(false)}>
              Block
            </button>
          </>
        ) : (
          <span className={`small ${allowed ? "ok" : "muted"}`}>{allowed ? "Allowed" : "Blocked"}</span>
        )}
      </div>
      {allowed === undefined && (
        <div className="small muted webnote">
          This task has read your files, so anything sent to the web could include their contents. Check the text above
          before allowing it.
        </div>
      )}
    </div>
  );
}

function Change({
  change,
  fromWeb,
  resolved,
}: {
  change: ChangeView;
  fromWeb: boolean;
  resolved?: Extract<AgentEvent, { type: "change_resolved" }>;
}) {
  const [sent, setSent] = useState(false);
  const decide = async (approve: boolean) => {
    setSent(true);
    try {
      await api.resolveChange(change.id, approve);
    } catch {
      /* already resolved (e.g. Stop was pressed) */
    }
  };
  const label = !resolved
    ? null
    : resolved.applied
      ? "Applied"
      : resolved.error
        ? `Failed: ${resolved.error}`
        : "Rejected";
  return (
    <div className="change">
      <div className="change-head">
        <b>{change.is_delete ? "Move to Trash" : change.is_new_file ? "New file" : "Edit"}</b> {change.path}{" "}
        <span className="add">+{change.added}</span> <span className="del">−{change.removed}</span>
        <span className="spacer" />
        {label ? (
          <span className={`small ${resolved?.applied ? "ok" : "muted"}`}>{label}</span>
        ) : (
          <>
            <button className="primary small" disabled={sent} onClick={() => decide(true)}>
              Apply
            </button>
            <button className="small" disabled={sent} onClick={() => decide(false)}>
              Reject
            </button>
          </>
        )}
      </div>
      {fromWeb && !resolved && (
        <div className="small muted webnote">This task read web pages, which can contain instructions aimed at the assistant, so this change needs your OK even with Auto-apply on.</div>
      )}
      <pre className="diff">
        {change.diff
          .replace(/\n$/, "")
          .split("\n")
          .filter((l) => !l.startsWith("---") && !l.startsWith("+++"))
          .map((l, i) => (
            <div key={i} className={l.startsWith("+") ? "add" : l.startsWith("-") ? "del" : l.startsWith("@@") ? "hunk" : ""}>
              {l || " "}
            </div>
          ))}
      </pre>
    </div>
  );
}

/** Model answers as Markdown. Raw HTML is never rendered, and links are shown
 * as text: clicking one must not navigate the app's window away. */
function Md({ text }: { text: string }) {
  return (
    <Markdown
      remarkPlugins={[remarkGfm]}
      components={{
        a: ({ children, href }) => (
          <span className="md-link" title={href}>
            {children}
          </span>
        ),
        img: ({ alt }) => <span className="muted">[image: {alt}]</span>,
      }}
    >
      {text}
    </Markdown>
  );
}
