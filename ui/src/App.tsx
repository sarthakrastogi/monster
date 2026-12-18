import { useCallback, useEffect, useRef, useState } from "react";
import { open } from "@tauri-apps/plugin-dialog";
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

  const refresh = useCallback(async () => {
    try {
      setStatus(await api.status());
    } catch (e) {
      setError(errText(e));
    }
  }, []);

  useEffect(() => {
    refresh();
  }, [refresh]);

  if (!status) return <div className="center muted">{error ?? "Loading…"}</div>;
  if (!status.engine_running) return <Setup status={status} onReady={setStatus} />;
  return <Main status={status} setStatus={setStatus} />;
}

// ---------------------------------------------------------------- setup ----

function Setup({ status, onReady }: { status: Status; onReady: (s: Status) => void }) {
  if (!status.platform_supported) {
    return (
      <div className="center">
        <div className="card setup">
          <img className="logo" src="/logo.svg" alt="" />
        <h1>Monster</h1>
          <p>There's no prebuilt engine for this computer yet. Apple Silicon Macs and 64-bit Windows and Linux are supported.</p>
        </div>
      </div>
    );
  }
  const ready = status.model !== null && status.model_installed && status.engine_installed;
  return ready ? <Loader status={status} onReady={onReady} /> : <Picker status={status} onReady={onReady} />;
}

/** First launch: what this computer has, the best model for it, and a download button. */
function Picker({ status, onReady }: { status: Status; onReady: (s: Status) => void }) {
  const recommended = status.models.find((m) => m.recommended) ?? status.models[status.models.length - 1];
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
      onReady(await api.setup());
    } catch (e) {
      setError(errText(e));
      setWorking(false);
    }
  };

  const others = status.models.filter((m) => m.model.id !== choice.model.id);
  return (
    <div className="center">
      <div className="card setup picker">
        <img className="logo" src="/logo.svg" alt="" />
        <h1>Monster</h1>
        <p className="muted">An assistant that runs entirely on this computer. First, pick the AI model it will use.</p>

        <div className="specs" aria-label="This computer">
          <Spec label="Chip" value={s.cpu} />
          <Spec label="Memory" value={ramGb(s.total_ram)} />
          <Spec label="Free disk" value={s.free_disk === null ? "unknown" : gb(s.free_disk, 0)} />
          <Spec label="System" value={s.os} />
        </div>

        <ModelCard c={choice} big />

        {progress && working && (
          <div className="progress">
            <div className="small">
              {progress.stage === "engine" ? "Downloading the engine" : `Downloading ${choice.model.name}`}:{" "}
              {gb(progress.done)} of {gb(progress.total)}
            </div>
            <div className="bar">
              <div style={{ width: `${(100 * progress.done) / Math.max(progress.total, 1)}%` }} />
            </div>
          </div>
        )}
        {error && <p className="error">{error}</p>}
        {!working && (
          <button className="primary big" onClick={download} disabled={choice.fit.kind !== "fits"}>
            {choice.installed ? "Use this model" : `Download (${gb(choice.model.size)})`}
          </button>
        )}
        {working && !progress && <div className="spinner" />}
        <p className="muted small">
          Saved in {status.data_dir}. Downloads resume if interrupted and are checked against known checksums.
        </p>

        {!working && (
          <>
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
          </>
        )}
      </div>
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

/** Model chosen and downloaded: check free memory, then load it. */
function Loader({ status, onReady }: { status: Status; onReady: (s: Status) => void }) {
  const [working, setWorking] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const model = status.model!;

  const start = useCallback(
    async (force: boolean) => {
      setError(null);
      setWorking(true);
      try {
        onReady(await api.startEngine(force));
      } catch (e) {
        setError(errText(e));
      }
      setWorking(false);
    },
    [onReady],
  );

  useEffect(() => {
    if (!status.memory) start(false); // straight in, unless we already know memory is short
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const mem = status.memory;
  return (
    <div className="center">
      <div className="card setup">
        <img className="logo" src="/logo.svg" alt="" />
        <h1>Monster</h1>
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
            <button className="link small" onClick={async () => onReady(await api.changeModel())}>
              Choose another model
            </button>
          </>
        ) : (
          <>
            <p>{working ? `Loading ${model.name}… this takes a few seconds.` : "The model isn't running."}</p>
            {working ? (
              <div className="spinner" />
            ) : (
              <div className="row">
                <button className="primary" onClick={() => start(false)}>
                  Start the model
                </button>
                <button onClick={async () => onReady(await api.changeModel())}>Choose another model</button>
              </div>
            )}
          </>
        )}
        {error && <p className="error">{error}</p>}
      </div>
    </div>
  );
}

// ----------------------------------------------------------------- main ----

function Main({ status, setStatus }: { status: Status; setStatus: (s: Status) => void }) {
  // If the engine died mid-task we were remounted after a restart; keep the reason visible.
  const [items, setItems] = useState<Item[]>(status.engine_stopped ? [{ kind: "note", text: status.engine_stopped }] : []);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(status.busy);
  const [toast, setToast] = useState<string | null>(null);
  const feedEnd = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);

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
      updateRun((r) => (e.type === "answer_partial" ? { ...r, partial: e.text } : { ...r, events: [...r.events, e] })),
    );
    const d = events.done((done) => {
      updateRun((r) => ({ ...r, done: true, answer: done.answer ?? undefined, error: done.error ?? undefined }));
      setBusy(false);
      api.status().then(setStatus);
    });
    return () => {
      a.then((f) => f());
      d.then((f) => f());
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    feedEnd.current?.scrollIntoView({ behavior: "smooth" });
  }, [items]);

  const flash = (t: string) => {
    setToast(t);
    setTimeout(() => setToast(null), 3500);
  };

  // The saved chat for the open folder, as finished turns.
  const loadHistory = async (note?: string) => {
    const turns = await api.history();
    const restored: Item[] = turns.flatMap((t): Item[] => [
      { kind: "user", text: t.user },
      { kind: "run", events: [], answer: t.assistant, done: true },
    ]);
    setItems([...(note ? [{ kind: "note" as const, text: note }] : []), ...restored]);
  };

  useEffect(() => {
    if (status.workspace && !status.engine_stopped) loadHistory();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const pickFolder = async () => {
    const dir = await open({ directory: true, multiple: false, title: "Choose a folder the assistant may work in" });
    if (typeof dir !== "string") return;
    try {
      setStatus(await api.setWorkspace(dir));
      await loadHistory(`Working in ${dir}`);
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
    <div className="app">
      {/* Dragging the empty parts of the header moves the window (macOS: the title bar is overlaid). */}
      <header data-tauri-drag-region>
        <button onClick={pickFolder} className={`folder ${status.workspace ? "" : "primary"}`} title={status.workspace ?? ""}>
          <FolderIcon /> {status.workspace ? shortPath(status.workspace) : "Choose a folder"}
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
          onClick={async () => {
            await api.newChat();
            setItems([]);
          }}
          disabled={busy}
        >
          New chat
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

      <main>
        {items.length === 0 && (
          <div className="empty muted">
            <div className="hero">{status.workspace ? "What can I do for you?" : "Pick a folder to begin"}</div>
            {status.workspace ? (
              <>
                <p>Ask for something to do with the files in this folder, or try:</p>
                <div className="chips">
                  {[
                    "Fix the spelling in notes.md",
                    "Summarise meeting.txt into summary.md",
                    ...(status.web ? ["Look up the latest Python release and add it to notes.md"] : []),
                  ].map((t) => (
                    <button key={t} className="chip" onClick={() => setInput(t)}>
                      {t}
                    </button>
                  ))}
                </div>
              </>
            ) : (
              <p>Choose a folder to start. The assistant can only see and change files inside it.</p>
            )}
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
        <div ref={feedEnd} />
      </main>

      <footer>
        <textarea
          ref={inputRef}
          value={input}
          placeholder={status.workspace ? "Ask anything… (Shift+Enter for a new line)" : "Choose a folder first"}
          disabled={!status.workspace}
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
          <button
            className="primary send"
            onClick={send}
            disabled={!input.trim() || !status.workspace}
            aria-label="Send"
            title="Send (Enter)"
          >
            ↑
          </button>
        )}
      </footer>
      {toast && <div className="toast">{toast}</div>}
    </div>
  );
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
                {finished.get(i) && <div className="small muted stepnote">{finished.get(i)}</div>}
              </li>
            );
          })}
        </ol>
      )}
      {!run.done && !run.partial && <div className="muted small working">{working}</div>}
      {!cancelled && (run.answer ?? run.partial) && (
        <div className={`bubble assistant ${run.answer ? "" : "streaming"}`}>{run.answer ?? run.partial}</div>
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
        <b>{change.is_new_file ? "New file" : "Edit"}</b> {change.path}{" "}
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
