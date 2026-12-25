"use client";

import { useState } from "react";
import type { BackgroundTask } from "@/lib/voice-client";

const STATUS: Record<BackgroundTask["status"], string> = {
  running: "text-amber-300 animate-pulse",
  done: "text-emerald-400",
  error: "text-rose-400",
  cancelled: "text-slate-500",
};

/** Background sub-agents: research / coding jobs that run while the conversation continues. */
export function TasksPanel({ tasks, apiUrl }: { tasks: BackgroundTask[]; apiUrl: string }) {
  const [open, setOpen] = useState<string>();
  const running = tasks.filter((t) => t.status === "running").length;

  const cancel = (id: string) => {
    void fetch(`${apiUrl}/api/tasks/${id}`, { method: "DELETE" }).catch(() => undefined);
  };

  return (
    <section className="panel flex shrink-0 flex-col">
      <header className="panel-title">
        <span>Background agents</span>
        <span className="text-[11px] text-slate-500">{running ? `${running} running` : `${tasks.length} ${tasks.length === 1 ? "task" : "tasks"}`}</span>
      </header>
      {tasks.length === 0 ? (
        <p className="text-xs text-slate-500">
          Long jobs run here while you keep talking. Try: “research the best budget laptops for coding and get back
          to me”.
        </p>
      ) : (
        <ul className="max-h-64 space-y-1.5 overflow-y-auto pr-1">
          {tasks.map((t) => (
            <li key={t.id} className="rounded-lg border border-slate-800 bg-slate-900/60 px-3 py-2 text-xs">
              <div className="flex items-center gap-2">
                <span>{t.agent === "research" ? "🔎" : "💻"}</span>
                <button
                  className="flex-1 truncate text-left text-slate-200 hover:text-white"
                  title={t.task}
                  onClick={() => setOpen(open === t.id ? undefined : t.id)}
                >
                  {t.task}
                </button>
                <span className={STATUS[t.status]}>{t.status}</span>
                {t.status === "running" && (
                  <button className="text-[10px] text-slate-500 hover:text-rose-300" onClick={() => cancel(t.id)}>
                    cancel
                  </button>
                )}
              </div>
              <div className="mt-1 font-mono text-[10px] text-slate-500">
                {t.searches} searches · {t.fetches} pages · {Math.round(t.seconds)} s
                {t.tokens ? ` · ${(t.tokens / 1000).toFixed(1)}k tokens` : ""}
              </div>
              {t.summary && <div className="mt-1 text-slate-300">{t.summary}</div>}
              {t.error && <div className="mt-1 text-rose-300/80">{t.error}</div>}
              {open === t.id && t.report && (
                <pre className="mt-2 max-h-60 overflow-y-auto whitespace-pre-wrap rounded border border-slate-800 bg-slate-950/60 p-2 font-sans text-[11px] text-slate-300">
                  {t.report}
                </pre>
              )}
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
