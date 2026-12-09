"use client";

import type { ToolEvent } from "@/lib/voice-client";

export function ToolLog({ tools }: { tools: ToolEvent[] }) {
  return (
    <section className="panel flex min-h-0 flex-1 flex-col">
      <header className="panel-title">
        <span>Agent actions</span>
        <span className="text-[11px] text-slate-500">{tools.length} calls</span>
      </header>
      <ul className="min-h-0 flex-1 space-y-2 overflow-y-auto pr-1">
        {tools.length === 0 && (
          <li className="text-xs text-slate-500">
            Tool calls show up here: try “open YouTube”, “set a 1 minute timer for tea” or “how&apos;s my battery?”
          </li>
        )}
        {tools.map((t) => (
          <li key={t.id} className="rounded-lg border border-slate-800 bg-slate-900/60 px-3 py-2 text-xs">
            <div className="flex items-center justify-between">
              <span className="font-mono text-violet-300">{t.name}</span>
              <span
                className={
                  !t.done ? "animate-pulse text-amber-300" : t.isError ? "text-rose-400" : "text-emerald-400"
                }
              >
                {!t.done ? "running" : t.isError ? "error" : `${Math.round(t.ms ?? 0)} ms`}
              </span>
            </div>
            {t.input !== undefined && t.input !== null && Object.keys(t.input as object).length > 0 && (
              <div className="mt-1 truncate font-mono text-slate-500">{JSON.stringify(t.input)}</div>
            )}
            {t.result && <div className="mt-1 line-clamp-2 text-slate-400">{t.result}</div>}
          </li>
        ))}
      </ul>
    </section>
  );
}
