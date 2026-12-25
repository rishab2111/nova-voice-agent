"use client";

import type { ToolEvent } from "@/lib/voice-client";

export function ToolLog({ tools }: { tools: ToolEvent[] }) {
  return (
    <section className="panel flex min-h-40 flex-1 flex-col">
      <header className="panel-title">
        <span>Agent actions</span>
        <span className="text-[11px] text-slate-500">{tools.length} {tools.length === 1 ? "call" : "calls"}</span>
      </header>
      <ul className="min-h-0 flex-1 space-y-2 overflow-y-auto pr-1">
        {tools.length === 0 && (
          <li className="text-xs text-slate-500">
            Tool calls show up here: try “open YouTube”, “set a 1 minute timer for tea” or “how&apos;s my battery?”
          </li>
        )}
        {tools.map((t) => {
          const awaiting = t.done && t.isError && t.result?.includes("CONFIRMATION REQUIRED");
          const [server, tool] = t.name.includes("__") ? t.name.split("__", 2) : [undefined, t.name];
          return (
            <li key={t.id} className="rounded-lg border border-slate-800 bg-slate-900/60 px-3 py-2 text-xs">
              <div className="flex items-center justify-between">
                <span className="font-mono text-violet-300">
                  {server && <span className="mr-1 rounded bg-cyan-500/15 px-1 text-[10px] text-cyan-300">{server}</span>}
                  {tool}
                </span>
                <span
                  className={
                    !t.done || awaiting
                      ? "animate-pulse text-amber-300"
                      : t.isError
                        ? "text-rose-400"
                        : "text-emerald-400"
                  }
                >
                  {!t.done ? "running" : awaiting ? "awaiting your yes" : t.isError ? "error" : `${Math.round(t.ms ?? 0)} ms`}
                </span>
              </div>
              {t.input !== undefined && t.input !== null && Object.keys(t.input as object).length > 0 && (
                <div className="mt-1 truncate font-mono text-slate-500">{JSON.stringify(t.input)}</div>
              )}
              {t.result && !awaiting && <div className="mt-1 line-clamp-2 text-slate-400">{t.result}</div>}
              {t.preview && (
                <figure className="mt-2">
                  {/* eslint-disable-next-line @next/next/no-img-element -- data: URL from the backend */}
                  <img
                    src={t.preview}
                    alt="What NOVA saw"
                    className="w-full rounded border border-slate-700/80 opacity-90"
                  />
                  <figcaption className="mt-1 text-[10px] text-slate-500">👁 what NOVA saw (not saved)</figcaption>
                </figure>
              )}
            </li>
          );
        })}
      </ul>
    </section>
  );
}
