"use client";

import { useEffect, useRef } from "react";
import type { ChatMessage } from "@/lib/voice-client";

export function Transcript({
  messages,
  name,
  partial,
}: {
  messages: ChatMessage[];
  name: string;
  partial?: string;
}) {
  const end = useRef<HTMLDivElement>(null);
  useEffect(() => {
    end.current?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }, [messages, partial]);

  return (
    <section className="panel flex min-h-0 flex-1 flex-col">
      <header className="panel-title">
        <span>Conversation</span>
      </header>
      <div className="min-h-0 flex-1 space-y-3 overflow-y-auto pr-1">
        {messages.length === 0 && (
          <p className="text-sm text-slate-500">Turn on the mic and just start talking. Interrupt any time.</p>
        )}
        {messages.map((m) =>
          m.role === "system" ? (
            m.muted ? (
              <div key={m.id} className="text-center text-[11px] text-slate-600" title="No wake word: ignored">
                (ignored) {m.text}
              </div>
            ) : (
              <div key={m.id} className="text-center text-xs text-amber-300">
                {m.text}
              </div>
            )
          ) : (
            <div key={m.id} className={m.role === "user" ? "flex justify-end" : "flex justify-start"}>
              <div
                className={
                  m.role === "user"
                    ? "max-w-[85%] rounded-2xl rounded-br-sm bg-cyan-500/15 px-3 py-2 text-sm text-cyan-50"
                    : "max-w-[85%] rounded-2xl rounded-bl-sm bg-slate-800/70 px-3 py-2 text-sm text-slate-100"
                }
              >
                {m.role === "assistant" && (
                  <div className="mb-0.5 flex items-center gap-2 text-[10px] uppercase tracking-widest text-violet-300">
                    {name}
                    {m.agent && (
                      <span
                        className="rounded bg-slate-700/60 px-1.5 normal-case tracking-normal text-slate-300"
                        title={`Routed in ${m.agent.ms} ms (score ${m.agent.confidence})`}
                      >
                        {m.agent.icon} {m.agent.label}
                      </span>
                    )}
                  </div>
                )}
                {m.recall && m.recall.length > 0 && (
                  <div className="mb-1 flex flex-wrap gap-1">
                    {m.recall.map((r) => (
                      <span
                        key={r.id}
                        className="rounded bg-violet-500/15 px-1.5 py-0.5 text-[10px] text-violet-200"
                        title={`similarity ${r.similarity}`}
                      >
                        {r.kind === "memory" ? "🧠 memory" : `📄 ${r.source}`}
                      </span>
                    ))}
                  </div>
                )}
                {m.text || (!m.interrupted && <span className="animate-pulse text-slate-500">…</span>)}
                {m.interrupted && <span className="ml-1 text-[10px] text-rose-300">(interrupted)</span>}
              </div>
            </div>
          ),
        )}
        {partial && (
          <div className="flex justify-end" title="Live transcript while you speak">
            <div className="max-w-[85%] rounded-2xl rounded-br-sm border border-dashed border-cyan-500/30 px-3 py-2 text-sm italic text-cyan-100/60">
              {partial}
              <span className="ml-1 inline-block h-1.5 w-1.5 animate-pulse rounded-full bg-cyan-300 align-middle" />
            </div>
          </div>
        )}
        <div ref={end} />
      </div>
    </section>
  );
}
