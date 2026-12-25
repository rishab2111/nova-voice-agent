"use client";

import type { TurnMetrics } from "@/lib/voice-client";

function pct(values: number[], p: number): number | undefined {
  if (!values.length) return undefined;
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.max(0, Math.ceil((p / 100) * sorted.length) - 1)] // nearest rank;
}

const fmt = (v?: number) => (v === undefined ? "—" : `${Math.round(v)} ms`);

export function LatencyPanel({ metrics, endSilenceMs }: { metrics: TurnMetrics[]; endSilenceMs: number }) {
  // Interrupted turns never report their stages, so show the latest turn that finished.
  const last = [...metrics].reverse().find((m) => m.server.first_audio !== undefined) ?? metrics[metrics.length - 1];
  const s = last?.server ?? {};
  const stt = s.stt;
  const recall = s.recall !== undefined ? s.recall - (stt ?? 0) : undefined;
  const llm = s.llm_first_token !== undefined ? s.llm_first_token - (s.recall ?? stt ?? 0) : undefined;
  const tts = s.first_audio !== undefined && s.llm_first_token !== undefined ? s.first_audio - s.llm_first_token : undefined;
  const perceived = metrics.map((m) => m.perceivedMs).filter((v): v is number => v !== undefined);

  const stages = [
    { label: "Speech → text", value: stt, color: "bg-cyan-400" },
    { label: "Memory recall (RAG)", value: recall, color: "bg-emerald-400" },
    { label: "LLM first token", value: llm, color: "bg-violet-400" },
    { label: "First sentence TTS", value: tts, color: "bg-sky-400" },
  ];
  const total = stages.reduce((a, x) => a + (x.value ?? 0), 0) || 1;

  return (
    <section className="panel">
      <header className="panel-title gap-2">
        <span>Latency</span>
        <span className="flex items-center gap-2 text-[11px] tracking-normal whitespace-nowrap text-slate-500 normal-case">
          {s.speculative ? (
            <span
              className="rounded bg-amber-400/15 px-1.5 text-amber-300"
              title="Speech-to-text and Claude started during the endpoint wait"
            >
              ⚡ speculative
            </span>
          ) : null}
          endpoint wait {endSilenceMs} ms
        </span>
      </header>
      <div className="flex flex-wrap items-end justify-between gap-x-6 gap-y-2">
        <div>
          <div className="text-[11px] uppercase tracking-widest text-slate-500">You stop → Nova speaks</div>
          <div className="font-mono text-3xl whitespace-nowrap font-semibold text-cyan-300 tabular-nums">
            {fmt(last?.perceivedMs ?? s.first_audio)}
          </div>
        </div>
        <div className="mb-1 grid grid-cols-[auto_auto] gap-x-3 font-mono whitespace-nowrap text-xs text-slate-400">
          <span>p50</span>
          <span className="text-slate-200">{fmt(pct(perceived, 50))}</span>
          <span>p90</span>
          <span className="text-slate-200">{fmt(pct(perceived, 90))}</span>
        </div>
      </div>
      <div className="mt-4 flex h-2 w-full overflow-hidden rounded-full bg-slate-800">
        {stages.map((st) => (
          <div key={st.label} className={st.color} style={{ width: `${((st.value ?? 0) / total) * 100}%` }} />
        ))}
      </div>
      <ul className="mt-3 space-y-1 text-xs">
        {stages.map((st) => (
          <li key={st.label} className="flex items-center justify-between">
            <span className="flex items-center gap-2 text-slate-400">
              <i className={`inline-block h-2 w-2 rounded-full ${st.color}`} />
              {st.label}
            </span>
            <span className="font-mono text-slate-200">{fmt(st.value)}</span>
          </li>
        ))}
      </ul>
    </section>
  );
}
