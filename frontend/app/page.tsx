"use client";

import { useCallback, useEffect, useMemo, useState, useSyncExternalStore } from "react";
import { IntegrationsPanel } from "@/components/IntegrationsPanel";
import { LatencyPanel } from "@/components/LatencyPanel";
import { MemoryPanel } from "@/components/MemoryPanel";
import { Orb } from "@/components/Orb";
import { TasksPanel } from "@/components/TasksPanel";
import { ToolLog } from "@/components/ToolLog";
import { Transcript } from "@/components/Transcript";
import { useDesktopBridge } from "@/lib/desktop";
import { VoiceClient } from "@/lib/voice-client";

const WS_URL = process.env.NEXT_PUBLIC_WS_URL ?? "ws://localhost:8000/ws";
const API_URL = process.env.NEXT_PUBLIC_API_URL ?? WS_URL.replace(/^ws/, "http").replace(/\/ws$/, "");

const STATE_LABEL = {
  idle: "Ready",
  listening: "Listening…",
  thinking: "Thinking…",
  speaking: "Speaking",
} as const;

export default function Home() {
  const client = useMemo(() => new VoiceClient(WS_URL), []);
  const snap = useSyncExternalStore(client.subscribe, client.getSnapshot, client.getSnapshot);
  const [text, setText] = useState("");
  const [micError, setMicError] = useState<string>();
  const [now, setNow] = useState(() => Date.now());

  // Tick while a follow-up window is open so the "awake" indicator expires on time.
  useEffect(() => {
    if (!snap.wake.enabled) return;
    const id = setInterval(() => setNow(Date.now()), 500);
    return () => clearInterval(id);
  }, [snap.wake.enabled]);
  const awake = snap.wake.enabled && now < snap.wake.awakeUntil;

  useEffect(() => {
    client.connect();
    return () => client.disconnect();
  }, [client]);

  const getLevel = useCallback(
    () => (snap.state === "speaking" ? client.outputLevel : client.micLevel),
    [client, snap.state],
  );

  const toggleMic = async () => {
    setMicError(undefined);
    if (snap.micOn) return client.stopMic();
    try {
      await client.startMic();
    } catch (e) {
      setMicError(e instanceof Error ? e.message : "Microphone unavailable");
    }
  };

  const desktop = useDesktopBridge(client, snap.state, setMicError);
  const name = snap.info?.assistant ?? "Nova";

  return (
    <main className="mx-auto flex min-h-dvh max-w-[1400px] lg:h-dvh lg:min-h-0 flex-col gap-4 p-4 md:p-6">
      <header className="flex items-center justify-between">
        <div className="flex items-center gap-3">
          <div className="h-2.5 w-2.5 rounded-full bg-cyan-400 shadow-[0_0_12px_2px] shadow-cyan-400/60" />
          <h1 className="text-lg font-semibold tracking-[0.3em] text-slate-100">{name.toUpperCase()}</h1>
          <span className="hidden text-xs text-slate-500 md:inline">real-time voice agent</span>
        </div>
        <div className="flex items-center gap-3 text-xs text-slate-400">
          {snap.info && (
            <span className="hidden font-mono lg:inline">
              {snap.info.model} · whisper {snap.info.stt_model}
            </span>
          )}
          <span className="flex items-center gap-1.5">
            <i
              className={`h-2 w-2 rounded-full ${
                snap.connection === "open"
                  ? "bg-emerald-400"
                  : snap.connection === "connecting"
                    ? "animate-pulse bg-amber-400"
                    : "bg-rose-500"
              }`}
            />
            {snap.connection}
          </span>
        </div>
      </header>

      {/* Narrow screens: one scrolling column (voice, conversation, then panels). Wide: three fixed columns. */}
      <div className="grid min-h-0 flex-1 grid-cols-1 gap-4 lg:grid-cols-[1fr_1.2fr_1fr]">
        <div className="order-last flex min-h-0 flex-col gap-4 lg:order-none lg:overflow-y-auto lg:pr-1">
          <LatencyPanel metrics={snap.metrics} endSilenceMs={snap.endSilenceMs} />
          <ToolLog tools={snap.tools} />
          <TasksPanel tasks={snap.tasks} apiUrl={API_URL} />
          <MemoryPanel apiUrl={API_URL} version={snap.memoryVersion} />
          <IntegrationsPanel apiUrl={API_URL} />
        </div>

        <div className="flex flex-col items-center justify-center gap-6">
          <Orb state={snap.state} getLevel={getLevel} />
          <div className="text-sm tracking-[0.25em] text-slate-300 uppercase">
            {snap.wake.enabled && snap.state === "idle" && !awake
              ? `Say “Hey ${name}”`
              : STATE_LABEL[snap.state]}
          </div>
          <div className="flex items-center gap-3">
            <button
              onClick={toggleMic}
              disabled={snap.connection !== "open"}
              className={`btn h-14 w-14 rounded-full text-xl ${
                snap.micOn ? "bg-cyan-400 text-slate-950 shadow-[0_0_30px] shadow-cyan-400/50" : "bg-slate-800"
              }`}
              aria-label={snap.micOn ? "Turn microphone off" : "Turn microphone on"}
              title={snap.micOn ? "Mic on: just talk" : "Turn mic on"}
            >
              {snap.micOn ? "●" : "🎙"}
            </button>
            <button onClick={() => client.interrupt()} className="btn rounded-full bg-slate-800 px-4 py-2 text-xs">
              Stop
            </button>
            <button
              onClick={() => {
                setMicError(undefined);
                client.reset();
              }}
              className="btn rounded-full bg-slate-800 px-4 py-2 text-xs">
              New chat
            </button>
          </div>
          <label className="flex cursor-pointer items-center gap-2 text-xs text-slate-400">
            <input
              type="checkbox"
              checked={snap.wake.enabled}
              onChange={(e) => client.setWakeWord(e.target.checked)}
              className="accent-cyan-400"
            />
            Wake word (“Hey {name}”)
            {awake && <span className="rounded bg-emerald-500/15 px-1.5 text-[10px] text-emerald-300">awake</span>}
          </label>
          <label className="flex items-center gap-2 text-[11px] text-slate-500">
            End-of-speech wait
            <input
              type="range"
              min={300}
              max={1200}
              step={50}
              value={snap.endSilenceMs}
              onChange={(e) => client.setEndSilence(Number(e.target.value))}
              className="accent-cyan-400"
            />
            <span className="w-12 font-mono">{snap.endSilenceMs}ms</span>
          </label>
          {desktop && (
            <p className={`text-[11px] ${snap.ptt ? "text-cyan-300" : "text-slate-500"}`}>
              {snap.ptt
                ? "Push-to-talk: release to send"
                : desktop.hotkey
                  ? `Hold ${desktop.hotkey} anywhere to talk`
                  : "Global hotkey unavailable (taken by another app): set NOVA_HOTKEY"}
            </p>
          )}
          {(micError || snap.error) && (
            <p className="max-w-sm text-center text-xs text-rose-400">{micError ?? snap.error}</p>
          )}
        </div>

        <div className="flex h-[60dvh] min-h-0 flex-col gap-4 lg:h-auto">
          <Transcript messages={snap.messages} name={name} partial={snap.partial} />
          <form
            className="flex gap-2"
            onSubmit={(e) => {
              e.preventDefault();
              if (!text.trim() || snap.connection !== "open") return; // keep the draft while offline
              setMicError(undefined);
              client.sendText(text.trim());
              setText("");
            }}
          >
            <input
              value={text}
              onChange={(e) => setText(e.target.value)}
              placeholder="…or type a message"
              className="min-w-0 flex-1 rounded-xl border border-slate-800 bg-slate-900/70 px-4 py-2.5 text-sm outline-none focus:border-cyan-500"
            />
            <button
              disabled={snap.connection !== "open"}
              className="btn rounded-xl bg-cyan-500 px-4 text-sm font-medium text-slate-950"
            >
              Send
            </button>
          </form>
        </div>
      </div>
    </main>
  );
}
