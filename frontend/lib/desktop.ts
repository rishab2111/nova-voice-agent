"use client";

/**
 * Bridge to the Tauri desktop shell (frontend/src-tauri). In a normal browser every function here is a no-op,
 * and the Tauri API is loaded lazily so the web build doesn't pay for it.
 *
 * Rust -> page events:
 *   nova://ptt         "down" | "up"   global push-to-talk hotkey (works while the window is hidden)
 *   nova://toggle-mic                  tray menu "Hands-free mic"
 *   nova://interrupt                   tray menu "Stop speaking"
 * Page -> Rust commands:
 *   desktop_info()                     { hotkey, backend }   hotkey label + whether the shell launched the backend
 *   set_status(state)                                       tray tooltip ("NOVA · listening…")
 */
import { useEffect, useState } from "react";
import type { VoiceClient } from "@/lib/voice-client";

export interface DesktopInfo {
  hotkey: string | null; // null: every candidate combo is taken by other apps
  backend: "launched" | "external" | "unavailable";
}

export const isDesktop = () => typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;

export function useDesktopBridge(client: VoiceClient, state: string, onError: (msg: string) => void) {
  const [info, setInfo] = useState<DesktopInfo>();

  useEffect(() => {
    if (!isDesktop()) return;
    let cancelled = false;
    const unlisten: (() => void)[] = [];
    void (async () => {
      const [{ listen }, { invoke }] = await Promise.all([import("@tauri-apps/api/event"), import("@tauri-apps/api/core")]);
      const subs = await Promise.all([
        listen<string>("nova://ptt", (e) => {
          if (e.payload === "down") client.pttDown().catch((err: Error) => onError(err.message));
          else client.pttUp();
        }),
        listen("nova://toggle-mic", () => {
          const on = client.getSnapshot().micOn;
          if (on) client.stopMic();
          else client.startMic().catch((err: Error) => onError(err.message));
        }),
        listen("nova://interrupt", () => client.interrupt()),
      ]);
      if (cancelled) subs.forEach((u) => u());
      else unlisten.push(...subs);
      const i = await invoke<DesktopInfo>("desktop_info");
      if (!cancelled) setInfo(i);
    })();
    return () => {
      cancelled = true;
      unlisten.forEach((u) => u());
    };
  }, [client, onError]);

  useEffect(() => {
    if (!isDesktop()) return;
    void import("@tauri-apps/api/core").then(({ invoke }) => invoke("set_status", { state }).catch(() => undefined));
  }, [state]);

  return info;
}
