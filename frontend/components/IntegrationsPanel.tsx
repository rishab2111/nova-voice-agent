"use client";

import { useCallback, useEffect, useState } from "react";

interface RemoteTool {
  name: string;
  description: string;
  confirm: boolean;
}
interface Integration {
  name: string;
  transport: "stdio" | "http";
  status: "disabled" | "connecting" | "connected" | "error";
  error: string | null;
  connect_ms: number | null;
  tools: RemoteTool[];
}

const DOT: Record<Integration["status"], string> = {
  connected: "bg-emerald-400",
  connecting: "bg-amber-300 animate-pulse",
  error: "bg-rose-400",
  disabled: "bg-slate-600",
};

/** MCP servers from backend/mcp_servers.json, with their tools and live status. */
export function IntegrationsPanel({ apiUrl }: { apiUrl: string }) {
  const [items, setItems] = useState<Integration[]>([]);
  const [open, setOpen] = useState<string>();
  const [busy, setBusy] = useState<string>();

  const refresh = useCallback(async () => {
    try {
      const res = await fetch(`${apiUrl}/api/integrations`);
      if (res.ok) setItems(await res.json());
    } catch {
      /* backend offline */
    }
  }, [apiUrl]);

  useEffect(() => {
    void refresh();
    // Servers connect in the background after startup; poll while any is still connecting.
    const id = setInterval(() => void refresh(), 4000);
    return () => clearInterval(id);
  }, [refresh]);

  const reconnect = async (name: string) => {
    setBusy(name);
    await fetch(`${apiUrl}/api/integrations/${encodeURIComponent(name)}/reconnect`, { method: "POST" }).catch(
      () => undefined,
    );
    setBusy(undefined);
    void refresh();
  };

  return (
    <section className="panel flex shrink-0 flex-col">
      <header className="panel-title">
        <span>Integrations (MCP)</span>
        <span className="text-[11px] text-slate-500">
          {items.filter((i) => i.status === "connected").length}/{items.length} connected
        </span>
      </header>
      {items.length === 0 ? (
        <p className="text-xs text-slate-500">
          Add MCP servers (Gmail, Calendar, GitHub, Spotify, filesystem…) to{" "}
          <code className="text-slate-400">backend/mcp_servers.json</code>; see the example file. Their tools show
          up here and NOVA can use them by voice.
        </p>
      ) : (
        <ul className="max-h-56 space-y-1.5 overflow-y-auto pr-1">
          {items.map((i) => (
            <li key={i.name} className="rounded-lg border border-slate-800 bg-slate-900/60 px-3 py-2 text-xs">
              <div className="flex items-center gap-2">
                <span className={`h-2 w-2 shrink-0 rounded-full ${DOT[i.status]}`} title={i.status} />
                <button
                  className="flex-1 truncate text-left font-medium text-slate-200 hover:text-white"
                  onClick={() => setOpen(open === i.name ? undefined : i.name)}
                >
                  {i.name}
                  <span className="ml-2 font-normal text-slate-500">
                    {i.status === "connected"
                      ? `${i.tools.length} ${i.tools.length === 1 ? "tool" : "tools"} · ${i.transport}${i.connect_ms ? ` · ${i.connect_ms} ms` : ""}`
                      : i.status}
                  </span>
                </button>
                {(i.status === "error" || i.status === "connected") && (
                  <button
                    className="text-[10px] text-slate-500 hover:text-cyan-300 disabled:opacity-50"
                    disabled={busy === i.name}
                    onClick={() => void reconnect(i.name)}
                  >
                    {busy === i.name ? "…" : "reconnect"}
                  </button>
                )}
              </div>
              {i.error && <div className="mt-1 line-clamp-2 text-rose-300/80">{i.error}</div>}
              {open === i.name && i.tools.length > 0 && (
                <ul className="mt-2 space-y-1 border-t border-slate-800 pt-2">
                  {i.tools.map((t) => (
                    <li key={t.name} title={t.description}>
                      <span className="font-mono text-violet-300">{t.name.split("__")[1] ?? t.name}</span>
                      {t.confirm && (
                        <span className="ml-1.5 rounded bg-amber-500/15 px-1 text-[10px] text-amber-300">
                          asks first
                        </span>
                      )}
                    </li>
                  ))}
                </ul>
              )}
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
