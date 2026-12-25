"use client";

import { useCallback, useEffect, useRef, useState } from "react";

interface Doc {
  name: string;
  chunks: number;
  created: string;
}
interface Memory {
  id: number;
  text: string;
  created: string;
}

/** Long-term memory: uploaded documents (RAG) and facts NOVA has saved about the user. */
export function MemoryPanel({ apiUrl, version }: { apiUrl: string; version: number }) {
  const [tab, setTab] = useState<"docs" | "memories">("docs");
  const [docs, setDocs] = useState<Doc[]>([]);
  const [memories, setMemories] = useState<Memory[]>([]);
  const [busy, setBusy] = useState<string>();
  const [error, setError] = useState<string>();
  const [dragging, setDragging] = useState(false);
  const input = useRef<HTMLInputElement>(null);

  const refresh = useCallback(async () => {
    try {
      const [d, m] = await Promise.all([
        fetch(`${apiUrl}/api/documents`).then((r) => (r.ok ? r.json() : [])),
        fetch(`${apiUrl}/api/memories`).then((r) => (r.ok ? r.json() : [])),
      ]);
      setDocs(d);
      setMemories(m);
    } catch {
      /* backend offline; the connection badge already says so */
    }
  }, [apiUrl]);

  useEffect(() => {
    void refresh();
  }, [refresh, version]);

  const upload = async (files: FileList | null) => {
    if (!files?.length) return;
    setError(undefined);
    for (const file of Array.from(files)) {
      setBusy(`Indexing ${file.name}…`);
      const body = new FormData();
      body.append("file", file);
      const res = await fetch(`${apiUrl}/api/documents`, { method: "POST", body }).catch(() => undefined);
      if (!res?.ok) {
        const detail = res ? ((await res.json().catch(() => ({}))) as { detail?: string }).detail : undefined;
        setError(`${file.name}: ${detail ?? "upload failed"}`);
      }
    }
    setBusy(undefined);
    setTab("docs");
    void refresh();
  };

  const remove = async (path: string) => {
    setError(undefined);
    const res = await fetch(`${apiUrl}${path}`, { method: "DELETE" }).catch(() => undefined);
    if (!res?.ok && res?.status !== 404) setError("Couldn't delete that. Is the backend running?");
    void refresh();
  };

  return (
    <section
      className={`panel flex min-h-44 flex-1 flex-col transition ${dragging ? "border-cyan-400/70 bg-cyan-500/5" : ""}`}
      onDragOver={(e) => {
        e.preventDefault();
        setDragging(true);
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={(e) => {
        e.preventDefault();
        setDragging(false);
        void upload(e.dataTransfer.files);
      }}
    >
      <header className="panel-title">
        <span>Memory</span>
        <div className="flex gap-1 normal-case tracking-normal">
          {(["docs", "memories"] as const).map((t) => (
            <button
              key={t}
              onClick={() => setTab(t)}
              className={`rounded-md px-2 py-0.5 text-[11px] ${tab === t ? "bg-slate-700 text-slate-100" : "text-slate-500"}`}
            >
              {t === "docs" ? `Docs ${docs.length}` : `Facts ${memories.length}`}
            </button>
          ))}
        </div>
      </header>

      <ul className="min-h-0 flex-1 space-y-1.5 overflow-y-auto pr-1 text-xs">
        {tab === "docs" &&
          (docs.length === 0 ? (
            <li className="text-slate-500">
              Drop PDFs, notes or markdown here, then ask “what does my resume say about…”.
            </li>
          ) : (
            docs.map((d) => (
              <li key={d.name} className="group flex items-center justify-between gap-2 rounded-lg bg-slate-900/60 px-3 py-1.5">
                <span className="truncate text-slate-200">📄 {d.name}</span>
                <span className="flex shrink-0 items-center gap-2 text-slate-500">
                  {d.chunks} {d.chunks === 1 ? "chunk" : "chunks"}
                  <button
                    onClick={() => remove(`/api/documents/${encodeURIComponent(d.name)}`)}
                    className="text-rose-400 opacity-0 group-hover:opacity-100 focus-visible:opacity-100"
                    aria-label={`Delete ${d.name}`}
                  >
                    ✕
                  </button>
                </span>
              </li>
            ))
          ))}
        {tab === "memories" &&
          (memories.length === 0 ? (
            <li className="text-slate-500">Say “remember that…” and NOVA will keep it across sessions.</li>
          ) : (
            memories.map((m) => (
              <li key={m.id} className="group flex items-start justify-between gap-2 rounded-lg bg-slate-900/60 px-3 py-1.5">
                <span className="text-slate-200">{m.text}</span>
                <button
                  onClick={() => remove(`/api/memories/${m.id}`)}
                  className="text-rose-400 opacity-0 group-hover:opacity-100 focus-visible:opacity-100"
                  aria-label="Forget this"
                >
                  ✕
                </button>
              </li>
            ))
          ))}
      </ul>

      <div className="mt-3 flex items-center gap-2">
        <button onClick={() => input.current?.click()} className="btn rounded-lg bg-slate-800 px-3 py-1.5 text-xs">
          Upload document
        </button>
        <span className="truncate text-[11px] text-slate-500">{busy ?? "or drag & drop"}</span>
        <input
          ref={input}
          type="file"
          multiple
          hidden
          accept=".pdf,.txt,.md,.markdown,.csv,.json,.html,.py"
          onChange={(e) => {
            void upload(e.target.files);
            e.target.value = "";
          }}
        />
      </div>
      {error && <p className="mt-2 text-[11px] text-rose-400">{error}</p>}
    </section>
  );
}
