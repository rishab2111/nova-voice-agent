/**
 * Real-time voice client.
 *
 * mic (16 kHz AudioWorklet) -> VAD -> PCM frames over WebSocket while speaking
 * server -> sentence MP3 clips -> decoded and scheduled back-to-back (gapless)
 * user talks over the assistant -> playback stops instantly + server cancels (barge-in)
 */
import { DEFAULT_VAD, Vad } from "./vad";

export type AssistantState = "idle" | "listening" | "thinking" | "speaking";
export type Connection = "connecting" | "open" | "closed";

export interface RecallItem {
  id: number;
  kind: "memory" | "doc";
  source: string;
  similarity: number;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant" | "system";
  text: string;
  interrupted?: boolean;
  muted?: boolean;
  recall?: RecallItem[];
  agent?: { name: string; label: string; icon: string; confidence: number; ms: number };
}

export interface BackgroundTask {
  id: string;
  agent: "research" | "coding";
  task: string;
  status: "running" | "done" | "error" | "cancelled";
  seconds: number;
  summary: string | null;
  report: string | null;
  error: string | null;
  searches: number;
  fetches: number;
  tokens: number;
}

export interface ToolEvent {
  id: string;
  name: string;
  input?: unknown;
  result?: string;
  isError?: boolean;
  preview?: string; // data: URL thumbnail, e.g. the screenshot NOVA looked at
  done: boolean;
  startedAt: number;
  ms?: number;
}

export interface TurnMetrics {
  turnId: string;
  server: Record<string, number>;
  perceivedMs?: number; // end of speech -> first sound out of the speaker (client-measured)
}

export interface Snapshot {
  connection: Connection;
  state: AssistantState;
  micOn: boolean;
  messages: ChatMessage[];
  tools: ToolEvent[];
  metrics: TurnMetrics[];
  error?: string;
  info?: { assistant: string; model: string; stt_model: string; voice: string };
  endSilenceMs: number;
  wake: { enabled: boolean; awakeUntil: number };
  memoryVersion: number; // bumps when memories/documents may have changed
  partial?: string; // live caption of what the user is saying right now
  tasks: BackgroundTask[]; // background sub-agents, newest first
  ptt: boolean; // push-to-talk key held (desktop app global hotkey)
}

const PREROLL_FRAMES = 15; // 300 ms of audio before VAD fired, so first syllables aren't clipped

/** Turn the browser's terse microphone errors into something a person can act on. */
function micError(e: unknown): Error {
  const name = e instanceof Error ? e.name : "";
  if (name === "NotAllowedError")
    return new Error("Microphone access is blocked. Allow it in your browser's site settings, then try again.");
  if (name === "NotFoundError") return new Error("No microphone found. Plug one in, then try again.");
  if (name === "NotReadableError") return new Error("Another app is using the microphone. Close it, then try again.");
  return e instanceof Error ? e : new Error("Microphone unavailable");
}

export class VoiceClient {
  private ws?: WebSocket;
  private listeners = new Set<() => void>();
  private snap: Snapshot = {
    connection: "closed",
    state: "idle",
    micOn: false,
    messages: [],
    tools: [],
    metrics: [],
    endSilenceMs: DEFAULT_VAD.endSilenceMs,
    wake: { enabled: false, awakeUntil: 0 },
    memoryVersion: 0,
    tasks: [],
    ptt: false,
  };

  // capture
  private micCtx?: AudioContext;
  private micOpening?: Promise<void>;
  private micEpoch = 0; // bumped by stopMic, so a mic that is still opening knows it was cancelled
  private micStream?: MediaStream;
  private node?: AudioWorkletNode;
  private vad = new Vad();
  private preroll: ArrayBuffer[] = [];
  micLevel = 0;

  // playback
  private outCtx?: AudioContext;
  private analyser?: AnalyserNode;
  private sources: AudioBufferSourceNode[] = [];
  private playHead = 0;
  private activeTurn?: string;
  private decodeChain: Promise<void> = Promise.resolve();
  private speechEndAt?: number;
  private firstAudioTurn?: string;
  private reconnectTimer?: ReturnType<typeof setTimeout>;
  private closedByUser = false;
  // Push-to-talk: while held, the VAD is bypassed. A mic opened by push-to-talk is PTT-only (no hands-free turns).
  private pttHeld = false;
  private pttStarted = false; // the server was told about this push-to-talk utterance
  private handsFree = true;
  private noteSeq = 0;

  constructor(private url: string) {}

  // ---------------------------------------------------------------- store API
  subscribe = (fn: () => void) => {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  };
  getSnapshot = () => this.snap;
  private set(patch: Partial<Snapshot>) {
    this.snap = { ...this.snap, ...patch };
    this.listeners.forEach((l) => l());
  }

  // ---------------------------------------------------------------- connection
  connect() {
    this.closedByUser = false;
    this.set({ connection: "connecting" });
    const ws = new WebSocket(this.url);
    ws.binaryType = "arraybuffer";
    // Events from a socket that is no longer current are ignored. React's dev mode mounts twice
    // (connect, disconnect, connect): without this, the first socket's late onclose marked the live
    // connection "closed", reset the state, and scheduled a reconnect that orphaned the live socket.
    ws.onopen = () => {
      if (this.ws !== ws) return;
      this.set({ connection: "open", error: undefined });
      if (this.snap.wake.enabled) this.sendJson({ type: "config", wake_word: true });
    };
    ws.onclose = () => {
      if (this.ws !== ws) return;
      this.markInterrupted();
      this.set({ connection: "closed", state: "idle", partial: undefined });
      if (!this.closedByUser) this.reconnectTimer = setTimeout(() => this.connect(), 1500);
    };
    ws.onmessage = (e) => {
      if (this.ws === ws) this.onMessage(JSON.parse(e.data as string));
    };
    this.ws = ws;
  }

  disconnect() {
    this.closedByUser = true;
    clearTimeout(this.reconnectTimer);
    const ws = this.ws;
    this.ws = undefined;
    ws?.close();
    this.set({ connection: "closed" });
    this.stopMic();
  }

  private sendJson(msg: object) {
    if (this.ws?.readyState === WebSocket.OPEN) this.ws.send(JSON.stringify(msg));
  }

  private sendPcm(pcm: ArrayBuffer) {
    if (this.ws?.readyState === WebSocket.OPEN) this.ws.send(pcm);
  }

  // ---------------------------------------------------------------- microphone
  async startMic(handsFree = true) {
    this.handsFree = handsFree;
    if (this.micStream) return;
    // A second click while the permission prompt is open joins the first request.
    this.micOpening ??= this.openMic().finally(() => (this.micOpening = undefined));
    return this.micOpening;
  }

  private async openMic() {
    const epoch = this.micEpoch;
    let stream: MediaStream | undefined;
    let ctx: AudioContext | undefined;
    const release = () => {
      stream?.getTracks().forEach((t) => t.stop());
      void ctx?.close();
    };
    try {
      if (!navigator.mediaDevices) throw new Error("The microphone only works on localhost or over https.");
      this.ensureOutput();
      stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
      });
      // The browser resamples the mic to 16 kHz for us: exactly what Whisper wants.
      ctx = new AudioContext({ sampleRate: 16000 });
      await ctx.audioWorklet.addModule("/mic-processor.js");
      if (epoch !== this.micEpoch) return release(); // switched off while it was opening
      const src = ctx.createMediaStreamSource(stream);
      const node = new AudioWorkletNode(ctx, "mic-processor");
      node.port.onmessage = (e: MessageEvent<{ rms: number; pcm: ArrayBuffer }>) =>
        this.onFrame(e.data.rms, e.data.pcm);
      src.connect(node);
      this.node = node;
      this.micCtx = ctx;
      this.micStream = stream;
    } catch (e) {
      release(); // leave nothing half-open, so the next attempt starts clean
      throw micError(e);
    }
    this.set({ micOn: true });
  }

  stopMic() {
    this.micEpoch++;
    this.node?.disconnect();
    this.node = undefined;
    this.preroll = [];
    this.micStream?.getTracks().forEach((t) => t.stop());
    void this.micCtx?.close();
    this.micCtx = undefined;
    this.micStream = undefined;
    if (this.vad.speaking || this.pttStarted) this.sendJson({ type: "speech_end" });
    this.pttHeld = this.pttStarted = false;
    this.vad = new Vad({ ...DEFAULT_VAD, endSilenceMs: this.snap.endSilenceMs });
    this.micLevel = 0;
    this.set({ micOn: false, ptt: false });
  }

  /** Global hotkey pressed: start an utterance now, cutting NOVA off if it is talking. */
  async pttDown() {
    if (this.pttHeld) return;
    this.pttHeld = true;
    this.set({ ptt: true });
    if (!this.micStream) {
      try {
        await this.startMic(this.micOpening ? this.handsFree : false);
      } catch (e) {
        this.pttHeld = false;
        this.set({ ptt: false });
        throw e;
      }
    }
    if (!this.pttHeld) return; // released while the mic was opening
    this.stopPlayback();
    if (this.snap.state === "thinking" || this.snap.state === "speaking") this.sendJson({ type: "interrupt" });
    if (!this.vad.speaking) {
      this.sendJson({ type: "speech_start" });
      for (const f of this.preroll) this.sendPcm(f);
    }
    this.pttStarted = true;
    this.preroll = [];
    this.vad = new Vad({ ...DEFAULT_VAD, endSilenceMs: this.snap.endSilenceMs });
    this.set({ state: "listening", partial: undefined });
  }

  /** Hotkey released: the utterance is over. No end-of-speech wait at all. */
  pttUp() {
    if (!this.pttHeld) return;
    this.pttHeld = false;
    if (!this.pttStarted) return this.set({ ptt: false }); // released before the mic had opened
    this.pttStarted = false;
    this.speechEndAt = performance.now();
    this.sendJson({ type: "speech_end" });
    this.set({ ptt: false, state: "thinking" });
  }

  setEndSilence(ms: number) {
    this.vad.setEndSilence(ms);
    this.set({ endSilenceMs: ms });
  }

  private onFrame(rms: number, pcm: ArrayBuffer) {
    this.micLevel = this.micLevel * 0.7 + rms * 0.3;
    if (this.pttHeld) {
      this.sendPcm(pcm);
      return;
    }
    const assistantAudible = this.isPlaying();
    const ev = this.handsFree ? this.vad.push(rms, assistantAudible) : null;

    if (ev === "start") {
      if (assistantAudible || this.snap.state === "thinking") this.stopPlayback(); // barge-in
      this.sendJson({ type: "speech_start" });
      for (const f of this.preroll) this.sendPcm(f);
      this.preroll = [];
      this.set({ state: "listening", partial: undefined });
    }
    if (ev === "pause" || ev === "resume") this.sendJson({ type: ev });
    if (this.vad.speaking) {
      this.sendPcm(pcm);
    } else {
      this.preroll.push(pcm);
      if (this.preroll.length > PREROLL_FRAMES) this.preroll.shift();
    }
    if (ev === "end") {
      this.speechEndAt = performance.now();
      this.sendJson({ type: "speech_end" });
      this.set({ state: "thinking" });
    }
  }

  // ---------------------------------------------------------------- text / control
  sendText(text: string) {
    this.ensureOutput();
    this.stopPlayback();
    this.speechEndAt = performance.now();
    this.sendJson({ type: "text", text });
  }

  setWakeWord(enabled: boolean) {
    this.set({ wake: { ...this.snap.wake, enabled } });
    this.sendJson({ type: "config", wake_word: enabled });
  }

  bumpMemory() {
    this.set({ memoryVersion: this.snap.memoryVersion + 1 });
  }

  interrupt() {
    this.stopPlayback();
    this.sendJson({ type: "interrupt" });
  }

  reset() {
    this.stopPlayback();
    this.sendJson({ type: "reset" });
    this.set({ messages: [], tools: [], metrics: [], error: undefined, partial: undefined });
  }

  // ---------------------------------------------------------------- playback
  private ensureOutput() {
    if (!this.outCtx) {
      this.outCtx = new AudioContext({ latencyHint: "interactive" });
      this.analyser = this.outCtx.createAnalyser();
      this.analyser.fftSize = 256;
      this.analyser.connect(this.outCtx.destination);
    }
    void this.outCtx.resume();
  }

  private isPlaying() {
    return !!this.outCtx && this.playHead > this.outCtx.currentTime + 0.02;
  }

  get outputLevel(): number {
    if (!this.analyser || !this.isPlaying()) return 0;
    const data = new Uint8Array(this.analyser.fftSize);
    this.analyser.getByteTimeDomainData(data);
    let sum = 0;
    for (const v of data) sum += ((v - 128) / 128) ** 2;
    return Math.sqrt(sum / data.length);
  }

  private stopPlayback() {
    this.sources.forEach((s) => {
      try {
        s.stop();
      } catch {}
    });
    this.sources = [];
    this.activeTurn = undefined;
    if (this.outCtx) this.playHead = this.outCtx.currentTime;
    this.markInterrupted();
  }

  private enqueueClip(turnId: string, b64: string) {
    this.ensureOutput();
    const ctx = this.outCtx!;
    const bytes = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
    // Decode in parallel, schedule strictly in arrival order.
    const decoded = ctx.decodeAudioData(bytes.buffer);
    this.decodeChain = this.decodeChain.then(async () => {
      let buf: AudioBuffer;
      try {
        buf = await decoded;
      } catch {
        return;
      }
      const announcement = /^(timer|task)-/.test(turnId); // spoken outside any turn
      if (!announcement && turnId !== this.activeTurn) return; // stale clip from an interrupted turn
      const src = ctx.createBufferSource();
      src.buffer = buf;
      src.connect(this.analyser!);
      const startAt = Math.max(ctx.currentTime + 0.005, this.playHead);
      src.start(startAt);
      this.playHead = startAt + buf.duration;
      this.sources.push(src);
      src.onended = () => {
        this.sources = this.sources.filter((s) => s !== src);
        if (this.sources.length === 0) {
          this.sendJson({ type: "playback_done" });
          if (this.snap.state === "speaking") this.set({ state: "idle" });
        }
      };
      if (!announcement && this.firstAudioTurn !== turnId && this.speechEndAt !== undefined) {
        this.firstAudioTurn = turnId;
        const perceived = performance.now() - this.speechEndAt + (startAt - ctx.currentTime) * 1000;
        this.updateMetrics(turnId, { perceivedMs: Math.round(perceived) });
      }
      if (this.snap.state !== "listening") this.set({ state: "speaking" });
    });
  }

  // ---------------------------------------------------------------- server messages
  private onMessage(m: any) {
    switch (m.type) {
      case "ready":
        this.set({ info: m });
        break;
      case "state":
        // Local playback owns "speaking"; don't let the server flip it back mid-clip.
        if (!(m.state === "idle" && this.isPlaying())) this.set({ state: m.state });
        break;
      case "partial":
        if (this.snap.state === "listening") this.set({ partial: m.text });
        break;
      case "transcript":
        this.activeTurn = m.turn_id;
        this.set({
          error: undefined,
          partial: undefined,
          messages: [
            ...this.snap.messages,
            { id: `u-${m.turn_id}`, role: "user", text: m.text },
            { id: `a-${m.turn_id}`, role: "assistant", text: "" },
          ],
        });
        break;
      case "route":
        this.set({
          messages: this.snap.messages.map((msg) =>
            msg.id === `a-${m.turn_id}`
              ? { ...msg, agent: { name: m.agent, label: m.label, icon: m.icon, confidence: m.confidence, ms: m.ms } }
              : msg,
          ),
        });
        break;
      case "task_update": {
        const t = m.task as BackgroundTask;
        const finished = t.status === "done" && this.snap.tasks.find((x) => x.id === t.id)?.status !== "done";
        this.set({
          tasks: [t, ...this.snap.tasks.filter((x) => x.id !== t.id)].slice(0, 20),
          // A finished report is indexed into memory: refresh the Memory panel.
          memoryVersion: finished ? this.snap.memoryVersion + 1 : this.snap.memoryVersion,
        });
        break;
      }
      case "recall":
        // Arrives after the transcript: attach to the newest assistant message.
        this.set({
          messages: this.snap.messages.map((msg, i, all) =>
            i === all.length - 1 && msg.role === "assistant" ? { ...msg, recall: m.items } : msg,
          ),
        });
        break;
      case "wake":
        this.set({ wake: { enabled: m.enabled, awakeUntil: Date.now() + (m.awake_ms ?? 0) } });
        break;
      case "ignored":
        this.set({
          state: "idle",
          partial: undefined,
          messages: [
            ...this.snap.messages,
            { id: `i-${this.noteSeq++}`, role: "system" as const, text: m.text, muted: true },
          ].slice(-200),
        });
        break;
      case "assistant_delta":
        this.set({
          messages: this.snap.messages.map((msg) =>
            msg.id === `a-${m.turn_id}` ? { ...msg, text: msg.text + m.text } : msg,
          ),
        });
        break;
      case "audio":
        this.enqueueClip(m.turn_id, m.data);
        break;
      case "tool":
        if (m.phase === "start") {
          this.set({
            tools: [
              { id: m.id, name: m.name, input: m.input, done: false, startedAt: performance.now() },
              ...this.snap.tools,
            ].slice(0, 30),
          });
        } else {
          this.set({
            tools: this.snap.tools.map((t) =>
              t.id === m.id
                ? {
                    ...t,
                    done: true,
                    result: m.result,
                    isError: m.is_error,
                    preview: m.preview ?? undefined,
                    ms: performance.now() - t.startedAt,
                  }
                : t,
            ),
          });
        }
        break;
      case "turn_end":
        this.updateMetrics(m.turn_id, { server: m.metrics });
        if (this.snap.tools.some((t) => ["remember", "forget_memory"].includes(t.name))) this.bumpMemory();
        if (!this.isPlaying() && this.snap.state !== "listening") this.set({ state: "idle" });
        break;
      case "notification":
        this.set({
          messages: [...this.snap.messages, { id: `n-${this.noteSeq++}`, role: "system", text: m.text }],
        });
        break;
      case "interrupted":
        this.markInterrupted();
        break;
      case "error":
        this.set({
          error: m.message,
          state: "idle",
          messages: this.snap.messages.filter((msg) => !(msg.role === "assistant" && !msg.text)),
        });
        break;
    }
  }

  private markInterrupted() {
    const last = this.snap.messages[this.snap.messages.length - 1];
    // Cut off mid-sentence, or before the first word (which would otherwise show "…" forever).
    if (last?.role === "assistant" && (this.snap.state === "speaking" || !last.text) && !last.interrupted) {
      this.set({
        messages: this.snap.messages.map((msg) => (msg === last ? { ...msg, interrupted: true } : msg)),
      });
    }
  }

  private updateMetrics(turnId: string, patch: Partial<TurnMetrics>) {
    const existing = this.snap.metrics.find((x) => x.turnId === turnId);
    const metrics = existing
      ? this.snap.metrics.map((x) => (x.turnId === turnId ? { ...x, ...patch } : x))
      : [...this.snap.metrics, { turnId, server: {}, ...patch }].slice(-50);
    this.set({ metrics });
  }
}
