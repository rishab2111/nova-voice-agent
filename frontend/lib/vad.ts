/**
 * Adaptive energy-based voice activity detector.
 *
 * Tracks the room's noise floor and fires `start` after a short run of loud
 * frames and `end` after `endSilenceMs` of quiet. While the assistant is
 * talking the threshold is raised so its own voice (leaking past echo
 * cancellation) doesn't trigger a false barge-in.
 *
 * Mid-utterance it also reports `pause` (a short quiet gap, long before the
 * endpoint) and `resume` (speech came back). The server uses a pause to start
 * transcribing and answering speculatively while the endpoint wait runs.
 */
export type VadEvent = "start" | "pause" | "resume" | "end" | null;

export interface VadOptions {
  frameMs: number;
  startFrames: number; // consecutive loud frames to start speech
  bargeInStartFrames: number; // stricter while assistant speaks
  endSilenceMs: number; // quiet time that ends the utterance
  pauseMs: number; // quiet time that signals a likely end (speculation trigger)
  minThreshold: number;
  noiseMultiplier: number;
  bargeInMultiplier: number;
}

export const DEFAULT_VAD: VadOptions = {
  frameMs: 20,
  startFrames: 3,
  bargeInStartFrames: 8,
  endSilenceMs: 550,
  pauseMs: 200,
  minThreshold: 0.012,
  noiseMultiplier: 3,
  bargeInMultiplier: 2.5,
};

export class Vad {
  private noise = 0.005;
  private loud = 0;
  private quietMs = 0;
  private paused = false;
  speaking = false;

  constructor(private o: VadOptions = DEFAULT_VAD) {}

  threshold(assistantSpeaking: boolean): number {
    const t = Math.max(this.o.minThreshold, this.noise * this.o.noiseMultiplier);
    return assistantSpeaking ? t * this.o.bargeInMultiplier : t;
  }

  push(rms: number, assistantSpeaking: boolean): VadEvent {
    const th = this.threshold(assistantSpeaking);
    if (!this.speaking) {
      // Noise floor: fall fast, rise slowly, only learn while nobody is talking.
      this.noise = rms < this.noise ? this.noise * 0.9 + rms * 0.1 : this.noise * 0.995 + rms * 0.005;
      this.loud = rms > th ? this.loud + 1 : 0;
      const need = assistantSpeaking ? this.o.bargeInStartFrames : this.o.startFrames;
      if (this.loud >= need) {
        this.speaking = true;
        this.paused = false;
        this.quietMs = 0;
        return "start";
      }
      return null;
    }
    // Hysteresis: once speaking, a lower threshold keeps us in speech.
    this.quietMs = rms > th * 0.6 ? 0 : this.quietMs + this.o.frameMs;
    if (this.quietMs >= this.o.endSilenceMs) {
      this.speaking = false;
      this.paused = false;
      this.loud = 0;
      return "end";
    }
    if (this.paused && this.quietMs === 0) {
      this.paused = false;
      return "resume";
    }
    // Only worth speculating if the pause leaves real time before the endpoint.
    if (!this.paused && this.quietMs >= this.o.pauseMs && this.o.endSilenceMs - this.o.pauseMs >= 150) {
      this.paused = true;
      return "pause";
    }
    return null;
  }

  setEndSilence(ms: number) {
    this.o = { ...this.o, endSilenceMs: ms };
  }
}
