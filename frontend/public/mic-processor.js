// AudioWorklet: runs on the audio rendering thread.
// Converts mic input (the AudioContext runs at 16 kHz) into 20 ms Int16 PCM
// frames and computes each frame's RMS level for voice activity detection.
const FRAME = 320; // 20 ms @ 16 kHz

class MicProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.buf = new Float32Array(FRAME);
    this.n = 0;
  }

  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (!ch) return true;
    for (let i = 0; i < ch.length; i++) {
      this.buf[this.n++] = ch[i];
      if (this.n === FRAME) {
        let sum = 0;
        const pcm = new Int16Array(FRAME);
        for (let j = 0; j < FRAME; j++) {
          const s = Math.max(-1, Math.min(1, this.buf[j]));
          sum += s * s;
          pcm[j] = s < 0 ? s * 0x8000 : s * 0x7fff;
        }
        this.port.postMessage({ rms: Math.sqrt(sum / FRAME), pcm: pcm.buffer }, [pcm.buffer]);
        this.n = 0;
      }
    }
    return true;
  }
}

registerProcessor("mic-processor", MicProcessor);
