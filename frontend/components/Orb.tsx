"use client";

import { useEffect, useRef } from "react";
import type { AssistantState } from "@/lib/voice-client";

const PALETTE: Record<AssistantState, [number, number, number]> = {
  idle: [99, 102, 241], // indigo
  listening: [34, 211, 238], // cyan
  thinking: [168, 85, 247], // violet
  speaking: [56, 189, 248], // sky
};

/** Audio-reactive orb drawn on a canvas at 60 fps; reads levels without React re-renders. */
export function Orb({
  state,
  getLevel,
}: {
  state: AssistantState;
  getLevel: () => number;
}) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const stateRef = useRef(state);
  stateRef.current = state;

  useEffect(() => {
    const el = canvas.current!;
    const ctx = el.getContext("2d")!;
    let raf = 0;
    let level = 0;
    let color = [...PALETTE.idle];
    const dpr = Math.min(window.devicePixelRatio || 1, 2);

    const draw = (t: number) => {
      const size = el.clientWidth;
      if (el.width !== size * dpr) {
        el.width = el.height = size * dpr;
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, size, size);

      const s = stateRef.current;
      const target = PALETTE[s];
      color = color.map((c, i) => c + (target[i] - c) * 0.08);
      level += (Math.min(getLevel() * 6, 1) - level) * 0.25;
      const [r, g, b] = color.map(Math.round);
      const cx = size / 2;
      const base = size * 0.26;
      const time = t / 1000;

      // outer glow
      const glow = ctx.createRadialGradient(cx, cx, base * 0.5, cx, cx, size * 0.5);
      glow.addColorStop(0, `rgba(${r},${g},${b},${0.35 + level * 0.4})`);
      glow.addColorStop(1, "rgba(0,0,0,0)");
      ctx.fillStyle = glow;
      ctx.fillRect(0, 0, size, size);

      // thinking: orbiting arc
      if (s === "thinking") {
        ctx.strokeStyle = `rgba(${r},${g},${b},0.9)`;
        ctx.lineWidth = 3;
        ctx.lineCap = "round";
        ctx.beginPath();
        ctx.arc(cx, cx, base * 1.35, time * 4, time * 4 + Math.PI * 0.6);
        ctx.stroke();
      }

      // deforming blob: 3 layered rings
      for (let layer = 0; layer < 3; layer++) {
        const pts = 96;
        const amp = base * (0.04 + level * 0.28) * (1 - layer * 0.25);
        const breathe = s === "idle" ? Math.sin(time * 1.6) * base * 0.03 : 0;
        ctx.beginPath();
        for (let i = 0; i <= pts; i++) {
          const a = (i / pts) * Math.PI * 2;
          const n =
            Math.sin(a * 3 + time * (2 + layer)) * 0.5 +
            Math.sin(a * 5 - time * (3 - layer)) * 0.3 +
            Math.sin(a * 7 + time * 5) * 0.2;
          const rad = base * (1 - layer * 0.12) + breathe + n * amp;
          const x = cx + Math.cos(a) * rad;
          const y = cx + Math.sin(a) * rad;
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.closePath();
        const fill = ctx.createRadialGradient(cx - base * 0.3, cx - base * 0.3, 0, cx, cx, base * 1.3);
        fill.addColorStop(0, `rgba(255,255,255,${0.5 - layer * 0.15})`);
        fill.addColorStop(0.35, `rgba(${r},${g},${b},${0.75 - layer * 0.2})`);
        fill.addColorStop(1, `rgba(${r * 0.3},${g * 0.3},${b * 0.5},${0.4 - layer * 0.1})`);
        ctx.fillStyle = fill;
        ctx.fill();
      }
      raf = requestAnimationFrame(draw);
    };
    raf = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(raf);
  }, [getLevel]);

  return <canvas ref={canvas} className="aspect-square w-full max-w-[420px]" aria-label={`Assistant ${state}`} />;
}
