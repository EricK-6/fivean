// Canvas drawing helpers for the stage overlay.
import { CONNECTIONS } from "./tracker.js";

export const C = {
  accent: "#3ca9ff", good: "#5adc78", warn: "#ffb43c", bad: "#f05a5a", purple: "#aa78e6",
  white: "#f5f5f5", muted: "#a0a5aa",
};
export const CLASS_COLORS = ["#3ca9ff", "#5adc78", "#ffb43c", "#aa78e6", "#f05a5a", "#50dcdc", "#ff82b4", "#c8dc50"];
const FINGER_COLORS = ["#ffc85a", "#3ca9ff", "#5adc78", "#aa78e6", "#50dcdc"];

function fingerOf(a, b) {
  const ranges = [[1, 4], [5, 8], [9, 12], [13, 16], [17, 20]];
  for (let f = 0; f < 5; f++) {
    const [lo, hi] = ranges[f];
    if ((a >= lo && a <= hi && b >= lo && b <= hi) || (f === 0 && a === 0 && b === 1)) return f;
  }
  return -1;
}

/** Glowing skeleton; color=null colors each finger. */
export function drawHand(ctx, px, color = null, { width = 4, glow = true, joints = true } = {}) {
  const cols = CONNECTIONS.map(([a, b]) => color ?? (fingerOf(a, b) >= 0 ? FINGER_COLORS[fingerOf(a, b)] : "#c8c8c8"));
  ctx.save();
  ctx.lineCap = "round";
  if (glow) {
    ctx.globalAlpha = 0.25;
    ctx.lineWidth = width * 5;
    CONNECTIONS.forEach(([a, b], i) => line(ctx, px[a], px[b], cols[i]));
    ctx.globalAlpha = 1;
  }
  ctx.lineWidth = width;
  CONNECTIONS.forEach(([a, b], i) => line(ctx, px[a], px[b], cols[i]));
  if (joints) {
    ctx.fillStyle = "#fff";
    px.forEach(([x, y], i) => {
      ctx.beginPath();
      ctx.arc(x, y, [4, 8, 12, 16, 20].includes(i) ? width + 2.5 : width + 0.5, 0, 2 * Math.PI);
      ctx.fill();
    });
  }
  ctx.restore();
}

function line(ctx, p, q, color) {
  ctx.strokeStyle = color;
  ctx.beginPath();
  ctx.moveTo(p[0], p[1]);
  ctx.lineTo(q[0], q[1]);
  ctx.stroke();
}

export function ring(ctx, x, y, r, frac, color, width = 7) {
  ctx.save();
  ctx.lineWidth = width;
  ctx.strokeStyle = "rgba(255,255,255,0.18)";
  ctx.beginPath(); ctx.arc(x, y, r, 0, 2 * Math.PI); ctx.stroke();
  if (frac > 0) {
    ctx.strokeStyle = color;
    ctx.lineCap = "round";
    ctx.beginPath(); ctx.arc(x, y, r, -Math.PI / 2, -Math.PI / 2 + 2 * Math.PI * Math.min(1, frac)); ctx.stroke();
  }
  ctx.restore();
}

/** Rounded label "pill" with text, centered at (x, y). */
export function pill(ctx, text, x, y, { size = 34, color = C.white, bg = "rgba(20,22,26,0.82)" } = {}) {
  ctx.save();
  ctx.font = `700 ${size}px system-ui, -apple-system, "Segoe UI", sans-serif`;
  const w = ctx.measureText(text).width + size * 1.1, h = size * 1.6;
  ctx.fillStyle = bg;
  roundRect(ctx, x - w / 2, y - h / 2, w, h, h / 2);
  ctx.fill();
  ctx.fillStyle = color;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(text, x, y + 1);
  ctx.restore();
}

export function roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

export class Confetti {
  constructor() { this.p = []; }
  burst(x, y, n = 140) {
    for (let i = 0; i < n; i++) {
      const a = Math.random() * 2 * Math.PI, s = 250 + Math.random() * 650;
      this.p.push({ x, y, vx: Math.cos(a) * s, vy: Math.sin(a) * s - 380, life: 1 + Math.random() * 0.7,
        c: CLASS_COLORS[i % CLASS_COLORS.length], r: 4 + Math.random() * 6 });
    }
  }
  draw(ctx, dt) {
    this.p = this.p.filter((q) => (q.life -= dt) > 0);
    for (const q of this.p) {
      q.x += q.vx * dt; q.y += q.vy * dt; q.vy += 950 * dt; q.vx *= 0.985;
      ctx.fillStyle = q.c;
      ctx.beginPath(); ctx.arc(q.x, q.y, q.r * Math.min(1, q.life * 2), 0, 2 * Math.PI); ctx.fill();
    }
  }
}

/** Line chart of training loss (blue) and accuracy (green). */
export function lossChart(canvas, history) {
  const g = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  g.clearRect(0, 0, W, H);
  g.strokeStyle = "rgba(255,255,255,0.12)";
  g.strokeRect(0.5, 0.5, W - 1, H - 1);
  if (history.length < 2) return;
  const top = Math.max(...history.map((h) => h.loss), 1e-3);
  const plot = (key, scale, color) => {
    g.strokeStyle = color; g.lineWidth = 2.5; g.beginPath();
    history.forEach((h, i) => {
      const x = 6 + (i / (history.length - 1)) * (W - 12);
      const y = H - 6 - (h[key] / scale) * (H - 12);
      i ? g.lineTo(x, y) : g.moveTo(x, y);
    });
    g.stroke();
  };
  plot("loss", top, C.accent);
  plot("acc", 1, C.good);
}
