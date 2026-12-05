// Drawing on the live stage. Over video we use white, plus one bright blue for
// whatever is live (a recognized gesture, the pen). Labels are paper and ink.

// MediaPipe's 21-joint hand skeleton (same as HandLandmarker.HAND_CONNECTIONS).
export const CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [0, 17], [17, 18], [18, 19], [19, 20],
];
const TIPS = new Set([4, 8, 12, 16, 20]);

/** Reads the CSS color tokens so canvas drawings match the page (and its dark mode). */
export function readPalette() {
  const s = getComputedStyle(document.documentElement);
  const v = (n) => s.getPropertyValue(n).trim();
  return { paper: v("--paper"), paper2: v("--paper-2"), ink: v("--ink"), graphite: v("--graphite"),
    rule: v("--rule"), blue: v("--blue"), rec: v("--rec"), live: v("--stage-accent") };
}

export function drawHand(ctx, px, { color = "rgba(255,255,255,0.9)", width = 3 } = {}) {
  ctx.save();
  ctx.lineCap = "round";
  ctx.shadowColor = "rgba(0,0,0,0.35)";
  ctx.shadowBlur = 6;
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.beginPath();
  for (const [a, b] of CONNECTIONS) { ctx.moveTo(px[a][0], px[a][1]); ctx.lineTo(px[b][0], px[b][1]); }
  ctx.stroke();
  ctx.fillStyle = "#fff";
  for (let i = 0; i < px.length; i++) {
    ctx.beginPath();
    ctx.arc(px[i][0], px[i][1], TIPS.has(i) ? width + 1.6 : width - 0.2, 0, 2 * Math.PI);
    ctx.fill();
  }
  ctx.restore();
}

/** Progress ring for hold-to-confirm gestures. */
export function ring(ctx, x, y, r, frac, color, width = 5) {
  ctx.save();
  ctx.lineWidth = width;
  ctx.lineCap = "round";
  ctx.strokeStyle = "rgba(255,255,255,0.25)";
  ctx.beginPath(); ctx.arc(x, y, r, 0, 2 * Math.PI); ctx.stroke();
  ctx.strokeStyle = color;
  ctx.beginPath(); ctx.arc(x, y, r, -Math.PI / 2, -Math.PI / 2 + 2 * Math.PI * Math.min(1, Math.max(0, frac))); ctx.stroke();
  ctx.restore();
}

/** A paper label with serif ink text, centered at (x, y): how fivean "speaks" on the stage. */
export function label(ctx, text, x, y, { size = 30, live = false, liveColor = "#5b78ff", progress = null } = {}) {
  ctx.save();
  ctx.font = `500 ${size}px Newsreader, Georgia, serif`;
  const w = ctx.measureText(text).width + size * 1.0;
  const h = size * 1.55;
  ctx.shadowColor = "rgba(0,0,0,0.25)";
  ctx.shadowBlur = 14;
  ctx.fillStyle = "rgba(243,239,231,0.95)";
  roundRect(ctx, x - w / 2, y - h / 2, w, h, h / 2);
  ctx.fill();
  ctx.shadowBlur = 0;
  if (live || progress !== null) { // blue underline: confident (full) or filling while a letter is held
    const frac = progress === null ? 1 : Math.max(0, Math.min(1, progress));
    ctx.fillStyle = "rgba(29,26,22,0.12)";
    if (progress !== null) ctx.fillRect(x - w / 2 + h / 2, y + h / 2 - 5, w - h, 2.5);
    ctx.fillStyle = liveColor;
    ctx.fillRect(x - w / 2 + h / 2, y + h / 2 - 5, (w - h) * frac, 2.5);
  }
  ctx.fillStyle = "#1d1a16";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(text, x, y + size * 0.04);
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

/** Ink strokes: white halo for contrast over video, blue ink core. */
export function drawStrokes(ctx, strokes, ink) {
  ctx.save();
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  for (const [w, color] of [[13, "rgba(255,255,255,0.92)"], [6, ink]]) {
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = w;
    for (const s of strokes) {
      if (!s.length) continue;
      ctx.beginPath();
      if (s.length === 1) { ctx.arc(s[0][0], s[0][1], w / 2, 0, 2 * Math.PI); ctx.fill(); continue; }
      ctx.moveTo(s[0][0], s[0][1]);
      for (let i = 1; i < s.length - 1; i++) { // smooth with midpoints
        const mx = (s[i][0] + s[i + 1][0]) / 2, my = (s[i][1] + s[i + 1][1]) / 2;
        ctx.quadraticCurveTo(s[i][0], s[i][1], mx, my);
      }
      ctx.lineTo(s[s.length - 1][0], s[s.length - 1][1]);
      ctx.stroke();
    }
  }
  ctx.restore();
}

/** Training curve: loss in ink, accuracy in blue. Crisp on high-DPI screens. */
export function lossChart(canvas, history, pal) {
  const dpr = window.devicePixelRatio || 1;
  const W = canvas.clientWidth || 300, H = canvas.clientHeight || 84;
  if (canvas.width !== W * dpr) { canvas.width = W * dpr; canvas.height = H * dpr; }
  const g = canvas.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, W, H);
  g.strokeStyle = pal.rule;
  g.lineWidth = 1;
  g.beginPath(); g.moveTo(0, H - 0.5); g.lineTo(W, H - 0.5); g.stroke();
  if (history.length < 2) return;
  const top = Math.max(...history.map((h) => h.loss), 1e-3);
  const plot = (key, scale, color) => {
    g.strokeStyle = color; g.lineWidth = 2; g.lineJoin = "round"; g.beginPath();
    history.forEach((h, i) => {
      const x = 2 + (i / (history.length - 1)) * (W - 4);
      const y = H - 4 - (h[key] / scale) * (H - 10);
      i ? g.lineTo(x, y) : g.moveTo(x, y);
    });
    g.stroke();
  };
  plot("loss", top, pal.ink);
  plot("acc", 1, pal.blue);
}

/** Map 0..1 to a paper -> blue -> ink ramp, for feature-map pictures. */
export function ramp(pal) {
  const hex = (h) => { const n = parseInt(h.replace("#", ""), 16); return [(n >> 16) & 255, (n >> 8) & 255, n & 255]; };
  const [a, b, c] = [hex(pal.paper2), hex(pal.blue), hex(pal.ink)];
  return (v) => {
    v = Math.max(0, Math.min(1, v));
    const [p, q, t] = v < 0.6 ? [a, b, v / 0.6] : [b, c, (v - 0.6) / 0.4];
    return [p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t, p[2] + (q[2] - p[2]) * t];
  };
}
