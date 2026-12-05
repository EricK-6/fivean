// Teach It Live: a small neural network trained from scratch, in the browser,
// on the gestures the user records. Plain JavaScript (no GPU needed), so training
// takes about a second on any laptop.
//
// Input: the last T=12 frames of hand-pose features, subsampled to 6 frames,
// plus the overall motion (last - first) so moving gestures are distinguishable.
// Network: MLP 441 -> 128 -> 64 -> n, ReLU, softmax, Adam.
import { FEAT, augmentSeq, seeded } from "./features.js";

export const T = 12;
const FRAMES = [0, 2, 4, 6, 8, 11];
export const IN = FRAMES.length * FEAT + FEAT;
export const HIDDEN = [128, 64];

/** (T*63) window -> network input (441) written into out at offset o */
export function windowInput(win, out = new Float32Array(IN), o = 0) {
  FRAMES.forEach((t, k) => {
    for (let j = 0; j < FEAT; j++) out[o + k * FEAT + j] = win[t * FEAT + j];
  });
  const m = o + FRAMES.length * FEAT;
  for (let j = 0; j < FEAT; j++) out[m + j] = (win[(T - 1) * FEAT + j] - win[j]) * 2.5;
  return out;
}

/** classes: [{segments: [Float32Array(n*63)]}] -> sliding windows */
export function makeWindows(classes) {
  const X = [], y = [];
  classes.forEach((c, ci) => {
    for (let s of c.segments) {
      let n = s.length / FEAT;
      if (n < T) { // pad short segments by repeating the first frame
        const p = new Float32Array(T * FEAT);
        const pad = T - n;
        for (let t = 0; t < T; t++) {
          const f = Math.max(0, t - pad);
          p.set(s.subarray(f * FEAT, (f + 1) * FEAT), t * FEAT);
        }
        s = p; n = T;
      }
      for (let k = 0; k + T <= n; k++) {
        X.push(s.slice(k * FEAT, (k + T) * FEAT));
        y.push(ci);
      }
    }
  });
  return { X, y };
}

// ---------------------------------------------------------------- the network
export class MLP {
  constructor(sizes, rand = Math.random) {
    this.sizes = sizes;
    this.W = []; this.b = [];
    for (let l = 0; l < sizes.length - 1; l++) {
      const [a, z] = [sizes[l], sizes[l + 1]];
      const std = Math.sqrt(2 / a); // He init
      const w = new Float32Array(a * z);
      for (let i = 0; i < w.length; i++) w[i] = std * gauss(rand);
      this.W.push(w);
      this.b.push(new Float32Array(z));
    }
    this.params = [...this.W, ...this.b];
    this.m = this.params.map((p) => new Float32Array(p.length));
    this.v = this.params.map((p) => new Float32Array(p.length));
    this.step = 0;
  }

  countParams() { return this.params.reduce((s, p) => s + p.length, 0); }

  /** X: Float32Array(B*in). Returns activations per layer (last = softmax probs). */
  forward(X, B) {
    const acts = [X];
    let h = X;
    for (let l = 0; l < this.W.length; l++) {
      const [a, z] = [this.sizes[l], this.sizes[l + 1]];
      const W = this.W[l], b = this.b[l];
      const out = new Float32Array(B * z);
      for (let r = 0; r < B; r++) {
        const o = r * z;
        out.set(b, o);
        for (let i = 0; i < a; i++) {
          const x = h[r * a + i];
          if (x === 0) continue;
          const wi = i * z;
          for (let j = 0; j < z; j++) out[o + j] += x * W[wi + j];
        }
      }
      const last = l === this.W.length - 1;
      for (let r = 0; r < B; r++) {
        if (last) { // softmax
          let mx = -Infinity;
          for (let j = 0; j < z; j++) mx = Math.max(mx, out[r * z + j]);
          let s = 0;
          for (let j = 0; j < z; j++) s += (out[r * z + j] = Math.exp(out[r * z + j] - mx));
          for (let j = 0; j < z; j++) out[r * z + j] /= s;
        } else {
          for (let j = 0; j < z; j++) if (out[r * z + j] < 0) out[r * z + j] = 0; // ReLU
        }
      }
      acts.push(out);
      h = out;
    }
    return acts;
  }

  /** Cross-entropy gradients for one batch. Y: int labels. Returns {loss, grads}. */
  gradients(X, Y, B) {
    const acts = this.forward(X, B);
    const L = this.W.length;
    const n = this.sizes[L];
    const P = acts[L];
    let loss = 0;
    let d = new Float32Array(B * n);
    for (let r = 0; r < B; r++) {
      loss -= Math.log(Math.max(P[r * n + Y[r]], 1e-9));
      for (let j = 0; j < n; j++) d[r * n + j] = (P[r * n + j] - (j === Y[r] ? 1 : 0)) / B;
    }
    const gW = [], gb = [];
    for (let l = L - 1; l >= 0; l--) {
      const [a, z] = [this.sizes[l], this.sizes[l + 1]];
      const h = acts[l], W = this.W[l];
      const dW = new Float32Array(a * z), db = new Float32Array(z);
      for (let r = 0; r < B; r++) {
        for (let j = 0; j < z; j++) db[j] += d[r * z + j];
        for (let i = 0; i < a; i++) {
          const x = h[r * a + i];
          if (x === 0) continue;
          const wi = i * z;
          for (let j = 0; j < z; j++) dW[wi + j] += x * d[r * z + j];
        }
      }
      gW[l] = dW; gb[l] = db;
      if (l > 0) { // backprop through W and the previous ReLU
        const dh = new Float32Array(B * a);
        for (let r = 0; r < B; r++) {
          for (let i = 0; i < a; i++) {
            if (h[r * a + i] <= 0) continue;
            let s = 0;
            const wi = i * z;
            for (let j = 0; j < z; j++) s += W[wi + j] * d[r * z + j];
            dh[r * a + i] = s;
          }
        }
        d = dh;
      }
    }
    return { loss: loss / B, grads: [...gW, ...gb], probs: P };
  }

  adam(grads, lr = 3e-3, wd = 1e-4, b1 = 0.9, b2 = 0.999, eps = 1e-8) {
    this.step++;
    const c1 = 1 - b1 ** this.step, c2 = 1 - b2 ** this.step;
    this.params.forEach((p, k) => {
      const g = grads[k], m = this.m[k], v = this.v[k];
      const decay = k < this.W.length ? wd : 0;
      for (let i = 0; i < p.length; i++) {
        const gi = g[i] + decay * p[i];
        m[i] = b1 * m[i] + (1 - b1) * gi;
        v[i] = b2 * v[i] + (1 - b2) * gi * gi;
        p[i] -= (lr * (m[i] / c1)) / (Math.sqrt(v[i] / c2) + eps);
      }
    });
  }
}

function gauss(rand) {
  const u = Math.max(rand(), 1e-9);
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rand());
}

// ---------------------------------------------------------------- training
/** Class-balanced training with fresh augmentation every epoch.
 *  onEpoch(epoch, epochs, loss, acc) is awaited so the UI can repaint. */
export async function trainGestures(classes, { epochs = 30, batch = 32, onEpoch, seed = 0 } = {}) {
  const { X, y } = makeWindows(classes);
  const n = classes.length;
  const rand = seeded(seed + 1);
  const byClass = Array.from({ length: n }, () => []);
  y.forEach((c, i) => byClass[c].push(i));
  const per = Math.max(...byClass.map((a) => a.length));
  const idx = [];
  for (const a of byClass) for (let k = 0; k < per; k++) idx.push(a[k % a.length]);

  const net = new MLP([IN, ...HIDDEN, n], rand);
  let loss = 0, acc = 0;
  for (let ep = 0; ep < epochs; ep++) {
    for (let i = idx.length - 1; i > 0; i--) { // shuffle
      const j = Math.floor(rand() * (i + 1));
      [idx[i], idx[j]] = [idx[j], idx[i]];
    }
    let lsum = 0, correct = 0;
    for (let s = 0; s < idx.length; s += batch) {
      const rows = idx.slice(s, s + batch), B = rows.length;
      const xb = new Float32Array(B * IN), yb = new Int32Array(B);
      rows.forEach((i, r) => { windowInput(augmentSeq(X[i], T, rand), xb, r * IN); yb[r] = y[i]; });
      const g = net.gradients(xb, yb, B);
      net.adam(g.grads, 3e-3 * (1 - 0.8 * ep / epochs)); // gentle linear decay
      lsum += g.loss * B;
      for (let r = 0; r < B; r++) {
        let best = 0;
        for (let j = 1; j < n; j++) if (g.probs[r * n + j] > g.probs[r * n + best]) best = j;
        if (best === yb[r]) correct++;
      }
    }
    loss = lsum / idx.length;
    acc = correct / idx.length;
    if (onEpoch) await onEpoch(ep + 1, epochs, loss, acc);
  }
  return { model: net, loss, acc, windows: X.length };
}

/** buf: array of T Float32Array(63) -> class probabilities */
export function predictGesture(net, buf) {
  const win = new Float32Array(T * FEAT);
  buf.forEach((f, t) => win.set(f, t * FEAT));
  const acts = net.forward(windowInput(win), 1);
  return Array.from(acts[acts.length - 1]);
}
