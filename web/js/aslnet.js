// The ASL letter network (Sign Alphabet), trained in PyTorch on the ASLNow! webcam dataset (MIT)
// (train/train_asl.py) and exported by tools/export_web.py with BatchNorm folded in.
// 63 → 256 → 256 → 64 → 26, GELU. Plain JavaScript: about 100k multiply-adds per frame.

// erf with |error| < 1.5e-7 (Abramowitz & Stegun 7.1.26), for PyTorch's exact GELU.
function erf(x) {
  const s = x < 0 ? -1 : 1;
  x = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * x);
  const y = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
  return s * y;
}
const gelu = (x) => 0.5 * x * (1 + erf(x / Math.SQRT2));

function dense(x, W, b, act) {
  const nIn = x.length, nOut = b.length;
  const out = Float32Array.from(b);
  for (let i = 0; i < nIn; i++) {
    const xi = x[i];
    if (xi === 0) continue;
    const row = i * nOut;
    for (let j = 0; j < nOut; j++) out[j] += xi * W[row + j];
  }
  if (act) for (let j = 0; j < nOut; j++) out[j] = act(out[j]);
  return out;
}

export class AslNet {
  constructor(meta, weights) {
    this.classes = meta.classes;
    this.valAcc = meta.val_acc;
    this.nSamples = meta.n_samples;
    this.glyphs = meta.glyphs;
    this.meta = meta;
    this.w = {};
    for (const t of meta.tensors) {
      const size = t.shape.reduce((a, c) => a * c, 1);
      this.w[t.name] = weights.subarray(t.offset, t.offset + size);
    }
    this.nParams = Object.values(this.w).reduce((s, a) => s + a.length, 0);
  }

  static async load(base) {
    const meta = await (await fetch(`${base}/asl_mlp.json`)).json();
    const buf = await (await fetch(`${base}/asl_mlp.bin`)).arrayBuffer();
    return new AslNet(meta, new Float32Array(buf));
  }

  /** feat: Float32Array(63) pose features -> 26 letter probabilities */
  predict(feat) {
    const w = this.w;
    let h = dense(feat, w.l1_w, w.l1_b, gelu);
    h = dense(h, w.l2_w, w.l2_b, gelu);
    h = dense(h, w.l3_w, w.l3_b, gelu);
    const z = dense(h, w.head_w, w.head_b, null);
    let mx = -Infinity;
    for (const v of z) mx = Math.max(mx, v);
    let s = 0;
    for (let j = 0; j < z.length; j++) s += (z[j] = Math.exp(z[j] - mx));
    for (let j = 0; j < z.length; j++) z[j] /= s;
    return z;
  }
}
