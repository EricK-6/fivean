// The Air Draw CNN, trained in PyTorch (train/train_sketch.py) and exported by
// tools/export_web.py with BatchNorm folded into the convolutions.

export class SketchNet {
  constructor(tf, meta, weights) {
    this.tf = tf;
    this.classes = meta.classes;
    this.valAcc = meta.val_acc;
    this.nTrain = meta.n_train;
    this.meta = meta;
    this.w = {};
    let n = 0;
    for (const t of meta.tensors) {
      const size = t.shape.reduce((a, b) => a * b, 1);
      this.w[t.name] = tf.tensor(weights.subarray(t.offset, t.offset + size), t.shape);
      n += size;
    }
    this.nParams = n;
  }

  static async load(tf, base) {
    const meta = await (await fetch(`${base}/sketch_cnn.json`)).json();
    const buf = await (await fetch(`${base}/sketch_cnn.bin`)).arrayBuffer();
    return new SketchNet(tf, meta, new Float32Array(buf));
  }

  /** input: Float32Array(784) in [0,1], white ink on black. */
  predict(input, withMaps = false) {
    const tf = this.tf;
    const W = this.w;
    const out = tf.tidy(() => {
      const conv = (x, n) => tf.relu(tf.add(tf.conv2d(x, W[`${n}_w`], 1, "same"), W[`${n}_b`]));
      const x = tf.tensor4d(input, [1, 28, 28, 1]);
      const m1 = conv(conv(x, "b1c1"), "b1c2");
      let h = tf.maxPool(m1, 2, 2, "valid");
      h = conv(conv(h, "b2c1"), "b2c2");
      h = tf.maxPool(h, 2, 2, "valid");
      h = conv(conv(h, "b3c1"), "b3c2");
      const logits = tf.add(tf.matMul(tf.mean(h, [1, 2]), W.fc_w), W.fc_b);
      return withMaps ? [logits, tf.slice(m1, [0, 0, 0, 0], [1, 28, 28, 8])] : [logits];
    });
    const logits = out[0].dataSync();
    const maps = withMaps ? out[1].dataSync() : null;
    out.forEach((t) => t.dispose());
    const mx = Math.max(...logits);
    const e = Array.from(logits, (v) => Math.exp(v - mx));
    const s = e.reduce((a, b) => a + b, 0);
    return { logits: Array.from(logits), probs: e.map((v) => v / s), maps };
  }
}

/** Render strokes like Quick, Draw! bitmaps: centered, scaled to fit, white on black. */
export function rasterize(strokes, big, small) {
  const pts = strokes.flat();
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const [x, y] of pts) {
    x0 = Math.min(x0, x); y0 = Math.min(y0, y); x1 = Math.max(x1, x); y1 = Math.max(y1, y);
  }
  const span = Math.max(x1 - x0, y1 - y0, 1);
  const S = 256, box = 228, k = box / span;
  const ox = (S - (x1 - x0) * k) / 2, oy = (S - (y1 - y0) * k) / 2;
  const g = big.getContext("2d");
  g.fillStyle = "#000";
  g.fillRect(0, 0, S, S);
  g.strokeStyle = "#fff";
  g.fillStyle = "#fff";
  g.lineWidth = 14;
  g.lineCap = "round";
  g.lineJoin = "round";
  for (const s of strokes) {
    if (!s.length) continue;
    const P = s.map(([x, y]) => [(x - x0) * k + ox, (y - y0) * k + oy]);
    if (P.length === 1) {
      g.beginPath(); g.arc(P[0][0], P[0][1], 7, 0, 2 * Math.PI); g.fill();
      continue;
    }
    g.beginPath();
    g.moveTo(P[0][0], P[0][1]);
    for (const [x, y] of P.slice(1)) g.lineTo(x, y);
    g.stroke();
  }
  const sg = small.getContext("2d", { willReadFrequently: true });
  sg.imageSmoothingEnabled = true;
  sg.imageSmoothingQuality = "high";
  sg.clearRect(0, 0, 28, 28);
  sg.drawImage(big, 0, 0, 28, 28);
  const px = sg.getImageData(0, 0, 28, 28).data;
  const input = new Float32Array(784);
  for (let i = 0; i < 784; i++) input[i] = px[i * 4] / 255;
  return input;
}
