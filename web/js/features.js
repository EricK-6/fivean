// Hand-pose features, identical to the Python app (fivean/features.py):
// wrist at origin, scaled by palm size, left hands mirrored to look like right hands.
export const N_LM = 21;
export const FEAT = 63;

/** lm: array of 21 [x, y, z] in aspect-corrected units. Returns Float32Array(63). */
export function normalize(lm, isLeft) {
  const out = new Float32Array(FEAT);
  const sx = isLeft ? -1 : 1;
  const w = lm[0];
  const dx9 = sx * (lm[9][0] - w[0]);
  const dy9 = lm[9][1] - w[1];
  const scale = Math.hypot(dx9, dy9) + 1e-6;
  for (let i = 0; i < N_LM; i++) {
    out[i * 3] = (sx * (lm[i][0] - w[0])) / scale;
    out[i * 3 + 1] = (lm[i][1] - w[1]) / scale;
    out[i * 3 + 2] = (lm[i][2] - w[2]) / scale;
  }
  return out;
}

const dist2 = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);

/** [thumb, index, middle, ring, pinky] extended? */
export function fingerStates(lm) {
  const d = (a, b) => dist2(lm[a], lm[b]);
  const states = [d(4, 17) > d(3, 17) * 1.12 && d(4, 5) > d(3, 5) * 0.9];
  for (const [tip, pip] of [[8, 6], [12, 10], [16, 14], [20, 18]]) {
    states.push(d(tip, 0) > d(pip, 0) * 1.15);
  }
  return states;
}

/** Thumb-index tip distance relative to palm size (~0.2 = pinched). */
export function pinch(lm) {
  return dist2(lm[4], lm[8]) / (dist2(lm[9], lm[0]) + 1e-6);
}

// ---------------------------------------------------------------- augmentation
function gauss(rand) {
  const u = Math.max(rand(), 1e-9);
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rand());
}

/** Same random rotation/scale for every frame of a (T, 63) sequence, plus jitter. */
export function augmentSeq(seq, T, rand = Math.random) {
  const out = new Float32Array(seq.length);
  const th = (rand() - 0.5) * 0.5;
  const c = Math.cos(th), s = Math.sin(th);
  const k = 0.9 + rand() * 0.2;
  for (let t = 0; t < T; t++) {
    for (let i = 0; i < N_LM; i++) {
      const o = t * FEAT + i * 3;
      const x = seq[o], y = seq[o + 1];
      out[o] = (c * x - s * y) * k + 0.02 * gauss(rand);
      out[o + 1] = (s * x + c * y) * k + 0.02 * gauss(rand);
      out[o + 2] = seq[o + 2] * k + 0.02 * gauss(rand);
    }
  }
  return out;
}

/** Seeded PRNG (mulberry32) so tests are reproducible. */
export function seeded(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** One hand from MediaPipe's raw output (normalized coords of the un-mirrored camera frame). */
export function buildHand(pts, rawHandedness, W, H) {
  // MediaPipe labels handedness for mirrored input; we pass the raw camera frame, so flip it.
  const handedness = rawHandedness === "Left" ? "Right" : "Left";
  const px = pts.map((p) => [(1 - p.x) * W, p.y * H]);
  const lm = pts.map((p) => [(1 - p.x) * (W / H), p.y, (p.z || 0) * (W / H)]);
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const [x, y] of px) { x0 = Math.min(x0, x); y0 = Math.min(y0, y); x1 = Math.max(x1, x); y1 = Math.max(y1, y); }
  return {
    px, lm, handedness,
    feat: normalize(lm, handedness === "Left"),
    extended: fingerStates(lm),
    pinch: pinch(lm),
    bbox: [x0, y0, x1, y1],
    size: Math.max(x1 - x0, y1 - y0),
  };
}
