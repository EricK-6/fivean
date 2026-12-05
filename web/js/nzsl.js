// New Zealand Sign Language fingerspelling (beta).
//
// NZSL uses the two-handed British manual alphabet (NZSL Online, nzsl.nz/alphabet).
// Vowels are made by pointing at the fingertips of the open non-dominant hand:
// thumb A, index E, middle I, ring O, little finger U. That geometry is checked directly.
// The other letters vary in how people form them, so each person teaches fivean
// their own versions (see LetterMemory); pairFeatures describes both hands for that.
import { FEAT } from "./features.js";

export const NZSL_DIM = FEAT * 2;
export const VOWEL_TIPS = [4, 8, 12, 16, 20];
const VOWELS = "AEIOU";
const TOUCH = 0.32;   // pointing fingertip within this many palm-lengths of a fingertip
const MARGIN = 0.6;   // ...and clearly nearer that fingertip than any other

const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const palmLength = (h) => dist(h.lm[0], h.lm[9]) + 1e-6;

/** Hands ordered by screen position: the one on the right of the (mirrored) picture first. */
export function orderHands(hands) {
  return [...hands].sort((a, b) => b.lm[0][0] - a.lm[0][0]);
}

/** Both hands, relative to the first hand's wrist and palm size: shape and arrangement together.
 *  With one hand, its own pose features fill the first half and the rest stays zero. */
export function pairFeatures(hands) {
  const out = new Float32Array(NZSL_DIM);
  if (!hands.length) return null;
  if (hands.length === 1) { out.set(hands[0].feat, 0); return out; }
  const [a, b] = orderHands(hands);
  const o = a.lm[0], s = palmLength(a);
  [a, b].forEach((h, k) => h.lm.forEach((p, i) => {
    out[k * FEAT + i * 3] = (p[0] - o[0]) / s;
    out[k * FEAT + i * 3 + 1] = (p[1] - o[1]) / s;
    out[k * FEAT + i * 3 + 2] = (p[2] - o[2]) / s;
  }));
  return out;
}

/** Is one hand's index finger touching a fingertip of the other, open hand? */
export function detectVowel(hands) {
  if (hands.length < 2) return null;
  let best = null;
  for (const [pointer, base] of [[hands[0], hands[1]], [hands[1], hands[0]]]) {
    if (!pointer.extended[1]) continue;                          // pointing with the index finger
    if (base.extended.filter(Boolean).length < 3) continue;      // the other hand shows its fingers
    const palm = palmLength(base);
    const d = VOWEL_TIPS.map((t) => dist(pointer.lm[8], base.lm[t]) / palm);
    const order = [...d.keys()].sort((i, j) => d[i] - d[j]);
    const [first, second] = [d[order[0]], d[order[1]]];
    if (first > TOUCH || first > second * MARGIN) continue;
    if (!best || first < best.d) {
      best = { letter: VOWELS[order[0]], d: first, tip: VOWEL_TIPS[order[0]], pointer, base,
        conf: 0.6 + 0.4 * (1 - first / TOUCH) };
    }
  }
  return best;
}
