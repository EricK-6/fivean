// Fingerspelling helpers shared by ASL and NZSL: hold-to-type, personal letters, word suggestions.

export const ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ".split("");
export const HOLD = 0.65;        // seconds a letter must be held to be typed
export const MIN_CONF = 0.55;    // smoothed confidence needed to start holding
export const RELEASE = 0.3;      // seconds of a different shape before the same letter can repeat
export const SPACE_AFTER = 1.1;  // seconds without a hand before a word ends

/** Turns a stream of letter probabilities into typed letters. */
export class Speller {
  constructor() { this.reset(); }

  reset() {
    this.smooth = null;
    this.cand = null;
    this.holdT = 0;
    this.last = null;
    this.otherT = 0;
    this.released = true;
  }

  /** The hand left the frame: forget the current hold so the next letter starts fresh. */
  lost() {
    this.smooth = null;
    this.cand = null;
    this.holdT = 0;
    this.released = true;
  }

  /** probs: 26 numbers (may sum to < 1 when unsure). Returns the live state and any typed letter. */
  step(probs, dt) {
    this.smooth = this.smooth ? this.smooth.map((v, i) => 0.55 * v + 0.45 * probs[i]) : Array.from(probs);
    let top = 0;
    for (let i = 1; i < 26; i++) if (this.smooth[i] > this.smooth[top]) top = i;
    const conf = this.smooth[top];
    if (top !== this.last) {
      this.otherT += dt;
      if (this.otherT > RELEASE) this.released = true;
    } else this.otherT = 0;
    if (conf >= MIN_CONF && top === this.cand) this.holdT += dt;
    else { this.cand = conf >= MIN_CONF ? top : null; this.holdT = 0; }
    let typed = null;
    if (this.cand !== null && this.holdT >= HOLD && (this.cand !== this.last || this.released)) {
      typed = ALPHABET[this.cand];
      this.last = this.cand;
      this.released = false;
      this.otherT = 0;
      this.holdT = 0;
    }
    return { top, letter: ALPHABET[top], conf, progress: this.cand === null ? 0 : Math.min(1, this.holdT / HOLD), typed };
  }
}

/** Letters a person recorded their own way, matched by nearest examples.
 *  scale: typical distance between two repeats of the same letter by one person. */
export class LetterMemory {
  constructor(key, scale, { keep = 60, k = 3 } = {}) {
    this.key = key;
    this.scale = scale;
    this.keep = keep;
    this.k = k;
    this.data = {};
    this.load();
  }

  load() {
    try {
      const raw = JSON.parse(localStorage.getItem(this.key) || "{}");
      for (const [l, rows] of Object.entries(raw)) this.data[l] = rows.map((r) => Float32Array.from(r));
    } catch { this.data = {}; }
  }

  save() {
    try {
      const out = {};
      for (const [l, rows] of Object.entries(this.data)) out[l] = rows.map((r) => Array.from(r, (v) => Math.round(v * 1000) / 1000));
      localStorage.setItem(this.key, JSON.stringify(out));
      return true;
    } catch { return false; } // storage full or blocked
  }

  /** Store a recording: every other frame (neighbouring frames are near-duplicates), newest kept. */
  add(letter, frames) {
    const rows = frames.filter((_, i) => i % 2 === 0).map((f) => Float32Array.from(f));
    this.data[letter] = [...(this.data[letter] || []), ...rows].slice(-this.keep);
    return this.save();
  }

  forget(letter) { delete this.data[letter]; this.save(); }
  clear() { this.data = {}; this.save(); }
  count(letter) { return this.data[letter]?.length || 0; }
  letters() { return Object.keys(this.data).filter((l) => this.data[l].length).sort(); }

  /** Closeness (0..1) of vec to each recorded letter: exp(-(d / scale)^2), d = mean of k nearest. */
  match(vec) {
    const scores = new Array(26).fill(0);
    let best = -1;
    for (const [l, rows] of Object.entries(this.data)) {
      if (!rows.length || rows[0].length !== vec.length) continue;
      const ds = rows.map((r) => { let s = 0; for (let i = 0; i < r.length; i++) { const t = r[i] - vec[i]; s += t * t; } return Math.sqrt(s); });
      ds.sort((a, b) => a - b);
      const n = Math.min(this.k, ds.length);
      const d = ds.slice(0, n).reduce((a, b) => a + b, 0) / n;
      const i = ALPHABET.indexOf(l);
      scores[i] = Math.exp(-((d / this.scale) ** 2));
      if (best < 0 || scores[i] > scores[best]) best = i;
    }
    return { scores, best, closeness: best < 0 ? 0 : scores[best] };
  }
}

/** Mix the base network with personal letters: the closer a personal match, the more it decides. */
export function blend(base, personal) {
  const w = personal.closeness;
  if (!w) return base;
  const tot = personal.scores.reduce((a, b) => a + b, 0);
  return base.map((p, i) => (1 - w) * p + w * (personal.scores[i] / tot));
}

/** Personal letters on their own (NZSL consonants): unsure when nothing is close. */
export function personalOnly(personal) {
  const none = Math.exp(-((1.3) ** 2)); // the "no letter" option wins when nothing is within ~1.3 scales
  const tot = personal.scores.reduce((a, b) => a + b, 0) + none;
  return personal.scores.map((s) => s / tot);
}

export const WORDS = `hello hi hey thanks thank you yes no please sorry love like good great nice cool
name my your me we they he she it is am are was be the a an and or but to of in on at for
with from this that what who where when why how can do does did not go come see look help
want need know think hand sign language deep learning computer vision demo camera friend
family happy sad morning night day today tomorrow time food water eat drink home school
work play fun game okay ok bye goodbye welcome meet again more less big small fast slow new
old best birthday live new zealand aotearoa auckland wellington christchurch kia ora english
learn teach student teacher class project bathroom toilet doctor nurse pain medicine stop
wait sit stand family mum dad brother sister baby phone call text`.split(/\s+/);

/** Up to n suggestions that complete the last word of text. */
export function suggest(text, n = 3) {
  const word = (text.split(" ").pop() || "").toLowerCase();
  if (!word) return [];
  return [...new Set(WORDS)].filter((w) => w.startsWith(word) && w !== word).slice(0, n);
}
