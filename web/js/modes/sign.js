// Sign Alphabet: fingerspell in ASL, or in New Zealand Sign Language (beta).
// Letters become words in the caption, each finished word is spoken, Enter speaks the sentence.
import { CONNECTIONS, drawHand, label, ramp } from "../draw2d.js";
import { OPEN_HAND, handSVG } from "../handpose.js";
import { ALPHABET, LetterMemory, MIN_CONF, SPACE_AFTER, Speller, blend, personalOnly, suggest } from "../letters.js";
import { VOWEL_TIPS, detectVowel, pairFeatures } from "../nzsl.js";

const REC_COUNTDOWN = 1.5;
const REC_SECONDS = 3.0;
const REC_MIN_FRAMES = 20;  // a slow machine keeps recording (up to REC_MAX) until it has this many
const REC_MAX = 6.0;
const NZSL_ALPHABET_URL = "https://www.nzsl.nz/alphabet";
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const get = (k, d) => { try { return JSON.parse(localStorage.getItem(k)) ?? d; } catch { return d; } };
const set = (k, v) => { try { localStorage.setItem(k, JSON.stringify(v)); } catch { /* not persisted */ } };

export class SignMode {
  name = "Sign Alphabet";

  constructor(app) {
    this.app = app;
    this.lang = get("fivean.sign.lang", "asl") === "nzsl" ? "nzsl" : "asl";
    this.memory = {
      // scale: how far one person's repeats of a letter sit apart (jitter plus a few degrees of turn)
      asl: new LetterMemory("fivean.letters.asl", 0.6),
      nzsl: new LetterMemory("fivean.letters.nzsl", 0.85),
    };
    this.speller = new Speller();
    this.text = "";
    this.done = false;       // the sentence was spoken; the next letter starts a new one
    this.handGoneAt = null;  // when the hand left the frame (seconds)
    this.live = null;        // {letter, conf, progress, probs, vowel}
    this.rec = null;         // {letter, stage, t0, frames, counts}
    this.armed = false;      // R pressed: the next letter key records that letter
    this.typedAt = -1;
    this.lastRender = 0;
  }

  get emptyCaption() {
    return this.lang === "nzsl"
      ? "Fingerspell with both hands. Point to a fingertip for a vowel."
      : "Fingerspell a word. Hold each letter until its underline fills.";
  }

  wantsHandPrompt() { return !this.rec && !this.text; }

  hint() {
    if (this.rec) return this.rec.stage === "rec" ? "Hold the letter. Move a little closer and farther." : null;
    if (this.armed) return "Press the letter you want to record";
    if (this.lang === "nzsl") {
      if (this.app.hands.length === 1) return "NZSL fingerspelling uses both hands";
      if (!this.live || this.live.conf < MIN_CONF) return "Point to a fingertip for a vowel: your thumb is A, your little finger is U";
      return null;
    }
    return this.text ? null : "Hold a letter until its underline fills";
  }

  pipeline() {
    return this.lang === "nzsl" ? [
      "The camera finds both hands, 21 points each.",
      "Vowels: fivean checks which fingertip of your open hand your index finger touches.",
      "Other letters: your signing is compared with the examples you taught it.",
      "Hold a letter steady and it's typed. Lower your hands to end the word.",
    ] : [
      "The camera finds 21 points on your hand.",
      "They become 63 numbers that ignore where your hand is and how big it looks.",
      `A neural network trained on ${this.app.asl.nSamples.toLocaleString()} letters signed into webcams scores all 26.`,
      "Hold a letter steady and it's typed. Lower your hand to end the word.",
    ];
  }

  // ---------------------------------------------------------------- rail
  mount(panel) {
    this.panel = panel;
    this.render();
    this.app.$("#caption").dataset.empty = this.emptyCaption;
    if (this.text) this.app.caption(this.text, { quiet: true, typing: !this.done });
  }

  unmount() {
    if (this.rec) this.cancelRecording();
    this.armed = false;
    this.panel = null;
  }

  render() {
    const p = this.panel;
    if (!p) return;
    const nz = this.lang === "nzsl";
    const mem = this.memory[this.lang];
    const mine = mem.letters();
    p.innerHTML = `
      <section>
        <div class="seg seg-sm" role="tablist" aria-label="Sign language">
          <span class="seg-thumb" aria-hidden="true"></span>
          <button role="tab" data-lang="asl" aria-selected="${!nz}">ASL</button>
          <button role="tab" data-lang="nzsl" aria-selected="${nz}">NZSL <span class="beta">beta</span></button>
        </div>
        <p class="sub">${nz
          ? "New Zealand Sign Language uses a two-handed alphabet. Vowels work right away. Teach fivean the other letters the way you sign them."
          : "American Sign Language, one hand. All 26 letters work right away."}</p>
      </section>
      <section>
        <h2>Letter</h2>
        <div class="sign-live" id="s-live"></div>
      </section>
      <section>
        <h2>Spelling</h2>
        <div class="phrases sugg" id="s-sugg" aria-label="Word suggestions"></div>
        <div class="actions compact">
          <button class="btn btn-ink" id="s-speak">Speak <kbd>↵</kbd></button>
          <button class="btn btn-line" id="s-space">Space</button>
          <button class="btn btn-line" id="s-del">Delete</button>
          <button class="btn btn-ghost" id="s-clear">Clear</button>
        </div>
      </section>
      <details class="alpha" id="s-alpha" ${get("fivean.sign.alpha", true) ? "open" : ""}>
        <summary>Alphabet and your letters</summary>
        ${nz ? `
          <figure class="vowels">
            <svg viewBox="-8 -14 116 120" aria-hidden="true">${handSVG()}${VOWEL_TIPS.map((t, i) =>
              `<text x="${OPEN_HAND[t][0]}" y="${OPEN_HAND[t][1] - 6}">${"AEIOU"[i]}</text>`).join("")}</svg>
            <figcaption>Vowels: point with your other hand's index finger to a fingertip of this open hand.
            <a href="${NZSL_ALPHABET_URL}" target="_blank" rel="noopener">See all 26 letters on NZSL Online</a>.</figcaption>
          </figure>` : ""}
        <p class="note">${nz
          ? "Click a letter, then sign it with both hands for 3 seconds to teach it."
          : "Click a letter to record your own way of signing it. fivean will prefer it from then on."}</p>
        <div class="letter-grid" id="s-grid">${ALPHABET.map((l, i) => {
          const builtin = nz && "AEIOU".includes(l);
          const cls = [mem.count(l) ? "mine" : "", builtin ? "builtin" : ""].join(" ").trim();
          const title = builtin ? `${l} is built in` : `Record your ${l}`;
          return `<button class="cell ${cls}" data-l="${l}" title="${title}" aria-label="${title}">
            ${!nz ? this.glyph(i) : ""}<span>${l}</span></button>`;
        }).join("")}</div>
        <p class="note" id="s-mine">${mine.length
          ? `Your letters: ${mine.join(" ")}. Saved in this browser only. <button class="link" id="s-forget">Forget them</button>`
          : "Letters you record are saved in this browser only."}</p>
      </details>`;

    p.querySelectorAll("[data-lang]").forEach((b) => (b.onclick = () => this.setLang(b.dataset.lang)));
    p.querySelector("#s-speak").onclick = () => this.speakSentence();
    p.querySelector("#s-space").onclick = () => this.space();
    p.querySelector("#s-del").onclick = () => this.del();
    p.querySelector("#s-clear").onclick = () => this.clear();
    p.querySelector("#s-alpha").ontoggle = (e) => set("fivean.sign.alpha", e.target.open);
    p.querySelectorAll(".cell").forEach((c) => (c.onclick = () => {
      if (c.classList.contains("builtin")) { this.app.toast(`${c.dataset.l} is built in: point to that fingertip`); return; }
      this.startRecording(c.dataset.l);
    }));
    const forget = p.querySelector("#s-forget");
    if (forget) forget.onclick = () => {
      if (!forget.dataset.armed) { forget.dataset.armed = "1"; forget.textContent = "Click again to forget them"; return; }
      mem.clear();
      this.app.toast("Forgot your letters");
      this.render();
    };
    this.placeThumb();
    this.liveHTML = null; // the panel was rebuilt: refill it
    this.renderLive(true);
    this.renderSpelling();
  }

  placeThumb() {
    const seg = this.panel?.querySelector(".seg-sm");
    if (!seg) return;
    const tab = seg.querySelector(`[data-lang="${this.lang}"]`);
    const thumb = seg.querySelector(".seg-thumb");
    thumb.style.width = `${tab.offsetWidth}px`;
    thumb.style.transform = `translateX(${tab.offsetLeft}px)`;
  }

  /** The most typical training pose for a letter, as a small skeleton drawing. */
  glyph(i) {
    const f = this.app.asl.glyphs[i];
    const pts = Array.from({ length: 21 }, (_, j) => [f[j * 3], f[j * 3 + 1]]);
    const xs = pts.map((q) => q[0]), ys = pts.map((q) => q[1]);
    const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
    const s = 34 / Math.max(x1 - x0, y1 - y0, 1e-6);
    const P = pts.map(([x, y]) => [((x - (x0 + x1) / 2) * s + 20).toFixed(1), ((y - (y0 + y1) / 2) * s + 20).toFixed(1)]);
    return `<svg viewBox="0 0 40 40" aria-hidden="true"><path d="${CONNECTIONS.map(([a, b]) => `M${P[a][0]} ${P[a][1]}L${P[b][0]} ${P[b][1]}`).join("")}"/></svg>`;
  }

  setLang(lang) {
    if (lang === this.lang || this.rec) return;
    this.lang = lang;
    set("fivean.sign.lang", lang);
    this.speller.reset();
    this.live = null;
    this.render();
    this.app.$("#caption").dataset.empty = this.emptyCaption;
    this.app.renderXray();
  }

  renderLive(force = false) {
    const now = performance.now();
    if (!force && now - this.lastRender < 120) return; // ~8 updates a second is plenty for text
    this.lastRender = now;
    const el = this.panel?.querySelector("#s-live");
    if (!el) return;
    const l = this.live;
    let html;
    if (this.rec) {
      html = `<p class="empty-note">Recording your ${esc(this.rec.letter)}…</p>`;
    } else if (!l || l.conf < 0.2) {
      html = `<p class="empty-note">${this.lang === "nzsl"
        ? "Show both hands. Point to a fingertip for a vowel."
        : "Show one hand to the camera and fingerspell."}</p>`;
    } else {
      const idx = [...l.probs.keys()].sort((a, b) => l.probs[b] - l.probs[a]);
      const rest = idx.slice(1, 3).filter((i) => l.probs[i] >= 0.02);
      const how = l.vowel
        ? `Pointing at your ${["thumb", "index finger", "middle finger", "ring finger", "little finger"][VOWEL_TIPS.indexOf(l.vowel.tip)]}`
        : `${Math.round(l.conf * 100)}% sure`;
      html = `<span class="big">${l.letter}</span><div><p>${how}</p>${rest.length
        ? `<p class="also">Also ${rest.map((i) => `${ALPHABET[i]} ${Math.round(l.probs[i] * 100)}%`).join(", ")}</p>` : ""}</div>`;
    }
    if (html !== this.liveHTML) { el.innerHTML = html; this.liveHTML = html; }
    this.panel.querySelectorAll(".cell").forEach((c) => c.classList.toggle("live", !!l && l.conf >= MIN_CONF && c.dataset.l === l.letter));
  }

  renderSpelling() {
    const p = this.panel;
    if (!p) return;
    const sugg = this.done ? [] : suggest(this.text);
    const box = p.querySelector("#s-sugg");
    const html = sugg.map((w, i) => `<button data-w="${w}">${w.toUpperCase()}${i === 0 ? " <kbd>Tab</kbd>" : ""}</button>`).join("");
    if (box.innerHTML !== html) box.innerHTML = html; // the row keeps its height either way, so nothing below moves
    box.querySelectorAll("button").forEach((b) => (b.onclick = () => this.complete(b.dataset.w)));
    p.querySelector("#s-speak").disabled = !this.text.trim();
    p.querySelector("#s-del").disabled = !this.text;
  }

  // ---------------------------------------------------------------- recognition
  recognize(hands) {
    if (this.lang === "asl") {
      const hand = hands[0];
      if (!hand) return null;
      return { probs: blend(this.app.asl.predict(hand.feat), this.memory.asl.match(hand.feat)), hands: [hand] };
    }
    if (!hands.length) return null;
    const two = hands.slice(0, 2);
    const vowel = detectVowel(two);
    let probs = personalOnly(this.memory.nzsl.match(pairFeatures(two)));
    if (vowel) {
      probs = new Array(26).fill(0);
      probs[ALPHABET.indexOf(vowel.letter)] = vowel.conf;
    }
    return { probs, vowel, hands: two };
  }

  update(hands, dt, ctx) {
    if (this.rec) {
      this.updateRecording(hands);
      (this.lang === "asl" ? hands.slice(0, 1) : hands.slice(0, 2)).forEach((h) => drawHand(ctx, h.px));
      this.renderLive();
      return;
    }
    const r = this.recognize(hands);
    if (!r) {
      this.speller.lost();
      this.live = null;
      const now = performance.now() / 1000;
      this.handGoneAt ??= now; // wall clock, so a slow machine ends words just as fast
      if (now - this.handGoneAt > SPACE_AFTER && this.text && !this.done && !this.text.endsWith(" ")) this.space();
      this.renderLive();
      return;
    }
    this.handGoneAt = null;
    const s = this.speller.step(r.probs, dt);
    this.live = { ...s, probs: this.speller.smooth, vowel: s.letter === r.vowel?.letter ? r.vowel : null };
    if (s.typed) this.type(s.typed);
    this.draw(ctx, r, s);
    this.renderLive();
  }

  draw(ctx, r, s) {
    const live = this.app.pal.live;
    r.hands.forEach((h) => drawHand(ctx, h.px));
    if (r.vowel) { // mark the fingertip being pointed at
      const [x, y] = r.vowel.base.px[r.vowel.tip];
      ctx.save();
      ctx.lineWidth = 4;
      ctx.strokeStyle = live;
      ctx.shadowColor = "rgba(0,0,0,0.35)";
      ctx.shadowBlur = 6;
      ctx.beginPath(); ctx.arc(x, y, 17, 0, 2 * Math.PI); ctx.stroke();
      ctx.restore();
    }
    const top = Math.min(...r.hands.map((h) => h.bbox[1]));
    const cx = r.hands.reduce((a, h) => a + (h.bbox[0] + h.bbox[2]) / 2, 0) / r.hands.length;
    const sure = s.conf >= MIN_CONF;
    const justTyped = performance.now() - this.typedAt < 350;
    label(ctx, sure ? s.letter : "…", cx, Math.max(40, top - 50),
      { size: 36, liveColor: live, progress: justTyped ? 1 : sure ? s.progress : null });
  }

  // ---------------------------------------------------------------- spelling
  showText() {
    this.app.caption(this.text, { quiet: true, typing: !this.done && !!this.text });
    this.renderSpelling();
  }

  type(letter) {
    if (this.done) { // start a new sentence; the spoken one moves up
      this.app.caption("", { quiet: false });
      this.text = "";
      this.done = false;
    }
    this.text = (this.text + letter).slice(-160);
    this.typedAt = performance.now();
    this.showText();
  }

  space() {
    if (!this.text || this.text.endsWith(" ") || this.done) return;
    const word = this.text.split(" ").pop();
    this.text += " ";
    this.showText();
    if (word) this.app.speak(word.toLowerCase());
  }

  del() {
    if (this.done) this.done = false;
    this.text = this.text.slice(0, -1);
    this.speller.reset();
    this.showText();
  }

  clear() {
    this.text = "";
    this.done = false;
    this.speller.reset();
    this.showText();
  }

  complete(word) {
    if (this.done || !word) return;
    const parts = this.text.split(" ");
    parts[parts.length - 1] = word.toUpperCase();
    this.text = `${parts.join(" ")} `;
    this.showText();
    this.app.speak(word);
  }

  speakSentence() {
    const t = this.text.trim();
    if (!t) return;
    this.text = t;
    this.done = true;
    this.showText();
    this.app.speak(t.toLowerCase());
  }

  // ---------------------------------------------------------------- your own letters
  startRecording(letter) {
    if (this.rec) return;
    this.armed = false;
    this.rec = { letter, stage: "countdown", t0: performance.now() / 1000, frames: [], counts: [] };
    this.panel?.querySelectorAll(".cell").forEach((c) => (c.disabled = true));
    this.renderLive(true);
  }

  updateRecording(hands) {
    const r = this.rec;
    const el = performance.now() / 1000 - r.t0;
    const nz = this.lang === "nzsl";
    if (r.stage === "countdown") {
      this.app.center(`<div class="countdown"><div class="count">${esc(r.letter)}</div>
        <p class="label">Get ready to sign ${esc(r.letter)}${nz ? " with both hands" : ""}</p></div>`);
      if (el < REC_COUNTDOWN) return;
      r.stage = "rec";
      r.t0 = performance.now() / 1000;
      this.app.center(null);
      return;
    }
    if (nz && hands.length) { r.frames.push(pairFeatures(hands.slice(0, 2))); r.counts.push(Math.min(2, hands.length)); }
    if (!nz && hands[0]) r.frames.push(hands[0].feat);
    this.app.recording(true, `Recording ${r.letter} ${Math.max(0, REC_SECONDS - el).toFixed(1)} s`);
    this.app.progress(el / REC_SECONDS, "rec");
    if ((el >= REC_SECONDS && r.frames.length >= REC_MIN_FRAMES) || el >= REC_MAX) this.finishRecording();
  }

  finishRecording() {
    const r = this.rec;
    this.rec = null;
    this.app.recording(false);
    this.app.progress(null);
    let frames = r.frames;
    if (this.lang === "nzsl" && frames.length) { // keep the frames with the usual number of hands
      const two = r.counts.filter((c) => c === 2).length >= r.counts.length / 2 ? 2 : 1;
      frames = frames.filter((_, i) => r.counts[i] === two);
    }
    if (frames.length < 8) {
      this.app.toast("No hand was in view. Keep your hand in the frame and try again.", "error");
    } else if (this.memory[this.lang].add(r.letter, frames)) {
      this.app.toast(`Saved your ${r.letter}. fivean will use it from now on.`);
    } else {
      this.app.toast("Couldn't save: this browser's storage is full.", "error");
    }
    this.speller.reset();
    this.render();
  }

  cancelRecording() {
    this.rec = null;
    this.app.center(null);
    this.app.recording(false);
    this.app.progress(null);
    this.render();
  }

  // ---------------------------------------------------------------- keys
  key(e) {
    if (this.rec) { if (e.key === "Escape") this.cancelRecording(); return true; }
    if (this.armed) {
      this.armed = false;
      if (/^[a-z]$/i.test(e.key)) this.startRecording(e.key.toUpperCase());
      return true;
    }
    if (e.key === "Enter") this.speakSentence();
    else if (e.key === " ") this.space();
    else if (e.key === "Backspace" || e.key === "Delete") this.del();
    else if (e.key === "Tab") this.complete(suggest(this.text)[0]);
    else if (e.key.toLowerCase() === "r") this.armed = true;
    else return false;
    return true;
  }

  // ---------------------------------------------------------------- how it works
  mountXray(el) {
    const nz = this.lang === "nzsl";
    el.innerHTML = `
      <figure><canvas id="x-pose" width="${nz ? 42 : 21}" height="3" class="pix strip"></canvas>
      <figcaption>${nz ? "Both hands this frame: 42 points, each with x, y and depth" : "Your hand this frame: 21 points, each with x, y and depth"}</figcaption></figure>
      <p class="note" id="x-sign" style="margin-top:12px"></p>`;
    this.xPose = el.querySelector("#x-pose");
    this.xInfo = el.querySelector("#x-sign");
  }

  updateXray() {
    if (!this.xPose?.isConnected) return;
    const nz = this.lang === "nzsl";
    const hands = this.app.hands;
    const f = nz ? (hands.length ? pairFeatures(hands.slice(0, 2)) : null) : hands[0]?.feat;
    const n = nz ? 42 : 21;
    const color = ramp(this.app.pal);
    const g = this.xPose.getContext("2d");
    const img = g.createImageData(n, 3);
    for (let r = 0; r < 3; r++) for (let c = 0; c < n; c++) {
      const v = f ? 0.5 + Math.max(-1, Math.min(1, f[c * 3 + r] / 3)) / 2 : 0;
      const [R, G, B] = color(v);
      img.data.set([R, G, B, 255], (r * n + c) * 4);
    }
    g.putImageData(img, 0, 0);
    const a = this.app.asl;
    const mine = this.memory[this.lang].letters().length;
    this.xInfo.textContent = nz
      ? `Vowels come from geometry, not training. ${mine ? `${mine} letter${mine > 1 ? "s" : ""} you taught are` : "Letters you teach are"} matched against your own examples. NZSL support is a beta.`
      : `${(a.nParams / 1000).toFixed(0)}k parameters, trained in PyTorch on ${a.nSamples.toLocaleString()} letters that several people signed into webcams (the ASLNow! dataset, MIT License). Right ${Math.round(a.valAcc * 100)}% of the time on held-out samples; expect less for hands unlike theirs, which is what recording your own letters is for.${mine ? ` ${mine} letter${mine > 1 ? "s" : ""} you recorded are matched directly.` : ""}`;
  }
}

