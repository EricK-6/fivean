// Teach It Live: record your own gestures, a small neural network learns them in the browser,
// and each recognized gesture is captioned and spoken (a personal phrase board).
import { CLASS_COLORS, drawHand, lossChart, pill } from "../draw2d.js";
import { FEAT } from "../features.js";
import { T, predictGesture, trainGestures } from "../gesturemodel.js";

const COUNTDOWN = 2.0;
const REC_SECONDS = 4.0;
const MAX_CLASSES = 8;
const CONF = 0.75;        // confidence needed to show / speak a gesture
const SPEAK_HOLD = 0.7;   // seconds a gesture must be stable before it is spoken
const DEFAULT_NAMES = ["Hello", "Yes", "No", "Thank you", "I need help", "Water", "Stop", "Goodbye"];
const STORE = "handlab.teach.v1";
const esc = (s) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

export class TeachMode {
  name = "Teach It Live";
  tagline = "Teach your own gestures. Each one becomes a phrase that is captioned and spoken.";
  hints = [["N", "new gesture"], ["A", "record more"], ["Del", "remove selected"]];

  constructor(app) {
    this.app = app;
    this.classes = [];       // {name, segments: [Float32Array]}
    this.selected = -1;
    this.model = null;
    this.state = "idle";     // idle | countdown | rec | training
    this.tStart = 0;
    this.seg = [];
    this.buf = [];
    this.probs = null;
    this.history = [];
    this.stable = { c: -1, t: 0 };
    this.lastSpoken = { c: -1, at: 0 };
    this.load();
  }

  wantsHandPrompt() { return this.state === "idle" && this.model !== null; }

  pipeline() {
    return [["Camera", "30 fps"], ["MediaPipe", "21 joints"], ["Window", `last ${T} frames`],
      ["Neural net", "441→128→64"], ["Softmax", `${Math.max(2, this.classes.length)} gestures`]];
  }

  // ---------------------------------------------------------------- storage
  save() {
    try {
      const data = this.classes.map((c) => ({ name: c.name, segments: c.segments.map((s) => Array.from(s, (v) => Math.round(v * 1e4) / 1e4)) }));
      localStorage.setItem(STORE, JSON.stringify(data));
    } catch { /* storage full or blocked: gestures just won't persist */ }
  }

  load() {
    try {
      const data = JSON.parse(localStorage.getItem(STORE) || "[]");
      this.classes = data.map((c) => ({ name: c.name, segments: c.segments.map((s) => Float32Array.from(s)) }));
      this.selected = this.classes.length - 1;
    } catch { this.classes = []; }
  }

  // ---------------------------------------------------------------- panel
  mount(panel) {
    panel.innerHTML = `
      <section class="card">
        <div class="row between"><h2>Your gestures</h2><span class="muted small" id="t-count"></span></div>
        <ul class="gestures" id="t-list"></ul>
        <div class="row">
          <button class="btn primary" id="t-new">+ New gesture <kbd>N</kbd></button>
          <button class="btn" id="t-more">Record more <kbd>A</kbd></button>
        </div>
        <p class="muted small">Name each gesture with the phrase it should say, like “I need help”.
        Moving gestures (a wave, a circle) work too. Gestures are saved in this browser only.</p>
      </section>
      <section class="card">
        <div class="row between"><h2>Training</h2><span class="muted small" id="t-status">Needs 2+ gestures</span></div>
        <canvas id="t-chart" width="640" height="160" class="chart"></canvas>
        <p class="legend"><span class="l-loss">loss</span><span class="l-acc">accuracy</span></p>
      </section>
      <section class="card"><button class="btn danger" id="t-reset">Delete all gestures</button></section>`;
    this.listEl = panel.querySelector("#t-list");
    this.statusEl = panel.querySelector("#t-status");
    this.chartEl = panel.querySelector("#t-chart");
    panel.querySelector("#t-new").onclick = () => this.newGesture();
    panel.querySelector("#t-more").onclick = () => this.recordMore();
    panel.querySelector("#t-reset").onclick = () => {
      if (this.classes.length && confirm("Delete all your gestures?")) {
        this.classes = []; this.model = null; this.history = []; this.selected = -1;
        this.save(); this.renderList(); lossChart(this.chartEl, []);
      }
    };
    this.renderList();
    lossChart(this.chartEl, this.history);
    if (!this.model && this.classes.length >= 2 && this.state === "idle") this.train();
  }

  unmount() {
    if (this.state === "countdown" || this.state === "rec") this.cancelRecording();
    this.app.center(null);
  }

  renderList() {
    if (!this.listEl) return;
    this.listEl.innerHTML = this.classes.length ? this.classes.map((c, i) => `
      <li class="${i === this.selected ? "sel" : ""}" data-i="${i}">
        <span class="dot" style="background:${CLASS_COLORS[i % CLASS_COLORS.length]}"></span>
        <input value="${esc(c.name)}" aria-label="Phrase for gesture ${i + 1}" maxlength="40">
        <span class="frames">${c.segments.reduce((a, s) => a + s.length / FEAT, 0)}f</span>
        <button class="x" title="Remove" aria-label="Remove ${esc(c.name)}">×</button>
        <span class="bar"><i id="t-p${i}"></i></span>
      </li>`).join("") : `<li class="empty">No gestures yet. Press <kbd>N</kbd> to record your first one.</li>`;
    this.listEl.querySelectorAll("li[data-i]").forEach((li) => {
      const i = +li.dataset.i;
      li.onclick = (e) => { if (e.target.tagName !== "INPUT") { this.selected = i; this.renderList(); } };
      const inp = li.querySelector("input");
      inp.onfocus = () => { this.selected = i; this.listEl.querySelectorAll("li").forEach((x) => x.classList.toggle("sel", x === li)); };
      inp.onchange = () => { this.classes[i].name = inp.value.trim() || DEFAULT_NAMES[i % DEFAULT_NAMES.length]; this.save(); };
      inp.onkeydown = (e) => { if (e.key === "Enter") inp.blur(); };
      li.querySelector(".x").onclick = (e) => { e.stopPropagation(); this.remove(i); };
    });
    const n = this.classes.length;
    const countEl = this.app.$("#t-count");
    if (countEl) countEl.textContent = n ? `${n} of ${MAX_CLASSES}` : "";
    this.setStatus();
  }

  setStatus(text) {
    if (!this.statusEl) return;
    this.statusEl.textContent = text ?? (this.classes.length < 2 ? "Needs 2+ gestures" : this.model ? "Ready" : "");
  }

  // ---------------------------------------------------------------- recording
  newGesture() {
    if (this.state !== "idle" || this.classes.length >= MAX_CLASSES) return;
    const used = new Set(this.classes.map((c) => c.name));
    const name = DEFAULT_NAMES.find((n) => !used.has(n)) ?? `Gesture ${this.classes.length + 1}`;
    this.classes.push({ name, segments: [] });
    this.selected = this.classes.length - 1;
    this.isNew = true;
    this.startCountdown();
  }

  recordMore() {
    if (this.state !== "idle" || this.selected < 0) return;
    this.isNew = false;
    this.startCountdown();
  }

  startCountdown() {
    this.state = "countdown";
    this.tStart = performance.now() / 1000;
    this.renderList();
  }

  cancelRecording() {
    if (this.isNew && !this.classes[this.selected]?.segments.length) { this.classes.pop(); this.selected = this.classes.length - 1; }
    this.state = "idle";
    this.app.center(null);
    this.renderList();
  }

  flushSeg() {
    if (this.seg.length >= 4) {
      const a = new Float32Array(this.seg.length * FEAT);
      this.seg.forEach((f, i) => a.set(f, i * FEAT));
      this.classes[this.selected].segments.push(a);
    }
    this.seg = [];
  }

  remove(i) {
    if (this.state !== "idle") return;
    this.classes.splice(i, 1);
    this.selected = Math.min(this.selected, this.classes.length - 1);
    this.model = null;
    this.save();
    this.renderList();
    if (this.classes.length >= 2) this.train();
  }

  // ---------------------------------------------------------------- training
  async train() {
    if (this.classes.length < 2 || this.state === "training") return;
    this.state = "training";
    this.history = [];
    this.setStatus("Training…");
    this.app.center(`<div class="center-card"><div class="spinner"></div><p>Training the network on your gestures…</p></div>`);
    const t0 = performance.now();
    try {
      const res = await trainGestures(this.classes, {
        epochs: 30,
        onEpoch: async (ep, eps, loss, acc) => {
          this.history.push({ loss, acc });
          lossChart(this.chartEl, this.history);
          this.setStatus(`Epoch ${ep}/${eps}`);
          if (ep % 3 === 0 || ep === eps) await new Promise((r) => setTimeout(r, 0)); // let the page repaint
        },
      });
      this.model = res.model;
      const secs = (performance.now() - t0) / 1000;
      this.app.toast(`Learned ${this.classes.length} gestures in ${secs.toFixed(1)}s (training accuracy ${Math.round(res.acc * 100)}%)`, "good");
      this.trainInfo = { secs, windows: res.windows, params: res.model.countParams() };
    } catch (e) {
      console.error(e);
      this.app.toast(`Training failed: ${e.message}`, "bad");
    }
    this.state = "idle";
    this.app.center(null);
    this.setStatus();
  }

  // ---------------------------------------------------------------- frame
  update(hands, dt, ctx) {
    const hand = hands[0];
    if (hand) { this.buf.push(hand.feat); if (this.buf.length > T) this.buf.shift(); } else this.buf = [];
    // wall-clock timers, so countdown and recording last the same on slow and fast machines
    const elapsed = performance.now() / 1000 - this.tStart;

    if (this.state === "countdown") {
      const name = esc(this.classes[this.selected].name);
      this.app.center(`<div class="center-card"><p>Get ready to show</p><h2>${name}</h2><div class="count">${Math.max(1, Math.ceil(COUNTDOWN - elapsed))}</div></div>`);
      if (elapsed >= COUNTDOWN) { this.state = "rec"; this.tStart = performance.now() / 1000; this.seg = []; }
    } else if (this.state === "rec") {
      if (hand) this.seg.push(hand.feat);
      else if (this.seg.length) this.flushSeg(); // keep windows contiguous
      const frac = Math.min(1, elapsed / REC_SECONDS);
      this.app.center(`<div class="center-card rec"><p><span class="recdot"></span>Recording: vary the angle and distance a little</p>
        <div class="timer"><i style="width:${frac * 100}%"></i></div><p class="small">${this.seg.length} frames</p></div>`);
      if (elapsed >= REC_SECONDS) {
        this.flushSeg();
        this.app.center(null);
        this.state = "idle";
        if (!this.classes[this.selected].segments.length) {
          this.app.toast("No hand seen. Keep your hand in view and try again.", "warn");
          this.cancelRecording();
        } else {
          this.save();
          this.renderList();
          if (this.isNew) {
            const inp = this.listEl?.querySelector(`li[data-i="${this.selected}"] input`);
            inp?.focus(); inp?.select();
          }
          if (this.classes.length >= 2) this.train();
          else this.app.toast("Great. Now record a second gesture (N).", "accent");
        }
      }
    }

    let color = null;
    this.probs = null;
    if (this.model && this.state === "idle" && this.buf.length === T) {
      this.probs = predictGesture(this.model, this.buf);
      const top = this.probs.indexOf(Math.max(...this.probs));
      if (this.probs[top] >= CONF) {
        color = CLASS_COLORS[top % CLASS_COLORS.length];
        this.maybeSpeak(top, dt);
      } else this.stable = { c: -1, t: 0 };
    }
    if (hand) {
      drawHand(ctx, hand.px, color);
      if (this.probs) {
        const top = this.probs.indexOf(Math.max(...this.probs));
        const ok = this.probs[top] >= CONF;
        const [x0, y0, x1] = hand.bbox;
        pill(ctx, ok ? this.classes[top].name : "?", (x0 + x1) / 2, Math.max(40, y0 - 50),
          { color: ok ? color : "#a0a5aa" });
      }
    }
    this.classes.forEach((_, i) => {
      const el = document.getElementById(`t-p${i}`);
      if (el) el.style.width = `${this.probs ? this.probs[i] * 100 : 0}%`;
    });
  }

  maybeSpeak(top, dt) {
    this.stable = this.stable.c === top ? { c: top, t: this.stable.t + dt } : { c: top, t: 0 };
    const now = performance.now() / 1000;
    if (this.stable.t > SPEAK_HOLD && (this.lastSpoken.c !== top || now - this.lastSpoken.at > 4)) {
      const phrase = this.classes[top].name;
      this.app.caption(phrase);
      this.app.speak(phrase);
      this.lastSpoken = { c: top, at: now };
    }
  }

  key(e) {
    const k = e.key.toLowerCase();
    if (e.key === "Escape" && (this.state === "countdown" || this.state === "rec")) { this.cancelRecording(); return true; }
    if (k === "n") this.newGesture();
    else if (k === "a") this.recordMore();
    else if (e.key === "Delete" || e.key === "Backspace") { if (this.selected >= 0) this.remove(this.selected); }
    else return false;
    return true;
  }

  // ---------------------------------------------------------------- under the hood
  mountXray(el) {
    el.innerHTML = `
      <figure><canvas id="x-feat" width="21" height="3" class="pix strip"></canvas>
      <figcaption>Hand pose this frame: 21 joints × (x, y, z)</figcaption></figure>
      <p class="muted small" id="x-info"></p>`;
    this.xFeat = el.querySelector("#x-feat");
    this.xInfo = el.querySelector("#x-info");
  }

  updateXray() {
    if (!this.xFeat) return;
    const f = this.buf[this.buf.length - 1];
    const g = this.xFeat.getContext("2d");
    const img = g.createImageData(21, 3);
    for (let r = 0; r < 3; r++) for (let c = 0; c < 21; c++) {
      const v = f ? Math.max(-1, Math.min(1, f[c * 3 + r] / 2.5)) : 0;
      img.data.set([80 + 175 * Math.max(-v, 0), 70 + 40 * (1 - Math.abs(v)), 80 + 175 * Math.max(v, 0), 255], (r * 21 + c) * 4);
    }
    g.putImageData(img, 0, 0);
    const i = this.trainInfo;
    this.xInfo.textContent = i
      ? `A ${(i.params / 1000).toFixed(0)}k-parameter neural network, trained from scratch in this browser (plain JavaScript, no server) on ${i.windows} windows of ${T} frames in ${i.secs.toFixed(1)}s. It sees 6 of the last ${T} frames plus the overall motion.`
      : "Record 2+ gestures to train the network.";
  }
}
