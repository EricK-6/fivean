// Teach It Live: record your own gestures, a small neural network learns them in the browser,
// and each recognized gesture is captioned and spoken (a personal phrase board).
import { drawHand, label, lossChart, ramp } from "../draw2d.js";
import { FEAT } from "../features.js";
import { T, predictGesture, trainGestures } from "../gesturemodel.js";
import { icons } from "../icons.js";

const COUNTDOWN = 2.0;
const REC_SECONDS = 4.0;
const MAX_GESTURES = 8;
const CONF = 0.75;        // confidence needed to show and speak a gesture
const SPEAK_HOLD = 0.7;   // seconds a gesture must be steady before it is spoken
const PHRASES = ["Hello", "Yes", "No", "Thank you", "Please", "I need help", "Water", "Bathroom", "Stop", "Goodbye"];
const STORE = "handlab.teach.v1";
const esc = (s) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

export class TeachMode {
  name = "Teach It Live";
  emptyCaption = "Make one of your gestures and fivean will say its phrase.";

  constructor(app) {
    this.app = app;
    this.classes = [];       // {name, segments: [Float32Array]}
    this.selected = -1;
    this.naming = -1;        // gesture whose phrase is being chosen
    this.model = null;
    this.state = "idle";     // idle | countdown | rec | training
    this.tStart = 0;
    this.seg = [];
    this.buf = [];
    this.probs = null;
    this.history = [];
    this.stable = { c: -1, t: 0 };
    this.lastSpoken = { c: -1, at: 0 };
    this.status = "";
    this.load();
  }

  wantsHandPrompt() { return this.state === "idle" && this.model !== null; }

  hint() {
    if (this.state === "rec") return "Hold the gesture. Move a little closer, farther and sideways.";
    if (this.state === "idle" && this.classes.length < 2) return this.classes.length
      ? "Teach one more gesture to start (N)" : "Press Teach a gesture (N) to record your first one";
    return null;
  }

  pipeline() {
    return ["The camera finds 21 points on your hand, about 30 times a second.",
      `The last ${T} frames become 441 numbers: your pose, and how it moved.`,
      "A small neural network, trained right here in your browser, scores each of your gestures."];
  }

  // ---------------------------------------------------------------- storage
  save() {
    try {
      localStorage.setItem(STORE, JSON.stringify(this.classes.map((c) => ({
        name: c.name, segments: c.segments.map((s) => Array.from(s, (v) => Math.round(v * 1e4) / 1e4)) }))));
    } catch { /* storage full or blocked: gestures just won't persist */ }
  }

  load() {
    try {
      const data = JSON.parse(localStorage.getItem(STORE) || "[]");
      this.classes = data.map((c) => ({ name: c.name, segments: c.segments.map((s) => Float32Array.from(s)) }));
      this.selected = this.classes.length - 1;
    } catch { this.classes = []; }
  }

  // ---------------------------------------------------------------- rail
  mount(panel) {
    this.panel = panel;
    this.render();
    if (!this.model && this.classes.length >= 2 && this.state === "idle") this.train();
  }

  unmount() {
    if (this.state === "countdown" || this.state === "rec") this.cancelRecording();
    this.panel = null;
    this.app.center(null);
    this.app.recording(false);
    this.app.progress(null);
  }

  render() {
    const p = this.panel;
    if (!p) return;
    // Never rebuild the list under someone typing a phrase: update the controls, rebuild on blur.
    const focused = document.activeElement;
    if (focused?.tagName === "INPUT" && p.contains(focused)) {
      this.pendingRender = true;
      this.refreshControls();
      return;
    }
    this.pendingRender = false;
    const busy = this.state !== "idle";
    const full = this.classes.length >= MAX_GESTURES;
    if (!this.classes.length) {
      p.innerHTML = `
        <section>
          <h2>Teach a gesture</h2>
          <ol class="steps">
            <li>Press Teach a gesture, then hold a hand pose for 4 seconds. A wave or other movement works too.</li>
            <li>Type the phrase it should say, or pick one.</li>
            <li>Teach at least one more. Then make any of them, and fivean says its phrase.</li>
          </ol>
          <div class="actions"><button class="btn btn-ink" id="t-new" ${busy ? "disabled" : ""}>Teach a gesture <kbd>N</kbd></button></div>
        </section>`;
    } else {
      const used = new Set(this.classes.map((c) => c.name));
      p.innerHTML = `
        <section>
          <h2>Your gestures</h2>
          <ul class="gestures">${this.classes.map((c, i) => `
            <li data-i="${i}" class="${i === this.selected ? "sel" : ""}" title="${c.segments.reduce((s, x) => s + x.length / FEAT, 0)} frames recorded">
              <span class="n">${i + 1}</span>
              <input value="${esc(c.name)}" maxlength="40" aria-label="Phrase for gesture ${i + 1}">
              <span class="row-tools">
                <button class="btn btn-ghost btn-icon" data-act="more" title="Record more of this gesture (A)" aria-label="Record more of ${esc(c.name)}">${icons.record}</button>
                <button class="btn btn-ghost btn-icon" data-act="del" title="Delete" aria-label="Delete ${esc(c.name)}">${icons.close}</button>
              </span>
              <span class="conf"></span>
            </li>`).join("")}
          </ul>
          ${this.naming >= 0 ? `<div class="phrases" aria-label="Suggested phrases">${PHRASES.filter((x) => !used.has(x)).slice(0, 8)
            .map((x) => `<button data-phrase="${x}">${x}</button>`).join("")}</div>` : ""}
          <div class="actions">
            <button class="btn btn-ink" id="t-new" ${busy || full ? "disabled" : ""}>Teach a gesture <kbd>N</kbd></button>
          </div>
          <p class="train-status" id="t-status">${esc(this.statusText())}</p>
        </section>
        <section>
          <button class="btn btn-ghost btn-danger" id="t-reset" style="margin-left:-16px">Delete all gestures</button>
          <p class="note">Your gestures are saved in this browser only.</p>
        </section>`;
    }
    p.querySelector("#t-new").onclick = () => this.newGesture();
    p.querySelectorAll(".gestures li").forEach((li) => {
      const i = +li.dataset.i;
      const inp = li.querySelector("input");
      li.onclick = (e) => { if (e.target === li || e.target.classList.contains("n")) { this.selected = i; this.render(); } };
      inp.onfocus = () => { this.selected = i; p.querySelectorAll(".gestures li").forEach((x) => x.classList.toggle("sel", x === li)); };
      inp.onchange = () => this.rename(i, inp.value);
      inp.onkeydown = (e) => { if (e.key === "Enter") inp.blur(); };
      inp.onblur = () => { if (this.pendingRender) setTimeout(() => this.render(), 0); };
      li.querySelector('[data-act="more"]').onclick = () => { this.selected = i; this.recordMore(); };
      li.querySelector('[data-act="del"]').onclick = () => this.remove(i);
    });
    p.querySelectorAll("[data-phrase]").forEach((b) => (b.onclick = () => this.rename(this.naming, b.dataset.phrase)));
    const reset = p.querySelector("#t-reset");
    if (reset) reset.onclick = () => {
      if (reset.dataset.armed) { this.deleteAll(); return; }
      reset.dataset.armed = "1";
      reset.textContent = "Click again to delete all";
      setTimeout(() => { if (reset.isConnected) { delete reset.dataset.armed; reset.textContent = "Delete all gestures"; } }, 3000);
    };
  }

  refreshControls() {
    const p = this.panel;
    const btn = p?.querySelector("#t-new");
    if (btn) btn.disabled = this.state !== "idle" || this.classes.length >= MAX_GESTURES;
    const st = p?.querySelector("#t-status");
    if (st) st.textContent = this.statusText();
  }

  statusText() {
    if (this.status) return this.status;
    if (this.classes.length < 2) return "Teach one more gesture so fivean can tell them apart.";
    return this.model ? "Ready. Make one of your gestures." : "";
  }

  rename(i, value) {
    if (i < 0 || !this.classes[i]) return;
    this.classes[i].name = value.trim() || `Gesture ${i + 1}`;
    if (i === this.naming) this.naming = -1;
    this.save();
    this.render();
  }

  // ---------------------------------------------------------------- recording
  newGesture() {
    if (this.state !== "idle" || this.classes.length >= MAX_GESTURES) return;
    const used = new Set(this.classes.map((c) => c.name));
    const name = PHRASES.find((n) => !used.has(n)) ?? `Gesture ${this.classes.length + 1}`;
    this.classes.push({ name, segments: [] });
    this.selected = this.classes.length - 1;
    this.isNew = true;
    this.naming = -1;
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
    this.render();
  }

  cancelRecording() {
    if (this.isNew && !this.classes[this.selected]?.segments.length) {
      this.classes.pop();
      this.selected = this.classes.length - 1;
    }
    this.state = "idle";
    this.app.center(null);
    this.app.recording(false);
    this.app.progress(null);
    this.render();
  }

  flushSeg() {
    if (this.seg.length >= 4) {
      const arr = new Float32Array(this.seg.length * FEAT);
      this.seg.forEach((f, i) => arr.set(f, i * FEAT));
      this.classes[this.selected].segments.push(arr);
    }
    this.seg = [];
  }

  remove(i) {
    if (this.state !== "idle") return;
    this.classes.splice(i, 1);
    this.selected = Math.min(this.selected, this.classes.length - 1);
    this.naming = -1;
    this.model = null;
    this.status = "";
    this.save();
    this.render();
    if (this.classes.length >= 2) this.train();
  }

  deleteAll() {
    this.classes = [];
    this.model = null;
    this.history = [];
    this.selected = this.naming = -1;
    this.status = "";
    this.save();
    this.render();
    this.app.caption("", { quiet: true });
    this.app.toast("Deleted all gestures");
  }

  // ---------------------------------------------------------------- training
  async train() {
    if (this.classes.length < 2 || this.state === "training") return;
    this.state = "training";
    this.history = [];
    this.render();
    const t0 = performance.now();
    const busy = (f) => this.app.center(`<div class="busy">Learning your gestures<div class="line"><i style="width:${Math.round(f * 100)}%"></i></div></div>`);
    busy(0);
    try {
      const res = await trainGestures(this.classes, {
        epochs: 30,
        onEpoch: async (ep, eps, loss, acc) => {
          this.history.push({ loss, acc });
          busy(ep / eps);
          if (ep % 3 === 0 || ep === eps) {
            if (this.chartEl?.isConnected) lossChart(this.chartEl, this.history, this.app.pal);
            await new Promise((r) => setTimeout(r, 0)); // let the page repaint
          }
        },
      });
      this.model = res.model;
      const secs = (performance.now() - t0) / 1000;
      this.trainInfo = { secs, windows: res.windows, params: res.model.countParams(), acc: res.acc };
      this.status = `Learned ${this.classes.length} gestures in ${secs.toFixed(1)} seconds. Make one to hear it.`;
    } catch (e) {
      console.error(e);
      this.status = "";
      this.app.toast(`Learning failed: ${e.message}`, "error");
    }
    this.state = "idle";
    this.app.center(null);
    this.render();
    this.updateXray();
  }

  // ---------------------------------------------------------------- frame
  update(hands, dt, ctx) {
    const hand = hands[0];
    if (hand) { this.buf.push(hand.feat); if (this.buf.length > T) this.buf.shift(); } else this.buf = [];
    const elapsed = performance.now() / 1000 - this.tStart; // wall clock: same on slow and fast machines

    if (this.state === "countdown") {
      const name = esc(this.classes[this.selected].name);
      const verb = this.isNew ? "Get ready to show a new gesture" : `Get ready to show <b>${name}</b>`;
      this.app.center(`<div class="countdown"><div class="count">${Math.max(1, Math.ceil(COUNTDOWN - elapsed))}</div><p class="label">${verb}</p></div>`);
      if (elapsed >= COUNTDOWN) {
        this.state = "rec";
        this.tStart = performance.now() / 1000;
        this.seg = [];
        this.app.center(null);
      }
    }
    if (this.state === "rec") { // same frame as the countdown ends, so the red ring appears immediately
      if (hand) this.seg.push(hand.feat);
      else if (this.seg.length) this.flushSeg(); // keep each recorded stretch continuous
      this.app.recording(true, `Recording ${Math.max(0, REC_SECONDS - elapsed).toFixed(1)} s`);
      this.app.progress(elapsed / REC_SECONDS, "rec");
      if (elapsed >= REC_SECONDS) this.finishRecording();
    }

    this.probs = null;
    let top = -1;
    if (this.model && this.state === "idle" && this.buf.length === T) {
      this.probs = predictGesture(this.model, this.buf);
      top = this.probs.indexOf(Math.max(...this.probs));
      if (this.probs[top] >= CONF) this.maybeSpeak(top, dt);
      else { top = -1; this.stable = { c: -1, t: 0 }; }
    }
    if (hand) {
      const live = this.app.pal.live;
      drawHand(ctx, hand.px, top >= 0 ? { color: live, width: 3.5 } : {});
      if (this.probs) {
        const [x0, y0, x1] = hand.bbox;
        label(ctx, top >= 0 ? this.classes[top].name : "…", (x0 + x1) / 2, Math.max(36, y0 - 46),
          { live: top >= 0, liveColor: live });
      }
    }
    this.panel?.querySelectorAll(".gestures li").forEach((li, i) => {
      const p = this.probs ? this.probs[i] : 0;
      const bar = li.querySelector(".conf");
      if (bar) bar.style.width = `calc(${(p * 100).toFixed(1)}% - ${(p * 22).toFixed(1)}px)`;
      li.classList.toggle("live", i === top);
    });
  }

  finishRecording() {
    this.flushSeg();
    this.state = "idle";
    this.app.recording(false);
    this.app.progress(null);
    if (!this.classes[this.selected].segments.length) {
      this.app.toast("No hand was in view. Keep your hand in the frame and try again.", "error");
      this.cancelRecording();
      return;
    }
    this.save();
    if (this.isNew) this.naming = this.selected;
    this.status = "";
    this.render();
    if (this.isNew) {
      const inp = this.panel?.querySelector(`li[data-i="${this.selected}"] input`);
      inp?.focus();
      inp?.select();
    }
    if (this.classes.length >= 2) this.train();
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

  // ---------------------------------------------------------------- how it works
  mountXray(el) {
    el.innerHTML = `
      <figure><canvas id="x-feat" width="21" height="3" class="pix strip"></canvas>
      <figcaption>Your hand this frame: 21 points, each with x, y and depth</figcaption></figure>
      <figure><canvas id="x-chart" class="chart"></canvas>
      <p class="legend"><span>Error while learning</span><span>Accuracy</span></p></figure>
      <p class="note" id="x-info" style="margin-top:12px"></p>`;
    this.xFeat = el.querySelector("#x-feat");
    this.chartEl = el.querySelector("#x-chart");
    this.xInfo = el.querySelector("#x-info");
    lossChart(this.chartEl, this.history, this.app.pal);
  }

  updateXray() {
    if (!this.xFeat?.isConnected) return;
    const f = this.buf[this.buf.length - 1];
    const color = ramp(this.app.pal);
    const g = this.xFeat.getContext("2d");
    const img = g.createImageData(21, 3);
    for (let r = 0; r < 3; r++) for (let c = 0; c < 21; c++) {
      const v = f ? 0.5 + Math.max(-1, Math.min(1, f[c * 3 + r] / 2.5)) / 2 : 0;
      const [R, G, B] = color(v);
      img.data.set([R, G, B, 255], (r * 21 + c) * 4);
    }
    g.putImageData(img, 0, 0);
    const i = this.trainInfo;
    this.xInfo.textContent = i
      ? `${(i.params / 1000).toFixed(0)}k parameters, learned from scratch in ${i.secs.toFixed(1)} seconds on ${i.windows} snippets of your hand. Nothing left this browser.`
      : "Teach two gestures to see the network learn.";
  }
}
