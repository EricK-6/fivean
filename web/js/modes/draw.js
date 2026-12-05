// Air Draw: pinch to draw in the air; a CNN guesses the sketch.
import { C, drawHand, ring } from "../draw2d.js";
import { rasterize } from "../sketchnet.js";

const PINCH_DOWN = 0.33, PINCH_UP = 0.5; // hysteresis so the pen doesn't flicker
const CLEAR_HOLD = 1.0;
const GUESS_AFTER = 1.0;
const CHALLENGE_SECONDS = 25;
const article = (w) => (/^[aeiou]/.test(w) ? "an" : "a");

export class DrawMode {
  name = "Air Draw";
  tagline = "Pinch to draw in the air. A neural network guesses your sketch.";
  hints = [["Pinch", "draw"], ["Open palm", "hold to clear"], ["Z", "undo"], ["C", "clear"], ["G", "challenge"]];

  constructor(app) {
    this.app = app;
    this.big = Object.assign(document.createElement("canvas"), { width: 256, height: 256 });
    this.small = Object.assign(document.createElement("canvas"), { width: 28, height: 28 });
    this.challenge = null;
    this.score = 0;
    this.clear();
  }

  clear() {
    this.strokes = [];
    this.cur = null;
    this.pen = false;
    this.pos = null;
    this.palmT = 0;
    this.idleT = 0;
    this.probs = null;
    this.maps = null;
    this.dirty = false;
    this.guessed = false;
    this.lastPred = 0;
    this.app.banner(null);
  }

  wantsHandPrompt() { return !this.strokes.length && !this.challenge; }

  pipeline() {
    return [["Camera", "hand joints"], ["Pinch", "pen strokes"], ["Rasterize", "28×28 pixels"],
      ["CNN", "6 conv layers"], ["Softmax", `${this.app.sketch.classes.length} sketches`]];
  }

  // ---------------------------------------------------------------- panel
  mount(panel) {
    const net = this.app.sketch;
    panel.innerHTML = `
      <section class="card">
        <h2>Network guess</h2>
        <ol class="bars" id="d-bars"><li class="empty">Draw something to see the guesses.</li></ol>
      </section>
      <section class="card">
        <h2>Challenge</h2>
        <div id="d-chal">
          <p class="muted">The app names a sketch; draw it before time runs out.</p>
          <button class="btn primary" id="d-start">Start challenge <kbd>G</kbd></button>
        </div>
      </section>
      <section class="card">
        <div class="row">
          <button class="btn" id="d-undo">Undo <kbd>Z</kbd></button>
          <button class="btn" id="d-clear">Clear <kbd>C</kbd></button>
        </div>
        <h3>It knows ${net.classes.length} sketches</h3>
        <p class="chips">${net.classes.map((c) => `<span>${c}</span>`).join("")}</p>
      </section>`;
    panel.querySelector("#d-start").onclick = () => this.toggleChallenge();
    panel.querySelector("#d-undo").onclick = () => this.undo();
    panel.querySelector("#d-clear").onclick = () => this.clear();
    this.barsEl = panel.querySelector("#d-bars");
    this.chalEl = panel.querySelector("#d-chal");
  }

  unmount() { this.challenge = null; this.clear(); }

  // ---------------------------------------------------------------- frame
  update(hands, dt, ctx) {
    const hand = hands[0];
    this.idleT += dt;
    if (hand) {
      const tip = [(hand.px[4][0] + hand.px[8][0]) / 2, (hand.px[4][1] + hand.px[8][1]) / 2];
      this.pos = this.pos ? [0.5 * this.pos[0] + 0.5 * tip[0], 0.5 * this.pos[1] + 0.5 * tip[1]] : tip;
      if (!this.pen && hand.pinch < PINCH_DOWN) {
        this.pen = true;
        this.cur = [];
        this.strokes.push(this.cur);
        this.guessed = false;
        this.app.banner(null);
      } else if (this.pen && hand.pinch > PINCH_UP) {
        this.pen = false;
        this.cur = null;
      }
      if (this.pen) {
        const last = this.cur[this.cur.length - 1];
        if (!last || Math.hypot(this.pos[0] - last[0], this.pos[1] - last[1]) > 2) {
          this.cur.push([...this.pos]);
          this.dirty = true;
        }
        this.idleT = 0;
      }
      // open palm held -> clear
      if (hand.extended.every(Boolean) && hand.pinch > 0.9 && this.strokes.length) {
        this.palmT += dt;
        ring(ctx, hand.px[9][0], hand.px[9][1], 50, this.palmT / CLEAR_HOLD, C.warn);
        if (this.palmT >= CLEAR_HOLD) this.clear();
      } else {
        this.palmT = 0;
      }
      drawHand(ctx, hand.px, "rgba(200,195,190,0.75)", { width: 3, glow: false });
    } else {
      this.pen = false;
      this.cur = null;
      this.pos = null;
    }

    this.predict();
    this.drawStrokes(ctx);
    if (this.pos) {
      ctx.lineWidth = 3;
      ctx.strokeStyle = this.pen ? C.good : C.white;
      ctx.beginPath(); ctx.arc(this.pos[0], this.pos[1], this.pen ? 13 : 18, 0, 2 * Math.PI); ctx.stroke();
      if (this.pen) { ctx.fillStyle = C.good; ctx.beginPath(); ctx.arc(this.pos[0], this.pos[1], 5, 0, 2 * Math.PI); ctx.fill(); }
    }
    this.guess();
    this.tickChallenge();
  }

  predict() {
    if (!this.strokes.some((s) => s.length)) { this.probs = null; return; }
    const now = performance.now();
    if (!this.dirty || now - this.lastPred < 80) return;
    this.dirty = false;
    this.lastPred = now;
    this.input = rasterize(this.strokes.filter((s) => s.length), this.big, this.small);
    const r = this.app.sketch.predict(this.input, this.app.xray);
    this.probs = r.probs;
    this.maps = r.maps;
    this.renderBars();
  }

  drawStrokes(ctx) {
    ctx.save();
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    for (const [w, color] of [[16, C.accent], [6, C.white]]) {
      ctx.lineWidth = w;
      ctx.strokeStyle = color;
      ctx.fillStyle = color;
      for (const s of this.strokes) {
        if (!s.length) continue;
        ctx.beginPath();
        ctx.moveTo(s[0][0], s[0][1]);
        if (s.length === 1) { ctx.arc(s[0][0], s[0][1], w / 2, 0, 2 * Math.PI); ctx.fill(); continue; }
        for (const [x, y] of s.slice(1)) ctx.lineTo(x, y);
        ctx.stroke();
      }
    }
    ctx.restore();
  }

  top() {
    const i = this.probs.indexOf(Math.max(...this.probs));
    return [i, this.probs[i]];
  }

  renderBars() {
    if (!this.barsEl) return;
    if (!this.probs) { this.barsEl.innerHTML = `<li class="empty">Draw something to see the guesses.</li>`; return; }
    const cls = this.app.sketch.classes;
    const idx = [...this.probs.keys()].sort((a, b) => this.probs[b] - this.probs[a]).slice(0, 5);
    this.barsEl.innerHTML = idx.map((i, r) => `
      <li class="${r === 0 ? "top" : ""}"><span class="lbl">${cls[i]}</span>
      <span class="bar"><i style="width:${(this.probs[i] * 100).toFixed(1)}%"></i></span>
      <span class="pct">${Math.round(this.probs[i] * 100)}%</span></li>`).join("");
  }

  guess() {
    if (!this.probs || this.pen || this.idleT < GUESS_AFTER) return;
    const [i, p] = this.top();
    if (p < 0.35 || this.guessed) return;
    const name = this.app.sketch.classes[i];
    const phrase = p > 0.6 ? `I think it's ${article(name)} ${name}!` : `Maybe ${article(name)} ${name}?`;
    this.guessed = true;
    this.app.banner(phrase, p > 0.6 ? "good" : "warn");
    this.app.caption(phrase);
    if (!this.challenge) this.app.speak(phrase);
  }

  // ---------------------------------------------------------------- challenge
  toggleChallenge() {
    if (this.challenge) {
      this.challenge = null;
      this.clear();
      this.renderChallenge();
    } else {
      this.score = 0;
      this.newChallenge();
    }
  }

  newChallenge() {
    const cls = this.app.sketch.classes.filter((c) => c !== this.challenge?.target);
    const target = cls[Math.floor(Math.random() * cls.length)];
    this.challenge = { target, start: performance.now() / 1000, done: null };
    this.clear();
    this.app.caption(`Draw ${article(target)} ${target}`);
    this.app.speak(`Draw ${article(target)} ${target}`);
    this.renderChallenge();
  }

  renderChallenge() {
    if (!this.chalEl) return;
    const ch = this.challenge;
    if (!ch) {
      this.chalEl.innerHTML = `<p class="muted">The app names a sketch; draw it before time runs out.</p>
        <button class="btn primary" id="d-start">Start challenge <kbd>G</kbd></button>`;
    } else {
      this.chalEl.innerHTML = `<p class="target">Draw: <b>${ch.target}</b></p>
        <div class="timer"><i id="d-timer"></i></div>
        <p class="row between"><span>Score <b>${this.score}</b></span>
        <button class="btn" id="d-start">Stop <kbd>G</kbd></button></p>`;
      this.timerEl = this.chalEl.querySelector("#d-timer");
    }
    this.chalEl.querySelector("#d-start").onclick = () => this.toggleChallenge();
  }

  tickChallenge() {
    const ch = this.challenge;
    if (!ch) return;
    const now = performance.now() / 1000;
    if (ch.done) {
      if (now - ch.doneAt > 2.5) this.newChallenge();
      return;
    }
    const left = CHALLENGE_SECONDS - (now - ch.start);
    if (this.timerEl) {
      this.timerEl.style.width = `${Math.max(0, left / CHALLENGE_SECONDS) * 100}%`;
      this.timerEl.classList.toggle("low", left < 7);
    }
    if (this.probs) {
      const ti = this.app.sketch.classes.indexOf(ch.target);
      const [i, p] = this.top();
      if (i === ti && p > 0.5) {
        ch.done = "win"; ch.doneAt = now;
        this.score++;
        this.app.banner("Nailed it!", "good");
        this.app.confetti.burst(this.app.W / 2, this.app.H / 2);
        this.app.speak(`Yes! ${ch.target}`);
        this.renderChallenge();
        return;
      }
    }
    if (left <= 0) {
      ch.done = "lose"; ch.doneAt = now;
      this.app.banner(`Time's up! It was ${article(ch.target)} ${ch.target}`, "bad");
    }
  }

  undo() {
    this.strokes.pop();
    this.cur = null;
    this.pen = false;
    this.dirty = true;
    this.guessed = false;
    this.app.banner(null);
    if (!this.strokes.length) { this.probs = null; this.renderBars(); }
  }

  key(e) {
    const k = e.key.toLowerCase();
    if (k === "c") this.clear();
    else if (k === "z" || e.key === "Backspace") this.undo();
    else if (k === "g") this.toggleChallenge();
    else return false;
    if (k === "c") this.renderBars();
    return true;
  }

  // ---------------------------------------------------------------- under the hood
  mountXray(el) {
    el.innerHTML = `
      <div class="xr-row">
        <figure><canvas id="x-in" width="28" height="28" class="pix big"></canvas><figcaption>CNN input, 28×28</figcaption></figure>
        <figure><div class="maps" id="x-maps">${Array.from({ length: 8 }, () => `<canvas width="28" height="28" class="pix"></canvas>`).join("")}</div>
        <figcaption>Conv layer 1: 8 of 32 feature maps</figcaption></figure>
      </div>
      <p class="muted small">${(this.app.sketch.nParams / 1000).toFixed(0)}k parameters, trained in PyTorch on
      ${this.app.sketch.nTrain.toLocaleString()} Quick, Draw! sketches. Validation accuracy
      ${(this.app.sketch.valAcc * 100).toFixed(1)}%. Runs in your browser with TensorFlow.js.</p>`;
    this.xIn = el.querySelector("#x-in");
    this.xMaps = [...el.querySelectorAll("#x-maps canvas")];
  }

  updateXray() {
    if (!this.xIn) return;
    const g = this.xIn.getContext("2d");
    if (!this.input) { g.clearRect(0, 0, 28, 28); return; }
    const img = g.createImageData(28, 28);
    for (let i = 0; i < 784; i++) {
      const v = this.input[i] * 255;
      img.data.set([v, v, v, 255], i * 4);
    }
    g.putImageData(img, 0, 0);
    if (!this.maps) return;
    this.xMaps.forEach((cv, c) => {
      let mx = 1e-6;
      for (let i = 0; i < 784; i++) mx = Math.max(mx, this.maps[i * 8 + c]);
      const im = cv.getContext("2d").createImageData(28, 28);
      for (let i = 0; i < 784; i++) {
        const v = this.maps[i * 8 + c] / mx; // inferno-like ramp
        im.data.set([255 * Math.min(1, v * 1.6), 255 * Math.max(0, v * 1.4 - 0.4), 255 * Math.max(0, 0.5 - Math.abs(v - 0.3)) * 1.4, 255], i * 4);
      }
      cv.getContext("2d").putImageData(im, 0, 0);
    });
  }
}
