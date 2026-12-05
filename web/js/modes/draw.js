// Air Draw: pinch to draw in the air; a CNN guesses the sketch.
import { drawHand, drawStrokes, ramp, ring } from "../draw2d.js";
import { rasterize } from "../sketchnet.js";

const PINCH_DOWN = 0.33, PINCH_UP = 0.5; // hysteresis so the pen doesn't flicker
const CLEAR_HOLD = 1.0;
const GUESS_AFTER = 1.0;
const GAME_SECONDS = 25;
const a = (w) => (/^[aeiou]/.test(w) ? "an" : "a");
const cap = (w) => w[0].toUpperCase() + w.slice(1);

export class DrawMode {
  name = "Air Draw";
  emptyCaption = "Draw something. HandLab will say what it sees.";

  constructor(app) {
    this.app = app;
    this.big = Object.assign(document.createElement("canvas"), { width: 256, height: 256 });
    this.small = Object.assign(document.createElement("canvas"), { width: 28, height: 28 });
    this.game = null;
    this.score = 0;
    this.reset();
  }

  reset() {
    this.strokes = [];
    this.cur = null;
    this.pen = false;
    this.pos = null;
    this.palmT = 0;
    this.idleT = 0;
    this.probs = null;
    this.maps = null;
    this.input = null;
    this.dirty = false;
    this.guessed = false;
    this.lastPred = 0;
    this.renderGuess();
  }

  wantsHandPrompt() { return !this.strokes.length; }

  hint() {
    if (this.pen) return null;
    if (!this.strokes.length) return "Pinch your thumb and index finger to draw";
    if (this.guessed && !this.game) return "Hold up an open palm to clear";
    return null;
  }

  pipeline() {
    return ["The camera finds 21 points on your hand.",
      "Pinching puts the pen down. Your fingertip draws.",
      "The drawing is shrunk to a 28 × 28 picture.",
      `A convolutional network scores the ${this.app.sketch.classes.length} things it knows.`];
  }

  // ---------------------------------------------------------------- rail
  mount(panel) {
    const names = this.app.sketch.classes;
    panel.innerHTML = `
      <section>
        <h2>Guess</h2>
        <div id="d-guess" class="guess"></div>
        <div class="actions">
          <button class="btn btn-line" id="d-undo">Undo <kbd>Z</kbd></button>
          <button class="btn btn-line" id="d-clear">Clear <kbd>C</kbd></button>
        </div>
      </section>
      <section id="d-game"></section>
      <details class="known">
        <summary>What it can recognize</summary>
        <p>${names.slice(0, -1).map(cap).join(", ")} and ${names[names.length - 1]}.</p>
      </details>`;
    panel.querySelector("#d-undo").onclick = () => this.undo();
    panel.querySelector("#d-clear").onclick = () => this.clear();
    this.guessEl = panel.querySelector("#d-guess");
    this.gameEl = panel.querySelector("#d-game");
    this.renderGuess();
    this.renderGame();
  }

  unmount() {
    this.game = null;
    this.reset();
    this.app.progress(null);
  }

  clear() {
    this.reset();
    if (this.game) this.app.caption(`Draw ${a(this.game.target)} ${this.game.target}`, { quiet: true });
  }

  undo() {
    this.strokes.pop();
    this.cur = null;
    this.pen = false;
    this.dirty = true;
    this.guessed = false;
    if (!this.strokes.length) this.reset();
  }

  renderGuess() {
    const el = this.guessEl;
    if (!el) return;
    if (!this.probs) {
      el.innerHTML = `<p class="empty-note">Pinch your thumb and index finger and draw in the air. The guess updates as you draw.</p>`;
      return;
    }
    const cls = this.app.sketch.classes;
    const idx = [...this.probs.keys()].sort((x, y) => this.probs[y] - this.probs[x]).slice(0, 3);
    const pct = (i) => `${Math.round(this.probs[i] * 100)}%`;
    el.innerHTML = `<p class="guess-top">${cls[idx[0]]}</p>
      <p class="guess-sure">${pct(idx[0])} sure</p>
      <ul class="guess-rest">${idx.slice(1).map((i) => `<li><span>${cap(cls[i])}</span><span>${pct(i)}</span></li>`).join("")}</ul>`;
  }

  // ---------------------------------------------------------------- frame
  update(hands, dt, ctx) {
    const hand = hands[0];
    const live = this.app.pal.live;
    this.idleT += dt;
    if (hand) {
      const tip = [(hand.px[4][0] + hand.px[8][0]) / 2, (hand.px[4][1] + hand.px[8][1]) / 2];
      this.pos = this.pos ? [0.5 * this.pos[0] + 0.5 * tip[0], 0.5 * this.pos[1] + 0.5 * tip[1]] : tip;
      if (!this.pen && hand.pinch < PINCH_DOWN) {
        this.pen = true;
        this.cur = [];
        this.strokes.push(this.cur);
        this.guessed = false;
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
      // hold an open palm to clear
      if (hand.extended.every(Boolean) && hand.pinch > 0.9 && this.strokes.length) {
        this.palmT += dt;
        ring(ctx, hand.px[9][0], hand.px[9][1], 46, this.palmT / CLEAR_HOLD, "#fff");
        if (this.palmT >= CLEAR_HOLD) this.clear();
      } else {
        this.palmT = 0;
      }
      drawHand(ctx, hand.px, { color: "rgba(255,255,255,0.55)", width: 2.5 });
    } else {
      this.pen = false;
      this.cur = null;
      this.pos = null;
    }

    this.predict();
    drawStrokes(ctx, this.strokes, live);
    if (this.pos) {
      ctx.save();
      ctx.shadowColor = "rgba(0,0,0,0.35)";
      ctx.shadowBlur = 6;
      ctx.lineWidth = 3;
      ctx.strokeStyle = "#fff";
      ctx.beginPath(); ctx.arc(this.pos[0], this.pos[1], this.pen ? 11 : 16, 0, 2 * Math.PI); ctx.stroke();
      if (this.pen) { ctx.fillStyle = live; ctx.beginPath(); ctx.arc(this.pos[0], this.pos[1], 7, 0, 2 * Math.PI); ctx.fill(); }
      ctx.restore();
    }
    this.guess();
    this.tickGame();
  }

  predict() {
    if (!this.strokes.some((s) => s.length)) return;
    const now = performance.now();
    if (!this.dirty || now - this.lastPred < 80) return;
    this.dirty = false;
    this.lastPred = now;
    this.input = rasterize(this.strokes.filter((s) => s.length), this.big, this.small);
    const r = this.app.sketch.predict(this.input, this.app.xray);
    this.probs = r.probs;
    this.maps = r.maps;
    this.renderGuess();
  }

  top() {
    const i = this.probs.indexOf(Math.max(...this.probs));
    return [this.app.sketch.classes[i], this.probs[i]];
  }

  guess() {
    if (this.game || !this.probs || this.pen || this.idleT < GUESS_AFTER || this.guessed) return;
    const [name, p] = this.top();
    if (p < 0.35) return;
    this.guessed = true;
    const phrase = p > 0.6 ? `That's ${a(name)} ${name}.` : `Maybe ${a(name)} ${name}?`;
    this.app.caption(phrase);
    this.app.speak(phrase);
  }

  // ---------------------------------------------------------------- drawing game
  toggleGame() {
    if (this.game) {
      this.game = null;
      this.app.progress(null);
      this.reset();
      this.app.caption("", { quiet: true });
      this.renderGame();
    } else {
      this.score = 0;
      this.nextRound();
    }
  }

  nextRound() {
    const pool = this.app.sketch.classes.filter((c) => c !== this.game?.target);
    const target = pool[Math.floor(Math.random() * pool.length)];
    this.game = { target, start: performance.now() / 1000, done: null };
    this.reset();
    const say = `Draw ${a(target)} ${target}`;
    this.app.caption(say);
    this.app.speak(say);
    this.renderGame();
  }

  renderGame() {
    const el = this.gameEl;
    if (!el) return;
    const g = this.game;
    el.innerHTML = g ? `
      <h2>Drawing game</h2>
      <p class="game-target">Draw ${a(g.target)} ${g.target}</p>
      <p class="game-meta" id="d-meta"></p>
      <div class="actions"><button class="btn btn-line" id="d-game-btn">Stop game <kbd>G</kbd></button></div>` : `
      <h2>Drawing game</h2>
      <p class="sub">HandLab names something. Draw it within ${GAME_SECONDS} seconds.</p>
      <div class="actions"><button class="btn btn-ink" id="d-game-btn">Start drawing game <kbd>G</kbd></button></div>`;
    el.querySelector("#d-game-btn").onclick = () => this.toggleGame();
    this.metaEl = el.querySelector("#d-meta");
  }

  tickGame() {
    const g = this.game;
    if (!g) return;
    const now = performance.now() / 1000;
    if (g.done) {
      if (now - g.doneAt > 2.4) this.nextRound();
      return;
    }
    const left = GAME_SECONDS - (now - g.start);
    this.app.progress(left / GAME_SECONDS);
    if (this.metaEl) {
      const t = `${this.score} drawn so far. ${Math.max(0, Math.ceil(left))} seconds left.`;
      if (this.metaEl.textContent !== t) this.metaEl.textContent = t;
    }
    if (this.probs) {
      const [name, p] = this.top();
      if (name === g.target && p > 0.5) {
        g.done = "win"; g.doneAt = now;
        this.score++;
        this.app.caption(`Yes, that's ${a(name)} ${name}.`);
        this.app.speak(`Yes, ${name}!`);
        return;
      }
    }
    if (left <= 0) {
      g.done = "lose"; g.doneAt = now;
      this.app.caption(`Time's up. It was ${a(g.target)} ${g.target}.`);
    }
  }

  key(e) {
    const k = e.key.toLowerCase();
    if (k === "c") this.clear();
    else if (k === "z" || e.key === "Backspace") this.undo();
    else if (k === "g") this.toggleGame();
    else return false;
    return true;
  }

  // ---------------------------------------------------------------- how it works
  mountXray(el) {
    const net = this.app.sketch;
    el.innerHTML = `
      <figure class="pair">
        <canvas id="x-in" width="28" height="28" class="pix in"></canvas>
        <div class="maps" id="x-maps">${Array.from({ length: 8 }, () => `<canvas width="28" height="28" class="pix"></canvas>`).join("")}</div>
      </figure>
      <p class="note" style="margin-top:8px">Left: the picture the network sees. Right: 8 of the 32 patterns its first layer detects.</p>
      <p class="note" style="margin-top:12px">${(net.nParams / 1000).toFixed(0)}k parameters, trained in PyTorch on ${net.nTrain.toLocaleString()} sketches from Google's Quick, Draw! It's right ${(net.valAcc * 100).toFixed(0)}% of the time on sketches it never saw.</p>`;
    this.xIn = el.querySelector("#x-in");
    this.xMaps = [...el.querySelectorAll("#x-maps canvas")];
  }

  updateXray() {
    if (!this.xIn?.isConnected) return;
    if (this.input && !this.maps) this.maps = this.app.sketch.predict(this.input, true).maps; // panel just opened
    const color = ramp(this.app.pal);
    const paint = (cv, get) => {
      const g = cv.getContext("2d");
      const im = g.createImageData(28, 28);
      for (let i = 0; i < 784; i++) { const [r, gg, b] = color(get(i)); im.data.set([r, gg, b, 255], i * 4); }
      g.putImageData(im, 0, 0);
    };
    paint(this.xIn, (i) => (this.input ? this.input[i] : 0));
    this.xMaps.forEach((cv, c) => {
      let mx = 1e-6;
      if (this.maps) for (let i = 0; i < 784; i++) mx = Math.max(mx, this.maps[i * 8 + c]);
      paint(cv, (i) => (this.maps ? this.maps[i * 8 + c] / mx : 0));
    });
  }
}
