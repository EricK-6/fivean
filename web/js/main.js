// fivean web app: start page, camera, tracking loop, captions and speech.
// Heavy libraries (TensorFlow.js, MediaPipe) load only after "Turn on camera".
import { readPalette } from "./draw2d.js";
import { HAND_DRAW_SECONDS, handSVG } from "./handpose.js";
import { MARK, icons } from "./icons.js";
import { DrawMode } from "./modes/draw.js";
import { SignMode } from "./modes/sign.js";
import { TeachMode } from "./modes/teach.js";

const MODE_IDS = ["sign", "teach", "draw"];
/** Saved mode: an id, or a number from before Sign Alphabet existed (0 was Air Draw, 1 Teach It Live). */
const savedMode = (v) => Math.max(0, MODE_IDS.indexOf(typeof v === "number" ? ["draw", "teach"][v] : v));

const $ = (s) => document.querySelector(s);
const store = {
  get: (k, d) => { try { return JSON.parse(localStorage.getItem(k)) ?? d; } catch { return d; } },
  set: (k, v) => { try { localStorage.setItem(k, JSON.stringify(v)); } catch { /* private mode: settings won't persist */ } },
};
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;

// ------------------------------------------------------------------ start page
function startPage() {
  document.querySelectorAll("[data-mark]").forEach((el) => el.insertAdjacentHTML("afterbegin", MARK));
  $("[data-lock]").insertAdjacentHTML("afterbegin",
    `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" aria-hidden="true"><rect x="5" y="11" width="14" height="9" rx="2"/><path d="M8 11V8a4 4 0 0 1 8 0v3"/></svg>`);
  document.querySelectorAll("[data-hand]").forEach((el) => (el.innerHTML = handSVG()));
  const hero = $("#hero-hand");
  hero.innerHTML = handSVG({ animate: !reducedMotion });
  hero.classList.toggle("drawing", !reducedMotion);
  // after the hand is drawn, it "says" hello
  const word = "Hello.";
  const el = $("#hero-word");
  if (reducedMotion) { el.textContent = word; return; }
  setTimeout(() => {
    let i = 0;
    const t = setInterval(() => { el.textContent = word.slice(0, ++i); if (i >= word.length) clearInterval(t); }, 110);
  }, HAND_DRAW_SECONDS * 1000);
}

// ------------------------------------------------------------------ app
class App {
  constructor() {
    this.$ = $;
    this.video = $("#video");
    this.canvas = $("#overlay");
    this.ctx = this.canvas.getContext("2d");
    this.hands = [];
    this.voice = store.get("fivean.voice", true);
    this.xray = false;
    this.modeIdx = 0;
    this.noHandT = 0;
    this.fps = 0;
    this.frame = 0;
    this.last = performance.now();
    this.lastVideoTime = -1;
    this.pal = readPalette();
    matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { this.pal = readPalette(); this.renderXray(); });
    this.bindUI();
  }

  async start() {
    const btn = $("#start-btn");
    const status = $("#start-status");
    const say = (t, error = false) => { status.textContent = t; status.classList.toggle("error", error); };
    btn.disabled = true;
    try {
      if (!navigator.mediaDevices?.getUserMedia) throw Object.assign(new Error(), { name: "Unsupported" });
      say("Waiting for camera permission…");
      await this.openCamera(store.get("fivean.camera", null));
      say("Loading hand tracking. The first time takes a few seconds…");
      const [tf, { Tracker }, { SketchNet }, { AslNet }] = await Promise.all([
        import("../vendor/tf.fesm.min.js"), import("./tracker.js"), import("./sketchnet.js"), import("./aslnet.js")]);
      this.tf = tf;
      await tf.setBackend("webgl").catch(() => tf.setBackend("cpu"));
      await tf.ready();
      [this.tracker, this.sketch, this.asl] = await Promise.all([Tracker.create("."), SketchNet.load(tf, "models"),
        AslNet.load("models"), document.fonts.load("500 30px Newsreader")]);
      this.modes = [new SignMode(this), new TeachMode(this), new DrawMode(this)];
      this.renderTabs();
      $("#start").hidden = true;
      $("#app").hidden = false;
      this.switchMode(savedMode(store.get("fivean.mode", "sign")), true);
      await this.listCameras();
      requestAnimationFrame((t) => this.loop(t));
    } catch (e) {
      console.error(e);
      say(this.explain(e), true);
      btn.disabled = false;
      btn.textContent = "Try again";
    }
  }

  explain(e) {
    switch (e?.name) {
      case "NotAllowedError":
      case "SecurityError":
        return "Camera access is blocked. Allow it from the camera icon in the address bar, then press Try again.";
      case "NotFoundError":
      case "OverconstrainedError":
        return "No camera found. Connect a webcam, then press Try again.";
      case "NotReadableError":
        return "Another app is using the camera. Close it, then press Try again.";
      case "Unsupported":
        return "This browser can't use the camera. Open fivean in Chrome, Edge or Safari.";
      default:
        return `Couldn't start fivean: ${e?.message || e}. Reload the page to try again.`;
    }
  }

  async openCamera(deviceId) {
    this.stream?.getTracks().forEach((t) => t.stop());
    const video = { width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 } };
    if (deviceId) video.deviceId = { exact: deviceId };
    try {
      this.stream = await navigator.mediaDevices.getUserMedia({ video, audio: false });
    } catch (e) {
      if (!deviceId || e.name === "NotAllowedError") throw e;
      delete video.deviceId; // the saved camera is gone: use the default one
      this.stream = await navigator.mediaDevices.getUserMedia({ video, audio: false });
    }
    this.video.srcObject = this.stream;
    await this.video.play();
    await new Promise((r) => (this.video.videoWidth ? r() : this.video.addEventListener("loadedmetadata", r, { once: true })));
    this.W = this.canvas.width = this.video.videoWidth;
    this.H = this.canvas.height = this.video.videoHeight;
    $("#stage").style.setProperty("--ar", (this.W / this.H).toFixed(4));
  }

  async listCameras() {
    const cams = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "videoinput");
    const sel = $("#camera");
    const current = this.stream.getVideoTracks()[0]?.getSettings().deviceId;
    sel.innerHTML = cams.map((c, i) => `<option value="${c.deviceId}" ${c.deviceId === current ? "selected" : ""}>${c.label || `Camera ${i + 1}`}</option>`).join("");
    sel.parentElement.hidden = cams.length < 2;
    // Prefer the laptop's own camera over a phone (Continuity Camera) unless the user picked one.
    if (!store.get("fivean.camera", null) && cams.length > 1) {
      const builtIn = cams.find((c) => /facetime|built-in|integrated/i.test(c.label));
      if (builtIn && builtIn.deviceId !== current) {
        await this.openCamera(builtIn.deviceId);
        sel.value = builtIn.deviceId;
      }
    }
  }

  // ---------------------------------------------------------------- loop
  loop(now) {
    requestAnimationFrame((t) => this.loop(t));
    if (this.video.readyState < 2 || this.video.currentTime === this.lastVideoTime) return;
    this.lastVideoTime = this.video.currentTime;
    const dt = Math.min((now - this.last) / 1000, 0.25); // capped so a paused tab doesn't jump timers
    this.last = now;
    this.fps = this.fps ? 0.9 * this.fps + 0.1 / Math.max(dt, 1e-3) : 1 / Math.max(dt, 1e-3);

    try { this.hands = this.tracker.detect(this.video); } catch (e) { console.error(e); this.hands = []; }
    this.noHandT = this.hands.length ? 0 : this.noHandT + dt;
    this.ctx.clearRect(0, 0, this.W, this.H);
    this.mode.update(this.hands, dt, this.ctx);

    const busy = !!$("#center").innerHTML;
    $("#hand-prompt").hidden = !(this.noHandT > 2.5 && this.mode.wantsHandPrompt() && !busy);
    const hint = busy || !this.hands.length ? null : this.mode.hint?.();
    const hintEl = $("#stage-hint");
    if ((hint || "") !== hintEl.textContent) hintEl.textContent = hint || "";
    hintEl.hidden = !hint;

    if (++this.frame % 30 === 0) this.checkLight();
    if (this.xray && this.frame % 6 === 0) {
      this.mode.updateXray();
      $("#x-stats").textContent = `Hand tracking takes ${this.tracker.latencyMs.toFixed(0)} ms per frame on the ${this.tracker.device}, at ${Math.round(this.fps)} frames per second.`;
    }
  }

  checkLight() {
    if (!this.lightCanvas) this.lightCanvas = Object.assign(document.createElement("canvas"), { width: 32, height: 18 });
    const g = this.lightCanvas.getContext("2d", { willReadFrequently: true });
    g.drawImage(this.video, 0, 0, 32, 18);
    const d = g.getImageData(0, 0, 32, 18).data;
    let s = 0;
    for (let i = 0; i < d.length; i += 4) s += d[i] + d[i + 1] + d[i + 2];
    $("#low-light").hidden = s / (d.length / 4) / 3 > 55;
  }

  // ---------------------------------------------------------------- modes
  get mode() { return this.modes[this.modeIdx]; }

  renderTabs() {
    const nav = $("#tabs");
    nav.insertAdjacentHTML("beforeend", this.modes.map((m, i) =>
      `<button role="tab" data-i="${i}" aria-selected="false">${m.name}</button>`).join(""));
    nav.querySelectorAll("button").forEach((b) => (b.onclick = () => this.switchMode(+b.dataset.i)));
  }

  switchMode(i, first = false) {
    i = Math.max(0, Math.min(this.modes.length - 1, i | 0));
    if (!first && i === this.modeIdx) return;
    if (!first) this.mode.unmount?.();
    this.modeIdx = i;
    store.set("fivean.mode", MODE_IDS[i]);
    this.center(null);
    this.recording(false);
    this.progress(null);
    this.caption("", { quiet: true });
    $("#caption-prev").textContent = "";
    $("#tabs").querySelectorAll("button").forEach((b, j) => b.setAttribute("aria-selected", String(j === i)));
    this.placeThumb();
    $("#caption").dataset.empty = this.mode.emptyCaption;
    this.mode.mount($("#panel"));
    this.renderXray();
  }

  placeThumb() {
    const tab = $("#tabs").querySelectorAll("button")[this.modeIdx];
    const thumb = $("#tabs .seg-thumb");
    thumb.style.width = `${tab.offsetWidth}px`;
    thumb.style.transform = `translateX(${tab.offsetLeft}px)`;
  }

  renderXray() {
    if (!this.modes) return;
    $("#xray").hidden = !this.xray;
    $("#xray-btn").setAttribute("aria-pressed", String(this.xray));
    if (!this.xray) return;
    $("#pipeline").innerHTML = this.mode.pipeline().map((s) => `<li>${s}</li>`).join("");
    this.mode.mountXray($("#xray-body"));
    this.mode.updateXray();
  }

  // ---------------------------------------------------------------- what the user sees and hears
  /** quiet: update in place (typing) instead of moving the old line up. typing: show a cursor. */
  caption(text, { quiet = false, typing = false } = {}) {
    const now = $("#caption");
    now.classList.toggle("typing", typing);
    if (text === now.textContent) return;
    if (now.textContent && !quiet) $("#caption-prev").textContent = now.textContent;
    now.textContent = text;
    now.classList.remove("new");
    if (text && !quiet) {
      void now.offsetWidth; // restart the entrance animation
      now.classList.add("new");
    }
    $("#show-btn").hidden = !text;
    if ($("#show").open) $("#show-text").textContent = text;
  }

  speak(text) {
    if (!this.voice || !("speechSynthesis" in window) || !text) return;
    speechSynthesis.cancel();
    const u = new SpeechSynthesisUtterance(text);
    const sp = $("#speaking");
    u.onstart = () => (sp.hidden = false);
    u.onend = u.onerror = () => (sp.hidden = true);
    speechSynthesis.speak(u);
  }

  center(html) {
    const el = $("#center");
    if ((html || "") !== el.innerHTML) el.innerHTML = html || "";
  }

  recording(on, text = "") {
    $("#stage").classList.toggle("rec", on);
    const chip = $("#rec-chip");
    chip.hidden = !on;
    if (on) chip.textContent = text;
  }

  /** Thin line along the bottom of the stage (recording time, game timer). null hides it. */
  progress(frac, kind = "") {
    const el = $("#stage-progress");
    el.hidden = frac == null;
    if (frac == null) return;
    el.className = `stage-progress ${kind}`;
    el.firstElementChild.style.width = `${Math.max(0, Math.min(1, frac)) * 100}%`;
  }

  toast(text, kind = "", ms = 3200) {
    const el = Object.assign(document.createElement("div"), { className: `toast ${kind}`, textContent: text });
    $("#toasts").prepend(el);
    setTimeout(() => el.classList.add("out"), ms);
    setTimeout(() => el.remove(), ms + 400);
  }

  showCaption() {
    const text = $("#caption").textContent;
    if (!text) return;
    $("#show-text").textContent = text;
    $("#show").showModal();
  }

  // ---------------------------------------------------------------- wiring
  bindUI() {
    $("#start-btn").onclick = () => this.start();
    const vb = $("#voice-btn");
    const syncVoice = () => {
      vb.setAttribute("aria-pressed", String(this.voice));
      vb.innerHTML = `${this.voice ? icons.voiceOn : icons.voiceOff}<span class="label">${this.voice ? "Voice on" : "Voice off"}</span>`;
    };
    syncVoice();
    vb.onclick = () => {
      this.voice = !this.voice;
      store.set("fivean.voice", this.voice);
      syncVoice();
      if (!this.voice) { speechSynthesis?.cancel(); $("#speaking").hidden = true; }
    };
    $("#xray-btn").innerHTML = `${icons.layers}<span class="label">How it works</span>`;
    $("#xray-btn").onclick = () => { this.xray = !this.xray; this.renderXray(); };
    $("#help-btn").innerHTML = icons.help;
    $("#help-btn").onclick = () => $("#help").showModal();
    $("#show-btn").innerHTML = icons.expand;
    $("#show-btn").onclick = () => this.showCaption();
    $("#speaking").innerHTML = icons.speaking;
    $("#show").onclick = () => $("#show").close();
    $("#camera").onchange = async (e) => { store.set("fivean.camera", e.target.value); await this.openCamera(e.target.value); };
    addEventListener("resize", () => this.modes && this.placeThumb());

    document.addEventListener("keydown", (e) => {
      if (!this.modes || e.metaKey || e.ctrlKey || e.altKey) return;
      const tag = document.activeElement?.tagName;
      if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA" || $("#help").open || $("#show").open) return;
      if (tag === "BUTTON" && (e.key === "Enter" || e.key === " ")) return; // let the focused button act
      if (this.mode.key(e)) { e.preventDefault(); return; }
      const k = e.key.toLowerCase();
      if (k === "1" || k === "2" || k === "3") this.switchMode(+k - 1);
      else if (k === "x") $("#xray-btn").click();
      else if (k === "v") $("#voice-btn").click();
      else if (k === "s") this.showCaption();
      else if (k === "h" || k === "?") $("#help").showModal();
      else return;
      e.preventDefault();
    });
  }
}

// Before the rename, settings and taught gestures were saved under "handlab.*".
// Storage is shared across the whole github.io site, so carry them over once.
function migrateStorage() {
  try {
    for (const key of ["teach.v1", "voice", "camera", "mode"]) {
      const old = localStorage.getItem(`handlab.${key}`);
      if (old === null) continue;
      if (localStorage.getItem(`fivean.${key}`) === null) localStorage.setItem(`fivean.${key}`, old);
      localStorage.removeItem(`handlab.${key}`);
    }
  } catch { /* storage blocked: nothing to carry over */ }
}

migrateStorage();
startPage();
window.fivean = new App();
