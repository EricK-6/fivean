// HandLab web app shell: camera, hand tracking loop, tabs, captions, speech, overlays.
import * as tf from "../vendor/tf.fesm.min.js";
import { Confetti } from "./draw2d.js";
import { DrawMode } from "./modes/draw.js";
import { TeachMode } from "./modes/teach.js";
import { SketchNet } from "./sketchnet.js";
import { Tracker } from "./tracker.js";

const $ = (s) => document.querySelector(s);
const store = {
  get: (k, d) => { try { return JSON.parse(localStorage.getItem(k)) ?? d; } catch { return d; } },
  set: (k, v) => { try { localStorage.setItem(k, JSON.stringify(v)); } catch { /* ignore */ } },
};

class App {
  constructor() {
    this.$ = $;
    this.tf = tf;
    this.video = $("#video");
    this.canvas = $("#overlay");
    this.ctx = this.canvas.getContext("2d");
    this.confetti = new Confetti();
    this.hands = [];
    this.voice = store.get("handlab.voice", true);
    this.xray = false;
    this.modeIdx = 0;
    this.noHandT = 0;
    this.fps = 0;
    this.frame = 0;
    this.last = performance.now();
    this.lastVideoTime = -1;
    this.bright = document.createElement("canvas");
    this.bright.width = 32; this.bright.height = 18;
    this.bindUI();
  }

  // ---------------------------------------------------------------- startup
  async start() {
    const btn = $("#start-btn");
    btn.disabled = true;
    const step = (t) => { $("#start-status").textContent = t; };
    try {
      if (!navigator.mediaDevices?.getUserMedia) throw new Error("This browser can't access a camera. Try Chrome, Edge or Safari.");
      step("Asking for camera access…");
      await this.openCamera(store.get("handlab.camera", null));
      step("Loading hand tracking…");
      await tf.setBackend("webgl").catch(() => tf.setBackend("cpu"));
      await tf.ready();
      const [tracker, sketch] = await Promise.all([Tracker.create("."), SketchNet.load(tf, "models")]);
      this.tracker = tracker;
      this.sketch = sketch;
      this.modes = [new DrawMode(this), new TeachMode(this)];
      this.renderTabs();
      this.switchMode(store.get("handlab.mode", 0));
      await this.listCameras();
      $("#start").hidden = true;
      $("#app").hidden = false;
      $("#status-device").textContent = `tracking on ${tracker.device} · models on ${tf.getBackend().toUpperCase()}`;
      requestAnimationFrame((t) => this.loop(t));
    } catch (e) {
      console.error(e);
      const denied = e && (e.name === "NotAllowedError" || e.name === "SecurityError");
      step(denied
        ? "Camera access was blocked. Click the camera icon in the address bar, allow it, then try again."
        : `Couldn't start: ${e.message || e}`);
      btn.disabled = false;
      btn.textContent = "Try again";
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
      delete video.deviceId; // saved camera is gone: fall back to the default
      this.stream = await navigator.mediaDevices.getUserMedia({ video, audio: false });
    }
    this.video.srcObject = this.stream;
    await this.video.play();
    await new Promise((r) => (this.video.videoWidth ? r() : this.video.addEventListener("loadedmetadata", r, { once: true })));
    this.W = this.canvas.width = this.video.videoWidth;
    this.H = this.canvas.height = this.video.videoHeight;
    $("#stage").style.aspectRatio = `${this.W} / ${this.H}`;
  }

  async listCameras() {
    const cams = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "videoinput");
    const sel = $("#camera");
    const current = this.stream.getVideoTracks()[0]?.getSettings().deviceId;
    sel.innerHTML = cams.map((c, i) => `<option value="${c.deviceId}" ${c.deviceId === current ? "selected" : ""}>${c.label || `Camera ${i + 1}`}</option>`).join("");
    sel.parentElement.hidden = cams.length < 2;
    // Prefer the laptop's built-in camera over a phone (e.g. Continuity Camera), unless the user chose one.
    if (!store.get("handlab.camera", null) && cams.length > 1) {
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
    const dt = Math.min((now - this.last) / 1000, 0.1);
    this.last = now;
    this.fps = this.fps ? 0.9 * this.fps + 0.1 / Math.max(dt, 1e-3) : 1 / Math.max(dt, 1e-3);

    try {
      this.hands = this.tracker.detect(this.video);
    } catch (e) {
      console.error(e);
      this.hands = [];
    }
    this.noHandT = this.hands.length ? 0 : this.noHandT + dt;
    const ctx = this.ctx;
    ctx.clearRect(0, 0, this.W, this.H);
    this.mode.update(this.hands, dt, ctx);
    this.confetti.draw(ctx, dt);
    $("#hand-prompt").hidden = !(this.noHandT > 3 && this.mode.wantsHandPrompt() && !$("#center").innerHTML);

    if (++this.frame % 30 === 0) this.checkLight();
    if (this.frame % 6 === 0) {
      $("#status-fps").textContent = `${Math.round(this.fps)} fps`;
      if (this.xray) {
        this.mode.updateXray();
        $("#x-latency").textContent = `hand tracking ${this.tracker.latencyMs.toFixed(0)} ms on ${this.tracker.device}`;
      }
    }
  }

  checkLight() {
    const g = this.bright.getContext("2d", { willReadFrequently: true });
    g.drawImage(this.video, 0, 0, 32, 18);
    const d = g.getImageData(0, 0, 32, 18).data;
    let s = 0;
    for (let i = 0; i < d.length; i += 4) s += d[i] + d[i + 1] + d[i + 2];
    $("#low-light").hidden = s / (d.length / 4) / 3 > 55;
  }

  // ---------------------------------------------------------------- modes
  get mode() { return this.modes[this.modeIdx]; }

  renderTabs() {
    $("#tabs").innerHTML = this.modes.map((m, i) =>
      `<button role="tab" data-i="${i}"><span class="num">${i + 1}</span>${m.name}</button>`).join("");
    $("#tabs").querySelectorAll("button").forEach((b) => (b.onclick = () => this.switchMode(+b.dataset.i)));
  }

  switchMode(i) {
    i = Math.max(0, Math.min(this.modes.length - 1, i | 0));
    if (this.mode && i === this.modeIdx && $("#panel").childElementCount) return;
    this.mode?.unmount?.();
    this.modeIdx = i;
    store.set("handlab.mode", i);
    this.banner(null);
    this.center(null);
    $("#caption").textContent = "";
    $("#tabs").querySelectorAll("button").forEach((b, j) => b.setAttribute("aria-selected", String(j === i)));
    $("#tagline").textContent = this.mode.tagline;
    $("#hints").innerHTML = this.mode.hints.map(([k, l]) => `<span><kbd>${k}</kbd>${l}</span>`).join("");
    this.mode.mount($("#panel"));
    this.renderXray();
  }

  renderXray() {
    $("#xray").hidden = !this.xray;
    $("#xray-btn").setAttribute("aria-pressed", String(this.xray));
    if (!this.xray) return;
    $("#pipeline").innerHTML = this.mode.pipeline().map(([a, b]) => `<li><b>${a}</b><span>${b}</span></li>`).join("");
    this.mode.mountXray($("#xray-body"));
  }

  // ---------------------------------------------------------------- feedback
  speak(text) {
    if (!this.voice || !("speechSynthesis" in window) || !text) return;
    speechSynthesis.cancel();
    const u = new SpeechSynthesisUtterance(text);
    u.rate = 1.0;
    speechSynthesis.speak(u);
  }

  caption(text) {
    const el = $("#caption");
    el.textContent = text;
    el.classList.remove("flash");
    void el.offsetWidth; // restart the highlight animation
    el.classList.add("flash");
  }

  banner(text, kind = "good") {
    const el = $("#banner");
    if (!text) { el.hidden = true; return; }
    el.textContent = text;
    el.className = `banner ${kind}`;
    el.hidden = false;
  }

  center(html) {
    const el = $("#center");
    if ((html || "") !== el.innerHTML) el.innerHTML = html || "";
  }

  toast(text, kind = "good", ms = 3000) {
    const el = document.createElement("div");
    el.className = `toast ${kind}`;
    el.textContent = text;
    el.setAttribute("role", "status");
    $("#toasts").prepend(el);
    setTimeout(() => el.classList.add("out"), ms);
    setTimeout(() => el.remove(), ms + 400);
  }

  // ---------------------------------------------------------------- UI wiring
  bindUI() {
    $("#start-btn").onclick = () => this.start();
    const vb = $("#voice-btn");
    const syncVoice = () => { vb.setAttribute("aria-pressed", String(this.voice)); vb.querySelector("span").textContent = this.voice ? "Voice on" : "Voice off"; };
    syncVoice();
    vb.onclick = () => { this.voice = !this.voice; store.set("handlab.voice", this.voice); syncVoice(); if (!this.voice) speechSynthesis?.cancel(); };
    $("#xray-btn").onclick = () => { this.xray = !this.xray; this.renderXray(); };
    $("#help-btn").onclick = () => $("#help").showModal();
    $("#help-close").onclick = () => $("#help").close();
    $("#camera").onchange = async (e) => {
      store.set("handlab.camera", e.target.value);
      await this.openCamera(e.target.value);
    };
    document.addEventListener("keydown", (e) => {
      if (!this.modes || e.metaKey || e.ctrlKey || e.altKey) return;
      const tag = document.activeElement?.tagName;
      if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA" || $("#help").open) return;
      if (this.mode.key(e)) { e.preventDefault(); return; }
      const k = e.key.toLowerCase();
      if (k === "1" || k === "2") this.switchMode(+k - 1);
      else if (k === "x") $("#xray-btn").click();
      else if (k === "v") $("#voice-btn").click();
      else if (k === "h" || k === "?") $("#help").showModal();
      else return;
      e.preventDefault();
    });
  }
}

window.handlab = new App();
