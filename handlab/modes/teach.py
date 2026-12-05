"""Mode 2: teach the network new gestures, static or moving, live in seconds."""
import time
from collections import deque

import numpy as np
import torch

from .. import ui
from ..models import GestureGRU
from ..training import BackgroundTrainer, embedding_map, train_classifier
from .base import EmbeddingMap, Mode, class_color, loss_curve, speak

T = 12                # frames per window the GRU looks at (~0.4 s)
COUNTDOWN = 2.0
REC_SECONDS = 4.0
MAX_CLASSES = 8
CONF = 0.6
DEFAULT_NAMES = ["Peace", "Thumbs up", "Wave", "Rock on", "OK", "Point", "Call me", "Fist"]


class TeachMode(Mode):
    name = "Teach It Live"
    tagline = "Show a gesture. The network learns it in seconds."
    keys = [("N", "new gesture"), ("A", "add samples to last"), ("Bksp", "remove last gesture"),
            ("R", "reset all"), ("S", "speak predictions")]
    hints = [("N", "new gesture"), ("A", "add samples"), ("Bksp", "remove last"), ("R", "reset"),
             ("S", "voice")]

    def __init__(self, app):
        super().__init__(app)
        self.trainer = BackgroundTrainer()
        self.reset()
        self.speak_on = True

    def reset(self):
        self.classes = []          # list of {"name", "segments": [np.ndarray (n, 63)]}
        self.model = None
        self.emap = None
        self.state = "idle"        # idle | countdown | rec | naming
        self.t = 0.0
        self.target = None
        self.seg = []
        self.name_buf = ""
        self.buf = deque(maxlen=T)
        self.probs = None
        self.last_spoken = (None, 0.0)
        self.stable = (None, 0.0)
        self._new_flag = False

    def wants_hand_prompt(self):
        # before 2 gestures exist the intro panel already explains what to do
        return self.state == "idle" and not self.trainer.running and self.model is not None

    # ---------------------------------------------------------------- data
    def _windows(self):
        X, y = [], []
        for ci, c in enumerate(self.classes):
            for s in c["segments"]:
                if len(s) < T:
                    s = np.concatenate([np.repeat(s[:1], T - len(s), 0), s])
                for k in range(0, len(s) - T + 1):
                    X.append(s[k:k + T])
                    y.append(ci)
        return np.stack(X).astype(np.float32), np.array(y, np.int64)

    def _start_training(self):
        if len(self.classes) < 2:
            return
        X, y = self._windows()
        n = len(self.classes)
        names = [c["name"] for c in self.classes]

        def job(progress):
            model = GestureGRU(n)
            # balance classes by oversampling to the largest
            counts = np.bincount(y, minlength=n)
            idx = np.concatenate([np.random.default_rng(0).choice(np.where(y == c)[0], counts.max())
                                  for c in range(n)])
            acc = train_classifier(model, X[idx], y[idx], epochs=25, lr=4e-3, batch=64, seq=True,
                                   progress=progress)
            return model, embedding_map(model, X, y, n, max_points=600), names, acc

        self.trainer.start(job)

    # ---------------------------------------------------------------- frame
    def update(self, frame, hands, dt):
        H, W = frame.shape[:2]
        tr = self.trainer
        if tr.result is not None:
            self.model, emap, names, acc = tr.result
            self.emap = EmbeddingMap(emap, names)
            self.app.toast(f"Learned {len(names)} gestures in {tr.finished - tr.started:.1f}s "
                           f"(training accuracy {acc * 100:.0f}%)")
            tr.result = None
        hand = hands[0] if hands else None
        if hand is not None:
            self.buf.append(hand.feat)
        else:
            self.buf.clear()
        self.t += dt

        if self.state == "countdown":
            if self.t >= COUNTDOWN:
                self.state, self.t, self.seg = "rec", 0.0, []
        elif self.state == "rec":
            if hand is not None:
                self.seg.append(hand.feat)
            elif len(self.seg) > 0:  # hand left: close the segment so windows stay contiguous
                self._flush_seg()
            if self.t >= REC_SECONDS:
                self._flush_seg()
                self.name_buf = ""
                if not self.classes[self.target]["segments"]:
                    if self._new_flag:
                        self.classes.pop()
                    self.state = "idle"
                    self.app.toast("No hand seen. Keep your hand in view and try again.", ui.WARN, 3)
                elif self._new_flag:
                    self.state = "naming"
                else:
                    self.state = "idle"
                    self._start_training()

        color = None
        self.probs = None
        if self.model is not None and len(self.buf) == T and self.state in ("idle",):
            with torch.no_grad():
                x = torch.from_numpy(np.stack(self.buf)[None].astype(np.float32))
                emb = self.model.embed(x)
                self.probs = torch.softmax(self.model.head(emb), 1)[0].numpy()
            if self.emap:
                self.emap.push(emb[0].numpy())
            top = int(self.probs.argmax())
            if self.probs[top] >= CONF:
                color = class_color(top, len(self.classes))
                self._maybe_speak(top, dt)
        if hand is not None:
            ui.draw_hand(frame, hand, color)
            if self.probs is not None:
                self._draw_label(frame, hand)
        self._draw_sidebar(frame)
        self._draw_center(frame, W, H)
        if tr.running:
            ui.panel(frame, W // 2 - 220, H - 230, 440, 200, 0.85)
            ui.put_text(frame, f"Training GRU network   epoch {tr.epoch}/{tr.epochs or '?'}",
                        (W // 2, H - 214), 18, ui.WHITE, "medium", "ct")
            loss_curve(frame, tr.history, W // 2 - 200, H - 190, 400, 150, "")

    def _flush_seg(self):
        if len(self.seg) >= 4:
            self.classes[self.target]["segments"].append(np.stack(self.seg).astype(np.float32))
        self.seg = []

    def _maybe_speak(self, top, dt):
        if not self.speak_on:
            return
        cand, held = self.stable
        held = held + dt if cand == top else 0.0
        self.stable = (top, held)
        last, when = self.last_spoken
        if held > 0.6 and (last != top or time.time() - when > 4):
            speak(self.classes[top]["name"])
            self.last_spoken = (top, time.time())

    # ---------------------------------------------------------------- drawing
    def _draw_label(self, frame, hand):
        top = int(self.probs.argmax())
        p = float(self.probs[top])
        x0, y0, x1, _ = hand.bbox
        name = self.classes[top]["name"] if p >= CONF else "?"
        col = class_color(top, len(self.classes)) if p >= CONF else ui.MUTED
        w = ui.text_size(name, 34, "bold")[0] + 40
        cx = (x0 + x1) // 2
        ui.panel(frame, cx - w // 2, max(10, y0 - 80), w, 60, 0.8)
        ui.put_text(frame, name, (cx, max(10, y0 - 80) + 30), 34, col, "bold", "cm")

    def _draw_sidebar(self, frame):
        H, W = frame.shape[:2]
        if not self.classes:
            return
        x, y, w = (20, 190, 310) if self.app.xray else (W - 330, 90, 310)
        rows = len(self.classes)
        ui.panel(frame, x, y, w, 50 + rows * 44, 0.75)
        ui.put_text(frame, "Your gestures", (x + 16, y + 12), 16, ui.MUTED, "medium")
        for i, c in enumerate(self.classes):
            yy = y + 44 + i * 44
            n = sum(len(s) for s in c["segments"])
            col = class_color(i, len(self.classes))
            p = float(self.probs[i]) if self.probs is not None and i < len(self.probs) else 0.0
            ui.put_text(frame, c["name"], (x + 16, yy + 8), 20, ui.WHITE, "medium", "lm")
            ui.put_text(frame, f"{n} frames", (x + w - 16, yy + 8), 14, ui.MUTED, "regular", "rm")
            ui.bar(frame, x + 16, yy + 22, w - 32, 8, p, col)

    def _draw_center(self, frame, W, H):
        if self.state == "countdown":
            name = self.classes[self.target]["name"]
            ui.panel(frame, W // 2 - 260, 110, 520, 130, 0.85)
            ui.put_text(frame, f"Get ready to show: {name}", (W // 2, 140), 26, ui.WHITE, "bold", "cm")
            ui.put_text(frame, f"{COUNTDOWN - self.t:.1f}", (W // 2, 195), 48, ui.WARN, "bold", "cm")
        elif self.state == "rec":
            ui.panel(frame, W // 2 - 260, 110, 520, 120, 0.85)
            ui.put_text(frame, "Recording. Vary angle and distance a little.", (W // 2, 140), 22,
                        ui.BAD, "bold", "cm")
            ui.bar(frame, W // 2 - 220, 175, 440, 14, self.t / REC_SECONDS, ui.BAD)
            ui.put_text(frame, f"{len(self.seg)} frames", (W // 2, 205), 16, ui.MUTED, "regular", "cm")
        elif self.state == "naming":
            ui.panel(frame, W // 2 - 300, 110, 600, 140, 0.9)
            ui.put_text(frame, "Name this gesture (type, then Enter)", (W // 2, 135), 22, ui.WHITE,
                        "medium", "cm")
            shown = self.name_buf or self.classes[self.target]["name"]
            ui.put_text(frame, shown + ("|" if int(time.time() * 2) % 2 == 0 else ""), (W // 2, 190), 36,
                        ui.ACCENT if self.name_buf else ui.MUTED, "bold", "cm")
        elif not self.classes or len(self.classes) < 2:
            ui.panel(frame, W // 2 - 330, H // 2 - 70, 660, 140, 0.8)
            msg = "Teach the network your own gestures" if not self.classes else "Add one more gesture"
            ui.put_text(frame, msg, (W // 2, H // 2 - 35), 30, ui.WHITE, "bold", "cm")
            ui.put_text(frame, "Press N, then hold a gesture for 4 seconds. You need at least 2.",
                        (W // 2, H // 2 + 10), 20, ui.MUTED, "regular", "cm")
            ui.put_text(frame, "Moving gestures (a wave, a circle) work too.", (W // 2, H // 2 + 40), 18,
                        ui.MUTED, "regular", "cm")

    # ---------------------------------------------------------------- input
    def on_key(self, key):
        if self.state == "naming":
            if key == 13:
                if self.name_buf.strip():
                    self.classes[self.target]["name"] = self.name_buf.strip()[:18]
                self.state = "idle"
                self._start_training()
            elif key == 27:
                self.state = "idle"
                self._start_training()
            elif key in (8, 127):
                self.name_buf = self.name_buf[:-1]
            elif 32 <= key < 127:
                self.name_buf += chr(key)
            return True
        if self.state in ("countdown", "rec"):
            if key == 27:
                self.state = "idle"
                if self._new_flag and self.classes and not self.classes[-1]["segments"]:
                    self.classes.pop()
            return True
        if self.trainer.running and key in (ord("n"), ord("a"), 8, 127, ord("r")):
            return True
        if key == ord("n"):
            if len(self.classes) >= MAX_CLASSES:
                return True
            self.classes.append({"name": DEFAULT_NAMES[len(self.classes)], "segments": []})
            self.target, self._new_flag = len(self.classes) - 1, True
            self.state, self.t = "countdown", 0.0
        elif key == ord("a") and self.classes:
            self.target, self._new_flag = len(self.classes) - 1, False
            self.state, self.t = "countdown", 0.0
        elif key in (8, 127) and self.classes:
            self.classes.pop()
            self.model, self.emap = None, None
            self._start_training()
        elif key == ord("r"):
            self.reset()
        elif key == ord("s"):
            self.speak_on = not self.speak_on
            self.app.toast(f"Voice {'on' if self.speak_on else 'off'}", ui.ACCENT, 1.5)
        else:
            return False
        return True

    # ---------------------------------------------------------------- x-ray
    def pipeline(self):
        return [("Camera", "30 fps"), ("MediaPipe", "21 joints"), ("Window", f"last {T} frames"),
                ("GRU", "pose + velocity"), ("Softmax", f"{max(2, len(self.classes))} gestures")]

    def draw_xray(self, frame, x, y, w, h):
        if self.trainer.history:
            loss_curve(frame, self.trainer.history, x, y, w, 150, "Last training run")
        if self.emap:
            self.emap.draw(frame, x, y + 180, w, h - 260, "Gesture embedding (PCA of GRU state)")
        else:
            ui.put_text(frame, "Record 2+ gestures to see the embedding space", (x, y + 200), 16,
                        ui.MUTED)
        if self.model is not None:
            n = sum(p.numel() for p in self.model.parameters())
            ui.put_text(frame, f"{n / 1000:.0f}k parameters, trained from scratch on this laptop",
                        (x, y + h - 50), 15, ui.MUTED)
