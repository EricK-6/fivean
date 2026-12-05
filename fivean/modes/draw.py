"""Mode 3: draw in the air with a pinch; a CNN guesses what you drew."""
import os
import random
import time

import cv2
import numpy as np
import torch

from .. import ui
from ..config import SKETCH_MODEL
from ..models import SketchCNN
from .base import Mode, speak

PINCH_DOWN, PINCH_UP = 0.33, 0.50   # hysteresis so the pen doesn't flicker
CLEAR_HOLD = 1.0
GUESS_AFTER = 1.0
CHALLENGE_SECONDS = 25


def rasterize(strokes, size=28):
    """Render strokes like Quick, Draw! bitmaps: centered, scaled to fit, white on black."""
    pts = np.concatenate([np.asarray(s, np.float32) for s in strokes if len(s)])
    lo, hi = pts.min(0), pts.max(0)
    span = max(float((hi - lo).max()), 1.0)
    big, box = 256, 228
    scale = box / span
    off = (big - (hi - lo) * scale) / 2
    canvas = np.zeros((big, big), np.uint8)
    for s in strokes:
        if not len(s):
            continue
        p = ((np.asarray(s, np.float32) - lo) * scale + off).astype(np.int32)
        if len(p) == 1:
            cv2.circle(canvas, tuple(p[0]), 7, 255, -1, cv2.LINE_AA)
        else:
            cv2.polylines(canvas, [p], False, 255, 14, cv2.LINE_AA)
    return cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)


class DrawMode(Mode):
    name = "Air Draw"
    tagline = "Pinch to draw in the air. A CNN guesses your sketch."
    hints = [("Pinch", "draw"), ("Open palm", "clear"), ("Z", "undo"), ("G", "challenge"), ("S", "voice")]
    keys = [("Pinch", "draw"), ("Open palm", "hold to clear"), ("Z", "undo stroke"), ("C", "clear"),
            ("G", "challenge game"), ("S", "voice on/off")]

    def __init__(self, app):
        super().__init__(app)
        self.model, self.classes, self.val_acc = None, [], 0.0
        if os.path.exists(SKETCH_MODEL):
            ck = torch.load(SKETCH_MODEL, map_location="cpu", weights_only=False)
            self.classes, self.val_acc = ck["classes"], ck.get("val_acc", 0.0)
            self.model = SketchCNN(len(self.classes))
            self.model.load_state_dict(ck["state"])
            self.model.eval()
        self.voice = True
        self.challenge = None
        self.score = 0
        self.clear()

    def wants_hand_prompt(self):
        return not self.strokes and not self.challenge

    def clear(self):
        self.strokes, self.cur = [], None
        self.pen = False
        self.pos = None
        self.palm_t = 0.0
        self.idle_t = 0.0
        self.probs = None
        self.raster = None
        self.maps = None
        self.dirty = False
        self.guessed = False
        self.last_pred_t = 0.0

    # ---------------------------------------------------------------- frame
    def update(self, frame, hands, dt):
        H, W = frame.shape[:2]
        hand = hands[0] if hands else None
        self.idle_t += dt
        if hand is not None:
            tip = (hand.px[4] + hand.px[8]) / 2
            self.pos = tip if self.pos is None else 0.5 * self.pos + 0.5 * tip
            pinch = hand.pinch
            if not self.pen and pinch < PINCH_DOWN:
                self.pen, self.cur = True, []
                self.strokes.append(self.cur)
                self.guessed = False
            elif self.pen and pinch > PINCH_UP:
                self.pen, self.cur = False, None
            if self.pen:
                p = tuple(self.pos)
                if not self.cur or np.hypot(p[0] - self.cur[-1][0], p[1] - self.cur[-1][1]) > 2:
                    self.cur.append(p)
                    self.dirty = True
                self.idle_t = 0.0
            # open palm held -> clear
            if hand.n_extended == 5 and pinch > 0.9 and self.strokes:
                self.palm_t += dt
                c = hand.px[9].astype(int)
                ui.ring(frame, c, 46, self.palm_t / CLEAR_HOLD, ui.WARN, 6)
                ui.put_text(frame, "clear", (c[0], c[1]), 18, ui.WARN, "bold", "cm")
                if self.palm_t >= CLEAR_HOLD:
                    self.clear()
            else:
                self.palm_t = 0.0
            ui.draw_hand(frame, hand, (150, 140, 130), (200, 195, 190), 2, glow=False)
        else:
            self.pen, self.cur, self.pos = False, None, None

        self._predict()
        self._draw_strokes(frame)
        if self.pos is not None:
            c = tuple(int(v) for v in self.pos)
            cv2.circle(frame, c, 12 if self.pen else 16, ui.GOOD if self.pen else ui.WHITE, 2, cv2.LINE_AA)
            if self.pen:
                cv2.circle(frame, c, 5, ui.GOOD, -1, cv2.LINE_AA)

        if self.model is None:
            ui.panel(frame, W // 2 - 320, H // 2 - 50, 640, 100, 0.85)
            ui.put_text(frame, "No sketch model yet", (W // 2, H // 2 - 18), 30, ui.WARN, "bold", "cm")
            ui.put_text(frame, "Run  python train/train_sketch.py", (W // 2, H // 2 + 22), 18, ui.MUTED,
                        "regular", "cm")
            return
        self._draw_guess(frame, W, H)
        self._draw_challenge(frame, W, H)
        if not self.strokes and not self.challenge:
            ui.panel(frame, 20, H - 110, W - 40, 90, 0.75)
            ui.put_text(frame, "Pinch thumb and index finger to draw. Release to lift the pen.", (44, H - 85),
                        24, ui.WHITE, "medium")
            ui.put_text(frame, "I know: " + ", ".join(self.classes), (44, H - 50), 15, ui.MUTED)

    def _predict(self):
        if self.model is None or not self.strokes or not any(len(s) for s in self.strokes):
            self.probs = None
            return
        now = time.time()
        if not self.dirty or now - self.last_pred_t < 0.08:
            return
        self.dirty, self.last_pred_t = False, now
        self.raster = rasterize(self.strokes)
        x = torch.from_numpy(self.raster.astype(np.float32) / 255)[None, None]
        with torch.no_grad():
            logits, maps = self.model(x, return_maps=True)
        self.probs = torch.softmax(logits, 1)[0].numpy()
        self.maps = maps[0].numpy()

    # ---------------------------------------------------------------- drawing
    def _draw_strokes(self, frame):
        for s in self.strokes:
            if len(s) < 2:
                if len(s) == 1:
                    cv2.circle(frame, tuple(int(v) for v in s[0]), 6, ui.WHITE, -1, cv2.LINE_AA)
                continue
            p = np.asarray(s, np.int32)
            cv2.polylines(frame, [p], False, ui.ACCENT, 14, cv2.LINE_AA)
            cv2.polylines(frame, [p], False, ui.WHITE, 5, cv2.LINE_AA)

    def _draw_guess(self, frame, W, H):
        if self.probs is None:
            return
        idx = np.argsort(-self.probs)[:5]
        if not self.app.xray:
            x, y = W - 330, 90
            ui.panel(frame, x - 16, y - 12, 326, 5 * 32 + 50, 0.75)
            ui.put_text(frame, "CNN guess", (x, y), 16, ui.MUTED, "medium")
            ui.prob_bars(frame, x, y + 28, 290, [(self.classes[i], float(self.probs[i])) for i in idx], 19, 32,
                         color=ui.GOOD)
        top, p = int(idx[0]), float(self.probs[idx[0]])
        if not self.pen and self.idle_t > GUESS_AFTER and p > 0.35:
            phrase = f"I think it's {'an' if self.classes[top][0] in 'aeiou' else 'a'} {self.classes[top]}!" \
                if p > 0.6 else f"Maybe {'an' if self.classes[top][0] in 'aeiou' else 'a'} {self.classes[top]}?"
            w = ui.text_size(phrase, 40, "bold")[0] + 60
            cx, by = ((W - 450) // 2, 190) if self.app.xray else (W // 2, 90)
            ui.panel(frame, cx - w // 2, by, w, 74, 0.85)
            ui.put_text(frame, phrase, (cx, by + 37), 40, ui.GOOD if p > 0.6 else ui.WARN, "bold", "cm")
            if not self.guessed:
                self.guessed = True
                if self.voice and not self.challenge:
                    speak(phrase)

    def _draw_challenge(self, frame, W, H):
        ch = self.challenge
        if not ch:
            return
        now = time.time()
        left = CHALLENGE_SECONDS - (now - ch["start"])
        if ch.get("done"):
            ok = ch["done"] == "win"
            ui.panel(frame, W // 2 - 260, H // 2 - 60, 520, 120, 0.9)
            ui.put_text(frame, "Nailed it!" if ok else "Time's up!", (W // 2, H // 2 - 20), 44,
                        ui.GOOD if ok else ui.BAD, "bold", "cm")
            ui.put_text(frame, f"Score {self.score}", (W // 2, H // 2 + 30), 22, ui.WHITE, "medium", "cm")
            if now - ch["done_t"] > 2.5:
                self._new_challenge()
            return
        ui.panel(frame, 20, H - 110, W - 40, 90, 0.8)
        ui.put_text(frame, "Draw:", (44, H - 65), 26, ui.MUTED, "medium", "lm")
        ui.put_text(frame, ch["target"].upper(), (130, H - 65), 44, ui.WHITE, "bold", "lm")
        ui.bar(frame, W - 480, H - 72, 260, 14, left / CHALLENGE_SECONDS, ui.WARN if left > 7 else ui.BAD)
        ui.put_text(frame, f"{max(0, left):.0f}s   score {self.score}", (W - 44, H - 65), 20, ui.WHITE,
                    "medium", "rm")
        if self.probs is not None:
            ti = self.classes.index(ch["target"])
            if int(self.probs.argmax()) == ti and self.probs[ti] > 0.5:
                ch.update(done="win", done_t=now)
                self.score += 1
                self.app.confetti.burst(W // 2, H // 2)
                if self.voice:
                    speak(f"Yes! {ch['target']}")
                return
        if left <= 0:
            ch.update(done="lose", done_t=now)

    def _new_challenge(self):
        prev = self.challenge["target"] if self.challenge else None
        target = random.choice([c for c in self.classes if c != prev])
        self.challenge = {"target": target, "start": time.time()}
        self.clear()
        if self.voice:
            speak(f"Draw {'an' if target[0] in 'aeiou' else 'a'} {target}")

    # ---------------------------------------------------------------- input
    def on_key(self, key):
        if key == ord("c"):
            self.clear()
        elif key in (ord("z"), 8, 127):
            if self.strokes:
                self.strokes.pop()
                self.cur, self.pen, self.dirty, self.guessed = None, False, True, False
        elif key == ord("g") and self.model is not None:
            if self.challenge:
                self.challenge = None
                self.clear()
            else:
                self.score = 0
                self._new_challenge()
        elif key == ord("s"):
            self.voice = not self.voice
            self.app.toast(f"Voice {'on' if self.voice else 'off'}", ui.ACCENT, 1.5)
        else:
            return False
        return True

    # ---------------------------------------------------------------- x-ray
    def pipeline(self):
        return [("Camera", "hand joints"), ("Pinch", "pen strokes"), ("Rasterize", "28x28 pixels"),
                ("CNN", "6 conv layers"), ("Softmax", f"{len(self.classes)} sketches")]

    def draw_xray(self, frame, x, y, w, h):
        s = 128
        ui.put_text(frame, "CNN input", (x, y), 16, ui.MUTED, "medium")
        ui.put_text(frame, "28 x 28 pixels", (x, y + 20), 14, ui.MUTED)
        if self.raster is not None:
            big = cv2.resize(self.raster, (s, s), interpolation=cv2.INTER_NEAREST)
            frame[y + 44:y + 44 + s, x:x + s] = big[:, :, None]
        cv2.rectangle(frame, (x, y + 44), (x + s, y + 44 + s), (70, 64, 60), 1)
        # first-layer feature maps next to the input
        fx = x + s + 18
        ui.put_text(frame, "Conv layer 1 (8 of 32 maps)", (fx, y), 16, ui.MUTED, "medium")
        if self.maps is not None:
            gap = 6
            tile = min((x + w - fx - 3 * gap) // 4, (s + 24 - gap) // 2)
            for i in range(8):
                m = self.maps[i]
                m = (np.clip(m / (m.max() + 1e-6), 0, 1) * 255).astype(np.uint8)
                m = cv2.applyColorMap(cv2.resize(m, (tile, tile), interpolation=cv2.INTER_NEAREST),
                                      cv2.COLORMAP_INFERNO)
                xx, yy = fx + (i % 4) * (tile + gap), y + 26 + (i // 4) * (tile + gap)
                frame[yy:yy + tile, xx:xx + tile] = m
        yy = y + s + 70
        ui.put_text(frame, "Prediction", (x, yy), 16, ui.MUTED, "medium")
        if self.probs is not None:
            idx = np.argsort(-self.probs)[:4]
            ui.prob_bars(frame, x, yy + 24, w, [(self.classes[i], float(self.probs[i])) for i in idx], 17, 27,
                         color=ui.GOOD)
        if self.model is not None:
            n = sum(p.numel() for p in self.model.parameters())
            ui.put_text(frame, f"{n / 1000:.0f}k parameters, trained on {len(self.classes) * 12000:,}",
                        (x, y + h - 50), 15, ui.MUTED)
            ui.put_text(frame, f"Quick, Draw! sketches, val accuracy {self.val_acc * 100:.1f}%",
                        (x, y + h - 28), 15, ui.MUTED)
