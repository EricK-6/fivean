import os
import subprocess
import sys
from collections import deque

import cv2
import numpy as np

from .. import ui


class Mode:
    name = "Mode"
    tagline = ""
    keys = []   # list of (key label, description) for the help overlay
    hints = []  # short (key, label) chips for the status bar

    def __init__(self, app):
        self.app = app

    def on_enter(self):
        pass

    def wants_hand_prompt(self) -> bool:
        """Show 'raise your hand' when no hand has been visible for a while."""
        return True

    def update(self, frame, hands, dt):
        """Run models and draw onto `frame` (already mirrored + dimmed)."""

    def on_key(self, key) -> bool:
        """Return True if the key was consumed."""
        return False

    def draw_xray(self, frame, x, y, w, h):
        """Draw the 'under the hood' panel contents into the given rectangle."""

    def pipeline(self):
        """Labels for the X-ray pipeline strip: list of (stage, detail)."""
        return []


def speak(text: str):
    """Speak text offline via macOS `say` (no-op elsewhere)."""
    if os.environ.get("HANDLAB_MUTE"):
        return
    if sys.platform == "darwin" and text.strip():
        try:
            subprocess.Popen(["say", "-r", "190", text], stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL)
        except OSError:
            pass


def class_color(i, n):
    if n <= len(ui.CLASS_COLORS):
        return ui.CLASS_COLORS[i % len(ui.CLASS_COLORS)]
    hsv = np.uint8([[[int(180 * i / n), 170, 255]]])
    return tuple(int(c) for c in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])


class EmbeddingMap:
    """Draws a 2D PCA projection of a network's embedding space, with a live
    trail showing where the current hand pose lands."""

    def __init__(self, emap, class_names):
        self.m = emap
        self.names = class_names
        self.trail = deque(maxlen=20)

    def project(self, emb):
        return (np.asarray(emb, np.float32) - self.m["mean"]) @ self.m["comps"].T

    def push(self, emb):
        self.trail.append(self.project(emb))

    def clear_trail(self):
        self.trail.clear()

    def draw(self, img, x, y, w, h, title="Embedding space (PCA of hidden layer)"):
        ui.put_text(img, title, (x, y), 16, ui.MUTED, "medium")
        y += 24
        h -= 24
        lo, hi = self.m["lo"], self.m["hi"]
        mid = (lo + hi) / 2
        pad = 14
        # fill the box, but cap axis stretching at 3x so a near-flat axis isn't blown up
        sx = (w - 2 * pad) / max(hi[0] - lo[0], 1e-6)
        sy = (h - 2 * pad) / max(hi[1] - lo[1], 1e-6)
        s = np.array([min(sx, 3 * sy), min(sy, 3 * sx)])

        def to_px(p):
            q = (np.asarray(p) - mid) * s
            return (x + w / 2 + q[..., 0], y + h / 2 + q[..., 1])

        cv2.rectangle(img, (x, y), (x + w, y + h), (70, 64, 60), 1)
        n = len(self.names)
        px, py = to_px(self.m["points"])
        for X_, Y_, c in zip(px, py, self.m["labels"]):
            if x <= X_ <= x + w and y <= Y_ <= y + h:
                cv2.circle(img, (int(X_), int(Y_)), 2, class_color(int(c), n), -1)
        cx, cy = to_px(self.m["centroids"])
        for i, (a, b) in enumerate(zip(cx, cy)):
            a, b = int(np.clip(a, x + 8, x + w - 8)), int(np.clip(b, y + 8, y + h - 8))
            ui.put_text(img, self.names[i], (a, b), 15, ui.WHITE, "bold", "cm")
        pts = [tuple(int(v) for v in to_px(p)) for p in self.trail]
        inside = [x <= a <= x + w and y <= b <= y + h for a, b in pts]
        for i in range(1, len(pts)):
            if inside[i - 1] and inside[i]:
                cv2.line(img, pts[i - 1], pts[i], ui.WHITE, 1 + i // 6, cv2.LINE_AA)
        if pts and inside[-1]:
            cv2.circle(img, pts[-1], 9, ui.WHITE, 2, cv2.LINE_AA)
            cv2.circle(img, pts[-1], 4, ui.ACCENT, -1, cv2.LINE_AA)


def feature_strip(img, feat, x, y, w, h):
    """Visualize the 63-number feature vector the network actually sees."""
    ui.put_text(img, "Network input: 63 numbers (21 joints x xyz)", (x, y), 16, ui.MUTED, "medium")
    y += 24
    v = np.clip(np.asarray(feat).reshape(21, 3).T / 2.5, -1, 1)  # rows x, y, z
    cell = w / 21
    for r in range(3):
        for c in range(21):
            val = v[r, c]
            col =(int(80 + 175 * max(val, 0)), int(70 + 40 * (1 - abs(val))), int(80 + 175 * max(-val, 0)))
            x0 = int(x + c * cell)
            cv2.rectangle(img, (x0, int(y + r * h / 3)), (int(x0 + cell) - 1, int(y + (r + 1) * h / 3) - 1),
                          col, -1)
    for r, lbl in enumerate("xyz"):
        ui.put_text(img, lbl, (x - 6, int(y + (r + 0.5) * h / 3)), 13, ui.MUTED, "regular", "rm")


def loss_curve(img, history, x, y, w, h, title="Training loss"):
    ui.put_text(img, title, (x, y), 16, ui.MUTED, "medium")
    y += 24
    h -= 24
    cv2.rectangle(img, (x, y), (x + w, y + h), (70, 64, 60), 1)
    if len(history) < 2:
        return
    losses = np.array([l for l, _ in history])
    accs = np.array([a for _, a in history])
    top = max(losses.max(), 1e-3)
    xs = np.linspace(x + 4, x + w - 4, len(losses))
    pts = np.stack([xs, y + h - 4 - (losses / top) * (h - 8)], 1).astype(np.int32)
    cv2.polylines(img, [pts], False, ui.ACCENT, 2, cv2.LINE_AA)
    apts = np.stack([xs, y + h - 4 - accs * (h - 8)], 1).astype(np.int32)
    cv2.polylines(img, [apts], False, ui.GOOD, 2, cv2.LINE_AA)
    ui.put_text(img, f"loss {losses[-1]:.3f}", (x + w - 6, y + 6), 14, ui.ACCENT, "medium", "rt")
    ui.put_text(img, f"accuracy {accs[-1] * 100:.0f}%", (x + w - 6, y + 24), 14, ui.GOOD, "medium", "rt")
