"""Drawing helpers: anti-aliased system-font text, translucent panels, bars."""
import os
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .tracker import CONNECTIONS

# Palette (BGR)
BG = (24, 20, 18)
WHITE = (245, 245, 245)
MUTED = (170, 165, 160)
ACCENT = (255, 170, 60)      # azure
GOOD = (120, 220, 90)        # green
WARN = (60, 180, 255)        # amber
BAD = (90, 90, 240)          # red
PURPLE = (230, 120, 170)
CLASS_COLORS = [(255, 170, 60), (120, 220, 90), (60, 180, 255), (230, 120, 170),
                (90, 90, 240), (220, 220, 80), (180, 130, 255), (80, 200, 200),
                (200, 160, 120), (130, 255, 180)]

_FONT_CANDIDATES = [
    ("/System/Library/Fonts/HelveticaNeue.ttc", {"regular": 0, "bold": 1, "light": 7, "medium": 10}),
    ("/System/Library/Fonts/Helvetica.ttc", {"regular": 0, "bold": 1, "light": 0, "medium": 0}),
]


@lru_cache(maxsize=64)
def _font(size: int, weight: str):
    for path, idx in _FONT_CANDIDATES:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size, index=idx.get(weight, 0))
            except OSError:
                continue
    try:
        return ImageFont.load_default(size)
    except TypeError:
        return ImageFont.load_default()


@lru_cache(maxsize=2048)
def _render(text: str, size: int, weight: str):
    font = _font(size, weight)
    x0, y0, x1, y1 = font.getbbox(text or " ")
    asc, desc = font.getmetrics()
    w, h = max(1, x1 + 2), asc + desc + 2
    im = Image.new("L", (w, h), 0)
    ImageDraw.Draw(im).text((0, 0), text, font=font, fill=255)
    return np.asarray(im, np.float32)[:, :, None] / 255.0


def text_size(text: str, size: int, weight: str = "regular"):
    a = _render(text, size, weight)
    return a.shape[1], a.shape[0]


def put_text(img, text, org, size=24, color=WHITE, weight="regular", anchor="lt", alpha=1.0):
    """Draw text. anchor: two chars, horizontal l/c/r + vertical t/m/b."""
    if not text:
        return 0
    a = _render(str(text), int(size), weight)
    h, w = a.shape[:2]
    x, y = int(org[0]), int(org[1])
    if anchor[0] == "c":
        x -= w // 2
    elif anchor[0] == "r":
        x -= w
    if anchor[1] == "m":
        y -= h // 2
    elif anchor[1] == "b":
        y -= h
    H, W = img.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    if x0 >= x1 or y0 >= y1:
        return w
    a = a[y0 - y:y1 - y, x0 - x:x1 - x] * alpha
    roi = img[y0:y1, x0:x1].astype(np.float32)
    img[y0:y1, x0:x1] = (roi * (1 - a) + np.array(color, np.float32) * a).astype(np.uint8)
    return w


def panel(img, x, y, w, h, alpha=0.62, color=BG, radius=14, border=None):
    H, W = img.shape[:2]
    x, y, w, h = int(x), int(y), int(w), int(h)
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    if x0 >= x1 or y0 >= y1:
        return
    mask = np.zeros((h, w), np.uint8)
    r = max(1, min(radius, w // 2, h // 2))
    cv2.rectangle(mask, (r, 0), (w - r, h), 255, -1)
    cv2.rectangle(mask, (0, r), (w, h - r), 255, -1)
    for cx, cy in [(r, r), (w - r - 1, r), (r, h - r - 1), (w - r - 1, h - r - 1)]:
        cv2.circle(mask, (cx, cy), r, 255, -1, cv2.LINE_AA)
    m = mask[y0 - y:y1 - y, x0 - x:x1 - x, None].astype(np.float32) / 255 * alpha
    roi = img[y0:y1, x0:x1].astype(np.float32)
    img[y0:y1, x0:x1] = (roi * (1 - m) + np.array(color, np.float32) * m).astype(np.uint8)
    if border is not None:
        cv2.rectangle(img, (x0, y0), (x1 - 1, y1 - 1), border, 1, cv2.LINE_AA)


def bar(img, x, y, w, h, frac, color=ACCENT, bg=(70, 64, 60)):
    x, y, w, h = int(x), int(y), int(w), int(h)
    cv2.rectangle(img, (x, y), (x + w, y + h), bg, -1)
    fw = int(w * float(np.clip(frac, 0, 1)))
    if fw > 0:
        cv2.rectangle(img, (x, y), (x + fw, y + h), color, -1)


def prob_bars(img, x, y, w, items, size=20, row=30, highlight=0, color=ACCENT):
    """items: list of (label, prob). Draws a ranked probability list."""
    label_w = max([text_size(lbl, size, "medium")[0] for lbl, _ in items] + [40]) + 12
    for i, (lbl, p) in enumerate(items):
        c = color if i == highlight else MUTED
        put_text(img, lbl, (x, y + i * row + row // 2), size, WHITE if i == highlight else MUTED,
                 "medium", "lm")
        bar(img, x + label_w, y + i * row + row // 2 - 5, w - label_w - 60, 10, p, c)
        put_text(img, f"{p * 100:4.0f}%", (x + w, y + i * row + row // 2), size - 4, MUTED, "regular", "rm")
    return y + len(items) * row


def ring(img, center, radius, frac, color=ACCENT, thickness=6):
    """Progress ring (used for hold-to-confirm gestures)."""
    c = (int(center[0]), int(center[1]))
    cv2.circle(img, c, radius, (70, 64, 60), thickness, cv2.LINE_AA)
    if frac > 0:
        cv2.ellipse(img, c, (radius, radius), -90, 0, 360 * float(np.clip(frac, 0, 1)), color,
                    thickness, cv2.LINE_AA)


FINGER_COLORS = [(90, 200, 255), (255, 170, 60), (120, 220, 90), (230, 120, 170), (220, 220, 80)]


def _finger_of(a, b):
    """Which finger a skeleton connection belongs to (None = palm)."""
    for f, rng in enumerate([(1, 4), (5, 8), (9, 12), (13, 16), (17, 20)]):
        if rng[0] <= a <= rng[1] and rng[0] <= b <= rng[1] or (a == 0 and b == rng[0] and f == 0):
            return f
    return None


def draw_hand(img, hand, color=None, joint_color=WHITE, thickness=3, glow=True):
    """Hand skeleton with a soft glow. color=None colors each finger differently."""
    draw_skeleton(img, hand.px, color, joint_color, thickness, glow)


def draw_skeleton(img, px, color=None, joint_color=WHITE, thickness=3, glow=True, joints=True):
    pts = np.asarray(px).astype(int)
    cols = []
    for a, b in CONNECTIONS:
        f = _finger_of(a, b)
        cols.append(color if color is not None else (FINGER_COLORS[f] if f is not None else (200, 200, 200)))
    if glow:
        H, W = img.shape[:2]
        x0, y0 = np.maximum(pts.min(0) - 24, 0)
        x1, y1 = np.minimum(pts.max(0) + 24, [W, H])
        if x1 > x0 and y1 > y0:
            roi = img[y0:y1, x0:x1]
            over = roi.copy()
            off = np.array([x0, y0])
            for (a, b), c in zip(CONNECTIONS, cols):
                cv2.line(over, tuple(pts[a] - off), tuple(pts[b] - off), c, thickness * 5, cv2.LINE_AA)
            cv2.addWeighted(over, 0.28, roi, 0.72, 0, roi)
    for (a, b), c in zip(CONNECTIONS, cols):
        cv2.line(img, tuple(pts[a]), tuple(pts[b]), c, thickness, cv2.LINE_AA)
    if joints:
        tips_only = joints == "tips"
        for i, p in enumerate(pts):
            is_tip = i in (4, 8, 12, 16, 20)
            if tips_only and not is_tip:
                continue
            r = max(2, thickness + (2 if is_tip else 1)) if not tips_only else thickness
            cv2.circle(img, tuple(p), r, joint_color, -1, cv2.LINE_AA)


def glyph(img, feat, cx, cy, size, color=None, thickness=2, joints=True):
    """Draw a normalized 63-d hand pose (wrist at origin) centered in a size x size box."""
    p = np.asarray(feat, np.float32).reshape(21, 3)[:, :2]
    lo, hi = p.min(0), p.max(0)
    s = (size * 0.86) / max(float((hi - lo).max()), 1e-6)
    px = (p - (lo + hi) / 2) * s + [cx, cy]
    draw_skeleton(img, px, color, WHITE, thickness, glow=False, joints=joints)


def open_hand_pose():
    """A canonical open palm (for the 'show your hand' prompt)."""
    pts = [(0, 0)]
    pts += [(-0.45, -0.3), (-0.8, -0.55), (-1.05, -0.8), (-1.25, -1.0)]      # thumb
    for bx, ang in [(-0.35, -100), (-0.05, -92), (0.25, -84), (0.5, -74)]:    # fingers
        base = np.array([bx, -1.0])
        d = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))])
        L = 0.95 if bx in (-0.05,) else (0.9 if bx in (-0.35, 0.25) else 0.7)
        pts += [tuple(base + d * L * k) for k in (0, 0.45, 0.75, 1.0)]
    return np.array([(x, y, 0) for x, y in pts], np.float32).reshape(-1)


class Vignette:
    """Darkens edges more than the center so the person stays visible and overlays pop."""

    def __init__(self):
        self.mask = None

    def apply(self, img, center=0.82, edge=0.45):
        H, W = img.shape[:2]
        if self.mask is None or self.mask.shape[:2] != (H, W):
            yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
            r = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2) / np.sqrt(2)
            m = center - (center - edge) * np.clip(r, 0, 1) ** 1.6
            self.mask = np.repeat((m * 255).astype(np.uint8)[:, :, None], 3, 2)
        cv2.multiply(img, self.mask, img, scale=1 / 255)


class Confetti:
    """Little particle burst for wins."""

    def __init__(self):
        self.p = np.zeros((0, 7), np.float32)  # x, y, vx, vy, life, color index, size

    def burst(self, x, y, n=120):
        rng = np.random.default_rng()
        ang = rng.uniform(0, 2 * np.pi, n)
        spd = rng.uniform(200, 750, n)
        new = np.stack([np.full(n, x), np.full(n, y), np.cos(ang) * spd, np.sin(ang) * spd - 350,
                        rng.uniform(0.9, 1.6, n), rng.integers(0, len(CLASS_COLORS), n),
                        rng.uniform(4, 9, n)], 1).astype(np.float32)
        self.p = np.concatenate([self.p, new])

    def draw(self, img, dt):
        if not len(self.p):
            return
        p = self.p
        p[:, 0] += p[:, 2] * dt
        p[:, 1] += p[:, 3] * dt
        p[:, 3] += 900 * dt
        p[:, 2] *= 0.985
        p[:, 4] -= dt
        self.p = p = p[p[:, 4] > 0]
        for x, y, _, _, life, ci, s in p:
            cv2.circle(img, (int(x), int(y)), int(s * min(1.0, life * 2)), CLASS_COLORS[int(ci)], -1, cv2.LINE_AA)


def dim(img, amount=0.35):
    """Darken the camera image uniformly."""
    cv2.convertScaleAbs(img, img, 1 - amount, 0)


def key_hint(img, x, y, key, label, size=18):
    kw = text_size(key, size, "bold")[0] + 16
    panel(img, x, y, kw, size + 14, 0.9, (70, 64, 60), 6)
    put_text(img, key, (x + kw // 2, y + (size + 14) // 2), size, WHITE, "bold", "cm")
    w = put_text(img, label, (x + kw + 8, y + (size + 14) // 2), size, MUTED, "regular", "lm")
    return x + kw + 8 + w + 22
