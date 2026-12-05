"""MediaPipe hand tracking wrapped into simple Hand objects."""
import os
import time
from dataclasses import dataclass, field

import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (HandLandmarker, HandLandmarkerOptions,
                                           HandLandmarksConnections, RunningMode)

from .config import HAND_MODEL
from .features import normalize

CONNECTIONS = [(c.start, c.end) for c in HandLandmarksConnections.HAND_CONNECTIONS]
TIPS = [4, 8, 12, 16, 20]
FINGER_NAMES = ["thumb", "index", "middle", "ring", "pinky"]


@dataclass
class Hand:
    px: np.ndarray          # (21, 2) pixel coords in the displayed frame
    lm: np.ndarray          # (21, 3) aspect-corrected normalized coords
    feat: np.ndarray        # (63,) pose features for the classifiers
    handedness: str         # "Left" / "Right" (as the user sees it)
    score: float
    extended: list = field(default_factory=list)  # 5 bools, thumb..pinky

    @property
    def bbox(self):
        (x0, y0), (x1, y1) = self.px.min(0), self.px.max(0)
        return int(x0), int(y0), int(x1), int(y1)

    @property
    def size(self) -> float:
        x0, y0, x1, y1 = self.bbox
        return float(max(x1 - x0, y1 - y0))

    @property
    def pinch(self) -> float:
        """Thumb-index tip distance relative to palm size (~0.2 = pinched)."""
        palm = np.linalg.norm(self.lm[9, :2] - self.lm[0, :2]) + 1e-6
        return float(np.linalg.norm(self.lm[4, :2] - self.lm[8, :2]) / palm)

    @property
    def n_extended(self) -> int:
        return int(sum(self.extended))


def _finger_states(lm: np.ndarray) -> list:
    wrist = lm[0, :2]
    d = lambda a, b: np.linalg.norm(lm[a, :2] - (lm[b, :2] if isinstance(b, int) else b))  # noqa: E731
    states = []
    # thumb: tip clearly farther from the pinky knuckle than the thumb IP joint is
    states.append(d(4, 17) > d(3, 17) * 1.12 and d(4, 5) > d(3, 5) * 0.9)
    for tip, pip in [(8, 6), (12, 10), (16, 14), (20, 18)]:
        states.append(d(tip, wrist) > d(pip, wrist) * 1.15)
    return states


class HandTracker:
    def __init__(self, max_hands: int = 2):
        delegates = ["CPU"] if os.environ.get("HANDLAB_CPU") else ["GPU", "CPU"]
        self.det, self.device = None, None
        for d in delegates:  # Metal GPU is ~1.5x faster on Apple Silicon; CPU is the fallback
            try:
                opts = HandLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=HAND_MODEL, delegate=getattr(BaseOptions.Delegate, d)),
                    running_mode=RunningMode.VIDEO, num_hands=max_hands,
                    min_hand_detection_confidence=0.6, min_hand_presence_confidence=0.5,
                    min_tracking_confidence=0.5)
                self.det, self.device = HandLandmarker.create_from_options(opts), d
                break
            except Exception:
                continue
        if self.det is None:
            raise RuntimeError("Could not start MediaPipe hand tracking")
        self._t0 = time.monotonic()
        self._last_ts = -1
        self.latency_ms = 0.0

    def process(self, frame_bgr: np.ndarray) -> list:
        """frame_bgr: the already-mirrored frame shown on screen."""
        h, w = frame_bgr.shape[:2]
        t = time.perf_counter()
        rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
        ts = int((time.monotonic() - self._t0) * 1000)
        ts = max(ts, self._last_ts + 1)  # VIDEO mode needs strictly increasing timestamps
        self._last_ts = ts
        res = self.det.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
        self.latency_ms = (time.perf_counter() - t) * 1000
        hands = []
        for lms, hd in zip(res.hand_landmarks, res.handedness):
            raw = np.array([[p.x, p.y, p.z] for p in lms], np.float32)
            px = raw[:, :2] * [w, h]
            lm = raw.copy()
            lm[:, 0] *= w / h
            lm[:, 2] *= w / h
            label = hd[0].category_name
            hands.append(Hand(px=px, lm=lm, feat=normalize(lm, label == "Left"),
                              handedness=label, score=hd[0].score,
                              extended=_finger_states(lm)))
        hands.sort(key=lambda hh: -hh.size)  # biggest (closest) hand first
        return hands

    def close(self):
        self.det.close()
