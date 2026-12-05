"""Turn 21 MediaPipe hand landmarks into a pose feature vector.

Features are invariant to where the hand is in the frame, how big it is, and
which hand is used (left hands are mirrored to look like right hands), so the
classifier learns hand *shape* rather than background or lighting.
"""
import numpy as np

N_LANDMARKS = 21
FEAT_DIM = N_LANDMARKS * 3  # normalized xyz per landmark


def normalize(landmarks: np.ndarray, is_left: bool) -> np.ndarray:
    """landmarks: (21, 3) array in image-normalized coords -> (63,) float32."""
    pts = np.asarray(landmarks, dtype=np.float32).copy()
    if is_left:
        pts[:, 0] = -pts[:, 0]  # mirror so every hand looks like a right hand
    pts -= pts[0]  # wrist at origin
    # scale by palm size (wrist -> middle-finger knuckle), robust to distance
    scale = np.linalg.norm(pts[9, :2]) + 1e-6
    pts /= scale
    return pts.reshape(-1)


def augment(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Small random rotation / scale / jitter on a batch of (N, 63) features."""
    n = x.shape[0]
    pts = x.reshape(n, N_LANDMARKS, 3).copy()
    theta = rng.uniform(-0.25, 0.25, size=n)  # +-14 degrees in image plane
    c, s = np.cos(theta), np.sin(theta)
    rx = c[:, None] * pts[:, :, 0] - s[:, None] * pts[:, :, 1]
    ry = s[:, None] * pts[:, :, 0] + c[:, None] * pts[:, :, 1]
    pts[:, :, 0], pts[:, :, 1] = rx, ry
    pts *= rng.uniform(0.9, 1.1, size=(n, 1, 1))
    pts += rng.normal(0, 0.02, size=pts.shape)
    return pts.reshape(n, -1).astype(np.float32)
