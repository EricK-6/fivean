"""Run MediaPipe over the public ASL alphabet photo datasets and save landmarks.

Usage: python tools/extract_asl_landmarks.py
Output: data.nosync/asl_public.npz with X (N, 63) features and y (N,) letter indices.
"""
import io
import os
import sys

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import mediapipe as mp  # noqa: E402
from mediapipe.tasks.python import BaseOptions  # noqa: E402
from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions  # noqa: E402

from handlab.features import normalize  # noqa: E402
from handlab.config import ASL_PUBLIC_DATA, DATA, LETTERS  # noqa: E402

SOURCES = {
    # name: (parquet path, label-index -> letter)
    "marx": ("raw/marx/train.parquet", {i: chr(65 + i) for i in range(26)}),
    "hemg": ("raw/hemg/train.parquet", {10 + i: chr(65 + i) for i in range(26)}),
}


def main():
    opts = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=os.path.join(ROOT, "models/hand_landmarker.task")),
        num_hands=1, min_hand_detection_confidence=0.3)
    det = HandLandmarker.create_from_options(opts)
    X, y, src = [], [], []
    for name, (path, labmap) in SOURCES.items():
        t = pq.read_table(os.path.join(DATA, path))
        imgs, labels = t.column("image").to_pylist(), t.column("label").to_pylist()
        ok = 0
        for i, (im, lab) in enumerate(zip(imgs, labels)):
            letter = labmap.get(lab)
            if letter is None or letter not in LETTERS:
                continue
            rgb = np.asarray(Image.open(io.BytesIO(im["bytes"])).convert("RGB"))
            # Try the image as-is and mirrored: datasets mix left/right hands.
            res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
            if not res.hand_landmarks:
                continue
            lm = np.array([[p.x, p.y, p.z] for p in res.hand_landmarks[0]], np.float32)
            lm[:, 0] *= rgb.shape[1] / rgb.shape[0]  # undo aspect squash
            is_left = res.handedness[0][0].category_name == "Left"
            X.append(normalize(lm, is_left))
            y.append(LETTERS.index(letter))
            src.append(name)
            ok += 1
            if i % 1000 == 0:
                print(f"{name}: {i}/{len(imgs)} processed, {ok} hands found", flush=True)
        print(f"{name}: done, {ok} usable samples")
    np.savez_compressed(ASL_PUBLIC_DATA,
                        X=np.stack(X), y=np.array(y), src=np.array(src))
    print("saved", len(X), "samples")


if __name__ == "__main__":
    main()
