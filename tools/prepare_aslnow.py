"""Turn the ASLNow! fingerspelling dataset into training features.

Dataset: sid220/asl-now-fingerspelling on Hugging Face (MIT License). Several people
signed ASL letters into webcams; MediaPipe's web hand landmarker recorded 21 landmarks
per sample, x and y normalized by the image width and height.

Two things the files don't record are covered by variants of every sample:
- the camera's aspect ratio (x is a fraction of an unknown width): 4:3 and 16:9;
- which hand signed: each sample also appears mirrored. In ASL no letter is the mirror
  image of a different letter, so this teaches left- and right-handed signing alike.

Usage:
    python -c "from huggingface_hub import snapshot_download; snapshot_download('sid220/asl-now-fingerspelling', repo_type='dataset', local_dir='data.nosync/raw/aslnow')"
    python tools/prepare_aslnow.py
Output: data.nosync/asl_aslnow.npz with X (N, 63), y (N,), group (N,) = source sample id.
"""
import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from fivean.config import ASL_PUBLIC_DATA, DATA, LETTERS  # noqa: E402
from fivean.features import normalize  # noqa: E402

ASPECTS = [4 / 3, 16 / 9]


def main():
    X, y, group = [], [], []
    n = 0
    for li, letter in enumerate(LETTERS):
        for f in sorted(glob.glob(os.path.join(DATA, "raw", "aslnow", letter, "*.json"))):
            pts = json.load(open(f))
            if len(pts) != 21:
                continue
            raw = np.array([[p["x"], p["y"], p["z"]] for p in pts], np.float32)
            for aspect in ASPECTS:
                lm = raw.copy()
                lm[:, 0] *= aspect
                lm[:, 2] *= aspect
                for mirrored in (False, True):
                    X.append(normalize(lm, mirrored))
                    y.append(li)
                    group.append(n)
            n += 1
    np.savez_compressed(ASL_PUBLIC_DATA, X=np.stack(X), y=np.array(y), group=np.array(group))
    print(f"{n} samples from ASLNow! -> {len(X)} feature rows ({len(ASPECTS) * 2} variants each)")
    print("per letter:", dict(zip(LETTERS, np.bincount(np.array(y)[::4], minlength=26).tolist())))


if __name__ == "__main__":
    main()
