"""ASL fingerspelling: dataset assembly, training and loading."""
import os

import numpy as np
import torch

from .config import ASL_MODEL, ASL_PUBLIC_DATA, ASL_USER_DATA, LETTERS
from .models import LandmarkMLP
from .training import embedding_map, train_classifier

USER_WEIGHT = 4  # user's own recordings are oversampled: they match the demo hand best


def load_user_data():
    if os.path.exists(ASL_USER_DATA):
        d = np.load(ASL_USER_DATA)
        return d["X"].astype(np.float32), d["y"].astype(np.int64)
    return np.zeros((0, 63), np.float32), np.zeros(0, np.int64)


def save_user_data(X, y):
    np.savez_compressed(ASL_USER_DATA, X=X, y=y)


def build_dataset():
    parts_X, parts_y = [], []
    if os.path.exists(ASL_PUBLIC_DATA):
        d = np.load(ASL_PUBLIC_DATA)
        parts_X.append(d["X"])
        parts_y.append(d["y"])
    Xu, yu = load_user_data()
    for _ in range(USER_WEIGHT if len(Xu) else 0):
        parts_X.append(Xu)
        parts_y.append(yu)
    if not parts_X:
        raise RuntimeError("No ASL data found. Run tools/extract_asl_landmarks.py or record letters.")
    return np.concatenate(parts_X).astype(np.float32), np.concatenate(parts_y).astype(np.int64)


def train_asl(progress=None, epochs=60, val_frac=0.1, seed=0):
    X, y = build_dataset()
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(X))
    n_val = int(len(X) * val_frac)
    va, tr = perm[:n_val], perm[n_val:]
    model = LandmarkMLP(len(LETTERS))
    train_acc = train_classifier(model, X[tr], y[tr], epochs=epochs, lr=3e-3, batch=256,
                                 progress=progress, seed=seed)
    with torch.no_grad():
        pred = model(torch.from_numpy(X[va])).argmax(1).numpy()
    val_acc = float((pred == y[va]).mean()) if n_val else float("nan")
    emap = embedding_map(model, X, y, len(LETTERS))
    torch.save({"state": model.state_dict(), "classes": LETTERS, "val_acc": val_acc,
                "train_acc": train_acc, "n_samples": len(X), "map": emap,
                "glyphs": letter_glyphs(X, y)}, ASL_MODEL)
    return {"val_acc": val_acc, "train_acc": train_acc, "n": len(X)}


def letter_glyphs(X, y):
    """For each letter, the real training pose closest to that letter's average pose.
    Used to draw the on-screen ASL chart, generated from the data itself."""
    out = np.zeros((len(LETTERS), X.shape[1]), np.float32)
    for c in range(len(LETTERS)):
        Xc = X[y == c]
        if len(Xc):
            out[c] = Xc[np.argmin(((Xc - Xc.mean(0)) ** 2).sum(1))]
    return out


def load_asl():
    if not os.path.exists(ASL_MODEL):
        return None, None
    ck = torch.load(ASL_MODEL, map_location="cpu", weights_only=False)
    model = LandmarkMLP(len(ck["classes"]))
    model.load_state_dict(ck["state"])
    model.eval()
    if "glyphs" not in ck and os.path.exists(ASL_PUBLIC_DATA):
        d = np.load(ASL_PUBLIC_DATA)
        ck["glyphs"] = letter_glyphs(d["X"], d["y"])
    return model, ck
