"""Training helpers shared by offline scripts and live (in-app) training."""
import threading
import time

import numpy as np
import torch
import torch.nn.functional as F

from .features import augment


def train_classifier(model, X, y, epochs=40, lr=3e-3, batch=256, aug=True, seq=False,
                     progress=None, stop=None, seed=0, device="cpu", weight_decay=1e-4):
    """Train `model` on numpy X (N, 63) or (N, T, 63) and y (N,).

    progress(epoch, epochs, loss, acc) is called after each epoch.
    Returns final training accuracy.
    """
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    n = len(X)
    steps_per = max(1, int(np.ceil(n / batch)))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps_per)
    acc = 0.0
    for ep in range(epochs):
        idx = rng.permutation(n)
        tot, correct = 0.0, 0
        for b in range(steps_per):
            j = idx[b * batch:(b + 1) * batch]
            if len(j) < 2:  # BatchNorm needs >1 sample
                sched.step()
                continue
            xb = X[j]
            if aug:
                xb = augment_seq(xb, rng) if seq else augment(xb, rng)
            xt = torch.from_numpy(np.ascontiguousarray(xb, dtype=np.float32)).to(device)
            yt = torch.from_numpy(y[j]).long().to(device)
            out = model(xt)
            loss = F.cross_entropy(out, yt, label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(j)
            correct += (out.argmax(1) == yt).sum().item()
        acc = correct / n
        if progress:
            progress(ep + 1, epochs, tot / n, acc)
        if stop is not None and stop.is_set():
            break
    model.cpu().eval()
    return acc


def augment_seq(x, rng):
    """Apply the same random rotation/scale to every frame of each sequence."""
    T = x.shape[1]
    # re-seeding per frame gives every frame of a sequence the same transform
    seed = rng.integers(1 << 31)
    out = np.empty_like(x)
    for t in range(T):
        out[:, t] = augment(x[:, t], np.random.default_rng(seed))
    # temporal speed jitter: randomly drop/duplicate a frame
    if rng.random() < 0.5:
        k = rng.integers(1, T - 1)
        out = np.concatenate([out[:, :k], out[:, k + 1:], out[:, -1:]], 1)
    return out.astype(np.float32)


@torch.no_grad()
def embedding_map(model, X, y, n_classes, max_points=1500, seed=0):
    """PCA of the model's penultimate layer -> 2D map for the X-ray view."""
    model.eval()
    rng = np.random.default_rng(seed)
    if len(X) > max_points:
        keep = rng.choice(len(X), max_points, replace=False)
        X, y = X[keep], y[keep]
    E = model.embed(torch.from_numpy(np.asarray(X, np.float32))).numpy()
    mean = E.mean(0)
    # Between-class PCA: axes that separate the class centroids best, so clusters
    # spread out on screen. With <3 classes, the second axis comes from the
    # remaining within-class variance.
    present = [c for c in range(n_classes) if np.any(y == c)]
    C = np.stack([E[y == c].mean(0) for c in present]) - mean
    _, _, vt = np.linalg.svd(C, full_matrices=False)
    k = min(2, max(1, len(present) - 1))
    comps = vt[:k]
    if k < 2:
        R = (E - mean) - ((E - mean) @ comps.T) @ comps
        _, _, vt2 = np.linalg.svd(R, full_matrices=False)
        comps = np.concatenate([comps, vt2[:1]])
    P = (E - mean) @ comps.T
    lo, hi = np.percentile(P, 1, axis=0), np.percentile(P, 99, axis=0)
    margin = (hi - lo) * 0.12 + 1e-3
    lo, hi = lo - margin, hi + margin
    cents = np.array([P[y == c].mean(0) if np.any(y == c) else np.zeros(2) for c in range(n_classes)])
    return {"mean": mean.astype(np.float32), "comps": comps.astype(np.float32),
            "points": P.astype(np.float32), "labels": y.astype(np.int64),
            "centroids": cents.astype(np.float32), "lo": lo.astype(np.float32),
            "hi": hi.astype(np.float32)}


class BackgroundTrainer:
    """Runs a training function in a thread and exposes live progress."""

    def __init__(self):
        self.thread = None
        self.history = []   # list of (loss, acc)
        self.epoch = 0
        self.epochs = 0
        self.result = None
        self.error = None
        self.started = 0.0
        self.finished = 0.0

    @property
    def running(self):
        return self.thread is not None and self.thread.is_alive()

    def start(self, fn):
        if self.running:
            return False
        self.history, self.epoch, self.result, self.error = [], 0, None, None
        self.started, self.finished = time.time(), 0.0

        def progress(ep, eps, loss, acc):
            self.epoch, self.epochs = ep, eps
            self.history.append((loss, acc))

        def run():
            try:
                self.result = fn(progress)
            except Exception as e:  # surfaced in the UI instead of crashing the demo
                self.error = repr(e)
            self.finished = time.time()

        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()
        return True
