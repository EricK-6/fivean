"""Train the air-drawing sketch CNN on a subset of Google's Quick, Draw! dataset.

Downloads only the first N drawings per category (HTTP range request), so the
full ~100 MB-per-class files are never fetched.

Usage: python train/train_sketch.py [--per-class 12000] [--epochs 6]
"""
import argparse
import ast
import os
import sys
import time
import urllib.parse
import urllib.request

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from handlab.config import DATA, SKETCH_CLASSES, SKETCH_MODEL  # noqa: E402
from handlab.models import SketchCNN, pick_device  # noqa: E402

URL = "https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/{}.npy"
CACHE = os.path.join(DATA, "quickdraw")


def fetch_class(name: str, n: int) -> np.ndarray:
    path = os.path.join(CACHE, f"{name.replace(' ', '_')}_{n}.npy")
    if os.path.exists(path):
        return np.load(path)
    url = URL.format(urllib.parse.quote(name))
    head = urllib.request.urlopen(urllib.request.Request(url, headers={"Range": "bytes=0-255"})).read()
    assert head[:6] == b"\x93NUMPY", f"unexpected file format for {name}"
    major = head[6]
    hlen = int.from_bytes(head[8:10], "little") if major == 1 else int.from_bytes(head[8:12], "little")
    start = (10 if major == 1 else 12) + hlen
    header = ast.literal_eval(head[start - hlen:start].decode("latin1"))
    total = header["shape"][0]
    n = min(n, total)
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{start + n * 784 - 1}"})
    raw = urllib.request.urlopen(req).read()
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(n, 28, 28)
    os.makedirs(CACHE, exist_ok=True)
    np.save(path, arr)
    return arr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=12000)
    ap.add_argument("--epochs", type=int, default=6)
    args = ap.parse_args()

    xs, ys = [], []
    for i, name in enumerate(SKETCH_CLASSES):
        t = time.time()
        arr = fetch_class(name, args.per_class)
        xs.append(arr)
        ys.append(np.full(len(arr), i))
        print(f"  {name:12s} {len(arr):6d} drawings ({time.time() - t:.1f}s)", flush=True)
    X = torch.from_numpy(np.concatenate(xs)).float().div_(255).unsqueeze(1)
    Y = torch.from_numpy(np.concatenate(ys)).long()
    g = torch.Generator().manual_seed(0)
    perm = torch.randperm(len(X), generator=g)
    n_val = len(X) // 20
    Xv, Yv, Xt, Yt = X[perm[:n_val]], Y[perm[:n_val]], X[perm[n_val:]], Y[perm[n_val:]]

    dev = pick_device()
    model = SketchCNN(len(SKETCH_CLASSES)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    steps = args.epochs * (len(Xt) // 256)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=steps)
    print(f"training on {dev}: {len(Xt)} train / {len(Xv)} val, {len(SKETCH_CLASSES)} classes")
    for ep in range(args.epochs):
        model.train()
        idx = torch.randperm(len(Xt))
        t, tot = time.time(), 0.0
        for b in range(len(Xt) // 256):
            j = idx[b * 256:(b + 1) * 256]
            xb, yb = Xt[j].to(dev), Yt[j].to(dev)
            # augmentation: random affine (shift/scale/rotate) like shaky air drawing
            theta = _random_affine(len(xb)).to(dev)
            grid = F.affine_grid(theta, xb.shape, align_corners=False)
            xb = F.grid_sample(xb, grid, align_corners=False)
            loss = F.cross_entropy(model(xb), yb, label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        model.eval()
        with torch.no_grad():
            correct = sum((model(Xv[k:k + 1024].to(dev)).argmax(1).cpu() == Yv[k:k + 1024]).sum().item()
                          for k in range(0, len(Xv), 1024))
        print(f"epoch {ep + 1}/{args.epochs}  loss {tot / (b + 1):.3f}  val acc {correct / len(Xv):.3f}"
              f"  ({time.time() - t:.0f}s)", flush=True)
    torch.save({"state": model.cpu().state_dict(), "classes": SKETCH_CLASSES,
                "val_acc": correct / len(Xv)}, SKETCH_MODEL)
    print("saved", SKETCH_MODEL)


def _random_affine(n):
    ang = (torch.rand(n) - 0.5) * 0.4
    sc = 1 + (torch.rand(n) - 0.5) * 0.25
    tx, ty = (torch.rand(n) - 0.5) * 0.15, (torch.rand(n) - 0.5) * 0.15
    c, s = torch.cos(ang) * sc, torch.sin(ang) * sc
    return torch.stack([torch.stack([c, -s, tx], 1), torch.stack([s, c, ty], 1)], 1)


if __name__ == "__main__":
    main()
