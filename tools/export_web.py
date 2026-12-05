"""Export the PyTorch models for the web app.

- Sketch CNN (Air Draw)      -> web/models/sketch_cnn.{json,bin}   (run with TensorFlow.js)
- ASL letter MLP (Sign)     -> web/models/asl_mlp.{json,bin}      (run in plain JavaScript)

BatchNorm is folded into the preceding layer, so the browser only needs
weights, biases and activations. Weights go to a flat float32 .bin with a JSON
manifest, plus reference inputs/outputs so the JavaScript port can be verified.

Usage: python tools/export_web.py
"""
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from fivean.asl import load_asl  # noqa: E402
from fivean.config import ASL_PUBLIC_DATA, SKETCH_MODEL  # noqa: E402
from fivean.models import SketchCNN  # noqa: E402

OUT = os.path.join(ROOT, "web", "models")


def bn_scale(bn):
    k = bn.weight.detach().numpy() / np.sqrt(bn.running_var.numpy() + bn.eps)
    return k, bn.bias.detach().numpy() - bn.running_mean.numpy() * k


def fold_conv(conv, bn):
    k, shift = bn_scale(bn)
    w = conv.weight.detach().numpy() * k[:, None, None, None]   # (out, in, kh, kw)
    b = conv.bias.detach().numpy() * k + shift
    return w.transpose(2, 3, 1, 0), b                             # TF layout (kh, kw, in, out)


def fold_linear(lin, bn=None):
    w = lin.weight.detach().numpy()                               # (out, in)
    b = lin.bias.detach().numpy()
    if bn is not None:
        k, shift = bn_scale(bn)
        w, b = w * k[:, None], b * k + shift
    return w.T, b                                                 # (in, out)


def write(name, tensors, meta):
    manifest, off, blobs = [], 0, []
    for tname, arr in tensors:
        arr = np.ascontiguousarray(arr, np.float32)
        manifest.append({"name": tname, "shape": list(arr.shape), "offset": off})
        off += arr.size
        blobs.append(arr.reshape(-1))
    np.concatenate(blobs).astype("<f4").tofile(os.path.join(OUT, f"{name}.bin"))
    with open(os.path.join(OUT, f"{name}.json"), "w") as f:
        json.dump({**meta, "tensors": manifest}, f)
    print(f"{name}: {off:,} parameters ({off * 4 / 1e6:.2f} MB)")


def export_sketch():
    ck = torch.load(SKETCH_MODEL, map_location="cpu", weights_only=False)
    m = SketchCNN(len(ck["classes"]))
    m.load_state_dict(ck["state"])
    m.eval()
    tensors = []
    for bi, blk in enumerate([m.b1, m.b2, m.b3], 1):
        for ci, (conv, bn) in enumerate([(blk[0], blk[1]), (blk[3], blk[4])], 1):
            w, b = fold_conv(conv, bn)
            tensors += [(f"b{bi}c{ci}_w", w), (f"b{bi}c{ci}_b", b)]
    w, b = fold_linear(m.head[3])
    tensors += [("fc_w", w), ("fc_b", b)]
    ref = np.random.default_rng(0).random((2, 1, 28, 28)).astype(np.float32) ** 4
    with torch.no_grad():
        logits = m(torch.from_numpy(ref)).numpy()
    write("sketch_cnn", tensors, {
        "classes": ck["classes"], "val_acc": ck.get("val_acc"), "n_train": len(ck["classes"]) * 12000,
        "test": {"input": ref.reshape(2, -1).round(6).tolist(), "logits": logits.round(5).tolist()}})


def export_asl():
    model, ck = load_asl()
    body = model.body  # Linear, BN, GELU, Dropout, Linear, BN, GELU, Dropout, Linear, GELU
    tensors = []
    for name, (lin, bn) in [("l1", (body[0], body[1])), ("l2", (body[4], body[5])), ("l3", (body[8], None))]:
        w, b = fold_linear(lin, bn)
        tensors += [(f"{name}_w", w), (f"{name}_b", b)]
    w, b = fold_linear(model.head)
    tensors += [("head_w", w), ("head_b", b)]
    d = np.load(ASL_PUBLIC_DATA)
    pick = np.random.default_rng(1).choice(len(d["X"]), 6, replace=False)
    ref = d["X"][pick].astype(np.float32)
    with torch.no_grad():
        probs = torch.softmax(model(torch.from_numpy(ref)), 1).numpy()
    write("asl_mlp", tensors, {
        "classes": ck["classes"], "val_acc": ck.get("val_acc"), "n_samples": ck.get("n_samples"),
        "dataset": ck.get("dataset"),
        "glyphs": np.asarray(ck["glyphs"]).round(3).tolist(),  # most typical training pose per letter
        "test": {"input": ref.round(6).tolist(), "probs": probs.round(6).tolist(),
                 "labels": [ck["classes"][i] for i in d["y"][pick]]}})


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    export_sketch()
    export_asl()
