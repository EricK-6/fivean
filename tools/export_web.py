"""Export the PyTorch sketch CNN for the web app (TensorFlow.js).

BatchNorm is folded into the preceding convolution, so the browser only runs
conv + bias + ReLU. Weights go to a flat float32 .bin with a JSON manifest.

Usage: python tools/export_web.py
Output: web/models/sketch_cnn.json, web/models/sketch_cnn.bin
"""
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from handlab.config import SKETCH_MODEL  # noqa: E402
from handlab.models import SketchCNN  # noqa: E402

OUT = os.path.join(ROOT, "web", "models")


def fold(conv, bn):
    w = conv.weight.detach().numpy()            # (out, in, kh, kw)
    b = conv.bias.detach().numpy()
    g, beta = bn.weight.detach().numpy(), bn.bias.detach().numpy()
    mean, var = bn.running_mean.numpy(), bn.running_var.numpy()
    k = g / np.sqrt(var + bn.eps)
    w = w * k[:, None, None, None]
    b = (b - mean) * k + beta
    return w.transpose(2, 3, 1, 0), b             # TF layout (kh, kw, in, out)


def main():
    ck = torch.load(SKETCH_MODEL, map_location="cpu", weights_only=False)
    m = SketchCNN(len(ck["classes"]))
    m.load_state_dict(ck["state"])
    m.eval()
    tensors = []
    for bi, blk in enumerate([m.b1, m.b2, m.b3], 1):
        for ci, (conv, bn) in enumerate([(blk[0], blk[1]), (blk[3], blk[4])], 1):
            w, b = fold(conv, bn)
            tensors += [(f"b{bi}c{ci}_w", w), (f"b{bi}c{ci}_b", b)]
    lin = m.head[3]
    tensors += [("fc_w", lin.weight.detach().numpy().T), ("fc_b", lin.bias.detach().numpy())]

    os.makedirs(OUT, exist_ok=True)
    manifest, off, blobs = [], 0, []
    for name, arr in tensors:
        arr = np.ascontiguousarray(arr, np.float32)
        manifest.append({"name": name, "shape": list(arr.shape), "offset": off})
        off += arr.size
        blobs.append(arr.reshape(-1))
    np.concatenate(blobs).astype("<f4").tofile(os.path.join(OUT, "sketch_cnn.bin"))

    # reference outputs so the browser port can be verified against PyTorch
    rng = np.random.default_rng(0)
    ref = rng.random((2, 1, 28, 28)).astype(np.float32) ** 4
    with torch.no_grad():
        logits = m(torch.from_numpy(ref)).numpy()
    with open(os.path.join(OUT, "sketch_cnn.json"), "w") as f:
        json.dump({"classes": ck["classes"], "val_acc": ck.get("val_acc"), "tensors": manifest,
                   "n_train": len(ck["classes"]) * 12000,
                   "test": {"input": ref.reshape(2, -1).round(6).tolist(),
                            "logits": logits.round(5).tolist()}}, f)
    print(f"exported {off:,} parameters ({off * 4 / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
