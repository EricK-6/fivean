"""Train the ASL fingerspelling classifier (public data + your own recordings).

Usage: python train/train_asl.py [--epochs 60]
"""
import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from fivean.asl import train_asl  # noqa: E402
from fivean.config import ASL_MODEL  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    args = ap.parse_args()
    t = time.time()

    def progress(ep, eps, loss, acc):
        if ep % 10 == 0 or ep == eps:
            print(f"epoch {ep:3d}/{eps}  loss {loss:.3f}  train acc {acc:.3f}", flush=True)

    r = train_asl(progress, epochs=args.epochs)
    print(f"samples {r['n']} ({r['rows']} rows)  val acc {r['val_acc']:.3f} on held-out samples  ({time.time() - t:.0f}s)")
    print("saved", ASL_MODEL)


if __name__ == "__main__":
    main()
