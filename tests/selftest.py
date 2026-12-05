"""Headless end-to-end test: drives every mode with real hand photos, no camera needed.

Usage: python tests/selftest.py [--shots DIR]
"""
import argparse
import io
import os
import sys
import time

os.environ["HANDLAB_MUTE"] = "1"
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from handlab.app import App  # noqa: E402
from handlab.config import DATA  # noqa: E402
from handlab.modes.draw import rasterize  # noqa: E402
from handlab.modes.rps import MOVES  # noqa: E402

BLANK = np.full((720, 1280, 3), 90, np.uint8)
RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name} {detail}")


def hand_frames():
    """One 1280x720 frame per letter, using the public dataset photos."""
    import pyarrow.parquet as pq
    from PIL import Image
    t = pq.read_table(os.path.join(DATA, "raw/marx/train.parquet"))
    labels = t.column("label").to_pylist()
    imgs = t.column("image")
    out = {}
    for letter in "ABLVYW":
        idxs = [i for i, lab in enumerate(labels) if lab == ord(letter) - 65][:15]
        out[letter] = []
        for i in idxs:
            im = np.asarray(Image.open(io.BytesIO(imgs[i].as_py()["bytes"])).convert("RGB"))[:, :, ::-1]
            s = 560 / max(im.shape[:2])
            im = cv2.resize(im, None, fx=s, fy=s)
            f = BLANK.copy()
            y, x = (720 - im.shape[0]) // 2, (1280 - im.shape[1]) // 2
            f[y:y + im.shape[0], x:x + im.shape[1]] = im
            out[letter].append(f)
    return out


def run(app, frame, seconds):
    t = time.time()
    out = None
    while time.time() - t < seconds:
        out = app.step(frame)
    return out


def detected(app, frames):
    """First frame of the list where MediaPipe finds a hand."""
    for f in frames:
        for _ in range(3):
            app.step(f)
        if app.hands:
            return f
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shots", default=None, help="save screenshots here")
    args = ap.parse_args()
    shots = args.shots
    if shots:
        os.makedirs(shots, exist_ok=True)

    def shot(name, img):
        if shots and img is not None:
            cv2.imwrite(os.path.join(shots, f"{name}.jpg"), img)

    app = App(headless=True)
    frames = hand_frames()
    good = {k: detected(app, v) for k, v in frames.items()}
    check("hand tracking finds hands in photos", all(v is not None for v in good.values()),
          str({k: v is not None for k, v in good.items()}))

    # ---------------- 1. Sign language
    print("Sign language")
    app.switch(0)
    sign = app.mode
    check("ASL model loaded", sign.model is not None)
    typed = []
    for letter in "LYBV":
        f = good[letter]
        run(app, BLANK, 0.3)
        sign.text = ""
        out = run(app, f, 1.6)
        typed.append(sign.text[:1])
        shot(f"sign_{letter}", out)
    check("fingerspelling L Y B V", sum(a == b for a, b in zip(typed, "LYBV")) >= 3, f"typed {typed}")
    sign.text = "HEL"
    run(app, good["L"], 0.1)
    app.on_key(9)  # Tab autocomplete
    check("autocomplete HEL -> HELLO", sign.text.strip() == "HELLO", repr(sign.text))
    sign.text = "HI"
    run(app, BLANK, 1.5)
    check("hiding hand inserts word break", sign.text == "HI ", repr(sign.text))
    app.xray = True
    shot("sign_xray", run(app, good["V"], 0.5))
    app.help = True
    shot("help", run(app, good["V"], 0.1))
    app.help = app.xray = False
    app.on_key(ord("g"))
    shot("sign_chart", run(app, good["V"], 0.4))
    check("ASL chart has glyphs for all letters", sign.glyphs is not None and len(sign.glyphs) == 26)
    app.on_key(ord("g"))
    sign.text = ""
    shot("hand_prompt", run(app, BLANK, 3.4))

    # ---------------- 2. Teach it live
    print("Teach it live")
    app.switch(1)
    teach = app.mode
    shot("title_card", app.step(BLANK))
    for letter, name in [("V", "Peace"), ("B", "Stop")]:
        app.on_key(ord("n"))
        out = run(app, good[letter], 2.1)
        shot(f"teach_countdown_{name}", out)
        run(app, good[letter], 4.1)
        for ch in name:
            app.on_key(ord(ch))
        shot(f"teach_naming_{name}", app.step(good[letter]))
        app.on_key(13)
    t = time.time()
    out = None
    while teach.trainer.running and time.time() - t < 60:
        out = app.step(good["V"])
    shot("teach_training", out)
    app.step(good["V"])  # the app picks up the finished model on the next frame
    check("teach: training finished", teach.model is not None,
          f"in {time.time() - t:.1f}s {teach.trainer.error or ''}")
    check("teach: names stored", [c["name"] for c in teach.classes] == ["Peace", "Stop"])
    out = run(app, good["V"], 1.0)
    p1 = teach.probs.copy() if teach.probs is not None else None
    shot("teach_predict_peace", out)
    run(app, BLANK, 0.2)
    out = run(app, good["B"], 1.0)
    p2 = teach.probs.copy() if teach.probs is not None else None
    shot("teach_predict_stop", out)
    check("teach: recognizes both gestures", p1 is not None and p2 is not None
          and p1.argmax() == 0 and p2.argmax() == 1,
          f"{None if p1 is None else p1.round(2)} {None if p2 is None else p2.round(2)}")
    app.xray = True
    shot("teach_xray", run(app, good["V"], 0.3))
    app.xray = False

    # ---------------- 3. Air draw
    print("Air draw")
    app.switch(2)
    draw = app.mode
    check("sketch model loaded", draw.model is not None)
    th = np.linspace(0, 2 * np.pi, 60)
    shapes = {
        "circle": [list(zip(640 + 150 * np.cos(th), 360 + 150 * np.sin(th)))],
        "triangle": [[(640, 200), (800, 480), (480, 480), (640, 200)]],
        "square": [[(500, 220), (780, 220), (780, 500), (500, 500), (500, 220)]],
        "sun": [list(zip(640 + 80 * np.cos(th), 360 + 80 * np.sin(th)))] +
               [[(640 + 110 * np.cos(a), 360 + 110 * np.sin(a)), (640 + 170 * np.cos(a), 360 + 170 * np.sin(a))]
                for a in np.linspace(0, 2 * np.pi, 9)[:-1]],
    }
    hits = []
    for name, strokes in shapes.items():
        draw.clear()
        draw.strokes = [list(s) for s in strokes]
        draw.dirty = True
        out = run(app, BLANK, 1.3)
        top3 = [draw.classes[i] for i in np.argsort(-draw.probs)[:3]]
        hits.append(name in top3)
        print(f"     {name:9s} -> {top3}")
        shot(f"draw_{name}", out)
    check("sketch CNN recognizes simple shapes (top-3)", sum(hits) >= 3, f"{sum(hits)}/{len(hits)}")
    r = rasterize(shapes["circle"])
    ink = (r > 30).mean()
    check("raster ink density close to Quick, Draw! (~0.22)", 0.1 < ink < 0.35, f"{ink:.3f}")
    app.xray = True
    shot("draw_xray", run(app, BLANK, 0.3))
    app.xray = False
    app.on_key(ord("g"))
    shot("draw_challenge", run(app, BLANK, 0.3))
    app.on_key(ord("g"))

    # ---------------- 4. Rock paper scissors
    print("Rock paper scissors")
    app.switch(3)
    rps = app.mode
    run(app, BLANK, 2.0)  # let the opponent pretrain
    played = []
    for move_letter, expect in [("V", 2), ("B", 1), ("V", 2)]:
        app.on_key(32)
        t = time.time()
        while rps.state != "result" and time.time() - t < 6:
            out = app.step(good[move_letter])
        played.append(rps.player_move)
        shot(f"rps_result_{MOVES[expect]}", run(app, good[move_letter], 0.3))
        run(app, BLANK, 2.8)
    check("rps: reads scissors/paper", played == [2, 1, 2], str(played))
    check("rps: opponent learned from history", len(rps.opp.history) == 3)
    app.xray = True
    shot("rps_xray", run(app, BLANK, 0.3))

    # ---------------- perf
    app.xray = False
    app.switch(0)
    n, t = 60, time.time()
    for _ in range(n):
        app.step(good["L"])
    fps = n / (time.time() - t)
    check("pipeline runs in real time (>= 20 fps)", fps >= 20, f"{fps:.0f} fps incl. tracking + UI")

    app.tracker.close()
    print(f"\n{sum(RESULTS)}/{len(RESULTS)} checks passed")
    sys.exit(0 if all(RESULTS) else 1)


if __name__ == "__main__":
    main()
