"""Mode 1: ASL fingerspelling -> text -> speech."""
import time

import cv2
import numpy as np
import torch

from .. import ui
from ..asl import load_asl, load_user_data, save_user_data, train_asl
from ..config import LETTERS
from ..training import BackgroundTrainer
from .base import EmbeddingMap, Mode, feature_strip, loss_curve, speak

HOLD = 0.65          # seconds a letter must be held to be typed
MIN_CONF = 0.55      # smoothed confidence needed to start holding
RELEASE = 0.30       # seconds of a different shape before the same letter can repeat
SPACE_AFTER = 1.1    # seconds without a hand -> word break
REC_COUNTDOWN = 1.5
REC_SECONDS = 3.0

WORDS = """hello hi hey thanks thank you yes no please sorry love like good great nice cool
name my your me we they he she it is am are was be the a an and or but to of in on at for
with from this that what who where when why how can do does did not go come see look help
want need know think hand sign language deep learning computer vision demo python torch
camera ai robot world friend family happy sad morning night day today tomorrow time
food water eat drink home school work play fun game okay ok bye goodbye welcome nice meet
again more less big small fast slow new old best happy birthday name live from korea seoul
usa english learn teach student teacher class project neural network model data train test""".split()


class SignMode(Mode):
    name = "Sign Language"
    tagline = "ASL fingerspelling to text and speech"
    keys = [("Hold", "a letter to type it"), ("Hide hand", "word break"), ("Enter", "speak"),
            ("Tab", "autocomplete"), ("Bksp", "delete"), ("C", "clear"), ("G", "ASL alphabet chart"),
            ("V", "voice on/off"), ("R", "record your own letter"), ("T", "retrain")]
    hints = [("Hold", "type letter"), ("Hide hand", "space"), ("Enter", "speak"), ("Tab", "complete"),
             ("G", "ASL chart"), ("R", "record"), ("T", "retrain")]

    def __init__(self, app):
        super().__init__(app)
        self.trainer = BackgroundTrainer()
        self._load()
        self.text = ""
        self.voice = True
        self._reset_hold()
        self.no_hand_t = 0.0
        self.rec = None  # None | {"stage": "armed"|"countdown"|"rec", ...}
        self.last_ms = 0.0
        self.chart = False
        self.commit_t = 0.0
        self._chart_img = None

    def wants_hand_prompt(self):
        return not self.text.strip() and not self.rec and not self.chart

    # ---------------------------------------------------------------- model
    def _load(self):
        self.model, self.ck = load_asl()
        self.emap = EmbeddingMap(self.ck["map"], LETTERS) if self.ck and "map" in self.ck else None
        self.glyphs = self.ck.get("glyphs") if self.ck else None
        self._chart_img = None
        self.probs = np.zeros(len(LETTERS), np.float32)
        self.emb = None

    def _reset_hold(self):
        self.cand, self.hold_t = None, 0.0
        self.last_committed, self.other_t, self.released = None, 0.0, True

    # ---------------------------------------------------------------- frame
    def update(self, frame, hands, dt):
        H, W = frame.shape[:2]
        if self.trainer.result is not None or self.trainer.error is not None:
            self._finish_training()

        hand = hands[0] if hands else None
        if hand is not None and self.model is not None:
            ui.draw_hand(frame, hand)
            t = time.perf_counter()
            with torch.no_grad():
                emb = self.model.embed(torch.from_numpy(hand.feat[None]))
                p = torch.softmax(self.model.head(emb), 1)[0].numpy()
            self.last_ms = (time.perf_counter() - t) * 1000
            self.emb = emb[0].numpy()
            if self.emap:
                self.emap.push(self.emb)
            self.probs = p if self.no_hand_t > 0 else 0.55 * self.probs + 0.45 * p
            self.no_hand_t = 0.0
            if not self.rec:
                self._typing_logic(dt)
            self._draw_letter_bubble(frame, hand)
        elif hand is None:
            self.no_hand_t += dt
            self.cand, self.hold_t, self.released = None, 0.0, True
            if self.no_hand_t > SPACE_AFTER and self.text and not self.text.endswith(" "):
                self._commit(" ")
            if self.emap and self.no_hand_t > 0.5:
                self.emap.clear_trail()

        if self.rec:
            self._record_logic(frame, hand, dt)

        self._draw_sentence(frame)
        if self.model is None:
            ui.panel(frame, W // 2 - 330, H // 2 - 50, 660, 100, 0.85)
            ui.put_text(frame, "No ASL model yet", (W // 2, H // 2 - 18), 30, ui.WARN, "bold", "cm")
            ui.put_text(frame, "Run  python train/train_asl.py  or press R to record letters, then T",
                        (W // 2, H // 2 + 22), 18, ui.MUTED, "regular", "cm")
        elif not self.app.xray and not self.chart and hand is not None:
            self._draw_top5(frame, W - 300, 90)
        self._draw_training(frame)
        if self.chart:
            self._draw_chart(frame)

    def _typing_logic(self, dt):
        top = int(self.probs.argmax())
        conf = float(self.probs[top])
        if top != self.last_committed:
            self.other_t += dt
            if self.other_t > RELEASE:
                self.released = True
        else:
            self.other_t = 0.0
        if conf >= MIN_CONF and top == self.cand:
            self.hold_t += dt
        else:
            self.cand, self.hold_t = (top if conf >= MIN_CONF else None), 0.0
        if self.cand is not None and self.hold_t >= HOLD and (self.cand != self.last_committed or self.released):
            self._commit(LETTERS[self.cand])
            self.last_committed, self.released, self.other_t, self.hold_t = self.cand, False, 0.0, 0.0

    def _commit(self, ch):
        if ch == " ":
            word = self.text.split(" ")[-1] if self.text else ""
            self.text += " "
            if self.voice and word:
                speak(word.lower())
        else:
            self.text += ch
            self.commit_t = time.time()
        self.text = self.text[-120:]

    # ---------------------------------------------------------------- ASL chart
    def _draw_chart(self, frame):
        """Alphabet reference built from the most typical training pose per letter."""
        H, W = frame.shape[:2]
        if self.glyphs is None:
            return
        cols, tile = 13, 84
        cw, ch = cols * tile + 40, 2 * (tile + 26) + 70
        x0, y0 = W // 2 - cw // 2, 110
        if self._chart_img is None:
            img = np.zeros((ch, cw, 3), np.uint8)
            img[:] = (34, 30, 28)
            for i, L in enumerate(LETTERS):
                tx, ty = 20 + (i % cols) * tile, 56 + (i // cols) * (tile + 26)
                cv2.rectangle(img, (tx + 3, ty), (tx + tile - 3, ty + tile + 20), (52, 47, 44), -1)
                ui.glyph(img, self.glyphs[i], tx + tile // 2, ty + tile // 2 - 2, tile - 14, None, 3,
                         joints="tips")
                ui.put_text(img, L, (tx + tile // 2, ty + tile + 8), 18, ui.WHITE, "bold", "cm")
            ui.put_text(img, "ASL alphabet (learned from the training data, as the camera sees it)", (20, 16),
                        18, ui.WHITE, "medium")
            self._chart_img = img
        ui.panel(frame, x0 - 6, y0 - 6, cw + 12, ch + 12, 0.6, radius=18)
        roi = frame[y0:y0 + ch, x0:x0 + cw]
        cv2.addWeighted(self._chart_img[:roi.shape[0], :roi.shape[1]], 0.94, roi, 0.06, 0, roi)
        if self.app.hands and self.model is not None:  # highlight what you're signing now
            i = int(self.probs.argmax())
            tx, ty = x0 + 20 + (i % cols) * tile, y0 + 56 + (i // cols) * (tile + 26)
            cv2.rectangle(frame, (tx + 2, ty - 1), (tx + tile - 2, ty + tile + 21), ui.GOOD, 2, cv2.LINE_AA)
        ui.put_text(frame, "G to close", (x0 + cw - 16, y0 + 18), 15, ui.MUTED, "regular", "rt")

    # ---------------------------------------------------------------- recording
    def _record_logic(self, frame, hand, dt):
        H, W = frame.shape[:2]
        r = self.rec
        ui.panel(frame, W // 2 - 280, H // 2 - 90, 560, 150, 0.85)
        if r["stage"] == "armed":
            ui.put_text(frame, "Record your own letter", (W // 2, H // 2 - 55), 28, ui.WHITE, "bold", "cm")
            ui.put_text(frame, "Make the hand shape, then press its letter key", (W // 2, H // 2 - 10),
                        20, ui.MUTED, "regular", "cm")
            ui.put_text(frame, "Esc to cancel", (W // 2, H // 2 + 25), 16, ui.MUTED, "regular", "cm")
            return
        r["t"] += dt
        if r["stage"] == "countdown":
            left = REC_COUNTDOWN - r["t"]
            ui.put_text(frame, f"Get ready: {r['letter']}", (W // 2, H // 2 - 50), 30, ui.WHITE, "bold", "cm")
            ui.put_text(frame, f"{left:.1f}s", (W // 2, H // 2), 40, ui.WARN, "bold", "cm")
            if left <= 0:
                r.update(stage="rec", t=0.0)
        elif r["stage"] == "rec":
            if hand is not None:
                r["X"].append(hand.feat)
            frac = r["t"] / REC_SECONDS
            ui.put_text(frame, f"Recording {r['letter']}   move your hand a little", (W // 2, H // 2 - 50),
                        26, ui.BAD, "bold", "cm")
            ui.bar(frame, W // 2 - 220, H // 2 - 5, 440, 14, frac, ui.BAD)
            ui.put_text(frame, f"{len(r['X'])} samples", (W // 2, H // 2 + 35), 18, ui.MUTED, "regular", "cm")
            if frac >= 1:
                self._save_recording()

    def _save_recording(self):
        r, self.rec = self.rec, None
        if len(r["X"]) < 10:
            self.app.toast("No hand seen. Try again (R)", ui.WARN)
            return
        Xu, yu = load_user_data()
        Xn = np.stack(r["X"]).astype(np.float32)
        Xu = np.concatenate([Xu, Xn])
        yu = np.concatenate([yu, np.full(len(Xn), LETTERS.index(r["letter"]), np.int64)])
        save_user_data(Xu, yu)
        self.app.toast(f"Saved {len(Xn)} samples of '{r['letter']}'. Press T to retrain.")

    # ---------------------------------------------------------------- training
    def _draw_training(self, frame):
        tr = self.trainer
        if not tr.running:
            return
        H, W = frame.shape[:2]
        ui.panel(frame, 20, H - 330, 380, 170, 0.85)
        ui.put_text(frame, f"Retraining ASL network  epoch {tr.epoch}/{tr.epochs or '?'}", (36, H - 318),
                    17, ui.WHITE, "medium")
        loss_curve(frame, tr.history, 36, H - 290, 348, 120, "")

    def _finish_training(self):
        tr = self.trainer
        if tr.error:
            self.app.toast(f"Training failed: {tr.error[:60]}", ui.BAD, 4)
        else:
            self._load()
            self.app.toast(f"New model ready. Validation accuracy {tr.result['val_acc'] * 100:.1f}%", ui.GOOD, 3.5)
        tr.result = tr.error = None

    # ---------------------------------------------------------------- drawing
    def _draw_letter_bubble(self, frame, hand):
        x0, y0, x1, y1 = hand.bbox
        top = int(self.probs.argmax())
        conf = float(self.probs[top])
        cx, cy = (x0 + x1) // 2, max(70, y0 - 70)
        col = ui.GOOD if conf >= MIN_CONF else ui.MUTED
        since = time.time() - self.commit_t
        if since < 0.45:  # just typed: expanding ring "pop"
            k = since / 0.45
            cv2.circle(frame, (cx, cy), int(52 + 46 * k), tuple(int(c * (1 - k)) for c in ui.GOOD),
                       max(1, int(8 * (1 - k))), cv2.LINE_AA)
        ui.panel(frame, cx - 52, cy - 52, 104, 104, 0.8, radius=52)
        ui.ring(frame, (cx, cy), 50, self.hold_t / HOLD if self.cand is not None else 0, ui.GOOD, 5)
        ui.put_text(frame, LETTERS[top], (cx, cy - 10), 50, col, "bold", "cm")
        ui.put_text(frame, f"{conf * 100:.0f}%", (cx, cy + 28), 15, col, "medium", "cm")

    def _draw_top5(self, frame, x, y):
        idx = np.argsort(-self.probs)[:5]
        ui.panel(frame, x - 16, y - 12, 296, 5 * 32 + 50, 0.7)
        ui.put_text(frame, "Network prediction", (x, y), 16, ui.MUTED, "medium")
        ui.prob_bars(frame, x, y + 28, 260, [(LETTERS[i], float(self.probs[i])) for i in idx], size=20,
                     row=32, color=ui.GOOD)

    def _suggestions(self):
        word = self.text.split(" ")[-1].lower() if self.text else ""
        if not word:
            return []
        return [w for w in WORDS if w.startswith(word) and w != word][:3]

    def _draw_sentence(self, frame):
        H, W = frame.shape[:2]
        ui.panel(frame, 20, H - 140, W - 40, 120, 0.8)
        shown = self.text if self.text else ""
        tw = ui.text_size(shown, 44, "medium")[0]
        while tw > W - 120 and shown:
            shown = shown[1:]
            tw = ui.text_size(shown, 44, "medium")[0]
        ui.put_text(frame, shown, (44, H - 120), 44, ui.WHITE, "medium")
        since = time.time() - self.commit_t
        if shown and since < 0.8 and not shown.endswith(" "):  # newest letter glows green, then fades
            pre = ui.text_size(shown[:-1], 44, "medium")[0] if len(shown) > 1 else 0
            ui.put_text(frame, shown[-1], (44 + pre, H - 120), 44, ui.GOOD, "medium", alpha=1 - since / 0.8)
        if self.text and int(time.time() * 2) % 2 == 0:
            ui.put_text(frame, "|", (44 + tw + 2, H - 122), 44, ui.ACCENT, "light")
        if not self.text:
            ui.put_text(frame, "Fingerspell with one hand. Hold each letter until the ring fills.",
                        (44, H - 112), 24, ui.MUTED, "regular")
        x = 44
        sugg = self._suggestions()
        if sugg:
            x = ui.key_hint(frame, x, H - 62, "Tab", "", 16) - 30
            for s in sugg:
                x += ui.put_text(frame, s.upper(), (x + 10, H - 46), 20, ui.ACCENT, "medium", "lm") + 24
        ui.put_text(frame, f"voice {'on' if self.voice else 'off'}", (W - 44, H - 46), 15,
                    ui.GOOD if self.voice else ui.MUTED, "medium", "rm")

    # ---------------------------------------------------------------- input
    def on_key(self, key):
        if self.rec:
            if key == 27:
                self.rec = None
                return True
            if self.rec["stage"] == "armed" and ord("a") <= key <= ord("z"):
                self.rec = {"stage": "countdown", "letter": chr(key).upper(), "t": 0.0, "X": []}
            return True
        if key in (8, 127):
            self.text = self.text[:-1]
            self._reset_hold()
        elif key == 32:
            self._commit(" ")
        elif key == 13:
            if self.text.strip():
                speak(self.text.lower())
        elif key == 9:
            sugg = self._suggestions()
            if sugg:
                parts = self.text.split(" ")
                parts[-1] = sugg[0].upper()
                self.text = " ".join(parts) + " "
                if self.voice:
                    speak(sugg[0])
        elif key == ord("v"):
            self.voice = not self.voice
            self.app.toast(f"Voice {'on' if self.voice else 'off'}", ui.ACCENT, 1.5)
        elif key == ord("g"):
            self.chart = not self.chart
        elif key == ord("c"):
            self.text = ""
            self._reset_hold()
        elif key == ord("r"):
            self.rec = {"stage": "armed"}
        elif key == ord("t"):
            if self.trainer.start(lambda progress: train_asl(progress, epochs=40)):
                self.app.toast("Retraining on public data + your recordings...", ui.ACCENT)
        else:
            return False
        return True

    # ---------------------------------------------------------------- x-ray
    def pipeline(self):
        return [("Camera", "1280x720 RGB"), ("MediaPipe", "21 hand joints"),
                ("Normalize", "63 numbers"), ("MLP", "63-256-256-64"), ("Softmax", "26 letters")]

    def draw_xray(self, frame, x, y, w, h):
        hands = self.app.hands
        if hands:
            feature_strip(frame, hands[0].feat, x + 14, y, w - 14, 54)
        if self.emap:
            self.emap.draw(frame, x, y + 92, w, h - 240, "Embedding space (hidden layer, 2D projection)")
        idx = np.argsort(-self.probs)[:3]
        ui.prob_bars(frame, x, y + h - 140, w, [(LETTERS[i], float(self.probs[i])) for i in idx], 18, 26,
                     color=ui.GOOD)
        if self.ck:
            n_params = sum(p.numel() for p in self.model.parameters())
            ui.put_text(frame, f"{n_params / 1000:.0f}k parameters, trained on {self.ck.get('n_samples', 0):,} "
                        f"hand poses", (x, y + h - 50), 15, ui.MUTED)
            ui.put_text(frame, f"validation accuracy {self.ck.get('val_acc', 0) * 100:.1f}%   inference "
                        f"{self.last_ms:.2f} ms on CPU", (x, y + h - 28), 15, ui.MUTED)
