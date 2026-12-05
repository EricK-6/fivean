"""Mode 4: rock-paper-scissors against a GRU that learns to predict your next move."""
import threading
import time
from collections import Counter

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .. import ui
from ..config import CAM_W
from ..models import MovePredictor
from .base import Mode, speak

MOVES = ["Rock", "Paper", "Scissors"]
BEATS = {0: 1, 1: 2, 2: 0}  # move that beats key: rock<-paper, paper<-scissors, scissors<-rock
BEAT_TIME = 0.55            # seconds per "rock / paper / scissors / shoot" beat
START_HOLD = 0.6


def read_move(hand):
    """Classify a hand shape with simple geometry (works for any hand, any room)."""
    th, ix, md, rg, pk = hand.extended
    if ix and md and not rg and not pk:
        return 2
    if sum([ix, md, rg, pk]) >= 4:
        return 1
    if sum([ix, md, rg, pk]) == 0:
        return 0
    return None


def _token(player, ai):
    return 1 + player * 3 + ai


class Opponent:
    """GRU over the history of (your move, AI move) pairs. Pretrained on common
    human habits, then fine-tuned online after every round."""

    def __init__(self):
        torch.manual_seed(0)
        self.net = MovePredictor()
        self.opt = torch.optim.Adam(self.net.parameters(), lr=1e-2)
        self.history = []  # list of (player, ai)
        self.lock = threading.Lock()
        threading.Thread(target=self._pretrain, daemon=True).start()

    def _pretrain(self):
        rng = np.random.default_rng(0)
        seqs = []
        for _ in range(300):
            seq, p = [], int(rng.integers(3))
            for _ in range(20):
                a = int(rng.integers(3))
                seq.append((p, a))
                won = BEATS[a] == p
                lost = BEATS[p] == a
                r = rng.random()
                if r < 0.3:
                    p = int(rng.integers(3))       # random
                elif won:
                    p = p                          # win-stay
                elif lost:
                    p = BEATS[a]                   # lose-shift to what beat you
                else:
                    p = (p + 1) % 3                # cycle on draws
            seqs.append(seq)
        for _ in range(150):
            batch = [seqs[i] for i in rng.integers(0, len(seqs), 32)]
            self._step(batch)

    def _step(self, seqs):
        toks = torch.tensor([[0] + [_token(p, a) for p, a in s[:-1]] for s in seqs])
        tgt = torch.tensor([[p for p, _ in s] for s in seqs])
        with self.lock:
            logits = self.net(toks)
            loss = F.cross_entropy(logits.reshape(-1, 3), tgt.reshape(-1))
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()

    @torch.no_grad()
    def predict(self):
        toks = torch.tensor([[0] + [_token(p, a) for p, a in self.history[-30:]]])
        with self.lock:
            p = torch.softmax(self.net(toks)[0, -1], 0).numpy()
        return p

    def observe(self, player, ai):
        self.history.append((player, ai))
        hist = self.history[-30:]
        for _ in range(8):
            self._step([hist])


class RPSMode(Mode):
    name = "Rock Paper Scissors"
    tagline = "An AI that learns your habits as you play."
    hints = [("Fist", "hold to start"), ("Space", "start"), ("C", "cheat mode"), ("R", "reset score")]
    keys = [("Fist", "hold to start a round"), ("Space", "start round"), ("C", "cheat mode"),
            ("R", "reset score")]

    def __init__(self, app):
        super().__init__(app)
        self.opp = Opponent()
        self.cheat = False
        self.reset()

    def wants_hand_prompt(self):
        return False  # the "make a fist" banner already says what to do

    def reset(self):
        self.score = Counter()
        self.state = "wait"
        self.t = 0.0
        self.fist_t = 0.0
        self.pred = np.ones(3) / 3
        self.ai_move = None
        self.player_move = None
        self.votes = []
        self.outcome = None
        self.react_ms = 0.0

    def _start_round(self):
        self.state, self.t, self.votes = "count", 0.0, []
        self.player_move = self.outcome = None
        self.pred = self.opp.predict()
        # Commit the AI move BEFORE seeing your hand (unless cheating)
        self.ai_move = None if self.cheat else BEATS[int(self.pred.argmax())]

    def update(self, frame, hands, dt):
        H, W = frame.shape[:2]
        hand = hands[0] if hands else None
        mv = read_move(hand) if hand is not None else None
        if hand is not None:
            ui.draw_hand(frame, hand, ui.ACCENT if mv is None else [ui.WARN, ui.GOOD, ui.PURPLE][mv])
            x0, y0, x1, _ = hand.bbox
            ui.put_text(frame, MOVES[mv] if mv is not None else "?", ((x0 + x1) // 2, max(20, y0 - 30)), 26,
                        ui.WHITE, "bold", "cm")
        self.t += dt

        if self.state == "wait":
            if mv == 0:
                self.fist_t += dt
                ui.ring(frame, hand.px[9].astype(int), 50, self.fist_t / START_HOLD, ui.GOOD, 6)
                if self.fist_t >= START_HOLD:
                    self._start_round()
            else:
                self.fist_t = 0.0
            self._banner(frame, W, H, "Make a fist to play", "or press Space", ui.WHITE)
        elif self.state == "count":
            beat = int(self.t / BEAT_TIME)
            words = ["ROCK", "PAPER", "SCISSORS", "SHOOT!"]
            if beat < 4:
                k = min(1.0, (self.t - beat * BEAT_TIME) / (BEAT_TIME * 0.35))  # pop-in per beat
                base = 104 if beat == 3 else 84
                size = int(base * (1.35 - 0.35 * k)) // 4 * 4
                ui.put_text(frame, words[beat], (W // 2, H // 2 - 40), size,
                            ui.WARN if beat == 3 else ui.WHITE, "bold", "cm", alpha=0.4 + 0.6 * k)
                for i in range(4):  # beat dots
                    cv2.circle(frame, (W // 2 - 45 + i * 30, H // 2 + 40), 8,
                               ui.WARN if i <= beat else (80, 74, 70), -1, cv2.LINE_AA)
                if beat == 3 and mv is not None:
                    self.votes.append(mv)
                    if self.cheat and self.ai_move is None:
                        t0 = time.perf_counter()
                        self.ai_move = BEATS[mv]
                        self.react_ms = (time.perf_counter() - t0) * 1000 + self.app.tracker.latency_ms
            else:
                self.votes += [mv] if mv is not None else []
                if self.votes or self.t > 4 * BEAT_TIME + 0.6:
                    self._resolve()
        elif self.state == "result":
            self._draw_result(frame, W, H)
            if self.t > 2.6:
                self.state, self.t, self.fist_t = "wait", 0.0, -0.4
        self._draw_scoreboard(frame, W)

    def _resolve(self):
        if not self.votes:
            self.state, self.t = "wait", 0.0
            return
        p = Counter(self.votes).most_common(1)[0][0]
        if self.ai_move is None:
            self.ai_move = BEATS[p]
        a = self.ai_move
        self.player_move = p
        self.outcome = "draw" if p == a else ("ai" if BEATS[p] == a else "you")
        self.score[self.outcome] += 1
        if self.outcome == "you":
            self.app.confetti.burst(CAM_W // 2, 300)
        if not self.cheat:
            self.opp.observe(p, a)
        speak({"ai": "I win!", "you": "You win!", "draw": "Draw."}[self.outcome])
        self.state, self.t = "result", 0.0

    # ---------------------------------------------------------------- drawing
    def _banner(self, frame, W, H, title, sub, color):
        ui.panel(frame, W // 2 - 260, H - 150, 520, 100, 0.8)
        ui.put_text(frame, title, (W // 2, H - 115), 32, color, "bold", "cm")
        ui.put_text(frame, sub, (W // 2, H - 75), 18, ui.MUTED, "regular", "cm")

    def _draw_result(self, frame, W, H):
        ui.panel(frame, W // 2 - 340, H // 2 - 150, 680, 300, 0.88)
        ui.put_text(frame, "You", (W // 2 - 170, H // 2 - 115), 22, ui.MUTED, "medium", "cm")
        ui.put_text(frame, "AI", (W // 2 + 170, H // 2 - 115), 22, ui.MUTED, "medium", "cm")
        ui.put_text(frame, MOVES[self.player_move], (W // 2 - 170, H // 2 - 55), 46, ui.WHITE, "bold", "cm")
        ui.put_text(frame, MOVES[self.ai_move], (W // 2 + 170, H // 2 - 55), 46, ui.WHITE, "bold", "cm")
        ui.put_text(frame, "vs", (W // 2, H // 2 - 55), 24, ui.MUTED, "regular", "cm")
        msg, col = {"you": ("You win!", ui.GOOD), "ai": ("AI wins!", ui.BAD), "draw": ("Draw", ui.WARN)}[
            self.outcome]
        ui.put_text(frame, msg, (W // 2, H // 2 + 25), 52, col, "bold", "cm")
        if self.cheat:
            why = f"Cheat mode: AI saw your hand and reacted in {self.react_ms:.0f} ms"
        else:
            guess = int(self.pred.argmax())
            why = f"AI predicted you'd play {MOVES[guess]} ({self.pred[guess] * 100:.0f}%) before you moved"
        ui.put_text(frame, why, (W // 2, H // 2 + 95), 19, ui.MUTED, "regular", "cm")

    def _draw_scoreboard(self, frame, W):
        x, y = (20, 190) if self.app.xray else (W - 300, 90)
        ui.panel(frame, x, y, 280, 120 + (34 if self.cheat else 0), 0.75)
        ui.put_text(frame, "Score", (x + 16, y + 12), 16, ui.MUTED, "medium")
        for i, (k, lbl, col) in enumerate([("you", "You", ui.GOOD), ("ai", "AI", ui.BAD),
                                           ("draw", "Draws", ui.WARN)]):
            ui.put_text(frame, lbl, (x + 16 + i * 90, y + 45), 16, ui.MUTED)
            ui.put_text(frame, str(self.score[k]), (x + 16 + i * 90, y + 68), 36, col, "bold")
        if self.cheat:
            ui.put_text(frame, "CHEAT MODE ON", (x + 16, y + 118), 16, ui.BAD, "bold")

    # ---------------------------------------------------------------- input
    def on_key(self, key):
        if key == 32 and self.state == "wait":
            self._start_round()
        elif key == ord("c"):
            self.cheat = not self.cheat
        elif key == ord("r"):
            self.reset()
        else:
            return False
        return True

    # ---------------------------------------------------------------- x-ray
    def pipeline(self):
        return [("Camera", "hand joints"), ("Geometry", "finger states"), ("History", "your past moves"),
                ("GRU", "predicts next move"), ("Counter", "AI plays")]

    def draw_xray(self, frame, x, y, w, h):
        ui.put_text(frame, "AI's prediction of your NEXT move", (x, y), 16, ui.MUTED, "medium")
        p = self.opp.predict() if self.state == "wait" else self.pred
        ui.prob_bars(frame, x, y + 28, w, [(m, float(v)) for m, v in zip(MOVES, p)], 20, 34,
                     highlight=int(np.argmax(p)), color=ui.BAD)
        ui.put_text(frame, f"so it will play {MOVES[BEATS[int(np.argmax(p))]]}", (x, y + 140), 18, ui.WHITE,
                    "medium")
        ui.put_text(frame, "Your last moves", (x, y + 190), 16, ui.MUTED, "medium")
        hist = self.opp.history[-12:]
        for i, (pm, am) in enumerate(hist):
            col = [ui.WARN, ui.GOOD, ui.PURPLE][pm]
            ui.put_text(frame, MOVES[pm][0], (x + i * 30, y + 218), 22, col, "bold")
        for i, line in enumerate(["The GRU was pretrained on simulated human habits",
                                  "(win-stay, lose-shift), then fine-tunes on your moves",
                                  "after every round. Play predictably and it wins."]):
            ui.put_text(frame, line, (x, y + 262 + i * 20), 15, ui.MUTED)
        if hand := (self.app.hands[0] if self.app.hands else None):
            ui.put_text(frame, "Finger states: " + " ".join(
                f"{n}:{'up' if e else 'down'}" for n, e in zip(["T", "I", "M", "R", "P"], hand.extended)),
                (x, y + 340), 15, ui.MUTED)
