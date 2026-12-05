"""PyTorch models used by HandLab."""
import torch
import torch.nn as nn

from .features import FEAT_DIM


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class LandmarkMLP(nn.Module):
    """Hand-shape classifier: 63 landmark features -> class logits.

    `embed()` exposes the penultimate layer for the X-ray embedding map.
    """

    def __init__(self, n_classes: int, hidden: int = 256, emb: int = 64, p: float = 0.2):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(FEAT_DIM, hidden), nn.BatchNorm1d(hidden), nn.GELU(), nn.Dropout(p),
            nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden), nn.GELU(), nn.Dropout(p),
            nn.Linear(hidden, emb), nn.GELU(),
        )
        self.head = nn.Linear(emb, n_classes)

    def embed(self, x):
        return self.body(x)

    def forward(self, x):
        return self.head(self.body(x))


class GestureGRU(nn.Module):
    """Sequence classifier for gestures that move (e.g. a wave).

    Input: (B, T, 63) landmark features over time. Velocities are appended
    inside the model so static and moving gestures are both distinguishable.
    """

    def __init__(self, n_classes: int, hidden: int = 96):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(FEAT_DIM * 2, hidden), nn.GELU())
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.head = nn.Linear(hidden, n_classes)

    def embed(self, x):
        vel = torch.diff(x, dim=1, prepend=x[:, :1])
        h, _ = self.gru(self.proj(torch.cat([x, vel * 5], -1)))
        return h[:, -1]

    def forward(self, x):
        return self.head(self.embed(x))


class SketchCNN(nn.Module):
    """Small CNN for 28x28 Quick, Draw! style sketches."""

    def __init__(self, n_classes: int):
        super().__init__()

        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                                 nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU())

        self.b1, self.b2, self.b3 = block(1, 32), block(32, 64), block(64, 128)
        self.pool = nn.MaxPool2d(2)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3),
                                  nn.Linear(128, n_classes))

    def forward(self, x, return_maps: bool = False):
        m1 = self.b1(x)
        h = self.b2(self.pool(m1))
        h = self.b3(self.pool(h))
        out = self.head(h)
        return (out, m1) if return_maps else out


class MovePredictor(nn.Module):
    """Tiny GRU that predicts a player's next rock-paper-scissors move
    from their previous moves. Trained online, during the game."""

    def __init__(self, hidden: int = 32):
        super().__init__()
        self.emb = nn.Embedding(3 * 3 + 1, 16)  # (player, ai) move pairs + start token
        self.gru = nn.GRU(16, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 3)

    def forward(self, tokens):
        h, _ = self.gru(self.emb(tokens))
        return self.head(h)
