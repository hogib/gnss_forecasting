"""Encoder for windows of station channels: convolution stem, learned positions, transformer over days.

The transformer attends across all days of the window in both directions; that is causal with respect to the
forecast because a window never holds a day after its last day t (data.py).
"""

from __future__ import annotations

import torch
from torch import nn

from .data import WINDOW


class Encoder(nn.Module):
    def __init__(self, in_ch: int, d_model: int = 64, n_layers: int = 3, n_heads: int = 4, dropout: float = 0.1,
                 length: int = WINDOW):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(in_ch, d_model, 5, padding=2), nn.GELU(),
                                  nn.Conv1d(d_model, d_model, 5, padding=2))
        self.pos = nn.Parameter(torch.zeros(1, length, d_model))
        layer = nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout, batch_first=True,
                                           norm_first=True, activation="gelu")
        self.blocks = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        nn.init.normal_(self.pos, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x (B, C, L) -> (B, L, d_model)."""
        h = self.stem(x).transpose(1, 2) + self.pos[:, :x.shape[-1]]
        return self.norm(self.blocks(h))


class Pretrainer(nn.Module):
    """Encoder + a linear head that predicts the target's span displacement (east, north, up) per day."""

    def __init__(self, in_ch: int, d_model: int = 64, n_layers: int = 3, n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.encoder = Encoder(in_ch, d_model, n_layers, n_heads, dropout)
        self.head = nn.Linear(d_model, 3)

    def forward(self, x):
        return self.head(self.encoder(x)).transpose(1, 2)        # (B, 3, L)

    @torch.no_grad()
    def embed(self, x):
        """(B, 2 d_model): mean over the window and the last day's state."""
        h = self.encoder(x)
        return torch.cat([h.mean(dim=1), h[:, -1]], dim=1)


def masked_mse(pred, target, weight):
    """Mean squared error over the days with weight 1 (hidden and defined)."""
    w = weight[:, None, :]
    return ((pred - target) ** 2 * w).sum() / (3 * w.sum()).clamp_min(1.0)
