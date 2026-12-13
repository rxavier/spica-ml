"""The tabular regressor and its batched predictor."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


class Reg(nn.Module):
    """Regressor over continuous attributes."""

    def __init__(self, d_in: int, d_out: int, hidden: int = 512, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, d_out),
        )

    def forward(self, x):
        return self.net(x)


def predict(model: nn.Module, X: np.ndarray, device: str, batch: int = 4096) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            out.append(model(torch.from_numpy(X[i : i + batch]).to(device)).cpu())
    return torch.cat(out).numpy()
