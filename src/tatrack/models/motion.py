"""LSTM and T-LSTM encoder-decoder motion models (Tabel 3.8).

Decoder (shared): LSTMCell(2, hidden) + Linear(hidden, 2), autoregressive over `future` steps,
no teacher forcing. Its first input is the relative position of the last observation
(history index H-1); its initial state is (h, c) of the top encoder layer. Residual output
(DECISIONS D-67 revised): the linear layer gives a displacement, which is added to the previous
position, so step 1 starts exactly at the last observation. The decoder still returns the next
relative positions (normalized by sigma_n); each is fed back as the next input.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn

from tatrack.models.tlstm import TLSTMEncoder

DECODER = "residual"  # stored in checkpoints; checkpoints of another decoder are refused


class Decoder(nn.Module):
    """Autoregressive position decoder."""

    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.cell = nn.LSTMCell(2, hidden)
        self.out = nn.Linear(hidden, 2)

    def forward(self, last_pos: Tensor, h: Tensor, c: Tensor, steps: int) -> Tensor:
        """last_pos [B, 2] -> positions [B, steps, 2] (previous position + predicted displacement)."""
        x, outs = last_pos, []
        for _ in range(steps):
            h, c = self.cell(x, (h, c))
            x = x + self.out(h)
            outs.append(x)
        return torch.stack(outs, dim=1)


class LSTMMotion(nn.Module):
    """Encoder nn.LSTM over forward-filled (x~, y~, delta), tensor [B, H, 3]."""

    def __init__(self, hidden: int = 64, num_layers: int = 2, input_size: int = 3, future: int = 75) -> None:
        super().__init__()
        self.encoder = nn.LSTM(input_size, hidden, num_layers=num_layers, batch_first=True)
        self.decoder = Decoder(hidden)
        self.future = future

    def forward(self, x: Tensor) -> Tensor:
        """x [B, H, 3] -> [B, future, 2]. Step H-1 is always observed, so x[:, -1, :2] is its position."""
        _, (h, c) = self.encoder(x)
        return self.decoder(x[:, -1, :2], h[-1], c[-1], self.future)


class TLSTMMotion(nn.Module):
    """Encoder: stacked T-LSTM over packed observations (x~, y~) with k_t and a padding mask."""

    def __init__(self, decay: str, hidden: int = 64, num_layers: int = 2, input_size: int = 2,
                 future: int = 75) -> None:
        super().__init__()
        self.encoder = TLSTMEncoder(input_size, hidden, num_layers, decay)
        self.decoder = Decoder(hidden)
        self.future = future

    def forward(self, pos: Tensor, k: Tensor, valid: Tensor) -> Tensor:
        """pos [B, H, 2] packed, k [B, H], valid [B, H] -> [B, future, 2]."""
        h, c = self.encoder(pos, k, valid)[-1]
        n = valid.sum(1)
        last = pos[torch.arange(pos.shape[0], device=pos.device), n - 1]
        return self.decoder(last, h, c, self.future)


def build_model(model_cfg: dict[str, Any], future: int) -> nn.Module:
    """LSTMMotion or TLSTMMotion from the `model` section of a motion config."""
    common = {"hidden": model_cfg["hidden"], "num_layers": model_cfg["num_layers"], "future": future}
    if model_cfg["type"] == "lstm":
        return LSTMMotion(input_size=model_cfg["input_size"], **common)
    if model_cfg["type"] == "tlstm":
        return TLSTMMotion(decay=model_cfg["decay"], input_size=model_cfg["input_size"], **common)
    raise ValueError(f"Unknown model type '{model_cfg['type']}'")


def maybe_compile(model: nn.Module, enabled: bool) -> nn.Module:
    """torch.compile when requested and supported by the device; falls back to eager."""
    if not enabled:
        return model
    try:
        return torch.compile(model)
    except Exception as err:  # noqa: BLE001 - compile support differs per device/backend
        print(f"torch.compile unavailable ({err}); using eager mode")
        return model
