"""Time-aware LSTM cell (Baytas et al., 2017) and a stacked T-LSTM encoder (Pers. 3.3).

c_s = tanh(W_d c_prev + b_d);  c* = (c_prev - c_s) + g(k_t) c_s;  standard gates then use c*.
k_t = number of unobserved steps right before the current observation (k_t = 0: plain LSTM).
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
from torch import Tensor, nn

State = tuple[Tensor, Tensor]


def g_inv(k: Tensor) -> Tensor:
    """g(k) = 1 / (k + 1)."""
    return 1.0 / (k + 1.0)


def g_log(k: Tensor) -> Tensor:
    """g(k) = 1 / ln(e + k)."""
    return 1.0 / torch.log(math.e + k)


DECAYS: dict[str, Callable[[Tensor], Tensor]] = {"inv": g_inv, "log": g_log}


class TLSTMCell(nn.Module):
    """One T-LSTM cell; gate layout (i, f, g, o) matches nn.LSTMCell."""

    def __init__(self, input_size: int, hidden_size: int, decay: str) -> None:
        super().__init__()
        if decay not in DECAYS:
            raise ValueError(f"Unknown decay '{decay}', expected one of {sorted(DECAYS)}")
        self.decay = DECAYS[decay]
        self.hidden_size = hidden_size
        self.weight_ih = nn.Parameter(torch.empty(4 * hidden_size, input_size))
        self.weight_hh = nn.Parameter(torch.empty(4 * hidden_size, hidden_size))
        self.bias = nn.Parameter(torch.empty(4 * hidden_size))
        self.decomp = nn.Linear(hidden_size, hidden_size)  # W_d, b_d
        bound = 1.0 / math.sqrt(hidden_size)
        for p in (self.weight_ih, self.weight_hh, self.bias):
            nn.init.uniform_(p, -bound, bound)

    def forward(self, x: Tensor, k: Tensor, state: State) -> State:
        """x [B, in], k [B], state (h, c) [B, hidden] -> new (h, c)."""
        h, c = state
        c_s = torch.tanh(self.decomp(c))
        c_star = c - c_s + self.decay(k).unsqueeze(-1) * c_s
        i, f, g, o = (x @ self.weight_ih.T + h @ self.weight_hh.T + self.bias).chunk(4, dim=-1)
        c_new = torch.sigmoid(f) * c_star + torch.sigmoid(i) * torch.tanh(g)
        return torch.sigmoid(o) * torch.tanh(c_new), c_new


class TLSTMEncoder(nn.Module):
    """Stacked T-LSTM over packed observations; the same k_t feeds every layer; padding holds the state."""

    def __init__(self, input_size: int, hidden_size: int, num_layers: int, decay: str) -> None:
        super().__init__()
        sizes = [input_size] + [hidden_size] * (num_layers - 1)
        self.cells = nn.ModuleList(TLSTMCell(s, hidden_size, decay) for s in sizes)
        self.hidden_size = hidden_size

    def forward(self, x: Tensor, k: Tensor, valid: Tensor) -> list[State]:
        """x [B, H, in], k [B, H], valid [B, H] -> final (h, c) per layer."""
        B = x.shape[0]
        zero = x.new_zeros(B, self.hidden_size)
        states = [(zero, zero) for _ in self.cells]
        for t in range(x.shape[1]):
            inp, keep = x[:, t], valid[:, t].unsqueeze(-1)
            new_states = []
            for cell, (h, c) in zip(self.cells, states):
                hn, cn = cell(inp, k[:, t], (h, c))
                hn, cn = torch.where(keep, hn, h), torch.where(keep, cn, c)
                new_states.append((hn, cn))
                inp = hn
            states = new_states
        return states
