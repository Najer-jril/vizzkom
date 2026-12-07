"""Device selection: cuda -> mps -> cpu."""

from __future__ import annotations

import torch


def get_device(preference: str = "auto") -> torch.device:
    """Return the requested device, or the best available one when `preference` is 'auto'."""
    if preference != "auto":
        return torch.device(preference)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
