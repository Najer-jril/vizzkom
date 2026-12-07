"""Offline reference: linear interpolation between x(t_last) and x(t_last + k + 1).

Uses the observation after the gap, so it is not a causal predictor. Reported only (offline=True).
"""

from __future__ import annotations

import numpy as np

from tatrack.gaps.extract import GapBatch


def predict_linear_interp(batch: GapBatch, horizon: int) -> np.ndarray:
    """Predictions [B, horizon, 2]; step k+1 equals the observation after the gap."""
    rows = np.arange(len(batch))
    start = batch.hist_xyah[:, -1, :2]
    end = batch.fut_xy[rows, batch.k]
    frac = np.arange(1, horizon + 1)[None, :] / (batch.k + 1)[:, None]
    return start[:, None, :] + (end - start)[:, None, :] * frac[..., None]
