"""Gap-aware constant velocity (CV sadar celah).

Velocity = least-squares slope of position vs real frame index over the last w
observations inside the history window (so gaps inside the history are accounted
for). Prediction x(t_last + j) = x(t_last) + v * j.
"""

from __future__ import annotations

import numpy as np

from tatrack.gaps.extract import GapBatch


def last_w_observations(obs: np.ndarray, w: int) -> np.ndarray:
    """Bool [B, H]: the last w received frames of each row (fewer if not available)."""
    rank_from_end = np.cumsum(obs[:, ::-1], axis=1)[:, ::-1]
    return obs & (rank_from_end <= w)


def ls_velocity(xy: np.ndarray, sel: np.ndarray) -> np.ndarray:
    """Least-squares slope per row over selected frames; 0 where fewer than 2 points. xy [B, H, 2]."""
    t = np.arange(xy.shape[1], dtype=np.float64)[None, :]
    n = sel.sum(1)
    safe_n = np.maximum(n, 1)
    t_mean = (sel * t).sum(1) / safe_n
    x_mean = (sel[..., None] * xy).sum(1) / safe_n[:, None]
    dt = (t - t_mean[:, None]) * sel
    var = (dt ** 2).sum(1)
    cov = (dt[..., None] * (xy - x_mean[:, None, :])).sum(1)
    v = cov / np.where(var > 0, var, 1.0)[:, None]
    return np.where((n >= 2)[:, None], v, 0.0)


def predict_cv_gap(batch: GapBatch, horizon: int, w: int, history_len: int) -> np.ndarray:
    """Predictions [B, horizon, 2] for steps 1..horizon."""
    xy = batch.hist_xyah[:, -history_len:, :2]
    sel = last_w_observations(batch.hist_obs[:, -history_len:], w)
    v = ls_velocity(xy, sel)
    j = np.arange(1, horizon + 1, dtype=np.float64)[None, :, None]
    return xy[:, -1:, :] + v[:, None, :] * j
