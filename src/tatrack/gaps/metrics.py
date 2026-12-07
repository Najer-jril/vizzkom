"""Per-gap errors (Pers. 2.4, 3.5).

ADE over the k lost frames (steps 1..k), FDE at the frame after the gap (step k+1).
Normalized versions divide every error by the ground-truth box height h of the same frame.
"""

from __future__ import annotations

import numpy as np

from tatrack.gaps.extract import GapBatch


def gap_errors(pred_xy: np.ndarray, batch: GapBatch) -> dict[str, np.ndarray]:
    """pred_xy [B, F, 2] for steps 1..F -> ade_px, fde_px, ade_n, fde_n, each [B]."""
    err = np.linalg.norm(pred_xy - batch.fut_xy, axis=-1)
    err_n = err / batch.fut_h
    steps = np.arange(1, err.shape[1] + 1)[None, :]
    in_gap = steps <= batch.k[:, None]
    rows = np.arange(len(batch))
    return {
        "ade_px": (err * in_gap).sum(1) / batch.k,
        "fde_px": err[rows, batch.k],
        "ade_n": (err_n * in_gap).sum(1) / batch.k,
        "fde_n": err_n[rows, batch.k],
    }


def k_bin_labels(k: np.ndarray, bins: dict[str, list[int]]) -> np.ndarray:
    """Label of the inclusive [lo, hi] bin containing each k ('other' if none)."""
    out = np.full(len(k), "other", dtype=object)
    for name, (lo, hi) in bins.items():
        out[(k >= lo) & (k <= hi)] = name
    return out
