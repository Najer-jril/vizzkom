"""Vehicle counting with a horizontal line (subbab 3.5.2).

A line is an image row y minus the x-intervals of ignored regions that contain that row.
A track is counted when the segment between two consecutive positions crosses the line
(half-open: min(y0, y1) < y <= max(y0, y1)) at an x outside every blocked interval.
Positions include filled positions; every ID is counted once, with no direction.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

POSITION_COLUMNS = ["track_id", "frame", "cx", "cy", "filled"]
COUNTED_COLUMNS = ["track_id", "frame_from", "frame_to", "cx", "by_filled", "reconnected"]


@dataclass(frozen=True)
class CountLine:
    """Row y (pixels) and blocked x-intervals [M, 2] (ignored regions crossing that row)."""

    y: float
    blocked: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))

    @staticmethod
    def from_ignored(y: float, ignored: pd.DataFrame) -> CountLine:
        """Blocked intervals = [left, left + width] of ignored boxes with top <= y <= top + height."""
        hit = (ignored["top"] <= y) & (y <= ignored["top"] + ignored["height"])
        reg = ignored[hit]
        return CountLine(float(y), np.stack([reg["left"], reg["left"] + reg["width"]], axis=1).reshape(-1, 2))

    def blocked_at(self, x: np.ndarray) -> np.ndarray:
        if len(self.blocked) == 0:
            return np.zeros(len(x), dtype=bool)
        return ((x[:, None] >= self.blocked[None, :, 0]) & (x[:, None] <= self.blocked[None, :, 1])).any(axis=1)


def crossing_x(y: float, x0: np.ndarray, y0: np.ndarray, x1: np.ndarray, y1: np.ndarray) -> np.ndarray:
    """x where each segment meets row y (only meaningful where the segment straddles y)."""
    dy = np.where(y1 != y0, y1 - y0, 1.0)
    return x0 + (y - y0) / dy * (x1 - x0)


def crosses(line: CountLine, x0: np.ndarray, y0: np.ndarray, x1: np.ndarray, y1: np.ndarray) -> np.ndarray:
    """Bool per segment: straddles the row (half-open) and meets it outside the blocked intervals."""
    straddle = (np.minimum(y0, y1) < line.y) & (line.y <= np.maximum(y0, y1))
    return straddle & ~line.blocked_at(crossing_x(line.y, x0, y0, x1, y1))


def count_crossings(pos: pd.DataFrame, line: CountLine) -> pd.DataFrame:
    """One row per counted ID (its first crossing). pos: POSITION_COLUMNS, any order.

    by_filled: either end of the crossing segment is a filled position.
    reconnected: the ID has an observed position at or after the segment's end frame.
    """
    pos = pos.sort_values(["track_id", "frame"], kind="stable")
    tid, fr = pos["track_id"].to_numpy(), pos["frame"].to_numpy()
    x, y, filled = pos["cx"].to_numpy(float), pos["cy"].to_numpy(float), pos["filled"].to_numpy(bool)
    same = tid[1:] == tid[:-1]
    hit = same & crosses(line, x[:-1], y[:-1], x[1:], y[1:])
    i = np.flatnonzero(hit)
    seg = pd.DataFrame({"track_id": tid[i], "frame_from": fr[i], "frame_to": fr[i + 1],
                        "cx": crossing_x(line.y, x[i], y[i], x[i + 1], y[i + 1]),
                        "by_filled": filled[i] | filled[i + 1]})
    first = seg.drop_duplicates("track_id", keep="first").reset_index(drop=True)
    last_obs = pos[~pos["filled"]].groupby("track_id")["frame"].max()
    first["reconnected"] = first["frame_to"].to_numpy() <= first["track_id"].map(last_obs).fillna(-1).to_numpy()
    return first[COUNTED_COLUMNS]


def tracker_positions(mot: pd.DataFrame, fills: pd.DataFrame) -> pd.DataFrame:
    """Box centers of MOT rows (observed, received frames) plus filled positions (lost frames)."""
    obs = pd.DataFrame({"track_id": mot["id"], "frame": mot["frame"], "cx": mot["left"] + mot["w"] / 2,
                        "cy": mot["top"] + mot["h"] / 2, "filled": False})
    fil = pd.DataFrame({"track_id": fills["track_id"], "frame": fills["frame"], "cx": fills["cx"],
                        "cy": fills["cy"], "filled": True})
    return pd.concat([obs, fil], ignore_index=True)[POSITION_COLUMNS]


def gt_positions(tracks: pd.DataFrame) -> pd.DataFrame:
    """GT centers of one sequence as observed positions (ID = XML track id)."""
    return pd.DataFrame({"track_id": tracks["track_id"], "frame": tracks["frame"], "cx": tracks["cx"],
                         "cy": tracks["cy"], "filled": False})[POSITION_COLUMNS]


def count_summary(counted: pd.DataFrame, c_ref: int) -> dict[str, Any]:
    """Ĉ, C, E (%), signed ΔC and the TD-005 audit of counts triggered by filled positions."""
    c_hat = len(counted)
    by_filled = counted["by_filled"].to_numpy(bool)
    return {"C_hat": c_hat, "C": int(c_ref), "dC": c_hat - int(c_ref),
            "E_pct": 100.0 * abs(c_hat - c_ref) / c_ref if c_ref else float("nan"),
            "n_by_filled": int(by_filled.sum()),
            "n_by_filled_not_reconnected": int((by_filled & ~counted["reconnected"].to_numpy(bool)).sum())}
