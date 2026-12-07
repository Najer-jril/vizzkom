"""Gap extraction: per-trajectory runs of lost frames under a sequence mask.

A gap is a maximal run of k lost frames inside one trajectory, between the last
observation t_last (received) and the frame after the gap t_last + k + 1
(received, ground truth exists). Every run of lost frames gets one status:
- insufficient_history: no observation before the run inside the trajectory, or
  frame t_last - (h_elig - 1) lies before the trajectory start;
- truncated_end: the run reaches the trajectory end (no frame after the gap);
- gap_too_long: k + 1 > horizon;
- eligible: none of the above.
The first failing check in that order decides the status.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

STATUSES = ("eligible", "insufficient_history", "truncated_end", "gap_too_long")
TRAJ_KEYS = ["seq", "track_id", "seg_id"]


@dataclass
class TrackRows:
    """All boxes of a split as flat arrays, sorted by trajectory then frame (frames contiguous)."""

    seq: np.ndarray       # [R] str
    track_id: np.ndarray  # [R]
    seg_id: np.ndarray    # [R]
    frame: np.ndarray     # [R] 1-based XML frame number
    xyah: np.ndarray      # [R, 4] cx, cy, aspect w/h, h
    start: np.ndarray     # [R] row index of the trajectory's first row
    end: np.ndarray       # [R] row index of the trajectory's last row

    def __len__(self) -> int:
        return len(self.frame)


def build_rows(tracks: pd.DataFrame) -> TrackRows:
    """Flatten a track table; checks that every trajectory has consecutive frames."""
    t = tracks.sort_values([*TRAJ_KEYS, "frame"], kind="stable").reset_index(drop=True)
    traj = t.groupby(TRAJ_KEYS, sort=False).ngroup().to_numpy()
    if (np.diff(t["frame"].to_numpy())[np.diff(traj) == 0] != 1).any():
        raise ValueError("Trajectories must have consecutive frames (use seg_id segments)")
    idx = np.arange(len(t))
    first = pd.Series(idx).groupby(traj).transform("min").to_numpy()
    last = pd.Series(idx).groupby(traj).transform("max").to_numpy()
    xyah = np.stack([t["cx"], t["cy"], t["w"] / t["h"], t["h"]], axis=1).astype(np.float64)
    return TrackRows(t["seq"].to_numpy().astype(str), t["track_id"].to_numpy(), t["seg_id"].to_numpy(),
                     t["frame"].to_numpy(), xyah, first, last)


def observed_rows(rows: TrackRows, masks: dict[str, np.ndarray]) -> np.ndarray:
    """Mask value of each row's frame: masks[seq][frame - 1]."""
    out = np.empty(len(rows), dtype=bool)
    for seq in np.unique(rows.seq):
        sel = rows.seq == seq
        out[sel] = masks[seq][rows.frame[sel] - 1]
    return out


def find_gaps(rows: TrackRows, observed: np.ndarray, h_elig: int, horizon: int) -> pd.DataFrame:
    """One row per run of lost frames: first/last lost row, k, t_last row, status."""
    lost = ~observed
    r = np.arange(len(rows))
    prev_lost = np.r_[False, lost[:-1]]
    next_lost = np.r_[lost[1:], False]
    first = np.flatnonzero(lost & ((r == rows.start) | ~prev_lost))
    last = np.flatnonzero(lost & ((r == rows.end) | ~next_lost))
    k = last - first + 1
    t_last = first - 1
    status = np.full(len(first), "eligible", dtype=object)
    no_hist = (first == rows.start[first]) | (t_last - (h_elig - 1) < rows.start[first])
    trunc = ~no_hist & (last == rows.end[last])
    too_long = ~no_hist & ~trunc & (k + 1 > horizon)
    status[no_hist], status[trunc], status[too_long] = "insufficient_history", "truncated_end", "gap_too_long"
    hist_len = np.where(first == rows.start[first], 0, t_last - rows.start[first] + 1)
    return pd.DataFrame({"first_row": first, "last_row": last, "k": k, "t_last_row": t_last, "status": status,
                         "hist_len": hist_len})


@dataclass
class GapBatch:
    """Eligible gaps with their history window and ground-truth future (absolute px)."""

    seq: np.ndarray        # [B]
    track_id: np.ndarray   # [B]
    seg_id: np.ndarray     # [B]
    t_last: np.ndarray     # [B] frame number of the last observation
    k: np.ndarray          # [B] gap length
    hist_xyah: np.ndarray  # [B, H, 4] frames t_last-H+1 .. t_last
    hist_obs: np.ndarray   # [B, H] received?
    fut_xy: np.ndarray     # [B, F, 2] frames t_last+1 .. t_last+F (clipped at trajectory end)
    fut_h: np.ndarray      # [B, F]

    def __len__(self) -> int:
        return len(self.k)


def gap_batch(rows: TrackRows, observed: np.ndarray, gaps: pd.DataFrame, h_elig: int, horizon: int) -> GapBatch:
    """Gather history and future arrays for eligible gaps."""
    g = gaps[gaps["status"] == "eligible"]
    tl = g["t_last_row"].to_numpy()
    hist_rows = tl[:, None] + np.arange(-(h_elig - 1), 1)[None, :]
    fut_rows = np.minimum(tl[:, None] + np.arange(1, horizon + 1)[None, :], rows.end[tl][:, None])
    return GapBatch(seq=rows.seq[tl], track_id=rows.track_id[tl], seg_id=rows.seg_id[tl], t_last=rows.frame[tl],
                    k=g["k"].to_numpy(), hist_xyah=rows.xyah[hist_rows], hist_obs=observed[hist_rows],
                    fut_xy=rows.xyah[fut_rows][..., :2], fut_h=rows.xyah[fut_rows][..., 3])


def history_coverage(gaps: pd.DataFrame, history: int) -> tuple[int, int]:
    """(gaps with >= `history` frames of trajectory up to t_last, gaps that are not truncated/too long)."""
    pool = gaps[~gaps["status"].isin(["truncated_end", "gap_too_long"])]
    return int((pool["hist_len"] >= history).sum()), len(pool)


def status_counts(gaps: pd.DataFrame) -> dict[str, int]:
    """Number of gaps per status (all statuses present, zeros included)."""
    counts = gaps["status"].value_counts()
    return {s: int(counts.get(s, 0)) for s in STATUSES}
