"""GT second-difference check."""

from __future__ import annotations

import numpy as np
import pandas as pd

from tatrack.data.gt_check import run_lengths, second_differences


def traj(seq: str, tid: int, xs: list[float], start: int = 1) -> pd.DataFrame:
    n = len(xs)
    return pd.DataFrame({"seq": seq, "track_id": tid, "seg_id": 0, "frame": np.arange(start, start + n),
                         "cx": xs, "cy": np.zeros(n)})


def test_second_differences_stay_inside_trajectories() -> None:
    t = pd.concat([traj("A", 1, [0, 1, 2, 4, 7]), traj("A", 2, [0, 0, 0])])
    d2 = second_differences(t)
    assert d2.groupby("track_id").size().to_dict() == {1: 3, 2: 1}
    np.testing.assert_allclose(d2.loc[d2["track_id"] == 1, "d2x"], [0, 1, 1])


def test_run_lengths_split_by_trajectory() -> None:
    t = pd.concat([traj("A", 1, [0, 1, 2, 3, 5, 6, 7, 8]), traj("A", 2, [0, 1, 2, 3])])
    d2 = second_differences(t)
    flag = np.abs(d2["d2x"].to_numpy()) < 0.01
    assert sorted(run_lengths(d2, flag).tolist()) == [2, 2, 2]
