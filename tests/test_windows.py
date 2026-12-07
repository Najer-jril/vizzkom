"""Tests for window counting, construction and sigma_n."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tatrack.data.windows import build_windows, compute_sigma_n, drop_ignored, n_windows

H, F, STRIDE = 75, 75, 5


def straight_track(length: int, seq: str = "MVI_1", tid: int = 1) -> pd.DataFrame:
    """Synthetic contiguous trajectory with distinct positions per frame."""
    f = np.arange(1, length + 1)
    return pd.DataFrame({"seq": seq, "track_id": tid, "seg_id": 0, "frame": f,
                         "cx": 100.0 + 2.0 * f, "cy": 50.0 + 0.5 * f, "w": 10.0, "h": 20.0 + f,
                         "in_ignored": False})


@pytest.mark.parametrize("length,expected", [(149, 0), (150, 1), (155, 2)])
def test_window_count(length, expected):
    assert n_windows(length, H + F, STRIDE) == expected
    win = build_windows(straight_track(length), H, F, STRIDE)
    assert len(win["hist"]) == expected


def test_first_point_is_origin_and_shapes():
    win = build_windows(straight_track(155), H, F, STRIDE)
    assert win["hist"].shape == (2, H, 2) and win["fut"].shape == (2, F, 2) and win["h"].shape == (2, H + F)
    np.testing.assert_array_equal(win["hist"][:, 0], 0.0)
    np.testing.assert_array_equal(win["start_frame"], [1, 6])
    np.testing.assert_allclose(win["origin"][1], [100.0 + 2 * 6, 50.0 + 0.5 * 6])
    np.testing.assert_allclose(win["fut"][0, 0], [2.0 * H, 0.5 * H])  # frame 76 relative to frame 1
    np.testing.assert_allclose(win["h"][1, 0], 20.0 + 6)


def test_sigma_n_pools_x_and_y():
    win = build_windows(straight_track(150), H, F, STRIDE)
    rel = np.concatenate([win["hist"], win["fut"]], axis=1).astype(np.float64)
    assert compute_sigma_n(win) == pytest.approx(rel.ravel().std())


def test_drop_ignored_resegments():
    t = straight_track(10)
    t.loc[t["frame"].isin([4, 5]), "in_ignored"] = True
    out = drop_ignored(t)
    assert out.groupby("seg_id")["frame"].apply(list).tolist() == [[1, 2, 3], [6, 7, 8, 9, 10]]
