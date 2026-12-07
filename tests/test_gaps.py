"""Fase B: gap extraction, eligibility, metrics, CV/KF/linear baselines."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tatrack.baselines.cv import ls_velocity, last_w_observations, predict_cv_gap
from tatrack.baselines.kf import KFNoise, filter_history, predict, predict_kf_gap
from tatrack.baselines.linear import predict_linear_interp
from tatrack.gaps.extract import build_rows, find_gaps, gap_batch, status_counts
from tatrack.gaps.metrics import gap_errors, k_bin_labels

H, F, V, BOX_H = 75, 75, 10.0, 40.0


def line_track(n: int, seq: str = "S", tid: int = 1, start: int = 1, v: float = V) -> pd.DataFrame:
    """Straight motion v px/frame along x, constant box 40 px high."""
    f = np.arange(start, start + n)
    return pd.DataFrame({"seq": seq, "track_id": tid, "seg_id": 0, "frame": f, "cx": 100.0 + v * (f - start),
                         "cy": 200.0, "w": 30.0, "h": BOX_H, "in_ignored": False})


def single_gap_batch(k: int, n: int = 200, gap_at: int = 100):
    """One trajectory, one gap of k frames starting at row gap_at (t_last = gap_at - 1)."""
    rows = build_rows(line_track(n))
    obs = np.ones(n, dtype=bool)
    obs[gap_at:gap_at + k] = False
    gaps = find_gaps(rows, obs, H, F)
    return gap_batch(rows, obs, gaps, H, F), gaps


def kf_one_step_hold(batch, horizon: int, noise: KFNoise) -> np.ndarray:
    """Test-only comparator: ByteTrack KF predicts once after the last observation, then holds."""
    mean, cov = filter_history(batch.hist_xyah, batch.hist_obs, noise, 1.0)
    mean, _ = predict(mean, cov, noise, 1.0)
    return np.repeat(mean[:, None, :2], horizon, axis=1)


CV_TOL, KF_TOL = 1e-6, 1e-2  # KF velocity starts at 0 and converges asymptotically (~1e-3 px left)


@pytest.mark.parametrize("k", [1, 2, 3, 4, 5])
def test_cv_and_kf_exact_on_straight_motion(k):
    batch, _ = single_gap_batch(k)
    for pred, tol in ((predict_cv_gap(batch, F, w=5, history_len=H), CV_TOL),
                      (predict_kf_gap(batch, F, 1.0, H, KFNoise()), KF_TOL)):
        e = gap_errors(pred, batch)
        assert e["ade_px"][0] == pytest.approx(0.0, abs=tol)
        assert e["fde_px"][0] == pytest.approx(0.0, abs=tol)


@pytest.mark.parametrize("k", [1, 2, 3, 4, 5])
def test_kf_one_step_hold_error_is_10k(k):
    batch, _ = single_gap_batch(k)
    e = gap_errors(kf_one_step_hold(batch, F, KFNoise()), batch)
    assert e["fde_px"][0] == pytest.approx(V * k, abs=1e-2)
    assert e["fde_n"][0] == pytest.approx(V * k / BOX_H, abs=1e-3)
    # ADE over steps 1..k of the hold: errors 0, 10, ..., 10(k-1)
    assert e["ade_px"][0] == pytest.approx(V * (k - 1) / 2, abs=1e-2)
    assert e["ade_n"][0] == pytest.approx(V * (k - 1) / 2 / BOX_H, abs=1e-3)


def test_cv_and_kf_with_gaps_inside_history():
    batch, _ = single_gap_batch(3)
    batch.hist_obs[:, 10:40:3] = False
    batch.hist_obs[:, 0] = False  # KF is initiated at the first received frame of the window
    for pred, tol in ((predict_cv_gap(batch, F, w=10, history_len=H), CV_TOL),
                      (predict_kf_gap(batch, F, 1.0, H, KFNoise()), KF_TOL)):
        assert gap_errors(pred, batch)["fde_px"][0] == pytest.approx(0.0, abs=tol)


def test_linear_interp_hits_next_observation():
    batch, _ = single_gap_batch(4)
    batch.fut_xy[0, 4] += 7.0  # observation after the gap moved; interpolation must end there
    e = gap_errors(predict_linear_interp(batch, F), batch)
    assert e["fde_px"][0] == pytest.approx(0.0)


def test_eligibility_rules_and_truncation():
    t = pd.concat([line_track(120, tid=1), line_track(60, tid=2)])
    rows = build_rows(t)
    obs = np.ones(len(rows), dtype=bool)
    obs[80:83] = False      # tid 1: t_last row 79 -> 80 history rows -> eligible
    obs[40:45] = False      # tid 1: t_last row 39 -> only 40 history rows -> insufficient_history
    obs[115:120] = False    # tid 1: runs into the trajectory end -> truncated_end
    obs[120:122] = False    # tid 2: starts lost -> no observation before -> insufficient_history
    g = find_gaps(rows, obs, H, F)
    assert status_counts(g) == {"eligible": 1, "insufficient_history": 2, "truncated_end": 1, "gap_too_long": 0}
    assert g.loc[g["status"] == "eligible", "k"].tolist() == [3]


def test_gap_too_long():
    rows = build_rows(line_track(300))
    obs = np.ones(300, dtype=bool)
    obs[100:175] = False  # k = 75 -> k + 1 = 76 > horizon
    obs[200:274] = False  # k = 74 -> eligible
    g = find_gaps(rows, obs, H, F)
    assert g["status"].tolist() == ["gap_too_long", "eligible"]


def test_history_boundary_is_inclusive():
    rows = build_rows(line_track(200))
    obs = np.ones(200, dtype=bool)
    obs[75] = False   # t_last row 74 -> rows 0..74 = exactly 75 history frames -> eligible
    obs[150] = False
    g = find_gaps(rows, obs, H, F)
    assert g["status"].tolist() == ["eligible", "eligible"]
    obs2 = np.ones(200, dtype=bool)
    obs2[74] = False  # t_last row 73 -> 74 history frames -> insufficient
    assert find_gaps(rows, obs2, H, F)["status"].tolist() == ["insufficient_history"]


def test_cv_least_squares_helpers():
    obs = np.array([[1, 0, 1, 1, 0, 1]], dtype=bool)
    assert last_w_observations(obs, 2).tolist() == [[False, False, False, True, False, True]]
    xy = np.stack([np.arange(6) * 3.0, np.zeros(6)], axis=-1)[None]
    np.testing.assert_allclose(ls_velocity(xy, obs), [[3.0, 0.0]])
    np.testing.assert_allclose(ls_velocity(xy, np.eye(6, dtype=bool)[:1]), [[0.0, 0.0]])  # one point -> 0


def test_k_bins():
    bins = {"1-2": [1, 2], "3-9": [3, 9], "10-25": [10, 25], "26-74": [26, 74]}
    assert k_bin_labels(np.array([1, 3, 25, 26, 74]), bins).tolist() == ["1-2", "3-9", "10-25", "26-74", "26-74"]
