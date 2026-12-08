"""RM2 tracker: time-based frame counter, gap-aware motion, deletion limit, masked frames."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml
from ultralytics.trackers.utils.kalman_filter import KalmanFilterXYAH

from tatrack.track.detections import Detections
from tatrack.track.kalman import ScaledKalmanFilterXYAH
from tatrack.track.motion import (CVMotion, DefaultMotion, GapKFMotion, LearnedStub, MotionModel, TrackHistory,
                                  build_motion, load_selected)
from tatrack.track.run import run_sequence
from tatrack.track.tracker import GapByteTracker, bytetrack_args

BYTETRACK = {"track_high_thresh": 0.25, "track_low_thresh": 0.1, "new_track_thresh": 0.25,
             "match_thresh": 0.8, "fuse_score": True}
SIZE = 40.0          # Skenario 1: box height 40 px (square box)
SPEED = 10.0         # px/frame, downward


def make(motion: MotionModel) -> GapByteTracker:
    return GapByteTracker(bytetrack_args(BYTETRACK, 75), motion, q_scale=1.0, max_lost_frames=75)


def det_at(cy: float, cx: float = 200.0) -> Detections:
    return Detections.from_xywh([[cx, cy, SIZE, SIZE]], [0.9])


def iou_tlwh(a: np.ndarray, b: np.ndarray) -> float:
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0.0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    return inter / (a[2] * a[3] + b[2] * b[3] - inter)


def ids(out: np.ndarray) -> set[int]:
    return {int(r[4]) for r in out}


def run_scenario1(motion: MotionModel, k: int, n_obs: int = 60) -> tuple[GapByteTracker, float, np.ndarray]:
    """Straight motion at 10 px/frame for n_obs frames, k frames lost, then the next frame arrives."""
    tr = make(motion)
    y = lambda f: 80.0 + SPEED * (f - 1)  # noqa: E731
    for f in range(1, n_obs + 1):
        tr.update(det_at(y(f)), f)
    arrive = n_obs + k + 1
    det = det_at(y(arrive))
    out = tr.update(det, arrive)
    tlwh_det = det.xywh[0].copy()
    tlwh_det[:2] -= tlwh_det[2:] / 2
    return tr, iou_tlwh(tr.last_prior[1], tlwh_det), out


def test_scenario1_k3_default_loses_id() -> None:
    tr, iou, out = run_scenario1(DefaultMotion(), k=3)
    assert iou == pytest.approx(10 / 70, abs=0.01)          # 0.14: prior 1 step ahead, truth 4 steps
    assert 1 not in ids(out)
    assert [t.track_id for t in tr.lost_stracks] == [1]
    assert len(tr.tracked_stracks) == 1 and tr.tracked_stracks[0].track_id == 2   # new id


def test_scenario1_k3_gap_aware_kf_keeps_id() -> None:
    tr, iou, out = run_scenario1(GapKFMotion(), k=3)
    assert iou > 0.98
    assert ids(out) == {1}
    assert not tr.lost_stracks


@pytest.mark.parametrize("k,default_keeps", [(1, True), (2, True), (5, False)])
def test_scenario1_other_gaps(k: int, default_keeps: bool) -> None:
    assert (1 in ids(run_scenario1(DefaultMotion(), k)[2])) is default_keeps
    assert ids(run_scenario1(GapKFMotion(), k)[2]) == {1}


def test_frame_counter_is_time_based() -> None:
    tr = make(DefaultMotion())
    tr.update(det_at(100), 1)
    tr.update(det_at(100), 5)
    assert tr.frame_id == 5 and tr.k == 3
    assert tr.tracked_stracks[0].end_frame == 5
    with pytest.raises(ValueError):
        tr.update(det_at(100), 5)


@pytest.mark.parametrize("motion", [DefaultMotion, GapKFMotion])
@pytest.mark.parametrize("masked", [False, True])
def test_track_deleted_after_75_frames(motion, masked: bool) -> None:
    """Last observation at frame 10: still matchable at frame 85 (75 frames later), deleted at 86."""
    for arrive, same_id in [(85, True), (86, False)]:
        tr = make(motion())
        for f in range(1, 11):
            tr.update(det_at(100), f)
        if not masked:                      # received frames without detections
            for f in range(11, arrive):
                tr.update(Detections.empty(), f)
            assert [t.track_id for t in tr.lost_stracks] == [1]
        out = tr.update(det_at(100), arrive)
        if same_id:
            assert ids(out) == {1}
        else:
            assert 1 not in ids(out)
            assert 1 in {t.track_id for t in tr.removed_stracks}
            assert 1 not in {t.track_id for t in tr.lost_stracks + tr.tracked_stracks}
            assert [t.track_id for t in tr.tracked_stracks] == [2]


def straight_dets(n: int) -> dict[int, Detections]:
    return {f: det_at(80.0 + 2.0 * f) for f in range(1, n + 1)}


def test_masked_frames_give_no_rows_and_fills_only_there() -> None:
    received = np.ones(30, dtype=bool)
    received[[4, 5, 6, 15, 20, 21]] = False                  # frames 5-7, 16, 21-22
    lost_frames = set(np.flatnonzero(~received) + 1)
    for motion, expect_fills in [(DefaultMotion(), False), (GapKFMotion(), True)]:
        mot, fills = run_sequence(make(motion), straight_dets(30), received)
        assert not set(mot["frame"]) & lost_frames
        assert set(mot["frame"]) == set(np.flatnonzero(received) + 1)
        assert set(mot["id"]) == {1}
        if expect_fills:
            assert set(fills["frame"]) == lost_frames
            assert (fills["next_update"] - fills["prev_update"] - 1 >= 1).all()
        else:
            assert fills.empty


def test_filled_positions_never_enter_history() -> None:
    received = np.ones(20, dtype=bool)
    received[5:9] = False
    tr = make(GapKFMotion())
    run_sequence(tr, straight_dets(20), received)
    assert list(tr.tracked_stracks[0].history.frames) == list(np.flatnonzero(received) + 1)


def test_scaled_kf_equals_ultralytics_at_q1_and_scales_q() -> None:
    ref, ours, big = KalmanFilterXYAH(), ScaledKalmanFilterXYAH(1.0), ScaledKalmanFilterXYAH(4.0)
    mean, cov = ref.initiate(np.array([100.0, 50.0, 0.5, 40.0]))
    for a, b in [(ref.predict(mean, cov), ours.predict(mean, cov)),
                 (ref.multi_predict(mean[None], cov[None]), ours.multi_predict(mean[None], cov[None]))]:
        np.testing.assert_allclose(a[0], b[0])
        np.testing.assert_allclose(a[1], b[1])
    q1 = ours.predict(mean, cov)[1] - ours._motion_mat @ cov @ ours._motion_mat.T
    q4 = big.predict(mean, cov)[1] - big._motion_mat @ cov @ big._motion_mat.T
    np.testing.assert_allclose(q4, 4 * q1)


def test_history_window_forward_fill_and_delta() -> None:
    h = TrackHistory()
    for f, y in [(3, 30.0), (4, 40.0), (7, 70.0)]:
        h.add(f, np.array([0.0, y]))
    xy, obs = h.window(6)                                    # frames 2..7
    assert obs.tolist() == [False, True, True, False, False, True]
    assert xy[:, 1].tolist() == [30.0, 30.0, 40.0, 40.0, 40.0, 70.0]
    assert h.span() == 5
    with pytest.raises(ValueError):
        h.add(7, np.zeros(2))


def test_cv_motion_extrapolates_from_last_observation() -> None:
    h = TrackHistory()
    for f in [1, 2, 4, 5]:                                   # irregular history, 3 px/frame in x
        h.add(f, np.array([3.0 * f, 10.0]))
    frames = np.array([6, 7, 8])
    out = CVMotion(w=4).positions(h, frames, np.zeros((3, 2)))
    np.testing.assert_allclose(out, [[18, 10], [21, 10], [24, 10]])


def test_learned_stub_falls_back_to_kf_until_history_h() -> None:
    m = LearnedStub("lstm", history=5)
    h = TrackHistory()
    kf = np.array([[1.0, 2.0]])
    for f in range(1, 5):
        h.add(f, np.zeros(2))
    np.testing.assert_array_equal(m.positions(h, np.array([5]), kf), kf)
    h.add(5, np.zeros(2))
    with pytest.raises(NotImplementedError):
        m.positions(h, np.array([6]), kf)
    assert m.stats()["n_fallback_kf"] == 1


def test_selected_yaml_required_without_fallback(tmp_path: Path) -> None:
    assert isinstance(build_motion("default", tmp_path / "missing.yaml", 75)[0], DefaultMotion)
    sens = {"kf_q1": {"base": "kf", "q_scale": 1.0}, "cv_w10": {"base": "cv", "w": 10}}
    kf_q1, q = build_motion("kf_q1", tmp_path / "missing.yaml", 75, sens)   # sensitivity run: no selection needed
    assert isinstance(kf_q1, GapKFMotion) and kf_q1.name == "kf_q1" and q == 1.0
    with pytest.raises(FileNotFoundError):
        build_motion("cv_w10", tmp_path / "missing.yaml", 75, sens)       # q still comes from the selection
    with pytest.raises(ValueError):
        build_motion("kf_q1", tmp_path / "missing.yaml", 75)               # not configured
    with pytest.raises(FileNotFoundError, match="no fallback"):
        build_motion("kf", tmp_path / "missing.yaml", 75)
    debug = tmp_path / "debug.yaml"
    debug.write_text(yaml.safe_dump({"split": "val", "debug": True, "selected": {}}))
    with pytest.raises(ValueError):
        load_selected(debug)
    real = tmp_path / "selected.yaml"
    real.write_text(yaml.safe_dump({"split": "val", "debug": False, "selected": {
        "cv_gap": {"value": 2}, "kf_gap": {"value": 32}, "lstm": {"history": 25}}}))
    motion, q = build_motion("cv", real, 75)
    assert isinstance(motion, CVMotion) and motion.w == 2 and q == 32.0
    cv10, q10 = build_motion("cv_w10", real, 75, sens)
    assert isinstance(cv10, CVMotion) and cv10.w == 10 and cv10.name == "cv_w10" and q10 == 32.0
    motion, _ = build_motion("lstm", real, 75)
    assert isinstance(motion, LearnedStub) and motion.H == 25
