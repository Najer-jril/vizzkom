"""RM2 counting line, crossing counts with filled positions, TrackEval wrapper."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tatrack.count.counting import CountLine, count_crossings, count_summary, tracker_positions
from tatrack.count.lines import candidate_rows, choose_row, row_counts
from tatrack.eval.mot import flatten, iou_matrix, sequence_raw

LINE = CountLine(100.0)


def positions(rows: list[tuple[int, int, float, float, bool]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["track_id", "frame", "cx", "cy", "filled"])


def test_segment_crossing_counted_once() -> None:
    pos = positions([(1, 1, 50, 90, False), (1, 2, 50, 110, False), (1, 3, 50, 130, False)])
    counted = count_crossings(pos, LINE)
    assert counted["track_id"].tolist() == [1]
    assert counted[["frame_from", "frame_to"]].iloc[0].tolist() == [1, 2]
    assert not counted["by_filled"].iloc[0]


def test_same_id_crossing_twice_counts_one() -> None:
    pos = positions([(7, 1, 50, 90, False), (7, 2, 50, 110, False), (7, 3, 50, 95, False), (7, 4, 50, 120, False)])
    assert len(count_crossings(pos, LINE)) == 1


def test_no_crossing_between_different_ids_and_touching_rule() -> None:
    pos = positions([(1, 1, 50, 90, False), (2, 1, 50, 110, False),     # different ids never form a segment
                     (3, 1, 50, 100, False), (3, 2, 50, 120, False)])   # starts on the line, moves away
    assert count_crossings(pos, LINE).empty


def test_filled_crossing_flagged_and_reconnection() -> None:
    pos = positions([
        (1, 1, 50, 80, False), (1, 2, 50, 95, True), (1, 3, 50, 105, True), (1, 4, 50, 115, False),  # reconnected
        (2, 1, 300, 80, False), (2, 2, 300, 95, True), (2, 3, 300, 105, True),                        # never again
        (3, 1, 500, 95, False), (3, 2, 500, 105, False)])                                             # observed only
    c = count_crossings(pos, LINE).set_index("track_id")
    assert c.loc[1, "by_filled"] and c.loc[1, "reconnected"]
    assert c.loc[2, "by_filled"] and not c.loc[2, "reconnected"]
    assert not c.loc[3, "by_filled"]
    s = count_summary(c.reset_index(), c_ref=4)
    assert (s["C_hat"], s["dC"], s["E_pct"], s["n_by_filled"], s["n_by_filled_not_reconnected"]) == (3, -1, 25.0, 2, 1)


def test_crossing_inside_ignored_region_not_counted() -> None:
    ignored = pd.DataFrame({"left": [0.0], "top": [50.0], "width": [100.0], "height": [100.0]})
    line = CountLine.from_ignored(100.0, ignored)
    pos = positions([(1, 1, 50, 90, False), (1, 2, 50, 110, False),      # crosses at x = 50 (blocked)
                     (2, 1, 200, 90, False), (2, 2, 200, 110, False)])    # crosses at x = 200
    assert count_crossings(pos, line)["track_id"].tolist() == [2]
    assert CountLine.from_ignored(10.0, ignored).blocked.shape == (0, 2)


def test_tracker_positions_use_box_centers_and_fills() -> None:
    mot = pd.DataFrame({"frame": [1, 4], "id": [5, 5], "left": [40.0, 40.0], "top": [70.0, 100.0],
                        "w": [20.0, 20.0], "h": [20.0, 20.0], "conf": [0.9, 0.9]})
    fills = pd.DataFrame({"frame": [2, 3], "track_id": [5, 5], "cx": [50.0, 50.0], "cy": [90.0, 105.0]})
    c = count_crossings(tracker_positions(mot, fills), LINE)
    assert c[["frame_from", "frame_to"]].iloc[0].tolist() == [2, 3] and c["by_filled"].iloc[0]


def test_line_choice_within_range_and_from_gt() -> None:
    rows = candidate_rows(540, [0.3, 0.7])
    assert (rows[0], rows[-1]) == (162, 378)
    # three vehicles cross rows 200-300, one crosses only 200-250
    tracks = pd.DataFrame([(tid, f, 100.0 * tid, y) for tid, ys in
                           {1: [190, 310], 2: [190, 310], 3: [190, 310], 4: [190, 250]}.items()
                           for f, y in enumerate(ys, 1)], columns=["track_id", "frame", "cx", "cy"])
    counts = row_counts(tracks, pd.DataFrame(columns=["left", "top", "width", "height"]), rows)
    assert counts.max() == 4
    assert choose_row(rows, counts, 540) == 250          # tie 191..250: closest to mid-height 270


def test_iou_matrix() -> None:
    a = np.array([[0, 0, 10, 10]], float)
    b = np.array([[0, 0, 10, 10], [5, 0, 10, 10], [20, 20, 5, 5]], float)
    np.testing.assert_allclose(iou_matrix(a, b), [[1.0, 50 / 150, 0.0]])


def boxes(rows: list[tuple[int, int, float]]) -> pd.DataFrame:
    return pd.DataFrame([(f, i, x, 0.0, 10.0, 10.0) for f, i, x in rows], columns=["frame", "id", "left", "top", "w", "h"])


def test_trackeval_perfect_and_switch() -> None:
    gt = boxes([(f, 1, 10.0 * f) for f in range(1, 7)])
    perfect = flatten(sequence_raw(gt, gt.assign(id=9), np.arange(1, 7)))
    assert perfect["IDF1"] == pytest.approx(1.0) and perfect["IDSW"] == 0
    switched = gt.assign(id=np.where(gt["frame"] <= 3, 1, 2))
    m = flatten(sequence_raw(gt, switched, np.arange(1, 7)))
    assert m["IDSW"] == 1 and m["IDF1"] == pytest.approx(0.5)


def test_trackeval_uses_received_frames_only() -> None:
    gt = boxes([(f, 1, 10.0 * f) for f in range(1, 7)])
    far = boxes([(4, 8, 500.0)])                            # unrelated box: TrackEval skips frames with no tracker row
    tr = pd.concat([gt[gt["frame"] != 4].assign(id=3), far])  # frame 4 lost: target not output
    m = flatten(sequence_raw(gt, tr, np.array([1, 2, 3, 5, 6])))
    assert (m["IDF1"], m["Frag"], m["CLR_FN"]) == (pytest.approx(1.0), 0, 0)
    m_all = flatten(sequence_raw(gt, tr, np.arange(1, 7)))  # if the lost frame were scored
    assert m_all["Frag"] == 1 and m_all["CLR_FN"] == 1 and m_all["CLR_FP"] == 1
