"""Tests for XML parsing, segmentation and ignored-region flags."""

from __future__ import annotations

import numpy as np

from tatrack.data.detrac_xml import box_center, parse_sequences


def test_gap_splits_track_into_two_segments(gap_xml):
    tracks, _ = parse_sequences([gap_xml])
    t1 = tracks[tracks["track_id"] == 1]
    assert sorted(t1["seg_id"].unique()) == [0, 1]
    assert t1.loc[t1["seg_id"] == 0, "frame"].tolist() == [1, 2, 3, 4, 5]
    assert t1.loc[t1["seg_id"] == 1, "frame"].tolist() == [8, 9, 10]


def test_center_is_left_plus_half_width():
    cx, cy = box_center(np.array([10.0]), np.array([20.0]), np.array([4.0]), np.array([6.0]))
    assert (cx[0], cy[0]) == (12.0, 23.0)


def test_parsed_center_matches_box(gap_xml):
    tracks, _ = parse_sequences([gap_xml])
    row = tracks[(tracks["track_id"] == 1) & (tracks["frame"] == 1)].iloc[0]
    assert (row.cx, row.cy, row.w, row.h) == (11.0 + 2.0, 20.0 + 3.0, 4.0, 6.0)


def test_ignored_flag_set_but_rows_kept(gap_xml):
    tracks, ignored = parse_sequences([gap_xml])
    assert len(ignored) == 1
    assert tracks.loc[tracks["track_id"] == 2, "in_ignored"].all()
    assert not tracks.loc[tracks["track_id"] == 1, "in_ignored"].any()
    assert len(tracks) == 8 + 3
