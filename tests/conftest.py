"""Shared fixtures: a tiny synthetic UA-DETRAC XML."""

from __future__ import annotations

from pathlib import Path

import pytest


def make_xml(seq: str, tracks: dict[int, list[tuple[int, float, float, float, float]]],
             ignored: list[tuple[float, float, float, float]] = ()) -> str:
    """Build UA-DETRAC-style XML. tracks: id -> [(frame, left, top, w, h)]."""
    by_frame: dict[int, list[str]] = {}
    for tid, boxes in tracks.items():
        for frame, l, t, w, h in boxes:
            by_frame.setdefault(frame, []).append(
                f'<target id="{tid}"><box left="{l}" top="{t}" width="{w}" height="{h}"/>'
                f'<attribute vehicle_type="car"/></target>')
    ign = "".join(f'<box left="{l}" top="{t}" width="{w}" height="{h}"/>' for l, t, w, h in ignored)
    frames = "".join(f'<frame density="{len(v)}" num="{f}"><target_list>{"".join(v)}</target_list></frame>'
                     for f, v in sorted(by_frame.items()))
    return (f'<?xml version="1.0" encoding="utf-8"?><sequence name="{seq}">'
            f'<sequence_attribute camera_state="stable" sence_weather="sunny"/>'
            f'<ignored_region>{ign}</ignored_region>{frames}</sequence>')


@pytest.fixture
def gap_xml(tmp_path: Path) -> Path:
    """Track 1: frames 1-5 and 8-10 (one gap). Track 2: frames 1-3 inside an ignored region."""
    track1 = [(f, 10.0 + f, 20.0, 4.0, 6.0) for f in [*range(1, 6), *range(8, 11)]]
    track2 = [(f, 100.0, 100.0, 10.0, 10.0) for f in range(1, 4)]
    path = tmp_path / "MVI_00001.xml"
    path.write_text(make_xml("MVI_00001", {1: track1, 2: track2}, ignored=[(90.0, 90.0, 30.0, 30.0)]))
    return path
