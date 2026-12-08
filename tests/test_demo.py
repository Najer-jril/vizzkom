"""R4 demo drawing helpers, video writer and RM1 asset guards."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml

from tatrack.viz.demo import dashed_line, hex_rgb, open_writer, timeline_strip
from tatrack.viz.rm1_assets import selected_models

CFG = {"colors": {"received": "#000064", "lost": "#c80000"}, "fps": 25,
       "video": {"codec": "libx264", "preset": "veryfast", "crf": 23, "pix_fmt": "yuv420p"}}


def test_dashed_line_draws_dashes_only() -> None:
    img = np.zeros((20, 100, 3), dtype=np.uint8)
    n = dashed_line(img, (0, 10), (99, 10), (255, 255, 255), 1, 8, 6)
    assert n == 8
    row = img[10, :, 0] > 0
    assert row[:8].all() and not row[10:13].any()


def test_timeline_marks_lost_frames() -> None:
    received = np.array([True, True, False, True])
    strip = timeline_strip(received, 40, 30, CFG)
    mid = strip[20]
    assert tuple(mid[25]) == hex_rgb("#c80000") and tuple(mid[5]) == hex_rgb("#000064")


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_writer_produces_h264(tmp_path: Path) -> None:
    w = open_writer(tmp_path / "x.mp4", 64, 48, CFG)
    for i in range(5):
        w.stdin.write(np.full((48, 64, 3), i * 40, dtype=np.uint8).tobytes())
    w.stdin.close()
    assert w.wait() == 0 and (tmp_path / "x.mp4").stat().st_size > 0


def test_assets_refuse_other_selection(tmp_path: Path) -> None:
    sel = {"run_dir": "/content/x/runs/select/20261208-035448", "debug": False,
           "selected": {f: {"candidate": f} for f in ("cv_gap", "kf_gap", "lstm", "tlstm")}}
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "selected.yaml").write_text(yaml.safe_dump(sel))
    cfg = {"_config_path": str(tmp_path / "configs" / "a.yaml"), "selected_path": "configs/selected.yaml",
           "select_dir": "runs/select/20261208-035448"}
    assert selected_models(cfg)["lstm"] == "lstm"
    with pytest.raises(ValueError):
        selected_models({**cfg, "select_dir": "runs/select/20261208-023315"})
