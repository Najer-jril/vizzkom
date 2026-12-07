"""Smoke tests: every data figure renders to a PNG file from synthetic inputs."""

from __future__ import annotations

import numpy as np
import pandas as pd

from tatrack.data.windows import build_windows
from tatrack.viz.data_plots import plot_lengths, plot_split_attributes, plot_tracks, plot_windows


def _tracks(seq: str, n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    f = np.arange(1, n + 1)
    return pd.DataFrame({"seq": seq, "track_id": 1, "seg_id": 0, "frame": f,
                         "cx": 100 + f + rng.normal(0, 1, n), "cy": 200 + 0.5 * f, "w": 30.0,
                         "h": 20 + rng.uniform(0, 40, n), "in_ignored": f % 7 == 0})


def _assert_pngs(paths):
    assert paths and all(p.suffix == ".png" and p.stat().st_size > 0 for p in paths)


def test_split_plot(tmp_path):
    attrs = {s: {f"{s}_{i}": {"weather": w, "camera": "stable"} for i, w in enumerate(["sunny", "night"])}
             for s in ("train", "val", "test")}
    _assert_pngs(plot_split_attributes(attrs, tmp_path))


def test_track_and_window_plots(tmp_path):
    tracks = {s: _tracks(f"MVI_{i}", 300, i) for i, s in enumerate(("train", "val", "test"))}
    _assert_pngs(plot_tracks(tracks, 960, 540, tmp_path))
    wins = {s: build_windows(t, 75, 75, 5) for s, t in tracks.items()}
    _assert_pngs(plot_windows(wins, sigma_n=50.0, seed=0, out_dir=tmp_path))


def test_length_plots(tmp_path):
    lengths = {"train": np.array([10, 80, 150, 155, 400]), "val": np.array([30, 200])}
    _assert_pngs(plot_lengths(lengths, [1, 25, 50, 75, 100, 125, 150, 200], 150, 150, 5, tmp_path))
