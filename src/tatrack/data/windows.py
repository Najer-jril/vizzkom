"""Fixed-length training windows (history + future) and the sigma_n normalizer.

A window covers `history + future` consecutive frames of one trajectory segment.
Positions are relative to the window's first point: x~ = x - x_t0, y~ = y - y_t0.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from numpy.lib.stride_tricks import sliding_window_view
from torch.utils.data import Dataset

from tatrack.data.detrac_xml import SPLITS, assign_segments, load_split
from tatrack.utils.config import (Config, default_data_config_path, figures_dir, load_config, processed_dir,
                                  project_root)
from tatrack.utils.runinfo import save_run_info
from tatrack.utils.seed import set_seed

TRAJ_KEYS = ["seq", "track_id", "seg_id"]


def n_windows(length: int, total: int, stride: int) -> int:
    """Number of windows of `total` frames with `stride` in a trajectory of `length` frames."""
    return 0 if length < total else (length - total) // stride + 1


def drop_ignored(tracks: pd.DataFrame) -> pd.DataFrame:
    """Remove boxes inside ignored regions and re-segment (removal can create gaps)."""
    kept = tracks.loc[~tracks["in_ignored"]].drop(columns="seg_id")
    return assign_segments(kept)[tracks.columns]


def prepare_tracks(tracks: pd.DataFrame, split: str, cfg: Config) -> pd.DataFrame:
    """Apply the training-time ignored-region policy; the test split is never filtered."""
    if split != "test" and cfg["parse"].get("drop_ignored_for_training", False):
        return drop_ignored(tracks)
    return tracks


def trajectory_lengths(tracks: pd.DataFrame) -> pd.Series:
    """Number of frames per trajectory segment."""
    return tracks.groupby(TRAJ_KEYS, sort=True).size().rename("length")


def empty_windows(history: int, future: int) -> dict[str, np.ndarray]:
    """Window dict with zero rows and the right shapes."""
    total = history + future
    return {
        "hist": np.zeros((0, history, 2), np.float32), "fut": np.zeros((0, future, 2), np.float32),
        "h": np.zeros((0, total), np.float32), "origin": np.zeros((0, 2), np.float32),
        "seq": np.zeros(0, "<U16"), "track_id": np.zeros(0, np.int32),
        "seg_id": np.zeros(0, np.int32), "start_frame": np.zeros(0, np.int32),
    }


def windows_from_trajectory(pos: np.ndarray, h: np.ndarray, total: int, stride: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cut one trajectory into windows. Returns (relative positions [n,total,2], h [n,total], start indices)."""
    if len(pos) < total:
        return np.zeros((0, total, 2)), np.zeros((0, total)), np.zeros(0, dtype=np.int64)
    win_pos = sliding_window_view(pos, total, axis=0)[::stride].transpose(0, 2, 1)
    win_h = sliding_window_view(h, total)[::stride]
    starts = np.arange(0, len(pos) - total + 1, stride)
    return win_pos - win_pos[:, :1, :], win_h, starts


def build_windows(tracks: pd.DataFrame, history: int, future: int, stride: int) -> dict[str, np.ndarray]:
    """Build all windows of a track table (rows sorted by trajectory and frame)."""
    total = history + future
    tracks = tracks.sort_values([*TRAJ_KEYS, "frame"], kind="stable")
    parts: dict[str, list[np.ndarray]] = {k: [] for k in empty_windows(history, future)}
    for (seq, tid, sid), g in tracks.groupby(TRAJ_KEYS, sort=True):
        if len(g) < total:
            continue
        pos = g[["cx", "cy"]].to_numpy(np.float64)
        rel, wh, starts = windows_from_trajectory(pos, g["h"].to_numpy(np.float64), total, stride)
        n = len(starts)
        parts["hist"].append(rel[:, :history].astype(np.float32))
        parts["fut"].append(rel[:, history:].astype(np.float32))
        parts["h"].append(wh.astype(np.float32))
        parts["origin"].append(pos[starts].astype(np.float32))
        parts["seq"].append(np.full(n, seq, dtype="<U16"))
        parts["track_id"].append(np.full(n, tid, dtype=np.int32))
        parts["seg_id"].append(np.full(n, sid, dtype=np.int32))
        parts["start_frame"].append(g["frame"].to_numpy(np.int32)[starts])
    if not parts["hist"]:
        return empty_windows(history, future)
    return {k: np.concatenate(v) for k, v in parts.items()}


def compute_sigma_n(win: dict[str, np.ndarray]) -> float:
    """Pooled std (ddof=0) of all relative x~ and y~ values, history and future together."""
    values = np.concatenate([win["hist"], win["fut"]], axis=1).astype(np.float64).ravel()
    if values.size == 0:
        raise ValueError("No windows: cannot compute sigma_n")
    return float(values.std())


def windows_path(cfg: Config, split: str) -> Path:
    """npz path of a split's windows."""
    return processed_dir(cfg) / f"windows_{split}.npz"


def norm_stats_path(cfg: Config) -> Path:
    """JSON path of the normalization statistics."""
    return processed_dir(cfg) / "norm_stats.json"


def save_windows(path: Path, win: dict[str, np.ndarray]) -> None:
    """Save windows as an uncompressed npz (fast to load)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **win)


def load_windows(path: Path) -> dict[str, np.ndarray]:
    """Load a windows npz into a dict of arrays."""
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def split_windows(cfg: Config, split: str) -> dict[str, np.ndarray]:
    """Build windows for one split using the config parameters."""
    w = cfg["windows"]
    tracks = prepare_tracks(load_split(cfg, split), split, cfg)
    return build_windows(tracks, w["history"], w["future"], w["stride"])


class WindowDataset(Dataset):
    """PyTorch dataset over a windows npz. Positions are divided by sigma_n when given."""

    def __init__(self, path: Path, sigma_n: float | None = None) -> None:
        win = load_windows(path)
        scale = 1.0 if sigma_n is None else 1.0 / sigma_n
        self.hist = torch.from_numpy(win["hist"]) * scale
        self.fut = torch.from_numpy(win["fut"]) * scale
        self.h = torch.from_numpy(win["h"])

    def __len__(self) -> int:
        return len(self.hist)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        return {"hist": self.hist[i], "fut": self.fut[i], "h": self.h[i]}


def main() -> None:
    """CLI: build windows for all splits, compute sigma_n on train, save npz + JSON + run info."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--config", type=Path, default=default_data_config_path())
    parser.add_argument("--no-plots", action="store_true", help="skip figures")
    args = parser.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    out_dir = processed_dir(cfg)
    stats: dict[str, object] = {}
    wins = {}
    for split in SPLITS:
        win = wins[split] = split_windows(cfg, split)
        save_windows(windows_path(cfg, split), win)
        stats[f"n_windows_{split}"] = int(len(win["hist"]))
        if split == "train":
            stats["sigma_n"] = compute_sigma_n(win)
        print(f"{split}: {len(win['hist'])} windows -> {windows_path(cfg, split)}")
    stats.update({"sigma_n_source": "train windows, x~ and y~ pooled, history+future, ddof=0",
                  "windows": cfg["windows"],
                  "drop_ignored_for_training": cfg["parse"].get("drop_ignored_for_training", False)})
    norm_stats_path(cfg).write_text(json.dumps(stats, indent=2), encoding="utf-8")
    save_run_info(out_dir, cfg, project_root(cfg))
    print(f"sigma_n = {stats['sigma_n']:.4f} px -> {norm_stats_path(cfg)}")
    if not args.no_plots:
        from tatrack.viz.data_plots import plot_windows
        for p in plot_windows(wins, stats["sigma_n"], cfg["seed"], figures_dir(cfg, "windows")):
            print(f"Figure: {p}")


if __name__ == "__main__":
    main()
