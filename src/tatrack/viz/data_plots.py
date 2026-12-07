"""Diagnostic figures for the data pipeline (split, tracks, windows, length stats)."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm
from matplotlib.ticker import MaxNLocator

from tatrack.viz.style import (FUTURE_COLOR, HISTORY_COLOR, SEQ_CMAP, SPLIT_COLORS, SURFACE, TEXT,
                               TEXT_MUTED, plt, save)

Attrs = dict[str, dict[str, dict[str, str]]]  # split -> seq -> attribute -> value


# ---------------------------------------------------------------- helpers

def _grouped_bars(ax: plt.Axes, labels: list[str], series: dict[str, list[float]], fmt: str = "{:.0f}",
                  show_zero: bool = True) -> None:
    """Grouped vertical bars, one color per split, value label above each bar."""
    x = np.arange(len(labels))
    width = 0.8 / max(len(series), 1)
    for i, (split, vals) in enumerate(series.items()):
        pos = x - 0.4 + width * (i + 0.5)
        bars = ax.bar(pos, vals, width, color=SPLIT_COLORS[split], edgecolor=SURFACE, linewidth=1, label=split)
        ax.bar_label(bars, labels=[fmt.format(v) if v or show_zero else "" for v in vals], fontsize=7, color=TEXT_MUTED, padding=1)
    ax.set_xticks(x, labels)
    ax.grid(axis="x", visible=False)


def _bin_labels(edges: list[int]) -> list[str]:
    """'lo–hi' labels for [lo, hi) bins; last bin is 'lo+'."""
    return [f"{lo}–{hi - 1}" for lo, hi in zip(edges[:-1], edges[1:])] + [f"{edges[-1]}+"]


def _bin_counts(values: np.ndarray, edges: list[int], weights: np.ndarray | None = None) -> np.ndarray:
    """Counts (or weight sums) per [lo, hi) bin with an open last bin."""
    bounds = np.array([*edges, np.inf])
    idx = np.digitize(values, bounds) - 1
    ok = (idx >= 0) & (idx < len(edges))
    w = np.ones_like(values, dtype=float) if weights is None else weights.astype(float)
    return np.bincount(idx[ok], weights=w[ok], minlength=len(edges))


def _hbar_by_sequence(values: dict[str, pd.Series], xlabel: str, title: str, path: Path) -> Path:
    """Horizontal bars, one per sequence, grouped and colored by split, sorted within split."""
    rows = [(split, seq, v) for split, s in values.items() for seq, v in s.sort_values().items()]
    fig, ax = plt.subplots(figsize=(7, 0.13 * len(rows) + 1.2))
    y = np.arange(len(rows))
    ax.barh(y, [r[2] for r in rows], color=[SPLIT_COLORS[r[0]] for r in rows], height=0.8)
    ax.set_yticks(y, [r[1] for r in rows], fontsize=5.5)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left")
    handles = [plt.Rectangle((0, 0), 1, 1, color=SPLIT_COLORS[s]) for s in values]
    ax.legend(handles, list(values), loc="lower right")
    return save(fig, path)


# ---------------------------------------------------------------- split

def plot_split_attributes(attrs: Attrs, out_dir: Path) -> list[Path]:
    """Sequence counts per split for each sequence-level XML attribute (weather, camera state)."""
    keys = sorted({a for per in attrs.values() for d in per.values() for a in d})
    fig, axes = plt.subplots(1, len(keys), figsize=(4.2 * len(keys), 3.2), squeeze=False)
    for ax, key in zip(axes[0], keys):
        counts = {s: Counter(d.get(key) for d in per.values()) for s, per in attrs.items()}
        cats = sorted({c for cnt in counts.values() for c in cnt if c is not None})
        _grouped_bars(ax, cats, {s: [counts[s].get(c, 0) for c in cats] for s in attrs})
        ax.set_title(key, loc="left")
        ax.set_ylabel("sequences")
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0][0].legend(loc="upper left")
    fig.suptitle("Sequences per split by XML attribute", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return [save(fig, out_dir / "split_attributes.png")]


# ---------------------------------------------------------------- tracks (parsed XML)

def plot_center_density(tracks: dict[str, pd.DataFrame], width: int, height: int, path: Path) -> Path:
    """2D histogram of box centers over the image plane, one panel per split (log color)."""
    fig, axes = plt.subplots(1, len(tracks), figsize=(4.4 * len(tracks), 2.9), squeeze=False)
    xb, yb = np.linspace(0, width, 97), np.linspace(0, height, 55)
    counts = {s: np.histogram2d(t["cx"], t["cy"], [xb, yb])[0].T for s, t in tracks.items()}
    vmax = max(c.max() for c in counts.values())
    for ax, (split, c) in zip(axes[0], counts.items()):
        im = ax.pcolormesh(xb, yb, np.ma.masked_equal(c, 0), cmap=SEQ_CMAP, norm=LogNorm(1, vmax))
        ax.set(xlim=(0, width), ylim=(height, 0), aspect="equal", title=f"{split} ({len(tracks[split]):,} boxes)")
        ax.grid(False)
        ax.set_xlabel("cx (px)")
    axes[0][0].set_ylabel("cy (px)")
    fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8, label="boxes per 10×10 px cell")
    return save(fig, path)


def plot_box_height(tracks: dict[str, pd.DataFrame], path: Path) -> Path:
    """Distribution of box height h per split (log-spaced bins, share of boxes)."""
    hs = {s: t["h"].to_numpy() for s, t in tracks.items()}
    lo, hi = min(h.min() for h in hs.values()), max(h.max() for h in hs.values())
    bins = np.geomspace(max(lo, 1.0), hi, 50)
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    for split, h in hs.items():
        c, _ = np.histogram(h, bins)
        ax.stairs(100 * c / len(h), bins, color=SPLIT_COLORS[split], linewidth=1.6,
                  label=f"{split} (median {np.median(h):.0f} px)")
    ax.set(xscale="log", xlabel="box height h (px, log scale)", ylabel="% of boxes")
    ax.set_title("Box height per split (used to normalize ADE)", loc="left")
    ax.legend()
    return save(fig, path)


def plot_ignored_share(tracks: dict[str, pd.DataFrame], path: Path) -> Path:
    """Percent of boxes whose center lies in an ignored region, per sequence."""
    share = {s: 100 * t.groupby("seq")["in_ignored"].mean() for s, t in tracks.items()}
    return _hbar_by_sequence(share, "% boxes with center in ignored region",
                             "Ignored-region share per sequence", path)


def plot_tracks(tracks: dict[str, pd.DataFrame], width: int, height: int, out_dir: Path) -> list[Path]:
    """All figures for parsed track tables."""
    return [plot_center_density(tracks, width, height, out_dir / "center_density.png"),
            plot_box_height(tracks, out_dir / "box_height.png"),
            plot_ignored_share(tracks, out_dir / "ignored_share_per_sequence.png")]


# ---------------------------------------------------------------- windows

def plot_window_samples(win: dict[str, np.ndarray], n: int, seed: int, path: Path) -> Path:
    """Small multiples of random windows: history and future relative to the first point."""
    total = len(win["hist"])
    pick = np.sort(np.random.default_rng(seed).choice(total, size=min(n, total), replace=False))
    cols = 4
    rows = int(np.ceil(len(pick) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.6 * cols, 2.3 * rows), squeeze=False)
    for ax, i in zip(axes.ravel(), pick):
        h, f = win["hist"][i], win["fut"][i]
        ax.plot(h[:, 0], h[:, 1], color=HISTORY_COLOR)
        ax.plot(np.r_[h[-1:, 0], f[:, 0]], np.r_[h[-1:, 1], f[:, 1]], color=FUTURE_COLOR)
        ax.plot(0, 0, "o", color=TEXT, markersize=3)
        ax.set_aspect("equal", adjustable="datalim")
        ax.invert_yaxis()
        ax.tick_params(labelsize=6)
        ax.set_title(f"{win['seq'][i]} id{win['track_id'][i]} f{win['start_frame'][i]}",
                     fontsize=7, fontweight="normal", color=TEXT_MUTED)
    for ax in axes.ravel()[len(pick):]:
        ax.set_visible(False)
    handles = [plt.Line2D([], [], color=HISTORY_COLOR), plt.Line2D([], [], color=FUTURE_COLOR),
               plt.Line2D([], [], color=TEXT, marker="o", linestyle="", markersize=3)]
    fig.legend(handles, ["history (75)", "future (75)", "window origin (0, 0)"], loc="upper right", ncols=3)
    fig.suptitle("Random train windows, x~ / y~ in px (y down)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return save(fig, path)


def plot_relative_distribution(win: dict[str, np.ndarray], sigma_n: float, path: Path) -> Path:
    """Left: pooled x~ and y~ values with ±sigma_n. Right: future endpoint density."""
    rel = np.concatenate([win["hist"], win["fut"]], axis=1)
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.5, 3.4), gridspec_kw={"width_ratios": [1.3, 1]})
    lim = np.percentile(np.abs(rel), 99.5)
    bins = np.linspace(-lim, lim, 121)
    for k, (name, color) in enumerate([("x~", HISTORY_COLOR), ("y~", FUTURE_COLOR)]):
        c, _ = np.histogram(rel[..., k].ravel(), bins)
        a.stairs(100 * c / rel[..., k].size, bins, color=color, label=name)
    for s in (-sigma_n, sigma_n):
        a.axvline(s, color=TEXT_MUTED, linestyle="--", linewidth=1)
    a.text(sigma_n, a.get_ylim()[1] * 0.95, f" σn = {sigma_n:.1f} px", color=TEXT, fontsize=8, va="top")
    a.set(xlabel="relative position (px, 99.5% range)", ylabel="% of values", yscale="log")
    a.set_title("Pooled x~ and y~ (train windows)", loc="left")
    a.legend(loc="upper left")
    end = win["fut"][:, -1]
    hb = b.hexbin(end[:, 0], end[:, 1], gridsize=50, cmap=SEQ_CMAP, bins="log", mincnt=1)
    b.set(xlabel="x~ at frame 150 (px)", ylabel="y~ at frame 150 (px)", aspect="equal")
    b.invert_yaxis()
    b.grid(False)
    b.set_title("Future endpoint (train)", loc="left")
    fig.colorbar(hb, ax=b, label="windows (log)")
    fig.tight_layout()
    return save(fig, path)


def plot_windows_per_sequence(wins: dict[str, dict[str, np.ndarray]], path: Path) -> Path:
    """Number of windows contributed by each sequence, per split."""
    counts = {s: pd.Series(Counter(w["seq"].tolist()), dtype=float) for s, w in wins.items()}
    return _hbar_by_sequence(counts, "windows", "Windows per sequence (sequences with 0 windows omitted)", path)


def plot_window_motion(wins: dict[str, dict[str, np.ndarray]], floor: float, path: Path) -> Path:
    """ECDF of the largest displacement from the origin inside each window (log x, clipped at `floor`)."""
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    for split, w in wins.items():
        rel = np.concatenate([w["hist"], w["fut"]], axis=1)
        d = np.sort(np.maximum(np.linalg.norm(rel, axis=-1).max(axis=1), floor))
        ax.step(d, 100 * np.arange(1, len(d) + 1) / len(d), where="post", color=SPLIT_COLORS[split],
                label=f"{split}: n={len(d):,}, median {np.median(d):.1f} px")
    ax.set(xscale="log", ylim=(0, 100), ylabel="cumulative % of windows",
           xlabel=f"max displacement from window origin (px, log, values < {floor} shown at {floor})")
    ax.set_title("Motion per window (150 frames)", loc="left")
    ax.legend(loc="lower right")
    return save(fig, path)


def plot_windows(wins: dict[str, dict[str, np.ndarray]], sigma_n: float, seed: int, out_dir: Path) -> list[Path]:
    """All figures for the window arrays."""
    return [plot_window_samples(wins["train"], 16, seed, out_dir / "window_samples_train.png"),
            plot_relative_distribution(wins["train"], sigma_n, out_dir / "relative_distribution_train.png"),
            plot_window_motion({s: w for s, w in wins.items()}, 0.1, out_dir / "window_motion.png"),
            plot_windows_per_sequence(wins, out_dir / "windows_per_sequence.png")]


# ---------------------------------------------------------------- length stats

def plot_length_histogram(lengths: dict[str, np.ndarray], edges: list[int], min_len: int, path: Path) -> Path:
    """Share of trajectories per length bin, train vs val, with the window threshold marked."""
    labels = _bin_labels(edges)
    series = {s: list(100 * _bin_counts(l, edges) / len(l)) for s, l in lengths.items()}
    fig, ax = plt.subplots(figsize=(8, 3.4))
    _grouped_bars(ax, labels, series, fmt="{:.1f}", show_zero=False)
    if min_len in edges:
        ax.axvline(edges.index(min_len) - 0.5, color=TEXT_MUTED, linestyle="--", linewidth=1)
        ax.text(edges.index(min_len) - 0.4, ax.get_ylim()[1] * 0.95, f"≥ {min_len}: usable for windows",
                color=TEXT, fontsize=8, va="top")
    ax.set(xlabel="trajectory length (frames)", ylabel="% of trajectories")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", fontsize=7)
    ax.set_title("Trajectory length distribution", loc="left")
    ax.legend(title=None, loc="center right")
    return save(fig, path)


def plot_length_ecdf(lengths: dict[str, np.ndarray], min_len: int, path: Path) -> Path:
    """ECDF of trajectory length (log x) with the window threshold."""
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    for split, l in lengths.items():
        x = np.sort(l)
        pct = 100 * (l >= min_len).mean()
        ax.step(x, 100 * np.arange(1, len(x) + 1) / len(x), where="post", color=SPLIT_COLORS[split],
                label=f"{split}: n={len(x):,}, {pct:.1f}% ≥ {min_len}")
    ax.axvline(min_len, color=TEXT_MUTED, linestyle="--", linewidth=1)
    ax.set(xscale="log", xlabel="trajectory length (frames, log scale)", ylabel="cumulative % of trajectories",
           ylim=(0, 100))
    ax.set_title("Cumulative trajectory length", loc="left")
    ax.legend(loc="lower right")
    return save(fig, path)


def plot_windows_by_length(lengths: dict[str, np.ndarray], edges: list[int], total: int, stride: int,
                           path: Path) -> Path:
    """Windows contributed by trajectories in each length bin (bins below the threshold omitted)."""
    keep = [i for i, e in enumerate(edges) if e >= total]
    labels = [_bin_labels(edges)[i] for i in keep]
    series = {}
    for split, l in lengths.items():
        nwin = np.where(l >= total, (l - total) // stride + 1, 0)
        series[split] = list(100 * _bin_counts(l, edges, nwin)[keep] / max(nwin.sum(), 1))
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    _grouped_bars(ax, labels, series, fmt="{:.1f}", show_zero=False)
    ax.set(xlabel="trajectory length (frames)", ylabel="% of windows in split")
    ax.set_title(f"Where windows come from ({total} frames, stride {stride})", loc="left")
    ax.legend(loc="upper right")
    return save(fig, path)


def plot_lengths(lengths: dict[str, np.ndarray], edges: list[int], min_len: int, total: int, stride: int,
                 out_dir: Path) -> list[Path]:
    """All figures for trajectory-length statistics."""
    return [plot_length_histogram(lengths, edges, min_len, out_dir / "length_histogram.png"),
            plot_length_ecdf(lengths, min_len, out_dir / "length_ecdf.png"),
            plot_windows_by_length(lengths, edges, total, stride, out_dir / "windows_by_length.png")]
