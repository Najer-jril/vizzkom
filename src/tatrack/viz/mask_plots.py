"""Figures for frame-loss masks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.colors import ListedColormap

from tatrack.viz.style import HISTORY_COLOR, TEXT_MUTED, plt, save

LOST_COLOR = "#e6e6e6"


def plot_mask_raster(rows: dict[str, np.ndarray], title: str, path: Path) -> Path:
    """One row per pattern: received frames dark, lost frames light."""
    names = list(rows)
    n = max(len(m) for m in rows.values())
    grid = np.zeros((len(names), n))
    for i, name in enumerate(names):
        grid[i, : len(rows[name])] = rows[name]
    fig, ax = plt.subplots(figsize=(10, 0.55 * len(names) + 1.1))
    ax.imshow(grid, aspect="auto", interpolation="nearest", cmap=ListedColormap([LOST_COLOR, HISTORY_COLOR]),
              extent=(-0.5, n - 0.5, len(names) - 0.5, -0.5))
    labels = [f"{name}  (L = {1 - rows[name][1:].mean():.2f})" for name in names]
    ax.set_yticks(range(len(names)), labels)
    ax.set_xlabel("frame index")
    ax.grid(False)
    ax.set_title(title, loc="left")
    handles = [plt.Rectangle((0, 0), 1, 1, color=HISTORY_COLOR), plt.Rectangle((0, 0), 1, 1, color=LOST_COLOR)]
    ax.legend(handles, ["received", "lost"], loc="upper right", bbox_to_anchor=(1, 1.2), ncols=2,
              labelcolor=TEXT_MUTED)
    return save(fig, path)
