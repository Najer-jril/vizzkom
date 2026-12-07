"""Shared matplotlib style: colors per split, sequential ramp, figure saving."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: files only, works on Colab and in tests

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

# Fixed categorical order (validated reference palette, first three slots).
SPLIT_COLORS = {"train": "#257de0", "val": "#f47230", "test": "#00b894"}
HISTORY_COLOR = "#257de0"
FUTURE_COLOR = "#f47230"
TEXT = "#191919"
TEXT_MUTED = "#666666"
GRID = "#e6e6e6"
SURFACE = "#ffffff"

# Single-hue sequential ramp (light -> dark blue) for densities.
SEQ_CMAP = LinearSegmentedColormap.from_list(
    "seq_blue", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])


def apply_style() -> None:
    """Thin marks, recessive axes and grid, text in neutral inks."""
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.labelsize": 9,
        "text.color": TEXT, "axes.labelcolor": TEXT_MUTED, "axes.edgecolor": GRID,
        "xtick.color": TEXT_MUTED, "ytick.color": TEXT_MUTED,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "lines.linewidth": 1.6, "legend.frameon": False, "legend.fontsize": 8,
    })


def save(fig: plt.Figure, path: Path) -> Path:
    """Save a figure as PNG and close it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


apply_style()
