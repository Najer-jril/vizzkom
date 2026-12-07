"""Training figures."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from matplotlib.ticker import MaxNLocator

from tatrack.viz.style import FUTURE_COLOR, TEXT, TEXT_MUTED, plt, save


def plot_learning_curve(log: pd.DataFrame, title: str, path: Path) -> Path:
    """Left: training MSE (normalized). Right: validation ADE_px with the best epoch marked."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.5, 3.2))
    a.plot(log["epoch"], log["train_loss"], color=TEXT)
    a.set(yscale="log", xlabel="epoch", ylabel="MSE (normalized)")
    a.set_title("Training loss", loc="left")
    b.plot(log["epoch"], log["val_ade"], color=FUTURE_COLOR)
    best = log.loc[log["val_ade"].idxmin()]
    b.axvline(best["epoch"], color=TEXT_MUTED, linestyle="--", linewidth=1)
    b.text(best["epoch"], b.get_ylim()[1], f" best {best['val_ade']:.2f} px @ {int(best['epoch'])}",
           va="top", fontsize=8)
    b.set(xlabel="epoch", ylabel="ADE (px, 75 steps)")
    b.set_title("Validation ADE (fixed masks)", loc="left")
    for ax in (a, b):
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return save(fig, path)
