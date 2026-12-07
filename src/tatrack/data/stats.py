"""Trajectory-length statistics for the train and val splits.

Run: python -m tatrack.data.stats [--config configs/data.yaml] [--rebuild]
Writes CSV + JSON (plus config copy and run info) to `output.stats_dir`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tatrack.data.detrac_xml import load_split
from tatrack.data.windows import n_windows, prepare_tracks, trajectory_lengths
from tatrack.utils.config import (Config, default_data_config_path, figures_dir, load_config, project_root,
                                  resolve_path)
from tatrack.utils.runinfo import save_run_info
from tatrack.utils.seed import set_seed

STATS_SPLITS = ("train", "val")


def length_summary(lengths: np.ndarray, w: dict) -> dict[str, float | int]:
    """Five-number summary, and per H: share of trajectories >= H+F and window count."""
    q1, med, q3 = np.percentile(lengths, [25, 50, 75])
    out: dict[str, float | int] = {
        "n_trajectories": int(lengths.size),
        "min": int(lengths.min()), "q1": float(q1), "median": float(med),
        "q3": float(q3), "max": int(lengths.max()), "mean": float(lengths.mean()),
    }
    for h in w["history_lengths"]:
        total = h + w["future"]
        out[f"pct_ge_{total}"] = float(100.0 * (lengths >= total).mean())
        out[f"n_windows_h{h}"] = int(sum(n_windows(int(n), total, w["stride"]) for n in lengths))
    return out


def length_histogram(lengths: np.ndarray, edges: list[int]) -> pd.DataFrame:
    """Counts per [lo, hi) bin; the last bin is open-ended."""
    bounds = [*edges, np.inf]
    rows = [{"bin_lo": lo, "bin_hi": hi, "count": int(((lengths >= lo) & (lengths < hi)).sum())}
            for lo, hi in zip(bounds[:-1], bounds[1:])]
    return pd.DataFrame(rows)


def table_counts(raw: pd.DataFrame, used: pd.DataFrame) -> dict[str, float | int]:
    """Box / track / segment counts of the raw table and the table used for windows."""
    n_ids = raw.groupby(["seq", "track_id"]).ngroups
    n_segs = raw.groupby(["seq", "track_id", "seg_id"]).ngroups
    return {
        "n_sequences": int(raw["seq"].nunique()),
        "n_boxes": int(len(raw)),
        "n_track_ids": int(n_ids),
        "n_segments_raw": int(n_segs),
        "n_tracks_with_breaks": int((raw.groupby(["seq", "track_id"])["seg_id"].max() > 0).sum()),
        "pct_boxes_in_ignored": float(100.0 * raw["in_ignored"].mean()),
        "n_boxes_used": int(len(used)),
    }


def split_stats(cfg: Config, split: str, rebuild: bool) -> tuple[dict[str, Any], pd.DataFrame, pd.Series]:
    """Summary dict, histogram table and per-trajectory lengths of one split."""
    w = cfg["windows"]
    raw = load_split(cfg, split, rebuild=rebuild)
    used = prepare_tracks(raw, split, cfg)
    lengths = trajectory_lengths(used)
    summary = {"split": split, **table_counts(raw, used),
               **length_summary(lengths.to_numpy(), w)}
    hist = length_histogram(lengths.to_numpy(), cfg["stats"]["hist_bins"])
    hist.insert(0, "split", split)
    return summary, hist, lengths


def format_report(summary: dict[str, Any], hist: pd.DataFrame) -> str:
    """Plain-text report for one split."""
    lines = [f"== {summary['split']} =="]
    lines += [f"  {k:<22} {v:.2f}" if isinstance(v, float) else f"  {k:<22} {v}"
              for k, v in summary.items() if k != "split"]
    lines.append("  length histogram [lo, hi):")
    for r in hist.itertuples():
        hi = "inf" if np.isinf(r.bin_hi) else int(r.bin_hi)
        lines.append(f"    [{int(r.bin_lo):>5}, {hi:>5}) {r.count:>6}")
    return "\n".join(lines)


def save_outputs(out_dir: Path, summaries: list[dict], hists: list[pd.DataFrame], lengths: dict[str, pd.Series]) -> None:
    """Write summary.csv, histogram.csv, lengths_<split>.csv and stats.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summaries).to_csv(out_dir / "summary.csv", index=False)
    hist = pd.concat(hists, ignore_index=True)
    hist.to_csv(out_dir / "histogram.csv", index=False)
    for split, s in lengths.items():
        s.reset_index().to_csv(out_dir / f"lengths_{split}.csv", index=False)
    payload = {"summary": summaries,
               "histogram": hist.replace({np.inf: None}).to_dict(orient="records")}
    (out_dir / "stats.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    """CLI: compute and save trajectory-length statistics for train and val."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--config", type=Path, default=default_data_config_path())
    parser.add_argument("--rebuild", action="store_true", help="re-parse XML even if parquet exists")
    parser.add_argument("--no-plots", action="store_true", help="skip figures")
    args = parser.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    out_dir = resolve_path(cfg, cfg["output"]["stats_dir"])
    summaries, hists, lengths = [], [], {}
    for split in STATS_SPLITS:
        summary, hist, lens = split_stats(cfg, split, args.rebuild)
        summaries.append(summary)
        hists.append(hist)
        lengths[split] = lens
        print(format_report(summary, hist))
    save_outputs(out_dir, summaries, hists, lengths)
    save_run_info(out_dir, cfg, project_root(cfg))
    print(f"Saved to {out_dir}")
    if not args.no_plots:
        from tatrack.viz.data_plots import plot_lengths
        w = cfg["windows"]
        arrays = {s: l.to_numpy() for s, l in lengths.items()}
        total = max(w["history_lengths"]) + w["future"]
        for p in plot_lengths(arrays, cfg["stats"]["hist_bins"], total, total, w["stride"], figures_dir(cfg, "stats")):
            print(f"Figure: {p}")


if __name__ == "__main__":
    main()
