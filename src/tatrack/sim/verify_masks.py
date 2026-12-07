"""Check stored masks against their targets.

Run: python -m tatrack.sim.verify_masks [--config configs/masks.yaml]
Writes <verify.output_dir>/summary.csv (one row per split, pattern, level, seed),
per_sequence.csv, mask_raster.png, config.yaml, runinfo.json.
Pooled L excludes frame 0 of every sequence; pooled b is the mean of all gap lengths.
Rows whose pooled relative difference exceeds verify.rel_tol are flagged, never adjusted.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tatrack.sim.build_masks import DEFAULT_CONFIG, load_mask_config, masks_dir
from tatrack.sim.frame_loss import gap_lengths, loss_rate
from tatrack.utils.config import Config, project_root, resolve_path
from tatrack.utils.runinfo import save_run_info


def load_split_masks(cfg: Config, split: str) -> tuple[dict[str, Any], dict[str, dict[str, np.ndarray]]]:
    """(metadata, seq -> key -> mask) for one split."""
    d = masks_dir(cfg, split)
    meta = json.loads((d / "metadata.json").read_text(encoding="utf-8"))
    masks = {}
    for seq in meta["sequences"]:
        with np.load(d / f"{seq}.npz") as z:
            masks[seq] = {k: z[k] for k in z.files}
    return meta, masks


def gap_histogram(gaps: np.ndarray, bins: dict[str, list[int | None]]) -> dict[str, int]:
    """Counts per named inclusive bin [lo, hi] (hi None = open)."""
    return {f"gaps_{name}": int(((gaps >= lo) & ((gaps <= hi) if hi is not None else True)).sum())
            for name, (lo, hi) in bins.items()}


def rel_diff(empirical: float, target: float) -> float:
    """|empirical - target| / target."""
    return abs(empirical - target) / target if target else float("nan")


def condition_row(split: str, cond: dict[str, Any], per_seq: dict[str, np.ndarray], cfg: Config) -> dict[str, Any]:
    """Pooled and per-sequence statistics of one condition."""
    lost = sum(int((~m[1:]).sum()) for m in per_seq.values())
    frames = sum(len(m) - 1 for m in per_seq.values())
    gaps = np.concatenate([gap_lengths(m) for m in per_seq.values()])
    seq_L = np.array([loss_rate(m, exclude_first=True) for m in per_seq.values()])
    L_emp, b_emp = lost / frames, float(gaps.mean()) if gaps.size else float("nan")
    t = cond["targets"]
    tol = cfg["verify"]["rel_tol"]
    row = {"split": split, "pattern": cond["pattern"], "level": cond["level"], "seed": cond["seed"],
           "L_target": t["L"], "L_emp": L_emp, "L_rel_diff": rel_diff(L_emp, t["L"]),
           "b_target": t["b_mean"], "b_emp": b_emp, "b_rel_diff": rel_diff(b_emp, t["b_mean"]),
           "L_seq_min": seq_L.min(), "L_seq_q1": np.percentile(seq_L, 25), "L_seq_median": np.median(seq_L),
           "L_seq_q3": np.percentile(seq_L, 75), "L_seq_max": seq_L.max(), "L_seq_std": seq_L.std(),
           "n_gaps": int(gaps.size), **gap_histogram(gaps, cfg["verify"]["gap_bins"])}
    row["flag"] = bool(row["L_rel_diff"] > tol or row["b_rel_diff"] > tol)
    return row


def verify_split(cfg: Config, split: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Summary rows and per-sequence rows of one split."""
    meta, masks = load_split_masks(cfg, split)
    rows, seq_rows = [], []
    for cond in meta["conditions"]:
        per_seq = {seq: m[cond["key"]] for seq, m in masks.items()}
        rows.append(condition_row(split, cond, per_seq, cfg))
        seq_rows += [{"split": split, "key": cond["key"], "seq": seq, "n_frames": len(m),
                      "L": loss_rate(m, exclude_first=True)} for seq, m in per_seq.items()]
    return rows, seq_rows


def raster_figure(cfg: Config, out: Path) -> Path:
    """First n frames of one sequence for every pattern at one level and seed."""
    from tatrack.viz.mask_plots import plot_mask_raster
    f = cfg["verify"]["figure"]
    meta, masks = load_split_masks(cfg, f["split"])
    seq = f["seq"] or next(iter(meta["sequences"]))
    rows = {p: masks[seq][f"{p}_{f['level']}_s{0 if p == 'uniform' else f['seed']}"][: f["n_frames"]]
            for p in cfg["patterns"]}
    return plot_mask_raster(rows, f"{seq} ({f['split']}), level '{f['level']}', seed {f['seed']}",
                            out / "mask_raster.png")


def main() -> None:
    """CLI: verify every split and draw the raster figure."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    cfg = load_mask_config(args.config)
    out = resolve_path(cfg, cfg["verify"]["output_dir"])
    rows, seq_rows = [], []
    for split in cfg["splits"]:
        r, s = verify_split(cfg, split)
        rows += r
        seq_rows += s
    summary = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "summary.csv", index=False)
    pd.DataFrame(seq_rows).to_csv(out / "per_sequence.csv", index=False)
    save_run_info(out, cfg, project_root(cfg))
    cols = ["split", "pattern", "level", "seed", "L_target", "L_emp", "b_target", "b_emp", "flag"]
    print(summary[cols].round(4).to_string(index=False))
    print(f"flagged rows (> {cfg['verify']['rel_tol']:.0%}): {int(summary['flag'].sum())} / {len(summary)}")
    if not args.no_plots:
        print(f"Figure: {raster_figure(cfg, out)}")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
