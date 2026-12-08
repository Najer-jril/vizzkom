"""Descriptive RM1 analysis: gaps inside a linear GT segment vs gaps across a turning point (D-116).

Run: python -m tatrack.eval.gt_linearity [--config configs/gt_check.yaml]
For every eligible validation gap of the selection run (gaps.parquet), count GT frames
t_last .. t_last + k + 1 with |Δ²| >= threshold_px (Δ² of the box center, defined where both neighbours
exist). 0 -> "dalam segmen linear GT", >= 1 -> "melewati titik belok".
Outputs (in <linearity.output_dir>/<timestamp>/):
  per_label.csv       per model and label: ADE_n / FDE_n with the selection aggregation (D-80) inside the
                      label, pooled medians, number of gaps and of (pattern, level) combinations
  per_label_kbin.csv  per model, label and k bin: pooled median ADE_n / FDE_n and number of gaps
  gap_labels.parquet  every distinct gap with its number of turning-point frames and label
  config.yaml, runinfo.json
Descriptive only: not in the statistical tests, does not change the selection.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from tatrack.data.detrac_xml import load_split
from tatrack.data.gt_check import KEYS, second_differences
from tatrack.eval.select import selection_table
from tatrack.utils.config import Config, apply_overrides, load_config, project_root, resolve_path
from tatrack.utils.runinfo import make_run_dir, save_run_info

DEFAULT_CONFIG = Path("configs/gt_check.yaml")
GAP_KEYS = ["seq", "track", "seg_id", "t_last", "k"]
FRAME_SPAN = 10**7      # > any frame number; separates trajectories in one sorted key space


def kink_counts(tracks: pd.DataFrame, gaps: pd.DataFrame, threshold: float, measure: str) -> np.ndarray:
    """Number of frames t_last .. t_last + k + 1 with |Δ²| >= threshold, per gap row."""
    d2 = second_differences(tracks)
    kinks = d2[np.abs(d2[f"d2{measure}"]) >= threshold]
    codes = pd.MultiIndex.from_frame(tracks[KEYS].drop_duplicates())
    def code_of(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
        return codes.get_indexer(pd.MultiIndex.from_frame(df[cols].set_axis(KEYS, axis=1)))
    kc = code_of(kinks, KEYS)
    gc = code_of(gaps, ["seq", "track", "seg_id"])
    if (gc < 0).any():
        raise ValueError("gaps reference trajectories that are not in the GT tracks")
    keys = np.sort(kc.astype(np.int64) * FRAME_SPAN + kinks["frame"].to_numpy(np.int64))
    lo = gc.astype(np.int64) * FRAME_SPAN + gaps["t_last"].to_numpy(np.int64)
    hi = lo + gaps["k"].to_numpy(np.int64) + 1
    return np.searchsorted(keys, hi, side="right") - np.searchsorted(keys, lo, side="left")


def per_label(gaps: pd.DataFrame, labels: dict[str, str]) -> pd.DataFrame:
    rows = []
    for key, name in labels.items():
        sub = gaps[gaps["label"] == key]
        overall, _ = selection_table(sub, "ade_n", "fde_n")
        for model, r in overall.iterrows():
            g = sub[sub["model"] == model]
            rows.append({"model": model, "label": name, "ade_n_sel": r["sel_ade_n"], "fde_n_sel": r["sel_fde_n"],
                         "ade_n_median_pooled": g["ade_n"].median(), "fde_n_median_pooled": g["fde_n"].median(),
                         "n_gap_rows": len(g), "n_pattern_level": int(r["n_conditions"])})
    return pd.DataFrame(rows)


def per_label_kbin(gaps: pd.DataFrame, labels: dict[str, str]) -> pd.DataFrame:
    g = gaps.assign(label=gaps["label"].map(labels))
    out = g.groupby(["model", "label", "k_bin"], observed=True).agg(
        ade_n_median=("ade_n", "median"), fde_n_median=("fde_n", "median"), n_gap_rows=("ade_n", "size"))
    return out.reset_index()


def main() -> None:
    """CLI: label RM1 validation gaps by GT linearity and compare models per label."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides")
    args = parser.parse_args()
    cfg: Config = apply_overrides(load_config(args.config), args.set)
    lin = cfg["linearity"]
    data = load_config(resolve_path(cfg, cfg["data_config"]))
    tracks = load_split(data, "val")
    gaps = pd.read_parquet(resolve_path(cfg, lin["select_dir"]) / "gaps.parquet")
    gaps = gaps[gaps["model"].isin(lin["models"])].reset_index(drop=True)
    distinct = gaps[[*GAP_KEYS, "k_bin"]].drop_duplicates(GAP_KEYS).reset_index(drop=True)
    distinct["n_kink_frames"] = kink_counts(tracks, distinct, cfg["threshold_px"], lin["measure"])
    distinct["label"] = np.where(distinct["n_kink_frames"] > 0, "kink", "linear")
    gaps = gaps.merge(distinct[[*GAP_KEYS, "n_kink_frames", "label"]], on=GAP_KEYS, how="left", validate="m:1")
    out = make_run_dir(resolve_path(cfg, lin["output_dir"]))
    save_run_info(out, cfg, project_root(cfg))
    distinct.to_parquet(out / "gap_labels.parquet", index=False)
    table = per_label(gaps, lin["labels"])
    table.to_csv(out / "per_label.csv", index=False)
    per_label_kbin(gaps, lin["labels"]).to_csv(out / "per_label_kbin.csv", index=False)
    share = distinct.groupby("k_bin", observed=True)["label"].apply(lambda s: 100.0 * (s == "kink").mean())
    print(f"distinct gaps: {len(distinct)}, kink: {100.0 * (distinct['label'] == 'kink').mean():.1f}%")
    print("% kink per k bin:", share.round(1).to_dict())
    print(table.round(5).to_string(index=False))
    print(f"written: {out}")


if __name__ == "__main__":
    main()
