"""RM1 gap evaluator: every model on every gap of every mask condition of a split.

Run: python -m tatrack.eval.gaps --split val [--config configs/gap_eval.yaml] [--set models.cv_gap.w=10]
Outputs (in <output_dir>/<split>/<timestamp>):
  gaps.parquet            one row per (gap, model): split, seq, pattern, level, seed, track, seg_id,
                          t_last, k, k_bin, model, offline, ade_px, fde_px, ade_n, fde_n
  gap_status.csv          per condition: counts and % of eligible / insufficient_history /
                          truncated_end / gap_too_long
  per_sequence.csv        median over gaps per (model, condition, seq)
  per_sequence_seedavg.csv  mean over seeds of the per-sequence medians
  summary.csv             mean over sequences of the seed-averaged medians, per (model, pattern, level)
  config.yaml, runinfo.json
The test split is not accepted here; it is evaluated only by tatrack.eval.eval_final (Fase G).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from tatrack.baselines import GapModel, build_baselines
from tatrack.data.detrac_xml import load_split
from tatrack.data.windows import drop_ignored
from tatrack.gaps.extract import STATUSES, build_rows, find_gaps, gap_batch, observed_rows, status_counts
from tatrack.gaps.metrics import gap_errors, k_bin_labels
from tatrack.sim.build_masks import load_mask_config
from tatrack.sim.verify_masks import load_split_masks
from tatrack.utils.config import Config, apply_overrides, load_config, project_root, resolve_path
from tatrack.utils.runinfo import make_run_dir, save_run_info

DEFAULT_CONFIG = Path("configs/gap_eval.yaml")
METRICS = ["ade_px", "fde_px", "ade_n", "fde_n"]
CONDITION_KEYS = ["split", "pattern", "level", "seed"]


def load_gap_config(path: Path, overrides: list[str] | None = None) -> Config:
    """Gap-eval config with `data` and `masks` configs attached."""
    cfg = apply_overrides(load_config(path), overrides or [])
    cfg["masks"] = load_mask_config(resolve_path(cfg, cfg["mask_config"]))
    cfg["data"] = load_config(resolve_path(cfg, cfg["data_config"]))
    return cfg


def split_tracks(cfg: Config, split: str) -> pd.DataFrame:
    """Ground-truth tracks of a split, with the configured ignored-region policy."""
    tracks = load_split(cfg["data"], split)
    return drop_ignored(tracks) if cfg.get("drop_ignored", False) else tracks


def condition_frames(split: str, cond: dict[str, Any], batch, models: list[GapModel], cfg: Config) -> pd.DataFrame:
    """Long-format rows for every model on the eligible gaps of one condition."""
    base = pd.DataFrame({"split": split, "seq": batch.seq, "pattern": cond["pattern"], "level": cond["level"],
                         "seed": cond["seed"], "track": batch.track_id, "seg_id": batch.seg_id,
                         "t_last": batch.t_last, "k": batch.k, "k_bin": k_bin_labels(batch.k, cfg["k_bins"])})
    frames = []
    for m in models:
        errs = gap_errors(m.predict(batch, cfg["horizon"]), batch)
        frames.append(base.assign(model=m.name, offline=m.offline, **errs))
    return pd.concat(frames, ignore_index=True)


def evaluate_split(cfg: Config, split: str, models: list[GapModel]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(per-gap long table, per-condition gap status table) for one split."""
    rows = build_rows(split_tracks(cfg, split))
    meta, masks = load_split_masks(cfg["masks"], split)
    gap_tables, status_rows = [], []
    for cond in meta["conditions"]:
        observed = observed_rows(rows, {seq: m[cond["key"]] for seq, m in masks.items()})
        gaps = find_gaps(rows, observed, cfg["h_elig"], cfg["horizon"])
        counts = status_counts(gaps)
        total = max(sum(counts.values()), 1)
        status_rows.append({"split": split, "pattern": cond["pattern"], "level": cond["level"], "seed": cond["seed"],
                            "n_gaps": sum(counts.values()), **counts,
                            **{f"pct_{s}": 100.0 * counts[s] / total for s in STATUSES}})
        batch = gap_batch(rows, observed, gaps, cfg["h_elig"], cfg["horizon"])
        if len(batch):
            gap_tables.append(condition_frames(split, cond, batch, models, cfg))
    return pd.concat(gap_tables, ignore_index=True), pd.DataFrame(status_rows)


def per_sequence(gaps: pd.DataFrame) -> pd.DataFrame:
    """Median over gaps per (model, condition, sequence)."""
    keys = ["model", "offline", *CONDITION_KEYS, "seq"]
    med = gaps.groupby(keys)[METRICS].median()
    return med.join(gaps.groupby(keys).size().rename("n_gaps")).reset_index()


def seed_average(per_seq: pd.DataFrame) -> pd.DataFrame:
    """Mean over seeds of the per-sequence medians (uniform has one seed, so it is unchanged)."""
    keys = ["model", "offline", "split", "pattern", "level", "seq"]
    return per_seq.groupby(keys)[[*METRICS, "n_gaps"]].mean().reset_index()


def summary(seed_avg: pd.DataFrame) -> pd.DataFrame:
    """Mean over sequences per (model, pattern, level)."""
    keys = ["model", "offline", "split", "pattern", "level"]
    out = seed_avg.groupby(keys)[METRICS].mean()
    return out.join(seed_avg.groupby(keys)["seq"].nunique().rename("n_sequences")).reset_index()


def write_outputs(run_dir: Path, gaps: pd.DataFrame, status: pd.DataFrame) -> pd.DataFrame:
    """Save every table; returns the summary table."""
    gaps.to_parquet(run_dir / "gaps.parquet", index=False)
    status.to_csv(run_dir / "gap_status.csv", index=False)
    ps = per_sequence(gaps)
    ps.to_csv(run_dir / "per_sequence.csv", index=False)
    sa = seed_average(ps)
    sa.to_csv(run_dir / "per_sequence_seedavg.csv", index=False)
    sm = summary(sa)
    sm.to_csv(run_dir / "summary.csv", index=False)
    return sm


def main() -> None:
    """CLI: evaluate the baselines on the validation gaps."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--split", default="val", choices=["val"], help="test only via tatrack.eval.eval_final")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides")
    args = parser.parse_args()
    cfg = load_gap_config(args.config, args.set)
    run_dir = make_run_dir(resolve_path(cfg, cfg["output_dir"]) / args.split)
    save_run_info(run_dir, cfg, project_root(cfg))
    gaps, status = evaluate_split(cfg, args.split, build_baselines(cfg["models"]))
    sm = write_outputs(run_dir, gaps, status)
    elig = status.groupby(["pattern", "level"])[["n_gaps", *STATUSES]].sum()
    print("Gap status (summed over seeds):")
    print(elig.to_string())
    print("\nSummary (mean over sequences of seed-averaged per-sequence medians):")
    print(sm.round(4).to_string(index=False))
    print(f"\nrun dir: {run_dir}")


if __name__ == "__main__":
    main()
