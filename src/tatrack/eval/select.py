"""Fase F: select every model's hyperparameters on the validation gaps.

Run: python -m tatrack.eval.select --split val [--run-suffix _debug]
Outputs in <output_dir>/<timestamp>/: candidates.csv (selection metric, FDE_n, gap coverage),
per_condition.csv, gaps.parquet, config.yaml, runinfo.json, selected.yaml; and, for real runs,
configs/selected.yaml. With --run-suffix (e.g. debug checkpoints) configs/selected.yaml is NOT written.
Only the validation split is accepted.
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from tatrack.baselines import GapModel, build_baselines
from tatrack.eval.gaps import evaluate_split, load_gap_config, per_sequence, seed_average
from tatrack.eval.learned import learned_gap_model
from tatrack.gaps.extract import build_rows, find_gaps, history_coverage, observed_rows
from tatrack.sim.verify_masks import load_split_masks
from tatrack.train.train_motion import load_train_config, run_dir_for
from tatrack.utils.config import Config, load_config, project_root, resolve_path
from tatrack.utils.device import get_device
from tatrack.utils.runinfo import make_run_dir, save_run_info

DEFAULT_CONFIG = Path("configs/select.yaml")


def baseline_candidates(gap_cfg: Config, grid: Config) -> tuple[list[GapModel], list[dict[str, Any]]]:
    """One GapModel per CV w and per KF q_scale."""
    models, meta = [], []
    for w in grid["cv_gap"]["w"]:
        m = copy.deepcopy(gap_cfg["models"]["cv_gap"]) | {"w": w}
        (model,) = build_baselines({"cv_gap": m})
        models.append(GapModel(f"cv_gap[w={w}]", model.predict))
        meta.append({"candidate": f"cv_gap[w={w}]", "family": "cv_gap", "param": "w", "value": w, "history": 75})
    for q in grid["kf_gap"]["q_scale"]:
        m = copy.deepcopy(gap_cfg["models"]["kf_gap"]) | {"q_scale": q}
        (model,) = build_baselines({"kf_gap": m})
        models.append(GapModel(f"kf_gap[q={q}]", model.predict))
        meta.append({"candidate": f"kf_gap[q={q}]", "family": "kf_gap", "param": "q_scale", "value": q, "history": 75})
    return models, meta


def learned_candidates(sel_cfg: Config, family: str, suffix: str, batch_size: int):
    """GapModels for the trained checkpoints of one family; missing checkpoints are reported."""
    device = get_device("auto")
    models, meta, missing = [], [], []
    for rel in sel_cfg["grid"][family]:
        cfg = load_train_config(resolve_path(sel_cfg, rel))
        ckpt = run_dir_for(cfg, cfg["run_name"] + suffix) / sel_cfg["checkpoint"]
        if not ckpt.exists():
            missing.append(str(ckpt))
            continue
        model, ck = learned_gap_model(cfg["run_name"], ckpt, device, batch_size)
        models.append(model)
        meta.append({"candidate": cfg["run_name"], "family": family, "param": "H x g" if family == "tlstm" else "H",
                     "value": cfg["run_name"], "history": ck["history"], "config": rel, "checkpoint": str(ckpt),
                     "decay": cfg["model"].get("decay")})
    return models, meta, missing


def selection_table(gaps: pd.DataFrame, metric: str, secondary: str) -> pd.DataFrame:
    """Per candidate: median per sequence -> mean over seeds -> mean over sequences -> mean over conditions."""
    sa = seed_average(per_sequence(gaps))
    by_cond = sa.groupby(["model", "pattern", "level"])[[metric, secondary]].mean()
    per_cond = by_cond.reset_index()
    overall = per_cond.groupby("model")[[metric, secondary]].mean()
    overall["n_conditions"] = per_cond.groupby("model").size()
    return overall.rename(columns={metric: f"sel_{metric}", secondary: f"sel_{secondary}"}), per_cond


def coverage_table(gap_cfg: Config, split: str, histories: list[int]) -> dict[int, float]:
    """% of gaps (pooled over all conditions) whose trajectory has >= H frames up to t_last."""
    rows = build_rows(load_split_tracks(gap_cfg, split))
    meta, masks = load_split_masks(gap_cfg["masks"], split)
    hit = {h: 0 for h in histories}
    total = 0
    for cond in meta["conditions"]:
        g = find_gaps(rows, observed_rows(rows, {s: m[cond["key"]] for s, m in masks.items()}),
                      gap_cfg["h_elig"], gap_cfg["horizon"])
        for h in histories:
            hit[h] += history_coverage(g, h)[0]
        total += history_coverage(g, histories[0])[1]
    return {h: 100.0 * hit[h] / max(total, 1) for h in histories}


def load_split_tracks(gap_cfg: Config, split: str):
    """Same track table as the gap evaluator."""
    from tatrack.eval.gaps import split_tracks
    return split_tracks(gap_cfg, split)


def pick_best(table: pd.DataFrame, metric: str) -> dict[str, dict[str, Any]]:
    """Lowest selection metric per family."""
    out = {}
    for family, grp in table.groupby("family"):
        best = grp.sort_values(f"sel_{metric}").iloc[0]
        out[family] = {k: (v.item() if hasattr(v, "item") else v) for k, v in best.dropna().items()}
    return out


def warnings_for(best: dict[str, dict[str, Any]], reference_history: int) -> list[str]:
    """Warn when a learned model with H < reference is selected."""
    msgs = []
    for family in ("lstm", "tlstm"):
        if family in best and best[family]["history"] < reference_history:
            msgs.append(f"WARNING: {family} selected H={best[family]['history']} < {reference_history}. This deviates "
                        f"from Tabel 3.5/3.8 and needs supervisor approval before Fase G.")
    return msgs


def main() -> None:
    """CLI: run the validation grid and write the selection."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--split", default="val", choices=["val"])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--run-suffix", default="", help="checkpoint run-id suffix, e.g. _debug (no configs/selected.yaml)")
    args = parser.parse_args()
    sel = load_config(args.config)
    gap_cfg = load_gap_config(resolve_path(sel, sel["gap_eval_config"]))
    run = make_run_dir(resolve_path(sel, sel["output_dir"]), "debug" if args.run_suffix else None)
    save_run_info(run, sel, project_root(sel))

    models, meta = baseline_candidates(gap_cfg, sel["grid"])
    missing = []
    for family in ("lstm", "tlstm"):
        m, md, miss = learned_candidates(sel, family, args.run_suffix, sel["batch_size"])
        models, meta, missing = models + m, meta + md, missing + miss
    gaps, _ = evaluate_split(gap_cfg, args.split, models)
    gaps.to_parquet(run / "gaps.parquet", index=False)

    overall, per_cond = selection_table(gaps, sel["metric"], sel["secondary"])
    coverage = coverage_table(gap_cfg, args.split, sorted({m["history"] for m in meta}))
    table = pd.DataFrame(meta).merge(overall, left_on="candidate", right_index=True)
    table["coverage_pct"] = table["history"].map(coverage)
    table = table.sort_values(["family", f"sel_{sel['metric']}"])
    table.to_csv(run / "candidates.csv", index=False)
    per_cond.to_csv(run / "per_condition.csv", index=False)

    best = pick_best(table, sel["metric"])
    selection = {"split": args.split, "metric": sel["metric"], "run_dir": str(run),
                 "debug": bool(args.run_suffix), "selected": best}
    (run / "selected.yaml").write_text(yaml.safe_dump(selection, sort_keys=False))
    if not args.run_suffix:
        resolve_path(sel, sel["selected_path"]).write_text(
            "# Written by python -m tatrack.eval.select (validation only). Do not edit by hand.\n"
            + yaml.safe_dump(selection, sort_keys=False))

    cols = ["family", "candidate", "history", f"sel_{sel['metric']}", f"sel_{sel['secondary']}", "coverage_pct"]
    print(table[cols].round(5).to_string(index=False))
    for path in missing:
        print(f"missing checkpoint (candidate skipped): {path}")
    for msg in warnings_for(best, sel["reference_history"]):
        print(msg)
    print(f"run dir: {run}" + ("" if args.run_suffix else f"\nselected: {sel['selected_path']}"))


if __name__ == "__main__":
    main()
