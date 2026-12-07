"""Fase G: final evaluation on the TEST split (locked).

Run (only after the selection is approved):
    python -m tatrack.eval.eval_final --i-confirm-final-test
Refuses to run unless the flag is given AND configs/selected.yaml exists (and is not a debug
selection). The sha256 of selected.yaml is logged. Outputs in runs/final/<timestamp>/:
gaps.parquet (Fase B per-gap format), gap_status.csv (counts and % per eligibility reason),
per_sequence.csv, per_sequence_seedavg.csv, summary.csv, final_log.json, config.yaml, runinfo.json.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

from tatrack.baselines import GapModel, build_baselines
from tatrack.eval.gaps import evaluate_split, load_gap_config, write_outputs
from tatrack.eval.learned import learned_gap_model
from tatrack.train.train_motion import load_train_config, run_dir_for
from tatrack.utils.config import Config, load_config, project_root, resolve_path
from tatrack.utils.device import get_device
from tatrack.utils.runinfo import make_run_dir, save_run_info

DEFAULT_SELECT_CONFIG = Path("configs/select.yaml")
FINAL_SPLIT = "test"
OUTPUT_SUBDIR = "final"


class LockedError(SystemExit):
    """Raised when the final test evaluation is not unlocked."""


def check_unlocked(confirmed: bool, selected_path: Path) -> dict[str, Any]:
    """Return the selection if every lock condition holds; otherwise refuse."""
    if not confirmed:
        raise LockedError("Refusing to evaluate TEST: pass --i-confirm-final-test (Fase G is locked).")
    if not selected_path.exists():
        raise LockedError(f"Refusing to evaluate TEST: {selected_path} does not exist (run Fase F first).")
    selection = yaml.safe_load(selected_path.read_text(encoding="utf-8"))
    if selection.get("debug", True) or selection.get("split") != "val":
        raise LockedError(f"Refusing to evaluate TEST: {selected_path} is not a validation selection of real runs.")
    return selection


def file_sha256(path: Path) -> str:
    """Hex digest of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def selected_models(selection: dict[str, Any], gap_cfg: Config, sel_cfg: Config, batch_size: int) -> list[GapModel]:
    """Selected CV, KF, LSTM, T-LSTM plus the offline linear interpolation reference."""
    best = selection["selected"]
    models_cfg = copy.deepcopy(gap_cfg["models"])
    models_cfg["cv_gap"]["w"] = best["cv_gap"]["value"]
    models_cfg["kf_gap"]["q_scale"] = best["kf_gap"]["value"]
    models = build_baselines(models_cfg)
    device = get_device("auto")
    for family in ("lstm", "tlstm"):
        cfg = load_train_config(resolve_path(sel_cfg, best[family]["config"]))
        ckpt = run_dir_for(cfg, cfg["run_name"]) / sel_cfg["checkpoint"]
        model, _ = learned_gap_model(cfg["run_name"], ckpt, device, batch_size)
        models.append(GapModel(family, model.predict))
    return models


def main() -> None:
    """CLI: locked final evaluation on the test split."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--i-confirm-final-test", action="store_true", dest="confirm")
    parser.add_argument("--config", type=Path, default=DEFAULT_SELECT_CONFIG)
    args = parser.parse_args()
    sel_cfg = load_config(args.config)
    selected_path = resolve_path(sel_cfg, sel_cfg["selected_path"])
    selection = check_unlocked(args.confirm, selected_path)
    digest = file_sha256(selected_path)

    gap_cfg = load_gap_config(resolve_path(sel_cfg, sel_cfg["gap_eval_config"]))
    run = make_run_dir(resolve_path(sel_cfg, sel_cfg["output_dir"]).parent / OUTPUT_SUBDIR)
    save_run_info(run, sel_cfg, project_root(sel_cfg))
    log = {"split": FINAL_SPLIT, "selected_path": str(selected_path), "selected_sha256": digest,
           "selection": selection}
    (run / "final_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    print(f"selected.yaml sha256 = {digest}")

    gaps, status = evaluate_split(gap_cfg, FINAL_SPLIT, selected_models(selection, gap_cfg, sel_cfg,
                                                                        sel_cfg["batch_size"]))
    summary = write_outputs(run, gaps, status)
    print(status.groupby(["pattern", "level"])[[c for c in status.columns if c.startswith("pct_")]].mean()
          .round(2).to_string())
    print(summary.round(4).to_string(index=False))
    print(f"run dir: {run}")


if __name__ == "__main__":
    main()
