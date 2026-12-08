"""Run the RM2 tracker on cached detections under one frame-loss mask.

Run: python -m tatrack.track.run --split val --seqs MVI_39781 --mask ge_heavy_s0 --motion kf
Outputs (in <output_dir>/<timestamp>_<motion>_<mask>/):
  <seq>.txt             MOTChallenge rows for RECEIVED frames only: frame,id,left,top,w,h,conf,-1,-1,-1
  <seq>_fills.parquet   filled positions per track per skipped frame (FILL_COLUMNS), for the counting
                        line and the demo
  summary.json          per sequence: frames, received, updates, rows, ids, fills, detector group,
                        motion stats (model vs KF fallback for learned predictors)
  config.yaml, runinfo.json
Frames are XML frames 1..N with N = mask length (D-96). A frame with mask 0 never reaches the tracker.
Only val is accepted; test is tracked only by the locked final evaluation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tatrack.data.detrac_xml import split_sequences
from tatrack.det.cache import load_det_config, load_detections
from tatrack.det.groups import detector_group, require_included, rm2_sequences
from tatrack.sim.build_masks import load_mask_config
from tatrack.sim.verify_masks import load_split_masks
from tatrack.track.detections import Detections, split_by_frame
from tatrack.track.motion import build_motion, motion_names
from tatrack.track.tracker import FILL_COLUMNS, GapByteTracker, GapSTrack, bytetrack_args
from tatrack.utils.config import Config, apply_overrides, load_config, project_root, resolve_path
from tatrack.utils.runinfo import make_run_dir, save_run_info
from tatrack.utils.seed import set_seed

DEFAULT_CONFIG = Path("configs/track.yaml")
MOT_COLUMNS = ["frame", "id", "left", "top", "w", "h", "conf"]
NO_MASK = "none"


def load_track_config(path: Path, overrides: list[str] | None = None) -> Config:
    """Tracker config with detector, mask and gap-eval configs attached."""
    cfg = apply_overrides(load_config(path), overrides or [])
    cfg["det"] = load_det_config(resolve_path(cfg, cfg["detector_config"]))
    cfg["masks"] = load_mask_config(resolve_path(cfg, cfg["mask_config"]))
    cfg["gap_eval"] = load_config(resolve_path(cfg, cfg["gap_eval_config"]))
    return cfg


def make_tracker(cfg: Config, motion: str) -> GapByteTracker:
    """Fresh tracker (track ids start at 1) for one sequence."""
    model, q = build_motion(motion, resolve_path(cfg, cfg["selected_path"]),
                           cfg["gap_eval"]["models"]["cv_gap"]["history_len"], cfg.get("sensitivity"))
    GapSTrack.history_maxlen = int(cfg["history_maxlen"])
    return GapByteTracker(bytetrack_args(cfg["bytetrack"], cfg["max_lost_frames"]), model, q, cfg["max_lost_frames"])


def run_sequence(tracker: GapByteTracker, dets: dict[int, Detections],
                 received: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Track frames 1..len(received); update only where received. Returns (MOT rows, filled positions)."""
    rows = []
    for frame in np.flatnonzero(received) + 1:
        out = tracker.update(dets.get(int(frame), Detections.empty()), int(frame))
        for x1, y1, x2, y2, tid, score, *_ in out:
            rows.append((int(frame), int(tid), x1, y1, x2 - x1, y2 - y1, score))
    return pd.DataFrame(rows, columns=MOT_COLUMNS), pd.DataFrame(tracker.fills, columns=FILL_COLUMNS)


def write_mot(mot: pd.DataFrame, path: Path) -> None:
    """MOTChallenge text: frame,id,left,top,w,h,conf,-1,-1,-1."""
    with path.open("w", encoding="utf-8") as f:
        for r in mot.itertuples(index=False):
            f.write(f"{r.frame},{r.id},{r.left:.2f},{r.top:.2f},{r.w:.2f},{r.h:.2f},{r.conf:.4f},-1,-1,-1\n")


def received_mask(masks: dict[str, dict[str, np.ndarray]], seq: str, key: str) -> np.ndarray:
    """Mask over XML frames 1..N (N = mask length, D-96); 'none' = every frame received."""
    seq_masks = masks[seq]
    n = len(next(iter(seq_masks.values())))
    return np.ones(n, dtype=bool) if key == NO_MASK else seq_masks[key].astype(bool)


def track_sequence(cfg: Config, seq: str, mask_key: str, motion: str,
                   masks: dict[str, dict[str, np.ndarray]]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Track one validation sequence. Returns (MOT rows, fills, summary entry)."""
    require_included(cfg["det"], seq)
    received = received_mask(masks, seq, mask_key)
    dets = split_by_frame(load_detections(cfg["det"], "val", seq))
    tracker = make_tracker(cfg, motion)
    mot, fills = run_sequence(tracker, dets, received)
    return mot, fills, {"n_frames": len(received), "n_received": int(received.sum()),
                        "n_rows": len(mot), "n_ids": int(mot["id"].nunique()), "n_fills": len(fills),
                        "detector_group": detector_group(cfg["det"], seq), "motion_stats": tracker.motion.stats()}


def run(cfg: Config, seqs: list[str] | None, mask_key: str, motion: str) -> Path:
    """Track every requested validation sequence and write the outputs."""
    if motion not in motion_names(cfg.get("sensitivity")):
        raise ValueError(f"motion must be one of {motion_names(cfg.get('sensitivity'))}")
    set_seed(cfg["seed"])
    known = split_sequences(cfg["det"]["data"], "val")
    seqs = seqs or rm2_sequences(cfg["det"], known)
    unknown = sorted(set(seqs) - set(known))
    if unknown:
        raise ValueError(f"Not in the val split: {unknown}")
    make_tracker(cfg, motion)  # fail early (e.g. missing selected.yaml) before writing anything
    _, masks = load_split_masks(cfg["masks"], "val")
    run_dir = make_run_dir(resolve_path(cfg, cfg["output_dir"]), f"{motion}_{mask_key}")
    save_run_info(run_dir, {**cfg, "motion": motion, "mask": mask_key}, project_root(cfg))
    summary = {"split": "val", "motion": motion, "mask": mask_key,
               "sensitivity": motion in (cfg.get("sensitivity") or {}), "sequences": {}}
    for seq in seqs:
        mot, fills, entry = track_sequence(cfg, seq, mask_key, motion, masks)
        write_mot(mot, run_dir / f"{seq}.txt")
        fills.to_parquet(run_dir / f"{seq}_fills.parquet", index=False)
        summary["sequences"][seq] = entry
        print(f"{seq} [{entry['detector_group']}]: {entry['n_received']}/{entry['n_frames']} frames, "
              f"{entry['n_ids']} ids, {entry['n_fills']} filled positions")
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return run_dir


def main() -> None:
    """CLI: run the RM2 tracker on validation sequences under one mask condition."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--split", default="val", choices=["val"], help="test only via the locked final evaluation")
    parser.add_argument("--seqs", nargs="*", default=None)
    parser.add_argument("--mask", required=True, help="mask key, e.g. ge_heavy_s0, or 'none'")
    parser.add_argument("--motion", default=None, help="default|kf|cv|lstm|tlstm or a `sensitivity` key")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides")
    args = parser.parse_args()
    cfg = load_track_config(args.config, args.set)
    out = run(cfg, args.seqs, args.mask, args.motion or cfg["motion"])
    print(f"run dir: {out}")


if __name__ == "__main__":
    main()
