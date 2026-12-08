"""RM2 metrics on validation for one tracker run (subbab 3.5.2).

Run: python -m tatrack.eval.rm2 --run runs/track/<stamp>_<motion>_<mask>
Outputs (in <run>/rm2_eval/):
  per_sequence.csv   per sequence: detector group, Ĉ, C, ΔC, E (%), counts triggered by filled positions
                     (and how many of those on tracks never reconnected, TD-005), IDF1, IDSW, Frag, MOTA
  groups.csv         per detector group (unseen, seen; D-91): TrackEval-combined IDF1/IDSW/Frag/MOTA,
                     summed counts, pooled and mean E (%)
  counted.parquet    every counted ID with its crossing segment, by_filled and reconnected
  config.yaml, runinfo.json
IDF1/IDSW/Frag use received frames only; GT and tracker boxes whose center lies in an ignored region are
removed first. The counting reference C comes from the complete GT without mask.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tatrack.count.counting import CountLine, count_crossings, count_summary, gt_positions, tracker_positions
from tatrack.count.lines import DEFAULT_CONFIG, load_lines, load_rm2_config
from tatrack.data.detrac_xml import flag_ignored, ignored_path, load_split
from tatrack.det.groups import SEEN, UNSEEN, detector_group, require_included
from tatrack.eval.mot import combine, flatten, sequence_raw
from tatrack.sim.build_masks import load_mask_config
from tatrack.sim.verify_masks import load_split_masks
from tatrack.track.motion import SENSITIVITY_MOTIONS
from tatrack.track.run import MOT_COLUMNS, received_mask
from tatrack.utils.config import Config, project_root, resolve_path
from tatrack.utils.runinfo import save_run_info


def read_mot(path: Path) -> pd.DataFrame:
    """MOTChallenge txt written by tatrack.track.run."""
    df = pd.read_csv(path, header=None, usecols=range(7), names=MOT_COLUMNS)
    return df.astype({"frame": int, "id": int})


def gt_boxes(tracks: pd.DataFrame, drop_ignored: bool) -> pd.DataFrame:
    """GT of one sequence as (frame, id, left, top, w, h)."""
    t = tracks[~tracks["in_ignored"]] if drop_ignored else tracks
    return pd.DataFrame({"frame": t["frame"], "id": t["track_id"], "left": t["cx"] - t["w"] / 2,
                         "top": t["cy"] - t["h"] / 2, "w": t["w"], "h": t["h"]})


def drop_tracker_ignored(mot: pd.DataFrame, ignored: pd.DataFrame, seq: str) -> pd.DataFrame:
    """Tracker rows whose box center lies outside every ignored region (same rule as GT, D-08)."""
    centers = pd.DataFrame({"seq": seq, "cx": mot["left"] + mot["w"] / 2, "cy": mot["top"] + mot["h"] / 2})
    return mot[~flag_ignored(centers, ignored)]


def evaluate_sequence(tracks: pd.DataFrame, ignored: pd.DataFrame, line_y: float, mot: pd.DataFrame,
                      fills: pd.DataFrame, received: np.ndarray, seq: str, cfg: Config,
                      ) -> tuple[dict[str, Any], pd.DataFrame, dict[str, dict]]:
    """(metrics row, counted IDs, raw TrackEval results) for one sequence."""
    line = CountLine.from_ignored(line_y, ignored)
    tracks = tracks[tracks["frame"] <= len(received)]
    c_ref = len(count_crossings(gt_positions(tracks), line))
    counted = count_crossings(tracker_positions(mot, fills), line)
    frames = np.flatnonzero(received) + 1
    drop = cfg["mot"]["drop_ignored"]
    tr = drop_tracker_ignored(mot, ignored, seq) if drop else mot
    raw = sequence_raw(gt_boxes(tracks, drop), tr, frames, cfg["mot"]["iou_threshold"])
    row = {"seq": seq, "line_y": line_y, **count_summary(counted, c_ref), **flatten(raw),
           "n_frames": len(received), "n_received": int(received.sum())}
    return row, counted.assign(seq=seq), raw


def group_rows(rows: pd.DataFrame, raws: dict[str, dict], cfg: Config) -> pd.DataFrame:
    """Per detector group: TrackEval-combined tracking metrics plus summed counts."""
    out = []
    for group in (UNSEEN, SEEN):
        sub = rows[rows["detector_group"] == group]
        if sub.empty:
            continue
        comb = flatten(combine([raws[s] for s in sub["seq"]], cfg["mot"]["iou_threshold"]))
        c_hat, c = int(sub["C_hat"].sum()), int(sub["C"].sum())
        out.append({"detector_group": group, "n_seq": len(sub), "seqs": " ".join(sub["seq"]), **comb,
                    "C_hat": c_hat, "C": c, "dC": c_hat - c, "E_pct_pooled": 100.0 * abs(c_hat - c) / c if c else np.nan,
                    "E_pct_mean": float(sub["E_pct"].mean()), "n_by_filled": int(sub["n_by_filled"].sum()),
                    "n_by_filled_not_reconnected": int(sub["n_by_filled_not_reconnected"].sum())})
    return pd.DataFrame(out)


def evaluate_run(cfg: Config, run_dir: Path) -> Path:
    """Evaluate every sequence of a tracker run; write <run>/rm2_eval/."""
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    motion, mask_key = summary["motion"], summary["mask"]
    lines = load_lines(cfg, "val")
    tracks = load_split(cfg["data"], "val")
    ignored = pd.read_parquet(ignored_path(cfg["data"], "val"))
    _, masks = load_split_masks(load_mask_config(resolve_path(cfg, cfg["mask_config"])), "val")
    rows, counted, raws = [], [], {}
    for seq in summary["sequences"]:
        require_included(cfg["det"], seq)
        mot = read_mot(run_dir / f"{seq}.txt")
        fills = pd.read_parquet(run_dir / f"{seq}_fills.parquet")
        row, cnt, raw = evaluate_sequence(tracks[tracks["seq"] == seq], ignored[ignored["seq"] == seq],
                                          float(lines[seq]["y"]), mot, fills, received_mask(masks, seq, mask_key),
                                          seq, cfg)
        if row["C"] != lines[seq]["C"]:
            raise ValueError(f"{seq}: C = {row['C']} but count_lines.yaml says {lines[seq]['C']}; regenerate the lines")
        rows.append({"motion": motion, "mask": mask_key, "detector_group": detector_group(cfg["det"], seq), **row})
        counted.append(cnt)
        raws[seq] = raw
    per_seq = pd.DataFrame(rows)
    groups = group_rows(per_seq, raws, cfg).assign(motion=motion, mask=mask_key,
                                                   sensitivity=motion in SENSITIVITY_MOTIONS)
    out = run_dir / "rm2_eval"
    save_run_info(out, {**cfg, "run": str(run_dir)}, project_root(cfg))
    per_seq.to_csv(out / "per_sequence.csv", index=False)
    groups.to_csv(out / "groups.csv", index=False)
    pd.concat(counted, ignore_index=True).to_parquet(out / "counted.parquet", index=False)
    return out


def main() -> None:
    """CLI: counting and tracking metrics for one validation tracker run."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--run", type=Path, required=True, help="runs/track/<stamp>_<motion>_<mask>")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    out = evaluate_run(load_rm2_config(args.config), args.run)
    cols = ["detector_group", "n_seq", "IDF1", "IDSW", "Frag", "C_hat", "C", "dC", "E_pct_pooled",
            "n_by_filled", "n_by_filled_not_reconnected"]
    print(pd.read_csv(out / "groups.csv")[cols].to_string(index=False))
    print(f"written: {out}")


if __name__ == "__main__":
    main()
