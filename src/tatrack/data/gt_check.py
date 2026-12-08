"""GT trajectory check: |Δ²| of the box center per frame step, and runs of near-zero second differences.

Run: python -m tatrack.data.gt_check --split val [--config configs/gt_check.yaml]
Δ²x_t = x_{t+1} − 2 x_t + x_{t−1} over consecutive frames of one trajectory (seq, track_id, seg_id).
Outputs (in <output_dir>/<split>/<timestamp>/):
  summary.csv        per axis: steps, flagged steps (|Δ²| < threshold), %, runs, run-length quantiles
  run_lengths.csv    per axis and run-length bin: number of runs, flagged steps in them, % of flagged steps
  per_sequence.csv   per sequence and axis: steps and % flagged
  example_<i>.png    trajectories with flagged steps shaded
  config.yaml, runinfo.json
Numbers only; no interpretation.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from tatrack.data.detrac_xml import load_split
from tatrack.utils.config import Config, apply_overrides, load_config, project_root, resolve_path
from tatrack.utils.runinfo import make_run_dir, save_run_info
from tatrack.viz.style import plt, save

DEFAULT_CONFIG = Path("configs/gt_check.yaml")
KEYS = ["seq", "track_id", "seg_id"]


def second_differences(tracks: pd.DataFrame) -> pd.DataFrame:
    """One row per interior step t of every trajectory: d2x, d2y, d2norm (frames must be consecutive)."""
    t = tracks.sort_values([*KEYS, "frame"], kind="stable").reset_index(drop=True)
    same = np.ones(len(t), dtype=bool)
    for k in KEYS:
        v = t[k].to_numpy()
        same[1:-1] &= (v[:-2] == v[1:-1]) & (v[1:-1] == v[2:])
    f = t["frame"].to_numpy()
    same[1:-1] &= (f[1:-1] - f[:-2] == 1) & (f[2:] - f[1:-1] == 1)
    same[[0, -1]] = False
    idx = np.flatnonzero(same)
    out = t.loc[idx, [*KEYS, "frame"]].reset_index(drop=True)
    for ax, col in (("x", "cx"), ("y", "cy")):
        v = t[col].to_numpy(np.float64)
        out[f"d2{ax}"] = v[idx + 1] - 2 * v[idx] + v[idx - 1]
    out["d2norm"] = np.hypot(out["d2x"], out["d2y"])
    return out


def run_lengths(d2: pd.DataFrame, flag: np.ndarray) -> np.ndarray:
    """Lengths of maximal runs of consecutive flagged steps inside one trajectory."""
    traj = d2[KEYS].astype(str).agg("|".join, axis=1).to_numpy()
    frame = d2["frame"].to_numpy()
    starts = flag & ~(np.r_[False, flag[:-1]] & np.r_[False, traj[1:] == traj[:-1]] & np.r_[False, np.diff(frame) == 1])
    run_id = np.cumsum(starts)[flag]
    return np.bincount(run_id)[1:] if len(run_id) else np.zeros(0, dtype=int)


def summarize(d2: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    thr = cfg["threshold_px"]
    summary, bins, per_seq = [], [], []
    for ax in cfg["axes"]:
        flag = np.abs(d2[f"d2{ax}"].to_numpy()) < thr
        runs = run_lengths(d2, flag)
        q = np.percentile(runs, [50, 90, 99]) if len(runs) else [np.nan] * 3
        summary.append({"axis": ax, "threshold_px": thr, "n_steps": len(d2), "n_flagged": int(flag.sum()),
                        "pct_flagged": 100.0 * flag.mean(), "n_runs": len(runs), "run_median": q[0],
                        "run_p90": q[1], "run_p99": q[2], "run_max": int(runs.max()) if len(runs) else 0,
                        "n_trajectories": int(d2[KEYS].drop_duplicates().shape[0])})
        for label, (lo, hi) in cfg["run_bins"].items():
            sel = (runs >= lo) & (runs <= (hi if hi is not None else np.inf))
            bins.append({"axis": ax, "run_bin": label, "n_runs": int(sel.sum()), "flagged_steps": int(runs[sel].sum()),
                         "pct_of_flagged": 100.0 * runs[sel].sum() / max(int(flag.sum()), 1)})
        g = pd.DataFrame({"seq": d2["seq"], "flag": flag}).groupby("seq")["flag"]
        per_seq.append(pd.DataFrame({"axis": ax, "n_steps": g.size(), "pct_flagged": 100.0 * g.mean()}).reset_index())
    return pd.DataFrame(summary), pd.DataFrame(bins), pd.concat(per_seq, ignore_index=True)


def pick_examples(d2: pd.DataFrame, tracks: pd.DataFrame, cfg: Config) -> list[tuple]:
    """Longest x-run trajectory first, then seeded random trajectories of length >= min_length."""
    flag = np.abs(d2["d2x"].to_numpy()) < cfg["threshold_px"]
    best, best_len = None, -1
    for key, g in d2.assign(flag=flag).groupby(KEYS, sort=True):
        r = run_lengths(g.reset_index(drop=True), g["flag"].to_numpy())
        if len(r) and r.max() > best_len:
            best, best_len = key, int(r.max())
    lengths = tracks.groupby(KEYS).size()
    pool = [k for k in lengths[lengths >= cfg["examples"]["min_length"]].index if k != best]
    rng = np.random.default_rng(cfg["seed"])
    extra = [pool[i] for i in rng.choice(len(pool), size=cfg["examples"]["n"] - 1, replace=False)]
    return [best, *extra]


def plot_example(tracks: pd.DataFrame, d2: pd.DataFrame, key: tuple, cfg: Config, path: Path) -> None:
    sel = lambda df: df[(df["seq"] == key[0]) & (df["track_id"] == key[1]) & (df["seg_id"] == key[2])]  # noqa: E731
    t = sel(tracks).sort_values("frame").head(cfg["examples"]["max_frames"])
    d = sel(d2)
    d = d[d["frame"].isin(t["frame"])]
    thr = cfg["threshold_px"]
    fig, axes = plt.subplots(3, 1, figsize=(9, 6.5), sharex=True)
    axes[0].plot(t["frame"], t["cx"], label="cx")
    axes[0].plot(t["frame"], t["cy"], label="cy")
    axes[0].set_ylabel("posisi (px)")
    axes[0].legend()
    for ax, comp in zip(axes[1:], ("x", "y")):
        ax.plot(d["frame"], d[f"d2{comp}"], lw=1)
        flagged = d.loc[np.abs(d[f"d2{comp}"]) < thr, "frame"]
        ax.scatter(flagged, np.zeros(len(flagged)), s=4, color="#e5484d", label=f"|Δ²{comp}| < {thr} px")
        ax.set_ylabel(f"Δ²{comp} (px)")
        ax.legend(loc="upper right")
    axes[-1].set_xlabel("frame")
    axes[0].set_title(f"GT {key[0]} track {key[1]} seg {key[2]} (frame {int(t['frame'].min())}–"
                      f"{int(t['frame'].max())})", loc="left")
    save(fig, path)


def main() -> None:
    """CLI: second-difference check of GT trajectories."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--split", default="val", choices=["train", "val"])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides")
    args = parser.parse_args()
    cfg = apply_overrides(load_config(args.config), args.set)
    data = load_config(resolve_path(cfg, cfg["data_config"]))
    tracks = load_split(data, args.split)
    d2 = second_differences(tracks)
    summary, bins, per_seq = summarize(d2, cfg)
    out = make_run_dir(resolve_path(cfg, cfg["output_dir"]) / args.split)
    save_run_info(out, cfg, project_root(cfg))
    summary.to_csv(out / "summary.csv", index=False)
    bins.to_csv(out / "run_lengths.csv", index=False)
    per_seq.to_csv(out / "per_sequence.csv", index=False)
    for i, key in enumerate(pick_examples(d2, tracks, cfg), 1):
        plot_example(tracks, d2, key, cfg, out / f"example_{i}.png")
    print(summary.round(3).to_string(index=False))
    print(bins.round(2).to_string(index=False))
    print(f"written: {out}")


if __name__ == "__main__":
    main()
