"""Diagnostics for one trained motion checkpoint (run before retraining or selection).

Run: python -m tatrack.eval.diagnose --config configs/motion/lstm_h75.yaml [--run-suffix _debug]

Three checks, written to ${DATA_ROOT}/<runs_subdir>/<run_id>/diagnose/:
  a) step_error.csv / step_error.png: error per output step (px, steps 1..F) on the validation
     windows with their fixed masks, for the model and for gap-aware CV (w=2) on the same windows.
  b) consistency.json: each validation window gets a gap of k frames right after its history, then
     goes through the training path (normalized windows -> forward) and through the RM1 evaluator
     path (track rows -> find_gaps -> gap_batch -> predict_learned). Positions, masks, reference point,
     sigma_n and predictions must match (atol 1e-4 in normalized units).
  c) real_gaps_summary.csv / real_gaps_kbin.csv: the RM1 gap evaluator on the validation masks for
     the model and CV (w=2), per pattern x level and per gap-length bin.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from tatrack.augment.loss_masks import lstm_inputs, tlstm_inputs  # noqa: E402
from tatrack.baselines.cv import predict_cv_gap  # noqa: E402
from tatrack.data.windows import load_windows, read_sigma_n, windows_path  # noqa: E402
from tatrack.eval.gaps import (DEFAULT_CONFIG, evaluate_split, load_gap_config, per_sequence,  # noqa: E402
                               seed_average, split_tracks, summary)
from tatrack.eval.learned import learned_gap_model, predict_learned  # noqa: E402
from tatrack.baselines import GapModel  # noqa: E402
from tatrack.gaps.extract import GapBatch, build_rows, find_gaps, gap_batch  # noqa: E402
from tatrack.train.train_motion import forward, load_train_config, run_dir_for  # noqa: E402
from tatrack.utils.device import get_device  # noqa: E402

ATOL = 1e-4
CV_W = 2


def window_arrays(cfg: dict[str, Any], limit: int | None) -> dict[str, np.ndarray]:
    """Validation windows (px, relative to their first frame) with fixed masks; optional seeded subset."""
    win = load_windows(windows_path(cfg["data"], "val", cfg["history"]))
    idx = np.arange(len(win["hist"]))
    if limit is not None and limit < len(idx):
        idx = np.sort(np.random.default_rng(cfg["seed"]).permutation(idx)[:limit])
    return {k: v[idx] for k, v in win.items()}


def windows_as_gaps(win: dict[str, np.ndarray]) -> GapBatch:
    """Windows as a GapBatch (absolute px); k is unused by the predictors."""
    origin = win["origin"].astype(np.float64)[:, None, :]
    hist = win["hist"].astype(np.float64) + origin
    H = hist.shape[1]
    h = win["h"].astype(np.float64)
    xyah = np.concatenate([hist, np.ones_like(hist[..., :1]), h[:, :H, None]], axis=-1)
    n = len(hist)
    return GapBatch(seq=win["seq"], track_id=win["track_id"], seg_id=win["seg_id"],
                    t_last=win["start_frame"] + H - 1, k=np.ones(n, dtype=np.int64), hist_xyah=xyah,
                    hist_obs=win["aug_mask"].astype(bool), fut_xy=win["fut"].astype(np.float64) + origin,
                    fut_h=h[:, H:])


@torch.no_grad()
def train_path_predict(model: torch.nn.Module, kind: str, win: dict[str, np.ndarray], sigma: float,
                       device: torch.device, batch_size: int) -> np.ndarray:
    """Training-path predictions [N, F, 2], normalized (relative to the window origin, / sigma_n)."""
    hist = torch.from_numpy(win["hist"]).float() / sigma
    obs = torch.from_numpy(win["aug_mask"].astype(bool))
    out = [forward(model, kind, hist[i].to(device), obs[i].to(device)).cpu()
           for i in torch.arange(len(hist)).split(batch_size)]
    return torch.cat(out).double().numpy()


def step_errors(model, ck, kind: str, win: dict[str, np.ndarray], device, batch_size: int) -> pd.DataFrame:
    """Per-step error (px) of the model and of CV on the validation windows."""
    sigma = ck["sigma_n"]
    fut = win["fut"].astype(np.float64)
    pred = train_path_predict(model, kind, win, sigma, device, batch_size) * sigma
    err_m = np.linalg.norm(pred - fut, axis=-1)
    gb = windows_as_gaps(win)
    err_cv = np.linalg.norm(predict_cv_gap(gb, fut.shape[1], w=CV_W, history_len=ck["history"]) - gb.fut_xy, axis=-1)
    h = win["h"][:, ck["history"]:].astype(np.float64)
    return pd.DataFrame({"step": np.arange(1, fut.shape[1] + 1),
                         "model_mean_px": err_m.mean(0), "model_median_px": np.median(err_m, 0),
                         "cv_mean_px": err_cv.mean(0), "cv_median_px": np.median(err_cv, 0),
                         "model_mean_n": (err_m / h).mean(0), "cv_mean_n": (err_cv / h).mean(0)})


def plot_steps(df: pd.DataFrame, title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(df["step"], df["model_mean_px"], label="model (mean)")
    ax.plot(df["step"], df["model_median_px"], "--", label="model (median)")
    ax.plot(df["step"], df["cv_mean_px"], label=f"CV w={CV_W} (mean)")
    ax.plot(df["step"], df["cv_median_px"], "--", label=f"CV w={CV_W} (median)")
    ax.set(xlabel="output step", ylabel="error (px)", title=title)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def consistency(model, ck, kind: str, win: dict[str, np.ndarray], gap_cfg, k: int, device,
                batch_size: int) -> dict[str, Any]:
    """Training path vs RM1 evaluator path on the same windows with a k-frame gap after the history."""
    H, F, sigma = ck["history"], ck["future"], ck["sigma_n"]
    rows = build_rows(split_tracks(gap_cfg, "val"))
    key = pd.MultiIndex.from_arrays([rows.seq, rows.track_id, rows.seg_id, rows.frame])
    pos = pd.Series(np.arange(len(rows)), index=key)
    starts = pos.reindex(pd.MultiIndex.from_arrays(
        [win["seq"].astype(str), win["track_id"], win["seg_id"], win["start_frame"]])).to_numpy()
    if np.isnan(starts.astype(float)).any():
        raise RuntimeError("some windows are not found in the evaluator's track rows")
    starts = starts.astype(np.int64)
    t_last = starts + H - 1
    # A gap only exists if the frame after it is inside the trajectory.
    ok = t_last + k + 1 <= rows.end[t_last]
    idx = np.flatnonzero(ok)

    eval_batches, kept = [], []
    for i in idx:
        observed = np.ones(len(rows), dtype=bool)
        observed[starts[i]:starts[i] + H] = win["aug_mask"][i]
        observed[t_last[i] + 1:t_last[i] + k + 1] = False
        g = find_gaps(rows, observed, H, F)
        g = g[(g["t_last_row"] == t_last[i]) & (g["status"] == "eligible")]
        if len(g) != 1:
            continue
        eval_batches.append(gap_batch(rows, observed, g, H, F))
        kept.append(i)
    kept = np.array(kept, dtype=np.int64)
    eb = GapBatch(*[np.concatenate([getattr(b, f) for b in eval_batches])
                    for f in GapBatch.__dataclass_fields__])
    sub = {name: arr[kept] for name, arr in win.items()}
    origin = sub["origin"].astype(np.float64)

    # Inputs: absolute history, masks, ground-truth future, reference point.
    hist_abs = sub["hist"].astype(np.float64) + origin[:, None]
    fut_abs = sub["fut"].astype(np.float64) + origin[:, None]
    first = eb.hist_obs.argmax(1)
    eval_origin = eb.hist_xyah[np.arange(len(eb)), first, :2]
    checks = {
        "hist_pos_max_abs_px": float(np.abs(eb.hist_xyah[..., :2] - hist_abs).max()),
        "fut_pos_max_abs_px": float(np.abs(eb.fut_xy - fut_abs).max()),
        "mask_mismatch": int((eb.hist_obs != sub["aug_mask"].astype(bool)).sum()),
        "reference_point_max_abs_px": float(np.abs(eval_origin - origin).max()),
        "first_obs_not_index0": int((first != 0).sum()),
        "last_obs_not_index_H-1": int((~eb.hist_obs[:, -1]).sum()),
        "sigma_ckpt": sigma,
        "sigma_norm_stats": read_sigma_n(gap_cfg["data"], H),
    }
    # Predictions in normalized units relative to the window origin.
    p_train = train_path_predict(model, kind, sub, sigma, device, batch_size)
    p_eval = (predict_learned(eb, F, model=model, ck=ck, device=device, batch_size=batch_size)
              - origin[:, None]) / sigma
    diff = np.abs(p_train - p_eval)
    checks |= {
        "n_windows": int(len(win["hist"])), "n_tested": int(len(kept)), "gap_k": k,
        "pred_max_abs_norm": float(diff.max()), "pred_max_abs_px": float(diff.max() * sigma),
        "pred_identical": bool(diff.max() <= ATOL),
        # Mean error over steps 1..k from both paths (same quantity as ade_px of the evaluator).
        "ade_px_steps_1_k_train_path": float(np.linalg.norm((p_train - sub["fut"] / sigma)[:, :k] * sigma,
                                                            axis=-1).mean()),
        "ade_px_steps_1_k_eval_path": float(np.linalg.norm((p_eval * sigma + origin[:, None])[:, :k] - eb.fut_xy[:, :k],
                                                           axis=-1).mean()),
    }
    checks["sigma_match"] = bool(abs(checks["sigma_ckpt"] - checks["sigma_norm_stats"]) <= 1e-6)
    checks["inputs_match"] = bool(checks["hist_pos_max_abs_px"] <= 1e-2 and checks["fut_pos_max_abs_px"] <= 1e-2
                                  and checks["mask_mismatch"] == 0 and checks["reference_point_max_abs_px"] <= 1e-2)
    return checks


def real_gaps(learned: GapModel, gap_cfg, history: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """RM1 evaluator on the validation masks: model vs CV (w=2), per condition and per k bin."""
    cv = GapModel(f"cv_gap[w={CV_W}]",
                  lambda b, hz: predict_cv_gap(b, hz, w=CV_W, history_len=gap_cfg["models"]["cv_gap"]["history_len"]))
    gaps, _ = evaluate_split(gap_cfg, "val", [learned, cv])
    cond = summary(seed_average(per_sequence(gaps)))
    grouped = gaps.groupby(["model", "k_bin"])
    kbin = grouped[["ade_px", "ade_n", "fde_px"]].agg(["mean", "median"])
    kbin.columns = ["_".join(c) for c in kbin.columns]
    kbin["n"] = grouped.size()
    return cond, kbin.reset_index()


def main() -> None:
    """CLI: diagnostics for one checkpoint."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--config", type=Path, required=True, help="motion config, e.g. configs/motion/lstm_h75.yaml")
    parser.add_argument("--gap-config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--checkpoint", default="best.pt")
    parser.add_argument("--run-suffix", default="", help="e.g. _debug")
    parser.add_argument("--gap-k", type=int, default=10, help="gap length for the consistency test")
    parser.add_argument("--n-consistency", type=int, default=512, help="windows in the consistency test")
    parser.add_argument("--skip-real-gaps", action="store_true", help="skip check c (slowest)")
    parser.add_argument("--batch-size", type=int, default=1024)
    args = parser.parse_args()

    cfg = load_train_config(args.config)
    gap_cfg = load_gap_config(args.gap_config)
    run_dir = run_dir_for(cfg, cfg["run_name"] + args.run_suffix)
    out = run_dir / "diagnose"
    out.mkdir(parents=True, exist_ok=True)
    device = get_device("auto")
    learned, ck = learned_gap_model(cfg["run_name"], run_dir / args.checkpoint, device, args.batch_size)
    model = learned.predict.keywords["model"]
    kind = cfg["model"]["type"]
    print(f"checkpoint: {run_dir / args.checkpoint} (H={ck['history']}, sigma_n={ck['sigma_n']:.3f}, device={device})")

    win = window_arrays(cfg, None)
    steps = step_errors(model, ck, kind, win, device, args.batch_size)
    steps.to_csv(out / "step_error.csv", index=False)
    plot_steps(steps, f"{cfg['run_name']}: validation windows, error per step", out / "step_error.png")
    print("\n[a] error per step on validation windows (px)")
    print(steps.iloc[[0, 1, 2, 4, 9, 24, 49, 74]].round(3).to_string(index=False))
    print(f"mean over 75 steps: model {steps['model_mean_px'].mean():.3f} px, CV {steps['cv_mean_px'].mean():.3f} px")

    chk = consistency(model, ck, kind, window_arrays(cfg, args.n_consistency), gap_cfg, args.gap_k, device,
                      args.batch_size)
    (out / "consistency.json").write_text(json.dumps(chk, indent=2))
    print("\n[b] training path vs RM1 evaluator path")
    for name, val in chk.items():
        print(f"  {name}: {val}")
    verdict = chk["pred_identical"] and chk["inputs_match"] and chk["sigma_match"]
    print(f"  => {'PASS' if verdict else 'FAIL'}")

    if not args.skip_real_gaps:
        cond, kbin = real_gaps(learned, gap_cfg, ck["history"])
        cond.to_csv(out / "real_gaps_summary.csv", index=False)
        kbin.to_csv(out / "real_gaps_kbin.csv", index=False)
        print("\n[c] RM1 evaluator, validation masks (mean over sequences of per-sequence medians)")
        print(cond.pivot_table(index=["pattern", "level"], columns="model", values=["ade_px", "ade_n"]).round(4)
              .to_string())
        print("\nper k bin (all gaps pooled)")
        print(kbin.round(4).to_string(index=False))
    print(f"\noutput: {out}")


if __name__ == "__main__":
    main()
