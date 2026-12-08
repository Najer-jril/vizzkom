"""RM1 slide assets from the validation selection (R4).

Run: python -m tatrack.viz.rm1_assets [--config configs/rm1_assets.yaml]
Outputs (in <output_dir>/<select stamp>/), every figure titled with the status label:
  1. table_conditions.csv / .png   ADE_n and FDE_n per selected model x pattern x level
  2. ade_by_k.csv / .png           ADE_n per k bin (1–2, 3–9, 10–25, >25) per selected model,
                                   same aggregation as the selection metric (D-80) inside each bin
  3. step_error.csv / .png         error per output step 1..75 on the validation windows, LSTM (and T-LSTM)
                                   vs CV w=2, from tatrack.eval.diagnose; skipped with a message when missing
  4. coverage_by_h.csv / .png      % of gaps with history >= H (D-81)
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from tatrack.eval.select import selection_table
from tatrack.utils.config import Config, apply_overrides, data_root, load_config, project_root, resolve_path
from tatrack.utils.runinfo import save_run_info
from tatrack.viz.style import plt, save

DEFAULT_CONFIG = Path("configs/rm1_assets.yaml")
FAMILIES = ("cv_gap", "kf_gap", "lstm", "tlstm")
PATTERN_ORDER = ("uniform", "bernoulli", "ge")
LEVEL_ORDER = ("light", "medium", "heavy")
COLORS = {"cv_gap": "#257de0", "kf_gap": "#00b894", "lstm": "#f47230", "tlstm": "#8e4ec6"}


def load_assets_config(path: Path, overrides: list[str] | None = None) -> Config:
    cfg = apply_overrides(load_config(path), overrides or [])
    cfg["data"] = load_config(resolve_path(cfg, cfg["data_config"]))
    return cfg


def selected_models(cfg: Config) -> dict[str, str]:
    """family -> candidate name of the selection the assets describe (refuses a mismatching run)."""
    sel = yaml.safe_load(resolve_path(cfg, cfg["selected_path"]).read_text(encoding="utf-8"))
    stamp = Path(cfg["select_dir"]).name
    if Path(sel["run_dir"]).name != stamp or sel.get("debug", True):
        raise ValueError(f"selected.yaml is from {sel['run_dir']} (debug={sel.get('debug')}), not {stamp}")
    return {f: sel["selected"][f]["candidate"] for f in FAMILIES}


def title(ax, text: str, cfg: Config) -> None:
    ax.set_title(f"{text}\n{cfg['status_label']}", loc="left")


def model_label(family: str, candidate: str, cfg: Config) -> str:
    return f"{cfg['model_labels'][family]} ({candidate})"


def conditions_table(select_dir: Path, models: dict[str, str]) -> pd.DataFrame:
    """Asset 1: per selected model x pattern x level."""
    pc = pd.read_csv(select_dir / "per_condition.csv")
    fam = {c: f for f, c in models.items()}
    out = pc[pc["model"].isin(fam)].assign(family=lambda d: d["model"].map(fam))
    out["pattern"] = pd.Categorical(out["pattern"], PATTERN_ORDER, ordered=True)
    out["level"] = pd.Categorical(out["level"], LEVEL_ORDER, ordered=True)
    out["family"] = pd.Categorical(out["family"], FAMILIES, ordered=True)
    return out.sort_values(["family", "pattern", "level"])[["family", "model", "pattern", "level", "ade_n", "fde_n"]]


def plot_conditions(table: pd.DataFrame, cfg: Config, path: Path) -> None:
    wide = table.pivot_table(index=["pattern", "level"], columns="family", values=["ade_n", "fde_n"], observed=True)
    cols = [(m, f) for m in ("ade_n", "fde_n") for f in FAMILIES if (m, f) in wide.columns]
    cells = [[f"{wide.loc[i, c]:.4f}" for c in cols] for i in wide.index]
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.axis("off")
    tab = ax.table(cellText=cells, rowLabels=[f"{p} · {lv}" for p, lv in wide.index],
                   colLabels=[f"{m.upper().replace('_N', '_n')}\n{cfg['model_labels'][f]}" for m, f in cols],
                   loc="center", cellLoc="center")
    tab.auto_set_font_size(False)
    tab.set_fontsize(8)
    tab.scale(1, 1.35)
    for (row, _), cell in tab.get_celld().items():
        if row == 0:
            cell.set_height(cell.get_height() * 1.9)
    title(ax, "ADE_n / FDE_n per pola × tingkat (model terpilih)", cfg)
    save(fig, path)


def ade_by_k(select_dir: Path, models: dict[str, str], bins: dict[str, list[int]]) -> pd.DataFrame:
    """Asset 2: selection aggregation (D-80) restricted to each k bin."""
    gaps = pd.read_parquet(select_dir / "gaps.parquet", columns=None)
    fam = {c: f for f, c in models.items()}
    gaps = gaps[gaps["model"].isin(fam)]
    rows = []
    for label, (lo, hi) in bins.items():
        sub = gaps[(gaps["k"] >= lo) & (gaps["k"] <= hi)]
        overall, _ = selection_table(sub, "ade_n", "fde_n")
        for model, r in overall.iterrows():
            rows.append({"k_bin": label, "family": fam[model], "model": model, "ade_n": r["sel_ade_n"],
                         "fde_n": r["sel_fde_n"], "n_conditions": int(r["n_conditions"]),
                         "n_gaps": int((sub["model"] == model).sum())})
    return pd.DataFrame(rows)


def plot_ade_by_k(df: pd.DataFrame, models: dict[str, str], cfg: Config, path: Path) -> None:
    bins = list(cfg["k_bins"])
    x = np.arange(len(bins))
    width = 0.8 / len(FAMILIES)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for i, f in enumerate(FAMILIES):
        vals = df[df["family"] == f].set_index("k_bin").reindex(bins)["ade_n"].to_numpy()
        ax.bar(x + (i - (len(FAMILIES) - 1) / 2) * width, vals, width, color=COLORS[f],
               label=model_label(f, models[f], cfg))
    ax.set_yscale("log")
    ax.set_xticks(x, [f"k {b}" if b.startswith(">") else f"k = {b}" for b in bins])
    ax.set_ylabel("ADE_n (log)")
    ax.legend(ncol=2)
    title(ax, "ADE_n per panjang celah k", cfg)
    save(fig, path)


def step_error(cfg: Config, models: dict[str, str]) -> tuple[pd.DataFrame | None, list[str]]:
    """Asset 3 from the diagnose outputs of the selected learned models; missing paths are returned."""
    frames, missing = [], []
    for f in ("lstm", "tlstm"):
        path = data_root(cfg["data"]) / cfg["step_error"].format(run=models[f])
        if not path.exists():
            missing.append(str(path))
            continue
        frames.append(pd.read_csv(path).assign(family=f, model=models[f]))
    return (pd.concat(frames, ignore_index=True) if frames else None), missing


def plot_step_error(df: pd.DataFrame, models: dict[str, str], cfg: Config, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for f, g in df.groupby("family", sort=False):
        ax.plot(g["step"], g["model_mean_px"], color=COLORS[f], label=model_label(f, models[f], cfg))
    cv = df[df["family"] == df["family"].iloc[0]]
    ax.plot(cv["step"], cv["cv_mean_px"], color=COLORS["cv_gap"], label="CV sadar celah (w = 2), jendela yang sama")
    ax.set(xlabel="langkah prediksi (frame)", ylabel="galat rata-rata (px)", xlim=(1, int(df["step"].max())))
    ax.legend()
    title(ax, "Galat per langkah pada jendela validasi", cfg)
    save(fig, path)


def coverage(select_dir: Path) -> pd.DataFrame:
    """Asset 4: coverage per H from candidates.csv."""
    c = pd.read_csv(select_dir / "candidates.csv")
    return c.groupby("history", as_index=False)["coverage_pct"].first()


def plot_coverage(df: pd.DataFrame, cfg: Config, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    bars = ax.bar([f"H = {h}" for h in df["history"]], df["coverage_pct"], color="#257de0", width=0.55)
    ax.bar_label(bars, labels=[f"{v:.1f}%" for v in df["coverage_pct"]], padding=3)
    ax.set(ylabel="% celah dengan riwayat ≥ H", ylim=(0, 100))
    title(ax, "Cakupan celah per panjang riwayat H", cfg)
    save(fig, path)


def run(cfg: Config) -> tuple[Path, list[str]]:
    select_dir = resolve_path(cfg, cfg["select_dir"])
    models = selected_models(cfg)
    out = resolve_path(cfg, cfg["output_dir"]) / select_dir.name
    save_run_info(out, cfg, project_root(cfg))
    t1 = conditions_table(select_dir, models)
    t1.to_csv(out / "table_conditions.csv", index=False)
    plot_conditions(t1, cfg, out / "table_conditions.png")
    t2 = ade_by_k(select_dir, models, cfg["k_bins"])
    t2.to_csv(out / "ade_by_k.csv", index=False)
    plot_ade_by_k(t2, models, cfg, out / "ade_by_k.png")
    t3, missing = step_error(cfg, models)
    if t3 is not None:
        t3.to_csv(out / "step_error.csv", index=False)
        plot_step_error(t3, models, cfg, out / "step_error.png")
    t4 = coverage(select_dir)
    t4.to_csv(out / "coverage_by_h.csv", index=False)
    plot_coverage(t4, cfg, out / "coverage_by_h.png")
    return out, missing


def main() -> None:
    """CLI: RM1 slide assets from the validation selection."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides")
    args = parser.parse_args()
    out, missing = run(load_assets_config(args.config, args.set))
    for m in missing:
        print(f"step error skipped, missing: {m}")
    print(f"written: {out}")


if __name__ == "__main__":
    main()
