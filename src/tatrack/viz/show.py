"""Show results inline in a notebook, or list them in a terminal.

Notebook (runs inside the kernel, so images render in the cell output):
    %run src/tatrack/viz/show.py --config configs/motion/lstm_h75.yaml
    %run src/tatrack/viz/show.py --dir runs/masks_verify
Terminal:
    python -m tatrack.viz.show --config configs/motion/lstm_h75.yaml
--config: training run of that motion config (learning curve is drawn from log.csv first).
--dir: every PNG and CSV under a folder.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):  # executed as a file via %run: make `tatrack` importable without a restart
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd  # noqa: E402

CSV_ROWS = 20


def _ipython():
    """IPython display functions, or None outside a notebook kernel."""
    try:
        from IPython import get_ipython
        from IPython.display import Image, Markdown, display
    except ImportError:
        return None
    return (Image, Markdown, display) if get_ipython() is not None else None


def show_heading(text: str) -> None:
    ip = _ipython()
    if ip:
        ip[2](ip[1](f"### {text}"))
    else:
        print(f"\n== {text} ==")


def show_table(path: Path) -> None:
    """First rows of a CSV."""
    df = pd.read_csv(path)
    print(f"{path} ({len(df)} rows)")
    ip = _ipython()
    if ip:
        ip[2](df.head(CSV_ROWS))
    else:
        print(df.head(CSV_ROWS).to_string(index=False))


def show_image(path: Path) -> None:
    """Render a PNG in the notebook, or print its path."""
    print(path)
    ip = _ipython()
    if ip:
        ip[2](ip[0](filename=str(path)))


def show_dir(folder: Path) -> None:
    """Every CSV and PNG under `folder`."""
    if not folder.exists():
        print(f"{folder} does not exist")
        return
    for p in sorted(folder.rglob("*.csv")):
        show_table(p)
    for p in sorted(folder.rglob("*.png")):
        show_image(p)


def show_training_run(config: Path, run_id: str | None) -> None:
    """Learning curve + log of the run that belongs to a motion config."""
    from tatrack.train.train_motion import load_train_config, run_dir_for
    from tatrack.viz.train_plots import plot_learning_curve
    cfg = load_train_config(config)
    run = run_dir_for(cfg, run_id or cfg["run_name"])
    show_heading(f"{cfg['run_name']}  ({run})")
    if not (run / "log.csv").exists():
        print("no log.csv yet")
        return
    plot_learning_curve(pd.read_csv(run / "log.csv"), cfg["run_name"], run / "learning_curve.png")
    show_dir(run)


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--config", type=Path, help="motion config; shows its training run")
    group.add_argument("--dir", type=Path, help="folder with PNG/CSV outputs")
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args()
    if args.config:
        show_training_run(args.config, args.run_id)
    else:
        show_heading(str(args.dir))
        show_dir(args.dir)


if __name__ == "__main__":
    main()
