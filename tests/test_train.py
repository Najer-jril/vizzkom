"""Fase E: training loop, checkpoints, exact resume, refusal to overwrite."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from tatrack.data.windows import build_windows, norm_stats_path, save_windows, windows_path
from tatrack.augment.loss_masks import fixed_masks
from tatrack.train.train_motion import fit, load_train_config, run_dir_for

ROOT = Path(__file__).resolve().parents[1]
H = 25


def _tracks(seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    parts = []
    for tid in range(6):
        f = np.arange(1, 131)
        v = rng.normal(0, 2, 2)
        parts.append(pd.DataFrame({"seq": "S", "track_id": tid, "seg_id": 0, "frame": f, "cx": 400 + v[0] * f,
                                   "cy": 300 + v[1] * f, "w": 30.0, "h": 40.0, "in_ignored": False}))
    return pd.concat(parts, ignore_index=True)


def _project(tmp_path: Path, monkeypatch, epochs: int) -> Path:
    shutil.copytree(ROOT / "configs", tmp_path / "configs")
    monkeypatch.setenv("DATA_ROOT", str(tmp_path / "data_root"))
    cfg_path = tmp_path / "configs" / "motion" / f"lstm_h{H}.yaml"
    text = cfg_path.read_text().replace("device: auto", "device: cpu").replace("epochs: 100", f"epochs: {epochs}")
    cfg_path.write_text(text.replace("batch_size: 256", "batch_size: 16"))
    cfg = load_train_config(cfg_path)
    for i, split in enumerate(("train", "val")):
        win = build_windows(_tracks(i), H, 75, 5)
        if split == "val":
            win["aug_mask"] = fixed_masks(len(win["hist"]), H, cfg["augment"], 1).numpy()
        save_windows(windows_path(cfg["data"], split, H), win)
    norm_stats_path(cfg["data"], H).write_text(json.dumps({"sigma_n": 50.0}))
    return cfg_path


def _weights(path: Path) -> dict:
    return torch.load(path, weights_only=False)["model"]


def test_resume_is_exact(tmp_path, monkeypatch):
    cfg_path = _project(tmp_path, monkeypatch, epochs=2)
    cfg = load_train_config(cfg_path)
    full = tmp_path / "full"
    full.mkdir()
    fit(cfg, full, resume=False, debug=False)

    part = tmp_path / "part"
    part.mkdir()
    cfg["train"]["epochs"] = 1
    fit(cfg, part, resume=False, debug=False)
    cfg["train"]["epochs"] = 2
    fit(cfg, part, resume=True, debug=False)

    a, b = _weights(full / "last.pt"), _weights(part / "last.pt")
    assert all(torch.equal(a[k], b[k]) for k in a)
    log = pd.read_csv(part / "log.csv")
    assert log["epoch"].tolist() == [1, 2] and {"train_loss", "val_ade", "time_s"} <= set(log.columns)
    ck = torch.load(part / "last.pt", weights_only=False)
    assert {"optimizer", "epoch", "best", "counter", "rng"} <= set(ck) and ck["epoch"] == 2
    assert (part / "best.pt").exists()


def test_run_dir_under_data_root(tmp_path, monkeypatch):
    cfg = load_train_config(_project(tmp_path, monkeypatch, epochs=1))
    assert run_dir_for(cfg, "x") == tmp_path / "data_root" / "runs" / "x"


def test_cli_refuses_overwrite(tmp_path, monkeypatch):
    import sys
    from tatrack.train import train_motion
    cfg_path = _project(tmp_path, monkeypatch, epochs=1)
    monkeypatch.setattr(sys, "argv", ["x", "--config", str(cfg_path)])
    train_motion.main()
    with pytest.raises(SystemExit):
        train_motion.main()
