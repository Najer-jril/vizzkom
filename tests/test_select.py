"""Fase F: selection metric, best pick, warnings, learned-model gap adapter, val-only CLI."""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import pytest
import torch

from tatrack.eval.learned import predict_learned
from tatrack.eval.select import pick_best, selection_table, warnings_for
from tatrack.gaps.extract import GapBatch, find_gaps, build_rows, history_coverage
from tatrack.models.motion import LSTMMotion


def _gaps():
    rows = []
    for model, base in (("a", 1.0), ("b", 2.0)):
        for pattern, level, seeds in (("uniform", "light", [0]), ("ge", "heavy", [0, 1])):
            for seed in seeds:
                for seq in ("S1", "S2"):
                    for v in (base, base + 2 * seed, 100.0 if seq == "S1" else base):  # median ignores outlier
                        rows.append({"model": model, "offline": False, "split": "val", "pattern": pattern,
                                     "level": level, "seed": seed, "seq": seq, "ade_px": v, "fde_px": v,
                                     "ade_n": v, "fde_n": 2 * v})
    return pd.DataFrame(rows)


def test_selection_metric_order_of_aggregation():
    overall, per_cond = selection_table(_gaps(), "ade_n", "fde_n")
    # model a: uniform -> median 1 per seq; ge seed0 -> 1, seed1 -> medians (S1: 3, S2: 1) -> seq means 2 and 1
    # per condition: uniform 1.0, ge mean(2, 1) = 1.5 -> overall 1.25
    assert overall.loc["a", "sel_ade_n"] == pytest.approx(1.25)
    assert overall.loc["a", "n_conditions"] == 2
    assert overall.loc["b", "sel_ade_n"] == pytest.approx(2.25)


def test_pick_best_and_warning():
    t = pd.DataFrame([{"family": "lstm", "candidate": "lstm_h25", "history": 25, "sel_ade_n": 0.1},
                      {"family": "lstm", "candidate": "lstm_h75", "history": 75, "sel_ade_n": 0.2},
                      {"family": "cv_gap", "candidate": "cv[w=2]", "history": 75, "sel_ade_n": 0.3}])
    best = pick_best(t, "ade_n")
    assert best["lstm"]["candidate"] == "lstm_h25" and best["cv_gap"]["candidate"] == "cv[w=2]"
    msgs = warnings_for(best, 75)
    assert len(msgs) == 1 and "supervisor approval" in msgs[0]
    assert warnings_for({"lstm": {"history": 75}}, 75) == []


def test_history_coverage():
    f = np.arange(1, 101)
    t = pd.DataFrame({"seq": "S", "track_id": 1, "seg_id": 0, "frame": f, "cx": 0.0, "cy": 0.0, "w": 1.0,
                      "h": 1.0, "in_ignored": False})
    rows = build_rows(t)
    obs = np.ones(100, dtype=bool)
    obs[[30, 60, 99]] = False  # hist_len 30, 60; last one truncated (excluded)
    g = find_gaps(rows, obs, 75, 75)
    assert history_coverage(g, 25) == (2, 2) and history_coverage(g, 50) == (1, 2)


def test_learned_adapter_handles_lost_first_frame():
    torch.manual_seed(0)
    model = LSTMMotion().eval()
    ck = {"history": 25, "sigma_n": 10.0, "future": 75, "model_cfg": {"type": "lstm"}}
    H = 75
    xy = np.stack([np.arange(H) * 2.0 + 100, np.full(H, 50.0)], axis=-1)[None]
    xyah = np.concatenate([xy, np.ones((1, H, 2))], axis=-1)
    obs = np.ones((1, H), dtype=bool)
    batch = GapBatch(np.array(["S"]), np.array([1]), np.array([0]), np.array([H]), np.array([3]),
                     xyah, obs, np.zeros((1, 75, 2)), np.ones((1, 75)))
    ref = predict_learned(batch, 75, model, ck, torch.device("cpu"), 8)
    obs2 = obs.copy()
    obs2[0, H - 25:H - 20] = False  # first 5 frames of the H=25 window lost -> origin moves
    batch.hist_obs = obs2
    out = predict_learned(batch, 75, model, ck, torch.device("cpu"), 8)
    assert out.shape == (1, 75, 2) and np.isfinite(out).all() and not np.allclose(out, ref)


def test_select_cli_rejects_test(monkeypatch):
    from tatrack.eval import select
    monkeypatch.setattr(sys, "argv", ["x", "--split", "test"])
    with pytest.raises(SystemExit):
        select.main()
