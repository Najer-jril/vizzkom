"""Fase A: frame-loss mask generators."""

from __future__ import annotations

import numpy as np
import pytest

from tatrack.sim.conditions import Condition, list_conditions, sequence_mask, targets
from tatrack.sim.frame_loss import (bernoulli_mask, condition_rng, gap_lengths, ge_params_from_target,
                                    gilbert_elliott_mask, loss_rate, mean_gap, uniform_mask)

N_LARGE = 1_000_000


def test_uniform_10fps_indices_and_rates():
    m = uniform_mask(25, 10, 25)
    assert np.flatnonzero(m)[:7].tolist() == [0, 2, 5, 7, 10, 12, 15]
    m = uniform_mask(250, 10, 25)
    assert loss_rate(m) == pytest.approx(0.60)
    assert mean_gap(m) == pytest.approx(1.5)


@pytest.mark.parametrize("f_u,expected", [(8, 0.68), (6, 0.76)])
@pytest.mark.parametrize("n", [25, 250, 2500])
def test_uniform_loss_on_multiples_of_25(f_u, expected, n):
    assert loss_rate(uniform_mask(n, f_u, 25)) == pytest.approx(expected)


def test_uniform_rational_arithmetic():
    m = uniform_mask(50, "12.5", 25)
    assert np.flatnonzero(m).tolist() == list(range(0, 50, 2))


@pytest.mark.parametrize("L,b,p,r", [(0.10, 5, 0.0222, 0.20), (0.20, 10, 0.025, 0.10)])
def test_ge_reference_params(L, b, p, r):
    ge = ge_params_from_target(L, b)
    assert ge.p == pytest.approx(p, abs=1e-3) and ge.r == pytest.approx(r, abs=1e-3)
    assert ge.pi_bad == pytest.approx(L)


@pytest.mark.parametrize("L,b", [(0.05, 2), (0.10, 5), (0.20, 10)])
def test_ge_large_sample_matches_targets(L, b):
    m = gilbert_elliott_mask(N_LARGE, L, b, np.random.default_rng(0))
    assert loss_rate(m) == pytest.approx(L, rel=0.02)
    assert mean_gap(m) == pytest.approx(b, rel=0.02)


@pytest.mark.parametrize("L", [0.05, 0.10, 0.20])
def test_bernoulli_large_sample_matches_targets(L):
    m = bernoulli_mask(N_LARGE, L, np.random.default_rng(0))
    assert loss_rate(m) == pytest.approx(L, rel=0.02)
    assert mean_gap(m) == pytest.approx(1 / (1 - L), rel=0.02)


def test_first_frame_always_received():
    for s in range(50):
        rng = np.random.default_rng(s)
        assert bernoulli_mask(10, 0.99, rng)[0]
        assert gilbert_elliott_mask(10, 0.5, 15, rng)[0]
    assert uniform_mask(10, 6, 25)[0]


def test_determinism_and_independence():
    cond = Condition("ge", "medium", 3, {"L": 0.1, "b_mean": 5})
    a = sequence_mask(cond, 2000, 25, 7, "val", "MVI_1")
    b = sequence_mask(cond, 2000, 25, 7, "val", "MVI_1")
    assert np.array_equal(a, b)
    assert not np.array_equal(a, sequence_mask(cond, 2000, 25, 8, "test", "MVI_1"))
    assert not np.array_equal(a, sequence_mask(cond, 2000, 25, 7, "val", "MVI_2"))
    r1, r2 = condition_rng(1, "val", "s", "ge", "heavy", 0), condition_rng(1, "val", "s", "ge", "heavy", 0)
    assert r1.random() == r2.random()


def test_gap_lengths_example():
    assert gap_lengths([1, 0, 0, 1, 0, 1, 1, 0, 0, 0]).tolist() == [2, 1, 3]
    assert gap_lengths([1, 1, 1]).tolist() == []


def test_condition_grid_has_33_conditions():
    cfg = {"seeds": [0, 1, 2, 3, 4],
           "patterns": {"uniform": {lv: {"f_u": f} for lv, f in zip(["light", "medium", "heavy"], [10, 8, 6])},
                        "bernoulli": {lv: {"L": L} for lv, L in zip(["light", "medium", "heavy"], [.05, .1, .2])},
                        "ge": {lv: {"L": L, "b_mean": b} for lv, L, b in
                               zip(["light", "medium", "heavy"], [.05, .1, .2], [2, 5, 10])}}}
    conds = list_conditions(cfg)
    assert len(conds) == 33 and len({c.key for c in conds}) == 33
    assert "uniform_light_s0" in {c.key for c in conds}
    assert targets(conds[0], 25) == pytest.approx({"L": 0.6, "b_mean": 1.5})


def test_verify_helpers():
    from tatrack.sim.verify_masks import gap_histogram, rel_diff
    bins = {"1-2": [1, 2], "3-9": [3, 9], ">25": [26, None], ">=75": [75, None]}
    h = gap_histogram(np.array([1, 2, 3, 30, 80]), bins)
    assert h == {"gaps_1-2": 2, "gaps_3-9": 1, "gaps_>25": 2, "gaps_>=75": 1}
    assert rel_diff(0.11, 0.10) == pytest.approx(0.1)


def test_build_and_verify_roundtrip(tmp_path, monkeypatch):
    import json
    import shutil
    from pathlib import Path

    from tatrack.sim.build_masks import build_split, load_mask_config, masks_dir
    from tatrack.sim.verify_masks import verify_split
    root = Path(__file__).resolve().parents[1]
    shutil.copytree(root / "configs", tmp_path / "configs")
    xml_dir = tmp_path / "data_root" / "DETRAC-Train-Annotations-XML"
    xml_dir.mkdir(parents=True)
    frames = "".join(f'<frame num="{i}"><target_list/></frame>' for i in range(1, 301))
    cfg_text = (tmp_path / "configs" / "data.yaml").read_text()
    import yaml
    val = yaml.safe_load(cfg_text)["split"]["val_sequences"]
    for seq in val:
        (xml_dir / f"{seq}.xml").write_text(f'<sequence name="{seq}">{frames}</sequence>')
    monkeypatch.setenv("DATA_ROOT", str(tmp_path / "data_root"))
    cfg = load_mask_config(tmp_path / "configs" / "masks.yaml")
    meta = build_split(cfg, "val")
    assert set(meta["sequences"].values()) == {300} and meta["n_conditions"] == 33
    with np.load(masks_dir(cfg, "val") / f"{val[0]}.npz") as z:
        assert len(z.files) == 33 and z["ge_heavy_s4"].shape == (300,) and z["ge_heavy_s4"][0]
    rows, _ = verify_split(cfg, "val")
    assert len(rows) == 33
    assert json.loads((masks_dir(cfg, "val") / "metadata.json").read_text())["light_source"] == "fallback"
