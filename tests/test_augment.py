"""Fase C: augmentation masks, LSTM / T-LSTM input encodings, windows per H."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tatrack.augment.loss_masks import (bernoulli_masks, fixed_masks, ge_masks, lstm_inputs, sample_aug_masks,
                                        tlstm_inputs)
from tatrack.data.windows import build_windows, n_windows
from tatrack.sim.frame_loss import gap_lengths

CFG = {"p_bernoulli": 0.5, "bernoulli": {"p_miss_max": 0.5},
       "ge": {"L_max": 0.5, "b_mean_min": 1.0, "b_mean_max": 15.0}, "val_mask_seed": 1}


@pytest.mark.parametrize("H", [25, 50, 75])
def test_endpoints_always_kept(H):
    m = sample_aug_masks(5000, H, CFG, torch.Generator().manual_seed(0)).mask
    assert m[:, 0].all() and m[:, -1].all() and (~m).any()


def test_mix_is_about_half_ge():
    a = sample_aug_masks(20000, 75, CFG, torch.Generator().manual_seed(1))
    assert a.is_ge.float().mean().item() == pytest.approx(0.5, abs=0.02)
    assert (a.loss <= 0.5).all() and (a.b_mean[a.is_ge] >= 1).all() and (a.b_mean[a.is_ge] <= 15).all()


@pytest.mark.parametrize("L,b", [(0.1, 2.0), (0.3, 5.0), (0.5, 12.0)])
def test_ge_empirical_matches_sampled_params(L, b):
    g = torch.Generator().manual_seed(2)
    m = ge_masks(torch.full((200,), L), torch.full((200,), b), 2000, g).numpy()
    lost = 1 - m.mean()
    bursts = np.concatenate([gap_lengths(row) for row in m])
    assert lost == pytest.approx(L, rel=0.05)
    assert bursts.mean() == pytest.approx(b, rel=0.05)


def test_bernoulli_empirical():
    m = bernoulli_masks(torch.full((100,), 0.3), 2000, torch.Generator().manual_seed(3))
    assert 1 - m.float().mean().item() == pytest.approx(0.3, rel=0.02)


def _example():
    pos = torch.arange(16.0).reshape(1, 8, 2)  # step t = (2t, 2t+1)
    mask = torch.tensor([[True, False, False, True, True, False, True, True]])
    return pos, mask


def test_forward_fill():
    pos, mask = _example()
    x = lstm_inputs(pos, mask)
    assert x.shape == (1, 8, 3)
    assert x[0, :, 0].tolist() == [0, 0, 0, 6, 8, 8, 12, 14]
    assert x[0, :, 2].tolist() == [1, 0, 0, 1, 1, 0, 1, 1]


def test_tlstm_packing_and_k():
    pos, mask = _example()
    t = tlstm_inputs(pos, mask)
    n = int(t.n[0])
    assert n == 5 and t.valid[0].tolist() == [True] * 5 + [False] * 3
    assert t.k[0, :n].tolist() == [0, 2, 0, 1, 0]
    assert t.pos[0, :n, 0].tolist() == [0, 6, 8, 12, 14]
    assert (t.pos[0, n:] == 0).all() and (t.k[0, n:] == 0).all()


@pytest.mark.parametrize("H", [25, 50, 75])
def test_sum_k_plus_n_equals_H(H):
    m = sample_aug_masks(3000, H, CFG, torch.Generator().manual_seed(4)).mask
    t = tlstm_inputs(torch.randn(3000, H, 2), m)
    assert torch.equal(t.k.sum(1).long() + t.n, torch.full((3000,), H))
    assert (t.k[:, 0] == 0).all()


def test_fixed_masks_reproducible():
    assert torch.equal(fixed_masks(100, 50, CFG, 9), fixed_masks(100, 50, CFG, 9))


def _track(n):
    import pandas as pd
    f = np.arange(1, n + 1)
    return pd.DataFrame({"seq": "S", "track_id": 1, "seg_id": 0, "frame": f, "cx": f * 1.0, "cy": 0.0,
                         "w": 1.0, "h": 2.0, "in_ignored": False})


@pytest.mark.parametrize("H", [25, 50, 75])
def test_windows_per_history(H):
    F = 75
    assert len(build_windows(_track(H + F - 1), H, F, 5)["hist"]) == 0
    w = build_windows(_track(H + F + 5), H, F, 5)
    assert w["hist"].shape == (2, H, 2) and w["fut"].shape == (2, F, 2) and w["h"].shape == (2, H + F)
    assert (w["hist"][:, 0] == 0).all() and n_windows(H + F + 5, H + F, 5) == 2
