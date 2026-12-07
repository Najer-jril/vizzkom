"""Fase D: T-LSTM cell, decays, model shapes, overfitting one batch."""

from __future__ import annotations

import pytest
import torch

from tatrack.augment.loss_masks import lstm_inputs, sample_aug_masks, tlstm_inputs
from tatrack.models.motion import LSTMMotion, TLSTMMotion, build_model
from tatrack.models.tlstm import TLSTMCell, g_inv, g_log

CFG_AUG = {"p_bernoulli": 0.5, "bernoulli": {"p_miss_max": 0.5},
           "ge": {"L_max": 0.5, "b_mean_min": 1.0, "b_mean_max": 15.0}}


@pytest.mark.parametrize("decay", ["inv", "log"])
def test_tlstm_equals_lstm_when_k_zero(decay):
    torch.manual_seed(0)
    ref = torch.nn.LSTMCell(3, 64)
    cell = TLSTMCell(3, 64, decay)
    with torch.no_grad():
        cell.weight_ih.copy_(ref.weight_ih)
        cell.weight_hh.copy_(ref.weight_hh)
        cell.bias.copy_(ref.bias_ih + ref.bias_hh)
    x, h, c = torch.randn(16, 3), torch.randn(16, 64), torch.randn(16, 64)
    out, exp = cell(x, torch.zeros(16), (h, c)), ref(x, (h, c))
    torch.testing.assert_close(out[0], exp[0], atol=1e-6, rtol=0)
    torch.testing.assert_close(out[1], exp[1], atol=1e-6, rtol=0)


@pytest.mark.parametrize("k,inv,log", [(1, 0.500, 0.761), (5, 0.167, 0.489), (10, 0.091, 0.393)])
def test_decay_values(k, inv, log):
    kt = torch.tensor(float(k))
    assert round(g_inv(kt).item(), 3) == inv
    assert round(g_log(kt).item(), 3) == log


def _batch(B=8, H=25, seed=0):
    g = torch.Generator().manual_seed(seed)
    t = torch.arange(H + 75, dtype=torch.float32)
    v = torch.randn(B, 2, generator=g) * 0.02
    traj = v[:, None, :] * t[None, :, None]
    obs = sample_aug_masks(B, H, CFG_AUG, g).mask
    return traj[:, :H], traj[:, H:], obs


def test_output_shapes():
    hist, fut, obs = _batch()
    lstm = build_model({"type": "lstm", "hidden": 64, "num_layers": 2, "input_size": 3}, future=75)
    tl = build_model({"type": "tlstm", "decay": "log", "hidden": 64, "num_layers": 2, "input_size": 2}, future=75)
    assert lstm(lstm_inputs(hist, obs)).shape == (8, 75, 2)
    t = tlstm_inputs(hist, obs)
    assert tl(t.pos, t.k, t.valid).shape == (8, 75, 2)


def test_tlstm_padding_does_not_change_output():
    hist, _, obs = _batch()
    torch.manual_seed(0)
    model = TLSTMMotion("inv").eval()
    t = tlstm_inputs(hist, obs)
    pos2 = t.pos.clone()
    pos2[~t.valid] = 99.0
    torch.testing.assert_close(model(t.pos, t.k, t.valid), model(pos2, t.k * t.valid + 7 * ~t.valid, t.valid))


@pytest.mark.parametrize("kind", ["lstm", "tlstm_inv", "tlstm_log"])
def test_overfit_one_batch(kind):
    torch.manual_seed(0)
    hist, fut, obs = _batch()
    if kind == "lstm":
        model, args = LSTMMotion(), (lstm_inputs(hist, obs),)
    else:
        t = tlstm_inputs(hist, obs)
        model, args = TLSTMMotion(kind.split("_")[1]), (t.pos, t.k, t.valid)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(2000):
        loss = torch.nn.functional.mse_loss(model(*args), fut)
        if loss.item() < 1e-3:
            break
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 1e-3
