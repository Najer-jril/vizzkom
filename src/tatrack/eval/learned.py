"""Trained LSTM / T-LSTM checkpoints as gap predictors (same interface as the baselines).

The model sees the last H frames of the gap's history window. Positions are made relative to
the first observed frame of those H frames (training windows always observe index 0; on real
gaps that frame may be lost). Leading unobserved steps: LSTM gets the origin position with
delta = 0 (forward-fill from the origin), T-LSTM drops them (first observation has k_t = 0).
"""

from __future__ import annotations

from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch import nn

from tatrack.augment.loss_masks import lstm_inputs, tlstm_inputs
from tatrack.baselines import GapModel
from tatrack.gaps.extract import GapBatch
from tatrack.models.motion import build_model
from tatrack.train.train_motion import check_decoder


def load_motion_checkpoint(path: Path, device: torch.device) -> tuple[nn.Module, dict]:
    """Model in eval mode plus checkpoint metadata."""
    ck = torch.load(path, map_location=device, weights_only=False)
    check_decoder(ck, path)
    model = build_model(ck["model_cfg"], future=ck["future"]).to(device)
    model.load_state_dict(ck["model"])
    return model.eval(), ck


@torch.no_grad()
def predict_learned(batch: GapBatch, horizon: int, model: nn.Module, ck: dict, device: torch.device,
                    batch_size: int) -> np.ndarray:
    """Predictions [B, horizon, 2] in px for steps 1..horizon."""
    H, sigma = ck["history"], ck["sigma_n"]
    if horizon != ck["future"]:
        raise ValueError(f"horizon {horizon} != model future {ck['future']}")
    xy = torch.from_numpy(batch.hist_xyah[:, -H:, :2]).float()
    obs = torch.from_numpy(batch.hist_obs[:, -H:])
    first = obs.int().argmax(dim=1)
    origin = xy[torch.arange(len(xy)), first]
    rel = (xy - origin[:, None]) / sigma
    lead = torch.arange(H)[None, :] < first[:, None]
    rel[lead] = 0.0
    out = []
    for idx in torch.arange(len(xy)).split(batch_size):
        r, o = rel[idx].to(device), obs[idx].to(device)
        if ck["model_cfg"]["type"] == "lstm":
            pred = model(lstm_inputs(r, o))
        else:
            t = tlstm_inputs(r, o)
            pred = model(t.pos, t.k, t.valid)
        out.append(pred.cpu())
    pred = torch.cat(out) * sigma + origin[:, None] if out else torch.zeros(0, horizon, 2)
    return pred.double().numpy()


def learned_gap_model(name: str, ckpt: Path, device: torch.device, batch_size: int) -> tuple[GapModel, dict]:
    """GapModel wrapper around a checkpoint."""
    model, ck = load_motion_checkpoint(ckpt, device)
    return GapModel(name, partial(predict_learned, model=model, ck=ck, device=device, batch_size=batch_size)), ck
