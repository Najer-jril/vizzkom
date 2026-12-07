"""On-the-fly history augmentation on the training device (vectorized over the batch).

Per sample: with probability p_bernoulli a Bernoulli mask (p_miss ~ U(0, p_miss_max)),
otherwise a Gilbert-Elliott mask (L ~ U(0, L_max), b_mean ~ U(b_min, b_max)) whose chain
starts from its stationary distribution. Indices 0 and H-1 are then forced to
received without touching the chain. True = received.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from tatrack.sim.frame_loss import ge_transitions


@dataclass
class AugMasks:
    """Masks plus the parameters drawn for each sample."""

    mask: Tensor      # [B, H] bool
    is_ge: Tensor     # [B] bool
    loss: Tensor      # [B] p_miss (Bernoulli) or L (GE)
    b_mean: Tensor    # [B] GE mean burst (NaN for Bernoulli)


def _uniform(lo: float, hi: float, n: int, g: torch.Generator, device: torch.device) -> Tensor:
    return lo + (hi - lo) * torch.rand(n, generator=g, device=device)


def bernoulli_masks(p_miss: Tensor, length: int, g: torch.Generator) -> Tensor:
    """[B, length] independent losses with per-row probability p_miss."""
    return torch.rand(len(p_miss), length, generator=g, device=p_miss.device) >= p_miss[:, None]


def ge_masks(loss: Tensor, b_mean: Tensor, length: int, g: torch.Generator) -> Tensor:
    """[B, length] Gilbert-Elliott losses, stationary start, per-row (L, b_mean)."""
    p, r = ge_transitions(loss, b_mean)
    u = torch.rand(len(loss), length, generator=g, device=loss.device)
    bad = u[:, 0] < loss  # stationary P(Bad) = p / (p + r) = L
    out = [bad]
    for t in range(1, length):
        bad = torch.where(bad, u[:, t] >= r, u[:, t] < p)
        out.append(bad)
    return ~torch.stack(out, dim=1)


def force_endpoints(mask: Tensor) -> Tensor:
    """Indices 0 and H-1 always received."""
    mask = mask.clone()
    mask[:, 0] = True
    mask[:, -1] = True
    return mask


def sample_aug_masks(batch: int, length: int, cfg: dict[str, Any], g: torch.Generator,
                     device: torch.device | str = "cpu") -> AugMasks:
    """Draw one mask per sample (50:50 Bernoulli / GE by default)."""
    device = torch.device(device)
    is_ge = torch.rand(batch, generator=g, device=device) >= cfg["p_bernoulli"]
    p_miss = _uniform(0.0, cfg["bernoulli"]["p_miss_max"], batch, g, device)
    L = _uniform(0.0, cfg["ge"]["L_max"], batch, g, device)
    b = _uniform(cfg["ge"]["b_mean_min"], cfg["ge"]["b_mean_max"], batch, g, device)
    mask = torch.where(is_ge[:, None], ge_masks(L, b, length, g), bernoulli_masks(p_miss, length, g))
    return AugMasks(force_endpoints(mask), is_ge, torch.where(is_ge, L, p_miss),
                    torch.where(is_ge, b, torch.full_like(b, float("nan"))))


def lstm_inputs(pos: Tensor, observed: Tensor) -> Tensor:
    """[B, H, 3] = forward-filled position (x~, y~) and delta.

    `observed` is per track: True if the track has an observation at that step (RM1/training:
    frame received and GT exists; RM2: also requires an associated detection). delta = 1 for
    observed steps, 0 for forward-filled ones. Step 0 must be observed.
    """
    steps = torch.arange(observed.shape[1], device=observed.device).expand_as(observed)
    src = torch.where(observed, steps, torch.zeros_like(steps)).cummax(dim=1).values
    filled = torch.gather(pos, 1, src.unsqueeze(-1).expand_as(pos))
    return torch.cat([filled, observed.unsqueeze(-1).to(pos.dtype)], dim=-1)


@dataclass
class TLSTMInputs:
    """Received steps packed to the front, padded to H."""

    pos: Tensor    # [B, H, 2] positions of observed steps (padding = 0)
    k: Tensor      # [B, H] number of unobserved steps right before each observed step (k_0 = 0)
    valid: Tensor  # [B, H] bool, True for the first N observed steps
    n: Tensor      # [B] number of observed steps N


def tlstm_inputs(pos: Tensor, observed: Tensor) -> TLSTMInputs:
    """Drop unobserved steps; each observed step carries k_t = unobserved steps since the previous one.

    `observed` has the same per-track meaning as in `lstm_inputs`.
    """
    mask = observed
    steps = torch.arange(mask.shape[1], device=mask.device).expand_as(mask)
    last = torch.where(mask, steps, torch.full_like(steps, -1)).cummax(dim=1).values
    prev = torch.cat([torch.full_like(last[:, :1], -1), last[:, :-1]], dim=1)
    k_full = torch.where(prev >= 0, steps - prev - 1, torch.zeros_like(steps))
    order = torch.sort((~mask).to(torch.int8), dim=1, stable=True).indices
    valid = torch.gather(mask, 1, order)
    packed = torch.gather(pos, 1, order.unsqueeze(-1).expand_as(pos)) * valid.unsqueeze(-1)
    k = torch.gather(k_full, 1, order) * valid
    return TLSTMInputs(packed, k.to(pos.dtype), valid, mask.sum(1))


def fixed_masks(n: int, length: int, cfg: dict[str, Any], seed: int) -> Tensor:
    """Masks drawn once with a fixed seed (validation windows), on CPU."""
    g = torch.Generator().manual_seed(seed)
    return sample_aug_masks(n, length, cfg, g).mask
