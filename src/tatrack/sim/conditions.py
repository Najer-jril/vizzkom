"""Condition grid (pattern x level x seed) and mask dispatch, without I/O."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from tatrack.sim.frame_loss import (bernoulli_mask, condition_rng, ge_params_from_target, gilbert_elliott_mask,
                                    uniform_mask)

DETERMINISTIC = frozenset({"uniform"})


@dataclass(frozen=True)
class Condition:
    """One loss condition."""

    pattern: str
    level: str
    seed: int
    params: dict[str, Any]

    @property
    def key(self) -> str:
        """npz key '{pattern}_{level}_s{seed}'."""
        return f"{self.pattern}_{self.level}_s{self.seed}"


def list_conditions(mask_cfg: dict[str, Any]) -> list[Condition]:
    """All conditions: deterministic patterns once (seed 0), random patterns once per seed."""
    out = []
    for pattern, levels in mask_cfg["patterns"].items():
        seeds = [0] if pattern in DETERMINISTIC else list(mask_cfg["seeds"])
        for level, params in levels.items():
            out.extend(Condition(pattern, level, s, dict(params)) for s in seeds)
    return out


def make_mask(cond: Condition, n: int, fps: float, rng: np.random.Generator) -> np.ndarray:
    """Mask of length n for one condition."""
    if cond.pattern == "uniform":
        return uniform_mask(n, cond.params["f_u"], fps)
    if cond.pattern == "bernoulli":
        return bernoulli_mask(n, cond.params["L"], rng)
    if cond.pattern == "ge":
        return gilbert_elliott_mask(n, cond.params["L"], cond.params["b_mean"], rng)
    raise ValueError(f"Unknown pattern '{cond.pattern}'")


def sequence_mask(cond: Condition, n: int, fps: float, base_seed: int, split: str, seq: str) -> np.ndarray:
    """Mask for one sequence, with the RNG derived from (split, seq, pattern, level, seed)."""
    rng = condition_rng(base_seed, split, seq, cond.pattern, cond.level, cond.seed)
    return make_mask(cond, n, fps, rng)


def targets(cond: Condition, fps: float) -> dict[str, float]:
    """Target loss rate L and mean burst length b for a condition."""
    if cond.pattern == "uniform":
        f_u = float(cond.params["f_u"])
        return {"L": 1.0 - f_u / fps, "b_mean": fps / f_u - 1.0}
    if cond.pattern == "bernoulli":
        L = float(cond.params["L"])
        return {"L": L, "b_mean": 1.0 / (1.0 - L)}
    L, b = float(cond.params["L"]), float(cond.params["b_mean"])
    ge = ge_params_from_target(L, b)
    return {"L": L, "b_mean": b, "p": ge.p, "r": ge.r, "rho": ge.rho}
