"""Pure frame-loss mask generators (no I/O).

A mask is a 1-D bool array over the frames of a sequence: True = frame received,
False = frame lost. The first frame is always received (mask[0] = True).

Patterns:
- uniform: deterministic down-sampling to f_u fps; received indices u_j = floor(j * fps / f_u),
  computed with exact rational arithmetic.
- bernoulli: each frame lost independently with probability L.
- Gilbert-Elliott (two-state Markov chain, Good = received, Bad = lost) parameterized by the
  target loss rate L and mean burst length b_mean: r = 1/b_mean, p = L / (b_mean (1 - L)).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from fractions import Fraction

import numpy as np


@dataclass(frozen=True)
class GEParams:
    """Gilbert-Elliott transition probabilities and derived quantities."""

    p: float        # P(Good -> Bad)
    r: float        # P(Bad -> Good)
    rho: float      # b_mean * (1 - L), recorded as specified
    pi_bad: float   # stationary P(Bad) = p / (p + r)


def ge_transitions(loss_rate, b_mean):
    """(p, r) from target L and b_mean; works on floats, NumPy arrays and torch tensors."""
    r = 1.0 / b_mean
    p = loss_rate / (b_mean * (1.0 - loss_rate))
    return p, r


def ge_params_from_target(loss_rate: float, b_mean: float) -> GEParams:
    """Transition probabilities giving stationary loss rate `loss_rate` and mean burst `b_mean`."""
    if not 0.0 <= loss_rate < 1.0 or b_mean < 1.0:
        raise ValueError(f"Need 0 <= L < 1 and b_mean >= 1, got L={loss_rate}, b_mean={b_mean}")
    p, r = ge_transitions(loss_rate, b_mean)
    if p > 1.0:
        raise ValueError(f"L={loss_rate}, b_mean={b_mean} needs p={p:.3f} > 1")
    pi_bad = p / (p + r) if p + r > 0 else 0.0
    return GEParams(p=p, r=r, rho=b_mean * (1.0 - loss_rate), pi_bad=pi_bad)


def _force_first(mask: np.ndarray) -> np.ndarray:
    """mask[0] = True (the chain state behind it is left unchanged by the callers)."""
    if mask.size:
        mask[0] = True
    return mask


def uniform_mask(n: int, f_u: float | int | str | Fraction, fps: float | int | str | Fraction) -> np.ndarray:
    """Deterministic down-sampling: received indices floor(j * fps / f_u), j = 0, 1, ..."""
    ratio = Fraction(str(fps)) / Fraction(str(f_u))
    if ratio < 1:
        raise ValueError(f"f_u={f_u} must not exceed fps={fps}")
    count = int(np.ceil(n / ratio)) + 1
    j = np.arange(count, dtype=np.int64)
    idx = (j * ratio.numerator) // ratio.denominator
    mask = np.zeros(n, dtype=bool)
    mask[idx[idx < n]] = True
    return _force_first(mask)


def bernoulli_mask(n: int, loss_rate: float, rng: np.random.Generator) -> np.ndarray:
    """Independent losses with probability `loss_rate`."""
    return _force_first(rng.random(n) >= loss_rate)


def gilbert_elliott_mask(n: int, loss_rate: float, b_mean: float, rng: np.random.Generator) -> np.ndarray:
    """Two-state Markov losses; initial state from the stationary distribution.

    Generated as alternating runs: Good runs ~ Geometric(p), Bad runs ~ Geometric(r)
    (memoryless, so the first run has the same law). mask[0] is then forced to True
    without changing the underlying chain.
    """
    params = ge_params_from_target(loss_rate, b_mean)
    if n == 0:
        return np.zeros(0, dtype=bool)
    if params.p == 0.0:
        return np.ones(n, dtype=bool)
    bad = bool(rng.random() < params.pi_bad)
    states, lengths, total = [], [], 0
    while total < n:
        chunk = max(16, int(n * (params.p * params.r) / (params.p + params.r)) + 16)
        good_runs = rng.geometric(params.p, size=chunk)
        bad_runs = rng.geometric(params.r, size=chunk)
        first, second = (bad_runs, good_runs) if bad else (good_runs, bad_runs)
        runs = np.empty(2 * chunk, dtype=np.int64)
        runs[0::2], runs[1::2] = first, second
        lengths.append(runs)
        states.append(np.tile([not bad, bad], chunk))  # value = received?
        total += int(runs.sum())
    mask = np.repeat(np.concatenate(states), np.concatenate(lengths))[:n].astype(bool)
    return _force_first(mask)


def gap_lengths(mask: np.ndarray | list[int]) -> np.ndarray:
    """Lengths of every run of lost frames (a trailing run is included)."""
    m = np.asarray(mask, dtype=bool)
    lost = np.concatenate([[False], ~m, [False]]).astype(np.int8)
    edges = np.diff(lost)
    return np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)


def loss_rate(mask: np.ndarray, exclude_first: bool = False) -> float:
    """Fraction of lost frames, optionally ignoring frame 0 (always received)."""
    m = np.asarray(mask, dtype=bool)[1 if exclude_first else 0:]
    return float((~m).mean()) if m.size else 0.0


def mean_gap(mask: np.ndarray) -> float:
    """Mean burst length b; NaN if there is no gap."""
    g = gap_lengths(mask)
    return float(g.mean()) if g.size else float("nan")


def stable_key_seed(base_seed: int, *parts: object) -> np.random.SeedSequence:
    """SeedSequence from base_seed and a stable (sha256) hash of `parts`; independent of PYTHONHASHSEED."""
    key = "|".join(str(p) for p in parts).encode("utf-8")
    digest = hashlib.sha256(key).digest()
    words = [int.from_bytes(digest[i:i + 4], "little") for i in range(0, len(digest), 4)]
    return np.random.SeedSequence([int(base_seed), *words])


def condition_rng(base_seed: int, split: str, seq: str, pattern: str, level: str, seed: int) -> np.random.Generator:
    """Generator for one (split, seq, pattern, level, seed) condition."""
    return np.random.default_rng(stable_key_seed(base_seed, split, seq, pattern, level, seed))
