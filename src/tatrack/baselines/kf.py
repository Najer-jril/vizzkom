"""Gap-aware Kalman filter (KF sadar celah): ByteTrack's KalmanFilter, batched.

State (cx, cy, a, h, vcx, vcy, va, vh); constant-velocity motion with dt = 1;
process and measurement noise std proportional to the state's h, as in
ByteTrack (initiate / predict / project / update). The process noise Q is
multiplied by `q_scale`; R is unchanged.

Gap-aware use: the filter is initiated at the first observation inside the
history window, then stepped frame by frame: predict every frame, update only on
received frames (so the number of predicts between updates equals the real frame
difference). During the gap it predicts k + 1 times (Pers. 3.2).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tatrack.gaps.extract import GapBatch

NDIM = 4


@dataclass(frozen=True)
class KFNoise:
    """ByteTrack noise constants."""

    w_pos: float = 1.0 / 20
    w_vel: float = 1.0 / 160
    init_pos_factor: float = 2.0
    init_vel_factor: float = 10.0
    std_aspect: float = 1e-2
    std_aspect_vel: float = 1e-5
    std_aspect_meas: float = 1e-1


MOTION = np.eye(2 * NDIM)
MOTION[np.arange(NDIM), NDIM + np.arange(NDIM)] = 1.0
UPDATE = np.eye(NDIM, 2 * NDIM)


def _diag_sq(std: np.ndarray) -> np.ndarray:
    """[B, D] std -> [B, D, D] diagonal covariance."""
    out = np.zeros((*std.shape, std.shape[-1]))
    idx = np.arange(std.shape[-1])
    out[:, idx, idx] = std ** 2
    return out


def initiate(z: np.ndarray, nz: KFNoise) -> tuple[np.ndarray, np.ndarray]:
    """Mean and covariance from a first measurement z [B, 4]."""
    h = z[:, 3]
    mean = np.concatenate([z, np.zeros_like(z)], axis=1)
    pos, vel = nz.init_pos_factor * nz.w_pos * h, nz.init_vel_factor * nz.w_vel * h
    std = np.stack([pos, pos, np.full_like(h, nz.std_aspect), pos,
                    vel, vel, np.full_like(h, nz.std_aspect_vel), vel], axis=1)
    return mean, _diag_sq(std)


def predict(mean: np.ndarray, cov: np.ndarray, nz: KFNoise, q_scale: float) -> tuple[np.ndarray, np.ndarray]:
    """One constant-velocity step with noise scaled by the state's h."""
    h = mean[:, 3]
    pos, vel = nz.w_pos * h, nz.w_vel * h
    std = np.stack([pos, pos, np.full_like(h, nz.std_aspect), pos,
                    vel, vel, np.full_like(h, nz.std_aspect_vel), vel], axis=1)
    mean = mean @ MOTION.T
    cov = MOTION @ cov @ MOTION.T + q_scale * _diag_sq(std)
    return mean, cov


def update(mean: np.ndarray, cov: np.ndarray, z: np.ndarray, nz: KFNoise) -> tuple[np.ndarray, np.ndarray]:
    """Measurement update with z [B, 4] = (cx, cy, a, h)."""
    h = mean[:, 3]
    std = np.stack([nz.w_pos * h, nz.w_pos * h, np.full_like(h, nz.std_aspect_meas), nz.w_pos * h], axis=1)
    proj_mean = mean @ UPDATE.T
    S = UPDATE @ cov @ UPDATE.T + _diag_sq(std)
    PHt = cov @ UPDATE.T
    K = np.linalg.solve(S, PHt.transpose(0, 2, 1)).transpose(0, 2, 1)
    mean = mean + np.einsum("bij,bj->bi", K, z - proj_mean)
    cov = cov - K @ S @ K.transpose(0, 2, 1)
    return mean, cov


def filter_history(hist_xyah: np.ndarray, hist_obs: np.ndarray, nz: KFNoise,
                   q_scale: float) -> tuple[np.ndarray, np.ndarray]:
    """State after the last history frame. Rows are initiated at their first received frame."""
    B, H, _ = hist_xyah.shape
    mean, cov = np.zeros((B, 2 * NDIM)), np.zeros((B, 2 * NDIM, 2 * NDIM))
    started = np.zeros(B, dtype=bool)
    for t in range(H):
        z, obs = hist_xyah[:, t], hist_obs[:, t]
        im, ic = initiate(z, nz)
        # Rows not started yet get a placeholder state so the batched algebra stays well-posed.
        safe_m = np.where(started[:, None], mean, im)
        safe_c = np.where(started[:, None, None], cov, ic)
        pm, pc = predict(safe_m, safe_c, nz, q_scale)
        um, uc = update(pm, pc, z, nz)
        new_start = obs & ~started
        step_upd = obs & started
        step_pred = ~obs & started
        mean = np.where(new_start[:, None], im, np.where(step_upd[:, None], um, np.where(step_pred[:, None], pm, mean)))
        cov = np.where(new_start[:, None, None], ic,
                       np.where(step_upd[:, None, None], uc, np.where(step_pred[:, None, None], pc, cov)))
        started |= obs
    return mean, cov


def rollout(mean: np.ndarray, cov: np.ndarray, steps: int, nz: KFNoise, q_scale: float) -> np.ndarray:
    """Predicted (cx, cy) for steps 1..steps, [B, steps, 2]."""
    out = []
    for _ in range(steps):
        mean, cov = predict(mean, cov, nz, q_scale)
        out.append(mean[:, :2])
    return np.stack(out, axis=1)


def predict_kf_gap(batch: GapBatch, horizon: int, q_scale: float, history_len: int, noise: KFNoise) -> np.ndarray:
    """Predictions [B, horizon, 2] for steps 1..horizon."""
    mean, cov = filter_history(batch.hist_xyah[:, -history_len:], batch.hist_obs[:, -history_len:], noise, q_scale)
    return rollout(mean, cov, horizon, noise, q_scale)
