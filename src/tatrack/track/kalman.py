"""ByteTrack's KalmanFilterXYAH with the process noise Q multiplied by q_scale (D-51 applied to RM2).

Equations copied from the installed ultralytics/trackers/utils/kalman_filter.py (8.4.194); only Q is
scaled, R (project) and initiate are inherited unchanged. q_scale = 1 reproduces the original exactly.
"""

from __future__ import annotations

import numpy as np
from ultralytics.trackers.utils.kalman_filter import KalmanFilterXYAH


class ScaledKalmanFilterXYAH(KalmanFilterXYAH):
    """KalmanFilterXYAH with Q -> q_scale * Q in predict and multi_predict."""

    def __init__(self, q_scale: float = 1.0):
        super().__init__()
        self.q_scale = float(q_scale)

    def _motion_std(self, h: np.ndarray) -> np.ndarray:
        """[8, ...] process-noise std for state height h (scalar or [N])."""
        ones = np.ones_like(h)
        wp, wv = self._std_weight_position, self._std_weight_velocity
        return np.stack([wp * h, wp * h, 0.01 * ones, wp * h, wv * h, wv * h, 1e-5 * ones, wv * h])

    def predict(self, mean: np.ndarray, covariance: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        motion_cov = self.q_scale * np.diag(np.square(self._motion_std(np.asarray(mean[3]))))
        mean = np.dot(mean, self._motion_mat.T)
        covariance = np.linalg.multi_dot((self._motion_mat, covariance, self._motion_mat.T)) + motion_cov
        return mean, covariance

    def multi_predict(self, mean: np.ndarray, covariance: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sqr = np.square(self._motion_std(mean[:, 3])).T
        motion_cov = np.zeros((sqr.shape[0], 8, 8))
        motion_cov[:, range(8), range(8)] = self.q_scale * sqr
        mean = np.dot(mean, self._motion_mat.T)
        left = np.dot(self._motion_mat, covariance).transpose((1, 0, 2))
        covariance = np.dot(left, self._motion_mat.T) + motion_cov
        return mean, covariance
