"""Gap predictors without training: CV and KF (gap-aware) and the offline linear interpolation."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any

import numpy as np

from tatrack.baselines.cv import predict_cv_gap
from tatrack.baselines.kf import KFNoise, predict_kf_gap
from tatrack.baselines.linear import predict_linear_interp
from tatrack.gaps.extract import GapBatch

Predictor = Callable[[GapBatch, int], np.ndarray]


@dataclass(frozen=True)
class GapModel:
    """A named gap predictor; offline models use information after the gap."""

    name: str
    predict: Predictor
    offline: bool = False


def kf_noise(cfg: dict[str, Any]) -> KFNoise:
    """KFNoise from the kf_gap config section."""
    return KFNoise(cfg["std_weight_position"], cfg["std_weight_velocity"], cfg["init_pos_factor"],
                   cfg["init_vel_factor"], cfg["std_aspect"], cfg["std_aspect_vel"], cfg["std_aspect_meas"])


def build_baselines(models_cfg: dict[str, Any]) -> list[GapModel]:
    """GapModels for every baseline section present in the `models` config."""
    out = []
    if "cv_gap" in models_cfg:
        c = models_cfg["cv_gap"]
        out.append(GapModel("cv_gap", partial(predict_cv_gap, w=c["w"], history_len=c["history_len"])))
    if "kf_gap" in models_cfg:
        c = models_cfg["kf_gap"]
        out.append(GapModel("kf_gap", partial(predict_kf_gap, q_scale=c["q_scale"], history_len=c["history_len"],
                                              noise=kf_noise(c))))
    if "linear_interp" in models_cfg:
        out.append(GapModel("linear_interp", predict_linear_interp, offline=True))
    return out
