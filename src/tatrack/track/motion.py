"""Gap motion for the RM2 tracker (subbab 3.3.6).

Only the POSITION (cx, cy) of the KF prior is replaced. Aspect ratio and height always come from
ByteTrack's Kalman filter (Batasan 9). Per update with k skipped frames the tracker asks the motion
model for positions at the k skipped frames plus the current frame; the first k are the filled
positions, the last one is the prior used for association.

  default  KF steps once per update (original ByteTrack), no filled positions
  kf       gap-aware KF: k + 1 predict steps; positions after steps 1..k are the filled positions
  kf_q1    same as kf with ByteTrack's Q (q_scale = 1): sensitivity run, reported separately (D-100)
  cv       least-squares velocity over the last w observations (75-frame window), from x(t_last)
  lstm/tlstm  MotionPredictor interface; R2 stub falls back to the gap-aware KF
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from tatrack.baselines.cv import last_w_observations, ls_velocity

MOTIONS = ("default", "kf", "kf_q1", "cv", "lstm", "tlstm")
SENSITIVITY_MOTIONS = ("kf_q1",)   # reported separately, never in the statistical tests


class TrackHistory:
    """Observed box centers of one track (associated detections only; filled positions never enter)."""

    def __init__(self, maxlen: int = 256):
        self.frames: deque[int] = deque(maxlen=maxlen)
        self.xy: deque[np.ndarray] = deque(maxlen=maxlen)
        self.first_frame: int | None = None

    def add(self, frame: int, xy: np.ndarray) -> None:
        if self.frames and frame <= self.frames[-1]:
            raise ValueError(f"Observation frame {frame} not after {self.frames[-1]}")
        self.first_frame = frame if self.first_frame is None else self.first_frame
        self.frames.append(int(frame))
        self.xy.append(np.asarray(xy, dtype=np.float64).copy())

    def __len__(self) -> int:
        return len(self.frames)

    @property
    def last_frame(self) -> int:
        return self.frames[-1]

    @property
    def last_xy(self) -> np.ndarray:
        return self.xy[-1]

    def span(self) -> int:
        """Frames from the first observation to the last one, both included."""
        return 0 if self.first_frame is None else self.last_frame - self.first_frame + 1

    def window(self, length: int) -> tuple[np.ndarray, np.ndarray]:
        """Frames last-length+1 .. last: (xy [length, 2] forward-filled, observed [length] = delta).

        Leading frames before the first observation in the window take the first observed position
        with observed = False (D-79).
        """
        start = self.last_frame - length + 1
        obs = np.zeros(length, dtype=bool)
        xy = np.full((length, 2), np.nan)
        for f, p in zip(self.frames, self.xy):
            if f >= start:
                obs[f - start], xy[f - start] = True, p
        first = int(np.argmax(obs))
        xy[:first] = xy[first]
        for i in range(first + 1, length):
            if not obs[i]:
                xy[i] = xy[i - 1]
        return xy, obs


class MotionModel(ABC):
    """Position source for the KF prior during and after gaps."""

    name: str = "base"
    gap_aware: bool = True     # KF predicts k + 1 times per update (False: once, like ByteTrack)

    @abstractmethod
    def positions(self, history: TrackHistory, frames: np.ndarray, kf_xy: np.ndarray) -> np.ndarray:
        """Centers [len(frames), 2] for `frames`; kf_xy are the KF positions at the same frames."""

    def stats(self) -> dict[str, Any]:
        return {}


class DefaultMotion(MotionModel):
    """Original ByteTrack: one KF step per update, whatever the number of skipped frames."""

    name, gap_aware = "default", False

    def positions(self, history: TrackHistory, frames: np.ndarray, kf_xy: np.ndarray) -> np.ndarray:
        return kf_xy


class GapKFMotion(MotionModel):
    """Gap-aware KF: the positions after predict steps 1..k+1."""

    def __init__(self, name: str = "kf"):
        self.name = name

    def positions(self, history: TrackHistory, frames: np.ndarray, kf_xy: np.ndarray) -> np.ndarray:
        return kf_xy


def cv_velocity(history: TrackHistory, w: int, history_len: int) -> np.ndarray:
    """LS slope (px/frame) over the last w observations inside the history_len window (RM1 code, D-50)."""
    xy, obs = history.window(history_len)
    sel = last_w_observations(obs[None], w)
    return ls_velocity(xy[None], sel)[0]


class CVMotion(MotionModel):
    """Gap-aware CV: x(t_last) + v * (frame - t_last)."""

    name = "cv"

    def __init__(self, w: int, history_len: int = 75):
        self.w, self.history_len = int(w), int(history_len)

    def positions(self, history: TrackHistory, frames: np.ndarray, kf_xy: np.ndarray) -> np.ndarray:
        v = cv_velocity(history, self.w, self.history_len)
        return history.last_xy[None, :] + v[None, :] * (frames - history.last_frame)[:, None]


class MotionPredictor(MotionModel):
    """Interface for learned predictors (LSTM, T-LSTM).

    The input is the track's observation window of H frames ending at its last observation
    (`TrackHistory.window`: forward-filled positions and delta = observed). While the track spans
    fewer than H frames, the gap-aware KF positions are used instead. Counts of both cases are kept.
    """

    def __init__(self, name: str, history: int):
        self.name, self.H = name, int(history)
        self.n_model = 0
        self.n_fallback = 0

    def ready(self, history: TrackHistory) -> bool:
        return history.span() >= self.H

    def positions(self, history: TrackHistory, frames: np.ndarray, kf_xy: np.ndarray) -> np.ndarray:
        if not self.ready(history):
            self.n_fallback += 1
            return kf_xy
        self.n_model += 1
        return self.model_positions(history, frames)

    @abstractmethod
    def model_positions(self, history: TrackHistory, frames: np.ndarray) -> np.ndarray:
        """Model output at `frames` (all after history.last_frame, at most 75 steps ahead)."""

    def stats(self) -> dict[str, Any]:
        total = self.n_model + self.n_fallback
        return {"n_model": self.n_model, "n_fallback_kf": self.n_fallback,
                "share_model": self.n_model / total if total else None}


class LearnedStub(MotionPredictor):
    """R2 placeholder: refuses to predict once the history is long enough (implemented in R5)."""

    def model_positions(self, history: TrackHistory, frames: np.ndarray) -> np.ndarray:
        raise NotImplementedError(f"{self.name}: learned motion is implemented in phase R5.")


def load_selected(path: Path) -> dict[str, Any]:
    """configs/selected.yaml from a real validation selection; no fallback values."""
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Copy the Fase F selection made after retraining (Drive) to this path. "
            "Motions kf, cv, lstm and tlstm need it; there are no fallback values.")
    sel = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if sel.get("split") != "val" or sel.get("debug", True):
        raise ValueError(f"{path} is not a real validation selection (split={sel.get('split')}, "
                         f"debug={sel.get('debug')}).")
    return sel["selected"]


def build_motion(motion: str, selected_path: Path, cv_history_len: int) -> tuple[MotionModel, float]:
    """(motion model, KF q_scale). default and kf_q1 use ByteTrack's Q (q = 1); all others the selected q."""
    if motion not in MOTIONS:
        raise ValueError(f"motion must be one of {MOTIONS}")
    if motion == "default":
        return DefaultMotion(), 1.0
    if motion == "kf_q1":
        return GapKFMotion("kf_q1"), 1.0
    sel = load_selected(selected_path)
    q = float(sel["kf_gap"]["value"])
    if motion == "kf":
        return GapKFMotion(), q
    if motion == "cv":
        return CVMotion(int(sel["cv_gap"]["value"]), cv_history_len), q
    return LearnedStub(motion, int(sel[motion]["history"])), q
