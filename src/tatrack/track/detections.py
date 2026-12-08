"""Minimal detection container with the attributes BYTETracker 8.4.194 reads.

BYTETracker uses `conf`, `cls`, `xywh` (and `xyxy` only with GMC), boolean indexing and `len`.
It checks `hasattr(results, "xywhr")` to detect oriented boxes, so this class must not define it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Detections:
    """Boxes of one frame. xyxy [N, 4] in pixels, conf [N], cls [N]."""

    xyxy: np.ndarray
    conf: np.ndarray
    cls: np.ndarray

    def __len__(self) -> int:
        return len(self.conf)

    def __getitem__(self, idx: np.ndarray) -> Detections:
        return Detections(self.xyxy[idx], self.conf[idx], self.cls[idx])

    @property
    def xywh(self) -> np.ndarray:
        """Center x, center y, width, height."""
        wh = self.xyxy[:, 2:4] - self.xyxy[:, 0:2]
        return np.concatenate([self.xyxy[:, 0:2] + wh / 2, wh], axis=1)

    @staticmethod
    def empty() -> Detections:
        return Detections(np.zeros((0, 4)), np.zeros(0), np.zeros(0))

    @staticmethod
    def from_xywh(xywh: np.ndarray, conf: np.ndarray, cls: np.ndarray | None = None) -> Detections:
        """Build from center boxes (tests and synthetic scenarios)."""
        xywh = np.asarray(xywh, dtype=np.float64).reshape(-1, 4)
        xyxy = np.concatenate([xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2], axis=1)
        conf = np.asarray(conf, dtype=np.float64).reshape(-1)
        return Detections(xyxy, conf, np.zeros(len(conf)) if cls is None else np.asarray(cls))


def split_by_frame(df: pd.DataFrame) -> dict[int, Detections]:
    """Cached detections (frame, x1, y1, x2, y2, conf, cls) grouped per frame."""
    out: dict[int, Detections] = {}
    for frame, g in df.groupby("frame", sort=True):
        out[int(frame)] = Detections(g[["x1", "y1", "x2", "y2"]].to_numpy(np.float64),
                                     g["conf"].to_numpy(np.float64), g["cls"].to_numpy(np.float64))
    return out
