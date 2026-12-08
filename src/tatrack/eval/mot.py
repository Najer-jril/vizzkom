"""IDF1, IDSW and Frag with TrackEval (CLEAR + Identity, IoU threshold 0.5) on received frames only.

The data dict is built directly (no TrackEval dataset class, so no file round trip): per received frame,
GT ids, tracker ids and the IoU matrix. Ids are re-indexed to 0..n-1 as TrackEval requires.
Boxes are (frame, id, left, top, w, h). Ignored-region filtering happens before this module.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from trackeval.metrics import CLEAR, Identity

BOX_COLUMNS = ["frame", "id", "left", "top", "w", "h"]
REPORTED = ["IDF1", "IDP", "IDR", "IDTP", "IDFP", "IDFN", "IDSW", "Frag", "MOTA", "CLR_TP", "CLR_FN", "CLR_FP"]


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU [len(a), len(b)] for ltwh boxes."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ax2, ay2 = a[:, 0] + a[:, 2], a[:, 1] + a[:, 3]
    bx2, by2 = b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = np.clip(np.minimum(ax2[:, None], bx2[None]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(ay2[:, None], by2[None]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = iw * ih
    union = (a[:, 2] * a[:, 3])[:, None] + (b[:, 2] * b[:, 3])[None] - inter
    return np.where(union > 0, inter / np.where(union > 0, union, 1.0), 0.0)


def _index(ids: pd.Series) -> dict[int, int]:
    return {int(v): i for i, v in enumerate(sorted(ids.unique()))}


def trackeval_data(gt: pd.DataFrame, tr: pd.DataFrame, frames: np.ndarray) -> dict[str, Any]:
    """TrackEval sequence dict over `frames` (received frames, in order)."""
    gmap, tmap = _index(gt["id"]), _index(tr["id"])
    g_by, t_by = dict(tuple(gt.groupby("frame"))), dict(tuple(tr.groupby("frame")))
    empty = gt.iloc[:0]
    data: dict[str, Any] = {"gt_ids": [], "tracker_ids": [], "similarity_scores": []}
    for f in frames:
        g, t = g_by.get(f, empty), t_by.get(f, empty)
        data["gt_ids"].append(np.array([gmap[int(i)] for i in g["id"]], dtype=int))
        data["tracker_ids"].append(np.array([tmap[int(i)] for i in t["id"]], dtype=int))
        data["similarity_scores"].append(iou_matrix(g[["left", "top", "w", "h"]].to_numpy(float),
                                                    t[["left", "top", "w", "h"]].to_numpy(float)))
    data.update(num_timesteps=len(frames), num_gt_ids=len(gmap), num_tracker_ids=len(tmap),
                num_gt_dets=int(sum(len(x) for x in data["gt_ids"])),
                num_tracker_dets=int(sum(len(x) for x in data["tracker_ids"])))
    return data


def metric_objects(iou_threshold: float) -> tuple[CLEAR, Identity]:
    cfg = {"THRESHOLD": iou_threshold, "PRINT_CONFIG": False}
    return CLEAR(cfg), Identity(cfg)


def sequence_raw(gt: pd.DataFrame, tr: pd.DataFrame, frames: np.ndarray, iou_threshold: float = 0.5) -> dict[str, dict]:
    """Raw TrackEval results {'CLEAR': ..., 'Identity': ...} for one sequence (rows outside `frames` dropped)."""
    keep = set(int(f) for f in frames)
    gt, tr = gt[gt["frame"].isin(keep)], tr[tr["frame"].isin(keep)]
    clear, ident = metric_objects(iou_threshold)
    data = trackeval_data(gt, tr, np.asarray(frames))
    return {"CLEAR": clear.eval_sequence(data), "Identity": ident.eval_sequence(data)}


def combine(raws: list[dict[str, dict]], iou_threshold: float = 0.5) -> dict[str, dict]:
    """TrackEval's own combination over sequences (sums of counts, recomputed ratios)."""
    clear, ident = metric_objects(iou_threshold)
    return {"CLEAR": clear.combine_sequences({str(i): r["CLEAR"] for i, r in enumerate(raws)}),
            "Identity": ident.combine_sequences({str(i): r["Identity"] for i, r in enumerate(raws)})}


def flatten(raw: dict[str, dict]) -> dict[str, float]:
    """The reported fields as plain floats."""
    merged = {**raw["CLEAR"], **raw["Identity"]}
    return {k: float(merged[k]) for k in REPORTED}
