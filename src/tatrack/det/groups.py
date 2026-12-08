"""Sequence groups for RM2 reporting (D-91): detector-unseen vs detector-seen, minus excluded sequences."""

from __future__ import annotations

from tatrack.utils.config import Config

UNSEEN, SEEN = "unseen", "seen"


def is_excluded(det_cfg: Config, seq: str) -> bool:
    """True for sequences that must not enter any RM2 number or demo."""
    return seq in set(det_cfg.get("rm2_excluded_sequences") or [])


def detector_group(det_cfg: Config, seq: str) -> str:
    """'seen' if the detector was trained on the sequence, else 'unseen'."""
    return SEEN if seq in set(det_cfg.get("detector_seen_sequences") or []) else UNSEEN


def rm2_sequences(det_cfg: Config, seqs: list[str]) -> list[str]:
    """`seqs` without the excluded ones, order kept."""
    return [s for s in seqs if not is_excluded(det_cfg, s)]


def require_included(det_cfg: Config, seq: str) -> None:
    """Raise for an excluded sequence (demo and RM2 CLIs call this)."""
    if is_excluded(det_cfg, seq):
        raise ValueError(f"{seq} is in rm2_excluded_sequences (configs/detector.yaml); not used for RM2.")


def group_map(det_cfg: Config, seqs: list[str]) -> dict[str, list[str]]:
    """{'unseen': [...], 'seen': [...]} over the non-excluded sequences."""
    out: dict[str, list[str]] = {UNSEEN: [], SEEN: []}
    for s in rm2_sequences(det_cfg, seqs):
        out[detector_group(det_cfg, s)].append(s)
    return out
