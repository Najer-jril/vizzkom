"""Detection cache: frame numbering, table format, timing, metadata and the test lock."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tatrack.det.cache import (DET_COLUMNS, SplitLockedError, detect_sequence, frame_number, list_frames,
                               load_detections, update_metadata)


def fake_predict(images: list[np.ndarray]):
    """Two boxes per image; the second box carries the image's fill value as its score."""
    out = []
    for img in images:
        v = float(img[0, 0, 0]) / 100.0
        boxes = np.array([[10, 20, 30, 40], [100, 110, 150, 170]], dtype=np.float32)
        out.append((boxes, np.array([0.9, v], dtype=np.float32), np.zeros(2, dtype=np.float32), 4.0))
    return out


def test_frame_number_and_sorting(tmp_path: Path) -> None:
    for n in (10, 2, 1):
        (tmp_path / f"img{n:05d}.jpg").touch()
    assert frame_number(Path("img00042.jpg")) == 42
    assert [f for f, _ in list_frames(tmp_path)] == [1, 2, 10]
    with pytest.raises(ValueError):
        frame_number(Path("frame_1.jpg"))


@pytest.mark.parametrize("batch", [1, 2, 3])
def test_detect_sequence_rows(batch: int) -> None:
    frames = [(f, Path(f"img{f:05d}.jpg")) for f in (1, 2, 3)]
    read = lambda p: np.full((4, 4, 3), frame_number(p), dtype=np.uint8)  # noqa: E731
    df, model_ms, wall_ms = detect_sequence(frames, fake_predict, batch=batch, read=read)
    assert list(df.columns) == DET_COLUMNS
    assert df["frame"].tolist() == [1, 1, 2, 2, 3, 3]
    assert np.allclose(df.loc[df["x1"] == 100, "conf"], [0.01, 0.02, 0.03])
    assert len(model_ms) == len(wall_ms) == 3


def test_metadata_refuses_changed_detector(tmp_path: Path) -> None:
    common = {"weights_sha256": "a", "imgsz": 640, "det_min_conf": 0.01, "nms_iou": 0.7, "max_det": 300,
              "ultralytics": "8.4.194"}
    update_metadata(tmp_path, common, "MVI_1", {"n_frames": 3})
    meta = update_metadata(tmp_path, common, "MVI_2", {"n_frames": 4})
    assert set(meta["sequences"]) == {"MVI_1", "MVI_2"}
    assert json.loads((tmp_path / "metadata.json").read_text())["sequences"]["MVI_2"]["n_frames"] == 4
    with pytest.raises(ValueError):
        update_metadata(tmp_path, {**common, "imgsz": 1280}, "MVI_3", {})


def test_test_split_is_locked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    cfg = {"output_subdir": "detections", "data": {"data_root": str(tmp_path), "_config_path": str(tmp_path / "x")}}
    for split in ("val", "test"):
        (tmp_path / "detections" / split).mkdir(parents=True)
        pd.DataFrame({c: [1] for c in DET_COLUMNS}).to_parquet(tmp_path / "detections" / split / "MVI_1.parquet")
    assert len(load_detections(cfg, "val", "MVI_1")) == 1
    with pytest.raises(SplitLockedError):
        load_detections(cfg, "test", "MVI_1")
    assert len(load_detections(cfg, "test", "MVI_1", allow_test=True)) == 1


def test_weights_hash_is_enforced(tmp_path: Path) -> None:
    from tatrack.det.cache import check_weights, sha256_file

    w = tmp_path / "w.pt"
    w.write_bytes(b"weights")
    assert check_weights(w, sha256_file(w)) == sha256_file(w)
    with pytest.raises(ValueError, match="mismatch"):
        check_weights(w, "0" * 64)
    with pytest.raises(ValueError, match="no weights_sha256"):
        check_weights(w, None)
    with pytest.raises(FileNotFoundError):
        check_weights(tmp_path / "missing.pt", "0" * 64)


def test_report_groups_exclude_sequences() -> None:
    from tatrack.det.groups import group_map, require_included, rm2_sequences

    cfg = {"detector_seen_sequences": ["B", "C"], "rm2_excluded_sequences": ["C"]}
    assert group_map(cfg, ["A", "B", "C", "D"]) == {"unseen": ["A", "D"], "seen": ["B"]}
    assert rm2_sequences(cfg, ["C", "A"]) == ["A"]
    with pytest.raises(ValueError):
        require_included(cfg, "C")
