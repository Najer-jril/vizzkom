"""Detection cache for RM2 (subbab 3.3.3, 3.5.2): YOLO once per sequence, on every frame.

Run: python -m tatrack.det.cache --split val [--seqs MVI_20012 MVI_39781] [--config configs/detector.yaml]
Outputs (in ${DATA_ROOT}/<output_subdir>/<split>/):
  <seq>.parquet   raw detections with conf >= det_min_conf: frame, x1, y1, x2, y2, conf, cls
                  (frame = XML frame number, img00001.jpg = frame 1; pixels of the original 960x540 image)
  metadata.json   Ultralytics version, weights sha256, imgsz, thresholds, per-sequence frame counts and
                  per-frame time (median, p95) with the device
  config.yaml, runinfo.json
No mask is applied here; frames lost to the simulated channel are skipped at tracking time.
Test detections may be created, but only tatrack.eval.eval_final may read them (`load_detections`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tatrack.data.detrac_xml import split_sequences
from tatrack.det.groups import detector_group, group_map
from tatrack.utils.config import Config, apply_overrides, data_root, load_config, project_root, resolve_path
from tatrack.utils.runinfo import TRACKED_PACKAGES, package_versions, save_run_info
from tatrack.utils.seed import set_seed

DEFAULT_CONFIG = Path("configs/detector.yaml")
WEIGHTS_ENV = "TATRACK_DETECTOR_WEIGHTS"
IMAGES_ENV = "TATRACK_IMAGES_ROOT"
DET_COLUMNS = ["frame", "x1", "y1", "x2", "y2", "conf", "cls"]
DET_PACKAGES = (*TRACKED_PACKAGES, "ultralytics", "opencv-python", "lap", "torchvision")
SPLITS = ("val", "test")
FRAME_RE = re.compile(r"img(\d+)$")

# One frame's detections: boxes [N, 4] xyxy, conf [N], cls [N], model time in ms (pre + inference + post).
FrameDets = tuple[np.ndarray, np.ndarray, np.ndarray, float]
PredictFn = Callable[[list[np.ndarray]], list[FrameDets]]
ReadFn = Callable[[Path], np.ndarray]


class SplitLockedError(PermissionError):
    """Raised when anything but the locked final evaluation reads test detections."""


def load_det_config(path: Path, overrides: list[str] | None = None) -> Config:
    """Detector config with the data config attached under `data`."""
    cfg = apply_overrides(load_config(path), overrides or [])
    cfg["data"] = load_config(resolve_path(cfg, cfg["data_config"]))
    return cfg


def _under_data_root(cfg: Config, value: str | Path) -> Path:
    p = Path(value).expanduser()
    return p if p.is_absolute() else (data_root(cfg["data"]) / p).resolve()


def weights_path(cfg: Config) -> Path:
    """Detector weights: TATRACK_DETECTOR_WEIGHTS, else `weights` relative to DATA_ROOT."""
    env = os.environ.get(WEIGHTS_ENV)
    return Path(env).expanduser().resolve() if env else _under_data_root(cfg, cfg["weights"])


def images_root(cfg: Config) -> Path:
    """Image root: TATRACK_IMAGES_ROOT, else `images_root`, else ${DATA_ROOT}/DETRAC-Images."""
    env = os.environ.get(IMAGES_ENV)
    if env:
        return Path(env).expanduser().resolve()
    return _under_data_root(cfg, cfg.get("images_root") or "DETRAC-Images")


def cache_dir(cfg: Config, split: str) -> Path:
    """${DATA_ROOT}/<output_subdir>/<split>."""
    return data_root(cfg["data"]) / cfg["output_subdir"] / split


def frame_number(path: Path) -> int:
    """XML frame number from an image name: img00001.jpg -> 1."""
    m = FRAME_RE.search(path.stem)
    if not m:
        raise ValueError(f"Not a DETRAC frame name: {path.name}")
    return int(m.group(1))


def list_frames(seq_dir: Path, pattern: str = "img*.jpg") -> list[tuple[int, Path]]:
    """(frame number, path) for every image of a sequence, sorted by frame number."""
    frames = sorted((frame_number(p), p) for p in seq_dir.glob(pattern))
    if not frames:
        raise FileNotFoundError(f"No images matching {pattern} in {seq_dir}")
    numbers = [f for f, _ in frames]
    if len(set(numbers)) != len(numbers):
        raise ValueError(f"Duplicate frame numbers in {seq_dir}")
    return frames


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    """Hex sha256 of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def ultralytics_device(preference: str) -> str:
    """Device string for Ultralytics: '0' (first CUDA GPU), 'mps' or 'cpu'."""
    if preference != "auto":
        return preference
    from tatrack.utils.device import get_device

    kind = get_device("auto").type
    return "0" if kind == "cuda" else kind


def yolo_predict_fn(model: Any, cfg: Config, device: str) -> PredictFn:
    """Wrap an Ultralytics YOLO model as a PredictFn with the configured thresholds."""
    kwargs = {"imgsz": cfg["imgsz"], "conf": cfg["det_min_conf"], "iou": cfg["nms_iou"], "max_det": cfg["max_det"],
              "classes": cfg.get("classes"), "device": device, "verbose": False}
    if cfg.get("half", False):  # passed only when on: Ultralytics 8.4.194 warns that `half` is deprecated
        kwargs["half"] = True

    def predict(images: list[np.ndarray]) -> list[FrameDets]:
        out = []
        for r in model.predict(images, **kwargs):
            b = r.boxes
            out.append((b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy(), float(sum(r.speed.values()))))
        return out

    return predict


def read_bgr(path: Path) -> np.ndarray:
    """Read an image as BGR uint8 (the layout Ultralytics expects for numpy input)."""
    import cv2

    img = cv2.imread(str(path))
    if img is None:
        raise OSError(f"Cannot read image {path}")
    return img


def frame_table(frame: int, dets: FrameDets) -> pd.DataFrame:
    """Detections of one frame as rows of DET_COLUMNS."""
    boxes, conf, cls, _ = dets
    return pd.DataFrame({"frame": np.full(len(conf), frame, dtype=np.int32),
                         "x1": boxes[:, 0], "y1": boxes[:, 1], "x2": boxes[:, 2], "y2": boxes[:, 3],
                         "conf": conf, "cls": cls}).astype({c: np.float32 for c in DET_COLUMNS[1:6]} | {"cls": np.int16})


def detect_sequence(frames: list[tuple[int, Path]], predict: PredictFn, batch: int = 1,
                    read: ReadFn = read_bgr) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Run `predict` on every frame. Returns (detections, model ms per frame, wall ms per frame)."""
    tables, model_ms, wall_ms = [], [], []
    for start in range(0, len(frames), batch):
        chunk = frames[start:start + batch]
        t0 = time.perf_counter()
        results = predict([read(p) for _, p in chunk])
        wall = 1000.0 * (time.perf_counter() - t0) / len(chunk)
        for (frame, _), dets in zip(chunk, results, strict=True):
            tables.append(frame_table(frame, dets))
            model_ms.append(dets[3])
            wall_ms.append(wall)
    df = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(columns=DET_COLUMNS)
    return df[DET_COLUMNS], np.asarray(model_ms), np.asarray(wall_ms)


def timing_summary(ms: np.ndarray) -> dict[str, float]:
    """Median, p95 and mean of per-frame times in ms."""
    return {"median_ms": float(np.median(ms)), "p95_ms": float(np.percentile(ms, 95)), "mean_ms": float(np.mean(ms))}


def write_parquet_atomic(df: pd.DataFrame, path: Path) -> None:
    """Write via a temporary file and rename, so a killed run never leaves a half-written cache."""
    tmp = path.with_suffix(".parquet.tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)


def update_metadata(out_dir: Path, common: dict[str, Any], seq: str, entry: dict[str, Any]) -> dict[str, Any]:
    """Merge one sequence entry into metadata.json. Refuses when the detector setup changed."""
    path = out_dir / "metadata.json"
    meta = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {**common, "sequences": {}}
    for key in ("weights_sha256", "imgsz", "det_min_conf", "nms_iou", "max_det", "ultralytics"):
        if meta.get(key) != common[key]:
            raise ValueError(f"{path}: {key} is {meta.get(key)!r}, this run uses {common[key]!r}. "
                             f"Use a new output_subdir.")
    meta["sequences"][seq] = entry
    path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def check_weights(weights: Path, expected: str | None) -> str:
    """sha256 of the weights; raises when it differs from the configured `weights_sha256`."""
    if not weights.exists():
        raise FileNotFoundError(f"Detector weights not found: {weights} (set `weights` or {WEIGHTS_ENV})")
    digest = sha256_file(weights)
    if not expected:
        raise ValueError("configs/detector.yaml has no weights_sha256; refusing to run with unverified weights.")
    if digest != expected:
        raise ValueError(f"Weights sha256 mismatch for {weights}: got {digest}, config expects {expected}.")
    return digest


def annotate_metadata(out_dir: Path, cfg: Config, split: str) -> dict[str, Any]:
    """Write the detector-seen flag per sequence, the report groups (D-91) and the timing note."""
    path = out_dir / "metadata.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    for seq, entry in meta["sequences"].items():
        entry["detector_seen"] = detector_group(cfg, seq) == "seen"
        entry["rm2_excluded"] = seq in set(cfg.get("rm2_excluded_sequences") or [])
    meta["report_groups"] = group_map(cfg, split_sequences(cfg["data"], split))
    meta["rm2_excluded_sequences"] = list(cfg.get("rm2_excluded_sequences") or [])
    meta["timing_note"] = cfg.get("timing_note")
    path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def common_metadata(cfg: Config, split: str, weights: Path, digest: str, device: str) -> dict[str, Any]:
    """Fields shared by every sequence of one cache folder."""
    versions = package_versions(DET_PACKAGES)
    return {"split": split, "weights": str(weights), "weights_sha256": digest,
            "ultralytics": versions["ultralytics"], "torch": versions["torch"], "imgsz": cfg["imgsz"],
            "det_min_conf": cfg["det_min_conf"], "nms_iou": cfg["nms_iou"], "max_det": cfg["max_det"],
            "classes": cfg.get("classes"), "half": cfg.get("half", False), "batch": cfg["batch"],
            "device": device, "columns": DET_COLUMNS, "coords": "xyxy, original image pixels",
            "frame_index": "XML frame number (img00001.jpg = 1)"}


def load_detections(cfg: Config, split: str, seq: str, *, allow_test: bool = False) -> pd.DataFrame:
    """Read one cached sequence. Test is locked: only tatrack.eval.eval_final passes allow_test=True."""
    if split == "test" and not allow_test:
        raise SplitLockedError("Test detections are read only by tatrack.eval.eval_final.")
    return pd.read_parquet(cache_dir(cfg, split) / f"{seq}.parquet")


def load_yolo(weights: Path) -> Any:
    """Load the YOLO model (import deferred so the rest of the package works without Ultralytics)."""
    from ultralytics import YOLO

    return YOLO(str(weights))


def cache_sequence(cfg: Config, seq: str, predict: PredictFn, out_dir: Path) -> dict[str, Any]:
    """Detect one sequence, write <seq>.parquet, return its metadata entry."""
    frames = list_frames(images_root(cfg) / seq, cfg.get("image_glob", "img*.jpg"))
    for _ in range(cfg.get("warmup", 0)):
        predict([read_bgr(frames[0][1])])
    t0 = time.perf_counter()
    df, model_ms, wall_ms = detect_sequence(frames, predict, cfg["batch"])
    write_parquet_atomic(df, out_dir / f"{seq}.parquet")
    return {"n_frames": len(frames), "first_frame": frames[0][0], "last_frame": frames[-1][0],
            "n_detections": len(df), "n_detections_conf_ge_0.5": int((df["conf"] >= 0.5).sum()),
            "model_time": timing_summary(model_ms), "wall_time_incl_read": timing_summary(wall_ms),
            "total_s": time.perf_counter() - t0}


def run(cfg: Config, split: str, seqs: list[str] | None, overwrite: bool) -> Path:
    """Cache every requested sequence of a split. Existing parquet files are skipped unless overwrite."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    known = split_sequences(cfg["data"], split)
    seqs = seqs or known
    unknown = sorted(set(seqs) - set(known))
    if unknown:
        raise ValueError(f"Not in the {split} split: {unknown}")
    set_seed(cfg["seed"])
    out_dir = cache_dir(cfg, split)
    out_dir.mkdir(parents=True, exist_ok=True)
    weights, device = weights_path(cfg), ultralytics_device(cfg.get("device", "auto"))
    digest = check_weights(weights, cfg.get("weights_sha256"))
    predict = yolo_predict_fn(load_yolo(weights), cfg, device)
    common = common_metadata(cfg, split, weights, digest, device)
    save_run_info(out_dir, cfg, project_root(cfg))
    for seq in seqs:
        if (out_dir / f"{seq}.parquet").exists() and not overwrite:
            print(f"{seq}: exists, skipped")
            continue
        entry = cache_sequence(cfg, seq, predict, out_dir)
        update_metadata(out_dir, common, seq, entry)
        print(f"{seq}: {entry['n_frames']} frames, {entry['n_detections']} detections, "
              f"model {entry['model_time']['median_ms']:.1f} ms/frame (p95 {entry['model_time']['p95_ms']:.1f}) "
              f"on {device}")
    if (out_dir / "metadata.json").exists():
        annotate_metadata(out_dir, cfg, split)
    return out_dir


def main() -> None:
    """CLI: cache raw YOLO detections for a split (val or test)."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--split", required=True, choices=SPLITS)
    parser.add_argument("--seqs", nargs="*", default=None, help="subset of the split (default: all)")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--overwrite", action="store_true", help="recompute sequences that are already cached")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides")
    args = parser.parse_args()
    out = run(load_det_config(args.config, args.set), args.split, args.seqs, args.overwrite)
    print(f"cache: {out}")


if __name__ == "__main__":
    main()
