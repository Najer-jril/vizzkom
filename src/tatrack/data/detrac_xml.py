"""Parse UA-DETRAC XML annotations into per-split trajectory tables.

Output columns (tracks): seq, track_id, seg_id, frame, cx, cy, w, h, in_ignored.
cx, cy are box centers in pixels. A track whose annotated frames are not
consecutive is split into segments (seg_id 0, 1, ...) at every break.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from lxml import etree

from tatrack.utils.config import (Config, data_root, default_data_config_path, figures_dir, load_config,
                                  processed_dir)

SPLITS = ("train", "val", "test")
TRACK_COLUMNS = ["seq", "track_id", "seg_id", "frame", "cx", "cy", "w", "h", "in_ignored"]
IGNORED_COLUMNS = ["seq", "left", "top", "width", "height"]


def box_center(left: np.ndarray, top: np.ndarray, w: np.ndarray, h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Center of a (left, top, width, height) box."""
    return left + w / 2.0, top + h / 2.0


def parse_sequence_xml(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parse one sequence XML into (boxes, ignored_regions) without segmentation."""
    root = etree.parse(str(path)).getroot()
    seq = root.get("name") or path.stem

    ignored = [
        (seq, float(b.get("left")), float(b.get("top")), float(b.get("width")), float(b.get("height")))
        for b in root.iterfind("ignored_region/box")
    ]
    rows = []
    for frame in root.iterfind("frame"):
        num = int(frame.get("num"))
        for tgt in frame.iterfind("target_list/target"):
            b = tgt.find("box")
            rows.append((int(tgt.get("id")), num, float(b.get("left")), float(b.get("top")),
                         float(b.get("width")), float(b.get("height"))))

    arr = np.array(rows, dtype=np.float64).reshape(-1, 6)
    cx, cy = box_center(arr[:, 2], arr[:, 3], arr[:, 4], arr[:, 5])
    boxes = pd.DataFrame({
        "seq": seq,
        "track_id": arr[:, 0].astype(np.int32),
        "frame": arr[:, 1].astype(np.int32),
        "cx": cx, "cy": cy, "w": arr[:, 4], "h": arr[:, 5],
    })
    return boxes, pd.DataFrame(ignored, columns=IGNORED_COLUMNS)


def max_frame_number(path: Path) -> int:
    """Largest <frame num> in a sequence XML (= number of frames of the sequence)."""
    return max(int(el.get("num")) for _, el in etree.iterparse(str(path), events=("end",), tag="frame"))


def assign_segments(df: pd.DataFrame) -> pd.DataFrame:
    """Sort by (seq, track_id, frame) and add seg_id; a new segment starts at every frame gap."""
    df = df.sort_values(["seq", "track_id", "frame"], kind="stable").reset_index(drop=True)
    new_track = (df["seq"] != df["seq"].shift()) | (df["track_id"] != df["track_id"].shift())
    gap = df["frame"].diff() != 1
    starts = (new_track | gap).astype(np.int32)
    df["seg_id"] = (starts.groupby([df["seq"], df["track_id"]]).cumsum() - 1).astype(np.int32)
    return df


def flag_ignored(boxes: pd.DataFrame, ignored: pd.DataFrame) -> np.ndarray:
    """True where the box center lies inside any ignored region of its sequence (edges inclusive)."""
    flags = np.zeros(len(boxes), dtype=bool)
    for seq, regions in ignored.groupby("seq"):
        idx = np.flatnonzero(boxes["seq"].to_numpy() == seq)
        if idx.size == 0:
            continue
        cx = boxes["cx"].to_numpy()[idx, None]
        cy = boxes["cy"].to_numpy()[idx, None]
        l, t = regions["left"].to_numpy()[None], regions["top"].to_numpy()[None]
        r, b = l + regions["width"].to_numpy()[None], t + regions["height"].to_numpy()[None]
        flags[idx] = ((cx >= l) & (cx <= r) & (cy >= t) & (cy <= b)).any(axis=1)
    return flags


def parse_sequences(xml_paths: list[Path]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parse several sequence XMLs into one segmented, flagged track table plus ignored regions."""
    parsed = [parse_sequence_xml(p) for p in xml_paths]
    boxes = pd.concat([b for b, _ in parsed], ignore_index=True)
    ignored = pd.concat([i for _, i in parsed], ignore_index=True)
    dup = boxes.duplicated(["seq", "track_id", "frame"])
    if dup.any():
        raise ValueError(f"{int(dup.sum())} duplicate (seq, track_id, frame) rows in annotations")
    tracks = assign_segments(boxes)
    tracks["in_ignored"] = flag_ignored(tracks, ignored)
    return tracks[TRACK_COLUMNS], ignored


def xml_dir_for_split(cfg: Config, split: str) -> Path:
    """Official XML folder for a split (train/val come from the official train set)."""
    key = "test_xml_dir" if split == "test" else "train_xml_dir"
    return data_root(cfg) / cfg["annotations"][key]


def split_sequences(cfg: Config, split: str) -> list[str]:
    """Sequence names of a split as written in data.yaml."""
    seqs = cfg["split"].get(f"{split}_sequences") or []
    if not seqs:
        raise ValueError(f"No {split}_sequences in config. Run `python -m tatrack.data.split` first.")
    return list(seqs)


def tracks_path(cfg: Config, split: str) -> Path:
    """Parquet path of a split's track table."""
    return processed_dir(cfg) / f"tracks_{split}.parquet"


def ignored_path(cfg: Config, split: str) -> Path:
    """Parquet path of a split's ignored regions."""
    return processed_dir(cfg) / f"ignored_{split}.parquet"


def build_split(cfg: Config, split: str) -> pd.DataFrame:
    """Parse a split from XML and save tracks + ignored regions to parquet."""
    xml_dir = xml_dir_for_split(cfg, split)
    paths = [xml_dir / f"{s}.xml" for s in split_sequences(cfg, split)]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing XML files: {missing}")
    tracks, ignored = parse_sequences(paths)
    out = tracks_path(cfg, split)
    out.parent.mkdir(parents=True, exist_ok=True)
    tracks.to_parquet(out, index=False)
    ignored.to_parquet(ignored_path(cfg, split), index=False)
    return tracks


def load_split(cfg: Config, split: str, rebuild: bool = False) -> pd.DataFrame:
    """Load a split's track table from parquet, building it from XML if needed."""
    path = tracks_path(cfg, split)
    if rebuild or not path.exists():
        return build_split(cfg, split)
    return pd.read_parquet(path)


def main() -> None:
    """CLI: parse XML for all splits and write parquet files."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--config", type=Path, default=default_data_config_path())
    parser.add_argument("--no-plots", action="store_true", help="skip figures")
    args = parser.parse_args()
    cfg = load_config(args.config)
    tracks = {}
    for split in SPLITS:
        t = tracks[split] = build_split(cfg, split)
        n_traj = t.groupby(["seq", "track_id", "seg_id"]).ngroups
        print(f"{split}: {t['seq'].nunique()} seqs, {len(t)} boxes, {n_traj} trajectories -> {tracks_path(cfg, split)}")
    if not args.no_plots:
        from tatrack.viz.data_plots import plot_tracks
        video = cfg["video"]
        for p in plot_tracks(tracks, video["width"], video["height"], figures_dir(cfg, "tracks")):
            print(f"Figure: {p}")


if __name__ == "__main__":
    main()
