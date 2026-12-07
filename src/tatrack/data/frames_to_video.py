"""Encode UA-DETRAC frame folders (DETRAC-Images/MVI_xxxxx/img%05d.jpg) into one MP4 per sequence.

Videos go to <out_dir>/<split>/MVI_xxxxx.mp4, with split (train/val/test) taken from
the `split` lists in configs/data.yaml. Sequences in no list go to <out_dir>/unsplit/.

Usage:
    python -m tatrack.data.frames_to_video                  # all sequences
    python -m tatrack.data.frames_to_video --seq MVI_20011  # selected sequences
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tatrack.utils.config import data_root, default_data_config_path, load_config

FPS = 25  # UA-DETRAC is recorded at 25 fps


def encode_sequence(seq_dir: Path, out_path: Path, fps: int, crf: int, overwrite: bool) -> str:
    """Run ffmpeg on one sequence folder. Return a short status line."""
    if out_path.exists() and not overwrite:
        return f"skip   {seq_dir.name} (exists)"
    n_frames = len(list(seq_dir.glob("img*.jpg")))
    if n_frames == 0:
        return f"empty  {seq_dir.name}"
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-framerate", str(fps),
        "-start_number", "1",
        "-i", str(seq_dir / "img%05d.jpg"),
        "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(out_path),
    ]
    tmp = out_path.with_suffix(".part.mp4")
    cmd[-1] = str(tmp)
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        tmp.unlink(missing_ok=True)
        return f"FAIL   {seq_dir.name}: {res.stderr.strip()[-300:]}"
    tmp.rename(out_path)
    return f"ok     {seq_dir.name} ({n_frames} frames)"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="data config (default: configs/data.yaml)")
    ap.add_argument("--images-dir", default=None, help="default: <data_root>/DETRAC-Images")
    ap.add_argument("--out-dir", default=None, help="default: <data_root>/DETRAC-Videos")
    ap.add_argument("--seq", nargs="*", default=None, help="sequence names; default all")
    ap.add_argument("--fps", type=int, default=FPS)
    ap.add_argument("--crf", type=int, default=20, help="x264 quality, lower = better (default 20)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg not found on PATH")

    cfg = load_config(args.config or default_data_config_path())
    root = data_root(cfg)
    images_dir = Path(args.images_dir) if args.images_dir else root / "DETRAC-Images"
    out_dir = Path(args.out_dir) if args.out_dir else root / "DETRAC-Videos"
    out_dir.mkdir(parents=True, exist_ok=True)

    seq_dirs = sorted(d for d in images_dir.iterdir() if d.is_dir())
    if args.seq:
        wanted = set(args.seq)
        seq_dirs = [d for d in seq_dirs if d.name in wanted]
        missing = wanted - {d.name for d in seq_dirs}
        if missing:
            raise SystemExit(f"unknown sequences: {sorted(missing)}")

    split_of = {
        name: split
        for split in ("train", "val", "test")
        for name in cfg.get("split", {}).get(f"{split}_sequences", [])
    }
    for split in set(split_of.get(d.name, "unsplit") for d in seq_dirs):
        (out_dir / split).mkdir(exist_ok=True)

    print(f"{len(seq_dirs)} sequences: {images_dir} -> {out_dir}")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [
            pool.submit(encode_sequence, d, out_dir / split_of.get(d.name, "unsplit") / f"{d.name}.mp4", args.fps, args.crf, args.overwrite)
            for d in seq_dirs
        ]
        failed = 0
        for f in futures:
            line = f.result()
            failed += line.startswith("FAIL")
            print(line, flush=True)
    if failed:
        raise SystemExit(f"{failed} sequence(s) failed")


if __name__ == "__main__":
    main()
