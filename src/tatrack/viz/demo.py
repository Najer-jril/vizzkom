"""R4 demo: two tracker configurations side by side on one validation sequence under one mask.

Run: python -m tatrack.viz.demo --seq MVI_39781 --mask ge_heavy_s0 --left default --right kf
Outputs (in <output_dir>/<stamp>_<seq>_<mask>_<left>_vs_<right>/):
  demo.mp4            H.264, 25 fps, every frame 1..N; per panel 960x540, timeline strip below
  summary.csv         per panel: IDF1, IDSW, Frag, MOTA, Ĉ, C, ΔC, E (%), by_filled (+ not reconnected),
                      detector_seen, sensitivity flag, status label
  <side>_<motion>.txt / _fills.parquet / _counted.parquet   tracker outputs behind each panel
  config.yaml, runinfo.json
Received frames show tracker boxes and IDs. Lost frames are darkened with "FRAME HILANG"; a panel whose
motion fills gaps draws the filled positions as dashed boxes and dashed trajectory segments.
The counting line (blocked parts in ignored regions dotted) and per-panel counters are drawn on every frame.
"""

from __future__ import annotations

import argparse
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from tatrack.count.counting import CountLine, count_crossings, gt_positions, tracker_positions
from tatrack.count.lines import load_lines, load_rm2_config
from tatrack.data.detrac_xml import ignored_path, load_split
from tatrack.det.cache import images_root, list_frames, load_detections
from tatrack.det.groups import detector_group, require_included
from tatrack.eval.rm2 import evaluate_sequence
from tatrack.sim.verify_masks import load_split_masks
from tatrack.track.detections import split_by_frame
from tatrack.track.run import load_track_config, make_tracker, received_mask, run_sequence, write_mot
from tatrack.utils.config import Config, apply_overrides, load_config, project_root, resolve_path
from tatrack.utils.runinfo import make_run_dir, save_run_info

DEFAULT_CONFIG = Path("configs/demo.yaml")
RGB = tuple[int, int, int]


def hex_rgb(value: str) -> RGB:
    v = value.lstrip("#")
    return int(v[0:2], 16), int(v[2:4], 16), int(v[4:6], 16)


@dataclass
class Panel:
    """Everything one side of the video needs."""

    side: str
    motion: str
    label: str
    mot: pd.DataFrame
    fills: pd.DataFrame
    counted: pd.DataFrame
    metrics: dict[str, Any]
    q_scale: float
    w: int | None
    sensitivity: bool

    def __post_init__(self) -> None:
        self.boxes = {f: g for f, g in self.mot.groupby("frame")}
        self.filled = {f: g for f, g in self.fills.groupby("frame")}
        pos = tracker_positions(self.mot, self.fills).sort_values(["frame", "track_id"], kind="stable")
        self.pos = pos.reset_index(drop=True)
        self.pos_frames = self.pos["frame"].to_numpy()
        self.count_frames = np.sort(self.counted["frame_to"].to_numpy())
        self.count_filled = np.sort(self.counted.loc[self.counted["by_filled"], "frame_to"].to_numpy())


# ---------------------------------------------------------------- drawing primitives (RGB uint8 images)

def dashed_line(img: np.ndarray, p0: tuple[float, float], p1: tuple[float, float], color: RGB, thick: int,
                dash: int, gap: int) -> int:
    """Draw a dashed segment; returns the number of dashes drawn."""
    a, b = np.asarray(p0, float), np.asarray(p1, float)
    length = float(np.hypot(*(b - a)))
    if length < 1e-6:
        return 0
    n = 0
    for s in np.arange(0.0, length, dash + gap):
        e = min(s + dash, length)
        q0, q1 = a + (b - a) * s / length, a + (b - a) * e / length
        cv2.line(img, tuple(map(int, np.round(q0))), tuple(map(int, np.round(q1))), color, thick, cv2.LINE_AA)
        n += 1
    return n


def dashed_rect(img: np.ndarray, l: float, t: float, w: float, h: float, color: RGB, thick: int,
                dash: int, gap: int) -> None:
    corners = [(l, t), (l + w, t), (l + w, t + h), (l, t + h)]
    for i in range(4):
        dashed_line(img, corners[i], corners[(i + 1) % 4], color, thick, dash, gap)


def draw_count_line(img: np.ndarray, line: CountLine, flash: bool, cfg: Config) -> None:
    """Active parts solid (flash colour right after a count), blocked parts dashed grey."""
    width = img.shape[1]
    y = int(round(line.y))
    c = cfg["colors"]
    blocked = sorted((max(0.0, a), min(float(width), b)) for a, b in line.blocked)
    x = 0.0
    for a, b in blocked + [(float(width), float(width))]:
        if a > x:
            cv2.line(img, (int(x), y), (int(a), y), hex_rgb(c["line_flash"] if flash else c["line"]), 3 if flash else 2)
        if b > a:
            dashed_line(img, (a, y), (b, y), hex_rgb(c["line_blocked"]), 1, 6, 6)
        x = max(x, b)


def id_color(track_id: int, cfg: Config) -> RGB:
    palette = cfg["colors"]["ids"]
    return hex_rgb(palette[int(track_id) % len(palette)])


def draw_trails(img: np.ndarray, panel: Panel, frame: int, cfg: Config) -> None:
    """Trajectory tail per ID over the last `trail_frames`; segments touching a filled position dashed."""
    lo = np.searchsorted(panel.pos_frames, frame - cfg["trail_frames"], side="left")
    hi = np.searchsorted(panel.pos_frames, frame, side="right")
    tail = panel.pos.iloc[lo:hi].sort_values(["track_id", "frame"], kind="stable")
    d = cfg["dash"]
    for tid, g in tail.groupby("track_id"):
        xy, filled = g[["cx", "cy"]].to_numpy(), g["filled"].to_numpy(bool)
        col = id_color(tid, cfg)
        for i in range(len(g) - 1):
            p0, p1 = (xy[i, 0], xy[i, 1]), (xy[i + 1, 0], xy[i + 1, 1])
            if filled[i] or filled[i + 1]:
                dashed_line(img, p0, p1, col, 2, d["length"] // 2, d["gap"] // 2)
            else:
                cv2.line(img, tuple(map(int, p0)), tuple(map(int, p1)), col, 2, cv2.LINE_AA)


def draw_boxes(img: np.ndarray, panel: Panel, frame: int, lost: bool, cfg: Config) -> list[tuple[int, int, str, RGB]]:
    """Tracker boxes (received) or filled boxes (lost); returns ID labels to write as text."""
    labels, th, d = [], cfg["box_thickness"], cfg["dash"]
    if lost:
        for r in panel.filled.get(frame, pd.DataFrame()).itertuples(index=False):
            col = id_color(r.track_id, cfg)
            l, t = r.cx - r.w / 2, r.cy - r.h / 2
            dashed_rect(img, l, t, r.w, r.h, col, th, d["length"], d["gap"])
            labels.append((int(l), int(t), f"{r.track_id}", col))
    else:
        for r in panel.boxes.get(frame, pd.DataFrame()).itertuples(index=False):
            col = id_color(r.id, cfg)
            cv2.rectangle(img, (int(r.left), int(r.top)), (int(r.left + r.w), int(r.top + r.h)), col, th)
            labels.append((int(r.left), int(r.top), f"{r.id}", col))
    return labels


def timeline_strip(received: np.ndarray, width: int, height: int, cfg: Config) -> np.ndarray:
    """Strip with one column range per frame: received vs lost."""
    strip = np.zeros((height, width, 3), dtype=np.uint8)
    n = len(received)
    edges = np.round(np.arange(n + 1) * width / n).astype(int)
    rec, lost = hex_rgb(cfg["colors"]["received"]), hex_rgb(cfg["colors"]["lost"])
    bar_top, bar_bottom = height // 3, height - 6
    for i in range(n):
        strip[bar_top:bar_bottom, edges[i]:max(edges[i + 1], edges[i] + 1)] = rec if received[i] else lost
    return strip


# ---------------------------------------------------------------- text (PIL, for non-ASCII labels)

def load_fonts(cfg: Config) -> dict[str, ImageFont.FreeTypeFont]:
    path = cfg.get("font") or str(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans.ttf")
    return {k: ImageFont.truetype(path, v) for k, v in cfg["font_size"].items()}


def text_box(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, font, fg: RGB, bg: RGB, pad: int = 4) -> None:
    l, t, r, b = draw.textbbox(xy, text, font=font)
    draw.rectangle((l - pad, t - pad, r + pad, b + pad), fill=bg)
    draw.text(xy, text, font=font, fill=fg)


def panel_texts(draw: ImageDraw.ImageDraw, x0: int, panel: Panel, frame: int, n: int, lost: bool, gt_so_far: int,
                id_labels: list[tuple[int, int, str, RGB]], fonts, cfg: Config) -> None:
    c, pw, ph = cfg["colors"], cfg["panel"]["width"], cfg["panel"]["height"]
    fg, bg = hex_rgb(c["text"]), hex_rgb(c["text_bg"])
    for x, y, s, col in id_labels:
        text_box(draw, (x0 + x + 2, max(0, y - 18)), s, fonts["label"], fg, col, pad=1)
    text_box(draw, (x0 + 10, 10), panel.label, fonts["title"], fg, bg)
    c_hat = int(np.searchsorted(panel.count_frames, frame, side="right"))
    c_fill = int(np.searchsorted(panel.count_filled, frame, side="right"))
    text_box(draw, (x0 + 10, ph - 34), f"Ĉ = {c_hat}  (dari isian {c_fill})    C (GT) = {gt_so_far}",
             fonts["small"], fg, bg)
    text_box(draw, (x0 + pw - 150, ph - 34), f"frame {frame}/{n}", fonts["small"], fg, bg)
    if lost:
        tw = draw.textlength(cfg["lost_label"], font=fonts["big"])
        text_box(draw, (int(x0 + (pw - tw) / 2), 60), cfg["lost_label"], fonts["big"], fg, hex_rgb(c["lost"]), pad=8)


# ---------------------------------------------------------------- frames and video

def render_panel(img: np.ndarray, panel: Panel, frame: int, lost: bool, line: CountLine,
                 cfg: Config) -> tuple[np.ndarray, list]:
    out = (img * cfg["dark_factor"]).astype(np.uint8) if lost else img.copy()
    flash = bool(((panel.count_frames <= frame) & (panel.count_frames > frame - cfg["count_flash_frames"])).any())
    draw_count_line(out, line, flash, cfg)
    draw_trails(out, panel, frame, cfg)
    return out, draw_boxes(out, panel, frame, lost, cfg)


def compose(img: np.ndarray, frame: int, received: np.ndarray, panels: list[Panel], line: CountLine,
            gt_frames: np.ndarray, strip: np.ndarray, fonts, cfg: Config) -> np.ndarray:
    """One output frame (RGB): panels side by side, timeline with cursor, text."""
    pw, ph, n = cfg["panel"]["width"], cfg["panel"]["height"], len(received)
    lost = not received[frame - 1]
    canvas = np.zeros((ph + strip.shape[0], pw * len(panels), 3), dtype=np.uint8)
    labels = []
    for i, p in enumerate(panels):
        canvas[:ph, i * pw:(i + 1) * pw], lab = render_panel(img, p, frame, lost, line, cfg)
        labels.append(lab)
    tl = strip.copy()
    x = int(round((frame - 0.5) * tl.shape[1] / n))
    cv2.line(tl, (x, 2), (x, tl.shape[0] - 2), hex_rgb(cfg["colors"]["cursor"]), 2)
    canvas[ph:] = tl
    pil = Image.fromarray(canvas)
    draw = ImageDraw.Draw(pil)
    gt_so_far = int(np.searchsorted(gt_frames, frame, side="right"))
    for i, p in enumerate(panels):
        panel_texts(draw, i * pw, p, frame, n, lost, gt_so_far, labels[i], fonts, cfg)
    c = cfg["colors"]
    text_box(draw, (canvas.shape[1] - 470, 10), cfg["status_label"], fonts["small"], hex_rgb(c["text"]),
             hex_rgb(c["lost"]))
    text_box(draw, (8, ph + 2), "lini waktu:  abu-abu = frame diterima,  merah = frame hilang", fonts["small"],
             hex_rgb(c["text"]), (0, 0, 0), pad=1)
    return np.asarray(pil)


def open_writer(path: Path, width: int, height: int, cfg: Config) -> subprocess.Popen:
    """ffmpeg reading raw RGB frames from stdin, writing H.264."""
    v = cfg["video"]
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
           "-r", str(cfg["fps"]), "-i", "-", "-c:v", v["codec"], "-preset", v["preset"], "-crf", str(v["crf"]),
           "-pix_fmt", v["pix_fmt"], "-movflags", "+faststart", str(path)]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


# ---------------------------------------------------------------- data

def build_panel(side: str, motion: str, seq: str, received: np.ndarray, dets, gt, ign, line_y: float,
                track_cfg: Config, rm2_cfg: Config, cfg: Config) -> Panel:
    tracker = make_tracker(track_cfg, motion)
    mot, fills = run_sequence(tracker, dets, received)
    row, counted, _ = evaluate_sequence(gt, ign, line_y, mot, fills, received, seq, rm2_cfg)
    w = getattr(tracker.motion, "w", None)
    label = cfg["labels"].get(motion, motion).format(q=tracker.q_scale, w=w)
    return Panel(side, motion, label, mot, fills, counted, row, tracker.q_scale, w,
                 motion in (track_cfg.get("sensitivity") or {}))


def summary_rows(panels: list[Panel], seq: str, mask: str, det_cfg: Config, status: str) -> pd.DataFrame:
    keep = ["IDF1", "IDSW", "Frag", "MOTA", "C_hat", "C", "dC", "E_pct", "n_by_filled",
            "n_by_filled_not_reconnected", "n_frames", "n_received"]
    rows = []
    for p in panels:
        m = p.metrics
        rows.append({"panel": p.side, "seq": seq, "mask": mask, "motion": p.motion, "label": p.label,
                     "q_scale": p.q_scale, "w": p.w, "detector_seen": detector_group(det_cfg, seq) == "seen",
                     **{k: m[k] for k in keep}, "C_hat_over_C": f"{m['C_hat']}/{m['C']}",
                     "sensitivity": p.sensitivity, "status": status})
    return pd.DataFrame(rows)


def load_demo_config(path: Path, overrides: list[str] | None = None) -> Config:
    cfg = apply_overrides(load_config(path), overrides or [])
    cfg["track"] = load_track_config(resolve_path(cfg, cfg["track_config"]))
    cfg["rm2"] = load_rm2_config(resolve_path(cfg, cfg["rm2_eval_config"]))
    return cfg


def run(cfg: Config, seq: str, mask_key: str, motions: list[str], limit: int | None = None) -> Path:
    """Track, evaluate and render one validation sequence."""
    track_cfg, rm2_cfg, det_cfg = cfg["track"], cfg["rm2"], cfg["track"]["det"]
    require_included(det_cfg, seq)
    _, masks = load_split_masks(track_cfg["masks"], "val")
    received = received_mask(masks, seq, mask_key)
    tracks = load_split(rm2_cfg["data"], "val")
    gt = tracks[tracks["seq"] == seq]
    ign_all = pd.read_parquet(ignored_path(rm2_cfg["data"], "val"))
    ign = ign_all[ign_all["seq"] == seq]
    line_y = float(load_lines(rm2_cfg, "val")[seq]["y"])
    dets = split_by_frame(load_detections(det_cfg, "val", seq))
    panels = [build_panel(side, m, seq, received, dets, gt, ign, line_y, track_cfg, rm2_cfg, cfg)
              for side, m in zip(("left", "right"), motions)]
    run_dir = make_run_dir(resolve_path(cfg, cfg["output_dir"]), f"{seq}_{mask_key}_{'_vs_'.join(motions)}")
    save_run_info(run_dir, {k: v for k, v in cfg.items() if k not in ("track", "rm2")}, project_root(cfg))
    for p in panels:
        write_mot(p.mot, run_dir / f"{p.side}_{p.motion}.txt")
        p.fills.to_parquet(run_dir / f"{p.side}_{p.motion}_fills.parquet", index=False)
        p.counted.to_parquet(run_dir / f"{p.side}_{p.motion}_counted.parquet", index=False)
    summary_rows(panels, seq, mask_key, det_cfg, cfg["status_label"]).to_csv(run_dir / "summary.csv", index=False)
    line = CountLine.from_ignored(line_y, ign)
    gt_frames = np.sort(count_crossings(gt_positions(gt), line)["frame_to"].to_numpy())
    write_video(run_dir / "demo.mp4", seq, received, panels, line, gt_frames, det_cfg, cfg, limit)
    return run_dir


def write_video(path: Path, seq: str, received: np.ndarray, panels: list[Panel], line: CountLine,
                gt_frames: np.ndarray, det_cfg: Config, cfg: Config, limit: int | None) -> None:
    n = len(received)
    images = dict(list_frames(images_root(det_cfg) / seq, det_cfg.get("image_glob", "img*.jpg")))
    pw, ph = cfg["panel"]["width"], cfg["panel"]["height"]
    strip = timeline_strip(received, pw * len(panels), cfg["timeline_height"], cfg)
    fonts = load_fonts(cfg)
    writer = open_writer(path, pw * len(panels), ph + cfg["timeline_height"], cfg)
    try:
        for frame in range(1, (min(limit, n) if limit else n) + 1):
            img = cv2.cvtColor(cv2.imread(str(images[frame])), cv2.COLOR_BGR2RGB)
            writer.stdin.write(compose(img, frame, received, panels, line, gt_frames, strip, fonts, cfg).tobytes())
    finally:
        writer.stdin.close()
        if writer.wait() != 0:
            raise RuntimeError(f"ffmpeg failed writing {path}")


def main() -> None:
    """CLI: side-by-side demo video and per-panel summary for one validation sequence."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--seq", required=True)
    parser.add_argument("--mask", required=True, help="mask key, e.g. ge_heavy_s0, or 'none'")
    parser.add_argument("--left", default="default")
    parser.add_argument("--right", default="kf")
    parser.add_argument("--limit", type=int, default=None, help="render only the first N frames (preview)")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides")
    args = parser.parse_args()
    out = run(load_demo_config(args.config, args.set), args.seq, args.mask, [args.left, args.right], args.limit)
    print(pd.read_csv(out / "summary.csv").drop(columns=["label", "status"]).to_string(index=False))
    print(f"written: {out}")


if __name__ == "__main__":
    main()
