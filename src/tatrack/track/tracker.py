"""BYTETracker subclass with a time-based frame counter (Ultralytics 8.4.194, checked against the
installed source of trackers/byte_tracker.py, basetrack.py, utils/stracks.py, utils/kalman_filter.py).

Facts from that source this module relies on:
- `BYTETracker.update` starts with `self.frame_id += 1`; every STrack stores the frame of its last
  association in `frame_id` (`end_frame`). We set `frame_id = frame_idx - 1` before calling it, so the
  tracker's frame_id is the original frame index and track age / loss are counted in real frames.
- The deletion limit is the attribute `max_frames_lost` (= args.track_buffer, no frame-rate scaling);
  lost tracks are deleted in `_remove_stale_lost` AFTER the association, with
  `frame_id - end_frame > max_frames_lost`. With skipped frames that would let a track older than the
  limit be matched first, so stale tracks are also taken out of the pool before the association.
- `multi_predict(strack_pool)` is the only place the prior is formed (one KF step per call, h-velocity
  zeroed for tracks that are not Tracked). It is overridden here: k + 1 steps for gap-aware motion,
  then the motion model replaces the position only.
- `STrack.activate` sets `is_activated` immediately only when frame_id == 1 (frame 1 is always
  received, D-35/D-47).
The two-stage association (high then low score, IoU + linear assignment) is not changed.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
from ultralytics.trackers.basetrack import TrackState
from ultralytics.trackers.byte_tracker import BYTETracker, STrack

from tatrack.track.detections import Detections
from tatrack.track.kalman import ScaledKalmanFilterXYAH
from tatrack.track.motion import MotionModel, TrackHistory

FILL_COLUMNS = ["frame", "track_id", "cx", "cy", "w", "h", "prev_update", "next_update", "last_obs", "state"]


class GapSTrack(STrack):
    """STrack that keeps its observed box centers (associated detections only)."""

    history_maxlen = 256

    def __init__(self, xywh: np.ndarray, score: float, cls: Any):
        super().__init__(xywh, score, cls)
        self.history = TrackHistory(self.history_maxlen)

    def _observe(self, frame_id: int, tlwh: np.ndarray) -> None:
        self.history.add(frame_id, tlwh[:2] + tlwh[2:] / 2)

    def activate(self, kalman_filter, frame_id: int) -> None:
        super().activate(kalman_filter, frame_id)
        self._observe(frame_id, self._tlwh)

    def update(self, new_track: STrack, frame_id: int) -> None:
        super().update(new_track, frame_id)
        self._observe(frame_id, new_track.tlwh)

    def re_activate(self, new_track: STrack, frame_id: int, new_id: bool = False) -> None:
        super().re_activate(new_track, frame_id, new_id)
        self._observe(frame_id, new_track.tlwh)


def bytetrack_args(cfg: dict[str, Any], max_lost_frames: int) -> SimpleNamespace:
    """Arguments BYTETracker.__init__/update read, from the `bytetrack` config section."""
    return SimpleNamespace(**cfg, track_buffer=int(max_lost_frames))


class GapByteTracker(BYTETracker):
    """ByteTrack fed with original frame indices; frames lost to the channel are never passed in."""

    track_class = GapSTrack

    def __init__(self, args: SimpleNamespace, motion: MotionModel, q_scale: float = 1.0,
                 max_lost_frames: int = 75):
        self.q_scale = float(q_scale)          # read by get_kalmanfilter inside super().__init__
        super().__init__(args)
        self.max_frames_lost = int(max_lost_frames)
        self.motion = motion
        self.prev_frame = 0
        self.k = 0
        self.fills: list[tuple] = []
        self.last_prior: dict[int, np.ndarray] = {}
        self._stale: list[STrack] = []

    def get_kalmanfilter(self) -> ScaledKalmanFilterXYAH:
        return ScaledKalmanFilterXYAH(self.q_scale)

    def reset(self) -> None:
        super().reset()
        self.prev_frame, self.k, self.fills, self.last_prior = 0, 0, [], {}

    def update(self, results: Detections, frame_idx: int, **kwargs: Any) -> np.ndarray:
        """One received frame. k = frame_idx - previous frame_idx - 1 frames were skipped."""
        if frame_idx <= self.prev_frame:
            raise ValueError(f"frame_idx {frame_idx} must exceed the previous update {self.prev_frame}")
        self.k = frame_idx - self.prev_frame - 1
        self.frame_id = frame_idx - 1
        self.last_prior, self._stale = {}, []
        out = super().update(results, **kwargs)
        assert self.frame_id == frame_idx
        self.prev_frame = frame_idx
        return out

    def _kf_step(self, tracks: list[STrack]) -> None:
        """One KF predict for all tracks; same rule as STrack.multi_predict, with this tracker's KF."""
        mean = np.asarray([t.mean for t in tracks])
        cov = np.asarray([t.covariance for t in tracks])
        for i, t in enumerate(tracks):
            if t.state != TrackState.Tracked:
                mean[i][7] = 0
        mean, cov = self.kalman_filter.multi_predict(mean, cov)
        for t, m, c in zip(tracks, mean, cov):
            t.mean, t.covariance = m.copy(), c

    def multi_predict(self, tracks: list[STrack]) -> None:
        """Prior for the pool: k + 1 KF steps (gap-aware) or 1 (default); position from the motion model.

        Filled positions are logged for skipped frames while the track is alive. Tracks older than the
        deletion limit are removed from the pool (the list is mutated in place) before association.
        """
        if not tracks:
            return
        steps = self.k + 1 if self.motion.gap_aware else 1
        frames = np.arange(self.frame_id - steps + 1, self.frame_id + 1)
        xyah = np.zeros((len(tracks), steps, 4))
        for s in range(steps):
            self._kf_step(tracks)
            xyah[:, s] = [t.mean[:4] for t in tracks]
        for i, t in enumerate(tracks):
            xy = self.motion.positions(t.history, frames, xyah[i, :, :2])
            t.mean[:2] = xy[-1]
            self._log_fills(t, frames[:-1], xy[:-1], xyah[i, :-1])
            self.last_prior[t.track_id] = t.tlwh
        self._purge_stale(tracks)

    def _purge_stale(self, pool: list[STrack]) -> None:
        """Remove tracks with frame_id - last observation > max_frames_lost before the association.

        They must also leave `lost_stracks` now: merge_track_pools (8.4.194) subtracts removed tracks
        from the lost list before it extends `removed_stracks`, so a stale lost track would still take
        part in remove_duplicate_stracks and could suppress a new track at the same place.
        Stale Tracked tracks (possible only after > 75 skipped frames) are dropped by the state filter
        at the start of merge_track_pools.
        """
        self._stale = [t for t in pool if self.frame_id - t.end_frame > self.max_frames_lost]
        if not self._stale:
            return
        stale_ids = {t.track_id for t in self._stale}
        for t in self._stale:
            t.mark_removed()
        pool[:] = [t for t in pool if t.track_id not in stale_ids]
        self.lost_stracks = [t for t in self.lost_stracks if t.track_id not in stale_ids]
        self.removed_stracks.extend(self._stale)

    def _log_fills(self, t: STrack, frames: np.ndarray, xy: np.ndarray, xyah: np.ndarray) -> None:
        alive = frames - t.end_frame <= self.max_frames_lost
        state = "tracked" if t.state == TrackState.Tracked else "lost"
        for f, p, b in zip(frames[alive], xy[alive], xyah[alive]):
            h = b[3]
            self.fills.append((int(f), int(t.track_id), float(p[0]), float(p[1]), float(b[2] * h), float(h),
                               self.prev_frame, self.frame_id, int(t.end_frame), state))
