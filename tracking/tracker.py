"""Multi-frame pothole tracking: one stable ID per physical pothole.

Greedy IoU matching with a centre-distance fallback (potholes slide down the frame
quickly as the vehicle approaches, so IoU alone drops between frames).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from configs import load_config
from detection.detector import Detection
from measurement.measure import Measurement


def iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    """Intersection-over-union of two (x1, y1, x2, y2) boxes."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


@dataclass
class Track:
    track_id: int
    detection: Detection
    first_frame: int
    last_frame: int
    hits: int = 1
    missed: int = 0
    confirmed: bool = False
    max_confidence: float = 0.0
    best: Measurement | None = None
    best_frame: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)  # pipeline annotations (risk, snapshot, ...)

    def offer(self, m: Measurement | None, frame_index: int) -> bool:
        """Keep the most trustworthy measurement: LiDAR beats camera, then nearest wins."""
        if m is None:
            return False
        if self.best is None or _better(m, self.best):
            self.best, self.best_frame = m, frame_index
            return True
        return False


def _better(new: Measurement, old: Measurement) -> bool:
    if new.estimated != old.estimated:
        return not new.estimated
    nd = new.distance_m if new.distance_m is not None else math.inf
    od = old.distance_m if old.distance_m is not None else math.inf
    return nd < od


class PotholeTracker:
    def __init__(self, frame_size: tuple[int, int], min_hits: int | None = None, cfg: dict[str, Any] | None = None) -> None:
        self.cfg = cfg or load_config("tracking")
        self.min_hits = min_hits if min_hits is not None else self.cfg["min_hits_to_confirm"]
        self.diag = math.hypot(*frame_size)
        self.tracks: list[Track] = []
        self.finished: list[Track] = []
        self._next_id = 1

    def _match_score(self, track: Track, det: Detection) -> float:
        """Higher is better; 0 means no match."""
        o = iou(track.detection.bbox, det.bbox)
        if o >= self.cfg["iou_match_threshold"]:
            return 1.0 + o
        (tx, ty), (dx, dy) = track.detection.center, det.center
        shift = math.hypot(tx - dx, ty - dy) / self.diag
        limit = self.cfg["max_center_shift_ratio"]
        return (1.0 - shift / limit) if shift < limit else 0.0

    def update(self, detections: list[Detection], frame_index: int) -> tuple[list[tuple[Track, Detection]], list[Track]]:
        """Associate detections with tracks.

        Returns ``(matched, newly_confirmed)`` where ``matched`` pairs every track updated
        this frame (including new ones) with its detection.
        """
        pairs = sorted(
            ((self._match_score(t, d), ti, di) for ti, t in enumerate(self.tracks) for di, d in enumerate(detections)),
            reverse=True,
        )
        used_t: set[int] = set()
        used_d: set[int] = set()
        matched: list[tuple[Track, Detection]] = []
        confirmed: list[Track] = []
        for score, ti, di in pairs:
            if score <= 0 or ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            t, d = self.tracks[ti], detections[di]
            t.detection, t.last_frame, t.hits, t.missed = d, frame_index, t.hits + 1, 0
            t.max_confidence = max(t.max_confidence, d.confidence)
            matched.append((t, d))
        for ti, t in enumerate(self.tracks):
            if ti not in used_t:
                t.missed += 1
        for di, d in enumerate(detections):
            if di not in used_d:
                t = Track(self._next_id, d, frame_index, frame_index, max_confidence=d.confidence)
                self._next_id += 1
                self.tracks.append(t)
                matched.append((t, d))
        for t, _ in matched:
            if not t.confirmed and t.hits >= self.min_hits:
                t.confirmed = True
                confirmed.append(t)
        alive: list[Track] = []
        for t in self.tracks:
            if t.missed > self.cfg["max_missed_frames"]:
                if t.confirmed:
                    self.finished.append(t)
            else:
                alive.append(t)
        self.tracks = alive
        return matched, confirmed

    def pop_finished(self) -> list[Track]:
        """Confirmed tracks that ended since the last call."""
        done, self.finished = self.finished, []
        return done

    def flush(self) -> list[Track]:
        """End of stream: return every remaining confirmed track (plus unread finished ones)."""
        done = self.pop_finished() + [t for t in self.tracks if t.confirmed]
        self.tracks = []
        return done
