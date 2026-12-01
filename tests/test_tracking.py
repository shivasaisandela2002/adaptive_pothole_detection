from __future__ import annotations

from detection.detector import Detection
from measurement.measure import Measurement
from tracking.tracker import PotholeTracker, Track, iou


def box(x: float, y: float, s: float = 40) -> Detection:
    return Detection(x, y, x + s, y + s, 0.8)


def meas(distance: float | None, estimated: bool) -> Measurement:
    return Measurement(5, 50, 40, 1500, 3000, distance, estimated, "camera" if estimated else "lidar")


def test_iou() -> None:
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert 0.1 < iou((0, 0, 10, 10), (5, 0, 15, 10)) < 0.4


def test_moving_pothole_keeps_one_id_and_confirms() -> None:
    t = PotholeTracker((640, 480))
    confirmed_at = None
    for i in range(6):
        matched, confirmed = t.update([box(300, 200 + 12 * i, 40 + 4 * i)], i)
        assert len(matched) == 1
        if confirmed:
            confirmed_at = i
    assert len(t.tracks) == 1 and t.tracks[0].track_id == 1
    assert confirmed_at == t.min_hits - 1


def test_two_potholes_get_two_ids() -> None:
    t = PotholeTracker((640, 480))
    for i in range(3):
        t.update([box(50, 300 + i), box(500, 300 + i)], i)
    assert sorted(tr.track_id for tr in t.tracks) == [1, 2]


def test_track_ends_after_missed_frames() -> None:
    t = PotholeTracker((640, 480))
    for i in range(3):
        t.update([box(300, 200)], i)
    for i in range(3, 3 + t.cfg["max_missed_frames"] + 1):
        t.update([], i)
    done = t.pop_finished()
    assert [d.track_id for d in done] == [1] and t.tracks == []


def test_unconfirmed_tracks_are_dropped_silently() -> None:
    t = PotholeTracker((640, 480))
    t.update([box(300, 200)], 0)  # single hit, never confirmed
    for i in range(1, 20):
        t.update([], i)
    assert t.pop_finished() == [] and t.flush() == []


def test_photo_mode_confirms_immediately() -> None:
    t = PotholeTracker((640, 480), min_hits=1)
    _, confirmed = t.update([box(10, 10)], 0)
    assert len(confirmed) == 1 and len(t.flush()) == 1


def test_best_measurement_prefers_lidar_then_nearest() -> None:
    tr = Track(1, box(0, 0), 0, 0)
    assert tr.offer(meas(10, True), 0)
    assert tr.offer(meas(5, True), 1)            # nearer camera estimate wins
    assert tr.offer(meas(12, False), 2)          # LiDAR beats any estimate
    assert not tr.offer(meas(1, True), 3)        # estimate never replaces LiDAR
    assert not tr.offer(None, 4)
    assert tr.best.method == "lidar" and tr.best_frame == 2
