from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from detection.detector import Detection
from fusion.camera import CameraModel
from fusion.fuse import LidarCameraFusion
from lidar.pointcloud import LidarSequence
from location.gps import StaticGps
from pipeline.run import PotholePipeline
from tests.conftest import FakeDetector, ground_box, pothole_points, road_cloud

W, H = 640, 360


def write_video(path: Path, n: int, fps: float = 10.0) -> Path:
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    for _ in range(n):
        w.write(np.full((H, W, 3), 90, np.uint8))
    w.release()
    return path


def test_video_camera_only_end_to_end(tmp_path: Path, isolated_dispatcher) -> None:
    cam = CameraModel.from_config("two_wheeler", W, H)
    # pothole approaching: 12 m -> 6 m ahead over 8 frames
    script = [[ground_box(cam, -0.4, 0.4, 12 - 0.75 * i, 12.8 - 0.75 * i)] for i in range(8)]
    pipe = PotholePipeline("two_wheeler", detector=FakeDetector(script), gps=StaticGps(17.3616, 78.4747),
                           dispatcher=isolated_dispatcher)
    result = pipe.run(write_video(tmp_path / "drive.mp4", 30), run_dir=tmp_path / "run")
    assert result.frames == 30 and len(result.events) == 1
    e = result.events[0]
    assert e.estimated is True and e.measurement_method == "camera" and e.ward_name == "Charminar"
    assert 70 <= e.length_cm <= 90 and 70 <= e.width_cm <= 90
    assert result.output_media is not None and result.output_media.is_file()
    assert Path(e.snapshot).is_file()
    summary = json.loads((tmp_path / "run" / "summary.json").read_text())
    assert summary["potholes"] == 1 and summary["events"][0]["estimated"] is True
    logged = [json.loads(x) for x in isolated_dispatcher.log_path.read_text().splitlines()]
    assert {row["event_id"] for row in logged} == {e.event_id}  # driver alert + final report share one id


def test_photo_is_camera_only_single_frame(tmp_path: Path) -> None:
    photo = tmp_path / "road.jpg"
    cv2.imwrite(str(photo), np.full((H, W, 3), 120, np.uint8))
    cam = CameraModel.from_config("photo", W, H)
    det = FakeDetector(constant=[ground_box(cam, -0.3, 0.3, 3.0, 3.6)])
    result = PotholePipeline("four_wheeler", detector=det, send_alerts=False).run(photo, run_dir=tmp_path / "run")
    assert result.source_kind == "photo" and len(result.events) == 1
    assert result.events[0].estimated is True
    assert result.output_media.name == "annotated.jpg"


def test_photo_ignores_lidar_even_if_given(tmp_path: Path) -> None:
    scans = tmp_path / "scans"
    scans.mkdir()
    np.save(scans / "000.npy", road_cloud())
    photo = tmp_path / "road.jpg"
    cv2.imwrite(str(photo), np.full((H, W, 3), 120, np.uint8))
    cam = CameraModel.from_config("photo", W, H)
    det = FakeDetector(constant=[ground_box(cam, -0.3, 0.3, 3.0, 3.6)])
    pipe = PotholePipeline("four_wheeler", detector=det, lidar=LidarSequence(scans), send_alerts=False)
    assert pipe.run(photo, run_dir=tmp_path / "run").events[0].measurement_method == "camera"


def test_video_with_lidar_is_measured_not_estimated(tmp_path: Path) -> None:
    scans = tmp_path / "scans"
    scans.mkdir()
    cloud = road_cloud(step=0.02)
    for i in range(5):  # 10 Hz -> covers 0.0 .. 0.4 s
        np.save(scans / f"{i:03d}.npy", cloud)
    cam = CameraModel.from_config("four_wheeler", W, H)
    uv = LidarCameraFusion(cam, pothole_points(cloud)).uv
    box = Detection(uv[:, 0].min() - 2, uv[:, 1].min() - 2, uv[:, 0].max() + 2, uv[:, 1].max() + 2, 0.9)
    pipe = PotholePipeline("four_wheeler", detector=FakeDetector(constant=[box]), lidar=LidarSequence(scans),
                           send_alerts=False)
    result = pipe.run(write_video(tmp_path / "drive.mp4", 4), run_dir=tmp_path / "run")
    e = result.events[0]
    assert e.measurement_method == "lidar" and e.estimated is False
    assert 8.5 <= e.depth_cm <= 10.5


def test_sky_detections_are_ignored(tmp_path: Path) -> None:
    sky = Detection(300, 0, 340, 20, 0.9)
    pipe = PotholePipeline("four_wheeler", detector=FakeDetector(constant=[sky]), send_alerts=False)
    assert pipe.run(write_video(tmp_path / "d.mp4", 6), run_dir=tmp_path / "run").events == []
