from __future__ import annotations

import numpy as np
import pytest

from configs import load_config
from detection.detector import Detection
from fusion.camera import CameraModel
from lidar.pointcloud import fit_road_plane
from measurement.measure import convex_hull_area, measure, measure_camera_only, measure_lidar
from tests.conftest import ground_box, road_cloud

POTHOLE_BOX = (7.4, 8.6)  # forward range containing the synthetic pothole


def cam() -> CameraModel:
    return CameraModel.from_config("four_wheeler", 1280, 720)


def lidar_points_near_pothole() -> np.ndarray:
    cloud = road_cloud(step=0.02)
    return cloud[(cloud[:, 0] > POTHOLE_BOX[0]) & (cloud[:, 0] < POTHOLE_BOX[1]) & (np.abs(cloud[:, 1]) < 0.5)]


def test_convex_hull_area() -> None:
    square = np.array([[0, 0], [2, 0], [2, 2], [0, 2], [1, 1]], float)
    assert convex_hull_area(square) == pytest.approx(4.0)
    assert convex_hull_area(np.array([[0, 0], [1, 1]], float)) == 0.0


def test_lidar_measurement_matches_synthetic_pothole() -> None:
    plane = fit_road_plane(road_cloud())
    m = measure_lidar(lidar_points_near_pothole(), plane)
    assert m is not None and m.method == "lidar" and m.estimated is False
    assert 8.5 <= m.depth_cm <= 10.5            # true max depth 10 cm
    assert 70 <= m.length_cm <= 82              # true 80 cm (rim < 1 cm excluded)
    assert 50 <= m.width_cm <= 62               # true 60 cm
    assert 2900 <= m.area_cm2 <= 3800           # ellipse 3770 cm2
    assert 14000 <= m.volume_cm3 <= 19500       # paraboloid 0.5*pi*a*b*D = 18850 cm3
    assert m.distance_m == pytest.approx(7.6, abs=0.1)


def test_lidar_measurement_none_for_flat_or_sparse() -> None:
    plane = fit_road_plane(road_cloud())
    flat = road_cloud()[:200]
    assert measure_lidar(flat, plane) is None
    assert measure_lidar(lidar_points_near_pothole()[:5], plane) is None


def test_camera_only_size_from_ground_geometry() -> None:
    c = cam()
    det = ground_box(c, -0.5, 0.5, 8.0, 9.0)  # 1 m x 1 m patch, 8 m ahead
    m = measure_camera_only(det, c)
    assert m is not None and m.estimated is True and m.method == "camera"
    assert m.length_cm == pytest.approx(100, rel=0.02)
    assert m.width_cm == pytest.approx(100 * 8.5 / 8.0 * 8.0 / 8.5, rel=0.08)
    assert m.distance_m == pytest.approx(8.0, rel=0.01)
    co = load_config("measurement")["camera_only"]
    assert m.depth_cm == pytest.approx(co["depth_to_width_ratio"] * min(m.length_cm, m.width_cm), rel=1e-6)


def test_camera_only_caps_dimensions_and_skips_far_boxes() -> None:
    c = cam()
    huge = Detection(100, c.horizon_v() - 50, 1200, 700, 0.9)
    m = measure_camera_only(huge, c)
    cap = load_config("measurement")["camera_only"]["max_dimension_cm"]
    assert m is not None and m.length_cm <= cap and m.width_cm <= cap
    sky = Detection(600, 0, 700, c.horizon_v() - 10, 0.9)
    assert measure_camera_only(sky, c) is None


def test_measure_prefers_lidar_then_falls_back() -> None:
    c = cam()
    det = ground_box(c, -0.4, 0.4, 7.6, 8.4)
    plane = fit_road_plane(road_cloud())
    assert measure(det, c, lidar_points_near_pothole(), plane).method == "lidar"
    assert measure(det, c, np.zeros((0, 3)), plane).method == "camera"
    assert measure(det, c).estimated is True
