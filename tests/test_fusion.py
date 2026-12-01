from __future__ import annotations

import numpy as np
import pytest

from detection.detector import Detection
from fusion.camera import CameraModel
from fusion.fuse import LidarCameraFusion, lidar_to_camera_matrix, transform
from tests.conftest import ground_to_pixel, pothole_points, road_cloud


def cam() -> CameraModel:
    return CameraModel.from_config("four_wheeler", 1280, 720)


def test_intrinsics_from_fov() -> None:
    c = cam()
    assert c.cx == 640 and c.cy == 360 and c.fx == pytest.approx(914.1, abs=0.5)  # hfov 70 deg


def test_unknown_mount_raises() -> None:
    with pytest.raises(KeyError):
        CameraModel.from_config("truck", 640, 480)


def test_ground_projection_round_trip() -> None:
    c = cam()
    for X, Z in [(0.0, 5.0), (1.5, 12.0), (-2.0, 25.0)]:
        u, v = ground_to_pixel(c, X, Z)
        gx, gz = c.pixel_to_ground(u, v)
        assert gx == pytest.approx(X, abs=1e-6) and gz == pytest.approx(Z, abs=1e-6)


def test_above_horizon_is_none() -> None:
    c = cam()
    assert c.pixel_to_ground(640, c.horizon_v() - 5) is None
    assert c.pixel_to_ground(640, c.horizon_v() + 5) is not None


def test_extrinsic_axis_swap() -> None:
    p = transform(np.array([[8.0, 1.0, -1.4]]), lidar_to_camera_matrix())
    assert np.allclose(p, [[-1.0, 1.4, 8.0]])  # x right = -y_left, y down = -z_up, z fwd = x


def test_points_in_box_selects_projected_region() -> None:
    c = cam()
    cloud = road_cloud()
    fusion = LidarCameraFusion(c, cloud)
    hole = pothole_points(cloud)
    uv = LidarCameraFusion(c, hole).uv
    det = Detection(uv[:, 0].min(), uv[:, 1].min(), uv[:, 0].max(), uv[:, 1].max(), 0.9)
    picked = fusion.points_in_box(det)
    assert len(picked) >= len(hole)
    assert picked[:, 0].min() > 7.0 and picked[:, 0].max() < 9.0  # nothing from elsewhere on the road


def test_points_behind_camera_ignored() -> None:
    fusion = LidarCameraFusion(cam(), np.array([[-5.0, 0.0, -1.4]]))
    assert not fusion.visible.any()
