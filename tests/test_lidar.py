from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from lidar.pointcloud import LidarSequence, crop, fit_road_plane, load_point_cloud, preprocess, voxel_downsample
from tests.conftest import LIDAR_HEIGHT_M, pothole_points, road_cloud


def test_road_plane_fit_is_level_and_at_sensor_height() -> None:
    plane = fit_road_plane(road_cloud())
    assert plane.c > 0.999
    assert plane.d == pytest.approx(LIDAR_HEIGHT_M, abs=0.01)


def test_pothole_points_are_below_plane() -> None:
    cloud = road_cloud()
    plane = fit_road_plane(cloud)
    h = plane.height(pothole_points(cloud))
    assert h.min() == pytest.approx(-0.10, abs=0.01)
    assert (h <= 0.005).all()


def test_crop_and_voxel() -> None:
    pts = np.array([[1.0, 0, -1], [100.0, 0, -1], [1.0, 50, -1]])
    assert len(crop(pts)) == 1
    dense = np.random.default_rng(0).uniform(0, 0.1, (500, 3))
    assert len(voxel_downsample(dense, 0.05)) <= 8


def test_preprocess_none_when_too_few_points() -> None:
    assert preprocess(np.zeros((3, 3))) is None
    assert preprocess(road_cloud(step=0.1)) is not None


@pytest.mark.parametrize("ext", [".npy", ".bin", ".csv", ".pcd"])
def test_load_formats(tmp_path: Path, ext: str) -> None:
    pts = road_cloud(step=0.5)
    path = tmp_path / f"scan{ext}"
    if ext == ".npy":
        np.save(path, pts)
    elif ext == ".bin":
        np.hstack([pts, np.zeros((len(pts), 1))]).astype(np.float32).tofile(path)
    elif ext == ".csv":
        np.savetxt(path, pts, delimiter=",")
    else:
        import open3d as o3d

        o3d.io.write_point_cloud(str(path), o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts)))
    assert np.allclose(load_point_cloud(path), pts, atol=1e-4)


def test_sequence_time_sync(tmp_path: Path) -> None:
    for i in range(3):
        np.save(tmp_path / f"{i:03d}.npy", road_cloud(step=0.2))
    seq = LidarSequence(tmp_path)  # 10 Hz -> scans at 0.0, 0.1, 0.2 s
    assert seq.index_at(0.0) == 0 and seq.index_at(0.14) == 1 and seq.index_at(0.21) == 2
    assert seq.index_at(5.0) is None
    assert seq.scan_at(0.1) is not None
