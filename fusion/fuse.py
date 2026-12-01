"""LiDAR–camera fusion: project LiDAR points into the image and pick those inside each box."""
from __future__ import annotations

from typing import Any

import numpy as np

from configs import load_config
from detection.detector import Detection
from fusion.camera import CameraModel


def lidar_to_camera_matrix(cfg: dict[str, Any] | None = None) -> np.ndarray:
    """The configured 4x4 LiDAR -> camera extrinsic matrix."""
    m = np.asarray((cfg or load_config("lidar"))["lidar_to_camera"], dtype=float)
    if m.shape != (4, 4):
        raise ValueError(f"lidar_to_camera must be 4x4, got {m.shape}")
    return m


def transform(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Apply a 4x4 homogeneous transform to (N, 3) points."""
    homo = np.hstack([points, np.ones((len(points), 1))])
    return (homo @ matrix.T)[:, :3]


class LidarCameraFusion:
    """Projects one LiDAR scan into the image once, then answers per-box queries."""

    def __init__(self, camera: CameraModel, points_lidar: np.ndarray, extrinsic: np.ndarray | None = None) -> None:
        self.camera = camera
        self.points_lidar = points_lidar
        cam_pts = transform(points_lidar, extrinsic if extrinsic is not None else lidar_to_camera_matrix())
        uv, in_front = camera.project(cam_pts)
        inside = (
            in_front
            & (uv[:, 0] >= 0)
            & (uv[:, 0] < camera.width)
            & (uv[:, 1] >= 0)
            & (uv[:, 1] < camera.height)
        )
        self.uv = uv
        self.visible = inside

    def points_in_box(self, det: Detection) -> np.ndarray:
        """LiDAR-frame points whose projection falls inside the detection box."""
        u, v = self.uv[:, 0], self.uv[:, 1]
        with np.errstate(invalid="ignore"):
            mask = self.visible & (u >= det.x1) & (u <= det.x2) & (v >= det.y1) & (v <= det.y2)
        return self.points_lidar[mask]
