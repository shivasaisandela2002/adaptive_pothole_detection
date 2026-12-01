"""Pothole size: depth (cm), length x width (cm), area (cm^2), volume (cm^3).

Two methods:
* LiDAR (``estimated=False``): fused points below the fitted road plane.
* Camera-only (``estimated=True``): flat-road geometry for length/width, depth estimated
  from size. Used for photos (which never have LiDAR) and when LiDAR is missing/sparse.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from configs import load_config
from detection.detector import Detection
from fusion.camera import CameraModel
from lidar.pointcloud import RoadPlane

M_TO_CM = 100.0


@dataclass
class Measurement:
    depth_cm: float
    length_cm: float
    width_cm: float
    area_cm2: float
    volume_cm3: float
    distance_m: float | None
    estimated: bool
    method: str  # "lidar" or "camera"

    def to_dict(self) -> dict[str, Any]:
        return {k: (round(v, 2) if isinstance(v, float) else v) for k, v in asdict(self).items()}


def measure_camera_only(det: Detection, camera: CameraModel, cfg: dict[str, Any] | None = None) -> Measurement | None:
    """Size from ground-plane geometry; depth estimated. None if the box is above the horizon or too far."""
    cfg = cfg or load_config("measurement")
    cam_cfg = load_config("camera")
    max_dist = cam_cfg["max_ground_distance_m"]
    cu, _ = det.center
    v_mid = (det.y1 + det.y2) / 2.0
    near = camera.pixel_to_ground(cu, det.y2)
    # a box top above the horizon would be "infinitely far": clamp it just below the horizon
    v_far = max(det.y1, camera.horizon_v() + cam_cfg["horizon_margin_px"])
    far = camera.pixel_to_ground(cu, v_far) if v_far < det.y2 else near
    v_width = max(v_mid, v_far)
    left = camera.pixel_to_ground(det.x1, v_width)
    right = camera.pixel_to_ground(det.x2, v_width)
    if near is None or far is None or left is None or right is None or near[1] > max_dist:
        return None
    co = cfg["camera_only"]
    length_cm = min(max(0.0, far[1] - near[1]) * M_TO_CM, co["max_dimension_cm"])
    width_cm = min(abs(right[0] - left[0]) * M_TO_CM, co["max_dimension_cm"])
    depth_cm = float(np.clip(co["depth_to_width_ratio"] * min(length_cm, width_cm), co["min_depth_cm"], co["max_depth_cm"]))
    area_cm2 = cfg["area_shape_factor"] * length_cm * width_cm
    volume_cm3 = cfg["volume_shape_factor"] * area_cm2 * depth_cm
    return Measurement(depth_cm, length_cm, width_cm, area_cm2, volume_cm3, near[1], True, "camera")


def convex_hull_area(xy: np.ndarray) -> float:
    """Area of the 2-D convex hull of (N, 2) points (monotone chain + shoelace)."""
    pts = sorted(set(map(tuple, np.round(xy, 6))))
    if len(pts) < 3:
        return 0.0

    def cross(o: tuple, a: tuple, b: tuple) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: list[tuple] = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    hull = np.array(lower[:-1] + upper[:-1])
    x, y = hull[:, 0], hull[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _plane_axes(plane: RoadPlane) -> tuple[np.ndarray, np.ndarray]:
    """Unit 'forward' and 'left' axes lying in the road plane (from LiDAR x and y)."""
    n = plane.normal
    fwd = np.array([1.0, 0.0, 0.0]) - n * n[0]
    fwd /= np.linalg.norm(fwd)
    left = np.cross(n, fwd)
    return fwd, left


def measure_lidar(points: np.ndarray, plane: RoadPlane, cfg: dict[str, Any] | None = None) -> Measurement | None:
    """Measure from LiDAR points inside a detection box. None if too few pothole points."""
    cfg = cfg or load_config("measurement")
    lc = cfg["lidar"]
    if len(points) < lc["min_points"]:
        return None
    depth_cm_all = -plane.height(points) * M_TO_CM
    hole = depth_cm_all >= lc["pothole_point_min_depth_cm"]
    if hole.sum() < 3:
        return None
    hole_pts, hole_depth = points[hole], depth_cm_all[hole]
    fwd, left = _plane_axes(plane)
    xy_cm = np.column_stack([hole_pts @ fwd, hole_pts @ left]) * M_TO_CM
    length_cm = float(np.ptp(xy_cm[:, 0]))
    width_cm = float(np.ptp(xy_cm[:, 1]))
    area_cm2 = convex_hull_area(xy_cm)
    cell = lc["grid_cell_cm"]
    cells = np.floor(xy_cm / cell).astype(np.int64)
    _, inverse = np.unique(cells, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    cell_depth = np.zeros(inverse.max() + 1)
    np.maximum.at(cell_depth, inverse, hole_depth)
    volume_cm3 = float(cell_depth.sum() * cell * cell)
    depth_cm = float(np.percentile(hole_depth, lc["depth_percentile"]))
    distance_m = float(np.min(hole_pts[:, 0]))
    return Measurement(depth_cm, length_cm, width_cm, area_cm2, volume_cm3, distance_m, False, "lidar")


def measure(
    det: Detection,
    camera: CameraModel,
    lidar_points: np.ndarray | None = None,
    plane: RoadPlane | None = None,
) -> Measurement | None:
    """LiDAR measurement when fused points are available, else camera-only (estimated)."""
    if lidar_points is not None and plane is not None:
        m = measure_lidar(lidar_points, plane)
        if m is not None:
            return m
    return measure_camera_only(det, camera)
