"""LiDAR point-cloud I/O and preprocessing (crop, downsample, road-plane fit).

Frame convention: x forward, y left, z up, metres.
"""
from __future__ import annotations

import bisect
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from configs import load_config

CLOUD_EXTS: frozenset[str] = frozenset({".pcd", ".ply", ".bin", ".npy", ".csv", ".txt", ".xyz"})


@dataclass
class RoadPlane:
    """Plane ax + by + cz + d = 0 with a unit normal pointing up (c > 0)."""

    a: float
    b: float
    c: float
    d: float

    @property
    def normal(self) -> np.ndarray:
        return np.array([self.a, self.b, self.c], dtype=float)

    def height(self, points: np.ndarray) -> np.ndarray:
        """Signed height of each point above the road (negative = below, i.e. in a pothole)."""
        return points @ self.normal + self.d


@dataclass
class LidarScan:
    """A preprocessed scan: points in the LiDAR frame plus the fitted road plane."""

    points: np.ndarray
    plane: RoadPlane


def load_point_cloud(path: str | Path) -> np.ndarray:
    """Load an (N, 3) float array from .pcd/.ply (Open3D), KITTI .bin, .npy or text."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext in {".pcd", ".ply"}:
        import open3d as o3d

        pts = np.asarray(o3d.io.read_point_cloud(str(path)).points, dtype=float)
    elif ext == ".bin":  # KITTI: float32 x, y, z, intensity
        pts = np.fromfile(str(path), dtype=np.float32).reshape(-1, 4)[:, :3].astype(float)
    elif ext == ".npy":
        pts = np.load(str(path)).astype(float)[:, :3]
    elif ext in {".csv", ".txt", ".xyz"}:
        pts = np.loadtxt(str(path), delimiter="," if ext == ".csv" else None, ndmin=2)[:, :3]
    else:
        raise ValueError(f"Unsupported point-cloud format '{ext}'")
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"Expected (N, 3) points from {path}, got {pts.shape}")
    return pts


def crop(points: np.ndarray, cfg: dict[str, Any] | None = None) -> np.ndarray:
    """Keep only points inside the configured x/y/z box."""
    box = (cfg or load_config("lidar"))["crop"]
    mask = np.ones(len(points), dtype=bool)
    for axis, key in enumerate(("x_m", "y_m", "z_m")):
        lo, hi = box[key]
        mask &= (points[:, axis] >= lo) & (points[:, axis] <= hi)
    return points[mask]


def voxel_downsample(points: np.ndarray, voxel_size_m: float) -> np.ndarray:
    """Average points inside each voxel (pure NumPy, deterministic)."""
    if len(points) == 0 or voxel_size_m <= 0:
        return points
    keys = np.floor(points / voxel_size_m).astype(np.int64)
    _, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    sums = np.zeros((len(counts), 3))
    np.add.at(sums, inverse, points)
    return sums / counts[:, None]


def fit_road_plane(points: np.ndarray, cfg: dict[str, Any] | None = None) -> RoadPlane:
    """RANSAC road-plane fit with Open3D, normal oriented upwards."""
    import open3d as o3d

    rp = (cfg or load_config("lidar"))["road_plane"]
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    (a, b, c, d), _ = pcd.segment_plane(
        distance_threshold=rp["distance_threshold_m"], ransac_n=rp["ransac_n"], num_iterations=rp["iterations"]
    )
    norm = float(np.linalg.norm([a, b, c]))
    a, b, c, d = (v / norm for v in (a, b, c, d))
    if c < 0:
        a, b, c, d = -a, -b, -c, -d
    return RoadPlane(float(a), float(b), float(c), float(d))


def preprocess(points: np.ndarray, cfg: dict[str, Any] | None = None) -> LidarScan | None:
    """Crop, downsample and fit the road plane. Returns None if too few points remain."""
    cfg = cfg or load_config("lidar")
    pts = voxel_downsample(crop(points, cfg), cfg["voxel_size_m"])
    if len(pts) < cfg["min_points_after_crop"]:
        return None
    return LidarScan(pts, fit_road_plane(pts, cfg))


class LidarSequence:
    """A folder of LiDAR scans (sorted by name) played back at ``frame_rate_hz``.

    Scan ``i`` is assumed to be captured at ``i / frame_rate_hz`` seconds, so it can be
    matched to a video frame by timestamp.
    """

    def __init__(self, folder: str | Path, cfg: dict[str, Any] | None = None) -> None:
        self.cfg = cfg or load_config("lidar")
        self.files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in CLOUD_EXTS)
        if not self.files:
            raise FileNotFoundError(f"No point clouds in {folder}")
        self.times = [i / self.cfg["frame_rate_hz"] for i in range(len(self.files))]
        self._cache: dict[int, LidarScan | None] = {}

    def __len__(self) -> int:
        return len(self.files)

    def index_at(self, timestamp_s: float) -> int | None:
        """Nearest scan index to ``timestamp_s`` (None if beyond half a period of the ends)."""
        half = 0.5 / self.cfg["frame_rate_hz"]
        if timestamp_s < -half or timestamp_s > self.times[-1] + half:
            return None
        i = bisect.bisect_left(self.times, timestamp_s)
        if i == len(self.times) or (i > 0 and timestamp_s - self.times[i - 1] < self.times[i] - timestamp_s):
            i -= 1
        return i

    def scan_at(self, timestamp_s: float) -> LidarScan | None:
        """Preprocessed scan nearest to ``timestamp_s`` (cached)."""
        i = self.index_at(timestamp_s)
        if i is None:
            return None
        if i not in self._cache:
            self._cache = {i: preprocess(load_point_cloud(self.files[i]), self.cfg)}  # keep one scan
        return self._cache[i]
