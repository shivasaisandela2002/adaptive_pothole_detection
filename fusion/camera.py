"""Pinhole camera model with a flat-road (ground-plane) back-projection.

Camera frame: x right, y down, z forward. Ground/world frame: X right, Y down
(height measured from the camera), Z forward along the road.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from configs import load_config


@dataclass(frozen=True)
class CameraModel:
    fx: float
    fy: float
    cx: float
    cy: float
    height_m: float
    pitch_deg: float
    width: int
    height: int

    @classmethod
    def from_config(cls, mount: str, width: int, height: int) -> "CameraModel":
        """Build intrinsics from the configured horizontal FOV for a given frame size.

        ``mount`` is a key of ``mounting`` in ``configs/camera.yaml``
        (``two_wheeler``, ``four_wheeler`` or ``photo``).
        """
        cfg = load_config("camera")
        if mount not in cfg["mounting"]:
            raise KeyError(f"Unknown camera mount '{mount}', choose from {sorted(cfg['mounting'])}")
        m = cfg["mounting"][mount]
        fx = (width / 2.0) / math.tan(math.radians(cfg["hfov_deg"]) / 2.0)
        return cls(fx, fx, width / 2.0, height / 2.0, m["height_m"], m["pitch_deg"], width, height)

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1]], dtype=float)

    def _ray_world(self, u: float, v: float) -> np.ndarray:
        """Direction of the pixel's viewing ray in the level (unpitched) world frame."""
        x, y = (u - self.cx) / self.fx, (v - self.cy) / self.fy
        t = math.radians(self.pitch_deg)
        # camera axes expressed in the world frame for a camera pitched down by t
        return np.array([x, y * math.cos(t) + math.sin(t), -y * math.sin(t) + math.cos(t)])

    def pixel_to_ground(self, u: float, v: float) -> tuple[float, float] | None:
        """(lateral X, forward Z) in metres where the pixel's ray meets the road, or None above the horizon."""
        ray = self._ray_world(u, v)
        if ray[1] <= 1e-6:
            return None
        s = self.height_m / ray[1]
        return float(ray[0] * s), float(ray[2] * s)

    def horizon_v(self) -> float:
        """Image row of the horizon (rays above it never hit the road)."""
        return self.cy - self.fy * math.tan(math.radians(self.pitch_deg))

    def project(self, points_cam: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Project (N, 3) camera-frame points to pixels. Returns (uv (N, 2), in_front mask)."""
        z = points_cam[:, 2]
        in_front = z > 1e-6
        uv = np.full((len(points_cam), 2), np.nan)
        uv[in_front, 0] = self.fx * points_cam[in_front, 0] / z[in_front] + self.cx
        uv[in_front, 1] = self.fy * points_cam[in_front, 1] / z[in_front] + self.cy
        return uv, in_front
