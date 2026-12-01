"""Shared fixtures: no secrets, no network, synthetic LiDAR / camera data."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from detection.detector import Detection
from fusion.camera import CameraModel

SECRET_VARS = (
    "CLOUD_INGEST_URL", "FIREBASE_CREDENTIALS_PATH", "FIREBASE_DATABASE_URL", "FIREBASE_PROJECT_ID",
    "FIREBASE_STORAGE_BUCKET", "SMS_PROVIDER", "SMS_ACCOUNT_SID", "SMS_AUTH_TOKEN", "SMS_FROM_NUMBER",
    "DRIVER_PHONE", "GHMC_WARD_PHONE", "POLICE_PHONE", "LORA_SERIAL_PORT", "GEMINI_API_KEY",
    "SERIAL_PORT", "SERIAL_BAUDRATE",
)

LIDAR_HEIGHT_M = 1.4
POTHOLE = {"x": 8.0, "y": 0.0, "a": 0.40, "b": 0.30, "depth": 0.10}  # centre (m), semi-axes (m), depth (m)


@pytest.fixture(autouse=True)
def no_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests never read the real .env and never see real credentials."""
    import alerts.channels

    monkeypatch.setattr(alerts.channels, "load_dotenv", lambda *a, **k: False)
    for var in SECRET_VARS:
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def isolated_dispatcher(tmp_path: Path):
    """An AlertDispatcher whose log and queue live in tmp_path."""
    from alerts.dispatcher import AlertDispatcher
    from transmission.payload import OutboxQueue

    d = AlertDispatcher()
    d.log_path = tmp_path / "alerts.jsonl"
    d.queue = OutboxQueue(tmp_path / "queue.jsonl")
    return d


def road_cloud(step: float = 0.04, pothole: dict | None = None) -> np.ndarray:
    """Flat road (z = -1.4 in the LiDAR frame) with an elliptic paraboloid pothole."""
    p = pothole or POTHOLE
    xs = np.arange(3.0, 15.0, step)
    ys = np.arange(-3.0, 3.0, step)
    xx, yy = np.meshgrid(xs, ys)
    zz = np.full_like(xx, -LIDAR_HEIGHT_M)
    r2 = ((xx - p["x"]) / p["a"]) ** 2 + ((yy - p["y"]) / p["b"]) ** 2
    inside = r2 < 1.0
    zz[inside] -= p["depth"] * (1.0 - r2[inside])
    return np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])


def pothole_points(cloud: np.ndarray, p: dict | None = None) -> np.ndarray:
    p = p or POTHOLE
    r2 = ((cloud[:, 0] - p["x"]) / p["a"]) ** 2 + ((cloud[:, 1] - p["y"]) / p["b"]) ** 2
    return cloud[r2 < 1.0]


def ground_to_pixel(cam: CameraModel, X: float, Z: float) -> tuple[float, float]:
    """Inverse of CameraModel.pixel_to_ground for a road point (lateral X, forward Z)."""
    t = math.radians(cam.pitch_deg)
    Y = cam.height_m
    xc, yc, zc = X, Y * math.cos(t) - Z * math.sin(t), Y * math.sin(t) + Z * math.cos(t)
    return cam.fx * xc / zc + cam.cx, cam.fy * yc / zc + cam.cy


def ground_box(cam: CameraModel, x0: float, x1: float, z0: float, z1: float, conf: float = 0.9) -> Detection:
    """Pixel box enclosing a road rectangle X in [x0, x1], Z in [z0, z1]."""
    pts = [ground_to_pixel(cam, x, z) for x in (x0, x1) for z in (z0, z1)]
    us, vs = [p[0] for p in pts], [p[1] for p in pts]
    return Detection(min(us), min(vs), max(us), max(vs), conf)


class FakeDetector:
    """Returns a scripted list of detections per call."""

    model_name = "fake"

    def __init__(self, script: list[list[Detection]] | None = None, constant: list[Detection] | None = None) -> None:
        self.script = list(script or [])
        self.constant = constant
        self.calls = 0

    def detect(self, image: np.ndarray) -> list[Detection]:
        self.calls += 1
        if self.constant is not None:
            return list(self.constant)
        return self.script.pop(0) if self.script else []
