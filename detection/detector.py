"""YOLO26n pothole detector (Ultralytics), with YOLO11n weights as a fallback."""
from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from configs import load_config, project_path


@dataclass(frozen=True)
class Detection:
    """One pothole bounding box in pixel coordinates (x1, y1, x2, y2)."""

    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_name: str = "pothole"

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        return (self.x1, self.y1, self.x2, self.y2)

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)


class FrameDetector(Protocol):
    """Anything that turns a BGR frame into detections (real model or a test fake)."""

    def detect(self, image: np.ndarray) -> list[Detection]: ...


def resolve_weights(candidates: list[str] | None = None) -> Path:
    """Return the first weights file that exists from ``configs/detection.yaml``."""
    names = candidates if candidates is not None else load_config("detection")["weights_candidates"]
    for name in names:
        path = project_path(name)
        if path.is_file():
            return path
    raise FileNotFoundError(
        "No pothole weights found. Train with `python -m detection.train` or copy weights to one of: "
        + ", ".join(names)
    )


class PotholeDetector:
    """Thin wrapper around an Ultralytics YOLO model."""

    def __init__(self, weights: str | Path | None = None, model: Any | None = None) -> None:
        self.cfg = load_config("detection")
        self._lock = threading.Lock()  # one model shared by upload jobs and live sessions
        if model is not None:
            self.model = model
            self.weights = Path(weights) if weights else None
        else:
            from ultralytics import YOLO  # heavy import, only when a real model is needed

            self.weights = Path(weights) if weights else resolve_weights()
            self.model = YOLO(str(self.weights))

    @property
    def model_name(self) -> str:
        return self.weights.stem if self.weights else "custom"

    def detect(self, image: np.ndarray) -> list[Detection]:
        """Run the model on one BGR image and return pothole detections (thread-safe)."""
        with self._lock:
            results = self.model.predict(
                image,
                conf=self.cfg["conf_threshold"],
                iou=self.cfg["iou_threshold"],
                imgsz=self.cfg["imgsz"],
                device=self.cfg["device"],
                max_det=self.cfg["max_detections"],
                verbose=False,
            )
        return parse_results(results)


def parse_results(results: Any) -> list[Detection]:
    """Convert Ultralytics results into :class:`Detection` objects."""
    detections: list[Detection] = []
    for result in results:
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            continue
        names = getattr(result, "names", {}) or {}
        xyxy = np.asarray(boxes.xyxy.cpu() if hasattr(boxes.xyxy, "cpu") else boxes.xyxy)
        conf = np.asarray(boxes.conf.cpu() if hasattr(boxes.conf, "cpu") else boxes.conf)
        cls = np.asarray(boxes.cls.cpu() if hasattr(boxes.cls, "cpu") else boxes.cls)
        for (x1, y1, x2, y2), c, k in zip(xyxy, conf, cls):
            detections.append(
                Detection(float(x1), float(y1), float(x2), float(y2), float(c), str(names.get(int(k), "pothole")))
            )
    return detections
