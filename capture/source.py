"""Camera input: video files, single photos, or a live webcam, as one frame stream."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

PHOTO_EXTS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"})
VIDEO_EXTS: frozenset[str] = frozenset({".mp4", ".avi", ".mov", ".mkv", ".m4v", ".wmv"})


class SourceKind(str, Enum):
    VIDEO = "video"
    PHOTO = "photo"
    WEBCAM = "webcam"


@dataclass
class Frame:
    """One BGR frame and where it came from."""

    index: int
    timestamp_s: float
    image: np.ndarray
    kind: SourceKind

    @property
    def size(self) -> tuple[int, int]:
        """(width, height) in pixels."""
        h, w = self.image.shape[:2]
        return w, h


def detect_kind(source: str | int | Path) -> SourceKind:
    """Classify a source: an int / digit string is a webcam index, else by file extension."""
    if isinstance(source, int) or (isinstance(source, str) and source.isdigit()):
        return SourceKind.WEBCAM
    ext = Path(source).suffix.lower()
    if ext in PHOTO_EXTS:
        return SourceKind.PHOTO
    if ext in VIDEO_EXTS:
        return SourceKind.VIDEO
    raise ValueError(f"Unsupported input '{source}'. Photos: {sorted(PHOTO_EXTS)}; videos: {sorted(VIDEO_EXTS)}")


class FrameSource:
    """Iterate frames from a video file, a photo, or a webcam index.

    >>> for frame in FrameSource("road.mp4"): ...
    """

    def __init__(self, source: str | int | Path, max_frames: int | None = None) -> None:
        self.source = source
        self.kind = detect_kind(source)
        self.max_frames = max_frames
        self.fps: float = 1.0
        self.frame_count: int | None = 1 if self.kind is SourceKind.PHOTO else None
        if self.kind is SourceKind.PHOTO and not Path(source).is_file():
            raise FileNotFoundError(source)
        if self.kind is SourceKind.VIDEO and not Path(source).is_file():
            raise FileNotFoundError(source)
        if self.kind is not SourceKind.PHOTO:
            self._probe()

    def _open(self) -> cv2.VideoCapture:
        target = int(self.source) if self.kind is SourceKind.WEBCAM else str(self.source)
        cap = cv2.VideoCapture(target)
        if not cap.isOpened():
            raise IOError(f"Cannot open {self.kind.value} source '{self.source}'")
        return cap

    def _probe(self) -> None:
        cap = self._open()
        fps = cap.get(cv2.CAP_PROP_FPS)
        self.fps = float(fps) if fps and fps > 0 else 30.0
        if self.kind is SourceKind.VIDEO:
            count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.frame_count = count if count > 0 else None
        cap.release()

    def __iter__(self) -> Iterator[Frame]:
        if self.kind is SourceKind.PHOTO:
            image = read_image(Path(self.source))
            yield Frame(0, 0.0, image, self.kind)
            return
        cap = self._open()
        try:
            index = 0
            while self.max_frames is None or index < self.max_frames:
                ok, image = cap.read()
                if not ok or image is None:
                    break
                yield Frame(index, index / self.fps, image, self.kind)
                index += 1
        finally:
            cap.release()


def read_image(path: Path) -> np.ndarray:
    """Read an image as BGR; works with non-ASCII Windows paths (unlike cv2.imread)."""
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise IOError(f"Cannot decode image '{path}'")
    return image
