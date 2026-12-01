from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from capture.make_demo_video import approach_frames, make_video
from capture.source import FrameSource, SourceKind, detect_kind


def _write_video(path: Path, n: int = 12, fps: float = 10.0, size: tuple[int, int] = (64, 48)) -> Path:
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for i in range(n):
        w.write(np.full((size[1], size[0], 3), i * 10, np.uint8))
    w.release()
    return path


def test_detect_kind() -> None:
    assert detect_kind(0) is SourceKind.WEBCAM
    assert detect_kind("1") is SourceKind.WEBCAM
    assert detect_kind("a/road.JPG") is SourceKind.PHOTO
    assert detect_kind("drive.mp4") is SourceKind.VIDEO
    with pytest.raises(ValueError):
        detect_kind("notes.txt")


def test_photo_yields_single_frame(tmp_path: Path) -> None:
    p = tmp_path / "road.png"
    cv2.imwrite(str(p), np.zeros((30, 40, 3), np.uint8))
    frames = list(FrameSource(p))
    assert len(frames) == 1
    assert frames[0].kind is SourceKind.PHOTO and frames[0].size == (40, 30)


def test_video_frames_and_timestamps(tmp_path: Path) -> None:
    src = FrameSource(_write_video(tmp_path / "v.mp4", n=12, fps=10.0))
    frames = list(src)
    assert len(frames) == 12
    assert src.fps == pytest.approx(10.0)
    assert frames[5].timestamp_s == pytest.approx(0.5)


def test_max_frames_limits_video(tmp_path: Path) -> None:
    assert len(list(FrameSource(_write_video(tmp_path / "v.mp4"), max_frames=4))) == 4


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        FrameSource(tmp_path / "nope.mp4")


def test_demo_video_zooms_towards_bottom(tmp_path: Path) -> None:
    img = np.zeros((100, 100, 3), np.uint8)
    img[90:, 45:55] = 255  # bright patch at bottom centre
    frames = approach_frames(img, 5, (100, 100), 2.0)
    assert len(frames) == 5
    assert (frames[-1] > 0).sum() > (frames[0] > 0).sum()  # patch grows as we "approach"
    photo = tmp_path / "p.png"
    cv2.imwrite(str(photo), img)
    out = make_video([photo], tmp_path / "demo.mp4", 10.0, 0.5, (64, 64), 1.5)
    assert len(list(FrameSource(out))) == 5
