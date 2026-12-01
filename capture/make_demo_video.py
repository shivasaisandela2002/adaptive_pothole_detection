"""Build a demo "driving" video from road photos (for testing without dashcam footage).

Each photo is shown with a slow zoom toward the bottom-centre, so potholes move down
and grow like they do when a vehicle approaches them.

Usage:
    python -m capture.make_demo_video --images data/raw/pothole/test/images --count 6 --out data/demo/demo_drive.mp4
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from capture.source import PHOTO_EXTS, read_image


def approach_frames(image: np.ndarray, n_frames: int, size: tuple[int, int], max_zoom: float) -> list[np.ndarray]:
    """Zoom from 1x to ``max_zoom`` anchored at the bottom-centre of ``image``."""
    h, w = image.shape[:2]
    frames = []
    for i in range(n_frames):
        z = 1.0 + (max_zoom - 1.0) * i / max(1, n_frames - 1)
        cw, ch = int(w / z), int(h / z)
        x0, y0 = (w - cw) // 2, h - ch
        frames.append(cv2.resize(image[y0 : y0 + ch, x0 : x0 + cw], size, interpolation=cv2.INTER_LINEAR))
    return frames


def make_video(images: list[Path], out: Path, fps: float, seconds_per_image: float, size: tuple[int, int], max_zoom: float) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        raise IOError(f"Cannot write {out}")
    n = max(2, int(round(fps * seconds_per_image)))
    for path in images:
        for frame in approach_frames(read_image(path), n, size, max_zoom):
            writer.write(frame)
    writer.release()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images", type=Path, required=True, help="folder of road photos")
    parser.add_argument("--count", type=int, default=6)
    parser.add_argument("--out", type=Path, default=Path("data/demo/demo_drive.mp4"))
    parser.add_argument("--fps", type=float, default=15.0)
    parser.add_argument("--seconds", type=float, default=3.0, help="seconds per photo")
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--zoom", type=float, default=1.8)
    args = parser.parse_args()
    images = sorted(p for p in args.images.iterdir() if p.suffix.lower() in PHOTO_EXTS)[: args.count]
    if not images:
        raise SystemExit(f"No photos in {args.images}")
    print(make_video(images, args.out, args.fps, args.seconds, (args.width, args.height), args.zoom))


if __name__ == "__main__":
    main()
