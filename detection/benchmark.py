"""Real-time capability on this machine: detector FPS on video frames, per model.

Usage:
    python -m detection.benchmark --source data/demo/demo_drive.mp4 --frames 100
Writes results/benchmark.json and results/benchmark.png.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from capture.source import FrameSource
from configs import load_config, project_path
from detection.detector import PotholeDetector


def benchmark(weights: Path, frames: list[np.ndarray], warmup: int = 3) -> dict[str, Any]:
    det = PotholeDetector(weights)
    for img in frames[:warmup]:
        det.detect(img)
    times = []
    for img in frames:
        t = time.perf_counter()
        det.detect(img)
        times.append(time.perf_counter() - t)
    ms = 1000 * float(np.mean(times))
    return {"model": weights.stem, "device": det.cfg["device"], "frames": len(frames),
            "ms_per_frame": round(ms, 2), "p95_ms": round(1000 * float(np.percentile(times, 95)), 2),
            "fps": round(1000 / ms, 2)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True, help="video or photo")
    parser.add_argument("--frames", type=int, default=100)
    parser.add_argument("--weights", nargs="*", default=None)
    args = parser.parse_args()
    frames = [f.image for f in FrameSource(args.source, max_frames=args.frames)]
    names = args.weights or load_config("detection")["weights_candidates"]
    rows = [benchmark(project_path(w), frames) for w in names if project_path(w).is_file()]
    out = project_path("results/benchmark.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    for r in rows:
        print(f"{r['model']:<22} {r['ms_per_frame']:>7.1f} ms/frame  {r['fps']:>6.1f} FPS  (p95 {r['p95_ms']:.1f} ms, {r['device']})")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar([r["model"] for r in rows], [r["fps"] for r in rows], color="#2563eb", width=0.5)
    ax.bar_label(bars, fmt="%.1f FPS")
    ax.set_ylabel("Frames per second")
    ax.set_title(f"Pothole detector speed on {rows[0]['device'] if rows else ''}")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(project_path("results/benchmark.png"), dpi=150)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
