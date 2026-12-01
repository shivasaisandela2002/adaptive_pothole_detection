"""Fine-tune YOLO26n on the pothole dataset.

Usage:
    python -m detection.train --profile local     # short CPU run (configs/training.yaml)
    python -m detection.train --profile full      # GPU / Colab run

The best checkpoint is copied to ``models/pothole_yolo26n.pt`` (git-ignored), which
``configs/detection.yaml`` picks up automatically.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Any

from configs import load_config, project_path


def train_args(profile: str, data_yaml: Path) -> dict[str, Any]:
    """Build the keyword arguments for ``YOLO.train`` from the config profile."""
    cfg = load_config("training")
    if profile not in cfg["profiles"]:
        raise KeyError(f"Unknown profile '{profile}', choose from {sorted(cfg['profiles'])}")
    return {
        "data": str(data_yaml),
        "project": str(project_path(cfg["runs_dir"])),
        "name": f"{cfg['run_name']}_{profile}",
        "exist_ok": True,
        "seed": cfg["seed"],
        **cfg["profiles"][profile],
    }


def export_best(run_dir: Path) -> Path:
    """Copy ``weights/best.pt`` from a finished run to the configured models path."""
    cfg = load_config("training")
    best = run_dir / "weights" / "best.pt"
    if not best.is_file():
        raise FileNotFoundError(f"No best.pt in {run_dir}")
    target = project_path(cfg["export_to"])
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, target)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--profile", default="local", help="profile name in configs/training.yaml")
    parser.add_argument("--data", type=Path, default=None, help="data.yaml (default: dataset_dir/data.yaml)")
    parser.add_argument("--resume", action="store_true", help="resume the last run of this profile")
    args = parser.parse_args()

    from ultralytics import YOLO  # heavy import kept out of module import time

    cfg = load_config("training")
    data_yaml = args.data or project_path(cfg["dataset_dir"]) / "data.yaml"
    kwargs = train_args(args.profile, data_yaml)
    run_dir = Path(kwargs["project"]) / kwargs["name"]
    if args.resume:
        model = YOLO(str(run_dir / "weights" / "last.pt"))
        model.train(resume=True)
    else:
        model = YOLO(cfg["base_model"])
        model.train(**kwargs)
    print(f"YOLO26n weights -> {export_best(run_dir)}")


if __name__ == "__main__":
    main()
