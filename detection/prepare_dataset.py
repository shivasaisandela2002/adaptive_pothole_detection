"""Import the Roboflow pothole dataset (from the original YOLO11n repo) for training.

Copies ``train/ valid/ test/`` into ``data/raw/pothole`` (git-ignored), writes a
``data.yaml`` with an absolute path and a clean ``pothole`` class name, and
optionally copies the legacy YOLO11n ``best.pt`` to ``models/pothole_yolo11n.pt``.

Usage:
    python -m detection.prepare_dataset --src path/to/old_repo [--legacy-weights]
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import yaml

from configs import load_config, project_path

SPLITS: dict[str, str] = {"train": "train", "val": "valid", "test": "test"}
IMAGE_EXTS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})


def count_images(folder: Path) -> int:
    """Number of image files in ``folder`` (0 if it does not exist)."""
    if not folder.is_dir():
        return 0
    return sum(1 for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS)


def write_data_yaml(dataset_dir: Path, class_name: str) -> Path:
    """Write an Ultralytics ``data.yaml`` for ``dataset_dir`` and return its path."""
    data = {
        "path": str(dataset_dir.resolve()).replace("\\", "/"),
        **{split: f"{folder}/images" for split, folder in SPLITS.items()},
        "nc": 1,
        "names": [class_name],
    }
    out = dataset_dir / "data.yaml"
    out.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return out


def prepare(src: Path, legacy_weights: bool = False) -> Path:
    """Copy the dataset from ``src`` and return the generated ``data.yaml`` path."""
    cfg = load_config("training")
    dest = project_path(cfg["dataset_dir"])
    for folder in SPLITS.values():
        src_split = src / folder
        if not (src_split / "images").is_dir() or not (src_split / "labels").is_dir():
            raise FileNotFoundError(f"Missing {src_split}/images or /labels")
        shutil.copytree(src_split, dest / folder, dirs_exist_ok=True)
        print(f"{folder:>5}: {count_images(dest / folder / 'images')} images")
    if legacy_weights and (src / "best.pt").is_file():
        target = project_path("models/pothole_yolo11n.pt")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / "best.pt", target)
        print(f"legacy YOLO11n weights -> {target}")
    out = write_data_yaml(dest, cfg["class_name"])
    print(f"data.yaml -> {out}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", type=Path, required=True, help="folder containing train/ valid/ test/")
    parser.add_argument("--legacy-weights", action="store_true", help="also copy best.pt (YOLO11n)")
    args = parser.parse_args()
    prepare(args.src, args.legacy_weights)


if __name__ == "__main__":
    main()
