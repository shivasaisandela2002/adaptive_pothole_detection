"""Accuracy of every available pothole model (YOLO26n vs legacy YOLO11n) on a dataset split.

Usage:
    python -m detection.evaluate                 # test split, all weights in configs/detection.yaml
    python -m detection.evaluate --split val --weights models/pothole_yolo26n.pt
Writes results/metrics.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from configs import load_config, project_path


def f1(precision: float, recall: float) -> float:
    return 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0


def evaluate(weights: Path, data_yaml: Path, split: str) -> dict[str, Any]:
    from ultralytics import YOLO

    cfg = load_config("detection")
    m = YOLO(str(weights)).val(data=str(data_yaml), split=split, imgsz=cfg["imgsz"], device=cfg["device"],
                               plots=False, verbose=False)
    r = m.results_dict
    p, rc = float(r["metrics/precision(B)"]), float(r["metrics/recall(B)"])
    return {
        "model": weights.stem,
        "split": split,
        "precision": round(p, 4),
        "recall": round(rc, 4),
        "f1": round(f1(p, rc), 4),
        "map50": round(float(r["metrics/mAP50(B)"]), 4),
        "map50_95": round(float(r["metrics/mAP50-95(B)"]), 4),
        "inference_ms_per_img": round(float(m.speed["inference"]), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--weights", nargs="*", default=None)
    parser.add_argument("--data", type=Path, default=None)
    args = parser.parse_args()
    data_yaml = args.data or project_path(load_config("training")["dataset_dir"]) / "data.yaml"
    names = args.weights or load_config("detection")["weights_candidates"]
    weights = [project_path(w) for w in names if project_path(w).is_file()]
    if not weights:
        raise SystemExit("No weights found to evaluate")
    rows = [evaluate(w, data_yaml, args.split) for w in weights]
    out = project_path("results/metrics.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"\n{'model':<22}{'P':>8}{'R':>8}{'F1':>8}{'mAP50':>8}{'mAP50-95':>10}{'ms/img':>9}")
    for r in rows:
        print(f"{r['model']:<22}{r['precision']:>8.3f}{r['recall']:>8.3f}{r['f1']:>8.3f}{r['map50']:>8.3f}"
              f"{r['map50_95']:>10.3f}{r['inference_ms_per_img']:>9.1f}")
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
