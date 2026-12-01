from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from detection.detector import Detection, PotholeDetector, parse_results, resolve_weights
from detection.evaluate import f1
from detection.prepare_dataset import count_images, write_data_yaml
from detection.train import train_args


def _fake_result(boxes: list[tuple[float, float, float, float]], confs: list[float]) -> SimpleNamespace:
    b = SimpleNamespace(xyxy=np.array(boxes, float), conf=np.array(confs, float), cls=np.zeros(len(boxes)))
    b.__len__ = lambda: len(boxes)  # type: ignore[attr-defined]
    return SimpleNamespace(boxes=_Boxes(b), names={0: "pothole"})


class _Boxes:
    def __init__(self, ns: SimpleNamespace) -> None:
        self.xyxy, self.conf, self.cls = ns.xyxy, ns.conf, ns.cls

    def __len__(self) -> int:
        return len(self.xyxy)


def test_detection_geometry() -> None:
    d = Detection(10, 20, 50, 60, 0.8)
    assert d.width == 40 and d.height == 40 and d.center == (30, 40)


def test_parse_results() -> None:
    dets = parse_results([_fake_result([(1, 2, 3, 4), (5, 6, 7, 8)], [0.9, 0.4])])
    assert [d.bbox for d in dets] == [(1, 2, 3, 4), (5, 6, 7, 8)]
    assert dets[0].class_name == "pothole" and dets[1].confidence == pytest.approx(0.4)


def test_parse_results_empty() -> None:
    assert parse_results([SimpleNamespace(boxes=None)]) == []


def test_detector_uses_config_thresholds() -> None:
    seen: dict = {}

    class Model:
        def predict(self, image, **kwargs):
            seen.update(kwargs)
            return [_fake_result([(0, 0, 10, 10)], [0.7])]

    det = PotholeDetector(model=Model())
    out = det.detect(np.zeros((20, 20, 3), np.uint8))
    assert len(out) == 1
    assert seen["conf"] == det.cfg["conf_threshold"] and seen["imgsz"] == det.cfg["imgsz"]


def test_resolve_weights_prefers_first_existing(tmp_path: Path) -> None:
    b = tmp_path / "b.pt"
    b.write_bytes(b"x")
    assert resolve_weights([str(tmp_path / "a.pt"), str(b)]) == b
    with pytest.raises(FileNotFoundError):
        resolve_weights([str(tmp_path / "none.pt")])


def test_train_args_profiles(tmp_path: Path) -> None:
    args = train_args("local", tmp_path / "data.yaml")
    assert args["device"] == "cpu" and args["epochs"] > 0 and args["name"].endswith("_local")
    with pytest.raises(KeyError):
        train_args("nope", tmp_path / "data.yaml")


def test_write_data_yaml_and_count(tmp_path: Path) -> None:
    (tmp_path / "train" / "images").mkdir(parents=True)
    (tmp_path / "train" / "images" / "a.jpg").write_bytes(b"")
    (tmp_path / "train" / "images" / "b.txt").write_bytes(b"")
    assert count_images(tmp_path / "train" / "images") == 1
    data = yaml.safe_load(write_data_yaml(tmp_path, "pothole").read_text())
    assert data["names"] == ["pothole"] and data["nc"] == 1 and data["val"] == "valid/images"


def test_f1() -> None:
    assert f1(0.5, 0.5) == pytest.approx(0.5)
    assert f1(0.0, 0.0) == 0.0
