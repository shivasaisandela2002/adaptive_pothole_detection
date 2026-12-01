from __future__ import annotations

import io
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from dashboard.app import create_app
from dashboard.store import PotholeStore
from tests.test_transmission import make_event


@pytest.fixture
def store(tmp_path: Path) -> PotholeStore:
    return PotholeStore(tmp_path / "potholes.jsonl")


def event_at(lat: float, lon: float, level: str = "HIGH") -> dict:
    e = make_event(level).to_dict()
    e.update(lat=lat, lon=lon)
    return e


def test_store_dedupes_nearby_reports(store: PotholeStore) -> None:
    a = store.upsert(event_at(17.385000, 78.486000, "CRITICAL"))
    b = store.upsert(event_at(17.385020, 78.486010, "LOW"))  # ~2.5 m away
    assert a["pothole_id"] == b["pothole_id"] and b["reports"] == 2
    assert b["risk_level"] == "CRITICAL"                      # highest risk kept
    store.upsert(event_at(17.39, 78.49))                       # far away -> new pothole
    assert len(store.all()) == 2


def test_store_same_event_is_idempotent(store: PotholeStore) -> None:
    e = event_at(17.0, 78.0)
    store.upsert(e)
    assert store.upsert(e)["reports"] == 1


def test_store_status_and_validation(store: PotholeStore) -> None:
    rec = store.upsert(event_at(17.0, 78.0))
    assert store.set_status(rec["pothole_id"], "repaired")["status"] == "repaired"
    with pytest.raises(ValueError):
        store.set_status(rec["pothole_id"], "gone")
    with pytest.raises(ValueError):
        store.upsert({"lat": 1})


def test_api_ingest_list_status(store: PotholeStore) -> None:
    client = create_app(store=store).test_client()
    r = client.post("/api/potholes", json=event_at(17.385, 78.486, "CRITICAL"))
    assert r.status_code == 201
    pid = r.get_json()["pothole_id"]
    assert client.post("/api/potholes", data="x").status_code == 400
    assert client.post("/api/potholes", json={"lat": 1}).status_code == 400
    assert len(client.get("/api/potholes").get_json()) == 1
    assert client.post(f"/api/potholes/{pid}/status", json={"status": "in_progress"}).get_json()["status"] == "in_progress"
    assert client.post("/api/potholes/nope/status", json={"status": "open"}).status_code == 404


def test_pages_render(store: PotholeStore) -> None:
    store.upsert(event_at(17.385, 78.486, "CRITICAL"))
    client = create_app(store=store).test_client()
    assert b"Analyze a photo or video" in client.get("/").data
    map_html = client.get("/map").data
    assert b"leaflet" in map_html.lower() and b"ESTIMATED" in map_html
    wards = client.get("/wards").data
    assert b"Charminar" in wards
    assert b"estimated" in client.get("/ward/GHMC-W065").data
    assert client.get("/ward/none").status_code == 404


def test_analyze_upload_runs_pipeline(store: PotholeStore, tmp_path: Path) -> None:
    calls: list = []

    class FakePipe:
        def run(self, path, progress=None):
            calls.append(path)
            progress and progress(1, 1)
            ev = make_event("MEDIUM")
            return SimpleNamespace(events=[ev], summary=lambda: {"potholes": 1, "events": [ev.to_dict()],
                                                                  "source_kind": "photo", "model": "fake",
                                                                  "frames": 1, "processing_fps": 1.0, "output_media": None})

    app = create_app(store=store, pipeline_factory=lambda vehicle, gps: FakePipe())
    client = app.test_client()
    ok, buf = cv2.imencode(".jpg", np.zeros((8, 8, 3), np.uint8))
    r = client.post("/analyze", data={"file": (io.BytesIO(buf.tobytes()), "road.jpg"), "vehicle": "two_wheeler"},
                    content_type="multipart/form-data")
    assert r.status_code == 302
    job_url = r.headers["Location"]
    for _ in range(50):
        page = client.get(job_url).data
        if b"done" in page:
            break
        time.sleep(0.05)
    assert b"done" in page and b"MEDIUM" in page and len(store.all()) == 1
    bad = client.post("/analyze", data={"file": (io.BytesIO(b"x"), "notes.txt")}, content_type="multipart/form-data")
    assert bad.status_code == 400


def test_store_keeps_most_accurate_location(store: PotholeStore) -> None:
    rough = {**event_at(17.385000, 78.486000), "gps_accuracy_m": 40.0, "location_source": "device"}
    store.upsert(rough)
    precise = {**event_at(17.385030, 78.486010), "gps_accuracy_m": 4.0, "location_source": "device"}
    rec = store.upsert(precise)
    assert rec["reports"] == 2 and rec["gps_accuracy_m"] == 4.0 and rec["lat"] == 17.38503
    worse = {**event_at(17.385010, 78.486000), "gps_accuracy_m": 60.0}
    assert store.upsert(worse)["lat"] == 17.38503  # a vaguer fix never moves the pothole


def test_pages_ask_for_device_location(store: PotholeStore) -> None:
    client = create_app(store=store).test_client()
    home = client.get("/").get_data(as_text=True)
    assert "navigator.geolocation.getCurrentPosition" in home and "Use my location" in home
    live = client.get("/live").get_data(as_text=True)
    assert "getUserMedia" in live and "watchPosition" in live and "leaflet" in live


def _jpeg(w: int = 640, h: int = 360) -> bytes:
    return cv2.imencode(".jpg", np.full((h, w, 3), 90, np.uint8))[1].tobytes()


def test_live_session_tags_potholes_with_device_gps(store: PotholeStore, isolated_dispatcher) -> None:
    from fusion.camera import CameraModel
    from tests.conftest import FakeDetector, ground_box

    box = ground_box(CameraModel.from_config("two_wheeler", 640, 360), -0.4, 0.4, 8.0, 8.8)
    client = create_app(store=store, detector=FakeDetector(constant=[box]), dispatcher=isolated_dispatcher).test_client()
    sid = client.post("/api/live/start", json={"vehicle": "two_wheeler"}).get_json()["session_id"]
    last = None
    for i in range(4):
        r = client.post("/api/live/frame", data={
            "session_id": sid, "t": str(i * 0.2), "lat": "17.437512", "lon": "78.448233", "accuracy": "6.5",
            "speed_kmh": "36", "frame": (io.BytesIO(_jpeg()), "f.jpg")}, content_type="multipart/form-data")
        assert r.status_code == 200
        last = r.get_json()
    assert last["tracks"][0]["confirmed"] is True and last["tracks"][0]["level"] is not None
    assert last["location"]["source"] == "device" and last["location"]["speed_kmh"] == 36.0
    assert last["warning"] is not None  # 8 m ahead at 36 km/h -> under a second away

    done = client.post("/api/live/stop", json={"session_id": sid}).get_json()
    assert len(done["new_potholes"]) == 1
    p = done["new_potholes"][0]
    assert p["location_source"] == "device" and p["gps_accuracy_m"] == 6.5 and p["estimated"] is True
    rows = store.all()
    assert len(rows) == 1 and rows[0]["lat"] == 17.437512 and rows[0]["ward_name"] == "Ameerpet"


def test_live_rejects_bad_requests(store: PotholeStore, isolated_dispatcher) -> None:
    from tests.conftest import FakeDetector

    client = create_app(store=store, detector=FakeDetector(), dispatcher=isolated_dispatcher).test_client()
    assert client.post("/api/live/start", json={"vehicle": "tank"}).status_code == 400
    r = client.post("/api/live/frame", data={"session_id": "nope", "frame": (io.BytesIO(_jpeg()), "f.jpg")},
                    content_type="multipart/form-data")
    assert r.status_code == 404
    sid = client.post("/api/live/start", json={}).get_json()["session_id"]
    r = client.post("/api/live/frame", data={"session_id": sid, "frame": (io.BytesIO(b"not an image"), "f.jpg")},
                    content_type="multipart/form-data")
    assert r.status_code == 400
    r = client.post("/api/live/frame", data={"session_id": sid, "frame": (io.BytesIO(_jpeg()), "f.jpg")},
                    content_type="multipart/form-data")
    assert r.get_json()["location"]["source"] == "default"  # location denied -> default, still works
    assert client.post("/api/live/stop", json={"session_id": "nope"}).get_json()["potholes"] == 0
