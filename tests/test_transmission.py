from __future__ import annotations

from pathlib import Path

import pytest

from configs import load_config
from transmission.payload import OutboxQueue, PotholeEvent, build_event, channel_order, from_lora_bytes, to_lora_bytes


def make_event(level: str = "HIGH", estimated: bool = True) -> PotholeEvent:
    return build_event(
        lat=17.385044,
        lon=78.486671,
        ward={"id": "GHMC-W065", "name": "Charminar"},
        risk={"level": level, "score": 0.61, "vehicle_type": "two_wheeler"},
        measurement={"depth_cm": 7.25, "length_cm": 80.0, "width_cm": 60.0, "area_cm2": 3770.0,
                     "volume_cm3": 13666.0, "estimated": estimated, "method": "camera" if estimated else "lidar"},
        confidence=0.876,
        source="video",
        track_id=4,
    )


def test_event_json_round_trip() -> None:
    e = make_event()
    back = PotholeEvent.from_dict({**e.to_dict(), "unknown_field": 1})
    assert back == e
    assert '"estimated":true' in e.to_json()


def test_lora_frame_round_trip_and_size() -> None:
    e = make_event("CRITICAL", estimated=False)
    frame = to_lora_bytes(e)
    assert len(frame) <= load_config("transmission")["lora"]["max_payload_bytes"]
    d = from_lora_bytes(frame)
    assert d["risk_level"] == "CRITICAL" and d["estimated"] is False and d["measurement_method"] == "lidar"
    assert d["vehicle_type"] == "two_wheeler"
    assert d["lat"] == pytest.approx(e.lat, abs=1e-6) and d["lon"] == pytest.approx(e.lon, abs=1e-6)
    assert d["depth_cm"] == pytest.approx(7.2, abs=0.11) and d["area_cm2"] == 3770
    assert d["event_id_prefix"] == e.event_id[:8]


def test_lora_keeps_estimated_label() -> None:
    assert from_lora_bytes(to_lora_bytes(make_event(estimated=True)))["estimated"] is True


def test_channel_order_4g_then_lora() -> None:
    assert channel_order() == ["4g", "lora"]


def test_outbox_queue(tmp_path: Path) -> None:
    q = OutboxQueue(tmp_path / "q.jsonl")
    assert len(q) == 0 and q.drain() == []
    a, b = make_event(), make_event("LOW")
    q.push(a)
    q.push(b)
    assert len(q) == 2
    assert [e.event_id for e in q.drain()] == [a.event_id, b.event_id]
    assert len(q) == 0
