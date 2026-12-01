"""Transmission payloads: build, serialise and queue pothole events.

This module never touches the network (project rule). ``alerts/`` sends what is built
here: full JSON over 4G (main) and a compact binary frame over LoRa (backup).
"""
from __future__ import annotations

import json
import struct
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from configs import load_config, project_path

LEVEL_CODES: dict[str, int] = {"LOW": 0, "MEDIUM": 1, "HIGH": 2, "CRITICAL": 3}
VEHICLE_CODES: dict[str, int] = {"two_wheeler": 0, "four_wheeler": 1}
# LoRa frame: version, flags, lat*1e6, lon*1e6, depth mm, area cm2, length cm, width cm, unix time, event id prefix
LORA_FORMAT = "<BBiiHIHHI4s"
FLAG_ESTIMATED, FLAG_LIDAR = 0x01, 0x02


@dataclass
class PotholeEvent:
    event_id: str
    timestamp_utc: str
    lat: float
    lon: float
    ward_id: str
    ward_name: str
    risk_level: str
    risk_score: float
    vehicle_type: str
    estimated: bool
    depth_cm: float
    length_cm: float
    width_cm: float
    area_cm2: float
    volume_cm3: float
    measurement_method: str
    confidence: float
    source: str
    track_id: int | None = None
    snapshot: str | None = None
    location_source: str = "unknown"      # device | exif | nmea | manual | default
    gps_accuracy_m: float | None = None
    schema_version: int = field(default_factory=lambda: load_config("transmission")["schema_version"])

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), separators=(",", ":"))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PotholeEvent":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known})


def new_event_id() -> str:
    return uuid.uuid4().hex


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def build_event(
    *,
    lat: float,
    lon: float,
    ward: dict[str, Any],
    risk: dict[str, Any],
    measurement: dict[str, Any],
    confidence: float,
    source: str,
    track_id: int | None = None,
    snapshot: str | None = None,
    location_source: str = "unknown",
    gps_accuracy_m: float | None = None,
) -> PotholeEvent:
    """Assemble an event from the pipeline's dict outputs (risk / measurement ``to_dict()``)."""
    return PotholeEvent(
        event_id=new_event_id(),
        timestamp_utc=utc_now_iso(),
        lat=round(lat, 6),
        lon=round(lon, 6),
        ward_id=ward["id"],
        ward_name=ward["name"],
        risk_level=risk["level"],
        risk_score=risk["score"],
        vehicle_type=risk["vehicle_type"],
        estimated=bool(measurement["estimated"]),
        depth_cm=measurement["depth_cm"],
        length_cm=measurement["length_cm"],
        width_cm=measurement["width_cm"],
        area_cm2=measurement["area_cm2"],
        volume_cm3=measurement["volume_cm3"],
        measurement_method=measurement["method"],
        confidence=round(confidence, 3),
        source=source,
        track_id=track_id,
        snapshot=snapshot,
        location_source=location_source,
        gps_accuracy_m=round(gps_accuracy_m, 1) if gps_accuracy_m is not None else None,
    )


def _clamp_u(value: float, bits: int) -> int:
    return max(0, min(int(round(value)), (1 << bits) - 1))


def to_lora_bytes(event: PotholeEvent) -> bytes:
    """Pack the essentials into a fixed 28-byte frame for LoRa."""
    flags = (FLAG_ESTIMATED if event.estimated else 0) | (FLAG_LIDAR if event.measurement_method == "lidar" else 0)
    flags |= LEVEL_CODES[event.risk_level] << 2 | VEHICLE_CODES[event.vehicle_type] << 4
    ts = int(datetime.fromisoformat(event.timestamp_utc).timestamp())
    frame = struct.pack(
        LORA_FORMAT,
        event.schema_version,
        flags,
        int(round(event.lat * 1e6)),
        int(round(event.lon * 1e6)),
        _clamp_u(event.depth_cm * 10, 16),
        _clamp_u(event.area_cm2, 32),
        _clamp_u(event.length_cm, 16),
        _clamp_u(event.width_cm, 16),
        ts,
        bytes.fromhex(event.event_id[:8]),
    )
    limit = load_config("transmission")["lora"]["max_payload_bytes"]
    if len(frame) > limit:
        raise ValueError(f"LoRa frame {len(frame)} B exceeds {limit} B")
    return frame


def from_lora_bytes(frame: bytes) -> dict[str, Any]:
    """Decode a LoRa frame (used by the receiving gateway / tests)."""
    ver, flags, lat, lon, depth_mm, area, length, width, ts, eid = struct.unpack(LORA_FORMAT, frame)
    levels = {v: k for k, v in LEVEL_CODES.items()}
    vehicles = {v: k for k, v in VEHICLE_CODES.items()}
    return {
        "schema_version": ver,
        "estimated": bool(flags & FLAG_ESTIMATED),
        "measurement_method": "lidar" if flags & FLAG_LIDAR else "camera",
        "risk_level": levels[(flags >> 2) & 0x3],
        "vehicle_type": vehicles[(flags >> 4) & 0x1],
        "lat": lat / 1e6,
        "lon": lon / 1e6,
        "depth_cm": depth_mm / 10.0,
        "area_cm2": float(area),
        "length_cm": float(length),
        "width_cm": float(width),
        "timestamp_utc": datetime.fromtimestamp(ts, timezone.utc).isoformat(timespec="seconds"),
        "event_id_prefix": eid.hex(),
    }


def channel_order() -> list[str]:
    """Channels to try, in order (4G main, LoRa backup)."""
    return list(load_config("transmission")["channels_in_order"])


class OutboxQueue:
    """Append-only JSONL queue for events no channel could deliver; retried later."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = project_path(path or load_config("transmission")["queue_file"])

    def push(self, event: PotholeEvent) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(event.to_json() + "\n")

    def drain(self) -> list[PotholeEvent]:
        """Remove and return every queued event."""
        if not self.path.is_file():
            return []
        lines = self.path.read_text(encoding="utf-8").splitlines()
        self.path.unlink()
        return [PotholeEvent.from_dict(json.loads(line)) for line in lines if line.strip()]

    def __len__(self) -> int:
        if not self.path.is_file():
            return 0
        return sum(1 for line in self.path.read_text(encoding="utf-8").splitlines() if line.strip())
