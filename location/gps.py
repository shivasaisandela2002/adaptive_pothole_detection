"""GPS tagging: NMEA (serial module or recorded log), photo EXIF, or a static fix.

Also maps a coordinate to the nearest GHMC ward (placeholder list in configs/location.yaml).
"""
from __future__ import annotations

import bisect
import math
import os
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol

import pynmea2

from configs import load_config

EARTH_RADIUS_M = 6_371_000.0


@dataclass(frozen=True)
class GeoFix:
    lat: float
    lon: float
    speed_kmh: float | None = None
    source: str = "static"   # static | default | manual | device | exif | nmea
    accuracy_m: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class GpsProvider(Protocol):
    def fix_at(self, timestamp_s: float) -> GeoFix: ...


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in metres."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_M * math.asin(math.sqrt(a))


def nearest_ward(lat: float, lon: float, cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Nearest configured GHMC ward (id, name, distance_m)."""
    wards = (cfg or load_config("location"))["wards"]
    best = min(wards, key=lambda w: haversine_m(lat, lon, w["lat"], w["lon"]))
    return {"id": best["id"], "name": best["name"], "distance_m": round(haversine_m(lat, lon, best["lat"], best["lon"]), 1)}


def parse_nmea_line(line: str, knots_to_kmh: float | None = None) -> tuple[datetime | None, GeoFix] | None:
    """Parse one RMC/GGA sentence into (UTC time or None, fix). None for other/invalid sentences."""
    k2k = knots_to_kmh if knots_to_kmh is not None else load_config("location")["knots_to_kmh"]
    try:
        msg = pynmea2.parse(line.strip())
    except (pynmea2.ParseError, AttributeError, ValueError):
        return None
    if msg.sentence_type == "RMC":
        if getattr(msg, "status", "V") != "A" or not msg.latitude:
            return None
        speed = float(msg.spd_over_grnd) * k2k if msg.spd_over_grnd not in (None, "") else None
        when = datetime.combine(msg.datestamp, msg.timestamp) if msg.datestamp and msg.timestamp else None
        return when, GeoFix(float(msg.latitude), float(msg.longitude), speed, "nmea")
    if msg.sentence_type == "GGA":
        if not msg.gps_qual or int(msg.gps_qual) == 0 or not msg.latitude:
            return None
        return None, GeoFix(float(msg.latitude), float(msg.longitude), None, "nmea")
    return None


class StaticGps:
    """Always returns the same fix (configured default or a user-supplied coordinate)."""

    def __init__(self, lat: float | None = None, lon: float | None = None, source: str = "static",
                 accuracy_m: float | None = None) -> None:
        d = load_config("location")["default_fix"]
        self.fix = GeoFix(lat if lat is not None else d["lat"], lon if lon is not None else d["lon"], None, source, accuracy_m)

    def fix_at(self, timestamp_s: float) -> GeoFix:
        return self.fix


class NmeaLogGps:
    """Replays a recorded NMEA log; t=0 of the video is aligned to the first timed fix."""

    def __init__(self, path: str | Path) -> None:
        k2k = load_config("location")["knots_to_kmh"]
        self.times: list[float] = []
        self.fixes: list[GeoFix] = []
        t0: datetime | None = None
        for line in Path(path).read_text(encoding="utf-8", errors="ignore").splitlines():
            parsed = parse_nmea_line(line, k2k)
            if parsed is None or parsed[0] is None:
                continue
            when, fix = parsed
            t0 = t0 or when
            self.times.append((when - t0).total_seconds())
            self.fixes.append(fix)
        if not self.fixes:
            raise ValueError(f"No valid timed RMC fixes in {path}")

    def fix_at(self, timestamp_s: float) -> GeoFix:
        i = bisect.bisect_right(self.times, timestamp_s) - 1
        return self.fixes[max(0, i)]


class SerialGps:
    """Live NMEA from a serial GPS module (port from SERIAL_PORT in .env)."""

    def __init__(self, port: str | None = None) -> None:
        import serial  # pyserial

        cfg = load_config("location")["serial"]
        port = port or os.getenv("SERIAL_PORT")
        if not port:
            raise ValueError("Set SERIAL_PORT in .env for a live GPS module")
        baud = int(os.getenv("SERIAL_BAUDRATE", cfg["baudrate"]))
        self.conn = serial.Serial(port, baud, timeout=cfg["timeout_s"])
        self.last: GeoFix = StaticGps(source="default").fix

    def fix_at(self, timestamp_s: float) -> GeoFix:
        """Drain buffered sentences and return the newest valid fix."""
        while self.conn.in_waiting:
            parsed = parse_nmea_line(self.conn.readline().decode("ascii", errors="ignore"))
            if parsed is not None:
                self.last = parsed[1]
        return self.last


def _dms_to_decimal(dms: Any, ref: str) -> float:
    deg = float(dms[0]) + float(dms[1]) / 60.0 + float(dms[2]) / 3600.0
    return -deg if ref in ("S", "W") else deg


def exif_gps(path: str | Path) -> GeoFix | None:
    """GPS from a photo's EXIF metadata, if present."""
    from PIL import Image
    from PIL.ExifTags import GPSTAGS, IFD

    try:
        with Image.open(path) as img:
            gps_ifd = img.getexif().get_ifd(IFD.GPSInfo)
    except (OSError, ValueError):
        return None
    if not gps_ifd:
        return None
    info = {GPSTAGS.get(k, k): v for k, v in gps_ifd.items()}
    if "GPSLatitude" not in info or "GPSLongitude" not in info:
        return None
    try:
        lat = _dms_to_decimal(info["GPSLatitude"], info.get("GPSLatitudeRef", "N"))
        lon = _dms_to_decimal(info["GPSLongitude"], info.get("GPSLongitudeRef", "E"))
    except (TypeError, ValueError, ZeroDivisionError, IndexError):
        return None
    return GeoFix(round(lat, 6), round(lon, 6), None, "exif")
