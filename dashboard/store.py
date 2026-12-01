"""Pothole store for the cloud dashboard (JSONL file, thread-safe).

Reports of the same physical pothole (closer than ``dedupe_radius_m``) are merged:
the record keeps the highest risk, the latest measurement and a report count.
"""
from __future__ import annotations

import json
import math
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from configs import load_config, project_path
from location.gps import haversine_m

LEVEL_RANK: dict[str, int] = {"LOW": 0, "MEDIUM": 1, "HIGH": 2, "CRITICAL": 3}
STATUSES: tuple[str, ...] = ("open", "in_progress", "repaired")
REQUIRED: tuple[str, ...] = ("event_id", "lat", "lon", "risk_level", "estimated")


LOCATION_KEYS: tuple[str, ...] = ("lat", "lon", "gps_accuracy_m", "location_source")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _accuracy(row: dict[str, Any]) -> float:
    """GPS accuracy radius in metres (unknown = worst)."""
    acc = row.get("gps_accuracy_m")
    return float(acc) if acc is not None else math.inf


class PotholeStore:
    def __init__(self, path: str | Path | None = None) -> None:
        cfg = load_config("dashboard")
        self.path = project_path(path or cfg["store_file"])
        self.radius_m = cfg["dedupe_radius_m"]
        self._lock = threading.Lock()

    def _read(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        return [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def _write(self, rows: list[dict[str, Any]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        tmp.replace(self.path)

    def all(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._read()
        return sorted(rows, key=lambda r: (LEVEL_RANK.get(r["risk_level"], 0), r["last_seen"]), reverse=True)

    def get(self, pothole_id: str) -> dict[str, Any] | None:
        return next((r for r in self.all() if r["pothole_id"] == pothole_id), None)

    def upsert(self, event: dict[str, Any]) -> dict[str, Any]:
        """Add a transmitted event; returns the (new or merged) pothole record."""
        missing = [k for k in REQUIRED if k not in event]
        if missing:
            raise ValueError(f"event missing fields: {missing}")
        with self._lock:
            rows = self._read()
            target = next((r for r in rows if event["event_id"] in r["event_ids"]), None)
            if target is None:
                near = [
                    (haversine_m(r["lat"], r["lon"], event["lat"], event["lon"]), r)
                    for r in rows
                    if r["status"] != "repaired"
                ]
                near = [x for x in near if x[0] <= self.radius_m]
                target = min(near, key=lambda x: x[0])[1] if near else None
            if target is None:
                record = {
                    **event,
                    "pothole_id": uuid.uuid4().hex[:12],
                    "event_ids": [event["event_id"]],
                    "reports": 1,
                    "status": "open",
                    "first_seen": _now(),
                    "last_seen": _now(),
                }
                rows.append(record)
            else:
                record = target
                prev_level = record["risk_level"]
                keep = {k: record[k] for k in ("pothole_id", "event_ids", "reports", "status", "first_seen")}
                old_loc = {k: record.get(k) for k in LOCATION_KEYS}
                better_fix = _accuracy(event) < _accuracy(record)
                record.clear()
                record.update(event)
                record.update(keep)
                if not better_fix:  # keep the most accurate GPS position seen so far
                    record.update(old_loc)
                if event["event_id"] not in record["event_ids"]:
                    record["event_ids"].append(event["event_id"])
                    record["reports"] += 1
                if LEVEL_RANK[prev_level] > LEVEL_RANK[event["risk_level"]]:
                    record["risk_level"] = prev_level
                record["last_seen"] = _now()
            self._write(rows)
            return dict(record)

    def set_status(self, pothole_id: str, status: str) -> dict[str, Any]:
        if status not in STATUSES:
            raise ValueError(f"status must be one of {STATUSES}")
        with self._lock:
            rows = self._read()
            for r in rows:
                if r["pothole_id"] == pothole_id:
                    r["status"] = status
                    r["last_seen"] = _now()
                    self._write(rows)
                    return dict(r)
        raise KeyError(pothole_id)

    def by_ward(self) -> dict[str, list[dict[str, Any]]]:
        out: dict[str, list[dict[str, Any]]] = {}
        for r in self.all():
            out.setdefault(r.get("ward_id", "unknown"), []).append(r)
        return out
