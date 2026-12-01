"""Risk analysis: LOW / MEDIUM / HIGH / CRITICAL for a pothole and a vehicle type.

* :func:`assess` — static severity of the pothole (what is reported to GHMC / police).
* :func:`driver_warning` — live warning for the rider/driver from distance and speed.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any

from configs import load_config
from measurement.measure import Measurement


class RiskLevel(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"

    @property
    def rank(self) -> int:
        return list(RiskLevel).index(self)


class VehicleType(str, Enum):
    TWO_WHEELER = "two_wheeler"
    FOUR_WHEELER = "four_wheeler"


@dataclass
class RiskAssessment:
    level: RiskLevel
    score: float
    vehicle_type: VehicleType
    estimated: bool
    reasons: list[str]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["level"], d["vehicle_type"], d["score"] = self.level.value, self.vehicle_type.value, round(self.score, 3)
        return d


@dataclass
class DriverWarning:
    level: RiskLevel
    distance_m: float
    time_to_reach_s: float
    message: str


def level_for_score(score: float, cfg: dict[str, Any] | None = None) -> RiskLevel:
    """Map a 0..1 score to a level using the configured lower bounds."""
    levels = (cfg or load_config("risk"))["levels"]
    for name, lower in sorted(levels.items(), key=lambda kv: kv[1], reverse=True):
        if score >= lower:
            return RiskLevel(name)
    return RiskLevel.LOW


def assess(m: Measurement, vehicle: VehicleType | str, cfg: dict[str, Any] | None = None) -> RiskAssessment:
    """Static severity from depth and area, scaled by the vehicle's vulnerability."""
    cfg = cfg or load_config("risk")
    vehicle = VehicleType(vehicle)
    v = cfg["vehicles"][vehicle.value]
    sat = cfg["saturation"]
    depth_n = min(1.0, m.depth_cm / sat["depth_cm"])
    area_n = min(1.0, m.area_cm2 / sat["area_cm2"])
    score = min(1.0, (v["weights"]["depth"] * depth_n + v["weights"]["area"] * area_n) * v["vehicle_factor"])
    level = level_for_score(score, cfg)
    reasons = [f"depth {m.depth_cm:.1f} cm", f"area {m.area_cm2:.0f} cm2", f"{vehicle.value} factor {v['vehicle_factor']}"]
    if m.depth_cm >= v["critical_depth_cm"] and level is not RiskLevel.CRITICAL:
        level = RiskLevel.CRITICAL
        reasons.append(f"depth >= {v['critical_depth_cm']} cm critical limit for {vehicle.value}")
    if m.estimated:
        reasons.append("estimated (camera-only, no LiDAR)")
    return RiskAssessment(level, score, vehicle, m.estimated, reasons)


def driver_warning(
    risk: RiskAssessment,
    distance_m: float | None,
    speed_kmh: float | None = None,
    cfg: dict[str, Any] | None = None,
) -> DriverWarning | None:
    """Warn the driver when the pothole will be reached within the level's warning time."""
    cfg = cfg or load_config("risk")
    window = cfg["driver_warning_s"][risk.level.value]
    if distance_m is None or window <= 0:
        return None
    speed = speed_kmh if speed_kmh and speed_kmh > 0 else cfg["default_speed_kmh"][risk.vehicle_type.value]
    ttr = distance_m / (speed / 3.6)
    if ttr > window:
        return None
    tag = " (est.)" if risk.estimated else ""
    action = "SLOW DOWN" if risk.level.rank >= RiskLevel.HIGH.rank else "CAUTION"
    msg = f"{action}: {risk.level.value} pothole{tag} in {distance_m:.0f} m ({ttr:.1f} s)"
    return DriverWarning(risk.level, distance_m, ttr, msg)
