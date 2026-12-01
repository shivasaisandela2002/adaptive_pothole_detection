from __future__ import annotations

import pytest

from measurement.measure import Measurement
from risk.scorer import RiskLevel, VehicleType, assess, driver_warning, level_for_score


def m(depth: float, area: float, estimated: bool = False) -> Measurement:
    return Measurement(depth, 50, 40, area, area * depth / 2, 10.0, estimated, "camera" if estimated else "lidar")


def test_level_thresholds() -> None:
    assert level_for_score(0.0) is RiskLevel.LOW
    assert level_for_score(0.3) is RiskLevel.MEDIUM
    assert level_for_score(0.6) is RiskLevel.HIGH
    assert level_for_score(0.99) is RiskLevel.CRITICAL


def test_small_shallow_is_low_big_deep_is_critical() -> None:
    assert assess(m(1.0, 200), "four_wheeler").level is RiskLevel.LOW
    assert assess(m(14.0, 6000), "four_wheeler").level is RiskLevel.CRITICAL


def test_two_wheeler_is_riskier_than_four_wheeler() -> None:
    meas = m(6.0, 2500)
    two, four = assess(meas, VehicleType.TWO_WHEELER), assess(meas, VehicleType.FOUR_WHEELER)
    assert two.score > four.score and two.level.rank >= four.level.rank


def test_critical_depth_override_for_two_wheeler() -> None:
    r = assess(m(10.5, 100), "two_wheeler")  # tiny but deep
    assert r.level is RiskLevel.CRITICAL
    assert any("critical limit" in x for x in r.reasons)


def test_estimated_flag_carries_through() -> None:
    r = assess(m(5, 1000, estimated=True), "four_wheeler")
    assert r.estimated is True and r.to_dict()["estimated"] is True
    assert any("estimated" in x for x in r.reasons)


def test_driver_warning_by_time_to_reach() -> None:
    high = assess(m(14.0, 6000), "four_wheeler")
    w = driver_warning(high, distance_m=20.0, speed_kmh=36.0)  # 10 m/s -> 2 s
    assert w is not None and w.time_to_reach_s == pytest.approx(2.0)
    assert "SLOW DOWN" in w.message
    assert driver_warning(high, distance_m=200.0, speed_kmh=36.0) is None
    assert driver_warning(high, distance_m=None) is None


def test_no_warning_for_low_and_default_speed_used() -> None:
    low = assess(m(1.0, 100), "two_wheeler")
    assert driver_warning(low, distance_m=1.0, speed_kmh=50) is None
    mid = assess(m(5.0, 2000, estimated=True), "two_wheeler")
    w = driver_warning(mid, distance_m=5.0)  # default two-wheeler speed 30 km/h
    assert w is not None and "(est.)" in w.message
