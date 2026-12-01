from __future__ import annotations

from functools import reduce
from pathlib import Path

import pytest

from location.gps import NmeaLogGps, StaticGps, exif_gps, haversine_m, nearest_ward, parse_nmea_line


def nmea(body: str) -> str:
    """Wrap a sentence body with a valid checksum."""
    return f"${body}*{reduce(lambda a, c: a ^ ord(c), body, 0):02X}"


RMC_1 = nmea("GPRMC,120000.00,A,1723.1000,N,07829.2000,E,10.0,0.0,201126,,,A")
RMC_2 = nmea("GPRMC,120001.00,A,1723.2000,N,07829.3000,E,20.0,0.0,201126,,,A")
GGA = nmea("GPGGA,120000.00,1723.1000,N,07829.2000,E,1,08,0.9,500.0,M,0.0,M,,")


def test_parse_rmc_with_speed() -> None:
    when, fix = parse_nmea_line(RMC_1)
    assert fix.lat == pytest.approx(17 + 23.1 / 60) and fix.lon == pytest.approx(78 + 29.2 / 60)
    assert fix.speed_kmh == pytest.approx(18.52)
    assert when is not None and fix.source == "nmea"


def test_parse_gga_and_invalid() -> None:
    assert parse_nmea_line(GGA)[1].lat == pytest.approx(17 + 23.1 / 60)
    assert parse_nmea_line("garbage") is None
    assert parse_nmea_line(nmea("GPRMC,120000.00,V,,,,,,,201126,,,N")) is None  # no fix


def test_nmea_log_replay(tmp_path: Path) -> None:
    log = tmp_path / "drive.nmea"
    log.write_text("\n".join([RMC_1, GGA, RMC_2]))
    gps = NmeaLogGps(log)
    assert gps.fix_at(0.5).speed_kmh == pytest.approx(18.52)
    assert gps.fix_at(1.2).speed_kmh == pytest.approx(37.04)


def test_static_gps_default_and_manual() -> None:
    assert StaticGps().fix_at(3).source == "static"
    assert StaticGps(1.0, 2.0, "manual").fix_at(0).lat == 1.0


def test_haversine_and_ward() -> None:
    assert haversine_m(17.0, 78.0, 17.0, 78.0) == 0
    assert haversine_m(17.0, 78.0, 17.001, 78.0) == pytest.approx(111.2, abs=0.5)
    assert nearest_ward(17.3616, 78.4747)["name"] == "Charminar"


def test_exif_gps(tmp_path: Path) -> None:
    from PIL import Image
    from PIL.ExifTags import IFD

    img = Image.new("RGB", (8, 8))
    exif = Image.Exif()
    exif[IFD.GPSInfo] = {1: "N", 2: (17.0, 23.0, 6.0), 3: "E", 4: (78.0, 29.0, 12.0)}
    path = tmp_path / "geo.jpg"
    img.save(path, exif=exif)
    fix = exif_gps(path)
    assert fix is not None and fix.source == "exif"
    assert fix.lat == pytest.approx(17.385, abs=1e-4) and fix.lon == pytest.approx(78.4867, abs=1e-4)
    plain = tmp_path / "plain.jpg"
    img.save(plain)
    assert exif_gps(plain) is None
