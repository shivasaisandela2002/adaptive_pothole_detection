from __future__ import annotations

import pytest

from configs import CONFIG_DIR, load_config, project_path

ALL = sorted(p.stem for p in CONFIG_DIR.glob("*.yaml"))


@pytest.mark.parametrize("name", ALL)
def test_every_config_loads_as_mapping(name: str) -> None:
    assert isinstance(load_config(name), dict)


def test_load_config_returns_independent_copies() -> None:
    a = load_config("risk")
    a["levels"]["CRITICAL"] = -1
    assert load_config("risk")["levels"]["CRITICAL"] != -1


def test_missing_config_raises() -> None:
    with pytest.raises(FileNotFoundError):
        load_config("does_not_exist")


def test_risk_weights_sum_to_one_and_levels_ordered() -> None:
    cfg = load_config("risk")
    for v in cfg["vehicles"].values():
        assert sum(v["weights"].values()) == pytest.approx(1.0)
    lv = cfg["levels"]
    assert lv["LOW"] < lv["MEDIUM"] < lv["HIGH"] < lv["CRITICAL"]


def test_police_routing_is_critical_only() -> None:
    assert load_config("alerts")["routing"]["police"] == ["CRITICAL"]


def test_project_path_resolves_relative_to_root() -> None:
    assert project_path("models").parent == CONFIG_DIR.parent
