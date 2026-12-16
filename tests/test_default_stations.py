import pytest
import json
from pathlib import Path

from kenmerkendewaarden.default_stations import get_default_stations


def test_default_stations_json_matches_expected_regions():
    json_path = (
        Path(__file__).parents[1]
        / "kenmerkendewaarden"
        / "default_stations.json"
    )
    with json_path.open("r", encoding="utf-8") as file:
        station_lists = json.load(file)

    assert set(station_lists) == {"Maas", "Rijntakken"}
    assert set(station_lists["Maas"]) == {"meas_q", "meas_wl"}


@pytest.mark.unittest
def test_get_default_stations_returns_maas_station_lists():
    station_lists = get_default_stations("Maas")
    station_list_q = station_lists["meas_q"]
    station_list_h = station_lists["meas_wl"]

    assert "maastricht.borgharen.maas.beneden" in station_list_q
    assert "maastricht.borgharen.maas.beneden" in station_list_h


@pytest.mark.unittest
@pytest.mark.parametrize("region", ["Kust", "RMM"])
def test_get_default_stations_marks_unconfigured_regions_as_not_implemented(region):
    with pytest.raises(NotImplementedError, match="have not been defined yet"):
        get_default_stations(region)


@pytest.mark.unittest
def test_get_default_stations_rejects_unknown_region():
    with pytest.raises(ValueError, match="Unknown region"):
        get_default_stations("Unknown")
