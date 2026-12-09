import json
from functools import lru_cache
from importlib import resources


@lru_cache(maxsize=1)
def _get_default_station_lists() -> dict[str, dict[str, list[str]]]:
    resource = resources.files("kenmerkendewaarden").joinpath(
        "default_stations.json"
    )
    with resource.open("r", encoding="utf-8") as file:
        return json.load(file)


def get_default_stations(Region: str) -> dict[str, list[str]]:
    """ Return default discharge and water-level stations for a region.
    The function returns a dictionary containing the default WADAR
    location codes for discharge (meas_q) and water-level (meas_wl)
    measurements.

    The list of default stations for a  region is specified in
    default_stations.json. These stations serve as the default locations
    for deriving characteristic river values. The lists are based on the
    previous characteristic-values dataset for the Maas and the June 2026
    Waterinfo.nl station overview.

    Station lists can be overridden or filtered separately through
    the configuration, outside this function.

    Parameters
    ----------
    Region : str
        (River) system: ``"Maas"`` or ``"Rijntakken"``.

    Returns
    -------
    dict[str, list[str]]
        Station lists organized by measurement quantity: ``"meas_q"`` for
        discharge and ``"meas_wl"`` for water level.

    Raises
    ------
    NotImplementedError
        If defaults for the recognized ``"Kust"`` or ``"RMM"`` regions have
        not yet been defined.
    ValueError
        If ``region`` is not a supported or planned region.
    """
    if region in {"Kust", "RMM"}:
        raise NotImplementedError(
            f"Default station lists for {region!r} have not been defined yet"
        )

    station_lists = _get_default_station_lists()
    if region not in station_lists:
        raise ValueError(f"Unknown region: {region}")

    return station_lists[region]
