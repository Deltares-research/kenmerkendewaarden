#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Calculate characteristic statistics for a small set of river stations.

The script reads existing measurement NetCDF files for the first two
water-level and discharge stations of the selected river, calculates daily
mean-based statistics, and writes the results to CSV files.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
plt.close('all')
import logging
import kenmerkendewaarden as kw
from kenmerkendewaarden.characteristic_timeseries_statistics import *

# options
region = "Maas"
quantity = "meas_wl"
start_date = pd.Timestamp("2023-01-01 00:00:00+01:00")
end_date = pd.Timestamp("2025-12-31 23:59:59+01:00")

station_list = kw.get_default_stations(region)
# Select only the first two stations for the chosen quantity for testing
stations = station_list[quantity][:2]

# specify working/base directory
dir_base = r'p:\11212765-004-kenmwariv\04_results\Maas\test_git'
dir_measurements = {
    "meas_wl": os.path.join(dir_base, "measurements_wl"),
    "meas_q": os.path.join(dir_base, "measurements_q"),
}
os.makedirs(dir_measurements[quantity] , exist_ok=True)
dir_statistics = os.path.join(dir_base,"characteristic_statistics")
os.makedirs(dir_statistics , exist_ok=True)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("KWR_process")

for station in stations:
    logger.info("Reading %s measurements for %s", quantity, station)
#    kw.retrieve_measurements(
#        dir_output=dir_measurements[quantity],
#        station=station,
#        quantity=quantity,
#        start_date=start_date,
#        end_date=end_date,
#        )
    measurements = kw.read_measurements(
        dir_output=dir_measurements[quantity],
        station=station,
        quantity=quantity,
        nap_correction=False,
        drop_duplicates=False)

    all_stats, year_stats, month_stats = bereken_kenmerkende_waarden(measurements["values"])

    write_statistics(
        station= station,
        quantity = quantity,
        all_statistics = all_stats,
        year_statistics = year_stats,
        month_statistics = month_stats,
        output_directory = dir_statistics)
