#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Calculate characteristic statistics for a small set of river stations.

The river discharge limits and selected stations are defined below.
"""

# %% import functions
import os
import pandas as pd
import matplotlib.pyplot as plt

plt.close("all")
import logging
import kenmerkendewaarden as kw

# %% options and input
# options
region = "Maas"
quantities = ["meas_q", "meas_wl"]
start_date = pd.Timestamp("2023-01-01 00:00:00+01:00")
end_date = pd.Timestamp("2025-12-31 23:59:59+01:00")

# River statistics inputs for low flow (discharge limits in m3/s).
LOW_FLOW_THRESHOLDS = {
    "maastricht.borgharen.maas.beneden": 73,
}
# River statistics inputs for summer mean discharge
SUMMER_MEAN_STATIONS = [
    "maastricht.borgharen.maas.beneden",
    "lith.beneden",
]
SUMMER_MEAN_START_DATE = "01-05"
SUMMER_MEAN_END_DATE = "31-10"
NUMBER_TOP_DAILY_MEAN_DISCHARGES = 5

# River statistics inputs for flood peaks, based on the Borgharen WBI2017
# frequency curve. Adjacent rows define discharge categories.
FLOOD_PEAK_THRESHOLDS = {
    "maastricht.borgharen.maas.beneden": pd.DataFrame(
        {
            "return period": [2, 5, 10, 30, 100],
            "discharge": [1439, 1971, 2302, 2776, 3224],
        }
    )
}

FLOOD_PEAK_MINIMUM_SEPARATION_DAYS = 8

# specify working/base directory
dir_base = r"p:\11212765-004-kenmwariv\04_results\Maas\test_git"
dir_measurements = {
    "meas_wl": os.path.join(dir_base, "measurements_wl"),
    "meas_q": os.path.join(dir_base, "measurements_q"),
}
dir_statistics = os.path.join(dir_base, "characteristic_statistics")
os.makedirs(dir_statistics, exist_ok=True)

# %% processing
# Loop over the selected quantities and stations.
default_station_lists = kw.get_default_stations(region)
for quantity in quantities:
    # prepare output directories for quantity
    os.makedirs(dir_measurements[quantity], exist_ok=True)

    # Select only a set of stations for the chosen quantity for example and testing
    if quantity == "meas_wl":
        stations = default_station_lists[quantity][:2]
    elif quantity == "meas_q":
        stations = ["maastricht.borgharen.maas.beneden", "lith.beneden"]
    else:
        raise ValueError(f"Unsupported quantity: {quantity}")

    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger("KWR_process")

    for station in stations:
        file_nc = os.path.join(dir_measurements[quantity], f"{station}_{quantity}.nc")
        if not os.path.exists(file_nc):
            logger.info("Collect %s measurements for %s from WADAR", quantity, station)
            kw.retrieve_measurements(
                dir_output=dir_measurements[quantity],
                station=station,
                quantity=quantity,
                start_date=start_date,
                end_date=end_date,
            )
        else:
            logger.info("Reading existing %s measurements for %s", quantity, station)

        measurements = kw.read_measurements(
            dir_output=dir_measurements[quantity],
            station=station,
            quantity=quantity,
            nap_correction=False,
            drop_duplicates=False,
        )
        # Skip station if no measurements are available
        if measurements is None or measurements.empty:
            logger.info(
                f"No measurements available for {quantity} at {station}, skipping station"
            )
            continue

        logger.info("calculate all_stats, year_stats, month_stats for %s measurements at %s", quantity, station)
        all_stats, year_stats, month_stats = kw.bereken_kenmerkende_waarden(
            measurements["values"]
        )
        logger.info("write all_stats, year_stats, month_stats to #.csv for %s measurements at %s", quantity, station)
        kw.write_statistics(
            station=station,
            quantity=quantity,
            all_statistics=all_stats,
            year_statistics=year_stats,
            month_statistics=month_stats,
            output_directory=dir_statistics,
        )

        if quantity == "meas_q":
            discharge = measurements["values"].rename("discharge")
            daily = kw.calc_daily_mean_values(discharge)
            if station in LOW_FLOW_THRESHOLDS:
                logger.info(
                    "%s is in LOW_FLOW_THRESHOLDS for quantity %s",
                    station, quantity)
                logger.info(
                    "low flow periods are determined for %s at %s",
                     quantity, station
                )
                low_flow_periods = kw.calc_periods_below_threshold(
                    discharge, threshold=LOW_FLOW_THRESHOLDS[station]
                )
                low_flow_periods.to_csv(
                    os.path.join(dir_statistics, f"{station}_low_flow_periods.csv"),
                    sep=";",
                    index=False,
                )

            if station in SUMMER_MEAN_STATIONS:
                logger.info(
                    "%s is in SUMMER_MEAN_STATIONS for quantity %s",
                    station, quantity
                )
                logger.info(
                    "summer mean is determined for %s at %s",
                     quantity, station
                )
                summer_mean = kw.calc_mean_values_for_period(
                    measurements["values"],
                    start_date=SUMMER_MEAN_START_DATE,
                    end_date=SUMMER_MEAN_END_DATE,
                )
                summer_mean.to_csv(
                    os.path.join(
                        dir_statistics, f"{station}_summer_mean_discharge.csv"
                    ),
                    sep=";",
                    index=False,
                )

            top_daily_mean_discharges = kw.calc_top_daily_mean_values(
                measurements["values"], number=NUMBER_TOP_DAILY_MEAN_DISCHARGES
            )
            top_daily_mean_discharges.to_csv(
                os.path.join(
                    dir_statistics, f"{station}_top_daily_mean_discharges.csv"
                ),
                sep=";",
                index=False,
            )

            if station in FLOOD_PEAK_THRESHOLDS:
                logger.info(
                    "%s is in FLOOD_PEAK_THRESHOLDS for quantity %s",
                    station, quantity
                )
                logger.info(
                    "flood peaks are determined for %s at %s",
                     quantity, station
                )
                flood_peaks = kw.calc_independent_flood_peaks(
                    discharge,
                    thresholds=FLOOD_PEAK_THRESHOLDS[station],
                    minimum_separation_days=FLOOD_PEAK_MINIMUM_SEPARATION_DAYS,
                )
                flood_peaks.to_csv(
                    os.path.join(
                        dir_statistics, f"{station}_independent_flood_peaks.csv"
                    ),
                    sep=";",
                    index=False,
                )

            # Plot low- and high-flow statistics
            # Plot low- and high-flow statistics
            if (
                    station in LOW_FLOW_THRESHOLDS
                    or station in FLOOD_PEAK_THRESHOLDS
            ):
                logger.info(
                    "Plot low- and high-flow statistics for %s", station
                )

                fig, ax = kw.plot_low_high_river_statistics(
                    daily=daily,
                    low_flow_periods=(
                        low_flow_periods
                        if station in LOW_FLOW_THRESHOLDS else None
                    ),
                    flood_peaks=(
                        flood_peaks
                        if station in FLOOD_PEAK_THRESHOLDS else None
                    ),
                    low_flow_threshold=LOW_FLOW_THRESHOLDS.get(station),
                    flood_thresholds=FLOOD_PEAK_THRESHOLDS.get(station),
                )

                kw.save_river_statistics_plots(
                    fig=fig,
                    ax=ax,
                    daily=daily,
                    output_dir=dir_statistics,
                    filename=f"{station}_low_high_river_statistics",
                )

                plt.close(fig)