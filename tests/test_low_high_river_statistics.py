import numpy as np
import pandas as pd
import pytest
import matplotlib

from kenmerkendewaarden.low_high_river_statistics import (
    calc_daily_mean_values,
    calc_independent_flood_peaks,
    calc_mean_values_for_period,
    calc_periods_below_threshold,
    calc_top_daily_mean_values,
    plot_independent_flood_peaks,
    plot_low_high_river_statistics,
    plot_low_flow_periods,
    plot_river_thresholds,
    save_river_statistics_plots,
)
import kenmerkendewaarden as kw

matplotlib.use("Agg", force=True)


@pytest.mark.unittest
def test_plotting_functions_are_exported_from_package():
    assert callable(kw.plot_low_flow_periods)
    assert callable(kw.plot_independent_flood_peaks)
    assert callable(kw.plot_river_thresholds)
    assert callable(kw.plot_low_high_river_statistics)
    assert callable(kw.save_river_statistics_plots)


@pytest.mark.unittest
def test_calc_daily_mean_values_keeps_unobserved_days_as_nan():
    index = pd.to_datetime(["2020-01-01 00:00", "2020-01-01 12:00", "2020-01-03 00:00"])
    series = pd.Series([80, 100, 60], index=index, name="discharge")

    daily = calc_daily_mean_values(series)

    np.testing.assert_allclose(daily.to_numpy(), [90, np.nan, 60], equal_nan=True)
    assert daily.index.name == "date"
    assert daily.name == "discharge"


@pytest.mark.unittest
def test_calc_periods_below_threshold_returns_minimum_dates_and_breaks_at_missing_days():
    series = pd.Series(
        [100, 99, 50, 80],
        index=pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-04", "2020-01-05"]),
    )

    periods = calc_periods_below_threshold(series, threshold=100)

    assert periods[["start", "end"]].values.tolist() == [
        [pd.Timestamp("2020-01-02"), pd.Timestamp("2020-01-02")],
        [pd.Timestamp("2020-01-04"), pd.Timestamp("2020-01-05")],
    ]
    assert periods["duration_days"].tolist() == [1, 2]
    assert periods["minimum_value"].tolist() == [99, 50]
    assert periods.columns.tolist() == [
        "start",
        "end",
        "duration_days",
        "minimum_value",
        "minimum_date",
        "mean_value",
    ]
    assert periods["minimum_date"].tolist() == [
        pd.Timestamp("2020-01-02"),
        pd.Timestamp("2020-01-04"),
    ]


@pytest.mark.unittest
def test_calc_mean_values_for_period_uses_configurable_date_boundaries():
    index = pd.to_datetime(
        ["2020-04-30", "2020-05-01", "2020-10-31", "2020-11-01"]
    )
    series = pd.Series([1000, 100, 300, 1000], index=index, name="discharge")

    result = calc_mean_values_for_period(
        series, start_date="01-05", end_date="31-10"
    )

    assert result.to_dict("records") == [
        {"period": "2020", "mean_discharge": 200.0, "number_of_days": 2}
    ]
    custom = calc_mean_values_for_period(
        series, start_date="30-04", end_date="01-11"
    )
    assert custom.loc[0, "mean_discharge"] == 600


@pytest.mark.unittest
def test_calc_mean_values_for_period_handles_year_crossing_dates():
    index = pd.to_datetime(
        ["2020-11-01", "2021-02-28", "2021-11-01", "2022-02-28", "2022-03-01"]
    )
    series = pd.Series([10, 30, 20, 40, 100], index=index, name="discharge")

    result = calc_mean_values_for_period(
        series, start_date="01-11", end_date="28-02"
    )

    assert result.to_dict("records") == [
        {"period": "2020-2021", "mean_discharge": 20.0, "number_of_days": 2},
        {"period": "2021-2022", "mean_discharge": 30.0, "number_of_days": 2},
    ]


@pytest.mark.unittest
@pytest.mark.parametrize("date", ["2020-05-01", "31-02"])
def test_calc_mean_values_for_period_rejects_invalid_date_format_or_date(date):
    series = pd.Series([1], index=pd.to_datetime(["2020-05-01"]))

    with pytest.raises(ValueError, match="DD-MM"):
        calc_mean_values_for_period(series, start_date=date)


@pytest.mark.unittest
def test_calc_top_daily_mean_values_returns_highest_daily_means():
    series = pd.Series(
        [10, 30, 20, 40],
        index=pd.date_range("2020-01-01", periods=4, freq="D"),
        name="discharge",
    )

    result = calc_top_daily_mean_values(series, number=2)

    assert result.to_dict("records") == [
        {"date": pd.Timestamp("2020-01-04"), "discharge": 40.0},
        {"date": pd.Timestamp("2020-01-02"), "discharge": 30.0},
    ]


@pytest.mark.unittest
def test_calc_independent_flood_peaks_merges_events_within_separation():
    dates = pd.date_range("2020-01-01", periods=20, freq="D")
    values = np.zeros(20)
    values[[1, 2, 9, 10, 19]] = [150, 200, 180, 160, 250]
    series = pd.Series(values, index=dates, name="discharge")
    thresholds = pd.DataFrame(
        {"return period": [2, 5, 10], "discharge": [140, 180, 300]}
    )

    peaks = calc_independent_flood_peaks(
        series, thresholds=thresholds, minimum_separation_days=8
    )

    assert peaks["peak_date"].tolist() == [
        pd.Timestamp("2020-01-03"),
        pd.Timestamp("2020-01-20"),
    ]
    assert peaks["peak_discharge"].tolist() == [200.0, 250.0]
    assert peaks["category"].tolist() == ["[180, 300)", "[180, 300)"]


@pytest.mark.unittest
def test_calc_independent_flood_peaks_returns_daily_mean_and_instantaneous_peaks():
    timestamps = pd.to_datetime(
        ["2020-01-01 00:00", "2020-01-01 12:00", "2020-01-02 00:00"]
    )
    discharge = pd.Series([0, 300, 200], index=timestamps, name="discharge")
    thresholds = pd.DataFrame({"return period": [2, 5], "discharge": [100, 250]})

    peaks = calc_independent_flood_peaks(discharge, thresholds=thresholds)

    assert peaks.loc[0, "peak_dm_date"] == pd.Timestamp("2020-01-02")
    assert peaks.loc[0, "peak_dm_discharge"] == 200
    assert peaks.loc[0, "peak_date"] == pd.Timestamp("2020-01-01 12:00")
    assert peaks.loc[0, "peak_discharge"] == 300
    assert peaks.loc[0, "category"] == "[100, 250)"
    assert "discharge_threshold_lower" in peaks


@pytest.mark.unittest
def test_calc_independent_flood_peaks_assigns_each_peak_to_a_threshold_band():
    dates = pd.date_range("2020-01-01", periods=30, freq="D")
    values = np.zeros(30)
    values[[1, 10, 19, 29]] = [150, 200, 250, 300]
    series = pd.Series(values, index=dates, name="discharge")
    thresholds = pd.DataFrame(
        {"return period": [2, 5, 10], "discharge": [100, 200, 300]}
    )

    peaks = calc_independent_flood_peaks(series, thresholds=thresholds)

    assert peaks["peak_discharge"].tolist() == [150, 200, 250, 300]
    assert peaks["discharge_threshold_lower"].tolist() == [100, 200, 200, 300]
    assert peaks["category"].tolist() == [
        "[100, 200)",
        "[200, 300)",
        "[200, 300)",
        ">= 300",
    ]
    assert peaks["return_period_lower"].tolist() == [2, 5, 5, 10]
    assert peaks["return_period_upper"].iloc[:3].tolist() == [5, 10, 10]
    assert pd.isna(peaks.loc[3, "return_period_upper"])


@pytest.mark.unittest
def test_calc_independent_flood_peaks_requires_sorted_threshold_table():
    series = pd.Series(
        [0, 200], index=pd.date_range("2020-01-01", periods=2), name="discharge"
    )
    thresholds = pd.DataFrame({"return period": [5, 2], "discharge": [200, 100]})

    with pytest.raises(ValueError, match="strictly increasing"):
        calc_independent_flood_peaks(series, thresholds=thresholds)


@pytest.mark.unittest
def test_calc_independent_flood_peaks_uses_threshold_column_name():
    dates = pd.date_range("2020-01-01", periods=3, freq="D")
    water_level = pd.Series([0.5, 2.5, 0.5], index=dates)
    thresholds = pd.DataFrame({"return period": [2, 10], "water_level": [1.0, 2.0]})

    peaks = calc_independent_flood_peaks(water_level, thresholds=thresholds)

    assert peaks.loc[0, "peak_water_level"] == 2.5
    assert peaks.loc[0, "water_level_threshold_lower"] == 2.0
    assert peaks.loc[0, "category"] == ">= 2"
    assert "peak_discharge" not in peaks


@pytest.mark.unittest
def test_plot_low_high_river_statistics_shows_period_thresholds_and_events():
    dates = pd.date_range("2020-01-01", periods=12, freq="D")
    series = pd.Series(
        [10, 150, 15, 0, 0, 0, 0, 0, 0, 0, 0, 160],
        index=dates,
        name="discharge",
    )
    thresholds = pd.DataFrame(
        {"return period": [2, 5], "discharge": [100, 150]}
    )

    low_flow_periods = calc_periods_below_threshold(series, threshold=25)
    flood_peaks = calc_independent_flood_peaks(
        series, thresholds=thresholds
    )
    fig, ax = plot_low_high_river_statistics(
        daily=series,
        low_flow_periods=low_flow_periods,
        flood_peaks=flood_peaks,
        low_flow_threshold=25,
        flood_thresholds=thresholds,
    )

    assert len(ax.lines) == 4
    assert len(ax.collections) == 3
    assert len(ax.patches) == 4
    assert not ax.texts
    import matplotlib.pyplot as plt

    plt.close(fig)


@pytest.mark.unittest
def test_standalone_plot_functions_can_share_axes():
    dates = pd.date_range("2020-01-01", periods=12, freq="D")
    series = pd.Series(
        [10, 150, 15, 0, 0, 0, 0, 0, 0, 0, 0, 160],
        index=dates,
        name="discharge",
    )
    thresholds = pd.DataFrame(
        {"return period": [2, 5], "discharge": [100, 150]}
    )
    flood_peaks = calc_independent_flood_peaks(
        series, thresholds=thresholds
    )
    _, low_ax = plot_low_flow_periods(
        daily=series,
        periods=calc_periods_below_threshold(series, threshold=25),
        threshold=25,
    )
    ax = low_ax
    _, high_ax = plot_independent_flood_peaks(
        daily=series,
        peaks=flood_peaks,
        ax=ax,
        show_timeseries=False,
    )
    _, threshold_ax = plot_river_thresholds(
        flood_thresholds=thresholds, ax=ax
    )

    assert low_ax is high_ax is threshold_ax is ax
    assert len(ax.lines) == 4
    assert len(ax.collections) == 3
    assert len(ax.patches) == 4
    import matplotlib.pyplot as plt

    plt.close(ax.figure)


@pytest.mark.unittest
def test_save_river_statistics_plots_saves_full_period_and_years(tmp_path):
    import matplotlib.pyplot as plt

    daily = pd.Series(
        [1, 2, 3],
        index=pd.to_datetime(["2020-01-01", "2021-01-01", "2022-01-02"]),
        name="discharge",
    )
    fig, ax = plt.subplots()
    ax.plot(daily.index, daily)
    original_xlim = ax.get_xlim()

    save_river_statistics_plots(
        fig, ax, daily, output_dir=tmp_path, filename="river"
    )

    assert (tmp_path / "river_20200101_20220102.png").exists()
    assert (tmp_path / "river_2020.png").exists()
    assert (tmp_path / "river_2021.png").exists()
    assert (tmp_path / "river_2022.png").exists()
    assert ax.get_xlim() == original_xlim
    plt.close(fig)


@pytest.mark.unittest
def test_save_river_statistics_plots_supports_timezone_aware_dates(tmp_path):
    import matplotlib.pyplot as plt

    daily = pd.Series(
        [1, 2, 3],
        index=pd.DatetimeIndex(
            ["2020-12-31", "2021-06-01", "2022-01-02"], tz="Etc/GMT-1"
        ),
        name="discharge",
    )
    fig, ax = plt.subplots()
    ax.plot(daily.index, daily)

    save_river_statistics_plots(
        fig, ax, daily, output_dir=tmp_path, filename="river"
    )

    assert (tmp_path / "river_20201231_20220102.png").exists()
    assert (tmp_path / "river_2020.png").exists()
    assert (tmp_path / "river_2021.png").exists()
    assert (tmp_path / "river_2022.png").exists()
    plt.close(fig)
