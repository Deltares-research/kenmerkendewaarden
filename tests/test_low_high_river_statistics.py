import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import kenmerkendewaarden as kw
from kenmerkendewaarden.low_high_river_statistics import (
    _validated_series,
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
matplotlib.use("Agg", force=True)


@pytest.mark.unittest
def test_plotting_functions_are_exported_from_package():
    assert callable(kw.plot_low_flow_periods)
    assert callable(kw.plot_independent_flood_peaks)
    assert callable(kw.plot_river_thresholds)
    assert callable(kw.plot_low_high_river_statistics)
    assert callable(kw.save_river_statistics_plots)


@pytest.mark.unittest
@pytest.mark.parametrize(
    ("series", "error", "message"),
    [
        (
            [1],
            TypeError,
            "must be a pandas Series")
        ,
        (
            pd.Series([1], index=["2020-01-01"]),
            TypeError,
            "must have a DatetimeIndex"),
        (
            pd.Series([1], index=pd.DatetimeIndex([pd.NaT])),
            ValueError,
            "must not contain NaT values",
        ),
        (
            pd.Series(["abc"], index=pd.to_datetime(["2020-01-01"])),
            ValueError,
            "Unable to parse string",
        ),
        (
            pd.Series([np.inf], index=pd.to_datetime(["2020-01-01"])),
            ValueError,
            "must not contain infinite values",
        ),

    ],
    ids=[
        "not_pd_series",
        "invalid_index",
        "nat_index",
        "non_numeric",
        "infinity",
    ],
)
def test_validated_series_invalid_input(series, error, message):
    with pytest.raises(error, match=message):
        _validated_series(series, "series")


@pytest.mark.unittest
def test_validated_series_valid_input():
    series = pd.Series(
        [2, np.nan, 1],
        index=pd.to_datetime(["2020-01-03", "2020-01-02", "2020-01-01"]),
        name="waterlevel",
    )

    result = _validated_series(series, "series")

    expected = pd.Series(
        [1.0, np.nan, 2.0],
        index=pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03"]),
        name="waterlevel",
    )
    pd.testing.assert_series_equal(result, expected)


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

    expected = pd.DataFrame({
        "start": pd.to_datetime(["2020-01-02", "2020-01-04"]),
        "end": pd.to_datetime(["2020-01-02", "2020-01-05"]),
    })

    pd.testing.assert_frame_equal(
        periods[["start", "end"]].reset_index(drop=True),
        expected,
    )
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
    default = calc_mean_values_for_period(series)

    assert result.to_dict("records") == [
        {"period": "2020", "mean_discharge": 200.0, "number_of_days": 2}
    ]
    assert default.equals(result)
    custom = calc_mean_values_for_period(
        series, start_date="30-04", end_date="01-11"
    )
    assert custom.loc[0, "mean_discharge"] == pytest.approx(600)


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
@pytest.mark.parametrize(
    "date",
    ["2020-05-01", "31-02"],
    ids=["wrong_format", "invalid_calendar_date"],
)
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
def test_calc_daily_mean_values_returns_empty_series_for_empty_input():
    series = pd.Series(
        dtype=float,
        index=pd.DatetimeIndex([]),
        name="discharge",
    )

    daily = calc_daily_mean_values(series)

    assert daily.empty
    assert daily.name == "discharge"
    assert daily.index.name == "date"


@pytest.mark.unittest
def test_calc_independent_flood_peaks_requires_series():
    with pytest.raises(TypeError, match="series must be a pandas Series"):
        calc_independent_flood_peaks(
            [0, 200],
            thresholds=pd.DataFrame(
                {
                    "return period": [2, 5],
                    "discharge": [100, 150],
                }
            ),
        )


@pytest.mark.unittest
@pytest.mark.parametrize(
    ("minimum_separation_days", "message"),
    [
        (True, "finite number"),
        ([], "finite number"),
        ("invalid", "finite number"),
        (np.inf, "finite number"),
        (-1, "non-negative"),
    ],
    ids=[
        "boolean",
        "list",
        "string",
        "infinite",
        "negative",
    ],
)
def test_calc_independent_flood_peaks_rejects_invalid_separation(
    minimum_separation_days, message
):
    series = pd.Series(
        [0, 200],
        index=pd.date_range("2020-01-01", periods=2),
        name="discharge",
    )
    thresholds = pd.DataFrame(
        {"return period": [2, 5], "discharge": [100, 150]}
    )

    with pytest.raises(ValueError, match=message):
        calc_independent_flood_peaks(
            series,
            thresholds=thresholds,
            minimum_separation_days=minimum_separation_days,
        )


@pytest.mark.unittest
@pytest.mark.parametrize(
    "threshold",
    ["invalid", np.inf],
    ids=["string", "infinite"],
)
def test_calc_periods_below_threshold_rejects_invalid_threshold(threshold):
    series = pd.Series([1], index=pd.to_datetime(["2020-01-01"]))

    with pytest.raises(ValueError, match="threshold must be a finite number"):
        calc_periods_below_threshold(series, threshold=threshold)


@pytest.mark.unittest
def test_calc_periods_below_threshold_returns_empty_when_no_values_are_below():
    series = pd.Series(
        [10, 11],
        index=pd.date_range("2020-01-01", periods=2),
        name="discharge",
    )

    periods = calc_periods_below_threshold(series, threshold=10)

    assert periods.empty
    assert periods.columns.tolist() == [
        "start",
        "end",
        "duration_days",
        "minimum_discharge",
        "minimum_date",
        "mean_discharge",
    ]


@pytest.mark.unittest
def test_calc_mean_values_for_period_returns_empty_for_empty_or_unselected_data():
    empty_series = pd.Series(
        dtype=float,
        index=pd.DatetimeIndex([]),
        name="discharge",
    )
    outside_period = pd.Series(
        [1],
        index=pd.to_datetime(["2020-01-01"]),
        name="discharge",
    )

    empty_result = calc_mean_values_for_period(empty_series)
    unselected_result = calc_mean_values_for_period(outside_period)

    assert empty_result.empty
    assert unselected_result.empty
    assert empty_result.columns.tolist() == [
        "period",
        "mean_discharge",
        "number_of_days",
    ]


@pytest.mark.unittest
@pytest.mark.parametrize(
    "number",
    [True, 0, -1, 1.5, "2"],
    ids=["boolean", "zero", "negative", "float", "string"],
)
def test_calc_top_daily_mean_values_rejects_invalid_number(number):
    series = pd.Series([1], index=pd.to_datetime(["2020-01-01"]))

    with pytest.raises(ValueError, match="positive integer"):
        calc_top_daily_mean_values(series, number=number)


@pytest.mark.unittest
def test_calc_independent_flood_peaks_returns_empty_when_no_threshold_is_exceeded():
    series = pd.Series(
        [100, 99, 100],
        index=pd.date_range("2020-01-01", periods=3),
        name="discharge",
    )
    thresholds = pd.DataFrame(
        {"return period": [2, 5], "discharge": [100, 150]}
    )

    peaks = calc_independent_flood_peaks(series, thresholds=thresholds)

    assert peaks.empty
    assert peaks.columns.tolist() == [
        "category",
        "return_period_lower",
        "return_period_upper",
        "discharge_threshold_lower",
        "discharge_threshold_upper",
        "event_start",
        "event_end",
        "peak_dm_date",
        "peak_dm_discharge",
        "peak_date",
        "peak_discharge",
    ]


@pytest.mark.unittest
@pytest.mark.parametrize(
    ("thresholds", "error", "message"),
    [
        ([], TypeError, "pandas DataFrame"),
        (
            pd.DataFrame({"discharge": [100, 150]}),
            ValueError,
            "return period",
        ),
        (
            pd.DataFrame({"return period": [2, 5]}),
            ValueError,
            "exactly one",
        ),
        (
            pd.DataFrame(
                {
                    "return period": [2, 5],
                    "discharge": [100, 150],
                    "water_level": [1, 2],
                }
            ),
            ValueError,
            "exactly one",
        ),
        (
            pd.DataFrame({"return period": [2, 5], "": [100, 150]}),
            ValueError,
            "non-empty name",
        ),
        (
            pd.DataFrame({"return period": [2], "discharge": [100]}),
            ValueError,
            "at least two finite rows",
        ),
        (
            pd.DataFrame(
                {"return period": [2, 5], "discharge": [100, np.inf]}
            ),
            ValueError,
            "at least two finite rows",
        ),
        (
            pd.DataFrame(
                {"return period": [0, 5], "discharge": [100, 150]}
            ),
            ValueError,
            "return periods must be positive",
        ),

    ],
    ids=[
        "not_dataframe",
        "missing_return_period",
        "missing_value_column",
        "multiple_value_columns",
        "empty_column_name",
        "insufficient_rows",
        "infinite_value",
        "non_positive_return_period",
    ],
)
def test_calc_independent_flood_peaks_validates_threshold_table(
    thresholds, error, message
):
    series = pd.Series(
        [0, 200],
        index=pd.date_range("2020-01-01", periods=2),
        name="discharge",
    )

    with pytest.raises(error, match=message):
        calc_independent_flood_peaks(series, thresholds=thresholds)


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

    plt.close(ax.figure)


@pytest.mark.unittest
def test_plot_independent_flood_peaks_creates_axes_and_shows_timeseries():
    daily = pd.Series(
        [0, 200, 0],
        index=pd.date_range("2020-01-01", periods=3),
        name="discharge",
    )
    thresholds = pd.DataFrame(
        {"return period": [2, 5], "discharge": [100, 150]}
    )
    peaks = calc_independent_flood_peaks(daily, thresholds=thresholds)

    fig, ax = plot_independent_flood_peaks(daily=daily, peaks=peaks)

    assert ax.figure is fig
    assert len(ax.lines) == 1
    assert ax.lines[0].get_label() == "Daily mean"
    plt.close(fig)


@pytest.mark.unittest
def test_plot_river_thresholds_creates_axes_and_plots_low_flow_threshold():
    fig, ax = plot_river_thresholds(low_flow_threshold=25)

    assert ax.figure is fig
    assert len(ax.lines) == 1
    np.testing.assert_array_equal(
        ax.lines[0].get_ydata(),
        [25, 25],
    )
    plt.close(fig)


@pytest.mark.unittest
def test_plot_low_high_river_statistics_creates_axes():
    daily = pd.Series(
        [10, 20],
        index=pd.date_range("2020-01-01", periods=2),
        name="discharge",
    )

    fig, ax = plot_low_high_river_statistics(daily=daily)

    assert ax.figure is fig
    assert len(ax.lines) == 1
    plt.close(fig)


@pytest.mark.unittest
def test_plot_low_high_river_statistics_requires_threshold_for_low_flow_periods():
    daily = pd.Series(
        [10],
        index=pd.to_datetime(["2020-01-01"]),
        name="discharge",
    )
    fig, ax = plt.subplots()

    with pytest.raises(ValueError, match="low_flow_threshold is required"):
        plot_low_high_river_statistics(
            daily=daily,
            low_flow_periods=pd.DataFrame(),
            ax=ax,
        )

    plt.close(fig)


@pytest.mark.unittest
def test_save_river_statistics_plots_saves_full_period_and_years(tmp_path):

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
