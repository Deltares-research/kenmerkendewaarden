import numpy as np
import pandas as pd
import pytest

from kenmerkendewaarden.characteristic_timeseries_statistics import (
    timeseries_statistics, bereken_kenmerkende_waarden, write_statistics
)


@pytest.mark.unittest
def test_timeseries_statistics_calculates_statistics():
    df = pd.DataFrame(
        {
            "datum": pd.date_range("2020-01-01", periods=12),
            "values": [1, 2, 3, np.nan, 4, 5, 6, np.nan, 7, 8, 9, 10],
        }
    )

    stats = timeseries_statistics(df)

    assert stats == {
        "N": 10,
        "N_nan": 2,
        "DatumH": "12-01-2020",
        "hoogste": 10,
        "p90": 9,
        "p70": 7,
        "p50": 6,
        "p30": 4,
        "p10": 2,
        "gem": 6,
        "laagste": 1,
        "DatumL": "01-01-2020",
    }


@pytest.mark.unittest
def test_timeseries_statistics_returns_nan_statistics_when_all_values_are_missing():
    df = pd.DataFrame(
        {
            "datum": pd.to_datetime(["2020-01-01", "2020-01-02"]),
            "values": [np.nan, np.nan],
        }
    )

    stats = timeseries_statistics(df)

    assert stats["N"] == 0
    assert stats["N_nan"] == 2
    for key in (
        "DatumH",
        "hoogste",
        "p90",
        "p70",
        "p50",
        "p30",
        "p10",
        "gem",
        "laagste",
        "DatumL",
    ):
        assert pd.isna(stats[key])


@pytest.mark.unittest
def test_timeseries_statistics_handles_empty_dataframe():
    df = pd.DataFrame(
        {
            "datum": pd.to_datetime([]),
            "values": pd.Series(dtype=float),
        }
    )

    stats = timeseries_statistics(df)

    assert stats["N"] == 0
    assert stats["N_nan"] == 0
    for key in (
            "DatumH",
            "hoogste",
            "p90",
            "p70",
            "p50",
            "p30",
            "p10",
            "gem",
            "laagste",
            "DatumL",
    ):
        assert pd.isna(stats[key])


@pytest.mark.unittest
def test_timeseries_statistics_returns_first_extreme_dates_with_duplicate_index():
    df = pd.DataFrame(
        {
            "datum": pd.date_range("2020-01-01", periods=4),
            "values": [7, 7, -2, -2],
        },
        index=[0, 0, 1, 1],
    )

    stats = timeseries_statistics(df)

    assert stats["DatumH"] == "01-01-2020"
    assert stats["DatumL"] == "03-01-2020"


@pytest.mark.unittest
@pytest.mark.parametrize(
    "df",
    [
        pd.DataFrame({"values": [1]}),
        pd.DataFrame({"datum": pd.to_datetime(["2020-01-01"])}),
    ],
)
def test_timeseries_statistics_requires_datum_and_values_columns(df):
    with pytest.raises(ValueError, match="missing required column"):
        timeseries_statistics(df)


@pytest.mark.unittest
def test_calculate_characteristic_timeseries_statistics_aggregates_by_day_year_month():
    index = pd.to_datetime(
        [
            "2020-01-01 00:00",
            "2020-01-01 12:00",
            "2020-01-02 00:00",
            "2020-02-01 00:00",
            "2021-01-01 00:00",
            "2021-01-01 12:00",
        ]
    )
    series = pd.Series([1, 3, 5, np.nan, 10, 14], index=index, name="discharge")

    all_statistics, year_statistics, month_statistics = bereken_kenmerkende_waarden(
        series
    )

    all_stats = all_statistics.iloc[0]
    assert all_stats["N"] == 3
    assert all_stats["N_nan"] == 1
    assert all_stats["DatumH"] == "01-01-2021"
    assert all_stats["hoogste"] == 12
    assert all_stats["laagste"] == 2
    assert list(year_statistics["jr"]) == [2020, 2021]
    assert list(year_statistics["N"]) == [2, 1]
    assert list(year_statistics["N_nan"]) == [1, 0]
    assert list(month_statistics["maandjr"]) == ["2020-01", "2020-02", "2021-01"]
    assert list(month_statistics["N"]) == [2, 0, 1]


@pytest.mark.unittest
def test_calculate_characteristic_timeseries_statistics_handles_empty_series():
    series = pd.Series(
        [],
        index=pd.DatetimeIndex([], name="time"),
        dtype=float,
    )

    all_statistics, year_statistics, month_statistics = bereken_kenmerkende_waarden(
        series
    )

    assert all_statistics.loc[0, "N"] == 0
    assert year_statistics.empty
    assert list(year_statistics.columns[:2]) == ["jr", "N"]
    assert month_statistics.empty
    assert list(month_statistics.columns[:2]) == ["maandjr", "N"]


@pytest.mark.unittest
@pytest.mark.parametrize(
    ("series", "error", "message"),
    [
        ([1], TypeError, "pandas Series"),
        (pd.Series([1], index=["2020-01-01"]), TypeError, "DatetimeIndex"),
        (
            pd.Series([1], index=pd.DatetimeIndex([pd.NaT])),
            ValueError,
            "must not contain NaT",
        ),
    ],
    ids=[
        "not_series",
        "invalid_index",
        "nat_index",
    ],
)
def test_calculate_characteristic_timeseries_statistics_input(series, error, message):
    with pytest.raises(error, match=message):
        bereken_kenmerkende_waarden(series)


@pytest.mark.unittest
def test_write_statistics_writes_semicolon_separated_csv_files(tmp_path):
    all_statistics = pd.DataFrame({"N": [2], "gem": [12]})
    year_statistics = pd.DataFrame({"jr": [2020], "N": [2]})
    month_statistics = pd.DataFrame({"maandjr": ["2020-01"], "N": [2]})
    output_directory = tmp_path / "nested" / "stats"

    result = write_statistics(
        station="test_station",
        quantity="meas_q",
        all_statistics=all_statistics,
        year_statistics=year_statistics,
        month_statistics=month_statistics,
        output_directory=str(output_directory),
    )

    assert result is None
    assert output_directory.is_dir()
    expected_files = {
        "test_station_meas_q_all_statistics.csv": all_statistics,
        "test_station_meas_q_year_statistics.csv": year_statistics,
        "test_station_meas_q_month_statistics.csv": month_statistics,
    }
    for filename, expected_df in expected_files.items():
        file_path = output_directory / filename
        assert file_path.is_file()
        pd.testing.assert_frame_equal(
            pd.read_csv(file_path, sep=";"),
            expected_df,
        )
