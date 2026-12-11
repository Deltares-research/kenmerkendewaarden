import os

import numpy as np
import pandas as pd


def timeseries_statistics(
    df: pd.DataFrame,
) -> dict[str, int | float | str]:
    """
    Calculate some characteristic statistics (Kenmerkende waarden rivieren) for
    timeseries.

    The input dataframe must contain at least these columns:
        - ``datum``: measurement date or timestamp
        - ``values``: measured value

    Parameters
    ----------
    df : pd.DataFrame
        Measurements with ``datum`` and ``values`` columns.

    Returns
    -------
    dict
        Statistics for the non-missing values, with these keys:

        - ``N``: number of non-missing values
        - ``N_nan``: number of missing values
        - ``DatumH``: date of the maximum value, formatted as ``dd-mm-YYYY``
        - ``hoogste``: highest/ maximum value
        - ``p90`` : 90-percentile
        - ``p70`` : 70-percentile
        - ``p50`` : median (50-percentile)
        - ``p30`` : 30-percentile
        - ``p10`` : 10-percentile
        - ``gem``: mean value
        - ``laagste``: lowest / minimum value
        - ``DatumL``: date of the minimum value, formatted as ``dd-mm-YYYY``

    Notes
    -----
    Missing values are excluded from the statistics. If there are no valid
    values, ``N`` and ``N_nan`` are still reported and all other statistics
    are ``NaN``. Numeric results are rounded to the nearest integer. If the
    maximum or minimum occurs more than once, the date of its first occurrence
    is returned.

    Examples
    --------
    >>> stats = timeseries_statistics(df)
    >>> stats["hoogste"]
    1450

    >>> stats["p50"]
    823
    """
    required_columns = {"datum", "values"}
    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"DataFrame is missing required column(s): {missing}")

    values = df["values"]
    valid_positions = np.flatnonzero(values.notna().to_numpy())
    valid_values = values.iloc[valid_positions]
    stats: dict[str, int | float | str] = {
        "N": int(len(valid_values)),
        "N_nan": int(values.isna().sum()),
        "DatumH": np.nan,
        "hoogste": np.nan,
        "p90": np.nan,
        "p70": np.nan,
        "p50": np.nan,
        "p30": np.nan,
        "p10": np.nan,
        "gem": np.nan,
        "laagste": np.nan,
        "DatumL": np.nan,
    }

    if valid_values.empty:
        return stats

    max_position = valid_positions[valid_values.to_numpy().argmax()]
    min_position = valid_positions[valid_values.to_numpy().argmin()]
    quantiles = valid_values.quantile([0.9, 0.7, 0.5, 0.3, 0.1])

    stats.update(
        {
            "DatumH": df["datum"].iloc[max_position].strftime("%d-%m-%Y"),
            "hoogste": round(float(valid_values.max())),
            "p90": round(float(quantiles.loc[0.9])),
            "p70": round(float(quantiles.loc[0.7])),
            "p50": round(float(quantiles.loc[0.5])),
            "p30": round(float(quantiles.loc[0.3])),
            "p10": round(float(quantiles.loc[0.1])),
            "gem": round(float(valid_values.mean())),
            "laagste": round(float(valid_values.min())),
            "DatumL": df["datum"].iloc[min_position].strftime("%d-%m-%Y"),
        }
    )
    return stats


def bereken_kenmerkende_waarden(
    series: pd.Series,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Calculate characteristic statistics from daily mean values.

    The input is a time series with measurements, for example at a 10-minute
    resolution. Measurements are first averaged by calendar day.
    Statistics are then calculated for:
        - the complete period
        - each calendar year
        - each individual month.

    The input Series must have a ``DatetimeIndex``. Days without any
    measurements are not added; days whose measurements are all missing are
    included with a missing daily mean.

    Parameters
    ----------
    series : pd.Series
        Measurement values indexed by timestamps.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]
        A tuple containing:
        - ``all_statistics``: statistics for the complete period.
        - ``year_statistics``: statistics per calendar year, with the
          corresponding year in the ``jr`` column.
        - ``month_statistics``: statistics per month for each year, with the
          corresponding ``YYYY-MM`` value in the ``maandjr`` year-month  column.

        Each DataFrame contains statistics based on daily means.

    Notes
    -----
    The following statistics are calculated:
        - ``N``: number of daily averages
        - ``DatumH``: date of the maximum value, formatted as ``dd-mm-YYYY``
        - ``hoogste``: highest/ maximum value
        - ``p90`` : 90-percentile
        - ``p70`` : 70-percentile
        - ``p50`` : median (50-percentile)
        - ``p30`` : 30-percentile
        - ``p10`` : 10-percentile
        - ``gem``: mean value
        - ``laagste``: lowest / minimum value
        - ``DatumL``: date of the minimum value, formatted as ``dd-mm-YYYY``

    Examples
    --------
    >>> all_stats, year_stats, month_stats = (
    ...     bereken_kenmerkende_waarden(series)
    ... )
    >>> year_stats.head()
    """
    if not isinstance(series, pd.Series):
        raise TypeError("series must be a pandas Series")
    if not isinstance(series.index, pd.DatetimeIndex):
        raise TypeError("series must have a DatetimeIndex")
    if series.index.hasnans:
        raise ValueError("series index must not contain NaT values")

    # Step 1 - calculate daily averages by grouping measurements by day
    daily_values = series.groupby(series.index.normalize()).mean()
    daily_df = daily_values.rename("values").rename_axis("datum").reset_index()
    # Add derived time and month-year columns based on daily averages
    daily_df["jr"] = daily_df["datum"].dt.year
    daily_df["maandjr"] = daily_df["datum"].dt.strftime("%Y-%m")

    # Step 2 - determine statistics for the entire period (all_statistics)
    all_statistics = pd.DataFrame([timeseries_statistics(daily_df)])
    statistic_columns = list(all_statistics.columns)

    # Step 3 - determine statistics for each year (year_statistics)
    year_rows = []
    for year, group in daily_df.groupby("jr", sort=True):
        row = {"jr": year}
        row.update(timeseries_statistics(group))
        year_rows.append(row)
    year_statistics = pd.DataFrame(year_rows, columns=["jr", *statistic_columns])

    # Step 4 - determine statistics for each month-year (month_statistics)
    month_rows = []
    for year_month, group in daily_df.groupby("maandjr", sort=True):
        row = {"maandjr": year_month}
        row.update(timeseries_statistics(group))
        month_rows.append(row)
    month_statistics = pd.DataFrame(month_rows, columns=["maandjr", *statistic_columns])

    return all_statistics, year_statistics, month_statistics


def write_statistics(
    station: str,
    quantity: str,
    all_statistics: pd.DataFrame,
    year_statistics: pd.DataFrame,
    month_statistics: pd.DataFrame,
    output_directory: str,
) -> None:
    """
    Write characteristic statistics to three semicolon-separated CSV files.

    The output files are named
        - ``{station}_{quantity}_all_statistics.csv``
        - ``{station}_{quantity}_year_statistics.csv``
        - ``{station}_{quantity}_month_statistics.csv``

    The output directory is created if it does not already exist.

    Parameters
    ----------
    station : str
        Station identifier used in the output filenames.
    quantity : str
        Measurement quantity used in the output filenames.
    all_statistics : pd.DataFrame
        Statistics for the complete measurement period.
    year_statistics : pd.DataFrame
        Statistics per calendar year.
    month_statistics : pd.DataFrame
        Statistics per year-month.
    output_directory : str
        Directory in which to write the CSV files.

    Returns
    -------
    None
    """
    # create output_directory if it does not already exist
    os.makedirs(output_directory, exist_ok=True)
    base_path = os.path.join(output_directory, f"{station}_{quantity}")
    # write characteristic statistics for the entire period, year and year-month
    # to three semicolon-separated CSV files
    all_statistics.to_csv(f"{base_path}_all_statistics.csv", sep=";", index=False)
    year_statistics.to_csv(f"{base_path}_year_statistics.csv", sep=";", index=False)
    month_statistics.to_csv(f"{base_path}_month_statistics.csv", sep=";", index=False)
