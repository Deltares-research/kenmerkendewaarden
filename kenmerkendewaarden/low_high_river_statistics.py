"""Low- and high-flow statistics for river discharge time series."""

from typing import Any
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

"""Statistics and plots for hydrological time series, including discharge and water levels"""

__all__ = [
    "calc_daily_mean_values",
    "calc_periods_below_threshold",
    "calc_mean_values_for_period",
    "calc_top_daily_mean_values",
    "calc_independent_flood_peaks",
    "plot_low_flow_periods",
    "plot_independent_flood_peaks",
    "plot_river_thresholds",
    "plot_low_high_river_statistics",
    "save_river_statistics_plots",
]


def _validated_series(series: pd.Series, name: str) -> pd.Series:
    if not isinstance(series, pd.Series):
        raise TypeError(f"{name} must be a pandas Series")
    if not isinstance(series.index, pd.DatetimeIndex):
        raise TypeError(f"{name} must have a DatetimeIndex")
    if series.index.hasnans:
        raise ValueError(f"{name} index must not contain NaT values")
    values = pd.to_numeric(series, errors="raise").astype(float)
    if not np.isfinite(values.dropna().to_numpy()).all():
        raise ValueError(f"{name} must not contain infinite values")
    return pd.Series(
        values.to_numpy(), index=series.index, name=series.name
    ).sort_index()


def calc_daily_mean_values(series: pd.Series) -> pd.Series:
    """
    Calculate daily mean values from timestamped measurements.

    Days without measurements are retained as NaN.

    Parameters
    ----------
    series : pd.Series
        Measurements with a DatetimeIndex.

    Returns
    -------
    pd.Series
        Daily mean values with a DatetimeIndex named 'date'.
        Missing days contain NaN.
    """
    # validate input
    measurements = _validated_series(series, "series")
    if measurements.empty:
        return pd.Series(
            dtype=float,
            index=pd.DatetimeIndex([], name="date"),
            name=series.name,
        )

    daily = measurements.resample("D").mean()
    daily.index.name = "date"
    daily.name = series.name
    return daily


def _validate_positive_number(
    value: float, name: str, allow_zero: bool = False
) -> float:
    """
    Validate and convert a value to a finite positive number.

    Parameters
    ----------
    value : float
        Value to validate.
    name : str
        Parameter name used in error messages.
    allow_zero : bool, optional
        Whether zero is allowed. Default is False.

    Returns
    -------
    float
        Validated numerical value.

    Raises
    ------
    ValueError
        If the value is invalid, non-finite, or outside the allowed range.
    """
    if isinstance(value, bool) or not np.isscalar(value):
        raise ValueError(f"{name} must be a finite number")
    try:
        value = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a finite number") from error
    if not np.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if (allow_zero and value < 0) or (not allow_zero and value <= 0):
        comparator = "non-negative" if allow_zero else "greater than zero"
        raise ValueError(f"{name} must be {comparator}")
    return value


def calc_periods_below_threshold(
    series: pd.Series,
    threshold: float,
) -> pd.DataFrame:
    """
    Identify consecutive periods with daily mean values below a threshold.

    The threshold is exclusive (< threshold) and may be negative.
    Missing days break a period. Periods crossing calendar-year
    boundaries are treated as continuous periods.

    Parameters
    ----------
    series : pd.Series
        Measurements with a DatetimeIndex.
    threshold : float
        Threshold value defining a period.

    Returns
    -------
    pd.DataFrame
        Period start, end, duration, minimum and mean values.
        Value columns are named 'minimum_<series.name>' and
        'mean_<series.name>'.
    """
    # validate input
    try:
        threshold = float(threshold)
    except (TypeError, ValueError) as error:
        raise ValueError("threshold must be a finite number") from error

    if not np.isfinite(threshold):
        raise ValueError("threshold must be a finite number")
    daily = calc_daily_mean_values(series)
    value_column = series.name if series.name else "value"

    columns = [
        "start",
        "end",
        "duration_days",
        f"minimum_{value_column}",
        "minimum_date",
        f"mean_{value_column}"]

    is_below_threshold = daily.notna() & daily.lt(threshold)

    if not is_below_threshold.any():
        return pd.DataFrame(columns=columns)

    # Identify consecutive periods below the threshold
    period_ids = (~is_below_threshold).cumsum()
    periods = []

    for _, values in daily[is_below_threshold].groupby(
        period_ids[is_below_threshold], sort=False
    ):
        period = {
            "start": values.index[0],
            "end": values.index[-1],
            "duration_days": int(len(values)),
            f"minimum_{value_column}": float(values.min()),
            "minimum_date" : values.idxmin(),
            f"mean_{value_column}" : float(values.mean())}
        periods.append(period)

    return pd.DataFrame(periods, columns=columns)


def calc_mean_values_for_period(
    series: pd.Series,
    start_date: str = "05-01",
    end_date: str = "10-31",
) -> pd.DataFrame:
    """
    Calculate the mean of daily mean values over a recurring period.

    Daily mean values are calculated first and then averaged over the
    specified period for each year. Periods crossing calendar-year
    boundaries are treated as continuous periods and labeled with
    both years (e.g. '2025-2026'). Missing days are excluded.

    Parameters
    ----------
    series : pd.Series
        Measurements with a DatetimeIndex.
    start_date : str, optional
        Start date in DD-MM format. Default is 01-05 (May 1).
    end_date : str, optional
        End date in DD-MM format. Default is 31-10 (October 31).

    Returns
    -------
    pd.DataFrame
        Period label, mean of daily mean values and number of valid days.
        The mean value column is named 'mean_<series.name>'.
    """
    value_column = series.name if series.name else "value"
    mean_column = f"mean_{value_column}"
    columns = ["period", mean_column, "number_of_days"]

    # Validate start and end dates using a leap year
    try:
        start = pd.to_datetime(f"{start_date}-2000", format="%d-%m-%Y")
        end = pd.to_datetime(f"{end_date}-2000", format="%d-%m-%Y")
    except ValueError as error:
        raise ValueError("Dates must be valid and in DD-MM format") from error

    # Keep sortable month-day keys for recurring date comparisons.
    start_key = start.strftime("%m-%d")
    end_key = end.strftime("%m-%d")

    # Check whether the period crosses the calendar-year boundary
    crosses_year = end < start

    # Calculate daily mean values
    daily = calc_daily_mean_values(series)
    if daily.empty:
        return pd.DataFrame(columns=columns)

    dates = daily.index
    month_day = dates.strftime("%m-%d")

    # Select days and assign them to the period's starting year
    if crosses_year:
        # when the calendar-year boundary is crossed, the starting year is also assigned
        # For example, January and February 1, 2026 are assigned to period year 2025.
        selected = (month_day >= start_key) | (month_day <= end_key)
        period_year = dates.year - (month_day <= end_key).astype(int)
    else:
        selected = (month_day >= start_key) & (month_day <= end_key)
        period_year = dates.year

    selected_daily = daily[selected]
    selected_years = period_year[selected]

    if selected_daily.empty:
        return pd.DataFrame(columns=columns)

    # Calculate the mean of daily means and count valid days per period
    result = selected_daily.groupby(selected_years).agg(
        **{
            mean_column: "mean",
            "number_of_days": "count",
        }
    )

    # Label periods with one year or both years if crossing the year boundary
    result["period"] = [
        f"{year}-{year + 1}" if crosses_year else str(year)
        for year in result.index
    ]
    # Format output
    result = result.reset_index(drop=True)
    result["number_of_days"] = result["number_of_days"].astype(int)

    return result[columns]


def calc_top_daily_mean_values(series: pd.Series, number: int = 5) -> pd.DataFrame:
    """
        Return the highest daily mean values and their corresponding dates.

        Parameters
        ----------
        series : pd.Series
            Measurements with a DatetimeIndex.
        number : int, optional
            Number of highest daily mean values to return. Default is 5.

        Returns
        -------
        pd.DataFrame
            Dates and corresponding daily mean values, sorted in descending
            order. The value column is named '<series.name>'.

        Raises
        ------
        ValueError
            If number is not a positive integer.
        """
    if (
        isinstance(number, bool)
        or not isinstance(number, (int, np.integer))
        or number <= 0
    ):
        raise ValueError("number must be a positive integer")
    number = int(number)
    daily = calc_daily_mean_values(series).dropna()
    daily = daily.sort_values(ascending=False, kind="stable").head(number)
    value_column = series.name if series.name else "value"
    result = daily.rename_axis("date").rename(value_column).reset_index()
    return result[["date", value_column]]


def _find_threshold_episodes(
    daily_values: pd.Series, threshold: float
) -> list[dict[str, pd.Timestamp]]:
    """
    Identify consecutive periods with daily values above a threshold.

    Parameters
    ----------
    daily_values : pd.Series
        Daily mean values with a DatetimeIndex.
    threshold : float
        Threshold value defining an event.

    Returns
    -------
    list[dict[str, pd.Timestamp]]
        List of events with start date, end date and peak date.
        Returns an empty list if no events are found.
    """
    above_threshold = daily_values.notna() & daily_values.gt(threshold)

    if not above_threshold.any():
        return []
    # detect no change, event starts (1) and ends (-1) from changes in threshold exceedance.
    changes = above_threshold.astype(int).diff().fillna(
        int(above_threshold.iloc[0])
    )

    starts = list(daily_values.index[changes == 1])
    ends = list(
        daily_values.index[(changes == -1).shift(-1, fill_value=False)]
    )

    if above_threshold.iloc[-1]:
        ends.append(daily_values.index[-1])

    return [
        {
            "start": start,
            "end": end,
            "peak_date": daily_values.loc[start:end].idxmax(),
        }
        for start, end in zip(starts, ends)
    ]


def _validate_flood_thresholds(thresholds: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """
    Validate flood thresholds for return-period classification.

    Parameters
    ----------
    thresholds : pd.DataFrame
        DataFrame with 'return period' and one threshold value column.
        Return periods must be positive. Threshold values may be negative.
        Both columns must contain finite, strictly increasing values.

    Returns
    -------
    tuple[pd.DataFrame, str]
        Validated DataFrame with reset index and threshold column name.

    Raises
    ------
    TypeError
        If input is not a DataFrame.
    ValueError
        If columns or values are invalid.
    """

    if not isinstance(thresholds, pd.DataFrame):
        raise TypeError("thresholds must be a pandas DataFrame")
    if "return period" not in thresholds.columns:
        raise ValueError("thresholds must have a 'return period' column")
    value_columns = [
        column for column in thresholds.columns if column != "return period"
    ]
    if len(value_columns) != 1:
        raise ValueError(
            "thresholds must have exactly one named value column in addition "
            "to 'return period'"
        )
    value_column = value_columns[0]
    if not isinstance(value_column, str) or not value_column.strip():
        raise ValueError("the threshold value column must have a non-empty name")
    thresholds = thresholds[["return period", value_column]].apply(
        pd.to_numeric, errors="raise"
    )
    if len(thresholds) < 2 or not np.isfinite(thresholds.to_numpy()).all():
        raise ValueError("thresholds must contain at least two finite rows")
    if (thresholds["return period"] <= 0).any():
        raise ValueError("return periods must be positive")
    if (thresholds.diff().iloc[1:] <= 0).any().any():
        raise ValueError(
            "return periods and threshold values must be strictly increasing"
        )
    return thresholds.reset_index(drop=True), value_column


def _merge_independent_episodes(
    episodes: list[dict[str, pd.Timestamp]], separation_days: float
) -> list[dict[str, pd.Timestamp]]:
    """
    Merge episodes whose consecutive peak dates are separated by no more
     than the specified number of days.

    Important: The separation criterion is applied exclusively to the peak dates,
    not to the time between flood periods. This means that:
    - Flood periods are merged when their consecutive peaks are # days or less apart
    - When multiple consecutive peaks are separated by 8 days or less, they are merged
      into the same event, even if the first and last peaks are more than 8 days apart
    - Flood periods are kept separate when their peaks are more than 8 days apart, even
      if the gap between the end of one period and the start of the next is less than
      # days.

    Parameters
    ----------
    episodes : list[dict[str, pd.Timestamp]]
        Chronologically ordered episodes with start, end and peak dates.
    separation_days : float
        Maximum separation between consecutive peak dates (days).

    Returns
    -------
    list[dict[str, pd.Timestamp]]
        Merged episodes with start, end and last_peak_date.
    """
    merged = []
    for episode in episodes:
        if (
            merged
            and (episode["peak_date"] - merged[-1]["last_peak_date"]).total_seconds()
            <= separation_days * 86400
        ):
            merged[-1]["end"] = episode["end"]
            merged[-1]["last_peak_date"] = episode["peak_date"]
        else:
            merged.append(
                {
                    "start": episode["start"],
                    "end": episode["end"],
                    "last_peak_date": episode["peak_date"],
                }
            )
    return merged


def _peak_in_event(
    event: dict[str, pd.Timestamp],
    daily_values: pd.Series,
    series: pd.Series,
    value_column: str,
) -> dict[str, Any]:
    """
    Determine the maximum daily mean and actual peak within a flood event.

    The maximum daily mean is determined from the daily averaged values.
    The actual peak is determined from the original time series over the event period,
     extended by one day on either side

    Parameters
    ----------
    event : dict[str, pd.Timestamp]
        Event with start and end dates.
    daily_values : pd.Series
        Daily mean values with a DatetimeIndex.
    series: pd.Series
        original/ not averaged measurement series
    value_column : str
        Name of the measured variable.

    Returns
    -------
    dict[str, Any]
        Event start, end, peak date and maximum value.
    """
    # Find maximum daily mean within the event
    event_dm_values = daily_values.loc[event["start"] : event["end"]].dropna()
    peak_dm_date = event_dm_values.idxmax()
    peak_dm_value = event_dm_values.loc[peak_dm_date]

    # Find the actual peak within the event period, extended by one day on either side
    start = event["start"] - pd.Timedelta(days=1)
    end = event["end"] + pd.Timedelta(days=2)

    event_values = series.loc[
        (series.index >= start) & (series.index < end)
    ].dropna()

    peak_date = event_values.idxmax()
    peak_value = event_values.loc[peak_date]

    return {
        "event_start": event["start"],
        "event_end": event["end"],
        "peak_dm_date": peak_dm_date,
        f"peak_dm_{value_column}": float(peak_dm_value),
        "peak_date": peak_date,
        f"peak_{value_column}": float(peak_value),
    }


def calc_independent_flood_peaks(
    series: pd.Series,
    thresholds: pd.DataFrame,
    minimum_separation_days: float = 8,
) -> pd.DataFrame:
    """
    Identify independent flood peaks and classify them by return-period bands.

    The input time series is converted to daily mean values. Flood events are
    identified as consecutive days on which the daily mean exceeds the lowest
    specified threshold. Events with peak dates separated by no more than
    `minimum_separation_days` are merged into independent flood events.

    For each independent event, the maximum daily mean value and its date are
    determined. The peak is classified into a return-period band based on
    the supplied threshold values.

    Parameters
    ----------
    series : pd.Series
        Time series of discharge or water level observations, indexed by
        datetime. Values are assumed to be in the same units as the
        corresponding threshold values.

    thresholds : pd.DataFrame
        DataFrame containing the threshold values associated with different
        return periods. Must contain:
        - 'return period': Return periods in years, sorted in ascending order.
        - One additional column containing the threshold values, e.g.
          'discharge' (m3/s) or 'water_level' (m).

        Threshold values must be sorted in ascending order.

    minimum_separation_days : float, optional
        Minimum separation between the peak dates of two independent flood
        events, in days. Events with peak dates separated by no more than
        this value are merged into a single event.
        Default is 8 days.

    Returns
    -------
    pd.DataFrame
        DataFrame containing the identified independent flood peaks and
        their corresponding return-period classifications.

        The following columns are returned:

        - 'category': Threshold interval containing the peak value.
          Intervals are defined as [lower, upper). Peaks at or above
          the highest threshold are assigned to an overflow category.
        - 'return_period_lower': Lower return-period bound (years).
        - 'return_period_upper': Upper return-period bound (years).
           NaN for the highest threshold category.
        - '<value_column>_threshold_lower': Lower threshold value.
        - '<value_column>_threshold_upper': Upper threshold value.
           NaN for the highest threshold category.
        - 'event_start': Start date of the independent flood event.
        - 'event_end': End date of the independent flood event.
        - 'peak_dm_date': Date of the maximum daily mean value.
        - 'peak_DM_<value_column>': Maximum daily mean value within the event.
        - 'peak_date': Date of the maximum value within the event.
        - 'peak_<value_column>': Maximum value within the event.

        The column names containing '<value_column>' depend on the
        threshold value column, e.g. 'peak_discharge' or 'peak_water_level'.

        If no flood events exceed the lowest threshold, an empty DataFrame
        with the predefined columns is returned.

    Raises
    ------
    TypeError
        If `series` is not a pandas Series.
    ValueError
        If `thresholds` does not meet the required format or if
        `minimum_separation_days` is negative or invalid.

    Notes
    -----
    - Flood detection is based on daily mean values rather than
      instantaneous observations.
    - Only events exceeding the lowest specified threshold are considered.
    - Consecutive days above the lowest threshold are initially treated
      as one flood event.
    - Events are merged based on the separation between their peak dates,
      not the time between the end of one event and the start of the next.
    - Threshold intervals are left-inclusive and right-exclusive:
      [lower, upper).
    - Peaks equal to a threshold are assigned to the corresponding
      higher threshold category.
    - Peaks at or above the highest threshold are assigned to an
      open-ended category.
    - Return periods are used only for classification. They are not
      calculated or estimated by this function.
    - The units of the input series and threshold values must be consistent.

    See Also
    --------
    calc_daily_mean_values :
        Calculate daily mean values from a time series.
    _find_threshold_episodes :
        Identify consecutive periods exceeding a specified threshold.
    _merge_independent_episodes :
        Merge flood episodes based on minimum peak separation.
    _peak_in_event :
        Determine the maximum value and peak date within a flood event.
    """
    # validate input
    if not isinstance(series, pd.Series):
        raise TypeError("series must be a pandas Series")
    thresholds, value_column = _validate_flood_thresholds(thresholds)
    minimum_separation_days = _validate_positive_number(
        minimum_separation_days, "minimum_separation_days", allow_zero=True
    )
    # calculate daily mean
    daily = calc_daily_mean_values(series)
    # find episodes with daily mean above threshold
    episodes = _find_threshold_episodes(daily, float(thresholds[value_column].iloc[0]))
    # find episodes based on minimum peak separation
    merged = _merge_independent_episodes(episodes, minimum_separation_days)
    peak_thresholds = thresholds[value_column].to_numpy()
    peaks = []
    for event in merged:
        # Determine the maximum daily mean and actual peak within a flood event.
        peak = _peak_in_event(event, daily, series, value_column)
        # Assign the peak to the corresponding return-period category.
        bin_index = int(
            np.searchsorted(peak_thresholds, peak[f"peak_dm_{value_column}"], side="right")
            - 1
        )
        # No upper threshold is available for the highest category.
        bin_index = min(bin_index, len(thresholds) - 1)
        lower = thresholds.iloc[bin_index]
        # check if the peak is equal to or greater than the highest threshold.
        if bin_index == len(thresholds) - 1:
            return_period_upper = np.nan
            value_upper = np.nan
            category = f">= {lower[value_column]:g}"
        else:
            # Add the threshold category and return-period bounds to the peak data.
            upper = thresholds.iloc[bin_index + 1]
            return_period_upper = float(upper["return period"])
            value_upper = float(upper[value_column])
            category = f"[{lower[value_column]:g}, {upper[value_column]:g})"
        peak.update(
            {
                "category": category,
                "return_period_lower": float(lower["return period"]),
                "return_period_upper": return_period_upper,
                f"{value_column}_threshold_lower": float(lower[value_column]),
                f"{value_column}_threshold_upper": value_upper,
            }
        )
        peaks.append(peak)
    columns = [
        "category",
        "return_period_lower",
        "return_period_upper",
        f"{value_column}_threshold_lower",
        f"{value_column}_threshold_upper",
        "event_start",
        "event_end",
        "peak_dm_date",
        f"peak_dm_{value_column}",
        "peak_date",
        f"peak_{value_column}",
    ]
    return pd.DataFrame(peaks, columns=columns)



def plot_low_flow_periods(
    daily: pd.Series,
    periods: pd.DataFrame,
    threshold: float,
    ax: Any = None,
    show_timeseries: bool = True,
    ) -> tuple[Any, Any]:
    """
    Plot daily mean values and previously identified low-flow periods.

    Low-flow periods are highlighted with shaded areas, and the minimum
    daily mean value within each period is marked. The low-flow threshold
    is shown as a horizontal line.

    Parameters
    ----------
    daily : pd.Series
        Daily mean values with a DatetimeIndex.
    periods : pd.DataFrame
        Previously calculated low-flow periods, as returned by
        calc_periods_below_threshold(). Must contain 'start', 'end',
        'minimum_date' and 'minimum_<series.name>'.
    threshold : float
        Threshold value defining low-flow periods.
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw on. If None, a new figure is created.
    show_timeseries : bool, optional
        Whether to plot the daily mean time series. Default is True.
        Set to False when combining plots to avoid duplicate time series.

    Returns
    -------
    tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]
        Figure and axes containing the plot.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 5))
    else:
        fig = ax.figure

    if show_timeseries:
        ax.plot(daily.index, daily, color="C0", label="Daily mean")
    ax.axhline(threshold, color="C2", linestyle="--", label="Low-flow threshold")

    for _, period in periods.iterrows():
        ax.axvspan(
            period["start"],
            period["end"] + pd.Timedelta(days=1),
            color="C2",
            alpha=0.15,
        )

        ax.scatter(
            period["minimum_date"],
            period[f"minimum_{daily.name or 'value'}"],
            color="C2",
            marker="v",
            zorder=3,
        )

    ax.set(xlabel="Date", ylabel=daily.name or "Value", title="Low-flow periods")
    ax.legend()
    ax.grid(alpha=0.3)

    return fig, ax

def plot_independent_flood_peaks(
    daily: pd.Series,
    peaks: pd.DataFrame,
    ax: Any = None,
    show_timeseries: bool = True,
    ) -> tuple[Any, Any]:
    """
    Plot daily mean values and previously identified independent flood peaks.

    Flood events are highlighted with shaded areas, and the maximum
    daily mean value of each event is marked. Flood peaks are obtained
    from previously calculated statistics without recalculation.

    Parameters
    ----------
    daily : pd.Series
        Daily mean values with a DatetimeIndex.
    peaks : pd.DataFrame
        Previously calculated independent flood peaks, as returned by
        calc_independent_flood_peaks(). Must contain 'event_start',
        'event_end', 'peak_dm_date' and 'peak_dm_<series.name>'.
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw on. If None, a new figure is created.
    show_timeseries : bool, optional
        Whether to plot the daily mean time series. Default is True.
        Set to False when combining plots to avoid duplicate time series.

    Returns
    -------
    tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]
        Figure and axes containing the plot.
    """



    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 5))
    else:
        fig = ax.figure

    value_name = daily.name or "value"

    if show_timeseries:
        ax.plot(daily.index, daily, color="C0", label="Daily mean")

    for _, peak in peaks.iterrows():
        ax.axvspan(
            peak["event_start"],
            peak["event_end"] + pd.Timedelta(days=1),
            color="C3",
            alpha=0.1,
        )

    ax.scatter(
        peaks["peak_dm_date"],
        peaks[f"peak_dm_{value_name}"],
        color="C3",
        marker="^",
        label="Daily mean peak",
        zorder=3,
    )

    ax.set(xlabel="Date", ylabel=value_name, title="Independent flood peaks")
    ax.legend()
    ax.grid(alpha=0.3)

    return fig, ax

def plot_river_thresholds(
    low_flow_threshold: float | None = None,
    flood_thresholds: pd.DataFrame | None = None,
    ax: Any = None,
) -> tuple[Any, Any]:
    """Plot low-flow and flood thresholds."""
    import matplotlib.pyplot as plt

    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 5))
    else:
        fig = ax.figure

    if low_flow_threshold is not None:
        ax.axhline(
            low_flow_threshold,
            color="C2",
            linestyle="--",
            label="Low-flow threshold",
        )

    if flood_thresholds is not None:
        value_column = flood_thresholds.columns.drop("return period")[0]

        for _, row in flood_thresholds.iterrows():
            ax.axhline(
                row[value_column],
                color="C3",
                linestyle=":",
                label=f"T={row['return period']:g} years",
            )

    ax.legend()
    ax.grid(alpha=0.3)

    return fig, ax


def plot_low_high_river_statistics(
    daily: pd.Series,
    low_flow_periods: pd.DataFrame | None = None,
    flood_peaks: pd.DataFrame | None = None,
    low_flow_threshold: float | None = None,
    flood_thresholds: pd.DataFrame | None = None,
    ax: Any = None,
) -> tuple[Any, Any]:
    """
    Plot daily mean values, low-flow periods and independent flood peaks.

    Previously calculated statistics are combined in a single figure.
    Low-flow periods and flood events are highlighted, and their
    corresponding minimum and maximum daily mean values are marked.
    Threshold values are displayed as horizontal lines.

    Parameters
    ----------
    daily : pd.Series
        Daily mean values with a DatetimeIndex.
    low_flow_periods : pd.DataFrame, optional
        Previously calculated low-flow periods, as returned by
        calc_periods_below_threshold().
    flood_peaks : pd.DataFrame, optional
        Previously calculated independent flood peaks, as returned by
        calc_independent_flood_peaks().
    low_flow_threshold : float, optional
        Threshold value defining low-flow periods.
    flood_thresholds : pd.DataFrame, optional
        Threshold values associated with different return periods.
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw on. If None, a new figure is created.

    Returns
    -------
    tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]
        Figure and axes containing the combined plot.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 5))
    else:
        fig = ax.figure

    # Plot daily mean values
    ax.plot(daily.index, daily, color="C0", label="Daily mean")

    # Plot low-flow periods
    if low_flow_periods is not None:
        if low_flow_threshold is None:
            raise ValueError(
                "low_flow_threshold is required when plotting low_flow_periods"
            )

        plot_low_flow_periods(
            daily=daily,
            periods=low_flow_periods,
            threshold=low_flow_threshold,
            ax=ax,
            show_timeseries=False,
        )

    # Plot independent flood peaks
    if flood_peaks is not None:
        plot_independent_flood_peaks(
            daily=daily,
            peaks=flood_peaks,
            ax=ax,
            show_timeseries=False,
        )

    # Plot flood thresholds
    if flood_thresholds is not None:
        plot_river_thresholds(
            flood_thresholds=flood_thresholds,
            ax=ax,
        )

    # Final formatting
    ax.set(
        xlabel="Date",
        ylabel=daily.name or "Value",
        title="Low- and high-flow statistics",
    )
    ax.legend()
    ax.grid(alpha=0.3)

    return fig, ax

def save_river_statistics_plots(
    fig,
    ax,
    daily: pd.Series,
    output_dir: str,
    filename: str = "river_statistics",
    ) -> None:
    """
    Save an existing plot for the full period and optionally per year.

    The full figure is saved first. If the time series spans more than
    one year, additional figures are saved for each calendar year by
    adjusting the x-axis limits.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Existing figure to save.
    ax : matplotlib.axes.Axes
        Existing axes to adjust.
    daily : pd.Series
        Daily mean values with a DatetimeIndex defining the plot period.
    output_dir : str
        Directory for saving figures.
    filename : str, optional
        Base filename. Default is 'river_statistics'.

    Returns
    -------
    None
        Figures are saved as PNG files.
    """
    from pathlib import Path

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    start = daily.index.min()
    end = daily.index.max()

    # Save complete figure
    original_xlim = ax.get_xlim()

    fig.savefig(
        output_dir / f"{filename}_{start:%Y%m%d}_{end:%Y%m%d}.png",
        dpi=300,
        bbox_inches="tight",
    )

    # Save yearly figures if period exceeds one year
    if end > start + pd.DateOffset(years=1):

        for year in range(start.year, end.year + 1):
            year_start = max(start, pd.Timestamp(year, 1, 1, tz=start.tz))
            year_end = min(end, pd.Timestamp(year + 1, 1, 1, tz=start.tz))

            ax.set_xlim(year_start, year_end)

            fig.savefig(
                output_dir / f"{filename}_{year}.png",
                dpi=300,
                bbox_inches="tight",
            )

    # Restore original x-axis limits
    ax.set_xlim(original_xlim)