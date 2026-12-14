import numpy as np
import pandas as pd

CRISIS_WINDOWS = {
    "2020 COVID-19 Crash": ("2020-02-01", "2021-06-30"),
    "2022 Inflation & Rate-Hike Slump": ("2022-01-01", "2024-06-30"),
}


def run_historical_stress_test(
    prices: pd.DataFrame,
    weights: np.ndarray,
    start_date: str,
    end_date: str,
    initial_capital: float = 10000.0,
) -> dict:
    """Replays a historical window on a weighted portfolio and computes drawdown & recovery."""
    window_prices = prices.loc[start_date:end_date].dropna()
    if len(window_prices) < 5:
        raise ValueError(
            f"Insufficient overlapping price history between {start_date} and {end_date}."
        )

    # Normalize each asset to 1.0 on Day 0 of the crisis window and apply target weights
    normalized = window_prices / window_prices.iloc[0]
    portfolio_value = (normalized * weights).sum(axis=1) * initial_capital

    # Running peak and daily drawdown series
    running_peak = portfolio_value.cummax()
    drawdown_series = (portfolio_value - running_peak) / running_peak

    max_dd = float(drawdown_series.min())
    trough_date = drawdown_series.idxmin()

    # Find the peak date immediately preceding the trough
    pre_trough = portfolio_value.loc[:trough_date]
    peak_date = pre_trough.idxmax()
    peak_value = float(pre_trough.max())
    trough_value = float(portfolio_value.loc[trough_date])

    days_to_trough = len(portfolio_value.loc[peak_date:trough_date]) - 1

    # Check when portfolio value closes back at or above the pre-crash peak
    post_trough = portfolio_value.loc[trough_date:]
    recovered = post_trough[post_trough >= peak_value]

    if not recovered.empty:
        recovery_date = recovered.index[0]
        recovery_days = len(portfolio_value.loc[trough_date:recovery_date]) - 1
    else:
        recovery_date = None
        recovery_days = None

    return {
        "portfolio_series": portfolio_value,
        "drawdown_series": drawdown_series,
        "peak_date": peak_date.strftime("%Y-%m-%d"),
        "trough_date": trough_date.strftime("%Y-%m-%d"),
        "recovery_date": recovery_date.strftime("%Y-%m-%d") if recovery_date else "Not recovered in window",
        "peak_value": peak_value,
        "trough_value": trough_value,
        "max_drawdown": max_dd,
        "days_to_trough": days_to_trough,
        "recovery_days": recovery_days,
    }