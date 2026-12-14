import numpy as np
import pandas as pd
import pytest

from engine.monte_carlo import run_rebalance_comparison
from engine.stress_test import run_historical_stress_test


def _make_synthetic_prices(days: int = 300) -> pd.DataFrame:
    """Creates deterministic synthetic price history for fast offline testing."""
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2020-01-01", periods=days)
    returns = rng.normal(0.0004, 0.01, size=(days, 3))
    prices = 100.0 * np.cumprod(1.0 + returns, axis=0)
    return pd.DataFrame(prices, index=dates, columns=["ASSET_A", "ASSET_B", "ASSET_C"])


def test_monte_carlo_shapes_and_cash_accounting():
    prices = _make_synthetic_prices(300)
    weights = np.array([0.50, 0.30, 0.20])

    res = run_rebalance_comparison(
        prices=prices,
        weights=weights,
        initial_investment=5000.0,
        monthly_contribution=200.0,
        years=2,
        num_simulations=50,
        rebalance_days=126,
    )

    expected_days = 252 * 2
    assert res["no_rebal_paths"].shape == (expected_days, 50)
    assert res["rebal_paths"].shape == (expected_days, 50)
    assert not np.isnan(res["no_rebal_paths"]).any()
    assert not np.isnan(res["rebal_paths"]).any()

    # Day 0 starts at initial investment; total cash increases only by €200 every 21 days
    assert res["cash_contributed"][0] == pytest.approx(5000.0)
    expected_dca_count = (expected_days - 1) // 21
    assert res["cash_contributed"][-1] == pytest.approx(5000.0 + 200.0 * expected_dca_count)


def test_historical_stress_test_exact_drawdown_and_recovery():
    # Construct an exact known crash & recovery curve:
    # Day 0: 100 -> Day 1 (Peak): 120 -> Day 2 (Trough): 90 (-25% DD) -> Day 4 (Recovery): 120
    dates = pd.bdate_range("2020-02-18", periods=5)
    prices = pd.DataFrame(
        {
            "A": [100.0, 120.0, 90.0, 105.0, 120.0],
            "B": [100.0, 120.0, 90.0, 105.0, 120.0],
        },
        index=dates,
    )
    weights = np.array([0.60, 0.40])

    res = run_historical_stress_test(
        prices=prices,
        weights=weights,
        start_date="2020-02-18",
        end_date="2020-02-24",
        initial_capital=10000.0,
    )

    assert res["peak_value"] == pytest.approx(12000.0)
    assert res["trough_value"] == pytest.approx(9000.0)
    assert res["max_drawdown"] == pytest.approx(-0.25)
    assert res["days_to_trough"] == 1
    assert res["recovery_days"] == 2
    assert res["recovery_date"] == "2020-02-24"