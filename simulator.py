import matplotlib.pyplot as plt
import numpy as np

from engine.data_loader import fetch_aligned_prices
from engine.monte_carlo import run_rebalance_comparison
from engine.stress_test import CRISIS_WINDOWS, run_historical_stress_test

tickers = ["VWCE.DE", "NOKIA.HE", "VOLV-B.ST", "EUNA.DE"]
weights = np.array([0.50, 0.20, 0.10, 0.20])
equity_mask = [True, True, True, False]  # First 3 are stocks (80%), last is bonds (20%)
print("Loading v0.5 Nordic & Euro UCITS market data (with FX normalization)...")# 'max' captures full history back to 2019 (includes both 2020 COVID & 2022 inflation crashes)
prices = fetch_aligned_prices(tickers, period="max")

# ==========================================
# PART 1: 10-Year Forward Monte Carlo (v0.3)
# ==========================================
print("Running 1,000 correlated Cholesky simulations...")
results = run_rebalance_comparison(
    prices=prices,
    weights=weights,
    initial_investment=5000,
    monthly_contribution=200,
    years=10,
    num_simulations=1000,
    equity_mask=equity_mask,
)

med_no_rebal = np.percentile(results["no_rebal_paths"], 50, axis=1)
med_rebal = np.percentile(results["rebal_paths"], 50, axis=1)
p10_rebal = np.percentile(results["rebal_paths"], 10, axis=1)
p90_rebal = np.percentile(results["rebal_paths"], 90, axis=1)
cash = results["cash_contributed"]

print("\n--- 10-Year Rebalancing Comparison (Median) ---")
print(f"Total Cash Contributed:       €{cash[-1]:,.2f}")
print(f"Unrebalanced (Buy & Drift):   €{med_no_rebal[-1]:,.2f}")
print(f"Rebalanced (Every 6 Months):  €{med_rebal[-1]:,.2f}")
print(
    f"Unrebalanced Final Stock %:   {results['median_final_equity_share']:.1%} (Target was 80.0%)"
)

# ==========================================
# PART 2: Historical Crisis Stress-Tests (v0.4)
# ==========================================
print("\n--- Historical Crisis Stress-Tests (€10,000 Starting Value) ---")
stress_results = {}

for crisis_name, (start_dt, end_dt) in CRISIS_WINDOWS.items():
    res = run_historical_stress_test(
        prices=prices,
        weights=weights,
        start_date=start_dt,
        end_date=end_dt,
        initial_capital=10000.0,
    )
    stress_results[crisis_name] = res

    rec_str = (
        f"{res['recovery_days']} trading days (on {res['recovery_date']})"
        if res["recovery_days"] is not None
        else "Not recovered within window"
    )
    print(f"\n[{crisis_name}]")
    print(f"  Peak -> Trough:   €{res['peak_value']:,.2f} ({res['peak_date']}) -> €{res['trough_value']:,.2f} ({res['trough_date']})")
    print(f"  Max Drawdown:     {res['max_drawdown']:.2%} (in {res['days_to_trough']} trading days)")
    print(f"  Recovery Time:    {rec_str}")

# ==========================================
# PART 3: Visualizations (Monte Carlo + Drawdowns)
# ==========================================
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 9))

# Top Chart: 1,000-Run Monte Carlo Cone & Rebalancing
ax1.plot(results["rebal_paths"][:, :50], color="gray", alpha=0.12)
ax1.fill_between(
    range(len(med_rebal)),
    p10_rebal,
    p90_rebal,
    color="#00ffcc",
    alpha=0.12,
    label="10th–90th % Cone (Rebalanced)",
)
ax1.plot(med_no_rebal, color="#e67e22", linewidth=2.5, label="Unrebalanced Median (Drift)")
ax1.plot(med_rebal, color="#00ffcc", linewidth=2.5, linestyle="--", label="Rebalanced Every 6 Mo (Median)")
ax1.plot(cash, color="#f1c40f", linestyle=":", linewidth=2, label="Total Cash Contributed")
ax1.set_title("v0.5 Cholesky Multi-Asset Simulation (1,000 Runs): Drift vs. 6-Month Rebalancing")
ax1.set_xlabel("Trading Days (252 days = 1 Year)")
ax1.set_ylabel("Portfolio Value (€)")
ax1.legend()
ax1.grid(alpha=0.3)

# Bottom Chart: Historical Crisis Drawdowns (% Drop from Peak)
colors = ["#e74c3c", "#9b59b6"]
for (crisis_name, res), color in zip(stress_results.items(), colors):
    dd_pct = res["drawdown_series"].values * 100
    ax2.plot(dd_pct, color=color, linewidth=2, label=f"{crisis_name} (MaxDD: {res['max_drawdown']:.1%})")

ax2.axhline(0, color="black", linewidth=1, alpha=0.5)
ax2.set_title("v0.4 Historical Crisis Stress-Tests: Drawdown Depth & Recovery Path")
ax2.set_xlabel("Trading Days Since Crisis Window Start")
ax2.set_ylabel("Drawdown from Peak (%)")
ax2.legend()
ax2.grid(alpha=0.3)

plt.tight_layout()
plt.show()