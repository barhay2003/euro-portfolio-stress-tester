# Euro & Nordic Portfolio Stress-Tester & Monte Carlo Simulator

**Live Web App:** https://euro-portfolio-stress-tester-aicc786yea2tgrymym9nse.streamlit.app/

A quantitative portfolio simulation and risk-analysis engine built in Python. Designed to model multi-asset allocation strategies, historical market drawdowns, and long-term compounding for European retail investors using Euro-denominated UCITS ETFs and Nordic equities.

---

## Why This Project Exists
Most retail portfolio calculators rely on single-line average return projections and US-centric assumptions that ignore currency drag, volatility clustering, and allocation drift. 

This tool acts as a quantitative "flight simulator" for personal capital—allowing users to stress-test asset mixes against historical market crashes (such as the 2020 COVID shock and 2022 rate-hike cycle) and simulate thousands of correlated future market paths in Euros (€).

---

## Current Capabilities (v1.0)
- **Interactive Web Dashboard (`app.py`):** Mobile-responsive Streamlit + Plotly interface with portfolio presets, real-time parameter sliders (lump sum, monthly DCA, horizon, simulation count), and interactive probability cone and drawdown charts.
- **Multi-Currency Market Data & Caching:** Automated retrieval of historical daily closing prices via `yfinance` across European UCITS ETFs (`.DE`) and Nordic equities (`.HE`, `.ST`), with automatic FX normalization into Euros (`EUR/SEK`, `EUR/USD`) and 24-hour local CSV caching (`data_cache/`).
- **Correlated Multi-Asset Monte Carlo Engine:** Uses Cholesky decomposition ($L L^T = \Sigma$) to simulate up to 1,000 correlated asset trajectories with monthly Dollar-Cost Averaging (DCA), tracking allocation drift and comparing **Unrebalanced ("Buy & Drift")** vs. **6-Month Periodic Rebalancing**.
- **Historical Crisis Stress-Testing:** Replays historical crash windows (`2020 COVID-19 Crash` and `2022 Inflation & Rate-Hike Slump`) to compute exact Maximum Drawdown (`MaxDD`), days to trough, and recovery timelines.
- **Automated Math Verification:** Includes an offline `pytest` suite (`tests/test_math.py`) validating simulation shapes, DCA cash accounting, drawdown math, and dynamic equity drift tracking.

---

## Development Roadmap
- [x] **v0.1 — Core Prototype:** Single-curve Monte Carlo simulation engine and percentile visualization (`simulator.py`).
- [x] **v0.2 — Euro Localization & DCA:** Native support for Euro-denominated UCITS ETFs (e.g., `VWCE.DE`, `EUNL.DE`, `EUNA.DE`) and recurring monthly contributions (Dollar-Cost Averaging).
- [x] **v0.3 — Multi-Asset Correlated Simulation:** Cholesky decomposition for independent asset path generation with a 6-month periodic rebalancing toggle (`ON` vs. `OFF`).
- [x] **v0.4 — Historical Stress-Testing:** Maximum drawdown (`MaxDD`) and time-to-recovery analysis across historical crisis windows (`2020 COVID-19` & `2022 Inflation`).
- [x] **v0.5 — Nordic Equities, FX Normalization & Caching:** Support for Helsinki (`.HE`) and Stockholm (`.ST`) tickers with automatic `EUR` FX conversion, local CSV caching, and `pytest` math verification.
- [x] **v1.0 — Interactive Web Application:** Interactive, mobile-responsive Streamlit + Plotly dashboard (`app.py`) deployed live.
- [ ] **v2.0 — AI Risk & Rebalancing Copilot:** Structured LLM analysis layer that explains portfolio concentration risk, currency exposure, and drawdown sensitivity in plain language.

---

## Project Architecture
```text
├── engine/
│   ├── __init__.py
│   ├── data_loader.py       # Market data ingestion, EUR FX normalization & local caching
│   ├── monte_carlo.py       # Cholesky multi-asset simulation & rebalancing math
│   └── stress_test.py       # Historical crisis replay, MaxDD & recovery engine
├── tests/
│   └── test_math.py         # Offline pytest suite for financial & statistical math
├── data_cache/              # Git-ignored local CSV price cache (24h TTL)
├── app.py                   # Interactive v1.0 Streamlit + Plotly web dashboard
├── simulator.py             # Standalone CLI runner & matplotlib visualization
├── requirements.txt         # Project dependencies
└── README.md