import numpy as np
import plotly.graph_objects as go
import streamlit as st

from engine.data_loader import fetch_aligned_prices
from engine.monte_carlo import run_rebalance_comparison
from engine.stress_test import CRISIS_WINDOWS, run_historical_stress_test

st.set_page_config(
    page_title="Euro Portfolio Stress-Tester",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ==========================================
# PORTFOLIO PRESETS & DESCRIPTIONS
# ==========================================
PRESETS = {
    "Balanced Euro UCITS (80/20)": {
        "summary": "Classic 80% global stock / 20% Euro-hedged bond mix for steady long-term growth with a crash cushion.",
        "tickers": ["VWCE.DE", "EUNL.DE", "EUNA.DE"],
        "names": [
            "Vanguard FTSE All-World (Global Stocks)",
            "iShares Core MSCI World (Developed Stocks)",
            "iShares Global Aggregate Bond (EUR Hedged)",
        ],
        "weights": [0.50, 0.30, 0.20],
        "equity_mask": [True, True, False],
    },
    "100% Global Growth (All-Equity)": {
        "summary": "Maximum long-term compounding across 3,600+ global companies with zero bond cushion.",
        "tickers": ["VWCE.DE", "EUNL.DE"],
        "names": [
            "Vanguard FTSE All-World (Global Stocks)",
            "iShares Core MSCI World (Developed Stocks)",
        ],
        "weights": [0.60, 0.40],
        "equity_mask": [True, True],
    },
    "Nasdaq-100 Tech Tilt (90/10)": {
        "summary": "High-growth US tech tilt paired with broad global equities and a 10% bond buffer.",
        "tickers": ["SXRV.DE", "VWCE.DE", "EUNA.DE"],
        "names": [
            "iShares Nasdaq-100 UCITS (US Tech)",
            "Vanguard FTSE All-World (Global Stocks)",
            "iShares Global Aggregate Bond (EUR Hedged)",
        ],
        "weights": [0.45, 0.45, 0.10],
        "equity_mask": [True, True, False],
    },
    "Helsinki Blue-Chips + World (85/15)": {
        "summary": "Combines major Nasdaq Helsinki companies (KONE, Nordea, Neste) with a global ETF core.",
        "tickers": ["VWCE.DE", "KNEBV.HE", "NDA-FI.HE", "NESTE.HE", "EUNA.DE"],
        "names": [
            "Vanguard FTSE All-World (Global Stocks)",
            "KONE Oyj (Helsinki Industrials)",
            "Nordea Bank Abp (Nordic Financials)",
            "Neste Oyj (Renewable Fuels)",
            "iShares Global Aggregate Bond (EUR Hedged)",
        ],
        "weights": [0.45, 0.15, 0.15, 0.10, 0.15],
        "equity_mask": [True, True, True, True, False],
    },
    "Nordic Giants Blend (80/20)": {
        "summary": "Multi-currency EUR + SEK blend across Finnish and Swedish industrial and telecom leaders.",
        "tickers": ["VWCE.DE", "NOKIA.HE", "VOLV-B.ST", "ERIC-B.ST", "EUNA.DE"],
        "names": [
            "Vanguard FTSE All-World (Global Stocks)",
            "Nokia Oyj (Finland · EUR)",
            "AB Volvo (Sweden · SEK → EUR)",
            "Telefonaktiebolaget LM Ericsson (Sweden · SEK → EUR)",
            "iShares Global Aggregate Bond (EUR Hedged)",
        ],
        "weights": [0.45, 0.15, 0.15, 0.05, 0.20],
        "equity_mask": [True, True, True, True, False],
    },
    "European Core & Dividend (75/25)": {
        "summary": "Tilts toward German/European blue-chips alongside developed global stocks and Euro bonds.",
        "tickers": ["EXS1.DE", "EUNL.DE", "EUNA.DE"],
        "names": [
            "iShares Core DAX UCITS (German Blue-Chips)",
            "iShares Core MSCI World (Developed Stocks)",
            "iShares Global Aggregate Bond (EUR Hedged)",
        ],
        "weights": [0.40, 0.35, 0.25],
        "equity_mask": [True, True, False],
    },
    "Conservative Cushion (50/50)": {
        "summary": "Half global equities, half Euro-hedged bonds—built to minimize drawdowns during market crashes.",
        "tickers": ["VWCE.DE", "EUNA.DE"],
        "names": [
            "Vanguard FTSE All-World (Global Stocks)",
            "iShares Global Aggregate Bond (EUR Hedged)",
        ],
        "weights": [0.50, 0.50],
        "equity_mask": [True, False],
    },
}

# ==========================================
# SESSION STATE NAVIGATION & DEFAULTS
# ==========================================
if "page" not in st.session_state:
    st.session_state.page = "setup"
if "preset_name" not in st.session_state:
    st.session_state.preset_name = "Balanced Euro UCITS (80/20)"
if "initial_capital" not in st.session_state:
    st.session_state.initial_capital = 5000
if "monthly_dca" not in st.session_state:
    st.session_state.monthly_dca = 200
if "years" not in st.session_state:
    st.session_state.years = 10
if "num_sims" not in st.session_state:
    st.session_state.num_sims = 500


@st.cache_data(ttl=3600)
def load_cached_market_data(ticker_list: tuple[str, ...]):
    return fetch_aligned_prices(list(ticker_list), period="max")


# ==========================================
# SCREEN 1: PORTFOLIO SELECTION & SLIDERS
# ==========================================
if st.session_state.page == "setup":
    st.title("🇪🇺 Euro & Nordic Portfolio Stress-Tester")
    st.caption(
        "Step 1 of 2 · Choose a portfolio strategy and set your investment parameters"
    )

    with st.container(border=True):
        st.subheader("1. What do you want to invest in?")
        selected_preset = st.selectbox(
            "Select a Portfolio Preset",
            list(PRESETS.keys()),
            index=list(PRESETS.keys()).index(st.session_state.preset_name),
        )
        st.session_state.preset_name = selected_preset
        preset = PRESETS[selected_preset]

        st.info(preset["summary"])

        st.markdown("**What's inside this portfolio:**")
        for ticker, asset_name, w, is_eq in zip(
            preset["tickers"],
            preset["names"],
            preset["weights"],
            preset["equity_mask"],
        ):
            badge = "Stock / Equity" if is_eq else "Bond Cushion"
            st.markdown(f"- **`{ticker}`** — {asset_name} · **{w:.0%}** *({badge})*")

    with st.container(border=True):
        st.subheader("2. How much & for how long?")
        col1, col2 = st.columns(2)
        with col1:
            st.session_state.initial_capital = st.slider(
                "Initial Lump Sum (€)",
                min_value=1000,
                max_value=50000,
                value=st.session_state.initial_capital,
                step=1000,
            )
            st.session_state.years = st.slider(
                "Investment Horizon (Years)",
                min_value=3,
                max_value=25,
                value=st.session_state.years,
            )
        with col2:
            st.session_state.monthly_dca = st.slider(
                "Monthly Contribution (€)",
                min_value=0,
                max_value=2000,
                value=st.session_state.monthly_dca,
                step=50,
            )
            st.session_state.num_sims = st.select_slider(
                "Monte Carlo Simulations",
                options=[250, 500, 1000],
                value=st.session_state.num_sims,
            )

    if st.button("Run Stress-Test & Simulation →", type="primary", width="stretch"):
        st.session_state.page = "results"
        st.rerun()

# ==========================================
# SCREEN 2: SIMULATION & STRESS-TEST RESULTS
# ==========================================
else:
    preset = PRESETS[st.session_state.preset_name]
    tickers = preset["tickers"]
    weights = np.array(preset["weights"])
    equity_mask = preset["equity_mask"]

    initial_capital = st.session_state.initial_capital
    monthly_dca = st.session_state.monthly_dca
    years = st.session_state.years
    num_sims = st.session_state.num_sims

    if st.button("← Change Portfolio or Sliders"):
        st.session_state.page = "setup"
        st.rerun()

    st.title(f"📊 {st.session_state.preset_name}")
    st.caption(
        f"€{initial_capital:,} initial + €{monthly_dca:,}/mo over {years} years ({num_sims} Monte Carlo runs)"
    )

    with st.spinner("Loading market data & running Cholesky simulation in EUR..."):
        prices = load_cached_market_data(tuple(tickers))

    results = run_rebalance_comparison(
        prices=prices,
        weights=weights,
        initial_investment=float(initial_capital),
        monthly_contribution=float(monthly_dca),
        years=years,
        num_simulations=num_sims,
        equity_mask=equity_mask,
    )

    med_no_rebal = np.percentile(results["no_rebal_paths"], 50, axis=1)
    med_rebal = np.percentile(results["rebal_paths"], 50, axis=1)
    p10_rebal = np.percentile(results["rebal_paths"], 10, axis=1)
    p90_rebal = np.percentile(results["rebal_paths"], 90, axis=1)
    cash = results["cash_contributed"]
    days = np.arange(len(med_rebal))

    # KPI Summary
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Cash Put In", f"€{cash[-1]:,.0f}")
    c2.metric(
        "Median (6-Mo Rebalanced)",
        f"€{med_rebal[-1]:,.0f}",
        f"+€{med_rebal[-1] - cash[-1]:,.0f} gain",
    )
    c3.metric(
        "Median (Buy & Drift)",
        f"€{med_no_rebal[-1]:,.0f}",
        f"+€{med_no_rebal[-1] - cash[-1]:,.0f} gain",
    )
    target_eq = sum(w for w, is_eq in zip(weights, equity_mask) if is_eq)
    c4.metric(
        "Unrebalanced Stock %",
        f"{results['median_final_equity_share']:.1%}",
        f"Target was {target_eq:.0%}",
        delta_color="inverse",
    )

    # Chart 1: Forward Monte Carlo Cone
    st.subheader(f"{years}-Year Forward Projection")
    fig_mc = go.Figure()

    fig_mc.add_trace(
        go.Scatter(
            x=np.concatenate([days, days[::-1]]),
            y=np.concatenate([p90_rebal, p10_rebal[::-1]]),
            fill="toself",
            fillcolor="rgba(0, 212, 170, 0.15)",
            line=dict(color="rgba(255,255,255,0)"),
            hoverinfo="skip",
            name="10th–90th % Cone",
        )
    )
    fig_mc.add_trace(
        go.Scatter(
            x=days,
            y=med_no_rebal,
            mode="lines",
            line=dict(color="#f39c12", width=2.5),
            name="Buy & Drift",
        )
    )
    fig_mc.add_trace(
        go.Scatter(
            x=days,
            y=med_rebal,
            mode="lines",
            line=dict(color="#00d4aa", width=2.5, dash="dash"),
            name="6-Mo Rebalanced",
        )
    )
    fig_mc.add_trace(
        go.Scatter(
            x=days,
            y=cash,
            mode="lines",
            line=dict(color="#95a5a6", width=2, dash="dot"),
            name="Cash Put In",
        )
    )

    fig_mc.update_layout(
        xaxis_title="Trading Days (252 days = 1 Year)",
        yaxis_title="Portfolio Value (€)",
        hovermode="x unified",
        template="plotly_dark",
        height=400,
        margin=dict(l=10, r=10, t=50, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    st.plotly_chart(fig_mc, width="stretch", config={"displayModeBar": False})

    # Chart 2: Historical Crisis Replay
    st.subheader("Historical Crisis Stress-Tests (€10,000 Starting Value)")
    fig_dd = go.Figure()
    crisis_cols = st.columns(len(CRISIS_WINDOWS))
    palette = ["#e74c3c", "#9b59b6"]

    for idx, (crisis_name, (start_dt, end_dt)) in enumerate(CRISIS_WINDOWS.items()):
        res = run_historical_stress_test(
            prices=prices,
            weights=weights,
            start_date=start_dt,
            end_date=end_dt,
            initial_capital=10000.0,
        )
        rec_label = (
            f"{res['recovery_days']} trading days ({res['recovery_date']})"
            if res["recovery_days"] is not None
            else "Not recovered in window"
        )
        with crisis_cols[idx]:
            st.info(
                f"**{crisis_name}**\n\n"
                f"- **Max Drawdown:** `{res['max_drawdown']:.2%}` (in {res['days_to_trough']} days)\n"
                f"- **Peak → Trough:** `€{res['peak_value']:,.0f}` → `€{res['trough_value']:,.0f}`\n"
                f"- **Recovery Time:** {rec_label}"
            )

        fig_dd.add_trace(
            go.Scatter(
                x=list(range(len(res["drawdown_series"]))),
                y=res["drawdown_series"].values * 100,
                mode="lines",
                line=dict(color=palette[idx % len(palette)], width=2.5),
                name=f"{crisis_name} ({res['max_drawdown']:.1%})",
            )
        )

    fig_dd.update_layout(
        xaxis_title="Trading Days Since Crisis Start",
        yaxis_title="Drawdown from Peak (%)",
        hovermode="x unified",
        template="plotly_dark",
        height=350,
        margin=dict(l=10, r=10, t=50, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    st.plotly_chart(fig_dd, width="stretch", config={"displayModeBar": False})