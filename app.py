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

# Tighten mobile padding & make metric cards compact on small screens
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.2rem;
        padding-bottom: 1.5rem;
        padding-left: 0.9rem;
        padding-right: 0.9rem;
    }
    [data-testid="stMetricValue"] {
        font-size: 1.35rem;
    }
    [data-testid="stMetricLabel"] {
        font-size: 0.8rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown("### 🇪🇺 Euro & Nordic Portfolio Stress-Tester")
st.caption("Correlated Monte Carlo simulation & historical crisis replay in EUR (€)")

# ==========================================
# MOBILE-FRIENDLY CONTROLS (ON MAIN SCREEN)
# ==========================================
PRESETS = {
    "Balanced Euro UCITS (80/20)": {
        "tickers": ["VWCE.DE", "EUNL.DE", "EUNA.DE"],
        "weights": [0.50, 0.30, 0.20],
        "equity_mask": [True, True, False],
    },
    "100% Global Growth (All-Equity)": {
        "tickers": ["VWCE.DE", "EUNL.DE"],
        "weights": [0.60, 0.40],
        "equity_mask": [True, True],
    },
    "Nasdaq-100 Tech Tilt (90/10)": {
        "tickers": ["SXRV.DE", "VWCE.DE", "EUNA.DE"],
        "weights": [0.45, 0.45, 0.10],
        "equity_mask": [True, True, False],
    },
    "Helsinki Blue-Chips + World (85/15)": {
        "tickers": ["VWCE.DE", "KNEBV.HE", "NDA-FI.HE", "NESTE.HE", "EUNA.DE"],
        "weights": [0.45, 0.15, 0.15, 0.10, 0.15],
        "equity_mask": [True, True, True, True, False],
    },
    "Nordic Giants Blend (80/20)": {
        "tickers": ["VWCE.DE", "NOKIA.HE", "VOLV-B.ST", "ERIC-B.ST", "EUNA.DE"],
        "weights": [0.45, 0.15, 0.15, 0.05, 0.20],
        "equity_mask": [True, True, True, True, False],
    },
    "European Core & Dividend (75/25)": {
        "tickers": ["EXS1.DE", "EUNL.DE", "EUNA.DE"],
        "weights": [0.40, 0.35, 0.25],
        "equity_mask": [True, True, False],
    },
    "Conservative Cushion (50/50)": {
        "tickers": ["VWCE.DE", "EUNA.DE"],
        "weights": [0.50, 0.50],
        "equity_mask": [True, False],
    },
}

preset_name = st.selectbox("Portfolio Strategy", list(PRESETS.keys()))
preset = PRESETS[preset_name]
tickers = preset["tickers"]
weights = np.array(preset["weights"])
equity_mask = preset["equity_mask"]

alloc_summary = " · ".join(f"`{t}` {w:.0%}" for t, w in zip(tickers, weights))
st.markdown(f"**Mix:** {alloc_summary}")

with st.expander("⚙️ Adjust Lump Sum, Monthly DCA & Horizon", expanded=False):
    col_a, col_b = st.columns(2)
    with col_a:
        initial_capital = st.slider("Initial Lump Sum (€)", 1000, 50000, 5000, step=1000)
        years = st.slider("Horizon (Years)", 3, 25, 15)
    with col_b:
        monthly_dca = st.slider("Monthly DCA (€)", 0, 2000, 200, step=50)
        num_sims = st.select_slider("Monte Carlo Runs", options=[250, 500, 1000], value=500)

# ==========================================
# DATA & ENGINE EXECUTION
# ==========================================
@st.cache_data(ttl=3600)
def load_cached_market_data(ticker_list: tuple[str, ...]):
    return fetch_aligned_prices(list(ticker_list), period="max")

with st.spinner("Running simulation in EUR..."):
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

# ==========================================
# COMPACT 2x2 KPI GRID FOR MOBILE & DESKTOP
# ==========================================
r1_c1, r1_c2 = st.columns(2)
r1_c1.metric("Total Cash Put In", f"€{cash[-1]:,.0f}")
r1_c2.metric(
    "Median (6-Mo Rebalanced)",
    f"€{med_rebal[-1]:,.0f}",
    f"+€{med_rebal[-1] - cash[-1]:,.0f} gain",
)

r2_c1, r2_c2 = st.columns(2)
r2_c1.metric(
    "Median (Buy & Drift)",
    f"€{med_no_rebal[-1]:,.0f}",
    f"+€{med_no_rebal[-1] - cash[-1]:,.0f} gain",
)
target_eq = sum(w for w, is_eq in zip(weights, equity_mask) if is_eq)
r2_c2.metric(
    "Unrebalanced Stock %",
    f"{results['median_final_equity_share']:.1%}",
    f"Target {target_eq:.0%}",
    delta_color="inverse",
)

# ==========================================
# CHART 1: Mobile-Tuned Plotly Monte Carlo Cone
# ==========================================
st.subheader(f"{years}-Year Projection ({num_sims} Runs)")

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
    xaxis_title="Trading Days (252 = 1 Yr)",
    yaxis_title="Value (€)",
    hovermode="x unified",
    template="plotly_dark",
    height=360,
    margin=dict(l=5, r=5, t=45, b=10),
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=1.02,
        xanchor="left",
        x=0,
        font=dict(size=11),
    ),
)
st.plotly_chart(fig_mc, width="stretch", config={"displayModeBar": False})

# ==========================================
# CHART 2: Historical Crisis Stress-Tests
# ==========================================
st.subheader("Historical Crisis Replay (€10k Start)")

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
        f"{res['recovery_days']} days ({res['recovery_date']})"
        if res["recovery_days"] is not None
        else "Unrecovered in window"
    )
    with crisis_cols[idx]:
        st.info(
            f"**{crisis_name}**\n\n"
            f"- **Max Drop:** `{res['max_drawdown']:.1%}` ({res['days_to_trough']}d to bottom)\n"
            f"- **€10k Low:** `€{res['trough_value']:,.0f}`\n"
            f"- **Recovery:** {rec_label}"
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
    xaxis_title="Days Since Crisis Start",
    yaxis_title="Drawdown (%)",
    hovermode="x unified",
    template="plotly_dark",
    height=310,
    margin=dict(l=5, r=5, t=45, b=10),
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=1.02,
        xanchor="left",
        x=0,
        font=dict(size=11),
    ),
)
st.plotly_chart(fig_dd, width="stretch", config={"displayModeBar": False})