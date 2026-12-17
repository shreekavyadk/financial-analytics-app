import streamlit as st

from modules import algorithmic_trading
from modules import analytics
from modules import bank_screener
from modules import garch
from modules import moving_averages
from modules import pairs_trading
from modules import portfolio
from modules import risk_frontier
from utils.data import BANK_OPTIONS
from utils.ui import inject_custom_css, render_page_header


# ============================================================
# ########## MAKE CHANGES HERE: APPLICATION CONFIGURATION ##########
# ============================================================

st.set_page_config(
    page_title="PSU Bank Analytics | FINA",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_custom_css()

# ============================================================
# ########## END CUSTOMIZATION ZONE ##########
# ============================================================


# ============================================================
# ########## MAKE CHANGES HERE: PAGE NAVIGATION ##########
# ============================================================

PAGES = {
    "Home": None,
    "Bank Screener & Scanner": bank_screener.render,
    "Portfolio Analysis": portfolio.render,
    "Efficient Frontier & Monte Carlo": risk_frontier.render,
    "Pairs Trading Lab": pairs_trading.render,
    "GARCH Modelling": garch.render,
    "Algorithmic Trading": algorithmic_trading.render,
    "Moving Averages": moving_averages.render,
    "Financial Analytics": analytics.render,
}

if "nav_page" not in st.session_state:
    st.session_state["nav_page"] = "Home"


def _navigate_to(page_name):
    st.session_state["nav_page"] = page_name


st.sidebar.markdown("## 🏦 FINA")
st.sidebar.caption("Indian PSU Bank Analytics Suite")
st.sidebar.divider()

selected_page = st.sidebar.radio(
    "Navigate",
    list(PAGES.keys()),
    key="nav_page",
)

st.sidebar.divider()
st.sidebar.markdown("**Tracked Banks (NSE)**")
for bank_name, ticker in BANK_OPTIONS.items():
    st.sidebar.markdown(f"- **{bank_name}** (`{ticker}`)")

# ============================================================
# ########## END CUSTOMIZATION ZONE ##########
# ============================================================


if selected_page == "Home":
    render_page_header(
        "FINA | Indian PSU Bank Analytics",
        "Interactive portfolio optimization, volatility modelling, backtesting, and cross-bank analytics.",
        badge="NSE Public Sector Banks",
    )

    pills_html = "".join(
        f'<span class="fina-pill">🏛️ <strong>{name}</strong> &middot; {ticker}</span>'
        for name, ticker in BANK_OPTIONS.items()
    )
    st.markdown(pills_html, unsafe_allow_html=True)
    st.write("")

    st.subheader("Analytics Modules")

    cards = [
        (
            "🏛️ Bank Screener & Scanner",
            "Compare P/B, P/E, ROE, dividend yield, technical trend regimes, and Nifty Bank relative strength.",
            "Bank Screener & Scanner",
            "btn_screener",
        ),
        (
            "📈 Portfolio Analysis",
            "Build equal, risk-parity, custom-weighted, or optimized portfolios with drawdown and benchmark tracking.",
            "Portfolio Analysis",
            "btn_portfolio",
        ),
        (
            "🎯 Efficient Frontier & Monte Carlo",
            "Simulate thousands of Markowitz portfolios, Monte Carlo price cones, and VaR / Expected Shortfall (CVaR).",
            "Efficient Frontier & Monte Carlo",
            "btn_frontier",
        ),
        (
            "⚖️ Pairs Trading Lab",
            "Run Engle-Granger cointegration tests, spread Z-scores, and mean-reversion backtests across bank pairs.",
            "Pairs Trading Lab",
            "btn_pairs",
        ),
        (
            "📉 GARCH Modelling",
            "Estimate GARCH, EGARCH, and GJR-GARCH conditional volatility with multi-step volatility forecasts.",
            "GARCH Modelling",
            "btn_garch",
        ),
        (
            "🤖 Algorithmic Trading",
            "Backtest SMA, EMA, RSI, and MACD strategies with transaction costs, trade logs, and parameter heatmaps.",
            "Algorithmic Trading",
            "btn_algo",
        ),
        (
            "📊 Moving Averages",
            "Analyze price trends with interactive candlesticks, SMA overlays, volume bars, and custom date ranges.",
            "Moving Averages",
            "btn_sma",
        ),
        (
            "🔍 Financial Analytics",
            "Compare normalized bank performance, rolling volatility, correlations, beta, and calendar seasonality.",
            "Financial Analytics",
            "btn_analytics",
        ),
    ]

    for row_start in range(0, len(cards), 3):
        cols = st.columns(3)
        for col, (title, desc, target, btn_key) in zip(cols, cards[row_start : row_start + 3]):
            with col:
                st.markdown(
                    f'<div class="fina-card"><h3>{title}</h3><p>{desc}</p></div>',
                    unsafe_allow_html=True,
                )
                st.button(
                    f"Open {target}",
                    key=btn_key,
                    width="stretch",
                    on_click=_navigate_to,
                    args=(target,),
                )

    st.divider()
    st.caption(
        "Data sourced via Yahoo Finance (`yfinance`). Educational and research use only — not investment advice."
    )

else:
    top_col1, top_col2 = st.columns([1, 4])
    with top_col1:
        st.button(
            "← Back to Home",
            key="btn_back_home",
            width="stretch",
            on_click=_navigate_to,
            args=("Home",),
        )
    with top_col2:
        st.caption(f"Current Module: **{selected_page}**  ·  Use the sidebar or Home to switch modules.")
    PAGES[selected_page]()
