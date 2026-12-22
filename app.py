import importlib

import streamlit as st

from modules.dashboard import render_closed_loop_dashboard
from utils.data import BANK_OPTIONS, PRIVATE_BANKS, PSU_BANKS, get_data_last_updated
from utils.ui import inject_custom_css, render_footer, render_nmims_authors_block


# ============================================================
# ########## MAKE CHANGES HERE: APPLICATION CONFIGURATION ##########
# ============================================================

st.set_page_config(
    page_title="PSU & Private Bank Analytics | Investopedia",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_custom_css()

# ============================================================
# ########## END CUSTOMIZATION ZONE ##########
# ============================================================


# ============================================================
# ########## MAKE CHANGES HERE: PERSONAS & PAGE NAVIGATION ##########
# ============================================================

PAGES = {
    "Home": None,
    "Bank Screener & Scanner": "bank_screener",
    "Portfolio Analysis": "portfolio",
    "Efficient Frontier & Monte Carlo": "risk_frontier",
    "VAR & VECM Modelling": "var_vecm",
    "ARDL Modelling": "ardl",
    "Pairs Trading Lab": "pairs_trading",
    "GARCH Modelling": "garch",
    "Algorithmic Trading": "algorithmic_trading",
    "Moving Averages": "moving_averages",
    "Financial Analytics": "analytics",
}  # module names, imported only when the page is opened (keeps start-up fast and memory low)

PERSONAS = {
    "Student": {
        "slug": "student",
        "badge": "Student Learning Mode",
        "home_title": "Investopedia | Student Learning Workspace",
        "home_subtitle": "Built for finance students learning closed-loop investing across portfolio strategies, market & credit risk, VAR/VECM, ARDL, and GARCH.",
        "pages": [
            "Home",
            "Financial Analytics",
            "Portfolio Analysis",
            "Efficient Frontier & Monte Carlo",
            "VAR & VECM Modelling",
            "ARDL Modelling",
            "GARCH Modelling",
            "Moving Averages",
        ],
    },
    "Retail investor": {
        "slug": "retail",
        "badge": "Retail Investor Mode",
        "home_title": "Investopedia | Retail Investor Desk",
        "home_subtitle": "Designed for individual investors seeking plain-English BUY/SELL/HOLD verdicts, valuation checks, and hedged portfolios.",
        "pages": [
            "Home",
            "Bank Screener & Scanner",
            "Moving Averages",
            "Portfolio Analysis",
        ],
    },
    "Bank analyst": {
        "slug": "bank",
        "badge": "Bank Analyst Mode",
        "home_title": "Investopedia | Bank Analyst Workbench",
        "home_subtitle": "Tailored for banking and equity analysts reviewing PSU & Private bank multiples, VAR/VECM spillovers, and GARCH volatility.",
        "pages": [
            "Home",
            "Bank Screener & Scanner",
            "Financial Analytics",
            "VAR & VECM Modelling",
            "GARCH Modelling",
        ],
    },
    "Quant analyst": {
        "slug": "quant",
        "badge": "Quant Research Mode",
        "home_title": "Investopedia | Quantitative Research Lab",
        "home_subtitle": "Built for quantitative researchers testing Long/Short, Protective Put, VAR/VECM, Pairs, GARCH, and Merton credit risk models.",
        "pages": [
            "Home",
            "Algorithmic Trading",
            "VAR & VECM Modelling",
            "Pairs Trading Lab",
            "GARCH Modelling",
            "Efficient Frontier & Monte Carlo",
            "Moving Averages",
        ],
    },
    "All modules": {
        "slug": "all",
        "badge": "Full Suite Access",
        "home_title": "Investopedia | Closed-Loop Bank Analytics",
        "home_subtitle": "End-to-end closed-loop analytics across 5 PSU and 8 Private banks — from screening and econometrics to hedged portfolios and risk.",
        "pages": [
            "Home",
            "Bank Screener & Scanner",
            "Portfolio Analysis",
            "Efficient Frontier & Monte Carlo",
            "VAR & VECM Modelling",
            "ARDL Modelling",
            "Pairs Trading Lab",
            "GARCH Modelling",
            "Algorithmic Trading",
            "Moving Averages",
            "Financial Analytics",
        ],
    },
}

ROLE_ALIASES = {
    "student": "Student",
    "retail": "Retail investor",
    "retail_investor": "Retail investor",
    "retail-investor": "Retail investor",
    "bank": "Bank analyst",
    "bank_analyst": "Bank analyst",
    "bank-analyst": "Bank analyst",
    "quant": "Quant analyst",
    "quant_analyst": "Quant analyst",
    "quant-analyst": "Quant analyst",
    "all": "All modules",
    "all_modules": "All modules",
    "all-modules": "All modules",
}

CARD_META = {
    "Bank Screener & Scanner": (
        "🏛️ Bank Screener & Scanner",
        "Compare 5 PSU and 8 Private bank valuations, technical trend regimes, relative strength, and BUY/SELL/HOLD signals.",
        "btn_screener",
    ),
    "Portfolio Analysis": (
        "📈 Portfolio Analysis",
        "Build Long-Only, Long/Short (Short Selling), or Protective Long Put portfolios with portfolio-level VaR and ES.",
        "btn_portfolio",
    ),
    "Efficient Frontier & Monte Carlo": (
        "🎯 Efficient Frontier, VaR/ES & Credit",
        "Simulate Markowitz frontiers, Long/Short & Long Put mixes, Portfolio VaR/ES, and Merton structural Credit Risk.",
        "btn_frontier",
    ),
    "VAR & VECM Modelling": (
        "🔗 VAR & VECM Modelling",
        "Run multivariate VAR, Johansen cointegration, VECM dynamics, IRF/FEVD, and model-driven BUY/SELL/HOLD calls.",
        "btn_var_vecm",
    ),
    "ARDL Modelling": (
        "📐 ARDL Modelling",
        "Estimate Autoregressive Distributed Lag models, Pesaran Bounds Tests, and Error Correction dynamics.",
        "btn_ardl",
    ),
    "Pairs Trading Lab": (
        "⚖️ Pairs Trading Lab",
        "Run Engle-Granger cointegration tests, spread Z-scores, and long/short mean-reversion backtests.",
        "btn_pairs",
    ),
    "GARCH Modelling": (
        "📉 GARCH Modelling",
        "Estimate GARCH, EGARCH, and GJR-GARCH conditional volatility with multi-step forecasts and regime calls.",
        "btn_garch",
    ),
    "Algorithmic Trading": (
        "🤖 Algorithmic Trading",
        "Backtest SMA, EMA, RSI, and MACD strategies with transaction costs, BUY/SELL/HOLD calls, and parameter heatmaps.",
        "btn_algo",
    ),
    "Moving Averages": (
        "📊 Moving Averages",
        "Analyze price trends with interactive candlesticks, SMA overlays, volume bars, and BUY/SELL/HOLD trend signals.",
        "btn_sma",
    ),
    "Financial Analytics": (
        "🔍 Financial Analytics",
        "Compare normalized bank performance, rolling volatility, correlations, beta, seasonality, and risk stances.",
        "btn_analytics",
    ),
}


def _resolve_persona_from_query():
    raw_role = st.query_params.get("role", "")
    if isinstance(raw_role, list):
        raw_role = raw_role[0] if raw_role else ""
    return ROLE_ALIASES.get(str(raw_role).strip().lower())


if "persona" not in st.session_state:
    st.session_state["persona"] = _resolve_persona_from_query() or "All modules"
elif st.session_state["persona"] not in PERSONAS:
    st.session_state["persona"] = "All modules"

current_slug = PERSONAS[st.session_state["persona"]]["slug"]
if st.query_params.get("role") != current_slug:
    st.query_params["role"] = current_slug


def _on_persona_change():
    chosen = st.session_state["persona"]
    st.query_params["role"] = PERSONAS[chosen]["slug"]
    if st.session_state.get("nav_page") not in PERSONAS[chosen]["pages"]:
        st.session_state["nav_page"] = "Home"


def _navigate_to(page_name):
    st.session_state["nav_page"] = page_name


st.sidebar.markdown("## 🏦 Investopedia")
st.sidebar.caption("Closed-Loop Indian Bank Analytics")

selected_persona = st.sidebar.selectbox(
    "Who are you?",
    list(PERSONAS.keys()),
    key="persona",
    on_change=_on_persona_change,
)

allowed_pages = PERSONAS[selected_persona]["pages"]
if st.session_state.get("nav_page") not in allowed_pages:
    st.session_state["nav_page"] = "Home"

st.sidebar.divider()

selected_page = st.sidebar.radio(
    "Navigate",
    allowed_pages,
    key="nav_page",
)

st.sidebar.divider()
with st.sidebar.expander(f"Tracked Banks ({len(PSU_BANKS)} PSU + {len(PRIVATE_BANKS)} Private)", expanded=False):
    st.markdown("**PSU Banks (5)**")
    for bank_name in PSU_BANKS:
        st.markdown(f"- **{bank_name}** (`{BANK_OPTIONS[bank_name]}`)")
    st.markdown("**Private Sector Banks (8)**")
    for bank_name in PRIVATE_BANKS:
        st.markdown(f"- **{bank_name}** (`{BANK_OPTIONS[bank_name]}`)")

st.sidebar.divider()
render_nmims_authors_block(st.sidebar)

# ============================================================
# ########## END CUSTOMIZATION ZONE ##########
# ============================================================


if selected_page == "Home":
    render_closed_loop_dashboard(
        selected_persona,
        PERSONAS[selected_persona],
        allowed_pages,
        _navigate_to,
        CARD_META,
    )
    st.divider()
    c_l, c_mid, c_r = st.columns([1.2, 1.6, 1.2])
    with c_mid:
        render_nmims_authors_block()

else:
    top_col1, top_col2 = st.columns([1, 4])
    with top_col1:
        st.button(
            "← Back to Dashboard",
            key="btn_back_home",
            width="stretch",
            on_click=_navigate_to,
            args=("Home",),
        )
    with top_col2:
        st.caption(
            f"Role: **{selected_persona}**  ·  Current Module: **{selected_page}**  ·  Use the sidebar or Dashboard to complete the investor loop."
        )
    importlib.import_module(f"modules.{PAGES[selected_page]}").render(selected_persona)

render_footer(
    last_updated=get_data_last_updated(),
    bank_count=len(BANK_OPTIONS),
)
