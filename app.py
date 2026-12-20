import importlib

import streamlit as st

from utils.data import BANK_OPTIONS, get_data_last_updated
from utils.ui import inject_custom_css, render_footer, render_page_header


# ============================================================
# ########## MAKE CHANGES HERE: APPLICATION CONFIGURATION ##########
# ============================================================

st.set_page_config(
    page_title="PSU Bank Analytics | Bank Lens",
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
    "Pairs Trading Lab": "pairs_trading",
    "GARCH Modelling": "garch",
    "ARDL Modelling": "ardl",
    "Algorithmic Trading": "algorithmic_trading",
    "Moving Averages": "moving_averages",
    "Financial Analytics": "analytics",
}  # module names, imported only when the page is opened (keeps start-up fast and memory low)

PERSONAS = {
    "Student": {
        "slug": "student",
        "badge": "Student Learning Mode",
        "home_title": "Bank Lens | Student Learning Workspace",
        "home_subtitle": "Built for finance students learning how returns, portfolios, volatility models, and moving averages work in practice.",
        "pages": [
            "Home",
            "Financial Analytics",
            "Portfolio Analysis",
            "Efficient Frontier & Monte Carlo",
            "GARCH Modelling",
            "ARDL Modelling",
            "Moving Averages",
        ],
    },
    "Retail investor": {
        "slug": "retail",
        "badge": "Retail Investor Mode",
        "home_title": "Bank Lens | Retail Investor Desk",
        "home_subtitle": "Designed for individual investors seeking plain-English valuation, trend, and risk verdicts before diving into numbers.",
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
        "home_title": "Bank Lens | PSU Bank Analyst Workbench",
        "home_subtitle": "Tailored for banking and equity analysts reviewing valuation multiples, risk metrics, and volatility regimes.",
        "pages": [
            "Home",
            "Bank Screener & Scanner",
            "Financial Analytics",
            "GARCH Modelling",
        ],
    },
    "Quant analyst": {
        "slug": "quant",
        "badge": "Quant Research Mode",
        "home_title": "Bank Lens | Quantitative Research Lab",
        "home_subtitle": "Built for quantitative researchers testing systematic strategies, cointegration pairs, GARCH models, and risk-adjusted metrics.",
        "pages": [
            "Home",
            "Algorithmic Trading",
            "Pairs Trading Lab",
            "GARCH Modelling",
            "Efficient Frontier & Monte Carlo",
            "Moving Averages",
        ],
    },
    "All modules": {
        "slug": "all",
        "badge": "Full Suite Access",
        "home_title": "Bank Lens | Indian PSU Bank Analytics",
        "home_subtitle": "Open-access workspace showing every analytical module, screener, and quantitative lab across tracked PSU banks.",
        "pages": [
            "Home",
            "Bank Screener & Scanner",
            "Portfolio Analysis",
            "Efficient Frontier & Monte Carlo",
            "Pairs Trading Lab",
            "GARCH Modelling",
            "ARDL Modelling",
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
        "Compare P/B, P/E, ROE, dividend yield, technical trend regimes, and Nifty Bank relative strength.",
        "btn_screener",
    ),
    "Portfolio Analysis": (
        "📈 Portfolio Analysis",
        "Build equal, risk-parity, custom-weighted, or optimized portfolios with drawdown and benchmark tracking.",
        "btn_portfolio",
    ),
    "Efficient Frontier & Monte Carlo": (
        "🎯 Efficient Frontier & Monte Carlo",
        "Simulate thousands of Markowitz portfolios, Monte Carlo price cones, and VaR / Expected Shortfall (CVaR).",
        "btn_frontier",
    ),
    "Pairs Trading Lab": (
        "⚖️ Pairs Trading Lab",
        "Run Engle-Granger cointegration tests, spread Z-scores, and mean-reversion backtests across bank pairs.",
        "btn_pairs",
    ),
    "GARCH Modelling": (
        "📉 GARCH Modelling",
        "Estimate GARCH, EGARCH, and GJR-GARCH conditional volatility with multi-step volatility forecasts.",
        "btn_garch",
    ),
    "ARDL Modelling": (
        "📐 ARDL Modelling",
        "Estimate Autoregressive Distributed Lag models, Pesaran Bounds Tests, and Error Correction dynamics.",
        "btn_ardl",
    ),
    "Algorithmic Trading": (
        "🤖 Algorithmic Trading",
        "Backtest SMA, EMA, RSI, and MACD strategies with transaction costs, trade logs, and parameter heatmaps.",
        "btn_algo",
    ),
    "Moving Averages": (
        "📊 Moving Averages",
        "Analyze price trends with interactive candlesticks, SMA overlays, volume bars, and custom date ranges.",
        "btn_sma",
    ),
    "Financial Analytics": (
        "🔍 Financial Analytics",
        "Compare normalized bank performance, rolling volatility, correlations, beta, and calendar seasonality.",
        "btn_analytics",
    ),
}


def _resolve_persona_from_query():
    raw_role = st.query_params.get("role", "")
    if isinstance(raw_role, list):
        raw_role = raw_role[0] if raw_role else ""
    return ROLE_ALIASES.get(str(raw_role).strip().lower())


if "persona" not in st.session_state:
    st.session_state["persona"] = _resolve_persona_from_query() or "Student"
elif st.session_state["persona"] not in PERSONAS:
    st.session_state["persona"] = "Student"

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


st.sidebar.markdown("## 🏦 Bank Lens")
st.sidebar.caption("Indian PSU Bank Analytics Suite")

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
st.sidebar.markdown("**Tracked Banks (NSE)**")
for bank_name, ticker in BANK_OPTIONS.items():
    st.sidebar.markdown(f"- **{bank_name}** (`{ticker}`)")

# ============================================================
# ########## END CUSTOMIZATION ZONE ##########
# ============================================================


if selected_page == "Home":
    persona_cfg = PERSONAS[selected_persona]
    render_page_header(
        persona_cfg["home_title"],
        persona_cfg["home_subtitle"],
        badge=persona_cfg["badge"],
    )

    pills_html = "".join(
        f'<span class="fina-pill">🏛️ <strong>{name}</strong> &middot; {ticker}</span>'
        for name, ticker in BANK_OPTIONS.items()
    )
    st.markdown(pills_html, unsafe_allow_html=True)
    st.write("")

    st.subheader("Your Workspace Modules")

    module_pages = [p for p in allowed_pages if p != "Home"]
    cards = [CARD_META[p] + (p,) for p in module_pages if p in CARD_META]

    for row_start in range(0, len(cards), 3):
        cols = st.columns(3)
        for col, (title, desc, btn_key, target) in zip(cols, cards[row_start : row_start + 3]):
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
        st.caption(
            f"Role: **{selected_persona}**  ·  Current Module: **{selected_page}**  ·  Use the sidebar or Home to switch modules."
        )
    importlib.import_module(f"modules.{PAGES[selected_page]}").render(selected_persona)

render_footer(
    last_updated=get_data_last_updated(),
    bank_count=len(BANK_OPTIONS),
)
