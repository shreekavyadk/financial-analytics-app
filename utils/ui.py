import base64
from datetime import date, timedelta
from html import escape
from pathlib import Path
import pandas as pd
import streamlit as st

from utils.data import BANK_OPTIONS, PRIVATE_BANKS, PSU_BANKS

AUTHORS = [
    "Ashika Sharma",
    "Nitika Jindal",
    "Niyati Bagherwal",
    "Shree Kavya D K",
    "Shriya Gowlikar",
    "Vamsi Krishna M",
]

NMIMS_LOGO_PATH = Path(__file__).resolve().parent.parent / "assets" / "nmims_logo.png"

COLOR_PALETTE = [
    "#38BDF8",  # Sky
    "#34D399",  # Emerald
    "#FBBF24",  # Amber
    "#F472B6",  # Pink
    "#A78BFA",  # Violet
    "#FB7185",  # Rose
]


def inject_custom_css():
    """Inject global CSS styling for cards, KPI metrics, headers, and sidebar."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
        }
        .fina-hero {
            background: linear-gradient(135deg, rgba(56, 189, 248, 0.14), rgba(16, 185, 129, 0.08));
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 16px;
            padding: 1.35rem 1.6rem;
            margin-bottom: 1.25rem;
        }
        .fina-badge {
            display: inline-block;
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: #38BDF8;
            background: rgba(56, 189, 248, 0.14);
            border: 1px solid rgba(56, 189, 248, 0.3);
            border-radius: 999px;
            padding: 0.2rem 0.65rem;
            margin-bottom: 0.55rem;
        }
        .fina-hero h1 {
            margin: 0;
            font-size: 1.9rem;
            font-weight: 700;
            color: #F8FAFC;
        }
        .fina-hero p {
            margin: 0.35rem 0 0 0;
            color: #CBD5E1;
            font-size: 0.98rem;
        }
        .fina-card {
            background: rgba(17, 24, 39, 0.85);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 14px;
            padding: 1.15rem 1.2rem;
            height: 100%;
            margin-bottom: 0.65rem;
        }
        .fina-card h3 {
            margin: 0 0 0.4rem 0;
            font-size: 1.1rem;
            color: #F8FAFC;
        }
        .fina-card p {
            margin: 0;
            font-size: 0.9rem;
            color: #94A3B8;
            line-height: 1.45;
        }
        .fina-pill {
            display: inline-block;
            background: rgba(30, 41, 59, 0.95);
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 10px;
            padding: 0.45rem 0.85rem;
            font-size: 0.84rem;
            color: #E2E8F0;
            margin: 0.2rem 0.35rem 0.2rem 0;
        }
        div[data-testid="stMetric"] {
            background: rgba(17, 24, 39, 0.78);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 12px;
            padding: 0.85rem 1rem;
        }
        div[data-testid="stMetricLabel"] {
            color: #94A3B8;
            font-size: 0.82rem;
        }
        .fina-student-box {
            background: rgba(56, 189, 248, 0.08);
            border: 1px solid rgba(56, 189, 248, 0.25);
            border-left: 4px solid #38BDF8;
            border-radius: 10px;
            padding: 0.85rem 1.05rem;
            margin: 0.45rem 0 1rem 0;
        }
        .fina-student-box .fina-box-title {
            font-size: 0.88rem;
            font-weight: 700;
            color: #7DD3FC;
            margin-bottom: 0.25rem;
        }
        .fina-student-box p {
            margin: 0;
            font-size: 0.89rem;
            color: #E2E8F0;
            line-height: 1.5;
        }
        .fina-verdict-box {
            background: rgba(16, 185, 129, 0.08);
            border: 1px solid rgba(52, 211, 153, 0.28);
            border-radius: 14px;
            padding: 1rem 1.2rem;
            margin: 0.6rem 0 1.1rem 0;
        }
        .fina-verdict-title {
            font-size: 0.82rem;
            font-weight: 700;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            color: #34D399;
            margin-bottom: 0.55rem;
        }
        .fina-verdict-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.75rem;
        }
        .fina-verdict-item {
            background: rgba(15, 23, 42, 0.55);
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 10px;
            padding: 0.65rem 0.8rem;
        }
        .fina-verdict-label {
            font-size: 0.75rem;
            color: #94A3B8;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }
        .fina-verdict-value {
            font-size: 0.94rem;
            font-weight: 600;
            color: #F8FAFC;
            margin-top: 0.2rem;
        }
        .fina-verdict-summary {
            margin: 0.65rem 0 0 0;
            font-size: 0.9rem;
            color: #CBD5E1;
        }
        .fina-footer {
            color: #94A3B8;
            font-size: 0.8rem;
            line-height: 1.5;
        }
        .fina-action-banner {
            border-radius: 12px;
            padding: 0.75rem 1rem;
            margin: 0.5rem 0 0.9rem 0;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.75rem;
            flex-wrap: wrap;
        }
        .fina-action-buy {
            background: rgba(16, 185, 129, 0.14);
            border: 1px solid rgba(52, 211, 153, 0.4);
            color: #6EE7B7;
        }
        .fina-action-sell {
            background: rgba(244, 63, 94, 0.14);
            border: 1px solid rgba(251, 113, 133, 0.4);
            color: #FDA4AF;
        }
        .fina-action-hold {
            background: rgba(245, 158, 11, 0.14);
            border: 1px solid rgba(251, 191, 36, 0.4);
            color: #FDE68A;
        }
        .fina-credits-box {
            background: rgba(17, 24, 39, 0.78);
            border: 1px solid rgba(148, 163, 184, 0.2);
            border-radius: 12px;
            padding: 0.75rem 0.85rem;
            margin-top: 0.4rem;
        }
        .fina-logo-wrap {
            background: #FFFFFF;
            border-radius: 8px;
            padding: 0.45rem 0.65rem;
            margin-bottom: 0.55rem;
            text-align: center;
        }
        .fina-authors-title {
            font-size: 0.74rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #38BDF8;
            font-weight: 700;
            margin-bottom: 0.3rem;
        }
        .fina-authors-list {
            font-size: 0.8rem;
            color: #E2E8F0;
            line-height: 1.45;
            margin: 0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title, subtitle, badge="Indian PSU Banks"):
    """Render a consistent styled hero banner at the top of a page."""
    badge_html = f'<div class="fina-badge">{badge}</div>' if badge else ""
    st.markdown(
        f"""
        <div class="fina-hero">
            {badge_html}
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_plotly_figure(
    fig,
    title=None,
    xaxis_title=None,
    yaxis_title=None,
    height=460,
):
    """Apply consistent dark fintech styling to any Plotly figure."""
    layout_kwargs = dict(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 23, 42, 0.45)",
        colorway=COLOR_PALETTE,
        height=height,
        hovermode="x unified",
        margin=dict(l=20, r=20, t=55 if title else 25, b=20),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            bgcolor="rgba(0,0,0,0)",
        ),
        xaxis=dict(
            showgrid=True,
            gridcolor="rgba(148, 163, 184, 0.12)",
            zeroline=False,
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor="rgba(148, 163, 184, 0.12)",
            zeroline=False,
        ),
    )
    if title:
        layout_kwargs["title"] = dict(text=title, font=dict(size=16, color="#F8FAFC"))
    if xaxis_title:
        layout_kwargs["xaxis_title"] = xaxis_title
    if yaxis_title:
        layout_kwargs["yaxis_title"] = yaxis_title

    fig.update_layout(**layout_kwargs)
    return fig


def render_period_controls(
    key_prefix,
    periods=None,
    default_period="1y",
    include_interval=False,
):
    """Render shared preset-period or custom date-range controls."""
    periods = periods or ["6mo", "1y", "2y", "5y"]
    default_index = periods.index(default_period) if default_period in periods else 0

    mode_col, ctrl_col = st.columns([1, 2])
    with mode_col:
        date_mode = st.radio(
            "Date Range Mode",
            ["Preset", "Custom"],
            horizontal=True,
            key=f"{key_prefix}_date_mode",
        )

    period = default_period
    start_date = None
    end_date = None
    interval = "1d"

    with ctrl_col:
        if date_mode == "Preset":
            if include_interval:
                c1, c2 = st.columns(2)
                with c1:
                    period = st.selectbox(
                        "Historical Period",
                        periods,
                        index=default_index,
                        key=f"{key_prefix}_period",
                    )
                with c2:
                    interval = st.selectbox(
                        "Data Interval",
                        ["1d", "1wk", "1mo"],
                        index=0,
                        key=f"{key_prefix}_interval",
                    )
            else:
                period = st.selectbox(
                    "Historical Period",
                    periods,
                    index=default_index,
                    key=f"{key_prefix}_period",
                )
        else:
            today = date.today()
            default_start = today - timedelta(days=365)
            cols = st.columns(3 if include_interval else 2)
            with cols[0]:
                start_date = st.date_input(
                    "Start Date",
                    value=default_start,
                    max_value=today - timedelta(days=1),
                    key=f"{key_prefix}_start",
                )
            with cols[1]:
                end_date = st.date_input(
                    "End Date",
                    value=today,
                    min_value=start_date,
                    max_value=today,
                    key=f"{key_prefix}_end",
                )
            if include_interval:
                with cols[2]:
                    interval = st.selectbox(
                        "Data Interval",
                        ["1d", "1wk", "1mo"],
                        index=0,
                        key=f"{key_prefix}_interval",
                    )

    return period, start_date, end_date, interval


def render_download_button(df, filename, label="Download CSV", key=None):
    """Render a CSV download button for any DataFrame."""
    csv_bytes = df.to_csv().encode("utf-8")
    st.download_button(
        label=label,
        data=csv_bytes,
        file_name=filename,
        mime="text/csv",
        key=key,
    )


def render_student_box(persona, text, title="What does this mean?"):
    """Render an educational explanation box beneath a chart or result for Students."""
    if persona != "Student":
        return
    st.markdown(
        f"""
        <div class="fina-student-box">
            <div class="fina-box-title">💡 {escape(title)}</div>
            <p>{escape(text)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_retail_verdict(persona, valuation, trend, risk, summary=None):
    """Render a plain-English verdict card first for Retail investors."""
    if persona != "Retail investor":
        return
    summary_html = f'<p class="fina-verdict-summary">{escape(summary)}</p>' if summary else ""
    st.markdown(
        f"""
        <div class="fina-verdict-box">
            <div class="fina-verdict-title">Plain-English Verdict</div>
            <div class="fina-verdict-grid">
                <div class="fina-verdict-item">
                    <div class="fina-verdict-label">Valuation</div>
                    <div class="fina-verdict-value">{escape(valuation)}</div>
                </div>
                <div class="fina-verdict-item">
                    <div class="fina-verdict-label">Trend</div>
                    <div class="fina-verdict-value">{escape(trend)}</div>
                </div>
                <div class="fina-verdict-item">
                    <div class="fina-verdict-label">Risk Level</div>
                    <div class="fina-verdict-value">{escape(risk)}</div>
                </div>
            </div>
            {summary_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_quant_params(persona, params, title="Active Model & Backtest Parameters"):
    """Render an explicit parameter summary table for Quant analysts."""
    if persona != "Quant analyst" or not params:
        return
    st.caption(title)
    param_df = pd.DataFrame(
        [{"Parameter": str(k), "Value": str(v)} for k, v in params.items()]
    ).set_index("Parameter").T
    st.dataframe(param_df, width="stretch")


def render_quant_extra_metrics(persona, metrics, extra_items=None):
    """Render Quant risk-adjusted metrics (Sharpe, Sortino, Max Drawdown, Win Rate)."""
    if persona != "Quant analyst":
        return
    items = [
        ("Sharpe Ratio", f"{metrics.get('sharpe_ratio', 0.0):.2f}"),
        ("Sortino Ratio", f"{metrics.get('sortino_ratio', 0.0):.2f}"),
        ("Max Drawdown", f"{metrics.get('max_drawdown', 0.0):.2f}%"),
        ("Win Rate (Daily)", f"{metrics.get('win_rate', 0.0):.1f}%"),
    ]
    if extra_items:
        items.extend(extra_items)
    cols = st.columns(len(items))
    for col_ui, (label, val) in zip(cols, items):
        col_ui.metric(label, val)


def render_action_banner(action, rationale=None, label="Investor Strategy Signal"):
    """Render an explicit BUY / SELL / HOLD investor action banner."""
    upper = str(action).upper()
    if "BUY" in upper or "LONG" in upper:
        cls = "fina-action-buy"
    elif "SELL" in upper or "SHORT" in upper or "REDUCE" in upper:
        cls = "fina-action-sell"
    else:
        cls = "fina-action-hold"
    reason_html = f"<span>{escape(rationale)}</span>" if rationale else ""
    st.markdown(
        f'<div class="fina-action-banner {cls}">'
        f"<strong>{escape(label)}: {escape(str(action))}</strong>"
        f"{reason_html}"
        f"</div>",
        unsafe_allow_html=True,
    )


def render_risk_gate_banner(gate_status, breach_reasons=None, extra_note=None):
    """Render an explicit Market & Credit Risk Gate status banner (PASS vs BREACH)."""
    if gate_status == "PASS":
        cls = "fina-action-buy"
        title = "RISK GATE: PASS — Within Daily VaR & Credit PD Limits"
        body = extra_note or "Portfolio clears market & credit thresholds and is ready for execution."
    else:
        cls = "fina-action-sell"
        title = "RISK GATE: BREACH — Action Required Before Execution"
        reasons = "; ".join(breach_reasons or [])
        body = f"{reasons}. {extra_note or 'Consider Protective Long Put hedging or lower-risk weights.'}"
    st.markdown(
        f'<div class="fina-action-banner {cls}">'
        f"<strong>{escape(title)}</strong>"
        f"<span>{escape(body)}</span>"
        f"</div>",
        unsafe_allow_html=True,
    )


def render_bank_universe_selector(key_prefix, default_preset="Active Loop Universe", min_banks=1, sync_loop=True):
    """Render PSU / Private / All / Active Loop bank combination controls, synced across investor_loop."""
    presets = [
        "Active Loop Universe",
        "All 13 Banks",
        "5 PSU Banks",
        "8 Private Banks",
        "Balanced (2 PSU + 2 Private)",
        "Custom",
    ]
    preset_idx = presets.index(default_preset) if default_preset in presets else 0
    all_names = list(BANK_OPTIONS.keys())
    balanced_default = PSU_BANKS[:2] + PRIVATE_BANKS[:2]
    loop_state = st.session_state.get("investor_loop", {})
    loop_saved = [b for b in loop_state.get("selected_banks", balanced_default) if b in all_names]
    if len(loop_saved) < min_banks:
        loop_saved = balanced_default

    p_col, m_col = st.columns([1.2, 2.3])
    with p_col:
        preset = st.selectbox(
            "Bank Combination",
            presets,
            index=preset_idx,
            key=f"{key_prefix}_preset",
        )

    if preset == "Active Loop Universe":
        preset_list = loop_saved
    elif preset == "All 13 Banks":
        preset_list = all_names
    elif preset == "5 PSU Banks":
        preset_list = list(PSU_BANKS)
    elif preset == "8 Private Banks":
        preset_list = list(PRIVATE_BANKS)
    elif preset == "Balanced (2 PSU + 2 Private)":
        preset_list = balanced_default
    else:
        saved = [b for b in st.session_state.get("loop_banks", loop_saved) if b in all_names]
        preset_list = saved if len(saved) >= min_banks else all_names[: max(min_banks, 4)]

    # Dynamic key per universe signature when Active Loop Universe is active so downstream pages reflect upstream updates
    ms_key = (
        f"{key_prefix}_banks_active_{len(loop_saved)}_{hash(tuple(loop_saved)) & 0xFFFF}"
        if preset == "Active Loop Universe"
        else (f"{key_prefix}_custom_banks" if preset == "Custom" else f"{key_prefix}_banks_{preset}")
    )

    with m_col:
        selected = st.multiselect(
            "Selected Banks (PSU & Private)",
            options=all_names,
            default=preset_list,
            key=ms_key,
        )

    if selected and sync_loop:
        st.session_state["loop_banks"] = selected
        if "investor_loop" in st.session_state:
            st.session_state["investor_loop"]["selected_banks"] = list(selected)
    return selected


def render_nmims_authors_block(container=None):
    """Render the NMIMS logo directly above the app Authors list."""
    target = container if container is not None else st
    logo_html = ""
    if NMIMS_LOGO_PATH.exists():
        b64 = base64.b64encode(NMIMS_LOGO_PATH.read_bytes()).decode("ascii")
        logo_html = (
            '<div class="fina-logo-wrap">'
            f'<img src="data:image/png;base64,{b64}" alt="NMIMS Logo" '
            'style="max-width:100%; height:auto; max-height:72px;" />'
            "</div>"
        )
    authors_lines = "<br>".join(escape(a) for a in AUTHORS)
    target.markdown(
        f"""
        <div class="fina-credits-box">
            {logo_html}
            <div class="fina-authors-title">Authors</div>
            <p class="fina-authors-list">{authors_lines}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_footer(last_updated, bank_count, extra_source=None):
    """Render a consistent short footer on every page."""
    source_text = "Yahoo Finance (yfinance) & NSE EOD snapshots"
    if extra_source:
        source_text = f"{source_text}; {extra_source}"
    coverage_note = (
        f"Covers {bank_count} banks ({len(PSU_BANKS)} PSU, {len(PRIVATE_BANKS)} Private), so rankings are indicative."
        if bank_count == len(BANK_OPTIONS)
        else f"Covers {bank_count} banks, so rankings are indicative."
    )
    st.divider()
    st.markdown(
        f'<div class="fina-footer">'
        f"Data source: {escape(source_text)} &middot; "
        f"Last updated: {escape(str(last_updated))} &middot; "
        f"For learning only, not investment advice &middot; "
        f"{escape(coverage_note)}"
        f"</div>",
        unsafe_allow_html=True,
    )
