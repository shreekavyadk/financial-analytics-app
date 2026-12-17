from datetime import date, timedelta
import streamlit as st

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
