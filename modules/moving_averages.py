import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from utils.data import BANK_OPTIONS, get_bank_fundamentals, get_stock_data
from utils.metrics import DEFAULT_RISK_FREE_RATE, TRADING_DAYS_PER_YEAR, compute_bank_signal, compute_performance_metrics
from utils.ui import (
    COLOR_PALETTE,
    render_action_banner,
    render_download_button,
    render_page_header,
    render_period_controls,
    render_quant_extra_metrics,
    render_quant_params,
    render_retail_verdict,
    render_student_box,
    style_plotly_figure,
)


def render(persona="All modules"):
    render_page_header(
        "Moving Average Analysis",
        "Inspect candlestick price action, volume, and Simple Moving Average trends.",
    )

    # ============================================================
    # ########## MAKE CHANGES HERE: STOCK SELECTION ##########
    # ============================================================

    col1, col2 = st.columns([2, 1])
    with col1:
        selected_stock = st.selectbox(
            "Select Bank",
            list(BANK_OPTIONS.keys()),
        )
    with col2:
        chart_type = st.radio(
            "Chart Style",
            ["Candlestick", "Line"],
            horizontal=True,
        )

    ticker = BANK_OPTIONS[selected_stock]

    # ============================================================
    # ########## END CUSTOMIZATION ZONE ##########
    # ============================================================

    period, start_date, end_date, interval = render_period_controls(
        "ma",
        default_period="1y",
        include_interval=True,
    )

    try:
        with st.spinner("Fetching market data..."):
            df = get_stock_data(
                ticker,
                period=period,
                interval=interval,
                start=start_date,
                end=end_date,
            )

        if df.empty:
            st.error("No market data found for the selected range.")
            return

    except Exception as e:
        st.error(f"Unable to fetch data: {e}")
        return

    # ============================================================
    # ########## MAKE CHANGES HERE: SMA PARAMETERS ##########
    # ============================================================

    p_col1, p_col2, p_col3 = st.columns([2, 1, 1])
    with p_col1:
        available_smas = [7, 14, 21, 50, 100, 200]
        selected_smas = st.multiselect(
            "Select SMA Periods",
            options=available_smas,
            default=[7, 21, 50],
        )
    with p_col2:
        custom_sma = st.number_input(
            "Custom SMA Period",
            min_value=2,
            max_value=500,
            value=30,
            step=1,
        )
    with p_col3:
        st.write("")
        st.write("")
        add_custom = st.checkbox("Include Custom SMA", value=False)

    if add_custom:
        selected_smas = selected_smas + [int(custom_sma)]

    selected_smas = sorted(set(selected_smas))

    # ============================================================
    # ########## END CUSTOMIZATION ZONE ##########
    # ============================================================

    for sma in selected_smas:
        df[f"SMA_{sma}"] = df["Close"].rolling(window=sma).mean()

    latest_close = float(df["Close"].iloc[-1])
    prev_close = float(df["Close"].iloc[-2]) if len(df) > 1 else latest_close
    daily_change_pct = ((latest_close / prev_close) - 1.0) * 100.0 if prev_close else 0.0
    returns = df["Close"].pct_change().dropna()
    perf = compute_performance_metrics(returns)

    above_count = sum(
        1 for s in selected_smas if pd.notna(df[f"SMA_{s}"].iloc[-1]) and latest_close >= df[f"SMA_{s}"].iloc[-1]
    )
    valid_smas = sum(1 for s in selected_smas if pd.notna(df[f"SMA_{s}"].iloc[-1]))
    sig = compute_bank_signal(df["Close"])
    if valid_smas > 0:
        if above_count == valid_smas:
            ma_action = "BUY"
            ma_reason = f"Price ₹{latest_close:,.2f} is above all {valid_smas} selected SMAs ({sig['reason']})"
        elif above_count == 0:
            ma_action = "SELL"
            ma_reason = f"Price ₹{latest_close:,.2f} is below all {valid_smas} selected SMAs ({sig['reason']})"
        else:
            ma_action = "HOLD"
            ma_reason = f"Price is above {above_count}/{valid_smas} SMAs — wait for clear breakout"
    else:
        ma_action = sig["action"]
        ma_reason = sig["reason"]

    render_action_banner(ma_action, rationale=ma_reason, label=f"{selected_stock} Trend Action")

    if persona == "Quant analyst":
        render_quant_params(
            persona,
            {
                "Bank / Ticker": f"{selected_stock} ({ticker})",
                "Period / Interval": f"{start_date} to {end_date} ({interval})" if start_date else f"{period} ({interval})",
                "SMA Windows": ", ".join(str(s) for s in selected_smas) if selected_smas else "None",
                "Risk-Free Rate": f"{DEFAULT_RISK_FREE_RATE * 100:.2f}%",
                "Observations": len(df),
            },
        )
        render_quant_extra_metrics(persona, perf)

    if persona == "Retail investor":
        above_count = sum(
            1 for s in selected_smas if pd.notna(df[f"SMA_{s}"].iloc[-1]) and latest_close >= df[f"SMA_{s}"].iloc[-1]
        )
        valid_smas = sum(1 for s in selected_smas if pd.notna(df[f"SMA_{s}"].iloc[-1]))
        if valid_smas == 0:
            trend_verdict = "Neutral (insufficient SMA history)"
        elif above_count == valid_smas:
            trend_verdict = f"Bullish (above all {valid_smas} SMAs)"
        elif above_count == 0:
            trend_verdict = f"Bearish (below all {valid_smas} SMAs)"
        else:
            trend_verdict = f"Mixed ({above_count}/{valid_smas} SMAs bullish)"

        ann_vol = perf["annual_volatility"]
        risk_verdict = (
            f"Low ({ann_vol:.1f}% vol)"
            if ann_vol < 22
            else (f"Moderate ({ann_vol:.1f}% vol)" if ann_vol < 35 else f"High ({ann_vol:.1f}% vol)")
        )

        val_verdict = "Check Bank Screener"
        try:
            fdf = get_bank_fundamentals()
            row = fdf[fdf["Bank"] == selected_stock]
            if not row.empty:
                pb = row["Price / Book"].iloc[0]
                pe = row["Trailing P/E"].iloc[0]
                if pd.notna(pb) and pd.notna(pe):
                    val_verdict = f"P/B {pb:.2f}x | P/E {pe:.1f}x"
        except Exception:
            pass

        render_retail_verdict(
            persona,
            valuation=val_verdict,
            trend=trend_verdict,
            risk=risk_verdict,
            summary=f"{selected_stock} closed at ₹{latest_close:,.2f} ({daily_change_pct:+.2f}% 1D). Expand Advanced below for SMA levels and raw historical data.",
        )

    kpi_cols = st.columns(4)
    kpi_cols[0].metric(
        "Latest Closing Price",
        f"₹{latest_close:,.2f}",
        f"{daily_change_pct:+.2f}%",
    )
    kpi_cols[1].metric("Period High", f"₹{df['High'].max():,.2f}")
    kpi_cols[2].metric("Period Low", f"₹{df['Low'].min():,.2f}")
    kpi_cols[3].metric("Avg. Volume", f"{df['Volume'].mean():,.0f}")

    # ============================================================
    # ########## MAKE CHANGES HERE: CHART CONFIGURATION ##########
    # ============================================================

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        row_heights=[0.76, 0.24],
    )

    if chart_type == "Candlestick":
        fig.add_trace(
            go.Candlestick(
                x=df.index,
                open=df["Open"],
                high=df["High"],
                low=df["Low"],
                close=df["Close"],
                name="Price",
                increasing_line_color="#34D399",
                decreasing_line_color="#FB7185",
            ),
            row=1,
            col=1,
        )
    else:
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["Close"],
                name="Closing Price",
                line=dict(color=COLOR_PALETTE[0], width=2.2),
            ),
            row=1,
            col=1,
        )

    for idx, sma in enumerate(selected_smas):
        color = COLOR_PALETTE[(idx + 1) % len(COLOR_PALETTE)]
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df[f"SMA_{sma}"],
                name=f"SMA {sma}",
                line=dict(color=color, width=1.6),
            ),
            row=1,
            col=1,
        )

    vol_colors = np.where(df["Close"] >= df["Open"], "rgba(52, 211, 153, 0.5)", "rgba(251, 113, 133, 0.5)")
    fig.add_trace(
        go.Bar(
            x=df.index,
            y=df["Volume"],
            name="Volume",
            marker_color=vol_colors,
            showlegend=False,
        ),
        row=2,
        col=1,
    )

    style_plotly_figure(
        fig,
        title=f"{selected_stock} ({ticker}) — Price & Moving Averages",
        height=600,
    )
    fig.update_layout(xaxis_rangeslider_visible=False)
    fig.update_yaxes(title_text="Price (₹)", row=1, col=1)
    fig.update_yaxes(title_text="Volume", row=2, col=1)

    st.plotly_chart(fig, width="stretch")
    render_student_box(
        persona,
        "A Simple Moving Average (SMA) smooths daily price noise by averaging the last N closing prices. "
        "When price trades above an SMA—or a shorter SMA crosses above a longer SMA—it signals upward trend momentum; volume bars below show trading conviction.",
    )

    # ============================================================
    # ########## END CUSTOMIZATION ZONE ##########
    # ============================================================

    sma_rows = []
    for sma in selected_smas:
        val = df[f"SMA_{sma}"].iloc[-1]
        if pd.isna(val):
            sma_rows.append(
                {
                    "Indicator": f"SMA {sma}",
                    "Value (₹)": "Insufficient data",
                    "Distance vs Close (%)": "N/A",
                    "Signal": "N/A",
                }
            )
        else:
            dist_pct = ((latest_close / val) - 1.0) * 100.0
            sma_rows.append(
                {
                    "Indicator": f"SMA {sma}",
                    "Value (₹)": round(float(val), 2),
                    "Distance vs Close (%)": round(float(dist_pct), 2),
                    "Signal": "Above SMA" if latest_close >= val else "Below SMA",
                }
            )

    if persona == "Retail investor":
        with st.expander("Advanced: SMA Snapshot & Historical Data", expanded=False):
            if sma_rows:
                st.subheader("Latest SMA Snapshot")
                st.dataframe(pd.DataFrame(sma_rows).set_index("Indicator"), width="stretch")
            st.dataframe(df.tail(30).round(2), width="stretch")
            render_download_button(
                df,
                f"{ticker}_moving_averages.csv",
                label="Download Price & SMA CSV",
                key="dl_ma",
            )
        return

    if selected_smas:
        st.subheader("Latest SMA Snapshot")
        st.dataframe(pd.DataFrame(sma_rows).set_index("Indicator"), width="stretch")
        render_student_box(
            persona,
            "Distance vs Close (%) tells you how stretched the stock is above or below each moving average. Large positive gaps can indicate strong momentum—or short-term overextension.",
        )

    with st.expander("View & Export Historical Data"):
        st.dataframe(df.tail(30).round(2), width="stretch")
        render_download_button(
            df,
            f"{ticker}_moving_averages.csv",
            label="Download Price & SMA CSV",
            key="dl_ma",
        )
