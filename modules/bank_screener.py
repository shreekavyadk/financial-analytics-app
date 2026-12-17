import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.data import (
    BANK_OPTIONS,
    BENCHMARK_OPTIONS,
    get_bank_fundamentals,
    get_stock_data,
)
from utils.metrics import compute_atr, compute_rsi
from utils.ui import (
    render_download_button,
    render_page_header,
    style_plotly_figure,
)


def _classify_regime(close_px, sma50, sma200):
    if pd.isna(sma50) or pd.isna(sma200):
        return "Insufficient History"
    if close_px > sma50 and sma50 > sma200:
        return "Strong Uptrend"
    if close_px < sma50 and sma50 < sma200:
        return "Downtrend"
    return "Transitional"


def render():
    render_page_header(
        "Bank Screener & Technical Scanner",
        "Compare PSU bank valuations (P/B, P/E, ROE) alongside live technical regimes and Nifty Bank relative strength.",
    )

    tab_fund, tab_tech, tab_export = st.tabs(
        ["Valuation & Fundamentals", "Technical Regime & Relative Strength", "Export"]
    )

    fund_df = pd.DataFrame()
    tech_df = pd.DataFrame()

    with tab_fund:
        try:
            with st.spinner("Loading bank fundamentals..."):
                fund_df = get_bank_fundamentals()

            if fund_df.empty:
                st.warning("Unable to load bank fundamental data.")
            else:
                kpi_cols = st.columns(len(fund_df))
                for col_ui, (_, row) in zip(kpi_cols, fund_df.iterrows()):
                    pb_str = f"P/B {row['Price / Book']:.2f}x" if pd.notna(row["Price / Book"]) else "P/B N/A"
                    roe_str = f"ROE {row['ROE (%)']:.1f}%" if pd.notna(row["ROE (%)"]) else "ROE N/A"
                    px_str = f"₹{row['Price (₹)']:,.2f}" if pd.notna(row["Price (₹)"]) else "N/A"
                    col_ui.metric(row["Bank"], px_str, f"{pb_str} | {roe_str}")

                st.dataframe(fund_df.set_index("Bank"), width="stretch")

                chart_df = fund_df.dropna(subset=["Price / Book", "ROE (%)", "Market Cap (₹ Cr)"])
                if not chart_df.empty:
                    fig_val = px.scatter(
                        chart_df,
                        x="ROE (%)",
                        y="Price / Book",
                        size="Market Cap (₹ Cr)",
                        color="Bank",
                        text="Bank",
                        hover_data=["Trailing P/E", "Div. Yield (%)", "From 52W High (%)"],
                    )
                    fig_val.update_traces(textposition="top center")
                    style_plotly_figure(
                        fig_val,
                        title="Bank Valuation Matrix: Price / Book vs. ROE (%) (Bubble = Market Cap)",
                        xaxis_title="Return on Equity (%)",
                        yaxis_title="Price / Book (x)",
                        height=440,
                    )
                    fig_val.update_layout(hovermode="closest")
                    st.plotly_chart(fig_val, width="stretch")

        except Exception as e:
            st.error(f"Unable to fetch fundamentals: {e}")

    with tab_tech:
        try:
            with st.spinner("Scanning technical indicators across all 4 banks..."):
                bench_df = get_stock_data(BENCHMARK_OPTIONS["Nifty Bank"], period="1y", interval="1d")
                rs_series = {}
                tech_rows = []

                for bank_name, ticker in BANK_OPTIONS.items():
                    df = get_stock_data(ticker, period="1y", interval="1d")
                    close = df["Close"]
                    latest = float(close.iloc[-1])
                    prev = float(close.iloc[-2]) if len(close) > 1 else latest
                    day_chg = ((latest / prev) - 1.0) * 100.0 if prev else 0.0

                    rsi_14 = float(compute_rsi(close, 14).iloc[-1])
                    sma_50 = close.rolling(50).mean().iloc[-1]
                    sma_200 = close.rolling(200).mean().iloc[-1]
                    _, atr_pct_series = compute_atr(df, 14)
                    atr_pct = float(atr_pct_series.iloc[-1]) if pd.notna(atr_pct_series.iloc[-1]) else np.nan
                    avg_vol_20 = df["Volume"].rolling(20).mean().iloc[-1]
                    vol_ratio = float(df["Volume"].iloc[-1] / avg_vol_20) if avg_vol_20 and pd.notna(avg_vol_20) else np.nan

                    dist_50 = ((latest / sma_50) - 1.0) * 100.0 if pd.notna(sma_50) else np.nan
                    dist_200 = ((latest / sma_200) - 1.0) * 100.0 if pd.notna(sma_200) else np.nan

                    tech_rows.append(
                        {
                            "Bank": bank_name,
                            "Close (₹)": round(latest, 2),
                            "1D Chg (%)": round(day_chg, 2),
                            "RSI (14)": round(rsi_14, 1) if pd.notna(rsi_14) else None,
                            "vs 50-DMA (%)": round(float(dist_50), 2) if pd.notna(dist_50) else None,
                            "vs 200-DMA (%)": round(float(dist_200), 2) if pd.notna(dist_200) else None,
                            "ATR 14 (%)": round(atr_pct, 2) if pd.notna(atr_pct) else None,
                            "Vol / 20D Avg": round(vol_ratio, 2) if pd.notna(vol_ratio) else None,
                            "Regime": _classify_regime(latest, sma_50, sma_200),
                        }
                    )

                    aligned = pd.concat([close, bench_df["Close"]], axis=1).dropna()
                    if not aligned.empty:
                        ratio = aligned.iloc[:, 0] / aligned.iloc[:, 1]
                        rs_series[bank_name] = (ratio / ratio.iloc[0]) * 100.0

                tech_df = pd.DataFrame(tech_rows).set_index("Bank")
                st.dataframe(tech_df, width="stretch")

                if rs_series:
                    rs_df = pd.DataFrame(rs_series)
                    fig_rs = go.Figure()
                    for bank_name in rs_df.columns:
                        fig_rs.add_trace(
                            go.Scatter(
                                x=rs_df.index,
                                y=rs_df[bank_name],
                                name=bank_name,
                                line=dict(width=2.2),
                            )
                        )
                    fig_rs.add_hline(y=100.0, line_dash="dash", line_color="#94A3B8")
                    style_plotly_figure(
                        fig_rs,
                        title="Relative Strength vs. Nifty Bank (Base = 100)",
                        xaxis_title="Date",
                        yaxis_title="Relative Strength Index",
                        height=430,
                    )
                    st.plotly_chart(fig_rs, width="stretch")

        except Exception as e:
            st.error(f"Unable to run technical scanner: {e}")

    with tab_export:
        c1, c2 = st.columns(2)
        with c1:
            if not fund_df.empty:
                render_download_button(
                    fund_df.set_index("Bank"),
                    "psu_bank_fundamentals.csv",
                    label="Download Fundamentals CSV",
                    key="dl_screener_fund",
                )
        with c2:
            if not tech_df.empty:
                render_download_button(
                    tech_df,
                    "psu_bank_technical_scan.csv",
                    label="Download Technical Scan CSV",
                    key="dl_screener_tech",
                )
