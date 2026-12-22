import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.data import (
    BANK_OPTIONS,
    BANK_SECTORS,
    BENCHMARK_OPTIONS,
    get_bank_fundamentals,
    get_stock_data,
)
from utils.metrics import compute_atr, compute_bank_signal, compute_performance_metrics, compute_rsi
from utils.ui import (
    render_action_banner,
    render_download_button,
    render_page_header,
    render_quant_params,
    render_retail_verdict,
    render_student_box,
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


def _compute_technical_scan(fund_df=None):
    """Run technical indicator scan and explicit BUY/SELL/HOLD signals across all banks in BANK_OPTIONS."""
    bench_df = get_stock_data(BENCHMARK_OPTIONS["Nifty Bank"], period="1y", interval="1d")
    fund_idx = fund_df.set_index("Bank") if fund_df is not None and not fund_df.empty else pd.DataFrame()
    rs_series = {}
    tech_rows = []

    for bank_name, ticker in BANK_OPTIONS.items():
        df = get_stock_data(ticker, period="1y", interval="1d")
        close = df["Close"]
        returns = close.pct_change().dropna()
        perf = compute_performance_metrics(returns)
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

        pb = fund_idx.at[bank_name, "Price / Book"] if not fund_idx.empty and bank_name in fund_idx.index else np.nan
        roe = fund_idx.at[bank_name, "ROE (%)"] if not fund_idx.empty and bank_name in fund_idx.index else np.nan
        sig = compute_bank_signal(close, pb=pb, roe=roe, rsi_val=rsi_14)

        tech_rows.append(
            {
                "Bank": bank_name,
                "Sector": BANK_SECTORS.get(bank_name, "PSU"),
                "Close (₹)": round(latest, 2),
                "1D Chg (%)": round(day_chg, 2),
                "RSI (14)": round(rsi_14, 1) if pd.notna(rsi_14) else None,
                "vs 50-DMA (%)": round(float(dist_50), 2) if pd.notna(dist_50) else None,
                "vs 200-DMA (%)": round(float(dist_200), 2) if pd.notna(dist_200) else None,
                "ATR 14 (%)": round(atr_pct, 2) if pd.notna(atr_pct) else None,
                "Vol / 20D Avg": round(vol_ratio, 2) if pd.notna(vol_ratio) else None,
                "Regime": _classify_regime(latest, sma_50, sma_200),
                "Action": sig["action"],
                "Strategy Rationale": sig["reason"],
                "Sharpe": round(perf["sharpe_ratio"], 2),
                "Sortino": round(perf["sortino_ratio"], 2),
                "Max Drawdown (%)": round(perf["max_drawdown"], 2),
                "Win Rate (%)": round(perf["win_rate"], 1),
            }
        )

        aligned = pd.concat([close, bench_df["Close"]], axis=1).dropna()
        if not aligned.empty:
            ratio = aligned.iloc[:, 0] / aligned.iloc[:, 1]
            rs_series[bank_name] = (ratio / ratio.iloc[0]) * 100.0

    tech_df = pd.DataFrame(tech_rows).set_index("Bank")
    return tech_df, rs_series


def _render_kpi_grid(fund_df, tech_df=None):
    rows_list = list(fund_df.iterrows())
    for start in range(0, len(rows_list), 5):
        chunk = rows_list[start : start + 5]
        kpi_cols = st.columns(len(chunk))
        for col_ui, (_, row) in zip(kpi_cols, chunk):
            px_str = f"₹{row['Price (₹)']:,.2f}" if pd.notna(row["Price (₹)"]) else "N/A"
            act_tag = ""
            if tech_df is not None and not tech_df.empty and row["Bank"] in tech_df.index:
                act_tag = f" · {tech_df.at[row['Bank'], 'Action']}"
            if pd.notna(row["Price / Book"]) or pd.notna(row["ROE (%)"]):
                pb_str = f"P/B {row['Price / Book']:.2f}x" if pd.notna(row["Price / Book"]) else "P/B N/A"
                roe_str = f"ROE {row['ROE (%)']:.1f}%" if pd.notna(row["ROE (%)"]) else "ROE N/A"
                sub_str = f"{pb_str} | {roe_str}{act_tag}"
            elif pd.notna(row["From 52W High (%)"]):
                sub_str = f"{row['From 52W High (%)']:+.1f}% vs 52W High{act_tag}"
            else:
                sub_str = f"Price unavailable{act_tag}"
            col_ui.metric(f"{row['Bank']} ({row.get('Sector', '')})", px_str, sub_str, delta_color="off")


def _render_retail_view(fund_df, tech_df, rs_series):
    pb_clean = fund_df.dropna(subset=["Price / Book"]) if not fund_df.empty else pd.DataFrame()
    roe_clean = fund_df.dropna(subset=["ROE (%)"]) if not fund_df.empty else pd.DataFrame()
    cheap_bank = pb_clean.loc[pb_clean["Price / Book"].idxmin(), "Bank"] if not pb_clean.empty else "N/A"
    top_roe = roe_clean.loc[roe_clean["ROE (%)"].idxmax(), "Bank"] if not roe_clean.empty else "N/A"

    uptrends = int((tech_df["Regime"] == "Strong Uptrend").sum()) if not tech_df.empty else 0
    total_banks = len(tech_df) if not tech_df.empty else len(BANK_OPTIONS)
    trend_text = f"{uptrends}/{total_banks} banks in Strong Uptrend"

    avg_atr = tech_df["ATR 14 (%)"].dropna().mean() if not tech_df.empty else np.nan
    if pd.isna(avg_atr):
        risk_text = "Moderate (check volatility)"
    elif avg_atr < 1.8:
        risk_text = f"Low–Moderate (Avg ATR {avg_atr:.2f}%)"
    elif avg_atr < 2.6:
        risk_text = f"Moderate (Avg ATR {avg_atr:.2f}%)"
    else:
        risk_text = f"Elevated (Avg ATR {avg_atr:.2f}%)"

    render_retail_verdict(
        "Retail investor",
        valuation=f"Lowest P/B: {cheap_bank} | Top ROE: {top_roe}",
        trend=trend_text,
        risk=risk_text,
        summary="Snapshot cards and valuation matrix are shown below. Expand Advanced for full technical indicators, relative strength, and CSV exports.",
    )

    if not fund_df.empty:
        buys = tech_df.index[tech_df["Action"] == "BUY"].tolist() if not tech_df.empty else []
        sells = tech_df.index[tech_df["Action"] == "SELL"].tolist() if not tech_df.empty else []
        render_action_banner(
            f"{len(buys)} BUY · {len(sells)} SELL across {len(fund_df)} banks",
            rationale=f"BUY: {', '.join(buys[:4]) if buys else 'None'} | SELL: {', '.join(sells[:4]) if sells else 'None'}",
            label="Screener Action Summary",
        )
        _render_kpi_grid(fund_df, tech_df)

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
                title="Bank Valuation Matrix: Price / Book vs. ROE (%)",
                xaxis_title="Return on Equity (%)",
                yaxis_title="Price / Book (x)",
                height=420,
            )
            fig_val.update_layout(hovermode="closest")
            st.plotly_chart(fig_val, width="stretch")

    with st.expander("Advanced: Full Fundamental Table, Technical Scanner & Exports", expanded=False):
        if not fund_df.empty:
            st.subheader("Fundamental Valuation Table")
            st.dataframe(fund_df.set_index("Bank"), width="stretch")
        if not tech_df.empty:
            st.subheader("Technical Regime Scan")
            base_cols = [c for c in tech_df.columns if c not in ("Sharpe", "Sortino", "Max Drawdown (%)", "Win Rate (%)")]
            st.dataframe(tech_df[base_cols], width="stretch")
        if rs_series:
            rs_df = pd.DataFrame(rs_series)
            fig_rs = go.Figure()
            for bank_name in rs_df.columns:
                fig_rs.add_trace(go.Scatter(x=rs_df.index, y=rs_df[bank_name], name=bank_name, line=dict(width=2.2)))
            fig_rs.add_hline(y=100.0, line_dash="dash", line_color="#94A3B8")
            style_plotly_figure(
                fig_rs,
                title="Relative Strength vs. Nifty Bank (Base = 100)",
                xaxis_title="Date",
                yaxis_title="Relative Strength Index",
                height=380,
            )
            st.plotly_chart(fig_rs, width="stretch")
        c1, c2 = st.columns(2)
        with c1:
            if not fund_df.empty:
                render_download_button(fund_df.set_index("Bank"), "psu_bank_fundamentals.csv", "Download Fundamentals CSV", key="dl_screener_fund")
        with c2:
            if not tech_df.empty:
                render_download_button(tech_df, "psu_bank_technical_scan.csv", "Download Technical Scan CSV", key="dl_screener_tech")


def render(persona="All modules"):
    render_page_header(
        "Bank Screener & Technical Scanner",
        "Compare 5 PSU and 8 Private bank valuations (P/B, P/E, ROE) alongside technical regimes, relative strength, and BUY/SELL/HOLD ratings.",
    )

    sector_filter = st.radio(
        "Sector Filter",
        ["All 13 Banks", "PSU (5)", "Private (8)"],
        horizontal=True,
        key="screener_sector_filter",
    )

    if persona == "Quant analyst":
        render_quant_params(
            persona,
            {
                "Universe": f"{len(BANK_OPTIONS)} NSE Banks (5 PSU, 8 Private)",
                "Technical Lookback": "1y (Daily)",
                "RSI Window": "14 days",
                "Trend SMAs": "50-DMA & 200-DMA",
                "ATR Window": "14 days",
                "Relative Benchmark": "Nifty Bank (^NSEBANK)",
            },
        )

    if persona == "Retail investor":
        refresh_clicked = st.button("Refresh Fundamentals", key="btn_refresh_fund")
        try:
            with st.spinner(f"Loading valuation & technical scan across all {len(BANK_OPTIONS)} banks..."):
                fund_df = get_bank_fundamentals(force_refresh=refresh_clicked)
                tech_df, rs_series = _compute_technical_scan(fund_df)
            if sector_filter == "PSU (5)":
                fund_df = fund_df[fund_df["Sector"] == "PSU"]
                tech_df = tech_df[tech_df["Sector"] == "PSU"]
            elif sector_filter == "Private (8)":
                fund_df = fund_df[fund_df["Sector"] == "Private"]
                tech_df = tech_df[tech_df["Sector"] == "Private"]
            _render_retail_view(fund_df, tech_df, rs_series)
        except Exception as e:
            st.error(f"Unable to run bank screener: {e}")
        return

    tab_fund, tab_tech, tab_export = st.tabs(
        ["Valuation & Fundamentals", "Technical Regime & Relative Strength", "Export"]
    )

    fund_df = pd.DataFrame()
    tech_df = pd.DataFrame()

    with tab_fund:
        try:
            refresh_clicked = st.button("Refresh Fundamentals", key="btn_refresh_fund")
            with st.spinner("Loading bank fundamentals..."):
                fund_df = get_bank_fundamentals(force_refresh=refresh_clicked)

            if fund_df.empty:
                st.warning("Unable to load bank fundamental data.")
            else:
                if sector_filter == "PSU (5)":
                    fund_view = fund_df[fund_df["Sector"] == "PSU"].copy()
                elif sector_filter == "Private (8)":
                    fund_view = fund_df[fund_df["Sector"] == "Private"].copy()
                else:
                    fund_view = fund_df.copy()

                _render_kpi_grid(fund_view)
                st.dataframe(fund_view.set_index("Bank"), width="stretch")
                render_student_box(
                    persona,
                    "This table compares valuation and profitability across PSU banks. Lower P/B and P/E indicate cheaper valuation relative to book value and earnings, while higher ROE (%) shows stronger capital efficiency.",
                )

                if persona != "Bank analyst" and fund_df["Trailing P/E"].isna().all() and fund_df["Price / Book"].isna().all():
                    st.info(
                        "Yahoo Finance rate-limited the fundamental ratios endpoint (P/E, P/B, ROE, Dividend Yield) on this host IP. "
                        "Price, Market Cap, 52W Range, and 1Y Beta are shown using live market data — click Refresh Fundamentals to retry."
                    )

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
                    render_student_box(
                        persona,
                        "Banks toward the bottom-right (high ROE, low P/B) offer more profitability per rupee of book value. Bubble size reflects market capitalization.",
                    )
                else:
                    fallback_chart_df = fund_df.dropna(subset=["Market Cap (₹ Cr)", "From 52W High (%)"])
                    if not fallback_chart_df.empty:
                        fig_fb = px.bar(
                            fallback_chart_df,
                            x="Bank",
                            y="From 52W High (%)",
                            color="Bank",
                            hover_data=["Price (₹)", "Market Cap (₹ Cr)", "Beta"],
                        )
                        style_plotly_figure(
                            fig_fb,
                            title="Distance from 52-Week High (%)",
                            xaxis_title="Bank",
                            yaxis_title="From 52W High (%)",
                            height=380,
                        )
                        fig_fb.update_layout(hovermode="closest")
                        st.plotly_chart(fig_fb, width="stretch")

        except Exception as e:
            st.error(f"Unable to fetch fundamentals: {e}")

    with tab_tech:
        try:
            with st.spinner(f"Scanning technical indicators across all {len(BANK_OPTIONS)} banks..."):
                tech_df, rs_series = _compute_technical_scan(fund_df if not fund_df.empty else get_bank_fundamentals())
                if sector_filter == "PSU (5)":
                    tech_view = tech_df[tech_df["Sector"] == "PSU"]
                elif sector_filter == "Private (8)":
                    tech_view = tech_df[tech_df["Sector"] == "Private"]
                else:
                    tech_view = tech_df

                if persona == "Quant analyst":
                    display_tech = tech_view
                else:
                    base_cols = [c for c in tech_view.columns if c not in ("Sharpe", "Sortino", "Max Drawdown (%)", "Win Rate (%)")]
                    display_tech = tech_view[base_cols]

                buys = tech_view.index[tech_view["Action"] == "BUY"].tolist()
                sells = tech_view.index[tech_view["Action"] == "SELL"].tolist()
                render_action_banner(
                    f"{len(buys)} BUY · {len(sells)} SELL",
                    rationale=f"BUY: {', '.join(buys[:4]) if buys else 'None'} | SELL: {', '.join(sells[:4]) if sells else 'None'}",
                    label="Technical & Valuation Signal",
                )
                st.dataframe(display_tech, width="stretch")
                render_student_box(
                    persona,
                    "RSI (14) measures short-term momentum (above 70 is overbought, below 30 is oversold). Comparing Close to the 50-DMA and 200-DMA classifies whether a bank is in an Uptrend, Downtrend, or Transitional phase.",
                )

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
                    render_student_box(
                        persona,
                        "Lines rising above 100 mean the bank is outperforming the Nifty Bank index; lines falling below 100 mean it is lagging the sector.",
                    )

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
