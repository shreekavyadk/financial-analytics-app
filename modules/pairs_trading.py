import numpy as np
import pandas as pd
import plotly.graph_objects as go
import statsmodels.api as sm
from statsmodels.tsa.stattools import coint
import streamlit as st

from utils.data import BANK_OPTIONS, get_multiple_stock_data
from utils.metrics import (
    DEFAULT_RISK_FREE_RATE,
    compute_drawdown_series,
    compute_performance_metrics,
)
from utils.ui import (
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
        "Pairs Trading & Cointegration Lab",
        "Test PSU bank pairs for Engle-Granger cointegration, track spread Z-scores, and backtest mean-reversion.",
    )

    bank_names = list(BANK_OPTIONS.keys())
    c1, c2, c3 = st.columns([1.2, 1.2, 1])
    with c1:
        bank_a = st.selectbox("Long/Primary Bank (Y)", bank_names, index=1)  # State Bank of India
    with c2:
        bank_b = st.selectbox("Hedge Bank (X)", bank_names, index=0)  # Union Bank of India
    with c3:
        cost_bps = st.slider("Transaction Cost (bps)", 0, 50, 10)

    if bank_a == bank_b:
        st.warning("Select two different banks to analyze a pair.")
        return

    period, start_date, end_date, _ = render_period_controls("pairs", default_period="2y")

    p1, p2, p3 = st.columns(3)
    with p1:
        z_window = st.slider("Rolling Z-Score Window (Days)", 10, 90, 30)
    with p2:
        entry_z = st.slider("Entry Z-Score Threshold (±)", 1.0, 3.0, 2.0, step=0.1)
    with p3:
        exit_z = st.slider("Exit Z-Score Threshold (±)", 0.0, 1.0, 0.2, step=0.1)

    if exit_z >= entry_z:
        st.warning("Exit Z-Score must be smaller than Entry Z-Score.")
        return

    try:
        tickers = [BANK_OPTIONS[bank_a], BANK_OPTIONS[bank_b]]
        prices = get_multiple_stock_data(
            tickers,
            period=period,
            start=start_date,
            end=end_date,
            use_readable_names=True,
        ).dropna()

        if len(prices) < max(60, z_window + 10):
            st.warning("Not enough overlapping observations for cointegration and rolling Z-score analysis.")
            return

        log_y = np.log(prices[bank_a])
        log_x = np.log(prices[bank_b])

        coint_stat, p_value, _ = coint(log_y, log_x)
        ols_model = sm.OLS(log_y, sm.add_constant(log_x)).fit()
        hedge_ratio = float(ols_model.params.iloc[1])

        spread = log_y - hedge_ratio * log_x
        spread_mean = spread.rolling(z_window).mean()
        spread_std = spread.rolling(z_window).std().replace(0.0, np.nan)
        z_score = (spread - spread_mean) / spread_std

        # State machine: +1 = long spread (long Y, short hedge*X), -1 = short spread
        signal = pd.Series(0, index=prices.index, dtype=float)
        pos = 0.0
        for i in range(len(prices)):
            z = z_score.iloc[i]
            if pd.notna(z):
                if pos == 0.0:
                    if z <= -entry_z:
                        pos = 1.0
                    elif z >= entry_z:
                        pos = -1.0
                elif pos == 1.0 and z >= -exit_z:
                    pos = 0.0
                elif pos == -1.0 and z <= exit_z:
                    pos = 0.0
            signal.iloc[i] = pos

        ret_y = prices[bank_a].pct_change().fillna(0.0)
        ret_x = prices[bank_b].pct_change().fillna(0.0)
        # Normalize gross exposure to 1 + |hedge_ratio|
        gross_scale = 1.0 + abs(hedge_ratio)
        pair_return = (ret_y - hedge_ratio * ret_x) / gross_scale

        active_pos = signal.shift(1).fillna(0.0)
        pos_change = active_pos.diff().fillna(active_pos).abs()
        tc_drag = pos_change * (cost_bps / 10000.0)
        strategy_return = active_pos * pair_return - tc_drag

        equity, drawdown = compute_drawdown_series(strategy_return)
        metrics = compute_performance_metrics(strategy_return)
        latest_z = float(z_score.dropna().iloc[-1])

        coint_label = "Cointegrated (p < 0.05)" if p_value < 0.05 else "Weak / Not Cointegrated"
        if latest_z <= -entry_z:
            pair_action = f"BUY {bank_a} / SELL (Short) {bank_b}"
            pair_reason = f"Spread Z-score {latest_z:+.2f} <= -{entry_z:.1f} (mean reversion long spread)"
        elif latest_z >= entry_z:
            pair_action = f"SELL (Short) {bank_a} / BUY {bank_b}"
            pair_reason = f"Spread Z-score {latest_z:+.2f} >= +{entry_z:.1f} (mean reversion short spread)"
        elif float(active_pos.iloc[-1]) == 1.0:
            pair_action = f"HOLD Long Spread (Long {bank_a} / Short {bank_b})"
            pair_reason = f"Spread Z-score {latest_z:+.2f} approaching exit ±{exit_z:.1f}"
        elif float(active_pos.iloc[-1]) == -1.0:
            pair_action = f"HOLD Short Spread (Short {bank_a} / Long {bank_b})"
            pair_reason = f"Spread Z-score {latest_z:+.2f} approaching exit ±{exit_z:.1f}"
        else:
            pair_action = "HOLD (Flat / No Trade)"
            pair_reason = f"Spread Z-score {latest_z:+.2f} inside ±{entry_z:.1f} entry bands"

        render_action_banner(pair_action, rationale=pair_reason, label="Pairs Trade Signal")

        if persona == "Quant analyst":
            render_quant_params(
                persona,
                {
                    "Pair (Y / X)": f"{bank_a} / {bank_b}",
                    "OLS Hedge Ratio (β)": f"{hedge_ratio:.4f}",
                    "Gross Scale (1+|β|)": f"{gross_scale:.4f}",
                    "Z-Score Window": f"{z_window} days",
                    "Entry / Exit Z": f"±{entry_z:.1f} / ±{exit_z:.1f}",
                    "Transaction Cost": f"{cost_bps} bps",
                    "Engle-Granger t-stat": f"{coint_stat:.3f} (p={p_value:.4f})",
                },
            )

        if persona == "Retail investor":
            z_status = (
                f"Spread stretched (Z={latest_z:+.2f})"
                if abs(latest_z) >= entry_z
                else f"Spread normal (Z={latest_z:+.2f})"
            )
            render_retail_verdict(
                persona,
                valuation=z_status,
                trend=coint_label,
                risk=f"Max Drawdown {metrics['max_drawdown']:.1f}% ({metrics['annual_volatility']:.1f}% vol)",
                summary=f"Pairs backtest return: {metrics['total_return']:.2f}% (Sharpe {metrics['sharpe_ratio']:.2f}).",
            )

        kpi_cols = st.columns(6)
        kpi_cols[0].metric("Cointegration p-value", f"{p_value:.4f}", coint_label)
        kpi_cols[1].metric("Hedge Ratio (β)", f"{hedge_ratio:.3f}")
        kpi_cols[2].metric("Latest Z-Score", f"{latest_z:+.2f}")
        kpi_cols[3].metric("Pairs Return", f"{metrics['total_return']:.2f}%")
        kpi_cols[4].metric("Sharpe Ratio", f"{metrics['sharpe_ratio']:.2f}")
        kpi_cols[5].metric("Max Drawdown", f"{metrics['max_drawdown']:.2f}%")

        if persona == "Quant analyst":
            render_quant_extra_metrics(
                persona,
                metrics,
                extra_items=[("EG t-stat", f"{coint_stat:.3f}"), ("OLS R²", f"{ols_model.rsquared:.3f}")],
            )

        render_student_box(
            persona,
            "Engle-Granger cointegration tests whether two stocks share a stable long-run relationship (p < 0.05). When the Z-score hits ±entry threshold, the strategy bets the spread will revert toward zero.",
        )

        tab_z, tab_bt, tab_data = st.tabs(["Spread & Z-Score", "Pairs Backtest", "Data & Export"])

        with tab_z:
            fig_z = go.Figure()
            fig_z.add_trace(
                go.Scatter(
                    x=z_score.index,
                    y=z_score,
                    name="Rolling Z-Score",
                    line=dict(color="#38BDF8", width=2.0),
                )
            )
            fig_z.add_hline(y=entry_z, line_dash="dash", line_color="#FB7185", annotation_text=f"+{entry_z:.1f} Short")
            fig_z.add_hline(y=-entry_z, line_dash="dash", line_color="#34D399", annotation_text=f"-{entry_z:.1f} Long")
            fig_z.add_hline(y=0.0, line_dash="dot", line_color="#94A3B8")
            style_plotly_figure(
                fig_z,
                title=f"Log-Spread Z-Score: {bank_a} vs {hedge_ratio:.2f} × {bank_b}",
                xaxis_title="Date",
                yaxis_title="Z-Score (σ)",
                height=440,
            )
            st.plotly_chart(fig_z, width="stretch")
            render_student_box(
                persona,
                "A Z-score above +2 means the primary bank has outperformed unusually far above its hedge ratio; below -2 means it has lagged unusually far.",
            )

            fig_norm = go.Figure()
            fig_norm.add_trace(
                go.Scatter(
                    x=prices.index,
                    y=(prices[bank_a] / prices[bank_a].iloc[0]) * 100.0,
                    name=bank_a,
                    line=dict(color="#38BDF8", width=2.0),
                )
            )
            fig_norm.add_trace(
                go.Scatter(
                    x=prices.index,
                    y=(prices[bank_b] / prices[bank_b].iloc[0]) * 100.0,
                    name=bank_b,
                    line=dict(color="#FBBF24", width=2.0),
                )
            )
            style_plotly_figure(
                fig_norm,
                title="Normalized Pair Prices (Base = 100)",
                xaxis_title="Date",
                yaxis_title="Indexed Price",
                height=340,
            )
            st.plotly_chart(fig_norm, width="stretch")

        with tab_bt:
            fig_eq = go.Figure()
            fig_eq.add_trace(
                go.Scatter(
                    x=equity.index,
                    y=equity,
                    name="Pairs Strategy Equity",
                    line=dict(color="#34D399", width=2.3),
                )
            )
            style_plotly_figure(
                fig_eq,
                title=f"Pairs Strategy Equity Curve (Net of {cost_bps} bps)",
                xaxis_title="Date",
                yaxis_title="Capital Value",
                height=400,
            )
            st.plotly_chart(fig_eq, width="stretch")

            fig_dd = go.Figure()
            fig_dd.add_trace(
                go.Scatter(
                    x=drawdown.index,
                    y=drawdown,
                    name="Drawdown (%)",
                    fill="tozeroy",
                    line=dict(color="#FB7185", width=1.8),
                    fillcolor="rgba(251, 113, 133, 0.2)",
                )
            )
            style_plotly_figure(
                fig_dd,
                title="Pairs Strategy Drawdown (%)",
                xaxis_title="Date",
                yaxis_title="Drawdown (%)",
                height=290,
            )
            st.plotly_chart(fig_dd, width="stretch")
            render_student_box(
                persona,
                "The equity curve tracks cumulative return from long/short spread trades net of transaction costs, while drawdown measures peak-to-trough losses.",
            )

        with tab_data:
            export_df = pd.DataFrame(
                {
                    f"{bank_a}_Close": prices[bank_a],
                    f"{bank_b}_Close": prices[bank_b],
                    "Log_Spread": spread,
                    "Z_Score": z_score,
                    "Position": active_pos,
                    "Strategy_Return": strategy_return,
                    "Equity": equity,
                }
            )
            st.dataframe(export_df.tail(25).round(4), width="stretch")
            render_download_button(
                export_df,
                "psu_bank_pairs_trading.csv",
                label="Download Pairs Analysis CSV",
                key="dl_pairs",
            )

    except Exception as e:
        st.error(f"Unable to run pairs analysis: {e}")
