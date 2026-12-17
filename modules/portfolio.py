import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy.optimize import minimize
import streamlit as st

from utils.data import BANK_OPTIONS, BENCHMARK_OPTIONS, get_multiple_stock_data
from utils.metrics import (
    DEFAULT_RISK_FREE_RATE,
    TRADING_DAYS_PER_YEAR,
    compute_beta,
    compute_drawdown_series,
    compute_performance_metrics,
)
from utils.ui import (
    render_download_button,
    render_page_header,
    render_period_controls,
    style_plotly_figure,
)


def _optimize_weights(returns, mode):
    """Optimize portfolio weights for Max Sharpe or Minimum Variance."""
    n_assets = returns.shape[1]
    equal_weights = np.array([1.0 / n_assets] * n_assets)
    if n_assets < 2 or len(returns) < 10:
        return equal_weights

    mean_returns = returns.mean().values * TRADING_DAYS_PER_YEAR
    cov_matrix = returns.cov().values * TRADING_DAYS_PER_YEAR

    def portfolio_vol(w):
        return float(np.sqrt(np.dot(w.T, np.dot(cov_matrix, w))))

    def neg_sharpe(w):
        vol = portfolio_vol(w)
        if vol <= 0:
            return 0.0
        ret = float(np.dot(w, mean_returns))
        return -(ret - DEFAULT_RISK_FREE_RATE) / vol

    objective = neg_sharpe if mode == "Max Sharpe (Optimized)" else portfolio_vol
    bounds = tuple((0.0, 1.0) for _ in range(n_assets))
    constraints = ({"type": "eq", "fun": lambda w: np.sum(w) - 1.0},)

    result = minimize(
        objective,
        equal_weights,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
    )
    return result.x if result.success else equal_weights


def _resolve_weights(columns, returns, weight_mode):
    """Return normalized portfolio weights array according to the selected mode."""
    n_cols = len(columns)
    if weight_mode == "Equal Weight":
        return np.array([1.0 / n_cols] * n_cols)

    if weight_mode == "Risk Parity (Inverse Volatility)":
        inv_vols = 1.0 / np.maximum(returns.std().values, 1e-8)
        return inv_vols / inv_vols.sum()

    if weight_mode == "Custom Weights":
        st.caption("Adjust raw allocations below; weights are normalized automatically to 100%.")
        slider_cols = st.columns(n_cols)
        raw_weights = []
        for col_ui, asset_name in zip(slider_cols, columns):
            with col_ui:
                val = st.slider(
                    asset_name,
                    min_value=0,
                    max_value=100,
                    value=int(round(100 / n_cols)),
                    key=f"pw_{asset_name}",
                )
                raw_weights.append(val)
        total = sum(raw_weights)
        if total == 0:
            st.warning("All custom weights are 0; falling back to equal weights.")
            return np.array([1.0 / n_cols] * n_cols)
        return np.array(raw_weights, dtype=float) / total

    return _optimize_weights(returns, weight_mode)


def render():
    render_page_header(
        "Portfolio Analysis",
        "Construct custom or optimized PSU bank portfolios with drawdown, Sharpe ratio, and benchmark tracking.",
    )

    # ============================================================
    # ########## MAKE CHANGES HERE: ASSET SELECTION ##########
    # ============================================================

    col1, col2 = st.columns([2, 1])
    with col1:
        selected_assets = st.multiselect(
            "Select Portfolio Banks",
            options=list(BANK_OPTIONS.keys()),
            default=list(BANK_OPTIONS.keys()),
        )
    with col2:
        benchmark_choice = st.selectbox(
            "Benchmark Index",
            ["None"] + list(BENCHMARK_OPTIONS.keys()),
            index=2,
        )

    period, start_date, end_date, _ = render_period_controls("portfolio", default_period="1y")

    weight_mode = st.radio(
        "Weighting Method",
        [
            "Equal Weight",
            "Risk Parity (Inverse Volatility)",
            "Custom Weights",
            "Max Sharpe (Optimized)",
            "Minimum Variance (Optimized)",
        ],
        horizontal=True,
    )

    # ============================================================
    # ########## END CUSTOMIZATION ZONE ##########
    # ============================================================

    if not selected_assets:
        st.info("Select at least one bank to analyze the portfolio.")
        return

    tickers = [BANK_OPTIONS[asset] for asset in selected_assets]

    try:
        prices = get_multiple_stock_data(
            tickers,
            period=period,
            start=start_date,
            end=end_date,
            use_readable_names=True,
        )

        if prices.empty or len(prices.columns) == 0:
            st.warning("Unable to retrieve portfolio data.")
            return

        prices = prices.dropna()
        returns = prices.pct_change().dropna()

        if returns.empty:
            st.warning("Not enough observations for the selected date range.")
            return

        # ============================================================
        # ########## MAKE CHANGES HERE: PORTFOLIO WEIGHTS ##########
        # ============================================================

        weights = _resolve_weights(prices.columns, returns, weight_mode)

        # ============================================================
        # ########## END CUSTOMIZATION ZONE ##########
        # ============================================================

        portfolio_returns = returns.dot(weights)
        cumulative_returns, drawdown = compute_drawdown_series(portfolio_returns)
        metrics = compute_performance_metrics(portfolio_returns)

        benchmark_wealth = None
        benchmark_returns = None
        beta_val = np.nan
        if benchmark_choice != "None":
            bench_ticker = BENCHMARK_OPTIONS[benchmark_choice]
            bench_prices = get_multiple_stock_data(
                [bench_ticker],
                period=period,
                start=start_date,
                end=end_date,
                use_readable_names=True,
            )
            aligned_bench = bench_prices.reindex(prices.index).dropna()
            if not aligned_bench.empty:
                benchmark_returns = aligned_bench.iloc[:, 0].pct_change().dropna()
                benchmark_wealth, _ = compute_drawdown_series(
                    benchmark_returns.reindex(portfolio_returns.index).fillna(0.0)
                )
                beta_val = compute_beta(portfolio_returns, benchmark_returns)

        kpi_cols = st.columns(6 if benchmark_choice != "None" else 5)
        kpi_cols[0].metric("Cumulative Return", f"{metrics['total_return']:.2f}%")
        kpi_cols[1].metric("Annualized Return", f"{metrics['annual_return']:.2f}%")
        kpi_cols[2].metric("Annualized Volatility", f"{metrics['annual_volatility']:.2f}%")
        kpi_cols[3].metric("Sharpe Ratio", f"{metrics['sharpe_ratio']:.2f}")
        kpi_cols[4].metric("Max Drawdown", f"{metrics['max_drawdown']:.2f}%")
        if benchmark_choice != "None":
            kpi_cols[5].metric(
                f"Beta vs {benchmark_choice}",
                f"{beta_val:.2f}" if not np.isnan(beta_val) else "N/A",
            )

        tab_perf, tab_alloc, tab_data = st.tabs(
            ["Cumulative Performance & Drawdown", "Allocation & Bank Breakdown", "Data & Export"]
        )

        with tab_perf:
            fig_growth = go.Figure()
            fig_growth.add_trace(
                go.Scatter(
                    x=cumulative_returns.index,
                    y=cumulative_returns,
                    name="PSU Bank Portfolio",
                    line=dict(width=2.5),
                )
            )
            if benchmark_wealth is not None:
                fig_growth.add_trace(
                    go.Scatter(
                        x=benchmark_wealth.index,
                        y=benchmark_wealth,
                        name=benchmark_choice,
                        line=dict(width=2, dash="dash"),
                    )
                )
            style_plotly_figure(
                fig_growth,
                title="Growth of 1 Unit of Capital",
                xaxis_title="Date",
                yaxis_title="Portfolio Value",
                height=440,
            )
            st.plotly_chart(fig_growth, width="stretch")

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
                title="Portfolio Drawdown (%)",
                xaxis_title="Date",
                yaxis_title="Drawdown (%)",
                height=300,
            )
            st.plotly_chart(fig_dd, width="stretch")

        with tab_alloc:
            left_col, right_col = st.columns([1, 1.3])
            allocation = pd.DataFrame(
                {
                    "Bank": prices.columns,
                    "Weight (%)": np.round(weights * 100, 2),
                }
            )
            with left_col:
                fig_alloc = px.pie(
                    allocation,
                    names="Bank",
                    values="Weight (%)",
                    hole=0.48,
                    title="Portfolio Allocation",
                )
                style_plotly_figure(fig_alloc, title="Portfolio Allocation", height=380)
                st.plotly_chart(fig_alloc, width="stretch")

            with right_col:
                bank_rows = []
                for bank_name, w in zip(prices.columns, weights):
                    bank_metrics = compute_performance_metrics(returns[bank_name])
                    bank_rows.append(
                        {
                            "Bank": bank_name,
                            "Weight (%)": round(w * 100, 2),
                            "Total Return (%)": round(bank_metrics["total_return"], 2),
                            "Ann. Volatility (%)": round(bank_metrics["annual_volatility"], 2),
                            "Sharpe Ratio": round(bank_metrics["sharpe_ratio"], 2),
                            "Max Drawdown (%)": round(bank_metrics["max_drawdown"], 2),
                        }
                    )
                breakdown_df = pd.DataFrame(bank_rows).set_index("Bank")
                st.subheader("Individual Bank Metrics")
                st.dataframe(breakdown_df, width="stretch")

        with tab_data:
            export_df = pd.DataFrame(
                {
                    "Portfolio_Value": cumulative_returns,
                    "Daily_Return": portfolio_returns,
                    "Drawdown_Pct": drawdown,
                }
            )
            st.dataframe(export_df.tail(30), width="stretch")
            render_download_button(
                export_df,
                "psu_bank_portfolio_performance.csv",
                label="Download Portfolio Performance CSV",
                key="dl_portfolio",
            )

    except Exception as e:
        st.error(f"Unable to analyse portfolio: {e}")
