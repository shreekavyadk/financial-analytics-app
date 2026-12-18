import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy.optimize import minimize
import streamlit as st

from utils.data import BANK_OPTIONS, get_multiple_stock_data
from utils.metrics import (
    DEFAULT_RISK_FREE_RATE,
    TRADING_DAYS_PER_YEAR,
    compute_performance_metrics,
)
from utils.ui import (
    render_download_button,
    render_page_header,
    render_period_controls,
    render_quant_extra_metrics,
    render_quant_params,
    render_retail_verdict,
    render_student_box,
    style_plotly_figure,
)


def _portfolio_stats(weights, mean_ann, cov_ann):
    ret = float(np.dot(weights, mean_ann))
    vol = float(np.sqrt(np.dot(weights.T, np.dot(cov_ann, weights))))
    sharpe = (ret - DEFAULT_RISK_FREE_RATE) / vol if vol > 0 else 0.0
    return ret, vol, sharpe


def _solve_portfolio(mean_ann, cov_ann, objective_type):
    n = len(mean_ann)
    init_w = np.array([1.0 / n] * n)
    bounds = tuple((0.0, 1.0) for _ in range(n))
    constraints = ({"type": "eq", "fun": lambda w: np.sum(w) - 1.0},)

    def obj(w):
        ret, vol, sharpe = _portfolio_stats(w, mean_ann, cov_ann)
        return -sharpe if objective_type == "sharpe" else vol

    res = minimize(obj, init_w, method="SLSQP", bounds=bounds, constraints=constraints)
    return res.x if res.success else init_w


def _simulate_gbm_paths(daily_returns, horizon_days, n_sims, seed=42):
    rng = np.random.default_rng(seed)
    mu = float(daily_returns.mean())
    sigma = float(daily_returns.std())
    drift = mu - 0.5 * sigma * sigma
    shocks = rng.normal(loc=drift, scale=sigma, size=(horizon_days, n_sims))
    log_paths = np.vstack([np.zeros((1, n_sims)), np.cumsum(shocks, axis=0)])
    return np.exp(log_paths) * 100.0  # Start at Base = 100


def render(persona="All modules"):
    render_page_header(
        "Efficient Frontier & Monte Carlo Lab",
        "Explore Markowitz risk-return trade-offs, Risk Parity weights, Monte Carlo projections, and VaR / CVaR.",
    )

    col1, col2 = st.columns([2, 1])
    with col1:
        selected_banks = st.multiselect(
            "Select PSU Banks",
            options=list(BANK_OPTIONS.keys()),
            default=list(BANK_OPTIONS.keys()),
        )
    with col2:
        n_portfolios = st.slider("Simulated Portfolios", 500, 5000, 2500, step=500)

    period, start_date, end_date, _ = render_period_controls("frontier", default_period="2y")

    if len(selected_banks) < 2:
        st.info("Select at least two banks to compute an efficient frontier.")
        return

    try:
        tickers = [BANK_OPTIONS[b] for b in selected_banks]
        prices = get_multiple_stock_data(
            tickers,
            period=period,
            start=start_date,
            end=end_date,
            use_readable_names=True,
        ).dropna()

        returns = prices.pct_change().dropna()
        if len(returns) < 30:
            st.warning("Not enough observations for frontier & risk simulation.")
            return

        mean_ann = returns.mean().values * TRADING_DAYS_PER_YEAR
        cov_ann = returns.cov().values * TRADING_DAYS_PER_YEAR
        n_assets = len(prices.columns)

        rng = np.random.default_rng(42)
        raw_w = rng.random((n_portfolios, n_assets))
        sim_weights = raw_w / raw_w.sum(axis=1, keepdims=True)
        sim_rets = sim_weights @ mean_ann
        sim_vols = np.sqrt(np.einsum("ij,jk,ik->i", sim_weights, cov_ann, sim_weights))
        sim_sharpes = (sim_rets - DEFAULT_RISK_FREE_RATE) / np.where(sim_vols > 0, sim_vols, np.nan)

        w_max_sharpe = _solve_portfolio(mean_ann, cov_ann, "sharpe")
        w_min_var = _solve_portfolio(mean_ann, cov_ann, "minvar")
        w_equal = np.array([1.0 / n_assets] * n_assets)
        inv_vols = 1.0 / np.maximum(returns.std().values, 1e-8)
        w_risk_parity = inv_vols / inv_vols.sum()

        special_portfolios = {
            "Max Sharpe": (w_max_sharpe, "#34D399", "star"),
            "Min Variance": (w_min_var, "#38BDF8", "diamond"),
            "Risk Parity (Inv. Vol)": (w_risk_parity, "#FBBF24", "triangle-up"),
            "Equal Weight": (w_equal, "#F472B6", "circle"),
        }

        if persona == "Quant analyst":
            render_quant_params(
                persona,
                {
                    "Banks": ", ".join(prices.columns),
                    "Simulated Portfolios": n_portfolios,
                    "Risk-Free Rate": f"{DEFAULT_RISK_FREE_RATE * 100:.2f}%",
                    "Trading Days / Yr": TRADING_DAYS_PER_YEAR,
                    "Observations": len(returns),
                    "Optimizer": "SLSQP (long-only, sum=1)",
                },
            )
            max_sharpe_perf = compute_performance_metrics(returns.dot(w_max_sharpe))
            render_quant_extra_metrics(persona, max_sharpe_perf)

        if persona == "Retail investor":
            r_ms, v_ms, s_ms = _portfolio_stats(w_max_sharpe, mean_ann, cov_ann)
            r_mv, v_mv, _ = _portfolio_stats(w_min_var, mean_ann, cov_ann)
            render_retail_verdict(
                persona,
                valuation=f"{len(prices.columns)} banks combined",
                trend=f"Best historical mix (Max Sharpe): {r_ms * 100:.1f}% ann. return",
                risk=f"Vol range {v_mv * 100:.1f}% (Min Var) to {v_ms * 100:.1f}% (Max Sharpe)",
                summary="Compare optimal risk-return mixes below and expand Advanced for Monte Carlo projections and VaR / CVaR tables.",
            )

        tab_ef, tab_mc, tab_var = st.tabs(
            ["Efficient Frontier & Allocations", "Monte Carlo Price Projection", "VaR & Expected Shortfall (CVaR)"]
        )

        with tab_ef:
            fig_ef = go.Figure()
            fig_ef.add_trace(
                go.Scatter(
                    x=sim_vols * 100.0,
                    y=sim_rets * 100.0,
                    mode="markers",
                    name="Random Portfolios",
                    marker=dict(
                        size=5,
                        color=sim_sharpes,
                        colorscale="Viridis",
                        showscale=True,
                        colorbar=dict(title="Sharpe"),
                        opacity=0.65,
                    ),
                    hovertemplate="Volatility: %{x:.2f}%<br>Return: %{y:.2f}%<extra></extra>",
                )
            )

            summary_rows = []
            for label, (w, color, symbol) in special_portfolios.items():
                r, v, s = _portfolio_stats(w, mean_ann, cov_ann)
                fig_ef.add_trace(
                    go.Scatter(
                        x=[v * 100.0],
                        y=[r * 100.0],
                        mode="markers+text",
                        name=label,
                        text=[label],
                        textposition="top center",
                        marker=dict(size=14, color=color, symbol=symbol, line=dict(width=1.5, color="#0B1120")),
                    )
                )
                row = {
                    "Strategy": label,
                    "Ann. Return (%)": round(r * 100.0, 2),
                    "Ann. Volatility (%)": round(v * 100.0, 2),
                    "Sharpe Ratio": round(s, 2),
                }
                if persona == "Quant analyst":
                    p_m = compute_performance_metrics(returns.dot(w))
                    row["Sortino Ratio"] = round(p_m["sortino_ratio"], 2)
                    row["Max Drawdown (%)"] = round(p_m["max_drawdown"], 2)
                    row["Win Rate (%)"] = round(p_m["win_rate"], 1)
                for bank_col, wt in zip(prices.columns, w):
                    row[f"{bank_col} (%)"] = round(wt * 100.0, 1)
                summary_rows.append(row)

            style_plotly_figure(
                fig_ef,
                title="Markowitz Efficient Frontier (PSU Bank Universe)",
                xaxis_title="Annualized Volatility (%)",
                yaxis_title="Annualized Return (%)",
                height=500,
            )
            fig_ef.update_layout(hovermode="closest")
            st.plotly_chart(fig_ef, width="stretch")
            render_student_box(
                persona,
                "Each dot is a random portfolio weight combination. Moving up gives higher expected return; moving left reduces volatility. The Efficient Frontier is the top-left boundary offering the best return for each level of risk.",
            )

            summary_df = pd.DataFrame(summary_rows).set_index("Strategy")
            st.dataframe(summary_df, width="stretch")
            render_student_box(
                persona,
                "Max Sharpe finds the highest risk-adjusted return; Min Variance minimizes total volatility; Risk Parity balances risk equally across banks.",
            )

        with tab_mc:
            mc_c1, mc_c2, mc_c3 = st.columns(3)
            with mc_c1:
                mc_target = st.selectbox(
                    "Simulation Target",
                    list(prices.columns) + ["Max Sharpe Portfolio", "Risk Parity Portfolio"],
                )
            with mc_c2:
                mc_horizon = st.slider("Projection Horizon (Trading Days)", 30, 252, 126)
            with mc_c3:
                mc_sims = st.slider("Monte Carlo Paths", 200, 2000, 500, step=100)

            if mc_target == "Max Sharpe Portfolio":
                target_ret = returns.dot(w_max_sharpe)
            elif mc_target == "Risk Parity Portfolio":
                target_ret = returns.dot(w_risk_parity)
            else:
                target_ret = returns[mc_target]

            paths = _simulate_gbm_paths(target_ret, mc_horizon, mc_sims)
            days_axis = np.arange(0, mc_horizon + 1)
            p5 = np.percentile(paths, 5, axis=1)
            p25 = np.percentile(paths, 25, axis=1)
            p50 = np.percentile(paths, 50, axis=1)
            p75 = np.percentile(paths, 75, axis=1)
            p95 = np.percentile(paths, 95, axis=1)

            terminal_returns = paths[-1, :] - 100.0
            var_95_h = float(np.percentile(terminal_returns, 5))
            cvar_95_h = float(terminal_returns[terminal_returns <= var_95_h].mean())

            mc_kpis = st.columns(4)
            mc_kpis[0].metric("Median Projected Value", f"{np.median(paths[-1, :]):.1f}", f"{np.median(terminal_returns):+.1f}%")
            mc_kpis[1].metric("95th Percentile (Bull)", f"{p95[-1]:.1f}")
            mc_kpis[2].metric(f"{mc_horizon}D 95% VaR", f"{var_95_h:.2f}%")
            mc_kpis[3].metric(f"{mc_horizon}D 95% CVaR", f"{cvar_95_h:.2f}%")

            fig_mc = go.Figure()
            fig_mc.add_trace(go.Scatter(x=days_axis, y=p95, line=dict(width=0), showlegend=False))
            fig_mc.add_trace(
                go.Scatter(
                    x=days_axis,
                    y=p5,
                    fill="tonexty",
                    fillcolor="rgba(56, 189, 248, 0.14)",
                    line=dict(width=0),
                    name="5th–95th Percentile",
                )
            )
            fig_mc.add_trace(go.Scatter(x=days_axis, y=p75, line=dict(width=0), showlegend=False))
            fig_mc.add_trace(
                go.Scatter(
                    x=days_axis,
                    y=p25,
                    fill="tonexty",
                    fillcolor="rgba(52, 211, 153, 0.22)",
                    line=dict(width=0),
                    name="25th–75th Percentile",
                )
            )
            fig_mc.add_trace(
                go.Scatter(
                    x=days_axis,
                    y=p50,
                    name="Median Path",
                    line=dict(color="#F8FAFC", width=2.4),
                )
            )
            style_plotly_figure(
                fig_mc,
                title=f"Monte Carlo GBM Projection — {mc_target} (Base = 100)",
                xaxis_title="Trading Days Ahead",
                yaxis_title="Projected Value",
                height=430,
            )
            st.plotly_chart(fig_mc, width="stretch")
            render_student_box(
                persona,
                "Monte Carlo simulates hundreds of possible future paths using historical drift and volatility. The shaded bands show the likely range (25th–75th and 5th–95th percentiles) rather than one single point forecast.",
            )

        with tab_var:
            var_rows = []
            all_series = {col: returns[col] for col in prices.columns}
            all_series["Max Sharpe Portfolio"] = returns.dot(w_max_sharpe)
            all_series["Risk Parity Portfolio"] = returns.dot(w_risk_parity)

            for name, r_series in all_series.items():
                r_pct = r_series * 100.0
                var95 = float(np.percentile(r_pct, 5))
                var99 = float(np.percentile(r_pct, 1))
                cvar95 = float(r_pct[r_pct <= var95].mean())
                cvar99 = float(r_pct[r_pct <= var99].mean())
                row_v = {
                    "Asset / Portfolio": name,
                    "Daily VaR 95% (%)": round(var95, 2),
                    "Daily CVaR 95% (%)": round(cvar95, 2),
                    "Daily VaR 99% (%)": round(var99, 2),
                    "Daily CVaR 99% (%)": round(cvar99, 2),
                    "Worst Day (%)": round(float(r_pct.min()), 2),
                    "Best Day (%)": round(float(r_pct.max()), 2),
                }
                if persona == "Quant analyst":
                    m_v = compute_performance_metrics(r_series)
                    row_v["Sharpe"] = round(m_v["sharpe_ratio"], 2)
                    row_v["Sortino"] = round(m_v["sortino_ratio"], 2)
                    row_v["Max DD (%)"] = round(m_v["max_drawdown"], 2)
                    row_v["Win Rate (%)"] = round(m_v["win_rate"], 1)
                var_rows.append(row_v)
            var_df = pd.DataFrame(var_rows).set_index("Asset / Portfolio")
            st.dataframe(var_df, width="stretch")
            render_student_box(
                persona,
                "Daily VaR 95% is the loss threshold exceeded only on the worst 5% of days. CVaR (Expected Shortfall) goes further by averaging the losses on those worst days.",
            )
            render_download_button(
                var_df,
                "psu_bank_var_cvar.csv",
                label="Download VaR & CVaR Summary CSV",
                key="dl_var",
            )

    except Exception as e:
        st.error(f"Unable to run frontier simulation: {e}")
