import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy.optimize import minimize
import streamlit as st

from utils.data import BANK_OPTIONS, BANK_SECTORS, get_bank_fundamentals, get_multiple_stock_data
from utils.loop import evaluate_active_portfolio, init_investor_loop, set_loop_portfolio
from utils.metrics import (
    DEFAULT_RISK_FREE_RATE,
    TRADING_DAYS_PER_YEAR,
    compute_merton_credit_risk,
    compute_performance_metrics,
    compute_portfolio_credit_risk,
    compute_portfolio_var_es,
    compute_protective_put_overlay,
    optimize_long_short_weights,
)
from utils.ui import (
    render_action_banner,
    render_bank_universe_selector,
    render_download_button,
    render_page_header,
    render_period_controls,
    render_quant_extra_metrics,
    render_quant_params,
    render_retail_verdict,
    render_risk_gate_banner,
    render_student_box,
    style_plotly_figure,
)


def _portfolio_stats(weights, mean_ann, cov_ann):
    ret = float(np.dot(weights, mean_ann))
    vol = float(np.sqrt(max(1e-12, np.dot(weights.T, np.dot(cov_ann, weights)))))
    sharpe = (ret - DEFAULT_RISK_FREE_RATE * float(np.sum(weights))) / vol if vol > 0 else 0.0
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


def _strategy_action(sharpe, max_dd, name):
    if "Long Put" in name:
        return "BUY + HEDGE (Long Put)"
    if "Long/Short" in name:
        return "BUY LONG / SHORT SELL"
    if sharpe >= 0.75 and max_dd > -30.0:
        return "BUY"
    if sharpe < 0.0:
        return "SELL / REDUCE"
    return "HOLD"


def render(persona="All modules"):
    render_page_header(
        "Efficient Frontier, Portfolio Risk & Credit Lab",
        "Optimize Markowitz, Long/Short, and Protective Long Put portfolios alongside portfolio-level VaR/ES and Merton Credit Risk.",
    )

    loop = init_investor_loop()
    selected_banks = render_bank_universe_selector("frontier", default_preset="Active Loop Universe", min_banks=2)
    c_sim, c_ls = st.columns([1.2, 1.8])
    with c_sim:
        n_portfolios = st.slider("Simulated Portfolios", 500, 5000, 2500, step=500, key="ef_n_port")
    with c_ls:
        put_strike_pct = st.slider("Protective Long Put Strike (%)", 85, 100, 95, key="ef_put_strike") / 100.0

    period, start_date, end_date, _ = render_period_controls("frontier", default_period="2y")

    if len(selected_banks) < 2:
        st.info("Select at least two banks to compute an efficient frontier and portfolio risk.")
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
        w_long_short = optimize_long_short_weights(returns, mode="Long/Short Max Sharpe", max_short=0.40, net_exposure=1.0)

        # Build return series for each portfolio strategy (including Protective Long Put overlay)
        max_sharpe_ret_series = returns.dot(w_max_sharpe)
        long_put_ret_series, put_info = compute_protective_put_overlay(
            max_sharpe_ret_series,
            strike_pct=put_strike_pct,
            tenor_days=21,
        )

        # Check active loop portfolio weights from investor_loop
        saved_w_map = loop.get("weights", {})
        if saved_w_map and all(c in saved_w_map for c in prices.columns):
            w_user = np.array([saved_w_map[c] for c in prices.columns], dtype=float)
        else:
            w_user = w_equal

        active_strat_name = f"Active Loop ({loop.get('strategy_label', 'Equal')})"
        if loop.get("strategy_family") == "Protective Long Put (Tail Hedge)":
            active_ret_series, _ = compute_protective_put_overlay(
                returns.dot(w_user),
                strike_pct=loop.get("put_strike_pct", put_strike_pct),
                tenor_days=loop.get("put_tenor", 21),
            )
        else:
            active_ret_series = returns.dot(w_user)

        portfolio_series_map = {
            active_strat_name: (active_ret_series, w_user),
            "Max Sharpe (Long-Only)": (max_sharpe_ret_series, w_max_sharpe),
            "Min Variance (Long-Only)": (returns.dot(w_min_var), w_min_var),
            "Risk Parity (Inv. Vol)": (returns.dot(w_risk_parity), w_risk_parity),
            "Long/Short (Short Selling)": (returns.dot(w_long_short), w_long_short),
            f"Protective Long Put ({int(put_strike_pct*100)}%)": (long_put_ret_series, w_max_sharpe),
        }

        special_markers = {
            "Max Sharpe": (w_max_sharpe, "#34D399", "star"),
            "Min Variance": (w_min_var, "#38BDF8", "diamond"),
            "Risk Parity": (w_risk_parity, "#FBBF24", "triangle-up"),
            "Equal Weight": (w_equal, "#F472B6", "circle"),
            "Long/Short": (w_long_short, "#A78BFA", "cross"),
        }

        ms_perf = compute_performance_metrics(max_sharpe_ret_series)
        ms_var_es = compute_portfolio_var_es(max_sharpe_ret_series)
        render_action_banner(
            _strategy_action(ms_perf["sharpe_ratio"], ms_perf["max_drawdown"], "Max Sharpe"),
            rationale=f"Max Sharpe Portfolio: {ms_perf['annual_return']:.1f}% ann. return | Portfolio VaR 95%: {ms_var_es['hist_var_95']:.2f}%, ES 95%: {ms_var_es['hist_es_95']:.2f}%",
            label="Optimal Portfolio Recommendation",
        )

        if persona == "Quant analyst":
            render_quant_params(
                persona,
                {
                    "Banks": ", ".join(prices.columns),
                    "Simulated Portfolios": n_portfolios,
                    "Long/Short Bounds": "[-40%, +80%], Net=100%",
                    "Long Put Strike / Tenor": f"{int(put_strike_pct*100)}% / 21D",
                    "Risk-Free Rate": f"{DEFAULT_RISK_FREE_RATE * 100:.2f}%",
                    "Observations": len(returns),
                },
            )
            render_quant_extra_metrics(
                persona,
                ms_perf,
                extra_items=[
                    ("Portfolio VaR 95%", f"{ms_var_es['hist_var_95']:.2f}%"),
                    ("Portfolio ES 95%", f"{ms_var_es['hist_es_95']:.2f}%"),
                ],
            )

        if persona == "Retail investor":
            r_ms, v_ms, _ = _portfolio_stats(w_max_sharpe, mean_ann, cov_ann)
            r_mv, v_mv, _ = _portfolio_stats(w_min_var, mean_ann, cov_ann)
            render_retail_verdict(
                persona,
                valuation=f"{len(prices.columns)} banks combined",
                trend=f"Max Sharpe: {r_ms * 100:.1f}% ann. return",
                risk=f"Portfolio 95% VaR {ms_var_es['hist_var_95']:.2f}% | ES {ms_var_es['hist_es_95']:.2f}%",
                summary="Explore the risk-return frontier below, then check the Market & Credit Risk tab for Portfolio VaR/ES and Merton Default Risk.",
            )

        tab_ef, tab_mc, tab_risk = st.tabs(
            [
                "Efficient Frontier & Strategies",
                "Monte Carlo Projection",
                "Market & Credit Risk (VaR, ES & Merton)",
            ]
        )

        with tab_ef:
            fig_ef = go.Figure()
            fig_ef.add_trace(
                go.Scatter(
                    x=sim_vols * 100.0,
                    y=sim_rets * 100.0,
                    mode="markers",
                    name="Random Long-Only Portfolios",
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

            for label, (w, color, symbol) in special_markers.items():
                r, v, _ = _portfolio_stats(w, mean_ann, cov_ann)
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

            # Plot Protective Long Put point from realized hedged return series
            lp_perf = compute_performance_metrics(long_put_ret_series)
            fig_ef.add_trace(
                go.Scatter(
                    x=[lp_perf["annual_volatility"]],
                    y=[lp_perf["annual_return"]],
                    mode="markers+text",
                    name="Protective Long Put",
                    text=["Long Put Hedge"],
                    textposition="bottom center",
                    marker=dict(size=14, color="#FB7185", symbol="hexagon", line=dict(width=1.5, color="#0B1120")),
                )
            )

            style_plotly_figure(
                fig_ef,
                title="Markowitz Efficient Frontier + Long/Short & Long Put Strategies",
                xaxis_title="Annualized Volatility (%)",
                yaxis_title="Annualized Return (%)",
                height=500,
            )
            fig_ef.update_layout(hovermode="closest")
            st.plotly_chart(fig_ef, width="stretch")

            summary_rows = []
            for label, (r_ser, w_vec) in portfolio_series_map.items():
                pm = compute_performance_metrics(r_ser)
                row = {
                    "Portfolio Strategy": label,
                    "Action": _strategy_action(pm["sharpe_ratio"], pm["max_drawdown"], label),
                    "Ann. Return (%)": round(pm["annual_return"], 2),
                    "Ann. Volatility (%)": round(pm["annual_volatility"], 2),
                    "Sharpe": round(pm["sharpe_ratio"], 2),
                    "Max Drawdown (%)": round(pm["max_drawdown"], 2),
                }
                if persona == "Quant analyst":
                    row["Sortino"] = round(pm["sortino_ratio"], 2)
                    row["Win Rate (%)"] = round(pm["win_rate"], 1)
                for bank_col, wt in zip(prices.columns, w_vec):
                    row[f"{bank_col} (%)"] = round(wt * 100.0, 1)
                summary_rows.append(row)

            summary_df = pd.DataFrame(summary_rows).set_index("Portfolio Strategy")
            st.dataframe(summary_df, width="stretch")
            render_student_box(
                persona,
                "Allowing short selling (Long/Short) can push return-per-risk above the long-only frontier by shorting lagging banks. Adding a Protective Long Put trims upside slightly via option premium while protecting against severe market crashes.",
            )

        with tab_mc:
            mc_c1, mc_c2, mc_c3 = st.columns(3)
            with mc_c1:
                mc_target = st.selectbox(
                    "Portfolio Target",
                    list(portfolio_series_map.keys()),
                    index=1,
                    key="ef_mc_target",
                )
            with mc_c2:
                mc_horizon = st.slider("Projection Horizon (Trading Days)", 30, 252, 126, key="ef_mc_hor")
            with mc_c3:
                mc_sims = st.slider("Monte Carlo Paths", 200, 2000, 500, step=100, key="ef_mc_sims")

            target_ret = portfolio_series_map[mc_target][0]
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
            mc_kpis[2].metric(f"{mc_horizon}D Portfolio 95% VaR", f"{var_95_h:.2f}%")
            mc_kpis[3].metric(f"{mc_horizon}D Portfolio 95% ES", f"{cvar_95_h:.2f}%")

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
            fig_mc.add_trace(go.Scatter(x=days_axis, y=p50, name="Median Path", line=dict(color="#F8FAFC", width=2.4)))
            style_plotly_figure(
                fig_mc,
                title=f"Monte Carlo Portfolio Projection — {mc_target} (Base = 100)",
                xaxis_title="Trading Days Ahead",
                yaxis_title="Projected Portfolio Value",
                height=420,
            )
            st.plotly_chart(fig_mc, width="stretch")
            render_student_box(
                persona,
                "Monte Carlo simulates future portfolio outcomes—not just single stocks—so diversification and hedging benefits show directly in narrower downside cones.",
            )

        with tab_risk:
            st.subheader("1. Portfolio Market Risk — VaR & Expected Shortfall (ES / CVaR)")
            st.caption("All VaR and Expected Shortfall metrics below are computed strictly at the **portfolio level** across strategies (not individual banks).")

            var_limit = float(loop.get("max_var_95_pct", 2.5))
            pd_limit = float(loop.get("max_pd_pct", 1.5))

            var_rows = []
            for p_name, (p_ret, _) in portfolio_series_map.items():
                ve = compute_portfolio_var_es(p_ret)
                pm = compute_performance_metrics(p_ret)
                gate_txt = "PASS" if abs(ve["hist_var_95"]) <= var_limit else f"BREACH (>{var_limit:.1f}%)"
                row_v = {
                    "Portfolio Strategy": p_name,
                    "VaR Gate": gate_txt,
                    "Hist. VaR 95% (%)": round(ve["hist_var_95"], 2),
                    "Hist. ES (CVaR) 95% (%)": round(ve["hist_es_95"], 2),
                    "Param. VaR 95% (%)": round(ve["param_var_95"], 2),
                    "Param. ES 95% (%)": round(ve["param_es_95"], 2),
                    "Cornish-Fisher VaR 95% (%)": round(ve["cf_var_95"], 2),
                    "Hist. VaR 99% (%)": round(ve["hist_var_99"], 2),
                    "Hist. ES (CVaR) 99% (%)": round(ve["hist_es_99"], 2),
                    "Worst Day (%)": round(ve["worst_day"], 2),
                }
                if persona == "Quant analyst":
                    row_v["Sharpe"] = round(pm["sharpe_ratio"], 2)
                    row_v["Sortino"] = round(pm["sortino_ratio"], 2)
                    row_v["Max DD (%)"] = round(pm["max_drawdown"], 2)
                    row_v["Win Rate (%)"] = round(pm["win_rate"], 1)
                var_rows.append(row_v)
            var_df = pd.DataFrame(var_rows).set_index("Portfolio Strategy")
            st.dataframe(var_df, width="stretch")

            st.markdown("**Loop Feedback — Adopt a Risk-Checked Strategy into Your Active Portfolio:**")
            ad1, ad2, ad3, ad4 = st.columns(4)
            with ad1:
                if st.button("Adopt Max Sharpe", key="btn_adopt_ms", width="stretch"):
                    set_loop_portfolio(dict(zip(prices.columns, w_max_sharpe)), "Long-Only", "Max Sharpe (Adopted)", sync_widget=True)
                    st.rerun()
            with ad2:
                if st.button("Adopt Min Variance", key="btn_adopt_mv", width="stretch"):
                    set_loop_portfolio(dict(zip(prices.columns, w_min_var)), "Long-Only", "Min Variance (Adopted)", sync_widget=True)
                    st.rerun()
            with ad3:
                if st.button("Adopt Long/Short", key="btn_adopt_ls", width="stretch"):
                    set_loop_portfolio(dict(zip(prices.columns, w_long_short)), "Long/Short (Short Selling)", "Long/Short Max Sharpe (Adopted)", sync_widget=True)
                    st.rerun()
            with ad4:
                if st.button(f"Adopt {int(put_strike_pct*100)}% Long Put", key="btn_adopt_lp", width="stretch"):
                    set_loop_portfolio(dict(zip(prices.columns, w_max_sharpe)), "Protective Long Put (Tail Hedge)", f"Max Sharpe + {int(put_strike_pct*100)}% Put (Adopted)", put_strike_pct=put_strike_pct, put_tenor=21, sync_widget=True)
                    st.rerun()

            bar_risk_df = var_df[["Hist. VaR 95% (%)", "Hist. ES (CVaR) 95% (%)"]].abs().reset_index().melt(
                id_vars="Portfolio Strategy", var_name="Risk Measure", value_name="1-Day Loss Magnitude (%)"
            )
            fig_var = px.bar(bar_risk_df, x="Portfolio Strategy", y="1-Day Loss Magnitude (%)", color="Risk Measure", barmode="group")
            style_plotly_figure(
                fig_var,
                title="Portfolio 1-Day 95% VaR vs Expected Shortfall (ES) by Strategy",
                xaxis_title="Portfolio Strategy",
                yaxis_title="Tail Loss (%)",
                height=340,
            )
            fig_var.update_layout(hovermode="closest")
            st.plotly_chart(fig_var, width="stretch")

            st.divider()
            st.subheader("2. Credit Risk Measurement — Merton Structural Model (Portfolio & Holdings)")

            cr_c1, cr_c2, cr_c3 = st.columns(3)
            with cr_c1:
                cr_port_choice = st.selectbox(
                    "Portfolio for Credit Aggregation",
                    list(portfolio_series_map.keys()),
                    index=0,
                    key="cr_port_choice",
                )
            with cr_c2:
                default_pt_pct = st.slider(
                    "Default Point (% of Total Debt, KMV Standard)",
                    25,
                    100,
                    50,
                    step=5,
                    key="cr_def_pt",
                ) / 100.0
            with cr_c3:
                lgd_pct = st.slider("Loss Given Default — LGD (%)", 20, 75, 45, step=5, key="cr_lgd") / 100.0

            fund_df = get_bank_fundamentals()
            fund_idx = fund_df.set_index("Bank") if not fund_df.empty else pd.DataFrame()
            credit_rows = []
            for bank_name in prices.columns:
                mcap = fund_idx.at[bank_name, "Market Cap (₹ Cr)"] if not fund_idx.empty and bank_name in fund_idx.index else np.nan
                debt = fund_idx.at[bank_name, "Total Debt (₹ Cr)"] if not fund_idx.empty and bank_name in fund_idx.index and "Total Debt (₹ Cr)" in fund_idx.columns else np.nan
                eq_vol = float(returns[bank_name].std() * np.sqrt(TRADING_DAYS_PER_YEAR))
                merton = compute_merton_credit_risk(
                    mcap,
                    debt,
                    eq_vol,
                    default_point_ratio=default_pt_pct,
                    lgd=lgd_pct,
                )
                if merton:
                    credit_action = (
                        "BUY (Strong Solvency)" if merton["pd_pct"] < 0.5
                        else ("SELL / TRIM (Elevated PD)" if merton["pd_pct"] >= 2.5 else "HOLD (Monitor Leverage)")
                    )
                    credit_rows.append(
                        {
                            "Bank": bank_name,
                            "Sector": BANK_SECTORS.get(bank_name, "PSU"),
                            "Market Cap (₹ Cr)": round(float(mcap), 0),
                            "Total Debt (₹ Cr)": round(float(debt), 0),
                            "Default Point (₹ Cr)": merton["default_point_cr"],
                            "Implied Asset Vol (%)": merton["asset_vol_pct"],
                            "Distance-to-Default": merton["distance_to_default"],
                            "1Y PD (%)": merton["pd_pct"],
                            "Credit Spread (bps)": merton["credit_spread_bps"],
                            "Expected Loss (%)": merton["expected_loss_pct"],
                            "Credit Rating Tier": merton["credit_tier"],
                            "Credit Action": credit_action,
                        }
                    )

            if credit_rows:
                credit_df = pd.DataFrame(credit_rows).set_index("Bank")
                sel_weights = portfolio_series_map[cr_port_choice][1]
                port_credit = compute_portfolio_credit_risk(sel_weights, credit_df)

                sel_ve = compute_portfolio_var_es(portfolio_series_map[cr_port_choice][0])
                sel_var_breach = abs(sel_ve.get("hist_var_95", 0.0)) > var_limit
                sel_pd_breach = port_credit.get("portfolio_pd_pct", 0.0) > pd_limit
                sel_reasons = []
                if sel_var_breach:
                    sel_reasons.append(f"Daily 95% VaR ({abs(sel_ve['hist_var_95']):.2f}%) > {var_limit:.2f}%")
                if sel_pd_breach:
                    sel_reasons.append(f"1Y Credit PD ({port_credit['portfolio_pd_pct']:.3f}%) > {pd_limit:.2f}%")
                render_risk_gate_banner(
                    "BREACH" if (sel_var_breach or sel_pd_breach) else "PASS",
                    breach_reasons=sel_reasons,
                    extra_note=f"Checked '{cr_port_choice}' against VaR limit -{var_limit:.2f}% and Credit PD limit {pd_limit:.2f}%.",
                )

                ck1, ck2, ck3, ck4 = st.columns(4)
                ck1.metric("Portfolio Weighted 1Y PD", f"{port_credit.get('portfolio_pd_pct', 0.0):.3f}%")
                ck2.metric("Portfolio Expected Credit Loss", f"{port_credit.get('portfolio_el_pct', 0.0):.3f}%")
                ck3.metric("Portfolio Distance-to-Default", f"{port_credit.get('portfolio_dd', 0.0):.2f} σ")
                ck4.metric(
                    "Highest-PD Holding",
                    f"{port_credit.get('highest_pd_bank', 'N/A')}",
                    f"PD {port_credit.get('highest_pd_pct', 0.0):.3f}%",
                    delta_color="off",
                )

                st.dataframe(credit_df, width="stretch")

                fig_cr = px.scatter(
                    credit_df.reset_index(),
                    x="Distance-to-Default",
                    y="1Y PD (%)",
                    size="Market Cap (₹ Cr)",
                    color="Sector",
                    text="Bank",
                    hover_data=["Credit Spread (bps)", "Expected Loss (%)", "Credit Action"],
                )
                fig_cr.update_traces(textposition="top center")
                style_plotly_figure(
                    fig_cr,
                    title="Merton Credit Risk Map: Distance-to-Default vs 1-Year Probability of Default (%)",
                    xaxis_title="Distance-to-Default (σ)",
                    yaxis_title="1Y Probability of Default (%)",
                    height=380,
                )
                fig_cr.update_layout(hovermode="closest")
                st.plotly_chart(fig_cr, width="stretch")
            else:
                st.info("Debt data unavailable for the selected banks; click Refresh Fundamentals in Bank Screener to fetch live debt balances.")

            render_student_box(
                persona,
                "Portfolio VaR 95% is the daily portfolio loss threshold exceeded on only 5% of days; Expected Shortfall (ES) is the average loss on those worst 5% days. "
                "Below it, the Merton Credit Risk model treats a bank's equity as a call option on its assets—measuring how many standard deviations (Distance-to-Default) assets sit above the default point and converting that into a 1-year Probability of Default (PD).",
            )

            dl1, dl2 = st.columns(2)
            with dl1:
                render_download_button(var_df, "portfolio_var_es.csv", "Download Portfolio VaR & ES CSV", key="dl_var")
            with dl2:
                if credit_rows:
                    render_download_button(credit_df, "portfolio_merton_credit_risk.csv", "Download Credit Risk CSV", key="dl_cr")

    except Exception as e:
        st.error(f"Unable to run frontier & risk analysis: {e}")
