import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy.optimize import minimize
import streamlit as st

from utils.data import BANK_OPTIONS, BANK_SECTORS, BENCHMARK_OPTIONS, FNO_ELIGIBLE_BANKS, get_bank_fundamentals, get_multiple_stock_data
from utils.loop import (
    build_order_ticket,
    compute_consensus_board,
    evaluate_active_portfolio,
    init_investor_loop,
    set_loop_portfolio,
)
from utils.metrics import (
    DEFAULT_RISK_FREE_RATE,
    TRADING_DAYS_PER_YEAR,
    compute_bank_signal,
    compute_beta,
    compute_drawdown_series,
    compute_performance_metrics,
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


def _optimize_long_only_weights(returns, mode):
    """Optimize long-only portfolio weights for Max Sharpe or Minimum Variance."""
    n_assets = returns.shape[1]
    equal_weights = np.array([1.0 / n_assets] * n_assets)
    if n_assets < 2 or len(returns) < 10:
        return equal_weights

    mean_returns = returns.mean().values * TRADING_DAYS_PER_YEAR
    cov_matrix = returns.cov().values * TRADING_DAYS_PER_YEAR

    def portfolio_vol(w):
        return float(np.sqrt(max(1e-12, np.dot(w.T, np.dot(cov_matrix, w)))))

    def neg_sharpe(w):
        vol = portfolio_vol(w)
        ret = float(np.dot(w, mean_returns))
        return -(ret - DEFAULT_RISK_FREE_RATE) / vol

    objective = neg_sharpe if "Max Sharpe" in mode else portfolio_vol
    bounds = tuple((0.0, 1.0) for _ in range(n_assets))
    constraints = ({"type": "eq", "fun": lambda w: np.sum(w) - 1.0},)

    result = minimize(objective, equal_weights, method="SLSQP", bounds=bounds, constraints=constraints)
    return result.x if result.success else equal_weights


def _resolve_weights(columns, returns, strategy_family, weight_mode, max_short=0.4, net_exposure=1.0):
    """Return portfolio weights array according to strategy family (Long-Only or Long/Short)."""
    n_cols = len(columns)
    if strategy_family == "Long/Short (Short Selling)":
        if weight_mode == "Signal-Tilted Long/Short":
            ann_ret = returns.mean().values * TRADING_DAYS_PER_YEAR
            centered = ann_ret - np.mean(ann_ret)
            denom = np.sum(np.abs(centered))
            if denom > 1e-8:
                ls_part = (centered / denom) * (max_short * n_cols * 0.5)
                base = np.array([net_exposure / n_cols] * n_cols)
                w = np.clip(base + ls_part, -max_short, 0.85)
                # Adjust sum to net_exposure cleanly
                diff = net_exposure - w.sum()
                return w + diff / n_cols
            return np.array([net_exposure / n_cols] * n_cols)
        if weight_mode == "Custom Long/Short":
            st.caption("Adjust Long (+) or Short (-) weights below (% of capital).")
            raw_weights = []
            for row_start in range(0, n_cols, 4):
                slider_cols = st.columns(min(4, n_cols - row_start))
                for col_ui, asset_name in zip(slider_cols, columns[row_start : row_start + 4]):
                    with col_ui:
                        val = st.slider(
                            asset_name,
                            min_value=-100,
                            max_value=100,
                            value=int(round(100 / n_cols)),
                            key=f"pw_ls_{asset_name}",
                        )
                        raw_weights.append(val / 100.0)
            w_arr = np.array(raw_weights, dtype=float)
            if np.allclose(w_arr, 0.0):
                st.warning("All weights are 0; falling back to equal weights.")
                return np.array([1.0 / n_cols] * n_cols)
            return w_arr
        return optimize_long_short_weights(
            returns,
            mode=weight_mode,
            max_short=max_short,
            net_exposure=net_exposure,
        )

    if weight_mode == "Equal Weight":
        return np.array([1.0 / n_cols] * n_cols)

    if weight_mode == "Risk Parity (Inverse Volatility)":
        inv_vols = 1.0 / np.maximum(returns.std().values, 1e-8)
        return inv_vols / inv_vols.sum()

    if weight_mode == "Custom Weights":
        st.caption("Adjust raw allocations below; weights are normalized automatically to 100%.")
        raw_weights = []
        for row_start in range(0, n_cols, 4):
            slider_cols = st.columns(min(4, n_cols - row_start))
            for col_ui, asset_name in zip(slider_cols, columns[row_start : row_start + 4]):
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

    return _optimize_long_only_weights(returns, weight_mode)


def render(persona="All modules"):
    render_page_header(
        "Portfolio Analysis & Hedging Strategies",
        "Construct Long-Only, Long/Short (Short Selling), or Protective Long Put portfolios across PSU & Private banks with portfolio-level VaR and ES.",
    )

    loop = init_investor_loop()
    selected_assets = render_bank_universe_selector("portfolio", default_preset="Active Loop Universe", min_banks=1)
    col_b, col_s = st.columns([1.2, 2.0])
    with col_b:
        benchmark_choice = st.selectbox(
            "Benchmark Index",
            ["None"] + list(BENCHMARK_OPTIONS.keys()),
            index=2,
            key="port_bench",
        )
    with col_s:
        strategy_family = st.radio(
            "Portfolio Strategy",
            ["Long-Only", "Long/Short (Short Selling)", "Protective Long Put (Tail Hedge)"],
            horizontal=True,
            key="port_strategy_family",
        )

    period, start_date, end_date, _ = render_period_controls("portfolio", default_period="1y")

    max_short = 0.40
    net_exposure = 1.0
    put_strike_pct = 0.95
    put_tenor = 21

    if strategy_family == "Long/Short (Short Selling)":
        w_col1, w_col2, w_col3 = st.columns([2.0, 1.0, 1.0])
        with w_col1:
            weight_mode = st.radio(
                "Short-Selling Allocation Method",
                ["Long/Short Max Sharpe", "Long/Short Min Variance", "Signal-Tilted Long/Short", "Custom Long/Short"],
                horizontal=True,
                key="port_ls_mode",
            )
        with w_col2:
            max_short = st.slider("Max Short / Bank (%)", 10, 80, 40, step=10, key="port_max_short") / 100.0
        with w_col3:
            net_exposure = st.selectbox(
                "Target Net Exposure",
                [1.0, 0.5, 0.0],
                format_func=lambda x: f"{int(x*100)}% ({'Active 130/30' if x==1.0 else ('Market-Neutral' if x==0.0 else '50% Net')})",
                key="port_net_exp",
            )
    else:
        weight_mode = st.radio(
            "Base Weighting Method",
            [
                "Equal Weight",
                "Risk Parity (Inverse Volatility)",
                "Custom Weights",
                "Max Sharpe (Optimized)",
                "Minimum Variance (Optimized)",
            ],
            horizontal=True,
            key="port_lo_mode",
        )

    if strategy_family == "Protective Long Put (Tail Hedge)":
        h1, h2 = st.columns(2)
        with h1:
            put_strike_pct = st.slider("Long Put Strike (% of Portfolio Value)", 85, 102, 95, key="port_put_strike") / 100.0
        with h2:
            put_tenor = st.selectbox("Put Roll Horizon (Trading Days)", [21, 42, 63], index=0, key="port_put_tenor")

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
        ).dropna()

        returns = prices.pct_change().dropna()
        if returns.empty:
            st.warning("Not enough observations for the selected date range.")
            return

        weights = _resolve_weights(
            prices.columns,
            returns,
            strategy_family,
            weight_mode,
            max_short=max_short,
            net_exposure=net_exposure,
        )

        # Sync portfolio weights & strategy into the unified investor_loop state
        set_loop_portfolio(
            dict(zip(prices.columns, weights)),
            strategy_family,
            f"{strategy_family} ({weight_mode})",
            put_strike_pct=put_strike_pct,
            put_tenor=put_tenor,
        )
        loop = init_investor_loop()

        base_port_returns = returns.dot(weights)
        put_summary = None
        if strategy_family == "Protective Long Put (Tail Hedge)":
            portfolio_returns, put_summary = compute_protective_put_overlay(
                base_port_returns,
                strike_pct=put_strike_pct,
                tenor_days=put_tenor,
            )
            unhedged_wealth, _ = compute_drawdown_series(base_port_returns)
        else:
            portfolio_returns = base_port_returns
            unhedged_wealth = None

        cumulative_returns, drawdown = compute_drawdown_series(portfolio_returns)
        metrics = compute_performance_metrics(portfolio_returns)
        port_var_es = compute_portfolio_var_es(portfolio_returns)

        benchmark_wealth = None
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

        # Explicit Buy / Sell / Hold actions per bank
        fund_df = get_bank_fundamentals()
        fund_idx = fund_df.set_index("Bank") if not fund_df.empty else pd.DataFrame()
        bank_rows = []
        for bank_name, w in zip(prices.columns, weights):
            bank_metrics = compute_performance_metrics(returns[bank_name])
            pb = fund_idx.at[bank_name, "Price / Book"] if not fund_idx.empty and bank_name in fund_idx.index else np.nan
            roe = fund_idx.at[bank_name, "ROE (%)"] if not fund_idx.empty and bank_name in fund_idx.index else np.nan
            sig = compute_bank_signal(prices[bank_name], pb=pb, roe=roe)

            if w < -0.01:
                port_action = "SELL (Short)"
            elif w >= 0.15 and sig["action"] == "BUY":
                port_action = "BUY"
            elif sig["action"] == "SELL" and w < 0.05:
                port_action = "SELL"
            elif strategy_family == "Protective Long Put (Tail Hedge)":
                port_action = f"{sig['action']} + Long Put Hedge"
            else:
                port_action = sig["action"]

            row_item = {
                "Bank": bank_name,
                "Sector": BANK_SECTORS.get(bank_name, "PSU"),
                "Weight (%)": round(w * 100, 2),
                "Action": port_action,
                "Total Return (%)": round(bank_metrics["total_return"], 2),
                "Ann. Volatility (%)": round(bank_metrics["annual_volatility"], 2),
                "Sharpe Ratio": round(bank_metrics["sharpe_ratio"], 2),
                "Max Drawdown (%)": round(bank_metrics["max_drawdown"], 2),
                "Rationale": sig["reason"],
            }
            if persona == "Quant analyst":
                row_item["Sortino Ratio"] = round(bank_metrics["sortino_ratio"], 2)
                row_item["Win Rate (%)"] = round(bank_metrics["win_rate"], 1)
            bank_rows.append(row_item)
        breakdown_df = pd.DataFrame(bank_rows).set_index("Bank")

        long_names = [b for b, w in zip(prices.columns, weights) if w > 0.01]
        short_names = [b for b, w in zip(prices.columns, weights) if w < -0.01]
        overall_action = (
            "BUY / LONG" if metrics["sharpe_ratio"] >= 0.5 and not short_names
            else ("LONG / SHORT" if short_names else ("HOLD / HEDGE" if strategy_family.startswith("Protective") else "HOLD"))
        )
        render_action_banner(
            overall_action,
            rationale=f"Strategy: {strategy_family} ({weight_mode}) | Portfolio VaR 95%: {port_var_es.get('hist_var_95', 0):.2f}%, ES 95%: {port_var_es.get('hist_es_95', 0):.2f}%",
            label="Portfolio Strategy Signal",
        )

        # Risk Gate check & NSE F&O short-sell / put feasibility check
        board_df, credit_df = compute_consensus_board(prices, fund_df, loop)
        eval_res = evaluate_active_portfolio(prices, credit_df, loop)
        if eval_res is not None:
            render_risk_gate_banner(
                eval_res["gate_status"],
                breach_reasons=eval_res["breach_reasons"],
                extra_note=f"Capital ₹{loop['capital_inr']:,.0f} | VaR limit -{loop['max_var_95_pct']:.2f}% | PD limit {loop['max_pd_pct']:.2f}%",
            )
            if eval_res["non_fno_shorts"]:
                st.warning(
                    "NSE Execution Constraint: "
                    + ", ".join(eval_res["non_fno_shorts"])
                    + " are cash-segment only (not in NSE F&O); shorting requires SLB or a Nifty Bank futures/put proxy."
                )
        ticket_df = build_order_ticket(prices, board_df, loop)

        if persona == "Quant analyst":
            weight_str = ", ".join(f"{col}: {w*100:.1f}%" for col, w in zip(prices.columns, weights))
            render_quant_params(
                persona,
                {
                    "Strategy Family": strategy_family,
                    "Weighting Method": weight_mode,
                    "Gross / Net Exposure": f"{np.sum(np.abs(weights))*100:.0f}% / {np.sum(weights)*100:.0f}%",
                    "Benchmark": benchmark_choice,
                    "Risk-Free Rate": f"{DEFAULT_RISK_FREE_RATE * 100:.2f}%",
                    "Weights": weight_str,
                },
            )

        if persona == "Retail investor":
            trend_text = (
                f"Up {metrics['total_return']:.1f}% over period"
                if metrics["total_return"] >= 0
                else f"Down {metrics['total_return']:.1f}% over period"
            )
            vol = metrics["annual_volatility"]
            risk_text = f"{vol:.1f}% vol | VaR 95%: {port_var_es.get('hist_var_95', 0):.2f}%, ES 95%: {port_var_es.get('hist_es_95', 0):.2f}%"
            render_retail_verdict(
                persona,
                valuation=f"{len(long_names)} Long, {len(short_names)} Short banks",
                trend=trend_text,
                risk=risk_text,
                summary=f"Portfolio Sharpe is {metrics['sharpe_ratio']:.2f}. Expand Advanced for drawdown curves, per-bank BUY/SELL/HOLD table, and CSV export.",
            )

        kpi_cols = st.columns(7 if benchmark_choice != "None" else 6)
        kpi_cols[0].metric("Portfolio Return", f"{metrics['total_return']:.2f}%")
        kpi_cols[1].metric("Ann. Volatility", f"{metrics['annual_volatility']:.2f}%")
        kpi_cols[2].metric("Sharpe Ratio", f"{metrics['sharpe_ratio']:.2f}")
        kpi_cols[3].metric("Max Drawdown", f"{metrics['max_drawdown']:.2f}%")
        kpi_cols[4].metric("Portfolio VaR (95%)", f"{port_var_es.get('hist_var_95', 0.0):.2f}%")
        kpi_cols[5].metric("Portfolio ES (95%)", f"{port_var_es.get('hist_es_95', 0.0):.2f}%")
        if benchmark_choice != "None":
            kpi_cols[6].metric(
                f"Beta vs {benchmark_choice}",
                f"{beta_val:.2f}" if not np.isnan(beta_val) else "N/A",
            )

        if put_summary:
            p1, p2, p3, p4 = st.columns(4)
            p1.metric("Put Strike / Tenor", f"{int(put_strike_pct*100)}% / {put_tenor}D")
            p2.metric("Put Premium / Cycle", f"{put_summary['avg_put_cost_pct']:.2f}%")
            p3.metric("Annualized Hedge Cost", f"{put_summary['ann_hedge_cost_pct']:.2f}%")
            p4.metric("Payoffs Triggered", f"{put_summary['payoffs_triggered']} / {put_summary['cycles']} cycles")

        if persona == "Quant analyst":
            render_quant_extra_metrics(
                persona,
                metrics,
                extra_items=[
                    ("Portfolio VaR 99%", f"{port_var_es.get('hist_var_99', 0.0):.2f}%"),
                    ("Portfolio ES 99%", f"{port_var_es.get('hist_es_99', 0.0):.2f}%"),
                ],
            )

        render_student_box(
            persona,
            "Long-Only buys stocks; Long/Short adds short selling (negative weights profit when weak banks drop); "
            "Protective Long Put buys downside insurance (Black-Scholes put option) that caps tail losses at the strike in exchange for a small option premium. "
            "Portfolio VaR and Expected Shortfall (ES) measure portfolio-level tail losses rather than individual bank risk.",
        )

        fig_growth = go.Figure()
        fig_growth.add_trace(
            go.Scatter(
                x=cumulative_returns.index,
                y=cumulative_returns,
                name=f"Portfolio ({strategy_family})",
                line=dict(width=2.6, color="#34D399"),
            )
        )
        if unhedged_wealth is not None:
            fig_growth.add_trace(
                go.Scatter(
                    x=unhedged_wealth.index,
                    y=unhedged_wealth,
                    name="Unhedged Portfolio",
                    line=dict(width=1.8, dash="dot", color="#94A3B8"),
                )
            )
        if benchmark_wealth is not None:
            fig_growth.add_trace(
                go.Scatter(
                    x=benchmark_wealth.index,
                    y=benchmark_wealth,
                    name=benchmark_choice,
                    line=dict(width=2, dash="dash", color="#38BDF8"),
                )
            )
        style_plotly_figure(
            fig_growth,
            title="Growth of 1 Unit of Capital",
            xaxis_title="Date",
            yaxis_title="Portfolio Value",
            height=430,
        )

        fig_dd = go.Figure()
        fig_dd.add_trace(
            go.Scatter(
                x=drawdown.index,
                y=drawdown,
                name="Portfolio Drawdown (%)",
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

        allocation = pd.DataFrame({"Bank": prices.columns, "Weight (%)": np.round(weights * 100, 2)})
        export_df = pd.DataFrame(
            {
                "Portfolio_Value": cumulative_returns,
                "Daily_Return": portfolio_returns,
                "Drawdown_Pct": drawdown,
            }
        )

        if persona == "Retail investor":
            st.plotly_chart(fig_growth, width="stretch")
            with st.expander("Advanced: Drawdown, BUY/SELL/HOLD Actions, Order Ticket & Export", expanded=False):
                st.plotly_chart(fig_dd, width="stretch")
                st.subheader("Portfolio Allocation & Bank Actions")
                st.dataframe(breakdown_df, width="stretch")
                if not ticket_df.empty:
                    st.subheader("Executable ₹ / Share Order Ticket")
                    st.dataframe(ticket_df, width="stretch")
                render_download_button(export_df, "investopedia_portfolio_performance.csv", "Download Portfolio CSV", key="dl_portfolio")
            return

        tab_perf, tab_alloc, tab_data = st.tabs(
            ["Performance, Hedging & Drawdown", "Allocation, Actions & Order Ticket", "Data & Export"]
        )

        with tab_perf:
            st.plotly_chart(fig_growth, width="stretch")
            st.plotly_chart(fig_dd, width="stretch")
            render_student_box(
                persona,
                "Compare the Protective Long Put curve against the unhedged portfolio during drawdowns—the put payoff cushions sharp sell-offs while costing a steady option premium in calm periods.",
            )

        with tab_alloc:
            left_col, right_col = st.columns([1, 1.5])
            with left_col:
                fig_w = px.bar(
                    allocation,
                    x="Bank",
                    y="Weight (%)",
                    color="Weight (%)",
                    color_continuous_scale="RdYlGn",
                    color_continuous_midpoint=0.0,
                )
                style_plotly_figure(fig_w, title="Portfolio Weights (Long + / Short -)", height=380)
                fig_w.update_layout(hovermode="closest")
                st.plotly_chart(fig_w, width="stretch")

            with right_col:
                st.subheader("Allocation & Investor Actions (BUY / SELL / HOLD)")
                st.dataframe(breakdown_df, width="stretch")
            if not ticket_df.empty:
                st.subheader(f"Executable Order & Rebalance Ticket (Capital: ₹{loop['capital_inr']:,.0f})")
                st.dataframe(ticket_df, width="stretch")
                render_download_button(ticket_df, "portfolio_order_ticket.csv", "Download Order Ticket CSV", key="dl_port_ticket")
            render_student_box(
                persona,
                "Positive weights represent Long positions (profit when price rises); negative weights represent Short positions (profit when price falls). The Order Ticket converts weights into exact shares based on your Dashboard capital.",
            )

        with tab_data:
            st.dataframe(export_df.tail(30), width="stretch")
            render_download_button(
                export_df,
                "investopedia_portfolio_performance.csv",
                label="Download Portfolio Performance CSV",
                key="dl_portfolio",
            )

    except Exception as e:
        st.error(f"Unable to analyse portfolio: {e}")
