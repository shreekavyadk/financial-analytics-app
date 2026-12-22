import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from utils.data import BANK_OPTIONS, BENCHMARK_OPTIONS, get_stock_data
from utils.metrics import (
    DEFAULT_RISK_FREE_RATE,
    compute_drawdown_series,
    compute_macd,
    compute_performance_metrics,
    compute_rsi,
)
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


def _compute_strategy_signals(df, strategy, params):
    """Populate indicator columns and binary Signal (1=long, 0=flat) without look-ahead."""
    close = df["Close"]

    if strategy in ("SMA Crossover", "EMA Crossover"):
        short_w = params["short_window"]
        long_w = params["long_window"]
        if strategy == "SMA Crossover":
            df["Fast"] = close.rolling(short_w).mean()
            df["Slow"] = close.rolling(long_w).mean()
            df.attrs["fast_label"] = f"SMA {short_w}"
            df.attrs["slow_label"] = f"SMA {long_w}"
        else:
            df["Fast"] = close.ewm(span=short_w, adjust=False).mean()
            df["Slow"] = close.ewm(span=long_w, adjust=False).mean()
            df.attrs["fast_label"] = f"EMA {short_w}"
            df.attrs["slow_label"] = f"EMA {long_w}"
        df["Signal"] = (df["Fast"] > df["Slow"]).astype(int)

    elif strategy == "RSI Mean Reversion":
        rsi = compute_rsi(close, window=params["rsi_window"])
        df["RSI"] = rsi
        signal = pd.Series(0, index=df.index, dtype=int)
        in_position = 0
        oversold = params["rsi_oversold"]
        overbought = params["rsi_overbought"]
        for i in range(len(df)):
            val = rsi.iloc[i]
            if pd.notna(val):
                if val < oversold:
                    in_position = 1
                elif val > overbought:
                    in_position = 0
            signal.iloc[i] = in_position
        df["Signal"] = signal

    elif strategy == "MACD Crossover":
        macd_line, signal_line, hist = compute_macd(
            close,
            fast=params["macd_fast"],
            slow=params["macd_slow"],
            signal=params["macd_signal"],
        )
        df["MACD"] = macd_line
        df["MACD_Signal"] = signal_line
        df["MACD_Hist"] = hist
        df["Signal"] = (df["MACD"] > df["MACD_Signal"]).astype(int)

    return df


def render(persona="All modules"):
    render_page_header(
        "Algorithmic Trading",
        "Backtest rule-based trading strategies with transaction costs, drawdown, Sharpe ratio, and trade logs.",
    )

    # ==============================================================
    # ########## MAKE CHANGES HERE: STRATEGY SETTINGS ##########
    # ============================================================

    c1, c2, c3 = st.columns([1.4, 1.4, 1.2])
    with c1:
        selected_bank = st.selectbox(
            "Select Bank",
            list(BANK_OPTIONS.keys()),
            key="algo_bank",
        )
    with c2:
        strategy = st.selectbox(
            "Strategy",
            [
                "SMA Crossover",
                "EMA Crossover",
                "RSI Mean Reversion",
                "MACD Crossover",
            ],
            key="algo_strategy",
        )
    with c3:
        cost_bps = st.slider(
            "Transaction Cost (bps)",
            min_value=0,
            max_value=50,
            value=10,
            key="algo_cost_bps",
            help="One-way brokerage/slippage in basis points (10 bps = 0.10%).",
        )

    ticker = BANK_OPTIONS[selected_bank]
    period, start_date, end_date, _ = render_period_controls("algo", default_period="1y")

    params = {}
    if strategy in ("SMA Crossover", "EMA Crossover"):
        p1, p2 = st.columns(2)
        with p1:
            params["short_window"] = st.slider("Fast Window", 5, 50, 7, key="algo_fast_window")
        with p2:
            params["long_window"] = st.slider("Slow Window", 15, 200, 30, key="algo_slow_window")
        if params["short_window"] >= params["long_window"]:
            st.warning("Fast Window must be smaller than Slow Window.")
            return
    elif strategy == "RSI Mean Reversion":
        p1, p2, p3 = st.columns(3)
        with p1:
            params["rsi_window"] = st.slider("RSI Period", 5, 30, 14, key="algo_rsi_window")
        with p2:
            params["rsi_oversold"] = st.slider("Oversold Buy Threshold", 15, 45, 30, key="algo_rsi_oversold")
        with p3:
            params["rsi_overbought"] = st.slider("Overbought Exit Threshold", 55, 85, 70, key="algo_rsi_overbought")
    elif strategy == "MACD Crossover":
        p1, p2, p3 = st.columns(3)
        with p1:
            params["macd_fast"] = st.slider("MACD Fast EMA", 5, 20, 12, key="algo_macd_fast")
        with p2:
            params["macd_slow"] = st.slider("MACD Slow EMA", 21, 45, 26, key="algo_macd_slow")
        with p3:
            params["macd_signal"] = st.slider("MACD Signal EMA", 5, 18, 9, key="algo_macd_signal")

    benchmark_choice = st.selectbox(
        "Optional Benchmark Overlay",
        ["None"] + list(BENCHMARK_OPTIONS.keys()),
        index=0,
        key="algo_benchmark",
    )

    # ============================================================
    # ########## END CUSTOMIZATION ZONE ##########
    # ============================================================

    try:
        df = get_stock_data(
            ticker,
            period=period,
            interval="1d",
            start=start_date,
            end=end_date,
        ).copy()

        if df.empty or len(df) < 10:
            st.warning("Insufficient market data available.")
            return

        # ============================================================
        # ########## MAKE CHANGES HERE: STRATEGY LOGIC ##########
        # ============================================================

        df = _compute_strategy_signals(df, strategy, params)
        df["Market_Return"] = df["Close"].pct_change().fillna(0.0)

        # Shift signal by 1 day to prevent look-ahead bias
        active_position = df["Signal"].shift(1).fillna(0.0)
        df["Position_Change"] = active_position.diff().fillna(active_position)
        turnover = df["Position_Change"].abs()
        tc_drag = turnover * (cost_bps / 10000.0)

        df["Strategy_Return"] = active_position * df["Market_Return"] - tc_drag

        df["Buy_Hold"], df["Buy_Hold_DD"] = compute_drawdown_series(df["Market_Return"])
        df["Strategy"], df["Strategy_DD"] = compute_drawdown_series(df["Strategy_Return"])

        # ============================================================
        # ########## END CUSTOMIZATION ZONE ##########
        # ============================================================

        strat_metrics = compute_performance_metrics(df["Strategy_Return"])
        bh_metrics = compute_performance_metrics(df["Market_Return"])

        buys = df[df["Position_Change"] == 1]
        sells = df[df["Position_Change"] == -1]
        n_trades = int(len(buys) + len(sells))

        trade_returns = []
        buy_dates = list(buys.index)
        sell_dates = list(sells.index)
        for idx_b, b_dt in enumerate(buy_dates):
            exit_dt = sell_dates[idx_b] if idx_b < len(sell_dates) else df.index[-1]
            entry_px = df.loc[b_dt, "Close"]
            exit_px = df.loc[exit_dt, "Close"]
            trade_returns.append((exit_px / entry_px) - 1.0)
        win_rate = (
            (sum(r > 0 for r in trade_returns) / len(trade_returns)) * 100.0
            if trade_returns
            else 0.0
        )

        last_sig = int(df["Signal"].iloc[-1])
        prev_sig = int(df["Signal"].iloc[-2]) if len(df) > 1 else last_sig
        if last_sig == 1 and prev_sig == 0:
            algo_action = "BUY"
            algo_reason = f"Fresh {strategy} bullish entry signal on latest bar"
        elif last_sig == 1:
            algo_action = "BUY / HOLD LONG"
            algo_reason = f"{strategy} remains in an active long position"
        elif last_sig == 0 and prev_sig == 1:
            algo_action = "SELL"
            algo_reason = f"Fresh {strategy} exit/sell signal triggered on latest bar"
        else:
            algo_action = "HOLD (Cash / Flat)"
            algo_reason = f"No active entry trigger under {strategy}"

        render_action_banner(algo_action, rationale=algo_reason, label=f"{selected_bank} Strategy Action")

        if persona == "Quant analyst":
            q_params = {
                "Bank / Ticker": f"{selected_bank} ({ticker})",
                "Strategy": strategy,
                "Cost (one-way)": f"{cost_bps} bps",
                "Execution Lag": "1 bar (no look-ahead)",
                "Risk-Free Rate": f"{DEFAULT_RISK_FREE_RATE * 100:.2f}%",
                "Observations": len(df),
            }
            for pk, pv in params.items():
                q_params[pk] = pv
            render_quant_params(persona, q_params)

        if persona == "Retail investor":
            cur_sig = "In Position (BUY)" if int(df["Signal"].iloc[-1]) == 1 else "Flat (OUT)"
            render_retail_verdict(
                persona,
                valuation=f"Strategy vs B&H: {strat_metrics['total_return'] - bh_metrics['total_return']:+.1f}%",
                trend=f"Latest Signal: {cur_sig}",
                risk=f"Max Drawdown {strat_metrics['max_drawdown']:.1f}% ({strat_metrics['annual_volatility']:.1f}% vol)",
                summary=f"{strategy} logged {n_trades} signal changes with {win_rate:.0f}% trade win rate. Expand Advanced for trade log and parameter heatmap.",
            )

        kpi_cols = st.columns(5)
        kpi_cols[0].metric(
            "Strategy Return",
            f"{strat_metrics['total_return']:.2f}%",
            f"{strat_metrics['total_return'] - bh_metrics['total_return']:+.2f}% vs B&H",
        )
        kpi_cols[1].metric("Buy & Hold Return", f"{bh_metrics['total_return']:.2f}%")
        kpi_cols[2].metric("Strategy Sharpe", f"{strat_metrics['sharpe_ratio']:.2f}")
        kpi_cols[3].metric("Strategy Max Drawdown", f"{strat_metrics['max_drawdown']:.2f}%")
        kpi_cols[4].metric("Trades / Win Rate", f"{n_trades} / {win_rate:.0f}%")

        if persona == "Quant analyst":
            render_quant_extra_metrics(
                persona,
                strat_metrics,
                extra_items=[("Trade Win Rate", f"{win_rate:.1f}%"), ("Trades", str(n_trades))],
            )

        tab_signals, tab_perf, tab_trades, tab_heatmap = st.tabs(
            ["Signals & Price Chart", "Equity Curve & Drawdown", "Trade Log & Export", "Parameter Heatmap"]
        )

        with tab_signals:
            has_oscillator = strategy in ("RSI Mean Reversion", "MACD Crossover")
            if has_oscillator:
                fig = make_subplots(
                    rows=2,
                    cols=1,
                    shared_xaxes=True,
                    vertical_spacing=0.06,
                    row_heights=[0.68, 0.32],
                )
            else:
                fig = go.Figure()

            price_trace = go.Scatter(
                x=df.index,
                y=df["Close"],
                name="Closing Price",
                line=dict(color=COLOR_PALETTE[0], width=2.1),
            )
            buy_trace = go.Scatter(
                x=buys.index,
                y=buys["Close"],
                mode="markers",
                name="Buy",
                marker=dict(symbol="triangle-up", size=11, color="#34D399"),
            )
            sell_trace = go.Scatter(
                x=sells.index,
                y=sells["Close"],
                mode="markers",
                name="Sell",
                marker=dict(symbol="triangle-down", size=11, color="#FB7185"),
            )

            if has_oscillator:
                fig.add_trace(price_trace, row=1, col=1)
                fig.add_trace(buy_trace, row=1, col=1)
                fig.add_trace(sell_trace, row=1, col=1)

                if strategy == "RSI Mean Reversion":
                    fig.add_trace(
                        go.Scatter(
                            x=df.index,
                            y=df["RSI"],
                            name="RSI",
                            line=dict(color="#FBBF24", width=1.8),
                        ),
                        row=2,
                        col=1,
                    )
                    fig.add_hline(y=params["rsi_oversold"], line_dash="dash", line_color="#34D399", row=2, col=1)
                    fig.add_hline(y=params["rsi_overbought"], line_dash="dash", line_color="#FB7185", row=2, col=1)
                    fig.update_yaxes(title_text="RSI", row=2, col=1)
                else:
                    fig.add_trace(
                        go.Scatter(x=df.index, y=df["MACD"], name="MACD", line=dict(color="#38BDF8", width=1.6)),
                        row=2,
                        col=1,
                    )
                    fig.add_trace(
                        go.Scatter(x=df.index, y=df["MACD_Signal"], name="Signal", line=dict(color="#FBBF24", width=1.6)),
                        row=2,
                        col=1,
                    )
                    fig.add_trace(
                        go.Bar(x=df.index, y=df["MACD_Hist"], name="Histogram", marker_color="rgba(167,139,250,0.5)"),
                        row=2,
                        col=1,
                    )
                    fig.update_yaxes(title_text="MACD", row=2, col=1)
                fig.update_yaxes(title_text="Price (₹)", row=1, col=1)
            else:
                fig.add_trace(price_trace)
                fig.add_trace(
                    go.Scatter(
                        x=df.index,
                        y=df["Fast"],
                        name=df.attrs.get("fast_label", "Fast"),
                        line=dict(color="#34D399", width=1.6),
                    )
                )
                fig.add_trace(
                    go.Scatter(
                        x=df.index,
                        y=df["Slow"],
                        name=df.attrs.get("slow_label", "Slow"),
                        line=dict(color="#FBBF24", width=1.6),
                    )
                )
                fig.add_trace(buy_trace)
                fig.add_trace(sell_trace)

            style_plotly_figure(
                fig,
                title=f"{selected_bank} ({ticker}) — {strategy} Signals",
                yaxis_title=None if has_oscillator else "Price (₹)",
                height=560,
            )
            st.plotly_chart(fig, width="stretch")
            render_student_box(
                persona,
                "Green upward triangles mark simulated entry signals and red downward triangles mark exits. Signals execute on the next trading bar so there is no look-ahead bias.",
            )

        with tab_perf:
            perf_fig = go.Figure()
            perf_fig.add_trace(
                go.Scatter(
                    x=df.index,
                    y=df["Strategy"],
                    name=f"{strategy} (Net of {cost_bps} bps)",
                    line=dict(color="#34D399", width=2.4),
                )
            )
            perf_fig.add_trace(
                go.Scatter(
                    x=df.index,
                    y=df["Buy_Hold"],
                    name="Buy & Hold",
                    line=dict(color="#38BDF8", width=2.0),
                )
            )

            if benchmark_choice != "None":
                bench_df = get_stock_data(
                    BENCHMARK_OPTIONS[benchmark_choice],
                    period=period,
                    interval="1d",
                    start=start_date,
                    end=end_date,
                )
                bench_ret = bench_df["Close"].pct_change().reindex(df.index).fillna(0.0)
                bench_wealth, _ = compute_drawdown_series(bench_ret)
                perf_fig.add_trace(
                    go.Scatter(
                        x=bench_wealth.index,
                        y=bench_wealth,
                        name=benchmark_choice,
                        line=dict(color="#FBBF24", width=1.8, dash="dash"),
                    )
                )

            style_plotly_figure(
                perf_fig,
                title="Growth of 1 Unit of Capital",
                xaxis_title="Date",
                yaxis_title="Capital Value",
                height=420,
            )
            st.plotly_chart(perf_fig, width="stretch")

            dd_fig = go.Figure()
            dd_fig.add_trace(
                go.Scatter(
                    x=df.index,
                    y=df["Strategy_DD"],
                    name="Strategy Drawdown (%)",
                    line=dict(color="#34D399", width=1.8),
                )
            )
            dd_fig.add_trace(
                go.Scatter(
                    x=df.index,
                    y=df["Buy_Hold_DD"],
                    name="Buy & Hold Drawdown (%)",
                    line=dict(color="#FB7185", width=1.8, dash="dot"),
                )
            )
            style_plotly_figure(
                dd_fig,
                title="Drawdown Comparison (%)",
                xaxis_title="Date",
                yaxis_title="Drawdown (%)",
                height=310,
            )
            st.plotly_chart(dd_fig, width="stretch")
            render_student_box(
                persona,
                "Compare the green strategy curve against Buy & Hold. A good rule-based strategy either captures similar gains or sharply reduces drawdown during market sell-offs.",
            )

        with tab_trades:
            trades_df = df[df["Position_Change"] != 0][["Close", "Position_Change"]].copy()
            if trades_df.empty:
                st.info("No trades triggered in this period with the current parameters.")
            else:
                trades_df["Action"] = trades_df["Position_Change"].map({1.0: "BUY", -1.0: "SELL"})
                trades_df = trades_df[["Action", "Close"]].rename(columns={"Close": "Execution Close (₹)"})
                trades_df["Execution Close (₹)"] = trades_df["Execution Close (₹)"].round(2)
                st.dataframe(trades_df, width="stretch")

            render_download_button(
                df,
                f"{ticker}_{strategy.lower().replace(' ', '_')}_backtest.csv",
                label="Download Full Backtest CSV",
                key="dl_algo",
            )

        with tab_heatmap:
            if strategy in ("SMA Crossover", "EMA Crossover"):
                fast_grid = [5, 8, 12, 16, 21, 30]
                slow_grid = [25, 40, 60, 90, 120, 150]
                z_matrix = np.full((len(fast_grid), len(slow_grid)), np.nan)
                mkt_ret = df["Close"].pct_change().fillna(0.0)
                for i_f, f_w in enumerate(fast_grid):
                    for i_s, s_w in enumerate(slow_grid):
                        if f_w >= s_w:
                            continue
                        if strategy == "SMA Crossover":
                            sig = (df["Close"].rolling(f_w).mean() > df["Close"].rolling(s_w).mean()).astype(float)
                        else:
                            sig = (
                                df["Close"].ewm(span=f_w, adjust=False).mean()
                                > df["Close"].ewm(span=s_w, adjust=False).mean()
                            ).astype(float)
                        pos_s = sig.shift(1).fillna(0.0)
                        tc_s = pos_s.diff().fillna(pos_s).abs() * (cost_bps / 10000.0)
                        s_ret = pos_s * mkt_ret - tc_s
                        z_matrix[i_f, i_s] = round(compute_performance_metrics(s_ret)["sharpe_ratio"], 2)

                heat_df = pd.DataFrame(
                    z_matrix,
                    index=[f"Fast {w}" for w in fast_grid],
                    columns=[f"Slow {w}" for w in slow_grid],
                )
                fig_hm = px.imshow(
                    heat_df,
                    text_auto=".2f",
                    color_continuous_scale="RdYlGn",
                    aspect="auto",
                )
                style_plotly_figure(
                    fig_hm,
                    title=f"{strategy} Parameter Stability (Sharpe Ratio Grid, Net of {cost_bps} bps)",
                    xaxis_title="Slow Window",
                    yaxis_title="Fast Window",
                    height=430,
                )
                fig_hm.update_layout(hovermode="closest")
                st.plotly_chart(fig_hm, width="stretch")

            elif strategy == "RSI Mean Reversion":
                os_grid = [20, 25, 30, 35, 40]
                ob_grid = [60, 65, 70, 75, 80]
                z_matrix = np.full((len(os_grid), len(ob_grid)), np.nan)
                mkt_ret = df["Close"].pct_change().fillna(0.0)
                rsi_vals = compute_rsi(df["Close"], window=params["rsi_window"])
                for i_os, os_val in enumerate(os_grid):
                    for i_ob, ob_val in enumerate(ob_grid):
                        sig = pd.Series(0.0, index=df.index)
                        pos_flag = 0.0
                        for idx_r in range(len(df)):
                            rv = rsi_vals.iloc[idx_r]
                            if pd.notna(rv):
                                if rv < os_val:
                                    pos_flag = 1.0
                                elif rv > ob_val:
                                    pos_flag = 0.0
                            sig.iloc[idx_r] = pos_flag
                        pos_s = sig.shift(1).fillna(0.0)
                        tc_s = pos_s.diff().fillna(pos_s).abs() * (cost_bps / 10000.0)
                        s_ret = pos_s * mkt_ret - tc_s
                        z_matrix[i_os, i_ob] = round(compute_performance_metrics(s_ret)["sharpe_ratio"], 2)

                heat_df = pd.DataFrame(
                    z_matrix,
                    index=[f"Buy < {v}" for v in os_grid],
                    columns=[f"Exit > {v}" for v in ob_grid],
                )
                fig_hm = px.imshow(
                    heat_df,
                    text_auto=".2f",
                    color_continuous_scale="RdYlGn",
                    aspect="auto",
                )
                style_plotly_figure(
                    fig_hm,
                    title=f"RSI({params['rsi_window']}) Threshold Stability (Sharpe Ratio, Net of {cost_bps} bps)",
                    xaxis_title="Overbought Exit",
                    yaxis_title="Oversold Buy",
                    height=430,
                )
                fig_hm.update_layout(hovermode="closest")
                st.plotly_chart(fig_hm, width="stretch")
            else:
                st.info("Parameter grid heatmap is available for SMA Crossover, EMA Crossover, and RSI Mean Reversion.")

            render_student_box(
                persona,
                "The parameter heatmap checks whether good backtest results appear across a broad cluster of neighboring settings (robust) rather than a single isolated cell (overfit).",
            )

        if persona != "Bank analyst":
            st.caption(
                "Backtest executes on the bar following signal generation (no look-ahead bias) with configurable one-way transaction costs."
            )

    except Exception as e:
        st.error(f"Unable to run strategy: {e}")
