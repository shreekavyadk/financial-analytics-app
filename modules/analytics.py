import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.data import BANK_OPTIONS, BANK_SECTORS, BENCHMARK_OPTIONS, get_bank_fundamentals, get_multiple_stock_data
from utils.metrics import (
    DEFAULT_RISK_FREE_RATE,
    TRADING_DAYS_PER_YEAR,
    compute_bank_signal,
    compute_beta,
    compute_performance_metrics,
    compute_portfolio_var_es,
)
from utils.ui import (
    render_action_banner,
    render_bank_universe_selector,
    render_download_button,
    render_page_header,
    render_period_controls,
    render_quant_params,
    render_retail_verdict,
    render_student_box,
    style_plotly_figure,
)


def render(persona="All modules"):
    render_page_header(
        "Financial Analytics",
        "Compare normalized performance, return distributions, rolling volatility, correlations, market beta, and BUY/SELL/HOLD stances.",
    )

    # ============================================================
    # ########## MAKE CHANGES HERE: ASSET SELECTION ##########
    # ============================================================

    selected_assets = render_bank_universe_selector("analytics", default_preset="Balanced (2 PSU + 2 Private)", min_banks=1)
    benchmark_choice = st.selectbox(
        "Benchmark Index",
        ["None"] + list(BENCHMARK_OPTIONS.keys()),
        index=2,
        key="analytics_bench",
    )

    period, start_date, end_date, _ = render_period_controls("analytics", default_period="1y")

    # ============================================================
    # ########## END CUSTOMIZATION ZONE ##########
    # ============================================================

    if not selected_assets:
        st.info("Select at least one bank.")
        return

    tickers = [BANK_OPTIONS[asset] for asset in selected_assets]
    if benchmark_choice != "None":
        tickers = tickers + [BENCHMARK_OPTIONS[benchmark_choice]]

    try:
        prices = get_multiple_stock_data(
            tickers,
            period=period,
            start=start_date,
            end=end_date,
            use_readable_names=True,
        )

        if prices.empty:
            st.warning("No data available.")
            return

        prices = prices.dropna()
        returns = prices.pct_change().dropna()
        if returns.empty:
            st.warning("Not enough observations for the selected date range.")
            return

        bank_cols = [c for c in prices.columns if c in BANK_OPTIONS]
        normalized = (prices / prices.iloc[0]) * 100.0

        if persona == "Quant analyst":
            render_quant_params(
                persona,
                {
                    "Selected Banks": ", ".join(bank_cols),
                    "Benchmark": benchmark_choice,
                    "Rolling Vol Window": "21 trading days",
                    "Risk-Free Rate": f"{DEFAULT_RISK_FREE_RATE * 100:.2f}%",
                    "Observations": len(returns),
                },
            )

        bench_series = returns[benchmark_choice] if benchmark_choice in returns.columns else None
        fund_df = get_bank_fundamentals()
        fund_idx = fund_df.set_index("Bank") if not fund_df.empty else pd.DataFrame()
        stat_rows = []
        for bank_name in bank_cols:
            r = returns[bank_name]
            m = compute_performance_metrics(r)
            beta_val = compute_beta(r, bench_series) if bench_series is not None else np.nan
            pb = fund_idx.at[bank_name, "Price / Book"] if not fund_idx.empty and bank_name in fund_idx.index else np.nan
            roe = fund_idx.at[bank_name, "ROE (%)"] if not fund_idx.empty and bank_name in fund_idx.index else np.nan
            sig = compute_bank_signal(prices[bank_name], pb=pb, roe=roe)
            row_stat = {
                "Bank": bank_name,
                "Sector": BANK_SECTORS.get(bank_name, "PSU"),
                "Action": sig["action"],
                "Total Return (%)": round(m["total_return"], 2),
                "Ann. Return (%)": round(m["annual_return"], 2),
                "Ann. Volatility (%)": round(m["annual_volatility"], 2),
                "Sharpe": round(m["sharpe_ratio"], 2),
                "Max Drawdown (%)": round(m["max_drawdown"], 2),
                "Skewness": round(float(r.skew()), 2),
                "Kurtosis": round(float(r.kurtosis()), 2),
                "Beta": round(beta_val, 2) if not np.isnan(beta_val) else None,
            }
            if persona == "Quant analyst":
                row_stat["Sortino"] = round(m["sortino_ratio"], 2)
                row_stat["Win Rate (%)"] = round(m["win_rate"], 1)
            stat_rows.append(row_stat)
        stats_df = pd.DataFrame(stat_rows).set_index("Bank")

        eq_port_ret = returns[bank_cols].mean(axis=1)
        eq_port_var_es = compute_portfolio_var_es(eq_port_ret)
        buys = stats_df.index[stats_df["Action"] == "BUY"].tolist()
        sells = stats_df.index[stats_df["Action"] == "SELL"].tolist()
        render_action_banner(
            f"{len(buys)} BUY · {len(sells)} SELL",
            rationale=f"Equal-Wt Portfolio VaR 95%: {eq_port_var_es.get('hist_var_95', 0):.2f}%, ES 95%: {eq_port_var_es.get('hist_es_95', 0):.2f}%",
            label="Cross-Bank Analytics Signal",
        )

        if persona == "Retail investor":
            best_bank = stats_df["Total Return (%)"].idxmax()
            best_ret = stats_df.loc[best_bank, "Total Return (%)"]
            avg_vol = stats_df["Ann. Volatility (%)"].mean()
            val_text = "See Bank Screener for P/B & P/E"
            try:
                fdf = get_bank_fundamentals()
                sub = fdf[fdf["Bank"].isin(bank_cols)].dropna(subset=["Price / Book"])
                if not sub.empty:
                    val_text = f"Avg P/B {sub['Price / Book'].mean():.2f}x"
            except Exception:
                pass
            render_retail_verdict(
                persona,
                valuation=val_text,
                trend=f"Leader: {best_bank} ({best_ret:+.1f}%)",
                risk=f"Avg Volatility {avg_vol:.1f}%",
                summary="Normalized growth is shown below. Expand Advanced for volatility, correlation matrix, risk statistics, and seasonality.",
            )

        fig_norm = go.Figure()
        for col_name in normalized.columns:
            is_bench = col_name == benchmark_choice
            fig_norm.add_trace(
                go.Scatter(
                    x=normalized.index,
                    y=normalized[col_name],
                    name=col_name,
                    line=dict(
                        width=2 if is_bench else 2.3,
                        dash="dash" if is_bench else "solid",
                    ),
                )
            )
        style_plotly_figure(
            fig_norm,
            title="Normalized Price Performance (Base = 100)",
            xaxis_title="Date",
            yaxis_title="Indexed Price (Base 100)",
            height=480,
        )

        if persona == "Retail investor":
            st.plotly_chart(fig_norm, width="stretch")
            for start in range(0, len(bank_cols), 5):
                chunk = bank_cols[start : start + 5]
                summary_cols = st.columns(len(chunk))
                for ui_col, bank_name in zip(summary_cols, chunk):
                    m = compute_performance_metrics(returns[bank_name])
                    ui_col.metric(bank_name, f"₹{prices[bank_name].iloc[-1]:,.2f}", f"{m['total_return']:+.2f}% · {stats_df.at[bank_name, 'Action']}")
            with st.expander("Advanced: Risk Statistics, Correlation & Data Export", expanded=False):
                st.dataframe(stats_df, width="stretch")
                render_download_button(prices, "psu_bank_historical_prices.csv", "Download Historical Prices CSV", key="dl_analytics")
            return

        tab_norm, tab_vol, tab_corr, tab_season, tab_data = st.tabs(
            [
                "Normalized Performance",
                "Returns & Rolling Volatility",
                "Correlation & Risk Stats",
                "Seasonality & Calendar",
                "Data & Export",
            ]
        )

        with tab_norm:
            st.plotly_chart(fig_norm, width="stretch")
            render_student_box(
                persona,
                "Rebasing every bank to 100 on the first day lets you compare percentage growth fairly—regardless of whether a share costs ₹30 or ₹1,000.",
            )

            for start in range(0, len(bank_cols), 5):
                chunk = bank_cols[start : start + 5]
                summary_cols = st.columns(len(chunk))
                for ui_col, bank_name in zip(summary_cols, chunk):
                    m = compute_performance_metrics(returns[bank_name])
                    ui_col.metric(
                        f"{bank_name} ({BANK_SECTORS.get(bank_name, '')})",
                        f"₹{prices[bank_name].iloc[-1]:,.2f}",
                        f"{m['total_return']:+.2f}% · {stats_df.at[bank_name, 'Action']}",
                    )

        with tab_vol:
            fig_returns = px.line(
                returns[bank_cols] * 100.0,
                title="Daily Percentage Returns (%)",
                labels={"value": "Return (%)", "index": "Date", "variable": "Bank"},
            )
            style_plotly_figure(
                fig_returns,
                title="Daily Percentage Returns (%)",
                xaxis_title="Date",
                yaxis_title="Daily Return (%)",
                height=380,
            )
            st.plotly_chart(fig_returns, width="stretch")

            c_left, c_right = st.columns(2)
            with c_left:
                rolling_vol = (
                    returns[bank_cols].rolling(21).std() * np.sqrt(TRADING_DAYS_PER_YEAR) * 100.0
                )
                fig_rvol = px.line(
                    rolling_vol,
                    labels={"value": "Ann. Volatility (%)", "index": "Date", "variable": "Bank"},
                )
                style_plotly_figure(
                    fig_rvol,
                    title="21-Day Rolling Annualized Volatility (%)",
                    xaxis_title="Date",
                    yaxis_title="Volatility (%)",
                    height=380,
                )
                st.plotly_chart(fig_rvol, width="stretch")

            with c_right:
                melted = (returns[bank_cols] * 100.0).melt(
                    var_name="Bank",
                    value_name="Daily Return (%)",
                )
                fig_hist = px.histogram(
                    melted,
                    x="Daily Return (%)",
                    color="Bank",
                    barmode="overlay",
                    opacity=0.65,
                    nbins=45,
                )
                style_plotly_figure(
                    fig_hist,
                    title="Daily Return Distribution",
                    xaxis_title="Daily Return (%)",
                    yaxis_title="Frequency",
                    height=380,
                )
                fig_hist.update_layout(hovermode="closest")
                st.plotly_chart(fig_hist, width="stretch")

            render_student_box(
                persona,
                "Volatility spikes during market stress or earnings surprises (volatility clustering). The histogram shows how wide daily swings are and whether extreme negative days occur ('fat tails').",
            )

        with tab_corr:
            correlation = returns.corr()
            fig_corr = px.imshow(
                correlation,
                text_auto=".2f",
                color_continuous_scale="RdBu",
                zmin=-1,
                zmax=1,
            )
            style_plotly_figure(
                fig_corr,
                title="Daily Return Correlation Matrix",
                height=440,
            )
            fig_corr.update_layout(hovermode="closest")
            st.plotly_chart(fig_corr, width="stretch")

            render_student_box(
                persona,
                "Correlation ranges from -1 to +1. Values close to +1 mean two banks usually move together—limiting diversification benefits compared with combining less correlated assets.",
            )

            st.subheader("Return, Risk & Action Statistics")
            st.caption(
                f"Portfolio-level Equal-Weight Tail Risk — 95% VaR: {eq_port_var_es.get('hist_var_95', 0):.2f}%, "
                f"95% ES (CVaR): {eq_port_var_es.get('hist_es_95', 0):.2f}%."
            )
            st.dataframe(stats_df, width="stretch")
            render_student_box(
                persona,
                "Negative skewness or high kurtosis (>3) warns of occasional sharp drops. Portfolio-level VaR and ES measure combined portfolio tail risk rather than isolated single-stock swings.",
            )

        with tab_season:
            cal_bank = st.selectbox("Select Bank for Calendar Analysis", bank_cols, key="cal_bank")
            cal_prices = prices[cal_bank]
            cal_returns = returns[cal_bank] * 100.0

            monthly_prices = cal_prices.resample("ME").last()
            monthly_ret = monthly_prices.pct_change().dropna() * 100.0
            if not monthly_ret.empty:
                cal_df = pd.DataFrame(
                    {
                        "Year": monthly_ret.index.year,
                        "Month": monthly_ret.index.month,
                        "Return": monthly_ret.values,
                    }
                )
                month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
                pivot = cal_df.pivot(index="Year", columns="Month", values="Return")
                pivot.columns = [month_names[m - 1] for m in pivot.columns]

                fig_cal = px.imshow(
                    pivot,
                    text_auto=".1f",
                    color_continuous_scale="RdYlGn",
                    color_continuous_midpoint=0.0,
                    aspect="auto",
                )
                style_plotly_figure(
                    fig_cal,
                    title=f"{cal_bank} — Monthly Returns Heatmap (%)",
                    xaxis_title="Month",
                    yaxis_title="Year",
                    height=340,
                )
                fig_cal.update_layout(hovermode="closest")
                st.plotly_chart(fig_cal, width="stretch")

            dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
            dow_df = pd.DataFrame({"Day": cal_returns.index.day_name(), "Return": cal_returns.values})
            dow_summary = (
                dow_df.groupby("Day")["Return"]
                .agg(Mean_Return="mean", Win_Rate=lambda x: (x > 0).mean() * 100.0)
                .reindex(dow_order)
                .dropna()
            )
            c_dow, c_ext = st.columns([1.2, 1])
            with c_dow:
                fig_dow = px.bar(
                    dow_summary.reset_index(),
                    x="Day",
                    y="Mean_Return",
                    color="Mean_Return",
                    color_continuous_scale="RdYlGn",
                    color_continuous_midpoint=0.0,
                    hover_data={"Win_Rate": ":.1f"},
                )
                style_plotly_figure(
                    fig_dow,
                    title=f"{cal_bank} — Average Daily Return by Weekday (%)",
                    xaxis_title="Weekday",
                    yaxis_title="Mean Daily Return (%)",
                    height=340,
                )
                fig_dow.update_layout(hovermode="closest")
                st.plotly_chart(fig_dow, width="stretch")

            with c_ext:
                st.subheader("Best & Worst 5 Trading Days")
                best_5 = cal_returns.nlargest(5).rename("Return (%)").round(2).to_frame()
                best_5["Type"] = "Best"
                worst_5 = cal_returns.nsmallest(5).rename("Return (%)").round(2).to_frame()
                worst_5["Type"] = "Worst"
                extremes_df = pd.concat([best_5, worst_5])
                extremes_df.index = extremes_df.index.strftime("%Y-%m-%d")
                st.dataframe(extremes_df, width="stretch")

            render_student_box(
                persona,
                "Seasonality charts highlight whether certain calendar months or weekdays historically tended to be stronger or weaker—though past calendar patterns are never guaranteed to repeat.",
            )

        with tab_data:
            st.subheader("Price Descriptive Statistics")
            st.dataframe(prices.describe().round(2), width="stretch")

            st.subheader("Recent Closing Prices")
            st.dataframe(prices.tail(15).round(2), width="stretch")
            render_download_button(
                prices,
                "psu_bank_historical_prices.csv",
                label="Download Historical Prices CSV",
                key="dl_analytics",
            )

    except Exception as e:
        st.error(f"Unable to run analytics: {e}")
