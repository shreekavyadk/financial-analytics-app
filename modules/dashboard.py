import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from utils.data import (
    BANK_OPTIONS,
    BANK_SECTORS,
    PRIVATE_BANKS,
    PSU_BANKS,
    get_bank_fundamentals,
    get_multiple_stock_data,
)
from utils.metrics import (
    TRADING_DAYS_PER_YEAR,
    compute_bank_signal,
    compute_merton_credit_risk,
    compute_performance_metrics,
    compute_portfolio_credit_risk,
    compute_portfolio_var_es,
    compute_rsi,
)
from utils.ui import (
    render_action_banner,
    render_download_button,
    render_page_header,
    render_student_box,
    style_plotly_figure,
)


def render_closed_loop_dashboard(persona, persona_cfg, allowed_pages, navigate_cb, card_meta):
    """Render the unified Closed-Loop Investor Dashboard at the front of the app."""
    render_page_header(
        persona_cfg["home_title"],
        persona_cfg["home_subtitle"],
        badge=persona_cfg["badge"],
    )

    # Closed-Loop Workflow Navigation Ribbon
    st.markdown("**Closed-Loop Investor Workflow**")
    loop_steps = [
        ("1. Screen & Signal", "Bank Screener & Scanner", "Identify BUY / SELL / HOLD banks"),
        ("2. Model & Validate", "VAR & VECM Modelling", "Check cointegration & volatility"),
        ("3. Build & Hedge", "Portfolio Analysis", "Long-Only, Short Sell & Long Put"),
        ("4. Market & Credit Risk", "Efficient Frontier & Monte Carlo", "Portfolio VaR, ES & Merton PD"),
        ("5. Execute & Monitor", "Algorithmic Trading", "Backtest & loop back to Step 1"),
    ]
    step_cols = st.columns(5)
    for col_ui, (step_title, target_page, step_desc) in zip(step_cols, loop_steps):
        with col_ui:
            st.markdown(
                f'<div class="fina-card"><h3>{step_title}</h3><p>{step_desc}</p></div>',
                unsafe_allow_html=True,
            )
            if target_page in allowed_pages:
                st.button(
                    f"Go: {target_page.split(' ')[0]}",
                    key=f"loop_jump_{target_page}",
                    width="stretch",
                    on_click=navigate_cb,
                    args=(target_page,),
                )
            else:
                st.caption("Available in All modules")

    # Universe combination filter for the front dashboard
    u_col1, u_col2 = st.columns([1.4, 2.6])
    with u_col1:
        universe_filter = st.radio(
            "Dashboard Universe",
            ["All 13 Banks", "5 PSU Banks", "8 Private Banks"],
            horizontal=True,
            key="dash_universe_filter",
        )
    if universe_filter == "5 PSU Banks":
        dash_banks = list(PSU_BANKS)
    elif universe_filter == "8 Private Banks":
        dash_banks = list(PRIVATE_BANKS)
    else:
        dash_banks = list(BANK_OPTIONS.keys())

    with u_col2:
        st.caption(
            f"Tracking **{len(dash_banks)} banks** ({sum(BANK_SECTORS[b] == 'PSU' for b in dash_banks)} PSU, "
            f"{sum(BANK_SECTORS[b] == 'Private' for b in dash_banks)} Private). Switch combinations here or inside any module."
        )

    try:
        with st.spinner("Computing live signals, portfolio risk, and Merton credit metrics..."):
            fund_df = get_bank_fundamentals()
            tickers = [BANK_OPTIONS[b] for b in dash_banks]
            prices = get_multiple_stock_data(tickers, period="1y", use_readable_names=True).dropna(how="all")

        fund_idx = fund_df.set_index("Bank") if not fund_df.empty else pd.DataFrame()
        returns_df = prices[dash_banks].pct_change().dropna()
        equal_w = np.array([1.0 / len(dash_banks)] * len(dash_banks))
        port_returns = returns_df.dot(equal_w)
        port_perf = compute_performance_metrics(port_returns)
        port_risk = compute_portfolio_var_es(port_returns)

        board_rows = []
        credit_rows = []
        for bank in dash_banks:
            px_series = prices[bank].dropna() if bank in prices.columns else pd.Series(dtype=float)
            ret_series = px_series.pct_change().dropna()
            latest_px = float(px_series.iloc[-1]) if not px_series.empty else np.nan
            prev_px = float(px_series.iloc[-2]) if len(px_series) > 1 else latest_px
            chg_1d = ((latest_px / prev_px) - 1.0) * 100.0 if prev_px and pd.notna(latest_px) else np.nan
            perf_b = compute_performance_metrics(ret_series)
            rsi_val = float(compute_rsi(px_series, 14).iloc[-1]) if len(px_series) >= 15 else np.nan

            pb = fund_idx.at[bank, "Price / Book"] if not fund_idx.empty and bank in fund_idx.index else np.nan
            pe = fund_idx.at[bank, "Trailing P/E"] if not fund_idx.empty and bank in fund_idx.index else np.nan
            roe = fund_idx.at[bank, "ROE (%)"] if not fund_idx.empty and bank in fund_idx.index else np.nan
            mcap = fund_idx.at[bank, "Market Cap (₹ Cr)"] if not fund_idx.empty and bank in fund_idx.index else np.nan
            debt = fund_idx.at[bank, "Total Debt (₹ Cr)"] if not fund_idx.empty and bank in fund_idx.index and "Total Debt (₹ Cr)" in fund_idx.columns else np.nan

            sig = compute_bank_signal(px_series, pb=pb, roe=roe, rsi_val=rsi_val)
            eq_vol = perf_b["annual_volatility"] / 100.0
            merton = compute_merton_credit_risk(mcap, debt, eq_vol)
            pd_val = merton["pd_pct"] if merton else np.nan

            if merton:
                credit_rows.append(
                    {
                        "Bank": bank,
                        "1Y PD (%)": merton["pd_pct"],
                        "Expected Loss (%)": merton["expected_loss_pct"],
                        "Distance-to-Default": merton["distance_to_default"],
                        "Credit Spread (bps)": merton["credit_spread_bps"],
                    }
                )

            board_rows.append(
                {
                    "Bank": bank,
                    "Sector": BANK_SECTORS.get(bank, "PSU"),
                    "Price (₹)": round(latest_px, 2) if pd.notna(latest_px) else None,
                    "1D (%)": round(chg_1d, 2) if pd.notna(chg_1d) else None,
                    "1Y Return (%)": round(perf_b["total_return"], 2),
                    "Ann. Vol (%)": round(perf_b["annual_volatility"], 2),
                    "P/B": round(float(pb), 2) if pd.notna(pb) else None,
                    "P/E": round(float(pe), 2) if pd.notna(pe) else None,
                    "1Y Credit PD (%)": pd_val if pd.notna(pd_val) else None,
                    "Action": sig["action"],
                    "Strategy Rationale": sig["reason"],
                }
            )

        board_df = pd.DataFrame(board_rows).set_index("Bank")
        credit_df = pd.DataFrame(credit_rows).set_index("Bank") if credit_rows else pd.DataFrame()
        port_credit = compute_portfolio_credit_risk(equal_w, credit_df) if not credit_df.empty else {}

        n_buy = int((board_df["Action"] == "BUY").sum())
        n_hold = int((board_df["Action"] == "HOLD").sum())
        n_sell = int((board_df["Action"] == "SELL").sum())

        top_buys = board_df[board_df["Action"] == "BUY"].sort_values("1Y Return (%)", ascending=False).index.tolist()
        top_sells = board_df[board_df["Action"] == "SELL"].sort_values("1Y Return (%)").index.tolist()
        render_action_banner(
            f"{n_buy} BUY · {n_hold} HOLD · {n_sell} SELL",
            rationale=f"Top BUY: {', '.join(top_buys[:3]) if top_buys else 'None'} | Review/SELL: {', '.join(top_sells[:3]) if top_sells else 'None'}",
            label="Portfolio Universe Action Summary",
        )

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Equal-Wt 1Y Return", f"{port_perf['total_return']:.2f}%", f"Sharpe {port_perf['sharpe_ratio']:.2f}")
        k2.metric("Portfolio VaR (95%, 1D)", f"{port_risk.get('hist_var_95', 0.0):.2f}%")
        k3.metric("Portfolio ES / CVaR (95%)", f"{port_risk.get('hist_es_95', 0.0):.2f}%")
        k4.metric(
            "Portfolio Avg 1Y Credit PD",
            f"{port_credit.get('portfolio_pd_pct', 0.0):.3f}%" if port_credit else "N/A",
            f"DD {port_credit.get('portfolio_dd', 0.0):.2f}" if port_credit else None,
        )
        k5.metric("Signal Split (B/H/S)", f"{n_buy} / {n_hold} / {n_sell}")

        st.subheader("Live Bank Action Board (Signals, Valuation, Volatility & Credit Risk)")
        st.dataframe(board_df, width="stretch")

        c_chart, c_dl = st.columns([3, 1])
        with c_chart:
            fig_bar = px.bar(
                board_df.reset_index(),
                x="Bank",
                y="1Y Return (%)",
                color="Action",
                color_discrete_map={"BUY": "#34D399", "HOLD": "#FBBF24", "SELL": "#FB7185"},
                hover_data=["Sector", "P/B", "Ann. Vol (%)", "1Y Credit PD (%)"],
            )
            style_plotly_figure(
                fig_bar,
                title=f"1-Year Return & Investor Action Across {universe_filter}",
                xaxis_title="Bank",
                yaxis_title="1Y Return (%)",
                height=340,
            )
            fig_bar.update_layout(hovermode="closest")
            st.plotly_chart(fig_bar, width="stretch")
        with c_dl:
            st.markdown("#### Quick Export")
            st.caption("Download the live 13-bank screening, BUY/SELL/HOLD signals, and credit PD snapshot.")
            render_download_button(board_df, "investopedia_action_board.csv", "Download Action Board CSV", key="dl_dash_board")

        render_student_box(
            persona,
            "This front dashboard closes the investor loop: start by checking BUY/SELL/HOLD signals across the 5 PSU and 8 Private banks, "
            "validate drivers with VAR/VECM/ARDL/GARCH, build hedged or long/short portfolios, and check Portfolio VaR, Expected Shortfall, and Credit PD before executing.",
        )

    except Exception as e:
        st.warning(f"Live dashboard summary unavailable: {e}")

    st.subheader("Your Workspace Modules")
    module_pages = [p for p in allowed_pages if p != "Home"]
    cards = [card_meta[p] + (p,) for p in module_pages if p in card_meta]

    for row_start in range(0, len(cards), 3):
        cols = st.columns(3)
        for col, (title, desc, btn_key, target) in zip(cols, cards[row_start : row_start + 3]):
            with col:
                st.markdown(
                    f'<div class="fina-card"><h3>{title}</h3><p>{desc}</p></div>',
                    unsafe_allow_html=True,
                )
                st.button(
                    f"Open {target}",
                    key=btn_key,
                    width="stretch",
                    on_click=navigate_cb,
                    args=(target,),
                )
