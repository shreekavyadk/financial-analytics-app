from datetime import datetime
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
from utils.loop import (
    build_order_ticket,
    compute_consensus_board,
    evaluate_active_portfolio,
    init_investor_loop,
    set_loop_portfolio,
)
from utils.ui import (
    render_action_banner,
    render_download_button,
    render_page_header,
    render_risk_gate_banner,
    render_student_box,
    style_plotly_figure,
)


def _jump_to_step(target_page, allowed_pages):
    if target_page not in allowed_pages:
        st.session_state["persona"] = "All modules"
        st.query_params["role"] = "all"
    st.session_state["nav_page"] = target_page


def render_closed_loop_dashboard(persona, persona_cfg, allowed_pages, navigate_cb, card_meta):
    """Render the unified stateful Closed-Loop Investor Dashboard at the front of the app."""
    loop = init_investor_loop()

    render_page_header(
        persona_cfg["home_title"],
        persona_cfg["home_subtitle"],
        badge=persona_cfg["badge"],
    )

    # 5-Stage Closed-Loop Navigation Ribbon (no dead-ends for any persona)
    st.markdown("**Closed-Loop Investor Workflow**")
    loop_steps = [
        ("1. Screen & Signal", "Bank Screener & Scanner", "Screen 13 banks & BUY/SELL/HOLD"),
        ("2. Model & Validate", "VAR & VECM Modelling", "Feed VAR/VECM & GARCH into consensus"),
        ("3. Build & Hedge", "Portfolio Analysis", "Long-Only, Short Sell & Long Put"),
        ("4. Risk & Credit Gate", "Efficient Frontier & Monte Carlo", "Check Portfolio VaR, ES & Merton PD"),
        ("5. Execute & Monitor", "Algorithmic Trading", "Backtest, execute & rebalance loop"),
    ]
    step_cols = st.columns(5)
    for col_ui, (step_title, target_page, step_desc) in zip(step_cols, loop_steps):
        with col_ui:
            st.markdown(
                f'<div class="fina-card"><h3>{step_title}</h3><p>{step_desc}</p></div>',
                unsafe_allow_html=True,
            )
            btn_label = (
                f"Open {target_page.split(' ')[0]}"
                if target_page in allowed_pages
                else f"Open ({target_page.split(' ')[0]} · All)"
            )
            st.button(
                btn_label,
                key=f"loop_jump_{target_page}",
                width="stretch",
                on_click=_jump_to_step,
                args=(target_page, allowed_pages),
            )

    # Investor Mandate & Risk Budget Controls
    m1, m2, m3, m4 = st.columns([1.6, 1.0, 1.0, 1.0])
    with m1:
        universe_choice = st.radio(
            "Universe Preset",
            ["All 13 Banks", "5 PSU Banks", "8 Private Banks", "Keep Custom Loop"],
            index=0 if set(loop["selected_banks"]) == set(BANK_OPTIONS.keys()) else 3,
            horizontal=True,
            key="dash_universe_radio",
        )
    with m2:
        capital_inr = st.number_input(
            "Portfolio Capital (₹)",
            min_value=50_000,
            max_value=500_000_000,
            value=int(round(loop["capital_inr"])),
            step=50_000,
            key="dash_capital_inr",
        )
    with m3:
        max_var_pct = st.slider(
            "Max Daily 95% VaR (%)",
            1.0,
            6.0,
            float(loop["max_var_95_pct"]),
            step=0.25,
            key="dash_max_var",
        )
    with m4:
        max_pd_pct = st.slider(
            "Max Portfolio 1Y PD (%)",
            0.25,
            5.0,
            float(loop["max_pd_pct"]),
            step=0.25,
            key="dash_max_pd",
        )

    loop["capital_inr"] = float(capital_inr)
    loop["max_var_95_pct"] = float(max_var_pct)
    loop["max_pd_pct"] = float(max_pd_pct)

    if universe_choice == "All 13 Banks":
        target_universe = list(BANK_OPTIONS.keys())
    elif universe_choice == "5 PSU Banks":
        target_universe = list(PSU_BANKS)
    elif universe_choice == "8 Private Banks":
        target_universe = list(PRIVATE_BANKS)
    else:
        target_universe = list(loop["selected_banks"]) or list(BANK_OPTIONS.keys())

    if set(target_universe) != set(loop["selected_banks"]):
        n_u = len(target_universe)
        set_loop_portfolio(
            {b: 1.0 / n_u for b in target_universe},
            "Long-Only",
            f"Equal Weight ({universe_choice})",
        )
        loop = init_investor_loop()

    dash_banks = loop["selected_banks"]
    st.caption(
        f"Active Loop Portfolio: **{loop['strategy_label']}** ({loop['strategy_family']}) across **{len(dash_banks)} banks** "
        f"({sum(BANK_SECTORS[b] == 'PSU' for b in dash_banks)} PSU, {sum(BANK_SECTORS[b] == 'Private' for b in dash_banks)} Private)."
    )

    try:
        with st.spinner("Evaluating unified consensus signals, portfolio VaR/ES, and Merton credit risk..."):
            fund_df = get_bank_fundamentals()
            all_tickers = [BANK_OPTIONS[b] for b in BANK_OPTIONS.keys()]
            prices_all = get_multiple_stock_data(all_tickers, period="1y", use_readable_names=True).dropna(how="all")

        board_all_df, credit_all_df = compute_consensus_board(prices_all, fund_df, loop)
        board_df = board_all_df.loc[[b for b in dash_banks if b in board_all_df.index]]
        eval_res = evaluate_active_portfolio(prices_all[dash_banks], credit_all_df, loop)

        if eval_res is None:
            st.warning("Not enough price observations to evaluate the active portfolio.")
            return

        perf = eval_res["perf"]
        var_es = eval_res["var_es"]
        port_credit = eval_res["port_credit"]
        gate_status = eval_res["gate_status"]

        # Quick Loop Actions (rebalance to Consensus or add Protective Long Put)
        qa1, qa2, qa3 = st.columns(3)
        with qa1:
            if st.button("Tilt Active Portfolio to Consensus BUY", key="btn_dash_tilt_buy", width="stretch"):
                buy_banks = board_df.index[board_df["Action"] == "BUY"].tolist()
                if not buy_banks:
                    buy_banks = board_df.sort_values("Consensus Score", ascending=False).index[:4].tolist()
                scores = board_df.loc[buy_banks, "Consensus Score"].clip(lower=1).values.astype(float)
                w_new = {b: float(s / scores.sum()) if b in buy_banks else 0.0 for b in dash_banks}
                set_loop_portfolio(w_new, "Long-Only", "Consensus BUY Tilted", sync_widget=True)
                st.rerun()
        with qa2:
            if st.button("Apply 95% Protective Long Put Hedge", key="btn_dash_apply_put", width="stretch"):
                set_loop_portfolio(
                    eval_res["weights"],
                    "Protective Long Put (Tail Hedge)",
                    f"{loop['strategy_label'].replace(' + 95% Put', '')} + 95% Put",
                    put_strike_pct=0.95,
                    put_tenor=21,
                    sync_widget=True,
                )
                st.rerun()
        with qa3:
            if st.button("Reset to Equal Weight (Long-Only)", key="btn_dash_reset_eq", width="stretch"):
                n_u = len(dash_banks)
                set_loop_portfolio({b: 1.0 / n_u for b in dash_banks}, "Long-Only", "Equal Weight", sync_widget=True)
                st.rerun()

        render_risk_gate_banner(
            gate_status,
            breach_reasons=eval_res["breach_reasons"],
            extra_note=f"Portfolio 95% VaR: {var_es.get('hist_var_95', 0):.2f}% | ES: {var_es.get('hist_es_95', 0):.2f}% | 1Y Credit PD: {port_credit.get('portfolio_pd_pct', 0):.3f}%",
        )

        if eval_res["non_fno_shorts"]:
            st.warning(
                "NSE Execution Note: Short positions on "
                + ", ".join(eval_res["non_fno_shorts"])
                + " require SLB or a Nifty Bank hedge (these banks are cash-segment only)."
            )

        n_buy = int((board_df["Action"] == "BUY").sum())
        n_hold = int((board_df["Action"] == "HOLD").sum())
        n_sell = int((board_df["Action"] == "SELL").sum())
        top_buys = board_df[board_df["Action"] == "BUY"].sort_values("Consensus Score", ascending=False).index.tolist()
        top_sells = board_df[board_df["Action"] == "SELL"].sort_values("Consensus Score").index.tolist()

        render_action_banner(
            f"{n_buy} BUY · {n_hold} HOLD · {n_sell} SELL",
            rationale=f"Top BUY: {', '.join(top_buys[:3]) if top_buys else 'None'} | Review/SELL: {', '.join(top_sells[:3]) if top_sells else 'None'}",
            label="Multi-Model Consensus",
        )

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Active Portfolio 1Y Return", f"{perf['total_return']:.2f}%", f"Sharpe {perf['sharpe_ratio']:.2f}")
        k2.metric("Portfolio VaR (95%, 1D)", f"{var_es.get('hist_var_95', 0.0):.2f}%", f"Limit -{max_var_pct:.2f}%", delta_color="off")
        k3.metric("Portfolio ES / CVaR (95%)", f"{var_es.get('hist_es_95', 0.0):.2f}%")
        k4.metric(
            "Portfolio 1Y Credit PD",
            f"{port_credit.get('portfolio_pd_pct', 0.0):.3f}%" if port_credit else "N/A",
            f"DD {port_credit.get('portfolio_dd', 0.0):.2f}σ" if port_credit else None,
        )
        k5.metric("Risk Gate Status", gate_status, f"{len(loop.get('current_holdings', {}))} held positions", delta_color="off")

        tab_board, tab_ticket = st.tabs(
            ["1. Unified Consensus Action Board", "2. Executable Order & Rebalance Ticket"]
        )

        with tab_board:
            st.dataframe(board_df, width="stretch")
            c_chart, c_dl = st.columns([3, 1])
            with c_chart:
                fig_bar = px.bar(
                    board_df.reset_index(),
                    x="Bank",
                    y="1Y Return (%)",
                    color="Action",
                    color_discrete_map={"BUY": "#34D399", "HOLD": "#FBBF24", "SELL": "#FB7185"},
                    hover_data=["Sector", "P/B", "Ann. Vol (%)", "1Y Credit PD (%)", "Consensus Score"],
                )
                style_plotly_figure(
                    fig_bar,
                    title="1-Year Return & Unified Consensus Action",
                    xaxis_title="Bank",
                    yaxis_title="1Y Return (%)",
                    height=340,
                )
                fig_bar.update_layout(hovermode="closest")
                st.plotly_chart(fig_bar, width="stretch")
            with c_dl:
                st.markdown("#### Export Signals")
                st.caption("Download consensus scores, BUY/SELL/HOLD calls, and Merton PD.")
                render_download_button(board_df, "investopedia_consensus_board.csv", "Download Consensus CSV", key="dl_dash_board")

        with tab_ticket:
            ticket_df = build_order_ticket(prices_all, board_all_df, loop)
            if not ticket_df.empty:
                st.dataframe(ticket_df, width="stretch")
                ex1, ex2, ex3 = st.columns([1.4, 1.4, 1.2])
                with ex1:
                    if st.button("Execute / Lock Target Shares into Holdings", key="btn_exec_loop", width="stretch"):
                        loop["current_holdings"] = {
                            bank: float(ticket_df.at[bank, "Target Shares"])
                            for bank in ticket_df.index
                        }
                        loop["last_executed_at"] = datetime.now().strftime("%Y-%m-%d %H:%M")
                        st.rerun()
                with ex2:
                    if st.button("Clear Simulated Holdings (Reset to Cash)", key="btn_clear_holdings", width="stretch"):
                        loop["current_holdings"] = {}
                        loop["last_executed_at"] = None
                        st.rerun()
                with ex3:
                    render_download_button(ticket_df, "investopedia_order_ticket.csv", "Download Order Ticket CSV", key="dl_order_ticket")

                if loop.get("last_executed_at"):
                    st.success(f"Holdings locked at {loop['last_executed_at']}. Any new weight or strategy change now computes exact rebalance deltas.")
            else:
                st.info("Select at least one bank to generate an order ticket.")

        render_student_box(
            persona,
            "This closed-loop dashboard connects every stage: Consensus combines trend/valuation, volatility, Merton credit PD, and any VAR/VECM or ARDL runs. "
            "Your active portfolio strategy (Long-Only, Short Selling, or Protective Long Put) is checked against your VaR and Credit PD Risk Gate, then converted into exact ₹/share rebalance orders.",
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
