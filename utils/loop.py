import numpy as np
import pandas as pd
import streamlit as st

from utils.data import BANK_OPTIONS, BANK_SECTORS, FNO_ELIGIBLE_BANKS
from utils.metrics import (
    TRADING_DAYS_PER_YEAR,
    compute_bank_signal,
    compute_merton_credit_risk,
    compute_performance_metrics,
    compute_portfolio_credit_risk,
    compute_portfolio_var_es,
    compute_protective_put_overlay,
    compute_rsi,
)


def init_investor_loop():
    """Initialize and return the shared closed-loop investor state in st.session_state."""
    all_banks = list(BANK_OPTIONS.keys())
    if "investor_loop" not in st.session_state:
        n = len(all_banks)
        st.session_state["investor_loop"] = {
            "capital_inr": 1_000_000.0,
            "max_var_95_pct": 2.5,
            "max_pd_pct": 1.5,
            "selected_banks": list(all_banks),
            "strategy_family": "Long-Only",
            "strategy_label": "Equal Weight (Initial)",
            "weights": {b: 1.0 / n for b in all_banks},
            "put_strike_pct": 0.95,
            "put_tenor": 21,
            "current_holdings": {},  # {bank: shares_float}
            "model_signals": {},     # {"var_vecm": {bank: action}, "ardl": {bank: action}}
            "last_executed_at": None,
        }
    return st.session_state["investor_loop"]


def set_loop_portfolio(weights_dict, strategy_family, strategy_label, put_strike_pct=0.95, put_tenor=21, sync_widget=False):
    """Update the shared active portfolio weights and strategy in investor_loop."""
    loop = init_investor_loop()
    loop["weights"] = {k: float(v) for k, v in weights_dict.items()}
    loop["selected_banks"] = list(weights_dict.keys())
    loop["strategy_family"] = strategy_family
    loop["strategy_label"] = strategy_label
    loop["put_strike_pct"] = float(put_strike_pct)
    loop["put_tenor"] = int(put_tenor)
    st.session_state["loop_banks"] = list(weights_dict.keys())
    st.session_state["loop_portfolio_weights"] = dict(loop["weights"])
    st.session_state["loop_portfolio_strategy"] = strategy_family
    if sync_widget:
        st.session_state["port_strategy_family"] = strategy_family


def record_model_signals(model_key, bank_actions):
    """Store explicit BUY/SELL/HOLD signals from VAR/VECM or ARDL for Dashboard consensus."""
    loop = init_investor_loop()
    existing = loop.setdefault("model_signals", {})
    existing[model_key] = dict(bank_actions)


def compute_consensus_board(prices, fund_df, loop_state):
    """Build unified multi-pillar BUY / SELL / HOLD consensus + Merton PD + F&O feasibility."""
    fund_idx = fund_df.set_index("Bank") if not fund_df.empty else pd.DataFrame()
    model_sigs = loop_state.get("model_signals", {})
    var_vecm_sigs = model_sigs.get("var_vecm", {})
    ardl_sigs = model_sigs.get("ardl", {})

    rows = []
    credit_rows = []
    for bank in prices.columns:
        if bank not in BANK_OPTIONS:
            continue
        px = prices[bank].dropna()
        if px.empty:
            continue
        ret = px.pct_change().dropna()
        latest_px = float(px.iloc[-1])
        prev_px = float(px.iloc[-2]) if len(px) > 1 else latest_px
        chg_1d = ((latest_px / prev_px) - 1.0) * 100.0 if prev_px else 0.0
        perf = compute_performance_metrics(ret)
        rsi_val = float(compute_rsi(px, 14).iloc[-1]) if len(px) >= 15 else np.nan

        pb = fund_idx.at[bank, "Price / Book"] if not fund_idx.empty and bank in fund_idx.index else np.nan
        pe = fund_idx.at[bank, "Trailing P/E"] if not fund_idx.empty and bank in fund_idx.index else np.nan
        roe = fund_idx.at[bank, "ROE (%)"] if not fund_idx.empty and bank in fund_idx.index else np.nan
        mcap = fund_idx.at[bank, "Market Cap (₹ Cr)"] if not fund_idx.empty and bank in fund_idx.index else np.nan
        debt = (
            fund_idx.at[bank, "Total Debt (₹ Cr)"]
            if not fund_idx.empty and bank in fund_idx.index and "Total Debt (₹ Cr)" in fund_idx.columns
            else np.nan
        )

        # Pillar 1: Trend & Valuation
        base_sig = compute_bank_signal(px, pb=pb, roe=roe, rsi_val=rsi_val)
        consensus_score = base_sig["score"]

        # Pillar 2: Volatility Regime (21D vol vs 1Y vol)
        vol_21 = float(ret.rolling(21).std().iloc[-1] * np.sqrt(TRADING_DAYS_PER_YEAR) * 100.0) if len(ret) >= 21 else perf["annual_volatility"]
        vol_1y = perf["annual_volatility"]
        if vol_21 <= vol_1y * 1.15:
            consensus_score += 1
        elif vol_21 >= vol_1y * 1.35:
            consensus_score -= 1

        # Pillar 3: Credit Solvency (Merton Structural PD)
        merton = compute_merton_credit_risk(mcap, debt, vol_1y / 100.0)
        pd_val = merton["pd_pct"] if merton else np.nan
        if merton:
            if pd_val < 0.5:
                consensus_score += 1
            elif pd_val >= 2.5:
                consensus_score -= 2
            credit_rows.append(
                {
                    "Bank": bank,
                    "1Y PD (%)": merton["pd_pct"],
                    "Expected Loss (%)": merton["expected_loss_pct"],
                    "Distance-to-Default": merton["distance_to_default"],
                    "Credit Spread (bps)": merton["credit_spread_bps"],
                }
            )

        # Pillar 4: Econometric Feedback (VAR/VECM & ARDL when run in Step 2)
        vv_act = var_vecm_sigs.get(bank)
        if vv_act == "BUY":
            consensus_score += 2
        elif vv_act == "SELL":
            consensus_score -= 2
        ardl_act = ardl_sigs.get(bank)
        if ardl_act and "BUY" in ardl_act:
            consensus_score += 1
        elif ardl_act and "SELL" in ardl_act:
            consensus_score -= 1

        if consensus_score >= 3:
            final_action = "BUY"
        elif consensus_score <= -1:
            final_action = "SELL"
        else:
            final_action = "HOLD"

        fno_ok = FNO_ELIGIBLE_BANKS.get(bank, False)
        exec_note = "NSE F&O (Direct Short/Put)" if fno_ok else "Cash Only (Use Nifty Bank Put Proxy)"

        rows.append(
            {
                "Bank": bank,
                "Sector": BANK_SECTORS.get(bank, "PSU"),
                "Price (₹)": round(latest_px, 2),
                "1D (%)": round(chg_1d, 2),
                "1Y Return (%)": round(perf["total_return"], 2),
                "Ann. Vol (%)": round(vol_1y, 2),
                "P/B": round(float(pb), 2) if pd.notna(pb) else None,
                "P/E": round(float(pe), 2) if pd.notna(pe) else None,
                "1Y Credit PD (%)": pd_val if pd.notna(pd_val) else None,
                "VAR/VECM": vv_act or "—",
                "Consensus Score": int(consensus_score),
                "Action": final_action,
                "NSE Execution": exec_note,
                "Rationale": base_sig["reason"],
            }
        )

    board_df = pd.DataFrame(rows).set_index("Bank")
    credit_df = pd.DataFrame(credit_rows).set_index("Bank") if credit_rows else pd.DataFrame()
    return board_df, credit_df


def evaluate_active_portfolio(prices, credit_df, loop_state):
    """Evaluate active loop portfolio (weights + strategy + hedge) and check Risk Gate limits."""
    weights_map = loop_state.get("weights", {})
    banks = [b for b in loop_state.get("selected_banks", []) if b in prices.columns]
    if not banks:
        banks = [b for b in prices.columns if b in BANK_OPTIONS]
    if not banks:
        return None

    w_raw = np.array([weights_map.get(b, 1.0 / len(banks)) for b in banks], dtype=float)
    if np.allclose(w_raw, 0.0):
        w_raw = np.array([1.0 / len(banks)] * len(banks))

    returns = prices[banks].pct_change().dropna()
    if returns.empty:
        return None

    base_ret = returns.dot(w_raw)
    strategy_family = loop_state.get("strategy_family", "Long-Only")
    put_info = None
    if strategy_family == "Protective Long Put (Tail Hedge)":
        port_ret, put_info = compute_protective_put_overlay(
            base_ret,
            strike_pct=loop_state.get("put_strike_pct", 0.95),
            tenor_days=loop_state.get("put_tenor", 21),
        )
    else:
        port_ret = base_ret

    perf = compute_performance_metrics(port_ret)
    var_es = compute_portfolio_var_es(port_ret)

    sub_credit = credit_df.loc[[b for b in banks if b in credit_df.index]] if not credit_df.empty else pd.DataFrame()
    sub_w = np.array([weights_map.get(b, 0.0) for b in sub_credit.index], dtype=float) if not sub_credit.empty else np.array([])
    port_credit = compute_portfolio_credit_risk(sub_w, sub_credit) if not sub_credit.empty else {}

    hist_var_95 = float(var_es.get("hist_var_95", 0.0))
    hist_es_95 = float(var_es.get("hist_es_95", 0.0))
    port_pd = float(port_credit.get("portfolio_pd_pct", 0.0))

    var_limit = float(loop_state.get("max_var_95_pct", 2.5))
    pd_limit = float(loop_state.get("max_pd_pct", 1.5))

    var_breach = abs(hist_var_95) > var_limit
    pd_breach = bool(port_credit) and (port_pd > pd_limit)
    gate_status = "BREACH" if (var_breach or pd_breach) else "PASS"

    breach_reasons = []
    if var_breach:
        breach_reasons.append(f"Daily 95% VaR ({abs(hist_var_95):.2f}%) exceeds {var_limit:.2f}% limit")
    if pd_breach:
        breach_reasons.append(f"Portfolio 1Y PD ({port_pd:.3f}%) exceeds {pd_limit:.2f}% limit")

    # Check if any shorted bank lacks NSE F&O eligibility
    non_fno_shorts = [b for b, w in zip(banks, w_raw) if w < -0.01 and not FNO_ELIGIBLE_BANKS.get(b, False)]

    return {
        "banks": banks,
        "weights": dict(zip(banks, w_raw)),
        "returns": port_ret,
        "perf": perf,
        "var_es": var_es,
        "port_credit": port_credit,
        "put_info": put_info,
        "gate_status": gate_status,
        "var_breach": var_breach,
        "pd_breach": pd_breach,
        "breach_reasons": breach_reasons,
        "non_fno_shorts": non_fno_shorts,
    }


def build_order_ticket(prices, board_df, loop_state):
    """Translate active weights and ₹ capital into actionable BUY / SELL / SHORT / COVER shares."""
    capital = float(loop_state.get("capital_inr", 1_000_000.0))
    weights_map = loop_state.get("weights", {})
    holdings = loop_state.get("current_holdings", {})
    strategy_family = loop_state.get("strategy_family", "Long-Only")
    banks = [b for b in loop_state.get("selected_banks", []) if b in prices.columns]

    ticket_rows = []
    for bank in banks:
        px = float(prices[bank].dropna().iloc[-1])
        w = float(weights_map.get(bank, 0.0))
        target_val = capital * w
        target_shares = int(round(target_val / px)) if px > 0 else 0
        cur_shares = int(round(holdings.get(bank, 0)))
        delta_shares = target_shares - cur_shares
        delta_val = delta_shares * px

        if delta_shares > 0:
            order_side = "COVER SHORT" if cur_shares < 0 and target_shares >= 0 else "BUY"
        elif delta_shares < 0:
            order_side = "SELL (SHORT)" if target_shares < 0 else "SELL / TRIM"
        else:
            order_side = "HOLD"

        fno_ok = FNO_ELIGIBLE_BANKS.get(bank, False)
        if target_shares < 0 and not fno_ok:
            exec_note = "Warning: Cash-only (use SLB or Nifty Bank put)"
        elif strategy_family == "Protective Long Put (Tail Hedge)":
            exec_note = "Direct Put (F&O)" if fno_ok else "Hedge via Nifty Bank Put"
        else:
            exec_note = "NSE F&O / Cash" if fno_ok else "NSE Cash Segment"

        consensus_act = board_df.at[bank, "Action"] if not board_df.empty and bank in board_df.index else "HOLD"
        ticket_rows.append(
            {
                "Bank": bank,
                "Price (₹)": round(px, 2),
                "Consensus": consensus_act,
                "Target Wt (%)": round(w * 100.0, 2),
                "Target Value (₹)": round(target_val, 0),
                "Target Shares": target_shares,
                "Current Shares": cur_shares,
                "Trade Qty": delta_shares,
                "Order Action": order_side,
                "Trade Value (₹)": round(delta_val, 0),
                "Execution Feasibility": exec_note,
            }
        )
    return pd.DataFrame(ticket_rows).set_index("Bank") if ticket_rows else pd.DataFrame()
