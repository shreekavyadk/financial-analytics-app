import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from statsmodels.tsa.api import VAR
from statsmodels.tsa.vector_ar.vecm import VECM, coint_johansen, select_coint_rank
import streamlit as st

from utils.data import BANK_OPTIONS, BENCHMARK_OPTIONS, get_multiple_stock_data
from utils.loop import record_model_signals
from utils.metrics import compute_performance_metrics
from utils.ui import (
    render_action_banner,
    render_bank_universe_selector,
    render_download_button,
    render_page_header,
    render_period_controls,
    render_quant_extra_metrics,
    render_quant_params,
    render_retail_verdict,
    render_student_box,
    style_plotly_figure,
)


def _var_vecm_action(expected_ret_pct, threshold_pct=0.75):
    if expected_ret_pct >= threshold_pct:
        return "BUY"
    if expected_ret_pct <= -threshold_pct:
        return "SELL"
    return "HOLD"


def render(persona="All modules"):
    render_page_header(
        "VAR & VECM Modelling",
        "Multivariate Vector Autoregression (VAR), Johansen Cointegration, VECM equilibrium dynamics, and explicit Buy/Sell/Hold signals.",
    )

    selected_banks = render_bank_universe_selector("varvecm", default_preset="Active Loop Universe", min_banks=2, sync_loop=False)
    c1, c2, c3, c4 = st.columns([1.2, 1.1, 1.0, 1.0])
    with c1:
        include_bench = st.selectbox(
            "Include Benchmark",
            ["None"] + list(BENCHMARK_OPTIONS.keys()),
            index=2,
            key="vv_bench",
        )
    with c2:
        model_framework = st.radio(
            "Model Framework",
            ["VECM (Cointegrated Levels)", "VAR (Return Dynamics)"],
            horizontal=False,
            key="vv_framework",
        )
    with c3:
        lag_order = st.slider("VAR/VECM Lag Order", 1, 6, 2, key="vv_lag")
    with c4:
        forecast_horizon = st.slider("Forecast Horizon (Days)", 3, 20, 5, key="vv_horizon")

    period, start_date, end_date, _ = render_period_controls(
        "varvecm",
        periods=["1y", "2y", "5y"],
        default_period="2y",
    )

    if len(selected_banks) < 2:
        st.info("Select at least 2 banks to estimate a multivariate VAR / VECM system.")
        return
    if len(selected_banks) > 6:
        st.info("Using the first 6 selected banks for tractable multivariate estimation and readable impulse responses.")
        selected_banks = selected_banks[:6]

    all_map = {**BANK_OPTIONS, **BENCHMARK_OPTIONS}
    names = list(selected_banks)
    if include_bench != "None" and include_bench not in names:
        names.append(include_bench)
    tickers = [all_map[n] for n in names]

    try:
        prices = get_multiple_stock_data(
            tickers,
            period=period,
            start=start_date,
            end=end_date,
            use_readable_names=True,
        ).dropna()

        if len(prices) < max(60, lag_order * len(names) + 20):
            st.warning("Not enough overlapping observations for VAR / VECM estimation.")
            return

        log_prices = np.log(prices[names]).reset_index(drop=True)
        returns_pct = (prices[names].pct_change().dropna() * 100.0).reset_index(drop=True)

        with st.spinner("Estimating VAR, Johansen Cointegration, and VECM..."):
            # 1. VAR on stationary daily returns (%)
            var_model = VAR(returns_pct)
            max_sel = min(6, max(2, len(returns_pct) // (4 * len(names))))
            try:
                order_sel = var_model.select_order(maxlags=max_sel)
                opt_aic = int(order_sel.selected_orders.get("aic", lag_order))
                opt_bic = int(order_sel.selected_orders.get("bic", lag_order))
            except Exception:
                opt_aic, opt_bic = lag_order, lag_order

            var_res = var_model.fit(lag_order)
            var_fc = var_res.forecast(returns_pct.values[-lag_order:], steps=forecast_horizon)
            var_cum_ret = ((1.0 + var_fc / 100.0).prod(axis=0) - 1.0) * 100.0

            # 2. Johansen Cointegration & VECM on log prices
            k_ar_diff = max(1, lag_order - 1)
            jres = coint_johansen(log_prices.values, det_order=0, k_ar_diff=k_ar_diff)
            try:
                coint_rank_det = int(select_coint_rank(log_prices.values, det_order=0, k_ar_diff=k_ar_diff, method="trace", signif=0.05).rank)
            except Exception:
                coint_rank_det = int(sum(jres.lr1 > jres.cvt[:, 1]))

            usable_rank = max(1, min(coint_rank_det if coint_rank_det > 0 else 1, len(names) - 1))
            vecm_res = VECM(
                log_prices,
                k_ar_diff=k_ar_diff,
                coint_rank=usable_rank,
                deterministic="ci",
            ).fit()
            vecm_fc_log = vecm_res.predict(steps=forecast_horizon)
            last_log = log_prices.iloc[-1].values
            vecm_cum_ret = (np.exp(vecm_fc_log[-1] - last_log) - 1.0) * 100.0

        # Build explicit Investor Signal table (Buy / Sell / Hold)
        is_vecm = model_framework.startswith("VECM")
        active_fc_ret = vecm_cum_ret if is_vecm else var_cum_ret
        signal_rows = []
        for idx_n, asset in enumerate(names):
            if asset not in BANK_OPTIONS:
                continue
            fc_val = float(active_fc_ret[idx_n])
            var_val = float(var_cum_ret[idx_n])
            vecm_val = float(vecm_cum_ret[idx_n])
            alpha_1 = float(vecm_res.alpha[idx_n, 0]) if vecm_res.alpha.shape[1] > 0 else 0.0
            action = _var_vecm_action(fc_val)
            if action == "BUY":
                rationale = f"{forecast_horizon}D model forecast +{fc_val:.2f}% (ECM α₁={alpha_1:+.3f})"
            elif action == "SELL":
                rationale = f"{forecast_horizon}D model forecast {fc_val:.2f}% (negative drift/adjustment)"
            else:
                rationale = f"{forecast_horizon}D forecast {fc_val:+.2f}% within neutral ±0.75% band"
            signal_rows.append(
                {
                    "Bank": asset,
                    f"VAR {forecast_horizon}D Forecast (%)": round(var_val, 2),
                    f"VECM {forecast_horizon}D Forecast (%)": round(vecm_val, 2),
                    "ECM Speed (α₁)": round(alpha_1, 4),
                    "Action": action,
                    "Strategy Rationale": rationale,
                }
            )
        signal_df = pd.DataFrame(signal_rows).set_index("Bank")
        record_model_signals("var_vecm", signal_df["Action"].to_dict())

        if persona == "Quant analyst":
            render_quant_params(
                persona,
                {
                    "System Variables": ", ".join(names),
                    "Framework": model_framework,
                    "User Lag / AIC / BIC": f"{lag_order} / {opt_aic} / {opt_bic}",
                    "Johansen Rank (5%)": f"{coint_rank_det} (VECM rank={usable_rank})",
                    "Forecast Horizon": f"{forecast_horizon} trading days",
                    "Observations": len(returns_pct),
                },
            )
            mean_resid_perf = compute_performance_metrics(prices[names[0]].pct_change().dropna())
            render_quant_extra_metrics(
                persona,
                mean_resid_perf,
                extra_items=[("VAR AIC", f"{var_res.aic:.1f}"), ("VAR BIC", f"{var_res.bic:.1f}")],
            )

        buy_list = signal_df.index[signal_df["Action"] == "BUY"].tolist()
        sell_list = signal_df.index[signal_df["Action"] == "SELL"].tolist()
        top_bank = signal_df.iloc[:, 1 if is_vecm else 0].idxmax()
        top_action = signal_df.loc[top_bank, "Action"]

        if persona == "Retail investor":
            render_retail_verdict(
                persona,
                valuation=f"Cointegration Rank: {coint_rank_det}/{len(names) - 1}",
                trend=f"Top Signal: {top_bank} ({top_action})",
                risk=f"{len(buy_list)} BUY · {len(sell_list)} SELL across selected banks",
                summary="Use the BUY / SELL / HOLD action table below to tilt capital toward banks with positive forecast spillover.",
            )

        render_action_banner(
            f"{top_action} ({top_bank})" if top_action != "HOLD" else "HOLD / SELECTIVE",
            rationale=f"BUY: {', '.join(buy_list) if buy_list else 'None'} | SELL: {', '.join(sell_list) if sell_list else 'None'}",
            label="VAR / VECM Lead Action",
        )

        kpi_cols = st.columns(5)
        kpi_cols[0].metric("Johansen Coint. Rank (5%)", f"{coint_rank_det}", "Cointegrated" if coint_rank_det > 0 else "Short-run VAR only")
        kpi_cols[1].metric("VAR Optimal Lag (AIC / BIC)", f"{opt_aic} / {opt_bic}")
        kpi_cols[2].metric("VAR System AIC", f"{var_res.aic:.1f}")
        kpi_cols[3].metric("BUY Signals", str(len(buy_list)))
        kpi_cols[4].metric("SELL Signals", str(len(sell_list)))

        st.subheader(f"Explicit Investor Strategy Signals ({forecast_horizon}-Day VAR / VECM Forecast)")
        st.dataframe(signal_df, width="stretch")
        render_student_box(
            persona,
            "VAR models how every bank's daily return responds to its own past returns and the past returns of peer banks. "
            "VECM adds an Error Correction Term from Johansen cointegration so long-run equilibrium deviations pull prices back together. "
            "Positive forecasted moves above +0.75% trigger BUY; negative moves below -0.75% trigger SELL.",
        )

        # Build tabs
        tab_coint, tab_irf, tab_granger, tab_export = st.tabs(
            ["Johansen Cointegration & VECM", "Impulse Response & Forecast", "Granger Causality & FEVD", "Summaries & Export"]
        )

        with tab_coint:
            joh_rows = []
            for r_idx in range(len(names)):
                joh_rows.append(
                    {
                        "Hypothesized Coint. Eqns (r <=)": r_idx,
                        "Trace Stat": round(float(jres.lr1[r_idx]), 3),
                        "95% Trace Crit.": round(float(jres.cvt[r_idx, 1]), 3),
                        "Trace Cointegrated?": bool(jres.lr1[r_idx] > jres.cvt[r_idx, 1]),
                        "Max-Eigen Stat": round(float(jres.lr2[r_idx]), 3),
                        "95% Max-Eigen Crit.": round(float(jres.cvm[r_idx, 1]), 3),
                    }
                )
            joh_df = pd.DataFrame(joh_rows).set_index("Hypothesized Coint. Eqns (r <=)")
            st.subheader("Johansen Cointegration Rank Test")
            st.dataframe(joh_df, width="stretch")

            c_b, c_a = st.columns(2)
            with c_b:
                beta_df = pd.DataFrame(
                    vecm_res.beta,
                    index=names,
                    columns=[f"Coint_Vec_{i+1}" for i in range(vecm_res.beta.shape[1])],
                ).round(4)
                st.subheader("Cointegrating Vectors (β)")
                st.dataframe(beta_df, width="stretch")
            with c_a:
                alpha_df = pd.DataFrame(
                    vecm_res.alpha,
                    index=names,
                    columns=[f"ECT_{i+1}_Speed" for i in range(vecm_res.alpha.shape[1])],
                ).round(4)
                st.subheader("Adjustment Speeds (α)")
                st.dataframe(alpha_df, width="stretch")

            render_student_box(
                persona,
                "When the Trace Statistic exceeds the 95% Critical Value, the banks share a long-run cointegrating link. "
                "The Cointegrating Vector (β) defines the equilibrium relationship, while Adjustment Speeds (α) show which banks move to restore equilibrium.",
            )

        with tab_irf:
            irf_steps = 10
            irf_obj = var_res.irf(irf_steps)
            c_imp, c_resp = st.columns(2)
            with c_imp:
                impulse_var = st.selectbox("Shock Source (Impulse)", names, index=len(names) - 1, key="vv_imp")
            with c_resp:
                response_var = st.selectbox("Target Bank (Response)", names, index=0, key="vv_resp")

            imp_idx = names.index(impulse_var)
            resp_idx = names.index(response_var)
            irf_vals = irf_obj.orth_irfs[:, resp_idx, imp_idx]
            fig_irf = go.Figure()
            fig_irf.add_trace(
                go.Scatter(
                    x=np.arange(len(irf_vals)),
                    y=irf_vals,
                    mode="lines+markers",
                    name=f"{response_var} ← {impulse_var}",
                    line=dict(color="#38BDF8", width=2.3),
                )
            )
            fig_irf.add_hline(y=0.0, line_dash="dash", line_color="#94A3B8")
            style_plotly_figure(
                fig_irf,
                title=f"Orthogonalized Impulse Response: {response_var} to 1-SD Shock in {impulse_var}",
                xaxis_title="Days After Shock",
                yaxis_title="Return Response (%)",
                height=380,
            )
            st.plotly_chart(fig_irf, width="stretch")

            fc_bar_df = pd.DataFrame(
                {
                    "Asset": names,
                    f"VAR {forecast_horizon}D (%)": np.round(var_cum_ret, 2),
                    f"VECM {forecast_horizon}D (%)": np.round(vecm_cum_ret, 2),
                }
            ).melt(id_vars="Asset", var_name="Model", value_name="Forecast Return (%)")
            fig_fc = px.bar(fc_bar_df, x="Asset", y="Forecast Return (%)", color="Model", barmode="group")
            style_plotly_figure(
                fig_fc,
                title=f"{forecast_horizon}-Day Cumulative Return Forecast (VAR vs VECM)",
                xaxis_title="Bank / Benchmark",
                yaxis_title="Expected Return (%)",
                height=360,
            )
            fig_fc.update_layout(hovermode="closest")
            st.plotly_chart(fig_fc, width="stretch")
            render_student_box(
                persona,
                "The Impulse Response Function traces how a surprise 1-standard-deviation shock in one bank or index ripples through another bank over the next 10 trading days.",
            )

        with tab_granger:
            p_mat = pd.DataFrame(np.ones((len(names), len(names))), index=names, columns=names)
            for caused in names:
                for causing in names:
                    if caused == causing:
                        p_mat.loc[caused, causing] = np.nan
                        continue
                    try:
                        res_gc = var_res.test_causality(caused, [causing], kind="f")
                        p_mat.loc[caused, causing] = round(float(res_gc.pvalue), 4)
                    except Exception:
                        p_mat.loc[caused, causing] = np.nan

            fig_gc = px.imshow(
                p_mat,
                text_auto=".3f",
                color_continuous_scale="RdYlGn_r",
                zmin=0.0,
                zmax=0.15,
            )
            style_plotly_figure(
                fig_gc,
                title="Granger Causality p-values (Row Caused by Column; < 0.05 = Significant)",
                xaxis_title="Causing Variable",
                yaxis_title="Caused Variable",
                height=420,
            )
            fig_gc.update_layout(hovermode="closest")
            st.plotly_chart(fig_gc, width="stretch")

            fevd = var_res.fevd(10)
            fevd_df = pd.DataFrame(fevd.decomp[resp_idx], columns=names).round(3)
            fevd_df.index = [f"Horizon {i+1}" for i in range(len(fevd_df))]
            st.subheader(f"Forecast Error Variance Decomposition (FEVD) — {response_var}")
            st.dataframe(fevd_df, width="stretch")
            render_student_box(
                persona,
                "Granger Causality p-values below 0.05 indicate that past returns of the column bank help predict the row bank. FEVD breaks down how much of a bank's forecast uncertainty comes from its own shocks vs. peer spillovers.",
            )

        with tab_export:
            st.subheader("VECM Summary")
            st.code(str(vecm_res.summary()), language="text")
            render_download_button(signal_df, "var_vecm_investor_signals.csv", "Download VAR/VECM Signals CSV", key="dl_vv_sig")

    except Exception as e:
        st.error(f"Unable to run VAR / VECM model: {e}")
