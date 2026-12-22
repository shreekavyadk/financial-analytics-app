import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.ardl import ARDL, UECM, ardl_select_order
import streamlit as st

from utils.data import BANK_OPTIONS, BENCHMARK_OPTIONS, get_multiple_stock_data
from utils.loop import record_model_signals
from utils.metrics import compute_performance_metrics
from utils.ui import (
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

BOUNDS_CASE_MAP = {"n": 1, "c": 3, "ct": 5}
TREND_LABELS = {
    "c": "Constant (c)",
    "ct": "Constant + Linear Trend (ct)",
    "n": "No Deterministic Terms (n)",
}


def _classify_bounds_result(stat, crit_vals):
    """Compare Bounds F-statistic against 95% Pesaran I(0) and I(1) critical bounds."""
    i0_95 = float(crit_vals.loc[95.0, "lower"])
    i1_95 = float(crit_vals.loc[95.0, "upper"])
    if stat > i1_95:
        return "Cointegrated (p < 0.05)"
    if stat < i0_95:
        return "No Cointegration"
    return "Inconclusive (between I(0) & I(1))"


def _format_ardl_order(ar_lags, dl_lags, exog_cols):
    p_val = max(ar_lags) if ar_lags else 0
    q_vals = [str(max(dl_lags.get(col, [0])) if dl_lags.get(col) else 0) for col in exog_cols]
    return f"ARDL({p_val}, {', '.join(q_vals)})"


def render(persona="All modules"):
    render_page_header(
        "ARDL Modelling & Bounds Cointegration",
        "Estimate Autoregressive Distributed Lag (ARDL) models, Pesaran Bounds Tests, and Error Correction (ECM) dynamics.",
    )

    all_series_map = {**BANK_OPTIONS, **BENCHMARK_OPTIONS}
    bank_names = list(BANK_OPTIONS.keys())
    all_names = list(all_series_map.keys())

    c1, c2, c3 = st.columns([1.2, 1.8, 1.1])
    with c1:
        dep_bank = st.selectbox(
            "Dependent Bank (Y)",
            bank_names,
            index=1 if len(bank_names) > 1 else 0,
            key="ardl_dep_bank",
        )
    exog_choices = [name for name in all_names if name != dep_bank]
    default_exog = [name for name in ["Nifty Bank", bank_names[0]] if name in exog_choices]
    if not default_exog and exog_choices:
        default_exog = [exog_choices[0]]

    with c2:
        exog_vars = st.multiselect(
            "Explanatory Variables (X)",
            options=exog_choices,
            default=default_exog,
            key="ardl_exog_vars",
        )
    with c3:
        series_mode = st.selectbox(
            "Series Transformation",
            ["Log Prices", "Closing Prices (Levels)", "Daily Returns (%)"],
            index=0,
            key="ardl_series_mode",
        )

    if not exog_vars:
        st.info("Select at least one explanatory variable (X) to estimate an ARDL model.")
        return

    period, start_date, end_date, _ = render_period_controls(
        "ardl",
        periods=["1y", "2y", "5y"],
        default_period="2y",
    )

    s1, s2, s3, s4 = st.columns(4)
    with s1:
        lag_mode = st.radio(
            "Lag Selection",
            ["Auto (IC)", "Manual (p, q)"],
            horizontal=True,
            key="ardl_lag_mode",
        )
    with s2:
        trend_code = st.selectbox(
            "Deterministic Trend",
            options=list(TREND_LABELS.keys()),
            format_func=lambda k: TREND_LABELS[k],
            index=0,
            key="ardl_trend",
        )
    if lag_mode == "Auto (IC)":
        with s3:
            ic_choice = st.selectbox("Criterion", ["aic", "bic", "hqic"], index=0, key="ardl_ic")
        with s4:
            max_lag = st.slider("Max Lag (p & q)", 1, 6, 4, key="ardl_max_lag")
        manual_p = manual_q = None
    else:
        with s3:
            manual_p = st.slider("AR Lag (p)", 1, 6, 2, key="ardl_manual_p")
        with s4:
            manual_q = st.slider("Exog Lag (q)", 0, 6, 2, key="ardl_manual_q")
        ic_choice = "aic"
        max_lag = max(manual_p, manual_q)

    try:
        selected_names = [dep_bank] + exog_vars
        tickers = [all_series_map[name] for name in selected_names]
        prices = get_multiple_stock_data(
            tickers,
            period=period,
            start=start_date,
            end=end_date,
            use_readable_names=True,
        ).dropna()

        if series_mode == "Log Prices":
            data_df = np.log(prices[selected_names])
        elif series_mode == "Daily Returns (%)":
            data_df = prices[selected_names].pct_change().dropna() * 100.0
        else:
            data_df = prices[selected_names].copy()

        min_obs = max(40, (max_lag + 2) * (len(exog_vars) + 2))
        if len(data_df) < min_obs:
            st.warning(f"At least {min_obs} overlapping observations are recommended for this ARDL specification.")
            return

        # Positional index prevents statsmodels frequency warnings on irregular trading calendars.
        work_df = data_df.reset_index(drop=True)
        endog = work_df[dep_bank]
        exog = work_df[exog_vars]

        with st.spinner("Estimating ARDL and Error Correction models..."):
            if lag_mode == "Auto (IC)":
                sel = ardl_select_order(
                    endog,
                    maxlag=max_lag,
                    exog=exog,
                    maxorder=max_lag,
                    ic=ic_choice,
                    trend=trend_code,
                )
                ardl_res = sel.model.fit()
            else:
                ardl_res = ARDL(
                    endog,
                    lags=manual_p,
                    exog=exog,
                    order=manual_q,
                    trend=trend_code,
                ).fit()

            ar_p_sel = max(ardl_res.model.ar_lags) if ardl_res.model.ar_lags else 0
            uecm_p = max(1, ar_p_sel)
            uecm_q = {
                col: max(1, max(lags)) if lags else 1
                for col, lags in ardl_res.model.dl_lags.items()
            }
            uecm_res = UECM(
                endog,
                lags=uecm_p,
                exog=exog,
                order=uecm_q,
                trend=trend_code,
            ).fit()

            bounds_case = BOUNDS_CASE_MAP[trend_code]
            bt = uecm_res.bounds_test(case=bounds_case)

        order_label = _format_ardl_order(ardl_res.model.ar_lags, ardl_res.model.dl_lags, exog_vars)
        bounds_verdict = _classify_bounds_result(float(bt.statistic), bt.critical_values)
        ect_coef = float(uecm_res.params.get(f"{dep_bank}.L1", np.nan))
        rmse = float(np.sqrt(np.mean(ardl_res.resid ** 2)))

        resid_std = float(np.std(ardl_res.resid))
        last_resid = float(ardl_res.resid.iloc[-1])
        if resid_std > 0 and last_resid <= -0.75 * resid_std and (pd.isna(ect_coef) or ect_coef < 0):
            ardl_action = f"BUY ({dep_bank})"
            ardl_reason = f"Latest residual {last_resid:+.4f} below equilibrium (mean-reversion upside)"
        elif resid_std > 0 and last_resid >= 0.75 * resid_std:
            ardl_action = f"SELL ({dep_bank})"
            ardl_reason = f"Latest residual {last_resid:+.4f} stretched above ARDL equilibrium"
        else:
            ardl_action = "HOLD"
            ardl_reason = f"{dep_bank} trades near ARDL equilibrium (residual {last_resid:+.4f})"

        render_action_banner(ardl_action, rationale=ardl_reason, label="ARDL Equilibrium Signal")
        record_model_signals("ardl", {dep_bank: ardl_action})

        if persona == "Quant analyst":
            render_quant_params(
                persona,
                {
                    "Dependent (Y)": dep_bank,
                    "Explanatory (X)": ", ".join(exog_vars),
                    "Transformation": series_mode,
                    "Specification": order_label,
                    "Trend / Bounds Case": f"{TREND_LABELS[trend_code]} / Case {bounds_case}",
                    "Lag Method": f"Auto ({ic_choice.upper()})" if lag_mode == "Auto (IC)" else "Manual",
                    "Observations": int(ardl_res.nobs),
                    "RMSE": f"{rmse:.4f}",
                },
            )

        if persona == "Retail investor":
            r2_label = (
                f"Strong Fit (R² = {ardl_res.rsquared:.2f})"
                if ardl_res.rsquared >= 0.85
                else (f"Moderate Fit (R² = {ardl_res.rsquared:.2f})" if ardl_res.rsquared >= 0.5 else f"Low Fit (R² = {ardl_res.rsquared:.2f})")
            )
            ect_text = (
                f"Reverts toward equilibrium ({ect_coef:.3f}/day)"
                if pd.notna(ect_coef) and ect_coef < 0
                else "No clear mean reversion"
            )
            render_retail_verdict(
                persona,
                valuation=bounds_verdict,
                trend=r2_label,
                risk=ect_text,
                summary=f"Selected model {order_label} relates {dep_bank} to {', '.join(exog_vars)}. Expand Advanced for bounds tables and diagnostics.",
            )

        kpi_cols = st.columns(5)
        kpi_cols[0].metric("Selected Model", order_label)
        kpi_cols[1].metric("Model R²", f"{ardl_res.rsquared:.4f}")
        kpi_cols[2].metric("Bounds F-Stat", f"{float(bt.statistic):.2f}", bounds_verdict)
        kpi_cols[3].metric(
            "ECT Speed (L1)",
            f"{ect_coef:.4f}" if pd.notna(ect_coef) else "N/A",
        )
        kpi_cols[4].metric("AIC / BIC", f"{ardl_res.aic:.1f} / {ardl_res.bic:.1f}")

        if persona == "Quant analyst":
            resid_returns = ardl_res.resid if series_mode == "Daily Returns (%)" else data_df[dep_bank].pct_change().dropna()
            perf = compute_performance_metrics(resid_returns / 100.0 if series_mode == "Daily Returns (%)" else resid_returns)
            render_quant_extra_metrics(
                persona,
                perf,
                extra_items=[("Model RMSE", f"{rmse:.4f}"), ("Log-Lik", f"{ardl_res.llf:.1f}")],
            )

        render_student_box(
            persona,
            "ARDL models how today's value of Y depends on its own past values (AR lags) and current plus past values of X (Distributed Lags). "
            "Unlike standard cointegration tests, ARDL works even when variables are a mix of stationary I(0) and unit-root I(1) series. "
            "A Bounds F-stat above the I(1) upper bound confirms a stable long-run relationship, while a negative ECT coefficient (between -1 and 0) shows how quickly deviations correct each day.",
        )

        fit_dates = data_df.index[ardl_res.fittedvalues.index]
        actual_vals = endog.iloc[ardl_res.fittedvalues.index].values
        fitted_vals = ardl_res.fittedvalues.values
        resid_vals = ardl_res.resid.values

        fig_fit = go.Figure()
        fig_fit.add_trace(go.Scatter(x=fit_dates, y=actual_vals, name=f"Actual {dep_bank}", line=dict(color="#38BDF8", width=2.1)))
        fig_fit.add_trace(go.Scatter(x=fit_dates, y=fitted_vals, name=f"Fitted ({order_label})", line=dict(color="#34D399", width=1.8, dash="dash")))
        style_plotly_figure(
            fig_fit,
            title=f"{dep_bank} — Actual vs. {order_label} Fitted ({series_mode})",
            xaxis_title="Date",
            yaxis_title=series_mode,
            height=420,
        )

        fig_resid = go.Figure()
        fig_resid.add_trace(
            go.Scatter(
                x=fit_dates,
                y=resid_vals,
                name="Residuals",
                line=dict(color="#FBBF24", width=1.5),
                fill="tozeroy",
                fillcolor="rgba(251, 191, 36, 0.12)",
            )
        )
        fig_resid.add_hline(y=0.0, line_dash="dash", line_color="#94A3B8")
        style_plotly_figure(
            fig_resid,
            title="ARDL Model Residuals Over Time",
            xaxis_title="Date",
            yaxis_title="Residual",
            height=300,
        )

        # Bounds test critical values table
        crit_df = bt.critical_values.copy()
        crit_df.index = [f"{idx:.1f}% Significance" if idx >= 90 else str(idx) for idx in crit_df.index]
        crit_df = crit_df.rename(columns={"lower": "I(0) Lower Bound", "upper": "I(1) Upper Bound"}).round(4)
        crit_df["F-Statistic"] = round(float(bt.statistic), 4)
        crit_df["Above I(1)?"] = crit_df["F-Statistic"] > crit_df["I(1) Upper Bound"]

        # Long-run cointegrating relationship (Y = sum(beta_x * X) + const)
        lr_rows = []
        for term, val in uecm_res.ci_params.items():
            if term == dep_bank:
                continue
            pval = uecm_res.ci_pvalues.get(term, np.nan)
            lr_rows.append(
                {
                    "Term": term,
                    "Long-Run Coef (on Y)": round(float(-val), 4),
                    "p-value": round(float(pval), 4) if pd.notna(pval) else None,
                }
            )
        lr_df = pd.DataFrame(lr_rows).set_index("Term") if lr_rows else pd.DataFrame()

        # ARDL parameter table
        ardl_coef_df = pd.DataFrame(
            {
                "Estimate": ardl_res.params.round(4),
                "Std. Error": ardl_res.bse.round(4),
                "t-stat": ardl_res.tvalues.round(3),
                "p-value": ardl_res.pvalues.round(4),
            }
        )

        export_df = pd.DataFrame(
            {
                "Actual": actual_vals,
                "Fitted": fitted_vals,
                "Residual": resid_vals,
            },
            index=fit_dates,
        )

        if persona == "Retail investor":
            st.plotly_chart(fig_fit, width="stretch")
            with st.expander("Advanced: Bounds Test, Long-Run Multipliers & Diagnostics", expanded=False):
                st.plotly_chart(fig_resid, width="stretch")
                st.subheader("Pesaran Bounds Test Critical Values")
                st.dataframe(crit_df, width="stretch")
                if not lr_df.empty:
                    st.subheader("Long-Run Equilibrium Coefficients")
                    st.dataframe(lr_df, width="stretch")
                render_download_button(export_df, f"{dep_bank}_ardl_fit.csv", "Download ARDL Fit & Residuals CSV", key="dl_ardl_fit")
            return

        tab_fit, tab_bounds, tab_diag = st.tabs(
            ["Model Fit & Residuals", "Bounds Test & Long-Run ECM", "Diagnostics, Summary & Export"]
        )

        with tab_fit:
            st.plotly_chart(fig_fit, width="stretch")
            render_student_box(
                persona,
                "The solid blue line is the actual market series and the dashed green line is the ARDL model's one-step-ahead fit. Closer tracking means the lags and explanatory variables capture most of the movement.",
            )
            st.plotly_chart(fig_resid, width="stretch")
            render_student_box(
                persona,
                "Residuals are the unexplained errors (Actual minus Fitted). Well-specified models produce residuals fluctuating randomly around zero with no visible trend or persistent waves.",
            )

        with tab_bounds:
            st.subheader(f"Pesaran Bounds Test (Case {bounds_case}) — Verdict: {bounds_verdict}")
            st.dataframe(crit_df, width="stretch")

            if not lr_df.empty:
                st.subheader(f"Long-Run Equilibrium Impact on {dep_bank}")
                st.dataframe(lr_df, width="stretch")

            render_student_box(
                persona,
                "Compare the F-Statistic against the I(0) Lower Bound and I(1) Upper Bound: if F > I(1), long-run cointegration exists; if F < I(0), it does not. "
                "Long-Run Coefficients show how much Y moves in equilibrium for a 1-unit (or 1% in Log Prices) change in each X.",
            )

            st.subheader("ARDL Estimated Parameters (Short-Run & Lag Structure)")
            st.dataframe(ardl_coef_df, width="stretch")

            if not lr_df.empty:
                fig_lr = px.bar(
                    lr_df.reset_index(),
                    x="Term",
                    y="Long-Run Coef (on Y)",
                    color="Long-Run Coef (on Y)",
                    color_continuous_scale="RdYlGn",
                    color_continuous_midpoint=0.0,
                )
                style_plotly_figure(
                    fig_lr,
                    title=f"Long-Run Equilibrium Coefficients on {dep_bank}",
                    xaxis_title="Variable",
                    yaxis_title="Long-Run Coefficient",
                    height=340,
                )
                fig_lr.update_layout(hovermode="closest")
                st.plotly_chart(fig_lr, width="stretch")

        with tab_diag:
            st.subheader("Residual Diagnostic Tests")
            d1, d2 = st.columns(2)
            with d1:
                st.markdown("**Ljung-Box Autocorrelation Test**")
                lb_df = acorr_ljungbox(ardl_res.resid, lags=[5, 10], return_df=True).round(4)
                lb_df.index = [f"Lag {i}" for i in lb_df.index]
                lb_df = lb_df.rename(columns={"lb_stat": "Ljung-Box Stat", "lb_pvalue": "p-value"})
                st.dataframe(lb_df, width="stretch")

            with d2:
                st.markdown("**ARCH-LM Heteroskedasticity & Jarque-Bera Normality**")
                arch_df = ardl_res.test_heteroskedasticity(lags=4).round(4)
                jb = ardl_res.test_normality()
                jb_df = pd.DataFrame(
                    {
                        "Metric": ["Jarque-Bera", "JB p-value", "Skewness", "Kurtosis"],
                        "Value": [round(float(jb.iloc[0]), 4), round(float(jb.iloc[1]), 4), round(float(jb.iloc[2]), 4), round(float(jb.iloc[3]), 4)],
                    }
                ).set_index("Metric")
                st.dataframe(arch_df, width="stretch")
                st.dataframe(jb_df, width="stretch")

            render_student_box(
                persona,
                "Diagnostic checks verify model reliability: p-values above 0.05 on Ljung-Box mean no leftover autocorrelation in residuals, and p-values above 0.05 on ARCH-LM suggest constant error variance.",
            )

            st.subheader("Full Econometric Output")
            st.code(str(ardl_res.summary()), language="text")

            dl1, dl2 = st.columns(2)
            with dl1:
                render_download_button(
                    export_df,
                    f"{dep_bank}_ardl_fit_residuals.csv",
                    label="Download Fit & Residuals CSV",
                    key="dl_ardl_fit",
                )
            with dl2:
                render_download_button(
                    ardl_coef_df,
                    f"{dep_bank}_ardl_coefficients.csv",
                    label="Download ARDL Coefficients CSV",
                    key="dl_ardl_coefs",
                )

    except Exception as e:
        st.error(f"Unable to run ARDL model: {e}")
