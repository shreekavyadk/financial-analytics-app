import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from arch import arch_model

from utils.data import BANK_OPTIONS, get_stock_data
from utils.metrics import TRADING_DAYS_PER_YEAR
from utils.ui import (
    render_download_button,
    render_page_header,
    render_period_controls,
    style_plotly_figure,
)


def render():
    render_page_header(
        "GARCH Volatility Modelling",
        "Estimate conditional volatility using GARCH, EGARCH, and GJR-GARCH models with multi-day forecasts.",
    )

    # ============================================================
    # ########## MAKE CHANGES HERE: MODEL SETTINGS ##########
    # ============================================================

    c1, c2, c3 = st.columns(3)
    with c1:
        selected_bank = st.selectbox("Select Bank", list(BANK_OPTIONS.keys()))
    with c2:
        vol_model = st.selectbox("Volatility Model", ["GARCH", "GJR-GARCH", "EGARCH"])
    with c3:
        distribution = st.selectbox("Error Distribution", ["normal", "t", "skewt"], index=1)

    ticker = BANK_OPTIONS[selected_bank]

    period, start_date, end_date, _ = render_period_controls(
        "garch",
        periods=["1y", "2y", "5y"],
        default_period="2y",
    )

    l1, l2, l3 = st.columns(3)
    with l1:
        p_lag = st.slider("ARCH Lag (p)", 1, 3, 1)
    with l2:
        q_lag = st.slider("GARCH Lag (q)", 1, 3, 1)
    with l3:
        horizon = st.slider("Forecast Horizon (Trading Days)", 5, 30, 10)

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
        )

        if df.empty or len(df) < 50:
            st.warning("At least 50 observations are recommended for GARCH estimation.")
            return

        returns = df["Close"].pct_change().dropna() * 100.0

        # ============================================================
        # ########## MAKE CHANGES HERE: GARCH MODEL ##########
        # ============================================================

        arch_vol_type = "EGARCH" if vol_model == "EGARCH" else "GARCH"
        o_lag = 1 if vol_model == "GJR-GARCH" else 0

        model = arch_model(
            returns,
            mean="Constant",
            vol=arch_vol_type,
            p=p_lag,
            o=o_lag,
            q=q_lag,
            dist=distribution,
        )

        with st.spinner(f"Estimating {vol_model}({p_lag},{q_lag}) model..."):
            result = model.fit(disp="off")

        forecast_method = "simulation" if vol_model == "EGARCH" and horizon > 1 else "analytic"
        forecasts = result.forecast(horizon=horizon, method=forecast_method, reindex=False)
        forecast_var = forecasts.variance.iloc[-1].values
        forecast_daily_vol = np.sqrt(np.maximum(forecast_var, 0.0))
        forecast_ann_vol = forecast_daily_vol * np.sqrt(TRADING_DAYS_PER_YEAR)

        # ============================================================
        # ########## END CUSTOMIZATION ZONE ##########
        # ============================================================

        cond_vol = result.conditional_volatility
        latest_daily_vol = float(cond_vol.iloc[-1])
        latest_ann_vol = latest_daily_vol * np.sqrt(TRADING_DAYS_PER_YEAR)
        mean_daily_vol = float(cond_vol.mean())
        end_forecast_vol = float(forecast_daily_vol[-1])

        kpi_cols = st.columns(5)
        kpi_cols[0].metric("Latest Daily Volatility", f"{latest_daily_vol:.3f}%")
        kpi_cols[1].metric("Annualized Volatility", f"{latest_ann_vol:.2f}%")
        kpi_cols[2].metric("Sample Mean Volatility", f"{mean_daily_vol:.3f}%")
        kpi_cols[3].metric(f"{horizon}-Day Forecast Vol", f"{end_forecast_vol:.3f}%")
        kpi_cols[4].metric("Model AIC / BIC", f"{result.aic:.1f} / {result.bic:.1f}")

        tab_vol, tab_bands, tab_summary = st.tabs(
            ["Volatility & Forecast", "Returns vs ±2σ Envelope", "Model Summary & Export"]
        )

        with tab_vol:
            fig_vol = go.Figure()
            fig_vol.add_trace(
                go.Scatter(
                    x=cond_vol.index,
                    y=cond_vol,
                    name="In-Sample Conditional Volatility",
                    line=dict(color="#38BDF8", width=2.1),
                    fill="tozeroy",
                    fillcolor="rgba(56, 189, 248, 0.12)",
                )
            )
            style_plotly_figure(
                fig_vol,
                title=f"{selected_bank} ({ticker}) — {vol_model}({p_lag},{q_lag}) Conditional Volatility (%)",
                xaxis_title="Date",
                yaxis_title="Daily Volatility (%)",
                height=400,
            )
            st.plotly_chart(fig_vol, width="stretch")

            last_date = cond_vol.index[-1]
            future_dates = pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=horizon)
            forecast_df = pd.DataFrame(
                {
                    "Horizon_Day": np.arange(1, horizon + 1),
                    "Date": future_dates,
                    "Forecast_Daily_Vol_Pct": np.round(forecast_daily_vol, 4),
                    "Forecast_Annualized_Vol_Pct": np.round(forecast_ann_vol, 2),
                }
            )

            fig_fc = go.Figure()
            fig_fc.add_trace(
                go.Bar(
                    x=forecast_df["Horizon_Day"],
                    y=forecast_df["Forecast_Daily_Vol_Pct"],
                    name="Forecast Daily Vol (%)",
                    marker_color="#34D399",
                )
            )
            style_plotly_figure(
                fig_fc,
                title=f"{horizon}-Day Volatility Forecast (Daily %)",
                xaxis_title="Trading Days Ahead",
                yaxis_title="Volatility (%)",
                height=320,
            )
            st.plotly_chart(fig_fc, width="stretch")

        with tab_bands:
            fig_band = go.Figure()
            fig_band.add_trace(
                go.Scatter(
                    x=returns.index,
                    y=returns,
                    name="Daily Return (%)",
                    line=dict(color="rgba(148, 163, 184, 0.65)", width=1.1),
                )
            )
            fig_band.add_trace(
                go.Scatter(
                    x=cond_vol.index,
                    y=2.0 * cond_vol,
                    name="+2σ Band",
                    line=dict(color="#FB7185", width=1.5, dash="dash"),
                )
            )
            fig_band.add_trace(
                go.Scatter(
                    x=cond_vol.index,
                    y=-2.0 * cond_vol,
                    name="-2σ Band",
                    line=dict(color="#FB7185", width=1.5, dash="dash"),
                )
            )
            style_plotly_figure(
                fig_band,
                title="Daily Returns vs ±2σ Conditional Volatility Bands",
                xaxis_title="Date",
                yaxis_title="Return / Band (%)",
                height=440,
            )
            st.plotly_chart(fig_band, width="stretch")

        with tab_summary:
            st.code(str(result.summary()), language="text")

            export_df = pd.DataFrame(
                {
                    "Daily_Return_Pct": returns,
                    "Conditional_Vol_Daily_Pct": cond_vol,
                    "Conditional_Vol_Annualized_Pct": cond_vol * np.sqrt(TRADING_DAYS_PER_YEAR),
                }
            )
            c_dl1, c_dl2 = st.columns(2)
            with c_dl1:
                render_download_button(
                    export_df,
                    f"{ticker}_{vol_model.lower()}_volatility.csv",
                    label="Download In-Sample Volatility CSV",
                    key="dl_garch_hist",
                )
            with c_dl2:
                render_download_button(
                    forecast_df.set_index("Horizon_Day"),
                    f"{ticker}_{vol_model.lower()}_forecast.csv",
                    label="Download Volatility Forecast CSV",
                    key="dl_garch_fc",
                )

    except Exception as e:
        st.error(f"Unable to run GARCH model: {e}")
