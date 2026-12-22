import numpy as np
import pandas as pd
from scipy.optimize import minimize, root
from scipy.stats import norm

TRADING_DAYS_PER_YEAR = 252
DEFAULT_RISK_FREE_RATE = 0.065  # Approximate Indian 10Y / T-bill baseline


def compute_drawdown_series(returns):
    """Compute cumulative wealth and percentage drawdown series from periodic returns."""
    wealth = (1.0 + returns.fillna(0.0)).cumprod()
    running_max = wealth.cummax()
    drawdown = (wealth / running_max - 1.0) * 100.0
    return wealth, drawdown


def compute_performance_metrics(returns, risk_free_rate=DEFAULT_RISK_FREE_RATE):
    """Compute summary return, volatility, Sharpe, Sortino, max drawdown, and win rate."""
    clean = returns.dropna()
    if clean.empty:
        return {
            "total_return": 0.0,
            "annual_return": 0.0,
            "annual_volatility": 0.0,
            "sharpe_ratio": 0.0,
            "sortino_ratio": 0.0,
            "max_drawdown": 0.0,
            "win_rate": 0.0,
        }

    wealth, drawdown = compute_drawdown_series(clean)
    total_return = (wealth.iloc[-1] - 1.0) * 100.0

    n_days = len(clean)
    annual_return = ((wealth.iloc[-1] ** (TRADING_DAYS_PER_YEAR / n_days)) - 1.0) * 100.0
    annual_volatility = clean.std() * np.sqrt(TRADING_DAYS_PER_YEAR) * 100.0

    daily_rf = risk_free_rate / TRADING_DAYS_PER_YEAR
    excess_returns = clean - daily_rf
    std_dev = clean.std()
    sharpe_ratio = (
        (excess_returns.mean() / std_dev) * np.sqrt(TRADING_DAYS_PER_YEAR)
        if std_dev and not np.isnan(std_dev)
        else 0.0
    )

    downside_diff = np.minimum(excess_returns, 0.0)
    downside_dev = float(np.sqrt(np.mean(downside_diff ** 2)))
    sortino_ratio = (
        (excess_returns.mean() / downside_dev) * np.sqrt(TRADING_DAYS_PER_YEAR)
        if downside_dev > 0 and not np.isnan(downside_dev)
        else 0.0
    )

    win_rate = float((clean > 0).mean() * 100.0)

    return {
        "total_return": float(total_return),
        "annual_return": float(annual_return),
        "annual_volatility": float(annual_volatility),
        "sharpe_ratio": float(sharpe_ratio),
        "sortino_ratio": float(sortino_ratio),
        "max_drawdown": float(drawdown.min()),
        "win_rate": win_rate,
    }


def compute_beta(asset_returns, benchmark_returns):
    """Compute CAPM beta of an asset or portfolio against a benchmark."""
    aligned = pd.concat([asset_returns, benchmark_returns], axis=1).dropna()
    if len(aligned) < 2:
        return np.nan
    cov = aligned.iloc[:, 0].cov(aligned.iloc[:, 1])
    var = aligned.iloc[:, 1].var()
    return float(cov / var) if var and not np.isnan(var) else np.nan


def compute_rsi(series, window=14):
    """Compute Wilder-style Relative Strength Index (RSI)."""
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def compute_macd(series, fast=12, slow=26, signal=9):
    """Compute MACD line, signal line, and histogram."""
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def compute_atr(df, window=14):
    """Compute Average True Range (ATR) and ATR as a percentage of Close."""
    high_low = df["High"] - df["Low"]
    high_prev_close = (df["High"] - df["Close"].shift(1)).abs()
    low_prev_close = (df["Low"] - df["Close"].shift(1)).abs()
    true_range = pd.concat([high_low, high_prev_close, low_prev_close], axis=1).max(axis=1)
    atr = true_range.rolling(window=window).mean()
    atr_pct = (atr / df["Close"]) * 100.0
    return atr, atr_pct


def compute_bank_signal(close_series, pb=None, roe=None, rsi_val=None):
    """Return explicit BUY / HOLD / SELL rating and concise rationale from trend, momentum, and valuation."""
    clean = close_series.dropna()
    if len(clean) < 20:
        return {"action": "HOLD", "score": 0, "reason": "Insufficient price history"}

    latest = float(clean.iloc[-1])
    sma_50 = float(clean.rolling(50).mean().iloc[-1]) if len(clean) >= 50 else float(clean.mean())
    sma_200 = float(clean.rolling(200).mean().iloc[-1]) if len(clean) >= 200 else sma_50
    lookback = min(63, len(clean) - 1)
    mom_3m = ((latest / float(clean.iloc[-1 - lookback])) - 1.0) * 100.0
    rsi = float(rsi_val) if rsi_val is not None and not pd.isna(rsi_val) else float(compute_rsi(clean, 14).iloc[-1])

    score = 0
    reasons = []
    if latest >= sma_50:
        score += 1
        reasons.append("above 50-DMA")
    else:
        score -= 1
        reasons.append("below 50-DMA")

    if len(clean) >= 200:
        if latest >= sma_200:
            score += 1
            reasons.append("above 200-DMA")
        else:
            score -= 1
            reasons.append("below 200-DMA")

    if mom_3m > 3.0:
        score += 1
        reasons.append(f"+{mom_3m:.1f}% 3M")
    elif mom_3m < -3.0:
        score -= 1
        reasons.append(f"{mom_3m:.1f}% 3M")

    if pd.notna(rsi):
        if 45.0 <= rsi <= 68.0:
            score += 1
        elif rsi > 75.0:
            score -= 1
            reasons.append(f"RSI {rsi:.0f} overbought")
        elif rsi < 30.0:
            score += 1
            reasons.append(f"RSI {rsi:.0f} oversold")

    if pb is not None and not pd.isna(pb):
        if float(pb) <= 1.5:
            score += 1
            reasons.append(f"P/B {float(pb):.2f}x")
        elif float(pb) >= 3.0:
            score -= 1
            reasons.append(f"rich P/B {float(pb):.2f}x")

    if roe is not None and not pd.isna(roe) and float(roe) >= 15.0:
        score += 1

    if score >= 2:
        action = "BUY"
    elif score <= -1:
        action = "SELL"
    else:
        action = "HOLD"

    return {
        "action": action,
        "score": int(score),
        "reason": ", ".join(reasons[:3]) if reasons else "Mixed trend & valuation",
    }


def compute_portfolio_var_es(returns, confidence_levels=(0.95, 0.99)):
    """Compute Historical, Parametric, and Cornish-Fisher Portfolio VaR and Expected Shortfall (ES) in %."""
    clean = returns.dropna() * 100.0
    if clean.empty:
        return {}

    mu = float(clean.mean())
    sigma = float(clean.std())
    skew = float(clean.skew()) if len(clean) >= 10 else 0.0
    kurt = float(clean.kurtosis()) if len(clean) >= 10 else 0.0  # excess kurtosis

    out = {"mean_pct": mu, "vol_pct": sigma, "skew": skew, "excess_kurt": kurt, "worst_day": float(clean.min()), "best_day": float(clean.max())}
    for cl in confidence_levels:
        alpha = 1.0 - cl
        pct_tag = int(round(cl * 100))

        hist_var = float(np.percentile(clean, alpha * 100.0))
        tail = clean[clean <= hist_var]
        hist_es = float(tail.mean()) if not tail.empty else hist_var

        z = float(norm.ppf(alpha))
        param_var = mu + z * sigma
        param_es = mu - sigma * (float(norm.pdf(z)) / alpha)

        # Cornish-Fisher expansion adjusts normal quantile for skewness and fat tails
        z_cf = (
            z
            + (z ** 2 - 1.0) * skew / 6.0
            + (z ** 3 - 3.0 * z) * kurt / 24.0
            - (2.0 * z ** 3 - 5.0 * z) * (skew ** 2) / 36.0
        )
        cf_var = mu + z_cf * sigma
        cf_tail = clean[clean <= cf_var]
        cf_es = float(cf_tail.mean()) if not cf_tail.empty else cf_var

        out[f"hist_var_{pct_tag}"] = hist_var
        out[f"hist_es_{pct_tag}"] = hist_es
        out[f"param_var_{pct_tag}"] = float(param_var)
        out[f"param_es_{pct_tag}"] = float(param_es)
        out[f"cf_var_{pct_tag}"] = float(cf_var)
        out[f"cf_es_{pct_tag}"] = float(cf_es)
    return out


def optimize_long_short_weights(
    returns,
    mode="Long/Short Max Sharpe",
    max_short=0.40,
    max_long=0.80,
    net_exposure=1.0,
    risk_free_rate=DEFAULT_RISK_FREE_RATE,
):
    """Optimize portfolio weights with short selling enabled (bounds in [-max_short, max_long])."""
    n_assets = returns.shape[1]
    equal_w = np.array([net_exposure / n_assets] * n_assets)
    if n_assets < 2 or len(returns) < 10:
        return equal_w

    mean_ann = returns.mean().values * TRADING_DAYS_PER_YEAR
    cov_ann = returns.cov().values * TRADING_DAYS_PER_YEAR
    init_w = np.array([net_exposure / n_assets] * n_assets)
    bounds = tuple((-float(max_short), float(max_long)) for _ in range(n_assets))
    constraints = ({"type": "eq", "fun": lambda w: np.sum(w) - net_exposure},)

    def port_vol(w):
        return float(np.sqrt(max(1e-12, np.dot(w.T, np.dot(cov_ann, w)))))

    def obj(w):
        v = port_vol(w)
        if "Min Variance" in mode:
            return v
        r = float(np.dot(w, mean_ann))
        rf = risk_free_rate * net_exposure
        return -(r - rf) / v

    res = minimize(obj, init_w, method="SLSQP", bounds=bounds, constraints=constraints)
    return res.x if res.success else equal_w


def _bs_put_price(spot, strike, t_years, r, sigma):
    if t_years <= 0 or sigma <= 0 or spot <= 0:
        return max(0.0, strike - spot)
    sqrt_t = np.sqrt(t_years)
    d1 = (np.log(spot / strike) + (r + 0.5 * sigma ** 2) * t_years) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    return float(strike * np.exp(-r * t_years) * norm.cdf(-d2) - spot * norm.cdf(-d1))


def compute_protective_put_overlay(
    portfolio_returns,
    strike_pct=0.95,
    tenor_days=21,
    vol_multiplier=1.0,
    risk_free_rate=DEFAULT_RISK_FREE_RATE,
):
    """Simulate a rolling protective Long Put overlay on a portfolio return series."""
    clean = portfolio_returns.dropna().copy()
    if clean.empty:
        return clean, {"avg_put_cost_pct": 0.0, "ann_hedge_cost_pct": 0.0, "cycles": 0, "payoffs_triggered": 0, "total_payoff_pct": 0.0}

    sigma_ann = max(0.05, float(clean.std()) * np.sqrt(TRADING_DAYS_PER_YEAR) * float(vol_multiplier))
    t_years = tenor_days / TRADING_DAYS_PER_YEAR
    put_cost_pct = _bs_put_price(1.0, float(strike_pct), t_years, risk_free_rate, sigma_ann)

    hedged = clean.copy()
    n = len(clean)
    cycles = 0
    payoffs_triggered = 0
    total_payoff_pct = 0.0

    for start_idx in range(0, n, tenor_days):
        end_idx = min(n, start_idx + tenor_days)
        cycles += 1
        # Deduct Black-Scholes put premium at start of hedge cycle
        hedged.iloc[start_idx] = (1.0 + hedged.iloc[start_idx]) * (1.0 - put_cost_pct) - 1.0

        # Evaluate terminal portfolio level for full/partial cycle and credit put payoff if ITM
        window_wealth = float((1.0 + clean.iloc[start_idx:end_idx]).prod())
        if window_wealth < strike_pct:
            payoff = float(strike_pct - window_wealth)
            hedged.iloc[end_idx - 1] = hedged.iloc[end_idx - 1] + payoff
            payoffs_triggered += 1
            total_payoff_pct += payoff * 100.0

    ann_cost_pct = put_cost_pct * (TRADING_DAYS_PER_YEAR / tenor_days) * 100.0
    return hedged, {
        "avg_put_cost_pct": round(put_cost_pct * 100.0, 2),
        "ann_hedge_cost_pct": round(ann_cost_pct, 2),
        "implied_vol_pct": round(sigma_ann * 100.0, 2),
        "cycles": cycles,
        "payoffs_triggered": payoffs_triggered,
        "total_payoff_pct": round(total_payoff_pct, 2),
    }


def compute_merton_credit_risk(
    market_cap_cr,
    total_debt_cr,
    equity_vol_ann,
    default_point_ratio=0.50,
    horizon_years=1.0,
    risk_free_rate=DEFAULT_RISK_FREE_RATE,
    lgd=0.45,
):
    """Solve Merton (1974) structural credit model for Distance-to-Default (DD) and 1Y Probability of Default (PD)."""
    if (
        market_cap_cr is None
        or total_debt_cr is None
        or pd.isna(market_cap_cr)
        or pd.isna(total_debt_cr)
        or float(market_cap_cr) <= 0
        or float(total_debt_cr) <= 0
    ):
        return None

    E = float(market_cap_cr)
    D = max(1.0, float(total_debt_cr) * float(default_point_ratio))
    sigma_E = max(0.05, float(equity_vol_ann))
    T = float(horizon_years)
    r = float(risk_free_rate)

    v_init = E + D * np.exp(-r * T)
    s_init = max(0.02, sigma_E * (E / v_init))

    def equations(vars_):
        V_A, sigma_A = vars_
        if V_A <= 1e-6 or sigma_A <= 1e-6:
            return [1e6, 1e6]
        sqrt_t = np.sqrt(T)
        d1 = (np.log(V_A / D) + (r + 0.5 * sigma_A ** 2) * T) / (sigma_A * sqrt_t)
        d2 = d1 - sigma_A * sqrt_t
        eq1 = V_A * norm.cdf(d1) - D * np.exp(-r * T) * norm.cdf(d2) - E
        eq2 = (V_A / E) * norm.cdf(d1) * sigma_A - sigma_E
        return [eq1, eq2]

    sol = root(equations, [v_init, s_init], method="hybr")
    if sol.success and sol.x[0] > 0 and sol.x[1] > 0:
        V_A, sigma_A = float(sol.x[0]), float(sol.x[1])
    else:
        V_A, sigma_A = v_init, s_init

    sqrt_t = np.sqrt(T)
    dd = (np.log(V_A / D) + (r - 0.5 * sigma_A ** 2) * T) / (sigma_A * sqrt_t)
    pd_prob = float(norm.cdf(-dd))
    expected_loss = pd_prob * float(lgd)
    spread_bps = (-np.log(max(1e-9, 1.0 - expected_loss)) / T) * 10000.0

    if pd_prob < 0.005:
        tier = "Low Credit Risk (IG)"
    elif pd_prob < 0.025:
        tier = "Moderate Credit Risk"
    else:
        tier = "Elevated Credit Risk"

    return {
        "default_point_cr": round(D, 0),
        "asset_value_cr": round(V_A, 0),
        "asset_vol_pct": round(sigma_A * 100.0, 2),
        "leverage_d_to_v": round((D / V_A) * 100.0, 1),
        "distance_to_default": round(float(dd), 2),
        "pd_pct": round(pd_prob * 100.0, 3),
        "expected_loss_pct": round(expected_loss * 100.0, 3),
        "credit_spread_bps": round(float(spread_bps), 1),
        "credit_tier": tier,
    }


def compute_portfolio_credit_risk(weights, credit_df):
    """Aggregate bank-level Merton credit metrics into portfolio-level credit risk using gross weights."""
    if credit_df.empty:
        return {}
    abs_w = np.abs(np.asarray(weights, dtype=float))
    gross = abs_w.sum()
    if gross <= 0:
        return {}
    norm_w = abs_w / gross
    aligned = credit_df.dropna(subset=["1Y PD (%)", "Distance-to-Default"])
    if aligned.empty:
        return {}
    w_map = dict(zip(credit_df.index, norm_w))
    w_sub = np.array([w_map.get(idx, 0.0) for idx in aligned.index])
    if w_sub.sum() <= 0:
        return {}
    w_sub = w_sub / w_sub.sum()

    port_pd = float(np.dot(w_sub, aligned["1Y PD (%)"].values))
    port_el = float(np.dot(w_sub, aligned["Expected Loss (%)"].values))
    port_dd = float(np.dot(w_sub, aligned["Distance-to-Default"].values))
    port_spread = float(np.dot(w_sub, aligned["Credit Spread (bps)"].values))
    worst_bank = aligned["1Y PD (%)"].idxmax()

    return {
        "portfolio_pd_pct": round(port_pd, 3),
        "portfolio_el_pct": round(port_el, 3),
        "portfolio_dd": round(port_dd, 2),
        "portfolio_spread_bps": round(port_spread, 1),
        "highest_pd_bank": worst_bank,
        "highest_pd_pct": round(float(aligned.loc[worst_bank, "1Y PD (%)"]), 3),
    }

