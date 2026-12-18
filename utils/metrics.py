import numpy as np
import pandas as pd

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

