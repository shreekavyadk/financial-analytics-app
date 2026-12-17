from datetime import timedelta
import pandas as pd
import streamlit as st
import yfinance as yf


# ============================================================
# ########## MAKE CHANGES HERE: DATA FETCHING SETTINGS ##########
# ============================================================

BANK_OPTIONS = {
    "Union Bank of India": "UNIONBANK.NS",
    "State Bank of India": "SBIN.NS",
    "Indian Overseas Bank": "IOB.NS",
    "Central Bank of India": "CENTRALBK.NS",
}

TICKER_TO_BANK = {ticker: name for name, ticker in BANK_OPTIONS.items()}

BENCHMARK_OPTIONS = {
    "Nifty 50": "^NSEI",
    "Nifty Bank": "^NSEBANK",
}

TICKER_TO_LABEL = {
    **TICKER_TO_BANK,
    **{ticker: name for name, ticker in BENCHMARK_OPTIONS.items()},
}


def _fetch_history(ticker, period="1y", interval="1d", start=None, end=None):
    """Fetch OHLCV history from Yahoo Finance for a period or date range."""
    ticker_obj = yf.Ticker(ticker)
    if start is not None and end is not None:
        inclusive_end = (end + timedelta(days=1)).isoformat()
        return ticker_obj.history(
            start=start.isoformat(),
            end=inclusive_end,
            interval=interval,
            auto_adjust=True,
        )
    return ticker_obj.history(
        period=period,
        interval=interval,
        auto_adjust=True,
    )


@st.cache_data(ttl=900)
def get_stock_data(ticker, period="1y", interval="1d", start=None, end=None):
    """Return historical market data for a single ticker."""
    data = _fetch_history(ticker, period=period, interval=interval, start=start, end=end)
    if data.empty:
        raise ValueError(f"No data found for {ticker}")
    return data


@st.cache_data(ttl=900)
def get_multiple_stock_data(
    tickers,
    period="1y",
    start=None,
    end=None,
    use_readable_names=True,
):
    """Return aligned closing prices for multiple tickers."""
    stock_data = {}

    for ticker in tickers:
        data = _fetch_history(ticker, period=period, interval="1d", start=start, end=end)
        if not data.empty:
            label = TICKER_TO_LABEL.get(ticker, ticker) if use_readable_names else ticker
            stock_data[label] = data["Close"]

    if not stock_data:
        raise ValueError("No market data could be retrieved.")

    prices = pd.DataFrame(stock_data)
    return prices.dropna(how="all")


@st.cache_data(ttl=900)
def _get_fast_and_history_metrics(ticker):
    """Fetch resilient price, market cap, 52W range, and 1Y beta without quoteSummary."""
    ticker_obj = yf.Ticker(ticker)
    price = None
    mcap = None
    high_52w = None
    low_52w = None

    try:
        fi = ticker_obj.fast_info
        price = fi.get("lastPrice") or fi.get("regularMarketPrice")
        mcap = fi.get("marketCap")
        high_52w = fi.get("yearHigh")
        low_52w = fi.get("yearLow")
    except Exception:
        pass

    hist = pd.DataFrame()
    try:
        hist = ticker_obj.history(period="1y", interval="1d", auto_adjust=True)
    except Exception:
        pass

    if not hist.empty:
        if price is None:
            price = float(hist["Close"].iloc[-1])
        if high_52w is None:
            high_52w = float(hist["High"].max())
        if low_52w is None:
            low_52w = float(hist["Low"].min())

    return {
        "price": float(price) if price is not None else None,
        "mcap": float(mcap) if mcap is not None else None,
        "high_52w": float(high_52w) if high_52w is not None else None,
        "low_52w": float(low_52w) if low_52w is not None else None,
        "returns": hist["Close"].pct_change().dropna() if not hist.empty else pd.Series(dtype=float),
    }


def _fetch_ticker_info(ticker):
    """Fetch Yahoo Finance .info dict; only cache in session_state when populated."""
    cache = st.session_state.setdefault("_bank_info_cache", {})
    if ticker in cache:
        return cache[ticker]

    info = {}
    try:
        raw = yf.Ticker(ticker).info or {}
        if any(raw.get(k) is not None for k in ("trailingPE", "priceToBook", "returnOnEquity")):
            info = raw
            cache[ticker] = info
    except Exception:
        info = {}
    return info


def get_bank_fundamentals(force_refresh=False):
    """Fetch valuation and fundamental snapshot with fast_info and 1Y history fallbacks."""
    if force_refresh:
        st.session_state.pop("_bank_info_cache", None)
        _get_fast_and_history_metrics.clear()

    bench_returns = _get_fast_and_history_metrics(BENCHMARK_OPTIONS["Nifty 50"])["returns"]

    rows = []
    for name, ticker in BANK_OPTIONS.items():
        info = _fetch_ticker_info(ticker)
        fallback = _get_fast_and_history_metrics(ticker)

        price = info.get("currentPrice") or info.get("regularMarketPrice") or fallback["price"]
        mcap = info.get("marketCap") or fallback["mcap"]
        high_52w = info.get("fiftyTwoWeekHigh") or fallback["high_52w"]
        low_52w = info.get("fiftyTwoWeekLow") or fallback["low_52w"]
        roe = info.get("returnOnEquity")
        beta = info.get("beta")

        if beta is None and not fallback["returns"].empty and not bench_returns.empty:
            aligned = pd.concat([fallback["returns"], bench_returns], axis=1).dropna()
            if len(aligned) >= 20:
                var_b = aligned.iloc[:, 1].var()
                if var_b and not pd.isna(var_b):
                    beta = float(aligned.iloc[:, 0].cov(aligned.iloc[:, 1]) / var_b)

        dist_high = ((price / high_52w) - 1.0) * 100.0 if price and high_52w else None
        rows.append(
            {
                "Bank": name,
                "Ticker": ticker,
                "Price (₹)": round(float(price), 2) if price is not None else None,
                "Market Cap (₹ Cr)": round(float(mcap) / 1e7, 0) if mcap is not None else None,
                "Trailing P/E": round(float(info["trailingPE"]), 2) if info.get("trailingPE") is not None else None,
                "Price / Book": round(float(info["priceToBook"]), 2) if info.get("priceToBook") is not None else None,
                "ROE (%)": round(float(roe) * 100.0, 2) if roe is not None else None,
                "Div. Yield (%)": round(float(info["dividendYield"]), 2) if info.get("dividendYield") is not None else None,
                "Beta": round(float(beta), 2) if beta is not None else None,
                "52W Low (₹)": round(float(low_52w), 2) if low_52w is not None else None,
                "52W High (₹)": round(float(high_52w), 2) if high_52w is not None else None,
                "From 52W High (%)": round(float(dist_high), 2) if dist_high is not None else None,
            }
        )
    return pd.DataFrame(rows)


# ============================================================
# ########## END CUSTOMIZATION ZONE ##########
# ============================================================
