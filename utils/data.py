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


@st.cache_data(ttl=1800)
def get_bank_fundamentals():
    """Fetch valuation and fundamental snapshot for all tracked PSU banks."""
    rows = []
    for name, ticker in BANK_OPTIONS.items():
        info = yf.Ticker(ticker).info or {}
        mcap = info.get("marketCap")
        roe = info.get("returnOnEquity")
        price = info.get("currentPrice")
        high_52w = info.get("fiftyTwoWeekHigh")
        low_52w = info.get("fiftyTwoWeekLow")
        dist_high = ((price / high_52w) - 1.0) * 100.0 if price and high_52w else None
        rows.append(
            {
                "Bank": name,
                "Ticker": ticker,
                "Price (₹)": round(float(price), 2) if price else None,
                "Market Cap (₹ Cr)": round(float(mcap) / 1e7, 0) if mcap else None,
                "Trailing P/E": round(float(info["trailingPE"]), 2) if info.get("trailingPE") else None,
                "Price / Book": round(float(info["priceToBook"]), 2) if info.get("priceToBook") else None,
                "ROE (%)": round(float(roe) * 100.0, 2) if roe is not None else None,
                "Div. Yield (%)": round(float(info["dividendYield"]), 2) if info.get("dividendYield") is not None else None,
                "Beta": round(float(info["beta"]), 2) if info.get("beta") is not None else None,
                "52W Low (₹)": round(float(low_52w), 2) if low_52w else None,
                "52W High (₹)": round(float(high_52w), 2) if high_52w else None,
                "From 52W High (%)": round(float(dist_high), 2) if dist_high is not None else None,
            }
        )
    return pd.DataFrame(rows)


# ============================================================
# ########## END CUSTOMIZATION ZONE ##########
# ============================================================
