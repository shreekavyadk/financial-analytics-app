import time
from datetime import timedelta
from pathlib import Path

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
    "Bank of Baroda": "BANKBARODA.NS",
    "HDFC Bank": "HDFCBANK.NS",
    "ICICI Bank": "ICICIBANK.NS",
    "Axis Bank": "AXISBANK.NS",
    "Kotak Mahindra Bank": "KOTAKBANK.NS",
    "IndusInd Bank": "INDUSINDBK.NS",
    "Federal Bank": "FEDERALBNK.NS",
    "IDFC First Bank": "IDFCFIRSTB.NS",
    "Bandhan Bank": "BANDHANBNK.NS",
}

BANK_SECTORS = {
    "Union Bank of India": "PSU",
    "State Bank of India": "PSU",
    "Indian Overseas Bank": "PSU",
    "Central Bank of India": "PSU",
    "Bank of Baroda": "PSU",
    "HDFC Bank": "Private",
    "ICICI Bank": "Private",
    "Axis Bank": "Private",
    "Kotak Mahindra Bank": "Private",
    "IndusInd Bank": "Private",
    "Federal Bank": "Private",
    "IDFC First Bank": "Private",
    "Bandhan Bank": "Private",
}

PSU_BANKS = [name for name, sec in BANK_SECTORS.items() if sec == "PSU"]
PRIVATE_BANKS = [name for name, sec in BANK_SECTORS.items() if sec == "Private"]

FNO_ELIGIBLE_BANKS = {
    "Union Bank of India": True,
    "State Bank of India": True,
    "Indian Overseas Bank": False,
    "Central Bank of India": False,
    "Bank of Baroda": True,
    "HDFC Bank": True,
    "ICICI Bank": True,
    "Axis Bank": True,
    "Kotak Mahindra Bank": True,
    "IndusInd Bank": True,
    "Federal Bank": True,
    "IDFC First Bank": True,
    "Bandhan Bank": True,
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

# Stored snapshots (refreshed by scripts/update_snapshots.py) used when Yahoo
# blocks or rate-limits the server, which is common on shared cloud IPs.
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
PRICE_DIR = DATA_DIR / "prices"
FUNDAMENTALS_FILE = DATA_DIR / "fundamentals.csv"
ALLOW_SNAPSHOT_FALLBACK = True  # the update script sets this to False

PERIOD_DAYS = {"1mo": 31, "3mo": 93, "6mo": 186, "1y": 366, "2y": 731, "5y": 1827, "10y": 3653, "max": None}
FETCH_ATTEMPTS = 2
RETRY_DELAY = 0.5
SNAPSHOT_MAX_AGE_DAYS = 3  # use stored data without calling Yahoo while it is this fresh
LIVE_COOLDOWN_SECONDS = 300  # after a failed live fetch, skip Yahoo for 5 minutes so pages stay responsive
_live_failed_at = 0.0


def _live_blocked():
    return ALLOW_SNAPSHOT_FALLBACK and (time.time() - _live_failed_at) < LIVE_COOLDOWN_SECONDS


def _mark_live(ok):
    global _live_failed_at
    _live_failed_at = 0.0 if ok else time.time()


def _retry(fn, attempts=FETCH_ATTEMPTS, delay=RETRY_DELAY):
    """Call fn(); retry with growing delay. Re-raises the last error."""
    last_exc = None
    for i in range(attempts):
        try:
            return fn()
        except Exception as exc:  # yfinance raises several different error types
            last_exc = exc
            time.sleep(delay * (i + 1))
    raise last_exc


def _snapshot_path(ticker):
    return PRICE_DIR / f"{ticker.replace('^', '_')}.csv"


def _load_snapshot(ticker):
    path = _snapshot_path(ticker)
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path, index_col=0)
    df.index = pd.to_datetime(df.index, utc=True).tz_convert("Asia/Kolkata")
    return df.sort_index()


def _slice_snapshot(df, period, interval, start, end):
    """Cut a stored daily snapshot to the requested range and interval."""
    if df.empty:
        return df
    naive = df.index.tz_localize(None).normalize()
    if start is not None and end is not None:
        mask = (naive >= pd.Timestamp(start)) & (naive <= pd.Timestamp(end))
        out = df[mask]
    else:
        days = PERIOD_DAYS.get(period)
        out = df if days is None else df[naive >= naive.max() - pd.Timedelta(days=days)]
    if interval in ("1wk", "1mo") and not out.empty:
        rule = "W-FRI" if interval == "1wk" else "ME"
        agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
        agg = {k: v for k, v in agg.items() if k in out.columns}
        try:
            out = out.resample(rule).agg(agg).dropna(subset=["Close"])
        except ValueError:  # older pandas
            out = out.resample("M").agg(agg).dropna(subset=["Close"])
    return out


def _fetch_history_live(ticker, period="1y", interval="1d", start=None, end=None):
    if _live_blocked():
        return pd.DataFrame()
    ticker_obj = yf.Ticker(ticker)

    def _call():
        if start is not None and end is not None:
            inclusive_end = (end + timedelta(days=1)).isoformat()
            data = ticker_obj.history(
                start=start.isoformat(), end=inclusive_end, interval=interval, auto_adjust=True
            )
        else:
            data = ticker_obj.history(period=period, interval=interval, auto_adjust=True)
        if data is None or data.empty:
            raise ValueError(f"Empty response for {ticker}")
        return data

    try:
        data = _retry(_call)
        _mark_live(True)
        return data
    except Exception:
        _mark_live(False)
        return pd.DataFrame()


def _fetch_history(ticker, period="1y", interval="1d", start=None, end=None):
    """Fetch live data from Yahoo Finance first; fall back to stored snapshots if unavailable."""
    data = _fetch_history_live(ticker, period, interval, start, end)
    if not data.empty:
        data.attrs["source"] = "live"
        return data
    if ALLOW_SNAPSHOT_FALLBACK:
        snap = _slice_snapshot(_load_snapshot(ticker), period, interval, start, end)
        if not snap.empty:
            snap.attrs["source"] = "snapshot"
            return snap
    return pd.DataFrame()


# Failures raise instead of returning empty results, so st.cache_data never
# caches a failed fetch (exceptions are not cached).
@st.cache_data(ttl=900, show_spinner=False)
def get_stock_data(ticker, period="1y", interval="1d", start=None, end=None):
    """Return historical market data for a single ticker."""
    data = _fetch_history(ticker, period=period, interval=interval, start=start, end=end)
    if data.empty:
        raise ValueError(
            f"No data found for {ticker}: Yahoo Finance returned nothing and no stored snapshot exists."
        )
    return data


@st.cache_data(ttl=900, show_spinner=False)
def get_multiple_stock_data(
    tickers,
    period="1y",
    start=None,
    end=None,
    use_readable_names=True,
):
    """Return aligned closing prices for multiple tickers."""
    stock_data = {}
    missing = []
    snapshot_used = []

    for ticker in tickers:
        data = _fetch_history(ticker, period=period, interval="1d", start=start, end=end)
        if data.empty:
            missing.append(ticker)
            continue
        label = TICKER_TO_LABEL.get(ticker, ticker) if use_readable_names else ticker
        stock_data[label] = data["Close"]
        if data.attrs.get("source") == "snapshot":
            snapshot_used.append(ticker)

    if not stock_data:
        raise ValueError("No market data could be retrieved from Yahoo Finance or stored snapshots.")

    prices = pd.DataFrame(stock_data).dropna(how="all")
    prices.attrs["missing_tickers"] = missing
    prices.attrs["snapshot_tickers"] = snapshot_used
    return prices


def show_data_notices(df):
    """Optional helper: call on a result of get_multiple_stock_data/get_stock_data to surface problems."""
    attrs = getattr(df, "attrs", {})
    if attrs.get("missing_tickers"):
        st.warning("No data could be loaded for: " + ", ".join(attrs["missing_tickers"]))
    if attrs.get("snapshot_tickers") or attrs.get("source") == "snapshot":
        st.info("Yahoo Finance was unreachable, so stored snapshot data is shown for some or all tickers.")


@st.cache_data(ttl=900, show_spinner=False)
def _get_fast_and_history_metrics(ticker):
    """Price, market cap, 52W range and 1Y returns. Raises if nothing could be fetched (so it is not cached)."""
    ticker_obj = yf.Ticker(ticker)
    price = mcap = high_52w = low_52w = None

    try:
        if _live_blocked():
            raise RuntimeError("live data on cooldown")
        fi = ticker_obj.fast_info
        price = fi.get("lastPrice") or fi.get("regularMarketPrice")
        mcap = fi.get("marketCap")
        high_52w = fi.get("yearHigh")
        low_52w = fi.get("yearLow")
        _mark_live(True)
    except Exception:
        _mark_live(False)

    hist = _fetch_history(ticker, period="1y", interval="1d")
    if not hist.empty:
        if price is None:
            price = float(hist["Close"].iloc[-1])
        if high_52w is None:
            high_52w = float(hist["High"].max())
        if low_52w is None:
            low_52w = float(hist["Low"].min())

    if price is None and hist.empty:
        raise ValueError(f"No price data for {ticker}")

    return {
        "price": float(price) if price is not None else None,
        "mcap": float(mcap) if mcap is not None else None,
        "high_52w": float(high_52w) if high_52w is not None else None,
        "low_52w": float(low_52w) if low_52w is not None else None,
        "returns": hist["Close"].pct_change().dropna() if not hist.empty else pd.Series(dtype=float),
    }


def _safe_metrics(ticker):
    try:
        return _get_fast_and_history_metrics(ticker)
    except Exception:
        return {"price": None, "mcap": None, "high_52w": None, "low_52w": None, "returns": pd.Series(dtype=float)}


@st.cache_data(ttl=21600, show_spinner=False)
def _fetch_info_cached(ticker):
    """Yahoo .info (quoteSummary). Raises when empty so a failure is never cached."""
    if _live_blocked():
        raise ValueError("live data on cooldown")
    try:
        raw = yf.Ticker(ticker).info or {}
    except Exception:
        _mark_live(False)
        raise
    if not any(raw.get(k) is not None for k in ("trailingPE", "priceToBook", "returnOnEquity")):
        raise ValueError(f"Yahoo returned no fundamentals for {ticker}")
    return raw


def _fetch_ticker_info(ticker):
    try:
        return _fetch_info_cached(ticker)
    except Exception:
        return {}


def _load_fundamentals_snapshot():
    if FUNDAMENTALS_FILE.exists():
        try:
            return pd.read_csv(FUNDAMENTALS_FILE).set_index("Bank")
        except Exception:
            pass
    return pd.DataFrame()


def get_bank_fundamentals(force_refresh=False):
    """Valuation snapshot; live Yahoo values first, stored snapshot fills any gaps."""
    if force_refresh:
        _mark_live(True)
        _fetch_info_cached.clear()
        _get_fast_and_history_metrics.clear()

    bench_returns = _safe_metrics(BENCHMARK_OPTIONS["Nifty 50"])["returns"]

    rows = []
    for name, ticker in BANK_OPTIONS.items():
        info = _fetch_ticker_info(ticker)
        fallback = _safe_metrics(ticker)

        price = info.get("currentPrice") or info.get("regularMarketPrice") or fallback["price"]
        mcap = info.get("marketCap") or fallback["mcap"]
        high_52w = info.get("fiftyTwoWeekHigh") or fallback["high_52w"]
        low_52w = info.get("fiftyTwoWeekLow") or fallback["low_52w"]
        roe = info.get("returnOnEquity")
        beta = info.get("beta")
        total_debt = info.get("totalDebt")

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
                "Sector": BANK_SECTORS.get(name, "PSU"),
                "Ticker": ticker,
                "Price (₹)": round(float(price), 2) if price is not None else None,
                "Market Cap (₹ Cr)": round(float(mcap) / 1e7, 0) if mcap is not None else None,
                "Total Debt (₹ Cr)": round(float(total_debt) / 1e7, 0) if total_debt is not None else None,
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

    df = pd.DataFrame(rows)

    # Fill gaps (None/NaN) from the stored snapshot so the dashboard is never blank.
    snap = _load_fundamentals_snapshot() if ALLOW_SNAPSHOT_FALLBACK else pd.DataFrame()
    filled = False
    if not snap.empty:
        for i, row in df.iterrows():
            if row["Bank"] not in snap.index:
                continue
            for col in df.columns:
                if col in ("Bank", "Ticker") or col not in snap.columns:
                    continue
                if pd.isna(row[col]) and not pd.isna(snap.at[row["Bank"], col]):
                    df.at[i, col] = snap.at[row["Bank"], col]
                    filled = True
    df.attrs["filled_from_snapshot"] = filled
    return df


@st.cache_data(ttl=900, show_spinner=False)
def get_data_last_updated():
    """Return the latest market data date across stored NSE snapshots (YYYY-MM-DD)."""
    latest_dates = []
    for ticker in list(BANK_OPTIONS.values()) + list(BENCHMARK_OPTIONS.values()):
        path = _snapshot_path(ticker)
        if not path.exists():
            continue
        try:
            dates = pd.read_csv(path, usecols=[0]).iloc[:, 0]
            if not dates.empty:
                ts = pd.to_datetime(dates.iloc[-1], utc=True, errors="coerce")
                if pd.notna(ts):
                    latest_dates.append(ts.tz_convert("Asia/Kolkata").date())
        except Exception:
            continue

    if latest_dates:
        return max(latest_dates).isoformat()

    if FUNDAMENTALS_FILE.exists():
        return pd.Timestamp(FUNDAMENTALS_FILE.stat().st_mtime, unit="s").date().isoformat()

    return pd.Timestamp.now(tz="Asia/Kolkata").date().isoformat()


# ============================================================
# ########## END CUSTOMIZATION ZONE ##########
# ============================================================
