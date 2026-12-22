# Investopedia | Indian PSU & Private Bank Analytics

An interactive closed-loop financial analytics application built with Python and Streamlit covering **5 PSU Banks** (`SBIN.NS`, `UNIONBANK.NS`, `IOB.NS`, `CENTRALBK.NS`, `BANKBARODA.NS`) and **8 Private Sector Banks** (`HDFCBANK.NS`, `ICICIBANK.NS`, `AXISBANK.NS`, `KOTAKBANK.NS`, `INDUSINDBK.NS`, `FEDERALBNK.NS`, `IDFCFIRSTB.NS`, `BANDHANBNK.NS`).

## Modules

- **Bank Screener & Scanner** — Valuation snapshot (`P/B`, `P/E`, `ROE`, Dividend Yield), technical regimes, and relative strength vs. Nifty Bank
- **Portfolio Analysis** — Equal, Risk Parity, Custom, Max Sharpe, and Min Variance portfolios with drawdown and benchmark tracking
- **Efficient Frontier & Monte Carlo** — Markowitz frontier simulation, GBM price projections, and VaR / Expected Shortfall (CVaR)
- **Pairs Trading Lab** — Engle-Granger cointegration tests, spread Z-scores, and mean-reversion backtests
- **GARCH Modelling** — `GARCH`, `GJR-GARCH`, and `EGARCH` conditional volatility and multi-day forecasts
- **Algorithmic Trading** — `SMA`, `EMA`, `RSI`, and `MACD` backtests with transaction costs, trade logs, and parameter heatmaps
- **Moving Averages** — Candlestick/line charts, volume bars, and SMA overlays with custom date ranges
- **Financial Analytics** — Normalized comparison, rolling volatility, correlation matrix, market beta, and calendar seasonality

## Data Source

Historical market data and fundamentals are retrieved from Yahoo Finance using `yfinance`. Benchmarks include `Nifty 50` (`^NSEI`) and `Nifty Bank` (`^NSEBANK`).

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/vamsi091000/financial-analytics-app.git
cd financial-analytics-app
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the application

```bash
streamlit run app.py
```

## Disclaimer

This project is intended for educational and research purposes only. It does not constitute investment advice.
