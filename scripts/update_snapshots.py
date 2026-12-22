"""Download price history and fundamentals from Yahoo Finance into data/.

Run locally or from the GitHub Action:  python scripts/update_snapshots.py
The Streamlit app reads these files when Yahoo blocks live requests.
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from utils import data as d  # noqa: E402

d.ALLOW_SNAPSHOT_FALLBACK = False  # only store genuine live data

d.PRICE_DIR.mkdir(parents=True, exist_ok=True)
tickers = list(d.BANK_OPTIONS.values()) + list(d.BENCHMARK_OPTIONS.values())

failed = []
for t in tickers:
    hist = d._fetch_history_live(t, period="10y", interval="1d")
    if hist.empty:
        print(f"FAILED  {t}: no data returned")
        failed.append(t)
        continue
    hist.to_csv(d._snapshot_path(t))
    print(f"OK      {t}: {len(hist)} rows, last {hist.index[-1].date()}")

# Fundamentals: keep the previous value wherever the new fetch has a gap.
fund = d.get_bank_fundamentals(force_refresh=True)
old = d._load_fundamentals_snapshot()
if not old.empty:
    fund = fund.set_index("Bank")
    common_cols = [c for c in fund.columns if c in old.columns]
    if common_cols:
        fund[common_cols] = fund[common_cols].combine_first(old[common_cols])
    fund = fund.reset_index()
if fund["Price (₹)"].isna().any():
    print("FAILED  fundamentals: some banks have no price")
    failed.append("fundamentals")
else:
    fund.to_csv(d.FUNDAMENTALS_FILE, index=False)
    print(f"OK      fundamentals for {len(fund)} banks")

if failed:
    sys.exit(f"Incomplete update, failed: {failed}")
