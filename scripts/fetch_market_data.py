"""Download daily prices for NVDA, the S&P 500 and the Nasdaq Composite.

Writes data/market_prices.csv (long format: Date, ticker, close) so the
notebook can run without network access. Prices are split/dividend-adjusted
closes from Yahoo Finance via yfinance.

Usage:  python scripts/fetch_market_data.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "market_prices.csv"

TICKERS = {"NVDA": "NVDA", "^GSPC": "SP500", "^IXIC": "NASDAQ"}
# Start a little before the headline window so the first day has a prior close.
START = "2026-09-15"
END = "2026-12-05"  # yfinance end is exclusive -> last row is 2026-12-04


def main() -> None:
    raw = yf.download(
        list(TICKERS), start=START, end=END, auto_adjust=True, progress=False
    )
    close = raw["Close"].rename(columns=TICKERS)
    close.index.name = "Date"
    long = (
        close.reset_index()
        .melt(id_vars="Date", var_name="ticker", value_name="close")
        .dropna()
        .sort_values(["ticker", "Date"])
    )
    long["Date"] = long["Date"].dt.date
    OUT.parent.mkdir(parents=True, exist_ok=True)
    long.to_csv(OUT, index=False, float_format="%.4f")
    print(f"{len(long)} rows, {long['Date'].min()} to {long['Date'].max()} -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
