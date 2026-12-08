"""Collect candidate AI-related financial headlines from Google News RSS.

This script documents where the independent headline set came from. It is NOT
run by the notebook: its output (data/raw/headline_candidates.csv) and the
hand-labeled sample (data/headlines_labeled.csv) are committed to the repo so
the analysis runs offline.

Steps
1. Query Google News RSS with several AI / chip / market search terms, one
   calendar week at a time, between START and END.
2. Keep headlines from a whitelist of mainstream news and financial outlets.
3. Keep headlines that match a broad AI/tech keyword list (CANDIDATE_PATTERN).
4. Drop duplicate titles.
5. Write every surviving candidate to data/raw/headline_candidates.csv.
6. Apply the stricter AI filter (AI_PATTERN), then sample at most PER_DAY
   headlines per trading day (fixed seed, preferring different outlets) and
   write data/headlines_to_label.csv for manual labeling.

Usage:
  python scripts/collect_headlines.py --resample  # re-draw the sample from the saved candidates
  python scripts/collect_headlines.py --force     # re-fetch from Google News (overwrites candidates)

Re-fetching will not reproduce the committed candidate list exactly, because
Google News search results change over time. --resample reproduces
data/headlines_to_label.csv exactly.
"""

from __future__ import annotations

import re
import time
import urllib.parse
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW_OUT = ROOT / "data" / "raw" / "headline_candidates.csv"
SAMPLE_OUT = ROOT / "data" / "headlines_to_label.csv"
MARKET_CSV = ROOT / "data" / "market_prices.csv"

START = pd.Timestamp("2026-10-01")
END = pd.Timestamp("2026-12-04")  # last trading day included
PER_DAY = 3
SEED = 507

QUERIES = [
    "Nvidia stock",
    "AI stocks",
    "chip stocks",
    "tech stocks AI",
    "AI selloff OR \"AI bubble\"",
    "stock market artificial intelligence",
]

SOURCES = {
    "Reuters", "Associated Press", "AP News", "CNBC", "Bloomberg", "Bloomberg.com",
    "The Wall Street Journal", "WSJ", "Barron's", "MarketWatch", "Yahoo Finance",
    "Financial Times", "The New York Times", "CNN", "CNN Business", "Fortune",
    "Business Insider", "Investopedia", "Axios", "The Washington Post", "BBC",
    "Al Jazeera", "The Hill", "Fox Business", "Investor's Business Daily",
    "The Guardian", "NPR", "Morningstar", "Kiplinger", "The Economist",
}

# Broad keyword filter used when saving candidates.
CANDIDATE_PATTERN = re.compile(
    r"nvidia|\bai\b|a\.i\.|artificial intelligence|chip|semiconductor|openai|"
    r"anthropic|data cent|gpu|jensen|huang|\btech\b|nasdaq",
    re.IGNORECASE,
)
# Stricter filter applied before sampling: drops "blue-chip", "non-tech" and
# Nasdaq-only headlines that are not about AI.
AI_PATTERN = re.compile(
    r"nvidia|\bai\b|a\.i\.|artificial intelligence|(?<!blue-)chip|semiconductor|"
    r"openai|anthropic|data cent|gpu|jensen|huang|(?<!non-)\btech\b",
    re.IGNORECASE,
)


def fetch(query: str, after: pd.Timestamp, before: pd.Timestamp) -> list[dict]:
    q = f"{query} after:{after:%Y-%m-%d} before:{before:%Y-%m-%d}"
    url = (
        "https://news.google.com/rss/search?q="
        + urllib.parse.quote(q)
        + "&hl=en-US&gl=US&ceid=US:en"
    )
    resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0 (research script)"}, timeout=30)
    resp.raise_for_status()
    root = ET.fromstring(resp.content)
    rows = []
    for item in root.iter("item"):
        source = (item.findtext("source") or "").strip()
        title = (item.findtext("title") or "").strip()
        suffix = f" - {source}"
        if source and title.endswith(suffix):
            title = title[: -len(suffix)].strip()
        pub = parsedate_to_datetime(item.findtext("pubDate"))
        rows.append(
            {
                "published": pub.date().isoformat(),
                "source": source,
                "headline": title,
                "url": item.findtext("link"),
                "query": query,
            }
        )
    return rows


def collect() -> pd.DataFrame:
    rows = []
    week_starts = pd.date_range(START, END, freq="7D")
    for q in QUERIES:
        for ws in week_starts:
            we = min(ws + pd.Timedelta(days=7), END + pd.Timedelta(days=1))
            try:
                rows += fetch(q, ws, we)
            except Exception as exc:  # network hiccup: report and keep going
                print(f"failed: {q!r} {ws:%Y-%m-%d}: {exc}")
            time.sleep(1.0)
    df = pd.DataFrame(rows)
    df["published"] = pd.to_datetime(df["published"])
    df = df[(df["published"] >= START) & (df["published"] <= END)]
    df = df[df["source"].isin(SOURCES)]
    df = df[df["headline"].str.contains(CANDIDATE_PATTERN)]
    df["norm"] = df["headline"].str.lower().str.replace(r"[^a-z0-9 ]", "", regex=True).str.strip()
    df = df.drop_duplicates("norm").drop(columns="norm")
    return df.sort_values(["published", "source", "headline"]).reset_index(drop=True)


def to_trading_day(dates: pd.Series, trading_days: pd.DatetimeIndex) -> pd.Series:
    """Map each date to the same trading day, or the next one if the market was closed."""
    pos = trading_days.searchsorted(dates.values, side="left")
    out = pd.Series(pd.NaT, index=dates.index, dtype="datetime64[ns]")
    ok = pos < len(trading_days)
    out[ok] = trading_days[pos[ok]]
    return out


def pick_day(g: pd.DataFrame) -> pd.DataFrame:
    """Random headlines for one trading day, preferring different outlets."""
    g = g.sample(frac=1.0, random_state=SEED)
    g = g.assign(_dup=g["source"].duplicated()).sort_values("_dup", kind="stable")
    return g.head(PER_DAY).drop(columns="_dup")


def sample(df: pd.DataFrame) -> pd.DataFrame:
    prices = pd.read_csv(MARKET_CSV, parse_dates=["Date"])
    trading_days = pd.DatetimeIndex(prices["Date"].sort_values().unique())
    df = df[df["headline"].str.contains(AI_PATTERN)].copy()
    df["trading_day"] = to_trading_day(df["published"], trading_days)
    df = df.dropna(subset=["trading_day"])
    df = df[df["trading_day"] <= END]
    picked = (
        df.groupby("trading_day", group_keys=False)
        .apply(pick_day)
        .sort_values(["published", "source", "headline"])
        .reset_index(drop=True)
    )
    picked.insert(0, "id", range(1, len(picked) + 1))
    return picked[["id", "published", "source", "headline", "url"]]


if __name__ == "__main__":
    import sys

    RAW_OUT.parent.mkdir(parents=True, exist_ok=True)
    if "--force" in sys.argv or not RAW_OUT.exists():
        cands = collect()
        cands.to_csv(RAW_OUT, index=False)
    elif "--resample" in sys.argv:
        cands = pd.read_csv(RAW_OUT, parse_dates=["published"])
    else:
        sys.exit(f"{RAW_OUT.relative_to(ROOT)} exists. Use --resample to re-draw the sample from it, "
                 "or --force to re-fetch from Google News and overwrite it.")
    print(f"{len(cands)} candidate headlines -> {RAW_OUT.relative_to(ROOT)}")
    if MARKET_CSV.exists():
        s = sample(cands)
        s["published"] = s["published"].dt.date
        s.to_csv(SAMPLE_OUT, index=False)
        print(f"{len(s)} sampled headlines -> {SAMPLE_OUT.relative_to(ROOT)}")
    else:
        print("market_prices.csv missing: run scripts/fetch_market_data.py first, then rerun.")
