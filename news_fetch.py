#!/usr/bin/env python3
"""
Multi-source news fetcher for stocks (India-friendly).

Sources (used if available):
  1) yfinance Ticker.news (no key, but often sparse)
  2) NewsAPI (set env NEWSAPI_KEY)
  3) Finnhub company-news (set env FINNHUB_KEY)
  4) Alpha Vantage news (set env ALPHAVANTAGE_KEY)

Writes: data/<TICKER>_news.csv with a normalized schema.
"""

import argparse, os, datetime as dt, time, json
from typing import List, Dict
import pandas as pd
import yfinance as yf
import requests

COMMON_NSE = {
    "RELIANCE":"RELIANCE.NS","TCS":"TCS.NS","INFY":"INFY.NS","HDFCBANK":"HDFCBANK.NS","ICICIBANK":"ICICIBANK.NS",
    "SBIN":"SBIN.NS","ITC":"ITC.NS","LT":"LT.NS","BHARTIARTL":"BHARTIARTL.NS","HINDUNILVR":"HINDUNILVR.NS","HAL":"HAL.NS"
}

def normalize_ticker(t: str) -> str:
    t = t.strip().upper()
    if t in COMMON_NSE: return COMMON_NSE[t]
    if t.endswith(".NS") or t.endswith(".BO"): return t
    return f"{t}.NS"  # default to NSE

def _utc(ts: dt.datetime) -> dt.datetime:
    # ensure aware UTC
    if ts.tzinfo is None:
        return ts.replace(tzinfo=dt.timezone.utc)
    return ts.astimezone(dt.timezone.utc)

def _ts_to_utc(ts) -> dt.datetime | None:
    if ts is None: return None
    if isinstance(ts, (int, float)):
        try:
            return dt.datetime.fromtimestamp(ts, tz=dt.timezone.utc)
        except Exception:
            return None
    try:
        t = pd.to_datetime(ts, utc=True).to_pydatetime()
        return t
    except Exception:
        return None

def fetch_yf_news(ticker_norm: str) -> List[Dict]:
    out = []
    try:
        t = yf.Ticker(ticker_norm)
        name = t.info.get("longName") or t.info.get("shortName") or ticker_norm
        for n in (t.news or []):
            pub = _ts_to_utc(n.get("providerPublishTime"))
            out.append({
                "source": "yfinance",
                "symbol": ticker_norm,
                "company": name,
                "title": n.get("title") or "",
                "summary": "",
                "link": n.get("link"),
                "publisher": n.get("publisher"),
                "publish_utc": pub,
            })
    except Exception:
        pass
    return out

def fetch_newsapi(company: str, lookback_days: int) -> List[Dict]:
    key = os.getenv("NEWSAPI_KEY")
    if not key: return []
    url = "https://newsapi.org/v2/everything"
    frm = _utc(dt.datetime.utcnow() - dt.timedelta(days=lookback_days))
    params = {
        "qInTitle": company,
        "from": frm.isoformat(),
        "language": "en",
        "sortBy": "publishedAt",
        "pageSize": 100,
        "apiKey": key
    }
    try:
        r = requests.get(url, params=params, timeout=15)
        r.raise_for_status()
        data = r.json().get("articles", [])
        out=[]
        for a in data:
            pub = _ts_to_utc(a.get("publishedAt"))
            out.append({
                "source": "newsapi",
                "symbol": "",
                "company": company,
                "title": a.get("title") or "",
                "summary": a.get("description") or "",
                "link": a.get("url"),
                "publisher": (a.get("source") or {}).get("name"),
                "publish_utc": pub,
            })
        return out
    except Exception:
        return []

def fetch_finnhub(ticker_norm: str, lookback_days: int) -> List[Dict]:
    key = os.getenv("FINNHUB_KEY")
    if not key: return []
    # Finnhub needs from/to in YYYY-MM-DD and supports NSE with .NS
    today = dt.datetime.utcnow().date()
    frm = today - dt.timedelta(days=lookback_days)
    url = "https://finnhub.io/api/v1/company-news"
    params = {"symbol": ticker_norm, "from": str(frm), "to": str(today), "token": key}
    try:
        r = requests.get(url, params=params, timeout=15)
        r.raise_for_status()
        items = r.json()
        out=[]
        for n in items or []:
            pub = _ts_to_utc(n.get("datetime"))
            out.append({
                "source": "finnhub",
                "symbol": ticker_norm,
                "company": "",
                "title": n.get("headline") or "",
                "summary": n.get("summary") or "",
                "link": n.get("url"),
                "publisher": n.get("source"),
                "publish_utc": pub,
            })
        return out
    except Exception:
        return []

def fetch_alphavantage(ticker_norm: str) -> List[Dict]:
    key = os.getenv("ALPHAVANTAGE_KEY")
    if not key: return []
    url = "https://www.alphavantage.co/query"
    params = {"function":"NEWS_SENTIMENT","tickers":ticker_norm,"apikey":key}
    try:
        r = requests.get(url, params=params, timeout=20)
        r.raise_for_status()
        items = (r.json() or {}).get("feed", [])
        out=[]
        for n in items:
            pub = _ts_to_utc(n.get("time_published"))
            out.append({
                "source": "alphavantage",
                "symbol": ticker_norm,
                "company": "",
                "title": n.get("title") or "",
                "summary": (n.get("summary") or ""),
                "link": n.get("url"),
                "publisher": n.get("source"),
                "publish_utc": pub,
            })
        return out
    except Exception:
        return []

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticker", required=False)
    ap.add_argument("--ticket", required=False)
    ap.add_argument("--lookback_days", type=int, default=30)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    raw = args.ticker or args.ticket
    if not raw:
        raise SystemExit("Pass --ticker SYMBOL (or --ticket).")
    tk = normalize_ticker(raw)

    # try to find a readable company name for queries
    try:
        name = yf.Ticker(tk).info.get("longName") or raw.upper()
    except Exception:
        name = raw.upper()

    rows: List[Dict] = []
    rows += fetch_yf_news(tk)
    rows += fetch_finnhub(tk, args.lookback_days)
    rows += fetch_alphavantage(tk)
    rows += fetch_newsapi(name, args.lookback_days)

    # filter, dedupe, sort
    # keep only within lookback window
    cutoff = _utc(dt.datetime.utcnow() - dt.timedelta(days=args.lookback_days))
    clean=[]
    seen=set()
    for r in rows:
        pu = r.get("publish_utc")
        if pu is None or pu < cutoff:
            continue
        key = (r.get("title","").strip(), r.get("link",""))
        if key in seen:
            continue
        seen.add(key)
        clean.append(r)

    # to DataFrame
    df = pd.DataFrame(clean, columns=[
        "source","symbol","company","title","summary","link","publisher","publish_utc"
    ])
    # final sort
    if not df.empty:
        df = df.sort_values("publish_utc").reset_index(drop=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Saved {len(df)} news items to {args.out} (ticker={tk}, company='{name}')")

if __name__ == "__main__":
    main()
