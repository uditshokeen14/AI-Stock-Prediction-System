#!/usr/bin/env python3
"""Fetch historical price + basics for NSE/BSE using yfinance."""
import argparse, os, json
import pandas as pd
import yfinance as yf

COMMON_NSE = {
    "RELIANCE": "RELIANCE.NS", "TCS": "TCS.NS", "INFY": "INFY.NS", "HDFCBANK": "HDFCBANK.NS",
    "ICICIBANK": "ICICIBANK.NS", "SBIN": "SBIN.NS", "ITC": "ITC.NS", "LT": "LT.NS",
    "BHARTIARTL": "BHARTIARTL.NS", "HINDUNILVR": "HINDUNILVR.NS"
}

def normalize_indian_ticker(t):
    t = t.strip().upper()
    if t in COMMON_NSE:
        return COMMON_NSE[t]
    if t.endswith(".NS") or t.endswith(".BO"):
        return t
    # Default to NSE
    return f"{t}.NS"

def fetch_price(ticker, period='2y', interval='1d'):
    t = yf.Ticker(ticker)
    hist = t.history(period=period, interval=interval, auto_adjust=False)
    hist = hist.reset_index()
    hist.columns = [c.lower() for c in hist.columns]
    rename_map = {'adj close': 'adj_close', 'stock splits': 'stock_splits'}
    hist = hist.rename(columns=rename_map)
    return hist

def fetch_fundamentals(ticker):
    info = yf.Ticker(ticker).info
    keys = ['marketCap','trailingPE','forwardPE','earningsQuarterlyGrowth',
            'priceToBook','dividendYield','bookValue','debtToEquity','beta','trailingEps']
    return {k: info.get(k, None) for k in keys}

def main():
    p = argparse.ArgumentParser()
    # accept both --ticker and --ticket
    p.add_argument('--ticker', required=False)
    p.add_argument('--ticket', required=False)
    p.add_argument('--period', default='2y')
    p.add_argument('--interval', default='1d', help="1m, 5m, 15m, 1d, 1wk, 1mo")
    p.add_argument('--out', required=True)
    args = p.parse_args()

    raw_ticker = args.ticker or args.ticket
    if not raw_ticker:
        raise SystemExit("Please pass --ticker SYMBOL (or --ticket).")

    # 1m requires short period in yfinance (<= 7d)
    period = args.period
    if args.interval == '1m':
        period = '7d'

    nt = normalize_indian_ticker(raw_ticker)
    hist = fetch_price(nt, period=period, interval=args.interval)
    fundamentals = fetch_fundamentals(nt)

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    hist.to_csv(args.out, index=False)
    with open(args.out.replace('.csv','_fund.json'),'w') as f:
        json.dump(fundamentals, f, indent=2)

    print(f"Saved price CSV to {args.out} and fundamentals to {args.out.replace('.csv','_fund.json')}")
    print(f"(Resolved ticker: {nt} | interval={args.interval} | period={period})")

if __name__ == '__main__':
    main()
