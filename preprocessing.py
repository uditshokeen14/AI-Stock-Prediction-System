#!/usr/bin/env python3
"""
Preprocessing:
 - Reads raw price CSV
 - Standardizes datetime column to 'date'
 - Adds technical indicators
 - (NEW) Merges daily news sentiment features
 - Creates target: future N-step return
 - Writes features CSV
"""
import argparse, os
import pandas as pd, numpy as np
from features import add_technical_indicators

def _read_price_csv_safe(path):
    df = pd.read_csv(path)
    time_cols = ["date", "Date", "Datetime", "datetime", "index"]
    found = next((c for c in time_cols if c in df.columns), None)
    if not found:
        raise SystemExit(f"No date/datetime column found in {path}. Columns: {list(df.columns)}")
    df = df.rename(columns={found: "date"})
    df = df.rename(columns={c: c.lower() for c in df.columns})
    if "close" not in df.columns and "adj_close" in df.columns:
        df["close"] = df["adj_close"]
    for col in ["open","high","low","close","volume"]:
        if col not in df.columns:
            raise SystemExit(f"Missing expected column '{col}' in {path}. Columns: {list(df.columns)}")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    # Convert to IST if tz-aware then drop tz
    try:
        if getattr(df["date"].dt, "tz", None) is not None:
            df["date"] = df["date"].dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    except Exception:
        pass
    df = df.sort_values("date").dropna(subset=["date"]).reset_index(drop=True)
    return df

def _merge_sentiment(df_prices, ticker):
    sent_path = os.path.join("data", f"{ticker}_sentiment.csv")
    if not os.path.exists(sent_path):
        # try case variants
        up = os.path.join("data", f"{ticker.upper()}_sentiment.csv")
        lo = os.path.join("data", f"{ticker.lower()}_sentiment.csv")
        sent_path = up if os.path.exists(up) else lo if os.path.exists(lo) else None
    if not sent_path:
        print("No sentiment file found. Continuing without news features.")
        return df_prices

    s = pd.read_csv(sent_path)
    if s.empty or "date" not in s.columns:
        print("Sentiment file empty or malformed. Skipping news features.")
        return df_prices
    s["date"] = pd.to_datetime(s["date"])

    # Merge on calendar date (price 'date' to date())
    px = df_prices.copy()
    px["date_only"] = px["date"].dt.floor("D")
    m = px.merge(s, left_on="date_only", right_on="date", how="left", suffixes=("","_s"))
    m = m.drop(columns=["date_s"])
    # Fill missing days with neutral sentiment
    for c in ["sent_mean","sent_median","sent_count","sent_3d_mean","sent_7d_mean"]:
        if c in m.columns:
            m[c] = m[c].fillna(0.0)
    return m.drop(columns=["date_only"])

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--infile", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--future_days", type=int, default=30)
    p.add_argument("--ticker", required=False)  # to find sentiment file
    args = p.parse_args()

    ticker_guess = args.ticker
    if not ticker_guess:
        # guess from filename data/<TICKER>.csv
        ticker_guess = os.path.splitext(os.path.basename(args.infile))[0]

    df = _read_price_csv_safe(args.infile)
    df = add_technical_indicators(df)

    # Add sentiment features (daily merge)
    df = _merge_sentiment(df, ticker_guess)

    # Target
    days = args.future_days
    df["future_close"] = df["close"].shift(-days)
    df["future_return"] = (df["future_close"] - df["close"]) / df["close"]
    df = df.dropna(subset=["future_return"])

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"✅ Preprocessed data saved to {args.out} ({len(df)} rows).")

if __name__ == "__main__":
    main()
