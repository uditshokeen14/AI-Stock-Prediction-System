#!/usr/bin/env python3
"""
Sentiment analysis for stock news using VADER.
Generates daily sentiment aggregates (mean, median, count, 3d & 7d averages).
"""
import argparse, os
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--infile", required=True)   # data/<TICKER>_news.csv
    ap.add_argument("--out", required=True)      # data/<TICKER>_sentiment.csv
    args = ap.parse_args()

    if not os.path.exists(args.infile):
        raise SystemExit(f"No news file: {args.infile}")

    df = pd.read_csv(args.infile)
    if df.empty:
        pd.DataFrame(columns=["date","sent_mean","sent_median","sent_count",
                              "sent_3d_mean","sent_7d_mean"]).to_csv(args.out, index=False)
        print(f"No news inside {args.infile}. Wrote empty sentiment file {args.out}")
        return

    # Parse publication time safely
    df["publish_utc"] = pd.to_datetime(df["publish_utc"], errors="coerce", utc=True)
    df = df.dropna(subset=["publish_utc"])
    df["publish_ist"] = df["publish_utc"].dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    df["date"] = df["publish_ist"].dt.date

    analyzer = SentimentIntensityAnalyzer()

    # Convert any non-string to string before concatenating
    df["title"] = df["title"].astype(str)
    if "summary" in df.columns:
        df["summary"] = df["summary"].astype(str)
    else:
        df["summary"] = ""

    df["combined_text"] = (df["title"].fillna("") + " " + df["summary"].fillna("")).str.strip()
    df["compound"] = df["combined_text"].apply(lambda t: analyzer.polarity_scores(t)["compound"])

    # Daily aggregates
    daily = (df.groupby("date")["compound"]
               .agg(sent_mean="mean", sent_median="median", sent_count="count")
               .reset_index())
    daily["date"] = pd.to_datetime(daily["date"])

    # Rolling smoothers
    daily = daily.sort_values("date").reset_index(drop=True)
    daily["sent_3d_mean"] = daily["sent_mean"].rolling(3, min_periods=1).mean()
    daily["sent_7d_mean"] = daily["sent_mean"].rolling(7, min_periods=1).mean()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    daily.to_csv(args.out, index=False)
    print(f"✅ Saved daily sentiment to {args.out} (rows={len(daily)})")

if __name__ == "__main__":
    main()
