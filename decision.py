#!/usr/bin/env python3
r"""
Decision summary with correct file selection & IST dates.

- Prefer --ticker to pick data/<TICKER>.csv exactly.
- Else fallback to newest CSV that actually has OHLCV (skips *_features/_sentiment/_news).
- Cadence-aware "next" timestamp:
    intraday -> observed delta
    daily    -> next BusinessDay
    weekly   -> +1 Week
    monthly  -> +1 MonthEnd
- Formats:
    daily/weekly/monthly -> YYYY-MM-DD
    intraday             -> YYYY-MM-DD HH:MM
"""

import os
import argparse
import joblib
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model

DATA_DIR = "data"
MODELS_DIR = "models"

# ---------- file picking ----------
SKIP_SUFFIXES = ("_features.csv", "_sentiment.csv", "_news.csv")

def _has_price_schema(path: str) -> bool:
    try:
        cols = pd.read_csv(path, nrows=0).columns.str.lower()
        need = {"open", "high", "low", "close", "volume"}
        return need.issubset(set(cols))
    except Exception:
        return False

def _pick_raw_csv(ticker: str | None) -> str | None:
    # Try exact by ticker (case-insensitive)
    if ticker:
        for name in (f"{ticker}.csv", f"{ticker.upper()}.csv", f"{ticker.lower()}.csv"):
            p = os.path.join(DATA_DIR, name)
            if os.path.exists(p) and _has_price_schema(p):
                return p

    # Fallback: newest CSV with price schema, skipping derived files
    cands = []
    for f in os.listdir(DATA_DIR):
        if not f.endswith(".csv"):
            continue
        if any(f.endswith(suf) for suf in SKIP_SUFFIXES):
            continue
        p = os.path.join(DATA_DIR, f)
        if _has_price_schema(p):
            cands.append(p)
    if not cands:
        return None
    cands.sort(key=lambda p: os.path.getmtime(p))
    return cands[-1]

# ---------- data reading & time handling ----------
def _read_price_csv_safe(path: str) -> pd.DataFrame:
    d = pd.read_csv(path)
    d = d.rename(columns={c: c.lower() for c in d.columns})
    # normalize date column
    for cand in ("date", "datetime", "index"):
        if cand in d.columns:
            d = d.rename(columns={cand: "date"})
            break
    if "date" not in d.columns:
        raise SystemExit(f"❌ No date/datetime column found in {path}. Columns: {list(d.columns)}")
    if "close" not in d.columns and "adj_close" in d.columns:
        d["close"] = d["adj_close"]
    for col in ("open", "high", "low", "close", "volume"):
        if col not in d.columns:
            raise SystemExit(f"❌ Missing expected column '{col}' in {path}. Columns: {list(d.columns)}")

    # Parse without forcing UTC; if tz-aware, convert to IST then drop tz
    d["date"] = pd.to_datetime(d["date"], errors="coerce")
    try:
        if getattr(d["date"].dt, "tz", None) is not None:
            d["date"] = d["date"].dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    except Exception:
        pass

    d = d.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    return d

def _infer_cadence_and_next_offset(dates: pd.Series):
    if len(dates) < 2:
        return "1d", pd.offsets.BusinessDay(1)
    deltas = dates.diff().dropna()
    mode_delta = deltas.mode().iloc[0] if not deltas.mode().empty else deltas.median()
    if mode_delta < pd.Timedelta("1h"):
        return "intraday", mode_delta
    if mode_delta < pd.Timedelta("2d"):
        return "1d", pd.offsets.BusinessDay(1)
    if mode_delta < pd.Timedelta("15d"):
        return "1wk", pd.offsets.Week(1)
    return "1mo", pd.offsets.MonthEnd(1)

def _fmt_time(ts: pd.Timestamp, cadence: str) -> str:
    return ts.strftime("%Y-%m-%d") if cadence in ("1d", "1wk", "1mo") else ts.strftime("%Y-%m-%d %H:%M")

# ---------- fundamentals ----------
def _latest_features_csv() -> str | None:
    cands = [os.path.join(DATA_DIR, f) for f in os.listdir(DATA_DIR) if f.endswith("_features.csv")]
    if not cands:
        return None
    cands.sort(key=lambda p: os.path.getmtime(p))
    return cands[-1]

def fundamentals_summary():
    model_path = os.path.join(MODELS_DIR, "fund_model.pkl")
    feat_csv = _latest_features_csv()
    if not (os.path.exists(model_path) and feat_csv and os.path.exists(feat_csv)):
        return None
    info = joblib.load(model_path)
    if not isinstance(info, dict) or "model" not in info or "features" not in info:
        return None
    model = info["model"]; feat = info["features"]
    df = pd.read_csv(feat_csv)
    needed = feat + ["future_return"]
    if not all(c in df.columns for c in needed):
        return None
    df = df.dropna(subset=needed)
    if df.empty:
        return None
    X = df[feat]
    preds = model.predict(X)
    return float(preds.iloc[-1] if hasattr(preds, "iloc") else preds[-1])

# ---------- time-series ----------
def timeseries_summary(raw_csv_path: str):
    ts_model_path = os.path.join(MODELS_DIR, "ts_model.keras")
    scaler_path = ts_model_path + ".scaler.pkl"
    if not (os.path.exists(ts_model_path) and os.path.exists(scaler_path) and raw_csv_path and os.path.exists(raw_csv_path)):
        return None

    model = load_model(ts_model_path)
    scaler = joblib.load(scaler_path)
    df = _read_price_csv_safe(raw_csv_path)

    prices = df["close"].values.reshape(-1, 1)
    ps = scaler.transform(prices).flatten()

    cadence, next_offset = _infer_cadence_and_next_offset(df["date"])
    window = 30  # must match training
    if len(ps) < window:
        return None

    last_window = ps[-window:].copy()
    x = last_window.reshape(1, window, 1)
    next_scaled = model.predict(x, verbose=0).flatten()[0]
    next_price = float(scaler.inverse_transform(np.array([[next_scaled]])).flatten()[0])

    last_time = df["date"].iloc[-1]
    next_time = last_time + next_offset
    last_actual = float(df["close"].iloc[-1])

    return {
        "file": os.path.basename(raw_csv_path),
        "cadence": cadence,
        "last_price": last_actual,
        "last_time": _fmt_time(last_time, cadence),
        "next_price": next_price,
        "next_time": _fmt_time(next_time, cadence),
        "span": (df["date"].iloc[0], df["date"].iloc[-1]),
    }

def decide(f_ret, ts_info):
    if f_ret is None and ts_info is None:
        return "HOLD (insufficient data)"
    votes = []
    if f_ret is not None:
        votes.append("BUY" if f_ret > 0.01 else "SELL" if f_ret < -0.01 else "HOLD")
    if ts_info is not None:
        ch = (ts_info["next_price"] - ts_info["last_price"]) / max(1e-9, ts_info["last_price"])
        votes.append("BUY" if ch > 0.001 else "SELL" if ch < -0.001 else "HOLD")
    final = "HOLD"
    if votes.count("BUY") > max(votes.count("SELL"), votes.count("HOLD")):
        final = "BUY"
    elif votes.count("SELL") > max(votes.count("BUY"), votes.count("HOLD")):
        final = "SELL"
    conf = "high" if len(set(votes)) == 1 else "moderate"
    return f"{final} ({conf} confidence)"

# ---------- main ----------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticker", "--ticket", dest="ticker", help="Ticker symbol used in this run (e.g., HAL, SBIN, RELIANCE)")
    args = ap.parse_args()

    print("[Decision]")
    raw_csv = _pick_raw_csv(args.ticker)
    if not raw_csv:
        raise SystemExit("❌ No suitable raw price CSV found in /data (checked schema & skipped *_features/_sentiment/_news).")

    f_ret = fundamentals_summary()
    ts_info = timeseries_summary(raw_csv)

    print("\n=== Fundamentals Model ===")
    if f_ret is None:
        print("No fundamentals prediction available.")
    else:
        print(f"Predicted 30-day return: {f_ret*100:.2f}%")
        zone = "BUY" if f_ret > 0.01 else "SELL" if f_ret < -0.01 else "HOLD"
        print(f"Decision: {zone} (based on fundamentals)")

    print("\n=== Time-Series Model ===")
    if ts_info is None:
        print("No time-series prediction available.")
    else:
        span0, span1 = ts_info["span"]
        print(f"Data file: {ts_info['file']}  |  Span: {span0.date()} → {span1.date()}")
        print(f"Last actual price [{ts_info['last_time']}]: {ts_info['last_price']:.2f}")
        print(f"Predicted next price [{ts_info['next_time']}]: {ts_info['next_price']:.2f}")
        ch = (ts_info["next_price"] - ts_info["last_price"]) / max(1e-9, ts_info["last_price"])
        zone = "BUY" if ch > 0.001 else "SELL" if ch < -0.001 else "HOLD"
        print(f"Decision: {zone} (trend to next step)")

    print("\n=== Final Combined Recommendation ===")
    print(decide(f_ret, ts_info))
