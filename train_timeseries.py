#!/usr/bin/env python3
"""
Train an LSTM time-series model on OHLCV data.
Robust to different datetime column names: Date/Datetime/date/index.
Saves the Keras model and its scaler.
"""
import argparse, os, time
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
import joblib

# ---------- helpers ----------
def read_price_csv_safe(path):
    """Read CSV and normalize the datetime column to 'date'."""
    df = pd.read_csv(path)
    # Find a likely datetime column
    for cand in ["date", "Date", "Datetime", "datetime", "index"]:
        if cand in df.columns:
            df = df.rename(columns={cand: "date"})
            break
    if "date" not in df.columns:
        raise SystemExit(f"❌ No date/datetime column found in {path}. Columns: {list(df.columns)}")

    # Standardize case for OHLCV if needed
    lower_map = {c: c.lower() for c in df.columns}
    df = df.rename(columns=lower_map)

    # Ensure core columns exist
    for col in ["open", "high", "low", "close", "volume"]:
        if col not in df.columns:
            raise SystemExit(f"❌ Missing expected column '{col}' in {path}. Columns: {list(df.columns)}")

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.sort_values("date").dropna(subset=["date"]).reset_index(drop=True)
    return df

def make_sequences(series, window):
    X, y = [], []
    for i in range(len(series) - window - 1):
        X.append(series[i:i + window])
        y.append(series[i + window])
    X = np.array(X).reshape((-1, window, 1))
    y = np.array(y).reshape((-1, 1))
    return X, y

# ---------- training ----------
def train_lstm(infile, out, window=30, epochs=30):
    t0 = time.time()
    df = read_price_csv_safe(infile)

    # Use close price
    prices = df["close"].values.reshape(-1, 1)

    # Scale 0-1
    scaler = MinMaxScaler()
    ps = scaler.fit_transform(prices).flatten()

    # Build sequences
    X, y = make_sequences(ps, window)
    if len(X) < 10:
        raise SystemExit(f"❌ Not enough data ({len(df)} rows) for window={window}. Reduce window or fetch more data.")

    # Model
    model = Sequential([
        LSTM(64, input_shape=(window, 1), return_sequences=False),
        Dense(32, activation="relu"),
        Dense(1)
    ])
    model.compile(optimizer="adam", loss="mse")
    model.fit(X, y, epochs=epochs, batch_size=64, verbose=1)

    # Save
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    model.save(out)
    joblib.dump(scaler, out + ".scaler.pkl")

    t1 = time.time()
    print(f"Saved LSTM model to {out} and scaler to {out}.scaler.pkl")
    print(f"Train samples: {len(X)} | Window: {window} | Epochs: {epochs} | Train time(s): {t1 - t0:.2f}")

# ---------- cli ----------
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--infile", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--window", type=int, default=30)
    p.add_argument("--epochs", type=int, default=30)
    args = p.parse_args()
    train_lstm(args.infile, args.out, window=args.window, epochs=args.epochs)
