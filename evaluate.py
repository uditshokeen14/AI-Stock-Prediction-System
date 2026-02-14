#!/usr/bin/env python3
"""
Evaluate saved models and produce plots/metrics.

- Fundamentals model: true vs predicted scatter + CSV
- Time-series (LSTM): past true vs predicted over the FULL gathered history
  + forward forecast for EXACTLY --forecast_steps steps.
- Robust CSV reader (Date/Datetime/date/index), casing, and adj_close fallback.
"""

import argparse
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from tensorflow.keras.models import load_model


# ------------------- Shared helpers -------------------
def _read_price_csv_safe(path: str) -> pd.DataFrame:
    d = pd.read_csv(path)
    d = d.rename(columns={c: c.lower() for c in d.columns})

    # map datetime -> date
    for cand in ["date", "datetime", "index"]:
        if cand in d.columns:
            d = d.rename(columns={cand: "date"})
            break
    if "date" not in d.columns:
        raise SystemExit(f"❌ No date/datetime column found in {path}. Columns: {list(d.columns)}")

    # close fallback
    if "close" not in d.columns and "adj_close" in d.columns:
        d["close"] = d["adj_close"]

    for col in ["open", "high", "low", "close", "volume"]:
        if col not in d.columns:
            raise SystemExit(f"❌ Missing expected column '{col}' in {path}. Columns: {list(d.columns)}")

    d["date"] = pd.to_datetime(d["date"], errors="coerce")
    d = d.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    return d


def _make_sequences(series_1d: np.ndarray, window: int):
    X, y = [], []
    for i in range(len(series_1d) - window - 1):
        X.append(series_1d[i:i + window])
        y.append(series_1d[i + window])
    X = np.array(X).reshape((-1, window, 1))
    y = np.array(y).reshape((-1, 1))
    return X, y


# ------------------- Fundamentals Model Evaluation -------------------
def eval_fund_model(model_path: str, data_path: str, out_dir: str):
    info = joblib.load(model_path)
    if not isinstance(info, dict) or "model" not in info or "features" not in info:
        raise SystemExit("❌ fund_model.pkl malformed. Expect dict with keys: 'model' and 'features'.")

    model = info["model"]
    feat = info["features"]

    df = pd.read_csv(data_path)
    for cand in ["date", "Date", "Datetime", "datetime", "index"]:
        if cand in df.columns:
            df = df.rename(columns={cand: "date"})
            break

    needed = feat + ["future_return"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise SystemExit(f"❌ Missing required columns in fundamentals data: {missing}")

    df = df.dropna(subset=needed)
    X = df[feat]
    y = df["future_return"].values

    preds = model.predict(X)
    mae = mean_absolute_error(y, preds)
    rmse = np.sqrt(mean_squared_error(y, preds))
    r2 = r2_score(y, preds)

    os.makedirs(out_dir, exist_ok=True)
    pd.DataFrame({"y_true": y, "y_pred": preds}).to_csv(
        os.path.join(out_dir, "fund_preds.csv"), index=False
    )

    plt.figure(figsize=(6, 6))
    plt.scatter(y, preds, alpha=0.5)
    plt.xlabel("True Future Return")
    plt.ylabel("Predicted Future Return")
    plt.title("Fundamentals Model: True vs Predicted")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fund_true_vs_pred.png"))

    print("\n--- Fundamentals Model Evaluation ---")
    print(f"MAE: {mae:.4f} | RMSE: {rmse:.4f} | R²: {r2:.4f}")


# ------------------- Time-Series Model Evaluation -------------------
def eval_ts_model(ts_model_path: str, price_csv: str, out_dir: str, window: int = 30, forecast_steps: int = 20):
    model = load_model(ts_model_path)
    scaler = joblib.load(ts_model_path + ".scaler.pkl")

    df = _read_price_csv_safe(price_csv)
    prices = df["close"].values.reshape(-1, 1)
    ps = scaler.transform(prices).flatten()

    # Past evaluation over the FULL gathered history
    X, y = _make_sequences(ps, window)
    if len(X) == 0:
        raise SystemExit(f"❌ Not enough data for window={window}. Rows: {len(df)}")

    preds_s = model.predict(X, verbose=0).flatten()
    preds = scaler.inverse_transform(preds_s.reshape(-1, 1)).flatten()
    y_true = scaler.inverse_transform(y.reshape(-1, 1)).flatten()
    dates = df["date"].iloc[window + 1:].reset_index(drop=True)

    mae = mean_absolute_error(y_true, preds)
    rmse = np.sqrt(mean_squared_error(y_true, preds))

    os.makedirs(out_dir, exist_ok=True)
    pd.DataFrame({"date": dates, "y_true": y_true, "y_pred": preds}).to_csv(
        os.path.join(out_dir, "ts_preds.csv"), index=False
    )

    # Title shows history span explicitly (helps when 1m is limited to ~7d)
    hist_span = f"{df['date'].iloc[0].date()} → {df['date'].iloc[-1].date()}"
    plt.figure(figsize=(10, 5))
    plt.plot(dates, y_true, label="True")
    plt.plot(dates, preds, label="Predicted")
    plt.legend()
    plt.title(f"LSTM Time-Series: True vs Predicted\nHistory: {hist_span}")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "ts_pred_plot.png"))

    print("\n--- Time-Series Model Evaluation ---")
    print(f"MAE: {mae:.4f} | RMSE: {rmse:.4f}")

    # ---- Forward forecast for EXACTLY forecast_steps steps ----
    last_window = ps[-window:].copy()
    future_scaled = []
    cur = last_window.copy()
    for _ in range(forecast_steps):
        x = cur.reshape(1, window, 1)
        yhat_s = model.predict(x, verbose=0).flatten()[0]
        future_scaled.append(yhat_s)
        cur = np.roll(cur, -1)
        cur[-1] = yhat_s

    future = scaler.inverse_transform(np.array(future_scaled).reshape(-1, 1)).flatten()

    # Infer cadence from data (1m, 5m, 1d, etc.); fallback = 1 day
    if len(df) >= 2:
        deltas = df["date"].diff().dropna()
        delta = deltas.mode().iloc[0] if not deltas.mode().empty else pd.Timedelta(days=1)
    else:
        delta = pd.Timedelta(days=1)

    start_date = df["date"].iloc[-1]
    fdates = [start_date + (i + 1) * delta for i in range(forecast_steps)]

    pd.DataFrame({"date": fdates, "forecast": future}).to_csv(
        os.path.join(out_dir, "ts_forecast.csv"), index=False
    )

    # Title shows requested horizon (steps × cadence)
    approx_span = f"{forecast_steps} steps @ ~{delta}"
    plt.figure(figsize=(10, 5))
    plt.plot(df["date"], df["close"], label="History")
    plt.plot(fdates, future, label="Forecast")
    plt.legend()
    plt.title(f"LSTM Forward Forecast ({approx_span})")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "ts_forecast_plot.png"))


# ------------------- Main -------------------
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fund_model", required=False, help="Path to fund_model.pkl")
    p.add_argument("--fund_data", required=False, help="Path to *_features.csv")
    p.add_argument("--ts_model", required=False, help="Path to ts_model.keras")
    p.add_argument("--ts_data", required=False, help="Path to raw price CSV")
    p.add_argument("--out", required=True, help="Output directory")
    p.add_argument("--window", type=int, default=30)
    p.add_argument("--forecast_steps", type=int, default=20)
    args = p.parse_args()

    if args.fund_model and args.fund_data:
        eval_fund_model(args.fund_model, args.fund_data, args.out)
    if args.ts_model and args.ts_data:
        eval_ts_model(args.ts_model, args.ts_data, args.out, window=args.window, forecast_steps=args.forecast_steps)

    if not (args.fund_model or args.ts_model):
        print("No models provided for evaluation. Use --fund_model/--fund_data or --ts_model/--ts_data.")
