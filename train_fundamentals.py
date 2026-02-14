#!/usr/bin/env python3
"""Train a LightGBM/XGBoost model on fundamentals + engineered features to predict future_return."""
import argparse, os, joblib, time
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from lightgbm import LGBMRegressor

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--infile", required=True)
    ap.add_argument("--out", required=True)
    args=ap.parse_args()

    df = pd.read_csv(args.infile)
    # base features already created by your pipeline
    default_feats = [c for c in df.columns if c not in ["date","future_close","future_return"]]
    # keep only numeric
    default_feats = [c for c in default_feats if np.issubdtype(df[c].dtype, np.number)]
    # (optional) ensure sentiment gets in
    sent_feats = [c for c in default_feats if c.startswith("sent_")]
    features = default_feats  # already includes sent_feats

    df = df.dropna(subset=features + ["future_return"])
    X = df[features]; y = df["future_return"]

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, shuffle=False)
    model = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8)
    t0=time.time(); model.fit(X_tr, y_tr); t1=time.time()

    preds = model.predict(X_te)
    mae = mean_absolute_error(y_te, preds)
    rmse = np.sqrt(mean_squared_error(y_te, preds))
    r2 = r2_score(y_te, preds)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    joblib.dump({"model":model, "features":features}, args.out)

    print(f"Saved model to {args.out}")
    print(f"MAE: {mae:.6f} RMSE: {rmse:.6f} R2: {r2:.6f} Train time(s): {t1-t0:.2f}")
    if sent_feats:
        print(f"Included sentiment features: {sent_feats}")


def train_model(infile, outpath, seed=42):
    df = pd.read_csv(infile, parse_dates=['date'])
    # sanitize column names to remove spaces and leading/trailing whitespace
    df.columns = [c.strip().replace(' ', '_') for c in df.columns]

    # select features (numerical)
    feature_cols = [c for c in df.columns if c not in ['date','future_close','future_return']]
    df = df.dropna(subset=feature_cols + ['future_return'])
    X = df[feature_cols]
    y = df['future_return']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=seed)
    model = LGBMRegressor(n_estimators=300, learning_rate=0.05, random_state=seed)
    t0 = time.time()
    model.fit(X_train, y_train)
    train_time = time.time()-t0

    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)

    os.makedirs(os.path.dirname(outpath) or '.', exist_ok=True)
    joblib.dump({'model':model,'features':feature_cols}, outpath)
    print(f"Saved model to {outpath}")
    print('MAE:',mae,'RMSE:',rmse,'R2:',r2,'Train time(s):',round(train_time,2))

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--infile', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    train_model(args.infile, args.out)
