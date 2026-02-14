"""Technical indicators and feature engineering helpers."""
import pandas as pd
import numpy as np

def add_technical_indicators(df):
    df = df.copy()
    # simple moving averages
    df['ma5'] = df['close'].rolling(5).mean()
    df['ma10'] = df['close'].rolling(10).mean()
    df['ma20'] = df['close'].rolling(20).mean()
    # momentum
    df['roc5'] = df['close'].pct_change(periods=5)
    df['roc10'] = df['close'].pct_change(periods=10)
    # volatility (rolling std)
    df['vol10'] = df['close'].rolling(10).std()
    # volume features
    if 'volume' in df.columns:
        df['vol_avg10'] = df['volume'].rolling(10).mean()
    # drop infinite / NaNs for safety (caller may drop NaNs later)
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    return df
