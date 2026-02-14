import pandas as pd

# Load predictions
fund = pd.read_csv("results/fund_preds.csv")
ts = pd.read_csv("results/ts_preds.csv")

# Take last predictions
fund_pred = fund['y_pred'].iloc[-1]   # last predicted 30-day return
last_row = ts.iloc[-1]                # last predicted price
last_true = last_row['y_true']
last_pred = last_row['y_pred']

# ----------------- Fundamentals Section -----------------
if fund_pred > 0.05:
    fund_decision = "BUY (expected strong growth)"
elif fund_pred < -0.03:
    fund_decision = "SELL (negative outlook)"
else:
    fund_decision = "HOLD (neutral zone)"

# ----------------- Time-Series Section -----------------
if last_pred > last_true:
    ts_decision = "BUY (uptrend detected)"
elif last_pred < last_true:
    ts_decision = "SELL (downtrend detected)"
else:
    ts_decision = "HOLD (flat trend)"

# ----------------- Final Combined Decision -----------------
if "BUY" in fund_decision and "BUY" in ts_decision:
    final_decision = "STRONG BUY ✅"
elif "SELL" in fund_decision and "SELL" in ts_decision:
    final_decision = "STRONG SELL ❌"
elif "BUY" in fund_decision or "BUY" in ts_decision:
    final_decision = "BUY (moderate confidence)"
elif "SELL" in fund_decision or "SELL" in ts_decision:
    final_decision = "SELL (moderate confidence)"
else:
    final_decision = "HOLD (uncertain market)"

# ----------------- Print Results -----------------
print("=== Fundamentals Model ===")
print(f"Predicted 30-day return: {fund_pred:.2%}")
print(f"Decision: {fund_decision}\n")

print("=== Time-Series Model ===")
print(f"Last actual price: {last_true:.2f}")
print(f"Predicted next price: {last_pred:.2f}")
print(f"Decision: {ts_decision}\n")

print("=== Final Combined Recommendation ===")
print(final_decision)