# Stock AI Project (NSE/BSE)

End-to-end pipeline to:
1) Fetch Indian stock data (NSE/BSE) + basics  
2) Engineer features  
3) Train two models:  
   - **Fundamentals/technical regressor** → predicts future return (e.g., 30-day)  
   - **LSTM time-series** → predicts next close and creates a multi-step forecast  
4) Evaluate with plots:
   - **Past:** Predicted vs Actual (time-series line plot; fundamentals scatter)  
   - **Future:** Forward forecast from the last window (line plot)  
5) Generate a human-readable **decision**.

## Quick start

### 1) Install
```bash
python -m venv .venv
. .venv/bin/activate           # (Windows: .venv\Scripts\activate)
pip install -r requirements.txt
