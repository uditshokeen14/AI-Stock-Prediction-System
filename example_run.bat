@echo off
:: ==============================================================
::  STOCK AI PIPELINE (NSE/BSE) - Example Runner (Windows Batch)
::  Usage:
::     example_run.bat --ticket RELIANCE --interval 1d --period 2y
:: ==============================================================

:: Enable delayed expansion for dynamic variable updates
setlocal enabledelayedexpansion

:: Default values
set "TICKER="
set "INTERVAL=1d"
set "PERIOD=2y"
set "FUTURE_DAYS=30"
set "WINDOW=30"
set "EPOCHS=30"
set "FORECAST_STEPS=20"

:: Parse command-line arguments
:parse_args
if "%~1"=="" goto after_parse
if "%~1"=="--ticker" (
    set "TICKER=%~2"
    shift & shift & goto parse_args
)
if "%~1"=="--ticket" (
    set "TICKER=%~2"
    shift & shift & goto parse_args
)
if "%~1"=="--interval" (
    set "INTERVAL=%~2"
    shift & shift & goto parse_args
)
if "%~1"=="--period" (
    set "PERIOD=%~2"
    shift & shift & goto parse_args
)
if "%~1"=="--future_days" (
    set "FUTURE_DAYS=%~2"
    shift & shift & goto parse_args
)
if "%~1"=="--window" (
    set "WINDOW=%~2"
    shift & shift & goto parse_args
)
if "%~1"=="--epochs" (
    set "EPOCHS=%~2"
    shift & shift & goto parse_args
)
if "%~1"=="--forecast_steps" (
    set "FORECAST_STEPS=%~2"
    shift & shift & goto parse_args
)
shift
goto parse_args

:after_parse

:: Validate required argument
if "%TICKER%"=="" (
    echo Usage: example_run.bat --ticket RELIANCE [--interval 1d] [--period 2y]
    exit /b 1
)

echo ==============================================================
echo  ≡ƒöì STOCK AI PIPELINE FOR %TICKER% [%INTERVAL%]
echo ==============================================================
echo.

:: Create required folders
if not exist data mkdir data
if not exist models mkdir models
if not exist results mkdir results

:: ==============================================================
:: 1️⃣  Fetch Data and Fundamentals
:: ==============================================================
echo [1/7] Fetching stock data and fundamentals...
python data_fetch.py --ticker "%TICKER%" --interval "%INTERVAL%" --period "%PERIOD%" --out "data\%TICKER%.csv"
if errorlevel 1 (
    echo [ERROR] Data fetch failed. Aborting.
    exit /b 1
)
echo.

:: [1b] Fetch news
echo [1b/7] Fetching recent news...
python news_fetch.py --ticker "%TICKER%" --lookback_days 30 --out "data\%TICKER%_news.csv" || exit /b 1

:: [1c] Score sentiment
echo [1c/7] Scoring news sentiment...
python sentiment.py --infile "data\%TICKER%_news.csv" --out "data\%TICKER%_sentiment.csv" || exit /b 1


:: ==============================================================
:: 2️⃣  Preprocess + Generate Features
:: ==============================================================
echo [2/7] Preprocessing data and generating features...
python preprocessing.py --infile "data\%TICKER%.csv" --out "data\%TICKER%_features.csv" --future_days "%FUTURE_DAYS%" --ticker "%TICKER%"

if errorlevel 1 exit /b 1
echo.

:: ==============================================================
:: 3️⃣  Train Fundamentals Model
:: ==============================================================
echo [3/7] Training fundamentals model...
python train_fundamentals.py --infile "data\%TICKER%_features.csv" --out "models\fund_model.pkl"
if errorlevel 1 exit /b 1
echo.

:: ==============================================================
:: 4️⃣  Train Time-Series (LSTM) Model
:: ==============================================================
echo [4/7] Training LSTM time-series model...
python train_timeseries.py --infile "data\%TICKER%.csv" --out "models\ts_model.keras" --window "%WINDOW%" --epochs "%EPOCHS%"
if errorlevel 1 exit /b 1
echo.

:: ==============================================================
:: 5️⃣  Evaluate Models + Generate Plots
:: ==============================================================
echo [5/7] Evaluating models and generating plots...
python evaluate.py ^
    --fund_model "models\fund_model.pkl" ^
    --fund_data "data\%TICKER%_features.csv" ^
    --ts_model "models\ts_model.keras" ^
    --ts_data "data\%TICKER%.csv" ^
    --out "results" ^
    --window "%WINDOW%" ^
    --forecast_steps "%FORECAST_STEPS%"
if errorlevel 1 exit /b 1
echo.

:: ==============================================================
:: 6️⃣  Final Decision Report
:: ==============================================================
echo [6/7] Generating decision summary...
python decision.py
if errorlevel 1 exit /b 1
echo.

:: ==============================================================
:: 7️⃣  Done!
:: ==============================================================
echo [7/7] ✅ Pipeline completed successfully!
echo.
echo Output files saved in:
echo   data\%TICKER%.csv
echo   models\
echo   results\
echo.
pause
