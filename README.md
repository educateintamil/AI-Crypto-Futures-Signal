# Hybrid AI Crypto Futures Signals — Version 2

Free-tier, mobile-friendly Streamlit research dashboard for Binance USDⓈ-M Futures:
BTCUSDT, ETHUSDT and SOLUSDT. Uses 15m, 1h and 4h closed candles.

## Features
- LONG / SHORT / WAIT signals.
- Technical indicators: EMA, RSI, MACD histogram, ATR, rolling VWAP proxy, volume.
- Random Forest + XGBoost probability averaging (with HistGradientBoosting fallback).
- Conservative filter: all three timeframes must agree, ML top class must agree, and top-class model score must be at least 65%.
- Target-first barrier labels for model training: target 1.5 ATR, stop 1 ATR, horizon 16 future 15m candles.
- Chronological 80/20 holdout validation report.
- ATR-based reference stop and targets.
- Public market-data endpoints only. No API keys, exchange account connection or order execution.

## Important model limitations
The model score is NOT a calibrated probability of a profitable trade. The 80/20 chronological classification report is not a strategy backtest and does not establish profitability. This initial training design is a prototype: pooled symbols and a single chronological holdout can still have market-regime and cross-symbol dependence. Before real-money use, build a walk-forward backtest with exact entry/exit timing, fees, funding, slippage, stop/target fill assumptions, overlapping positions, and out-of-sample periods. Paper trade first.

## Run locally
1. Install Python 3.10 or newer.
2. Extract the ZIP and open a terminal in the folder.
3. Create and activate a virtual environment:
   - Windows: `python -m venv venv` then `venv\\Scripts\\activate`
   - macOS/Linux: `python -m venv venv` then `source venv/bin/activate`
4. Install: `pip install -r requirements.txt`
5. Run: `streamlit run app.py`
6. Open the local URL shown in the terminal, usually http://localhost:8501.

## Free cloud deployment
1. Create a GitHub repository.
2. Upload `app.py`, `requirements.txt`, and `README.md` to the repository root.
3. Sign in at https://share.streamlit.io using GitHub.
4. Create an app, select the repository/branch, set main file to `app.py`, and deploy.
5. The host provides a `*.streamlit.app` URL.

Free hosting resources, sleep behaviour, package build limits and service terms can change. XGBoost can make cloud builds slower or exceed a small free instance's resources; if that happens, remove the xgboost requirement and the app automatically uses the built-in gradient boosting fallback.

## API
The application uses Binance public USD-M Futures klines endpoint:
`GET https://fapi.binance.com/fapi/v1/klines`
No API key is needed for public candle data. Availability, geographic access and rate limits are controlled by Binance.
