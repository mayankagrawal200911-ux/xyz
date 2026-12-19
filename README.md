# Nifty 50 Project

A prediction-focused FastAPI dashboard prototype for NIFTY 50. It keeps indicator calculations and signal scoring in the backend and shows only 1-minute, 2-minute, and 5-minute estimates on the website.

## Included analysis
- EMA 9/21/50 trend structure
- RSI 14 momentum
- MACD and signal line
- Bollinger Bands (20, 2)
- ATR 14 volatility scaling
- Rolling candle VWAP approximation
- ADX 14 trend strength
- Combined indicator score for short-horizon estimates

These are practical technical-analysis methods, not every theory or book ever written, and not a trained predictive AI. This prototype has no verified backtest proving 90%+ accuracy. Markets are uncertain; never treat outputs as guaranteed or financial advice.

## Repository structure
```
Nifty/
├── main.py
├── requirements.txt
├── README.md
├── .gitignore
└── static/
    └── index.html
```

## Render setup
- Runtime: Python 3
- Root Directory: leave blank
- Build Command: `pip install -r requirements.txt`
- Start Command: `uvicorn main:app --host 0.0.0.0 --port $PORT`
- Free plan can be used for testing; service may sleep and have limited resources.

## Authorized live data
This code requests Upstox historical candle data and requires an authorized Upstox API access token. In Render, open service Settings/Environment and add:
- `UPSTOX_ACCESS_TOKEN` = your current valid access token (keep it secret)
- `UPSTOX_INSTRUMENT_KEY` = `NSE_INDEX|Nifty 50` (confirm the correct key in your provider's instrument list)

Provider endpoints/authentication, token expiry, permissions, instrument identifiers, and API limits can change. Check Upstox's current documentation and ensure your account has permission for the needed market data. Without a valid token, the site explicitly reports no live data and does not fabricate prices.

## Endpoints
- `/` dashboard
- `/api/status` provider connection status
- `/api/predictions` live-data predictions or an explicit no-data message

## Accuracy workflow before relying on forecasts
Collect timestamped forecasts and subsequent actual prices, test on unseen periods, measure direction accuracy and price error separately, account for slippage/fees, and compare against simple baselines. Avoid tuning on the same period used for evaluation.
