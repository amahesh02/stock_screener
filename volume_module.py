"""Volume analysis: unusual volume plus direction of price, and OBV trend.
Returns a score from 0 (bearish) to 100 (bullish); 50 is neutral."""
import numpy as np
import pandas as pd


def score(df):
    vol, close = df["Volume"], df["Close"]
    avg20 = vol.iloc[-21:-1].mean()
    if pd.isna(avg20) or avg20 <= 0:
        return 50.0

    ratio = vol.iloc[-1] / avg20                      # today vs 20-day average
    change = close.iloc[-1] / close.iloc[-2] - 1      # today's price change
    surge = min(ratio, 3) / 3                         # 0..1
    direction = max(min(change / 0.03, 1), -1)        # -1..1 (3% move = full)
    s = 50 + 35 * surge * direction                   # high volume + price up = bullish

    obv = (np.sign(close.diff()).fillna(0) * vol).cumsum()   # on-balance volume
    s += 15 if obv.iloc[-1] > obv.iloc[-10] else -15

    return float(max(0, min(100, s)))
