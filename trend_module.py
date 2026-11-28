"""Trend analysis: moving averages, RSI and 20-day return.
Returns a score from 0 to 100; 50 is neutral."""
import pandas as pd


def rsi(close, n=14):
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(n).mean()
    loss = (-delta.clip(upper=0)).rolling(n).mean()
    return 100 - 100 / (1 + gain / loss)


def score(df):
    close = df["Close"]
    sma20 = close.rolling(20).mean().iloc[-1]
    sma50 = close.rolling(50).mean().iloc[-1]
    r = rsi(close).iloc[-1]

    s = 50
    s += 10 if close.iloc[-1] > sma20 else -10    # price above short average
    s += 10 if sma20 > sma50 else -10             # short average above long average

    if pd.notna(r):
        if 50 <= r <= 70:
            s += 20        # healthy strength
        elif r > 75:
            s -= 10        # overbought, may pull back
        elif r < 30:
            s -= 5         # oversold, but still falling
        elif r < 50:
            s -= 10        # weak

    ret20 = close.iloc[-1] / close.iloc[-21] - 1
    s += max(min(ret20 / 0.10, 1), -1) * 10       # 10% in a month = full points

    return float(max(0, min(100, s)))
