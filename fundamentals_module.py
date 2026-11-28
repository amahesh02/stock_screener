"""Fundamentals score from Yahoo's Ticker.info (today's snapshot).
These are NOT used to train the prediction model (Yahoo has no history for them,
which would leak the future into training). They only adjust the final ranking.
Only run on the shortlist: one web request per stock.
Returns a score 0-100. 50 is neutral; missing fields count as neutral."""
import math

import yfinance as yf


def _num(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(x) or math.isinf(x) else x


def score(symbol):
    try:
        info = yf.Ticker(symbol + ".NS").info or {}
    except Exception:
        return 50.0

    pe = _num(info.get("trailingPE"))
    pb = _num(info.get("priceToBook"))
    de = _num(info.get("debtToEquity"))        # Yahoo gives this in percent (45 = 0.45x)
    roe = _num(info.get("returnOnEquity"))     # fraction (0.15 = 15%)
    margin = _num(info.get("profitMargins"))   # fraction
    rev_g = _num(info.get("revenueGrowth"))    # fraction
    earn_g = _num(info.get("earningsGrowth"))  # fraction

    s = 50
    if pe is not None:
        s += 10 if 0 < pe <= 25 else (-10 if pe > 50 else (-15 if pe <= 0 else 0))
    if pb is not None:
        s += 5 if 0 < pb <= 3 else (-5 if pb > 10 else 0)
    if de is not None:
        s += 10 if de < 50 else (-10 if de > 150 else 0)
    if roe is not None:
        s += 10 if roe >= 0.15 else (-10 if roe < 0.05 else 0)
    if margin is not None:
        s += 5 if margin >= 0.10 else (-10 if margin < 0 else 0)
    if rev_g is not None:
        s += 5 if rev_g > 0.10 else (-5 if rev_g < 0 else 0)
    if earn_g is not None:
        s += 5 if earn_g > 0.10 else (-5 if earn_g < 0 else 0)

    return float(max(0, min(100, s)))
