"""Crude news sentiment: counts positive/negative keywords in recent Yahoo headlines.
Only run on the shortlist because it makes one web request per stock.
Returns (score 0-100, number of headlines). 50 is neutral / no news."""
import yfinance as yf

POSITIVE = [
    "surge", "jump", "rally", "gain", "profit", "growth", "beat", "record",
    "upgrade", "buy", "order win", "bags order", "wins", "expansion", "dividend",
    "bonus", "strong", "soar", "outperform", "rises", "higher",
]
NEGATIVE = [
    "fall", "drop", "slump", "loss", "decline", "miss", "downgrade", "sell",
    "fraud", "probe", "penalty", "default", "weak", "plunge", "cut", "lower",
    "resigns", "investigation", "concern", "tumble",
]


def _titles(symbol):
    try:
        items = yf.Ticker(symbol + ".NS").news or []
    except Exception:
        return []
    titles = []
    for it in items[:10]:
        # Yahoo has changed this format over time, so handle both shapes.
        t = it.get("title") or (it.get("content") or {}).get("title")
        if t:
            titles.append(t.lower())
    return titles


def score(symbol):
    titles = _titles(symbol)
    if not titles:
        return 50.0, 0
    pos = sum(any(w in t for w in POSITIVE) for t in titles)
    neg = sum(any(w in t for w in NEGATIVE) for t in titles)
    s = 50 + 40 * (pos - neg) / len(titles)
    return float(max(0, min(100, s))), len(titles)
