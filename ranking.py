"""Combines all module scores (including the model's next-day probability) into a top-N list."""
import pandas as pd

import candle_module
import config
import fundamentals_module
import sentiment_module
import trend_module
import volume_module


def _model_score(p):
    """Turn a probability (usually 0.45-0.58) into a 0-100 score. 0.50 -> 50."""
    if p is None or pd.isna(p):
        return 50.0
    return float(max(0, min(100, 50 + (p - 0.5) * 400)))


def build_ranking(data, probs=None):
    probs = probs or {}
    w = config.WEIGHTS
    rows = []
    for sym, df in data.items():
        turnover = (df["Close"] * df["Volume"]).iloc[-20:].mean()
        if turnover < config.MIN_AVG_TURNOVER:
            continue  # too illiquid
        try:
            v = volume_module.score(df)
            c, patterns = candle_module.score(df)
            t = trend_module.score(df)
        except Exception as e:
            print(f"Skipping {sym}: {e}")
            continue
        p = probs.get(sym)
        rows.append({
            "Symbol": sym,
            "Close": round(float(df["Close"].iloc[-1]), 2),
            "Change%": round(float(df["Close"].iloc[-1] / df["Close"].iloc[-2] - 1) * 100, 2),
            "UpProb%": round(p * 100, 1) if p is not None else float("nan"),
            "Model": round(_model_score(p), 1),
            "Volume": round(v, 1),
            "Candle": round(c, 1),
            "Trend": round(t, 1),
            "Patterns": ", ".join(patterns),
        })

    res = pd.DataFrame(rows)
    if res.empty:
        return res

    # Step 1: rank everything on the fast scores
    fast = ["model", "trend", "volume", "candle"]
    fast_total = sum(w[k] for k in fast)
    res["PreScore"] = sum(res[k.capitalize()] * w[k] for k in fast) / fast_total
    short = res.sort_values("PreScore", ascending=False).head(config.SHORTLIST).copy()

    # Step 2: slow checks (one web request per stock) for the shortlist only
    print(f"Checking news and fundamentals for the top {len(short)} stocks...")
    short["Sentiment"] = [round(sentiment_module.score(s)[0], 1) for s in short["Symbol"]]
    short["Fundamentals"] = [round(fundamentals_module.score(s), 1) for s in short["Symbol"]]

    # Step 3: final score
    short["Score"] = sum(short[k.capitalize()] * w[k] for k in w).round(1)
    short = short.drop(columns=["PreScore"]).sort_values("Score", ascending=False)
    return short.head(config.TOP_N).reset_index(drop=True)
