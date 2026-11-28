"""Predicts the probability that each stock closes higher NEXT trading day.

Uses only Yahoo Finance price/volume history (plus Nifty 50 and India VIX).
One model is trained on many stocks together. It is tested honestly: the model is
trained on OLDER dates and scored on the LATEST dates it never saw.
Expect small edges (accuracy around 50-55%). Anything far above that means a bug."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

import config

FEATURES = [
    "ret_1", "ret_2", "ret_3", "ret_5", "ret_10", "ret_20", "gap",
    "dist_sma10", "dist_sma20", "dist_sma50", "sma20_vs_50",
    "rsi14", "macd_hist", "bb_pos",
    "vol10", "vol20", "atr14", "range_pct",
    "vol_ratio", "obv_slope",
    "body", "upper_wick", "lower_wick",
    "dow", "nifty_ret_1", "nifty_ret_5", "vix", "vix_chg", "rel_5",
]


def _rsi(close, n=14):
    d = close.diff()
    gain = d.clip(lower=0).rolling(n).mean()
    loss = (-d.clip(upper=0)).rolling(n).mean()
    return 100 - 100 / (1 + gain / loss)


def build_features(df, market):
    """Feature table for one stock. Every feature uses only data up to that day."""
    o, h, l, c, v = df["Open"], df["High"], df["Low"], df["Close"], df["Volume"]
    f = pd.DataFrame(index=df.index)
    prev_c = c.shift(1)

    for n in (1, 2, 3, 5, 10, 20):
        f[f"ret_{n}"] = c.pct_change(n)
    f["gap"] = o / prev_c - 1

    sma10, sma20, sma50 = (c.rolling(n).mean() for n in (10, 20, 50))
    f["dist_sma10"] = c / sma10 - 1
    f["dist_sma20"] = c / sma20 - 1
    f["dist_sma50"] = c / sma50 - 1
    f["sma20_vs_50"] = sma20 / sma50 - 1

    f["rsi14"] = _rsi(c)
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    f["macd_hist"] = (macd - macd.ewm(span=9, adjust=False).mean()) / c
    f["bb_pos"] = (c - sma20) / (2 * c.rolling(20).std())

    r1 = c.pct_change()
    f["vol10"] = r1.rolling(10).std()
    f["vol20"] = r1.rolling(20).std()
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    f["atr14"] = tr.rolling(14).mean() / c
    f["range_pct"] = (h - l) / c

    avg_vol = v.rolling(20).mean()
    f["vol_ratio"] = v / avg_vol
    obv = (np.sign(c.diff()).fillna(0) * v).cumsum()
    f["obv_slope"] = (obv - obv.shift(10)) / (avg_vol * 10)

    rng = (h - l).replace(0, np.nan)
    f["body"] = (c - o) / rng
    f["upper_wick"] = (h - np.maximum(o, c)) / rng
    f["lower_wick"] = (np.minimum(o, c) - l) / rng
    f["dow"] = df.index.dayofweek

    # Market context (Nifty 50, India VIX), lined up by date
    nifty = market["nifty"].reindex(df.index).ffill() if "nifty" in market else None
    vix = market["vix"].reindex(df.index).ffill() if "vix" in market else None
    f["nifty_ret_1"] = nifty.pct_change() if nifty is not None else np.nan
    f["nifty_ret_5"] = nifty.pct_change(5) if nifty is not None else np.nan
    f["vix"] = vix if vix is not None else np.nan
    f["vix_chg"] = vix.pct_change() if vix is not None else np.nan
    f["rel_5"] = f["ret_5"] - f["nifty_ret_5"]

    # What we want to predict (NOT a feature): did the NEXT close go up?
    f["fwd_ret"] = c.shift(-1) / c - 1
    f["target"] = (f["fwd_ret"] > 0).astype(float).where(f["fwd_ret"].notna())
    return f.replace([np.inf, -np.inf], np.nan)


def build_dataset(data, market):
    """Stack the feature tables of the most liquid stocks for training."""
    turnover = {s: (d["Close"] * d["Volume"]).iloc[-60:].mean() for s, d in data.items()}
    keep = sorted(turnover, key=turnover.get, reverse=True)[:config.MODEL_TRAIN_MAX_STOCKS]
    frames = []
    for s in keep:
        f = build_features(data[s], market)
        f = f.dropna(subset=["dist_sma50", "fwd_ret"])  # warm-up rows and the last row
        f["symbol"] = s
        frames.append(f)
    return pd.concat(frames) if frames else pd.DataFrame()


def _new_model():
    return HistGradientBoostingClassifier(
        max_iter=150, learning_rate=0.05, max_depth=4, min_samples_leaf=200,
        l2_regularization=1.0, random_state=42,
    )


def evaluate(ds):
    """Walk-forward test: train on older dates, score on the newest dates."""
    dates = np.sort(ds.index.unique())
    cut = int(len(dates) * (1 - config.TEST_FRACTION))
    # drop one day between train and test so no target overlaps the test period
    train = ds[ds.index.isin(dates[:cut - 1])]
    test = ds[ds.index.isin(dates[cut:])].copy()
    model = _new_model().fit(train[FEATURES], train["target"])
    test["p"] = model.predict_proba(test[FEATURES])[:, 1]

    acc = float(((test["p"] > 0.5) == (test["target"] == 1)).mean())
    base = float(test["target"].mean())
    auc = float(roc_auc_score(test["target"], test["p"]))

    picks = []
    for _, g in test.groupby(level=0):
        if len(g) < config.TOP_N * 3:
            continue
        top = g.nlargest(config.TOP_N, "p")
        picks.append((top["fwd_ret"].mean(), g["fwd_ret"].mean(), (top["fwd_ret"] > 0).mean()))
    picks = np.array(picks) if picks else np.zeros((0, 3))

    return {
        "train_rows": len(train), "test_rows": len(test),
        "test_from": str(pd.Timestamp(dates[cut]).date()),
        "test_to": str(pd.Timestamp(dates[-1]).date()),
        "accuracy": acc, "up_day_rate": base, "auc": auc,
        "days": len(picks),
        "top_avg_ret": float(picks[:, 0].mean()) if len(picks) else float("nan"),
        "all_avg_ret": float(picks[:, 1].mean()) if len(picks) else float("nan"),
        "top_hit_rate": float(picks[:, 2].mean()) if len(picks) else float("nan"),
    }


def format_report(m):
    edge = (m["top_avg_ret"] - m["all_avg_ret"]) * 100
    return "\n".join([
        "MODEL TEST (walk-forward, data the model never saw)",
        f"Test period      : {m['test_from']} to {m['test_to']} ({m['days']} trading days)",
        f"Training rows    : {m['train_rows']:,}   Test rows: {m['test_rows']:,}",
        f"Accuracy         : {m['accuracy'] * 100:.1f}%   (always guessing 'up' = {m['up_day_rate'] * 100:.1f}%)",
        f"AUC              : {m['auc']:.3f}   (0.500 = no skill)",
        f"Top-{config.TOP_N} picks avg next-day return : {m['top_avg_ret'] * 100:+.3f}%",
        f"All stocks avg next-day return   : {m['all_avg_ret'] * 100:+.3f}%",
        f"Edge of picks per day            : {edge:+.3f}%  (before brokerage, taxes, slippage)",
        f"Top-{config.TOP_N} picks that went up      : {m['top_hit_rate'] * 100:.1f}%",
        "Accuracy near 50-55% is normal for next-day direction. 99% is not achievable.",
    ])


def train_final(ds):
    """Train on all available history for the live prediction."""
    return _new_model().fit(ds[FEATURES], ds["target"])


def predict_latest(model, data, market):
    """{symbol: probability the next close is higher}, using each stock's last row."""
    probs = {}
    for s, df in data.items():
        try:
            row = build_features(df, market).iloc[[-1]]
            if row["dist_sma50"].isna().any():
                continue
            probs[s] = float(model.predict_proba(row[FEATURES])[0, 1])
        except Exception:
            continue
    return probs
