"""Loads the NSE stock list and downloads daily prices from Yahoo Finance."""
import os
import time

import pandas as pd
import yfinance as yf

import config

BASE = os.path.dirname(os.path.abspath(__file__))
UNIVERSE_FILE = os.path.join(BASE, "universe", "stocks.csv")

# Used only if Yahoo's screener fails and there is no universe/stocks.csv.
FALLBACK = [
    "RELIANCE", "TCS", "HDFCBANK", "INFY", "ICICIBANK", "SBIN", "BHARTIARTL",
    "ITC", "LT", "AXISBANK", "KOTAKBANK", "HINDUNILVR", "MARUTI", "SUNPHARMA",
    "TATAMOTORS", "TATASTEEL", "WIPRO", "ONGC", "NTPC", "POWERGRID",
]


def _clean_index(idx):
    """Make every date index timezone-free so stocks and the Nifty line up."""
    idx = pd.DatetimeIndex(idx)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    return idx.normalize()


def _universe_from_yahoo():
    """Ask Yahoo's own screener for every stock listed on NSE (exchange code NSI)."""
    query = yf.EquityQuery("eq", ["exchange", "NSI"])
    symbols, offset = [], 0
    while offset < 6000:
        res = yf.screen(query, size=250, offset=offset,
                        sortField="intradaymarketcap", sortAsc=False)
        quotes = res.get("quotes", [])
        if not quotes:
            break
        symbols += [q["symbol"][:-3] for q in quotes if q.get("symbol", "").endswith(".NS")]
        offset += 250
        time.sleep(1)
    return list(dict.fromkeys(symbols))  # remove duplicates, keep order


def load_universe():
    """Return a list of NSE symbols (Yahoo only). Cached in universe/stocks.csv.
    You can also put your own list in that file, with a column named SYMBOL."""
    os.makedirs(os.path.dirname(UNIVERSE_FILE), exist_ok=True)
    if not os.path.exists(UNIVERSE_FILE):
        symbols = []
        try:
            symbols = _universe_from_yahoo()
        except Exception as e:
            print(f"Yahoo screener failed: {e}")
        if len(symbols) < 50:
            print("Could not get the full NSE list from Yahoo. Using a small built-in list.")
            print(f"Tip: put your own list in {UNIVERSE_FILE} with a column named SYMBOL.")
            symbols = FALLBACK
        pd.DataFrame({"SYMBOL": symbols}).to_csv(UNIVERSE_FILE, index=False)
    return pd.read_csv(UNIVERSE_FILE)["SYMBOL"].astype(str).str.strip().tolist()


def fetch_prices(symbols):
    """Return {symbol: DataFrame[Open, High, Low, Close, Volume]}."""
    data = {}
    tickers = [s + ".NS" for s in symbols]
    for i in range(0, len(tickers), config.BATCH_SIZE):
        batch = tickers[i:i + config.BATCH_SIZE]
        print(f"Downloading {i + 1}-{i + len(batch)} of {len(tickers)}...")
        try:
            raw = yf.download(
                batch, period=config.HISTORY_PERIOD, interval="1d",
                group_by="ticker", auto_adjust=False, threads=True, progress=False,
            )
        except Exception as e:
            print(f"  batch failed: {e}")
            continue
        for t in batch:
            try:
                df = raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw
                df = df.dropna(subset=["Close"])
                if len(df) >= config.MIN_HISTORY_DAYS:
                    df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
                    df.index = _clean_index(df.index)
                    data[t[:-3]] = df
            except KeyError:
                continue
        time.sleep(1)  # be polite to Yahoo
    return data


def fetch_market():
    """Download Nifty 50 and India VIX closes. Returns a DataFrame (may be empty)."""
    cols = {}
    for name, ticker in config.MARKET_TICKERS.items():
        try:
            raw = yf.download(ticker, period=config.HISTORY_PERIOD, interval="1d",
                              auto_adjust=False, progress=False)
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = raw.columns.get_level_values(0)
            s = raw["Close"].dropna()
            s.index = _clean_index(s.index)
            cols[name] = s
        except Exception as e:
            print(f"Could not download {ticker}: {e}")
    return pd.DataFrame(cols)
